// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Two-plane `ExactFunnel` vocabulary projection (`lm_head`) matrices, direct `O(1)` row-indexed
//! untied token-embedding (`embed_tokens`) planes, upward-rounded Cauchy-Schwarz row envelopes,
//! and bit-exact `Plane-A` + `Plane-B` exponent-delta (`ENC_SPLIT3_BF16`) encoders and decoders.
//!
//! Splits output vocabulary projection (`lm_head` and tied `embed_tokens`) matrices `[M, K]` into a
//! compact GPU video memory (`VRAM`) `Plane-A` screening representation (`~8.5` bits/weight) paired with
//! a host-resident `Plane-B` residual representation and upward-rounded Cauchy-Schwarz / Higham
//! floating-point error bounds (`row_total_err_bound` / `PLANE_TIER_ROW_ENVELOPE`), guaranteeing
//! zero top-1 greedy token divergence (`0`-ULP exact evaluation on every surviving candidate row).
//! Untied input token-embedding tables (`embed_tokens` when `tie_word_embeddings == false`) omit all
//! funnel sidebands and `Plane-B` splits, encoding directly into a single-plane `O(1)` row-indexed
//! `ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ` representation (`0` `PLANE_TIER_ROW_ENVELOPE`, `0` `PLANE_FLAG_PLANE_B`,
//! `0` `DESC_FLAG_HAS_SIMHASH_FUNNEL`).
//!
//! Used by: `crate::codec::cascade_selector`, `crate::backends::cpu`,
//! `crate::verification`, and `engine/tests/`.
//! Calls: `crate::common::binary_io::{pad8, read_width_u64_le}`, `crate::codec::descriptor_types`,
//! `crate::codec::dyadic_bijections`, and `crate::codec::cascade_selector::{decode_cascade_chunk, encode_cascade_chunk, try_encode_exp_delta_single_block64}`.

use crate::codec::cascade_selector::{
    decode_cascade_chunk, encode_cascade_chunk, exp_delta_block64_maskless_fits,
    try_encode_exp_delta_single_block64,
};
use crate::codec::descriptor_types::{
    assemble_v3_payload, pack_indexed_tier_plane, parse_swizzled_tile_plane_header,
    parse_v3_payload_directory, tile_scale_stride_bytes, v3_plane_slice,
    write_swizzled_plane_logical_dims, AccuracyMode, BasisFlags, BitLockV3EncodeSpec,
    BitLockV3Encoded, DtypeCode, EncodingVariant, FloatFormat, FloatSlice, PlaneBuild, QuantTierV3,
    QuantTierV3Stats, ResidencyHint, RuntimeIntPrecisionTier, SwizzledTilePlaneHeader,
    TensorRuntimeDesc, TransformKind, DESC_FLAG_EVEN_ODD_SINGLEBUF, DESC_FLAG_HAS_POST_SCALE,
    DESC_FLAG_HAS_QZEROS, DESC_FLAG_HAS_SIMHASH_FUNNEL, DESC_FLAG_HAS_W_SUM, DESC_FLAG_STRICT,
    DESC_FLAG_TIED_EMBED_LM_HEAD, DESC_FLAG_USE_24BIT_ACT_LOW, ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ,
    ENC_FINE_SLICE_2OF4, ENC_MULTI_SLICE_INT4, ENC_PASSTHROUGH, ENC_ROW_ENVELOPE, ENC_SPARSE_2OF4,
    ENC_SPLIT3_BF16, ENC_STATIC_W_SUM, ENC_SWIZZLED_INT8, LSI4_DESC_MAGIC_V3,
    LSI4_FUNNEL_PLANE_B_RESIDUAL_MAGIC, PLANE_FLAG_INDEXED_BLOCKS, PLANE_FLAG_NATIVE_REMAINDER,
    PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EVEN_ODD,
    PLANE_TIER_ROW_ENVELOPE, PLANE_TIER_W_SUM, TILE_SCALE_BF16_PAIR_16, TILE_SCALE_EXP8_16,
    TILE_SUBFMT_DENSE_INT4_WMMA, TILE_SUBFMT_DENSE_INT8, TILE_SUBFMT_DUAL_S4U4_INT8,
    TILE_SUBFMT_SPARSE_FINE_INT4, TILE_SUBFMT_SPARSE_INT4_2OF4, TILE_SUBFMT_SPARSE_INT8_2OF4,
    V3_TILE_PLANE_MAGIC,
};
use crate::codec::dyadic_bijections::{
    encode_exp_delta_single_with_de_bits, float_exp_delta_params, pack_bitstream_le,
    peel_signed_coarse_plus_s4, push_raw_elem_le, raw_elem_to_f64, read_raw_elem_u64,
    row_voronoi_plane_b_runtime_skippable, unpack_bitstream_le, write_raw_elem_u64,
};
use crate::codec::gpu_execution_metadata::{
    compute_scale_folded_row_err_next_up, try_attach_gpu_exec_meta_to_payload,
    GpuExecMetaExtraInputs,
};
use crate::codec::swizzled_matrix_tiles::{
    decode_swizzled_funnel_tile_row_q8_etop, pack_swizzled_funnel_plane_a_tile,
};
use crate::common::binary_io::{pad8, read_width_u64_le};

/// Two-plane `ExactFunnel` `[M, K]` vocabulary matrix for legacy GPU/CPU verification and benchmarks:
/// - `Plane-A` (`VRAM`, `~8.50` bits/weight): packed signed `INT8` `plane_a_i8_packed` + per-16-element `plane_a_exp_max_packed`;
/// - `Plane-B` (host memory): per-row Cauchy-Schwarz residual `L2^2` bounds + bit-exact `CODEC_CASCADE_V2` or
///   verbatim row payloads evaluated only on unpruned candidate rows.
///
/// Used by: `pack_exact_funnel_matrix`, `pack_exact_funnel_matrix_u64`, `pack_exact_funnel_matrix_u32`,
/// `crate::backends::cpu`, `crate::verification`, and `engine/tests/exhaustive_parity.rs`.
/// Calls: `decode_cascade_chunk`, `read_width_u64_le`, `FloatFormat::raw_bits_u64_to_f64`.
#[derive(Debug, Clone)]
pub struct ExactFunnelMatrix {
    /// Vocabulary row count (`M`).
    pub m: u32,
    /// Hidden reduction dimension (`K`, multiple of `16`).
    pub k: u32,
    /// Original floating-point weight format (`BF16`, `F16`, `F32`, `F64`, `F8E4M3`, or `F8E5M2`).
    pub fmt: FloatFormat,
    /// Packed `Plane-A` coarse `i8` weights (`4` signed bytes per `u32`, length `M * (K / 4)`).
    pub plane_a_i8_packed: Vec<u32>,
    /// Packed `Plane-A` per-16-element biased exponents (`4` bytes per `u32`, length `ceil(M * (K / 16) / 4)`).
    pub plane_a_exp_max_packed: Vec<u32>,
    /// Exact per-row squared L2 residual norm `||w_exact[row] - w_plane_a[row]||_2^2`.
    pub row_res_l2_sq: Vec<f64>,
    /// Exact per-row squared L2 norm `||w_plane_a[row]||_2^2` used in Higham's `f32` rounding bound.
    pub row_w_a_l2_sq: Vec<f64>,
    /// Per-row maximum elementwise residual `||w_exact[row] - w_plane_a[row]||_inf`.
    pub row_max_res: Vec<f64>,
    /// Per-row flag set when any weight in `row` is `+-Infinity` or `NaN` (forcing unconditional survival).
    pub row_has_nonfinite: Vec<bool>,
    /// Byte offsets (`len == M + 1`) indexing each row inside `host_plane_b_bytes`.
    pub host_plane_b_offsets: Vec<u64>,
    /// Per-row compression tag (`0` = verbatim raw row bytes, `1` = lossless `CODEC_CASCADE_V2` payload).
    pub host_plane_b_tags: Vec<u8>,
    /// Concatenated host `Plane-B` bit-exact row payloads.
    pub host_plane_b_bytes: Vec<u8>,
}

impl ExactFunnelMatrix {
    /// Return the total GPU video memory (`VRAM` `Plane-A`) byte footprint (`plane_a_i8_packed + plane_a_exp_max_packed`).
    ///
    /// Used by: `vram_plane_a_bytes`, `crate::verification`, and `engine/tests/exhaustive_parity.rs`.
    /// Calls: `Vec::len`.
    #[inline]
    pub fn vram_plane_a_bytes(&self) -> usize {
        self.plane_a_i8_packed.len() * 4 + self.plane_a_exp_max_packed.len() * 4
    }

    /// Return the total host `Plane-B` byte footprint including row offsets, tags, and L2 envelope arrays.
    ///
    /// Used by: `crate::verification` and `engine/tests/exhaustive_parity.rs`.
    /// Calls: `Vec::len`.
    #[inline]
    pub fn host_plane_b_bytes(&self) -> usize {
        self.host_plane_b_bytes.len()
            + self.host_plane_b_offsets.len() * 8
            + self.host_plane_b_tags.len()
            + self.row_res_l2_sq.len() * 24
    }

    /// Reconstruct row `row` from host `Plane-B` into a newly allocated `Vec<f64>` with `0`-ULP loss.
    ///
    /// Used by: `reconstruct_row_f64` and `engine/tests/exhaustive_parity.rs`.
    /// Calls: `ExactFunnelMatrix::reconstruct_row_f64_into`.
    pub fn reconstruct_row_f64(&self, row: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.k as usize);
        self.reconstruct_row_f64_into(row, &mut out);
        out
    }

    /// Reconstruct row `row` from host `Plane-B` into caller-provided `out` with `0`-ULP loss.
    ///
    /// Used by: `ExactFunnelMatrix::reconstruct_row_f64` and `crate::backends::cpu`.
    /// Calls: `FloatFormat::spec`, `decode_cascade_chunk`, `read_width_u64_le`, `FloatFormat::raw_bits_u64_to_f64`.
    pub fn reconstruct_row_f64_into(&self, row: usize, out: &mut Vec<f64>) {
        assert!(
            row < self.m as usize,
            "row {} out of bounds {}",
            row,
            self.m
        );
        let k = self.k as usize;
        let w = self.fmt.spec().byte_width;
        let start = self.host_plane_b_offsets[row] as usize;
        let end = self.host_plane_b_offsets[row + 1] as usize;
        let slice = &self.host_plane_b_bytes[start..end];
        let mut raw_buf = Vec::new();
        let row_bytes: &[u8] = if self.host_plane_b_tags[row] == 1 {
            decode_cascade_chunk(self.fmt, k, slice, &mut raw_buf)
                .expect("corrupt ExactFunnel Host Plane B row");
            &raw_buf
        } else {
            slice
        };
        out.clear();
        out.reserve(k);
        for idx in 0..k {
            let raw = read_width_u64_le(row_bytes, w, idx);
            out.push(self.fmt.raw_bits_u64_to_f64(raw));
        }
    }

    /// Reconstruct the quantized `VRAM` `Plane-A` weights of `row` (`q_hi8 * 2^(emax - 133)`) for diagnostics.
    ///
    /// Used by: `ExactFunnel` unit/integration tests.
    /// Calls: None.
    pub fn reconstruct_plane_a_row_f64(&self, row: usize) -> Vec<f64> {
        assert!(row < self.m as usize);
        let k = self.k as usize;
        let num_blks = k / 16;
        let qwords_per_row = k / 4;
        let mut out = vec![0.0_f64; k];
        for blk in 0..num_blks {
            let e_idx = row * num_blks + blk;
            let emax = (self.plane_a_exp_max_packed[e_idx >> 2] >> ((e_idx & 3) << 3)) & 0xFF;
            if emax == 0 {
                continue;
            }
            let scale = 2.0_f64.powi((emax as i32) - 133);
            let qp = &self.plane_a_i8_packed[row * qwords_per_row + blk * 4..];
            for w_idx in 0..4 {
                let qw = qp[w_idx];
                for b in 0..4 {
                    let qv = (((qw >> (8 * b)) & 0xFF) as u8) as i8 as f64;
                    out[blk * 16 + w_idx * 4 + b] = qv * scale;
                }
            }
        }
        out
    }

    /// Evaluate the exact double-precision inner product `dot_f64(w_exact[row], x)` for surviving
    /// candidate row `row` directly from host `Plane-B`.
    ///
    /// Used by: `eval_row_exact_f64`, `crate::backends::cpu`, and `engine/tests/exhaustive_parity.rs`.
    /// Calls: `FloatSlice::float_len`, `FloatSlice::float_at_f64`, `decode_cascade_chunk`,
    /// `read_width_u64_le`, `FloatFormat::raw_bits_u64_to_f64`.
    pub fn eval_row_exact_f64<X: FloatSlice + ?Sized>(&self, row: usize, x: &X) -> f64 {
        assert!(
            row < self.m as usize,
            "row {} out of bounds {}",
            row,
            self.m
        );
        let k = self.k as usize;
        assert_eq!(x.float_len(), k, "x length mismatch");
        let w = self.fmt.spec().byte_width;
        let start = self.host_plane_b_offsets[row] as usize;
        let end = self.host_plane_b_offsets[row + 1] as usize;
        let slice = &self.host_plane_b_bytes[start..end];
        let mut raw_buf = Vec::new();
        let row_bytes: &[u8] = if self.host_plane_b_tags[row] == 1 {
            decode_cascade_chunk(self.fmt, k, slice, &mut raw_buf)
                .expect("corrupt ExactFunnel Host Plane B row");
            &raw_buf
        } else {
            slice
        };
        let mut sum = 0.0_f64;
        for idx in 0..k {
            let raw = read_width_u64_le(row_bytes, w, idx);
            let w_val = self.fmt.raw_bits_u64_to_f64(raw);
            sum += w_val * x.float_at_f64(idx);
        }
        sum
    }

    /// Compute a rigorous upper bound on `|dot_f64(w_exact[row], x) - dot_f32_plane_a(w_a[row], x)|`
    /// combining the Cauchy-Schwarz quantization residual `||w - w_a||_2 * ||x||_2` and Higham's
    /// IEEE-754 `f32` accumulation bound `2 * gamma_{K+32} * ||w_a||_2 * ||x||_2`.
    ///
    /// Mathematical exactness: Any row `r` with `logit_a[r] + err[r] < max_j (logit_a[j] - err[j])`
    /// provably satisfies `logit_exact[r] < max_j logit_exact[j]` and cannot be the true argmax.
    ///
    /// Used by: `crate::backends::cpu` (`exact_funnel_patch_gemv` / `exact_funnel_patch_gemm`) and tests.
    /// Calls: `f64::sqrt`, `f64::powi`.
    #[inline]
    pub fn row_total_err_bound(&self, row: usize, x_l2_norm: f64, k_len: usize) -> f64 {
        if self.row_has_nonfinite[row] || !x_l2_norm.is_finite() {
            return f64::INFINITY;
        }
        let cs_err = self.row_res_l2_sq[row].sqrt() * x_l2_norm;
        let n_eff = (k_len as f64) + 32.0;
        let u = 2.0_f64.powi(-24);
        let gamma_hi = (n_eff * u) / (1.0 - n_eff * u).max(0.5);
        let f32_accum_err = 2.0 * gamma_hi * self.row_w_a_l2_sq[row].sqrt() * x_l2_norm;
        cs_err + f32_accum_err + 1e-12
    }
}

/// Free-function wrapper returning `mat.vram_plane_a_bytes()`.
///
/// Used by: `crate::codec` callers and tests.
/// Calls: `ExactFunnelMatrix::vram_plane_a_bytes`.
#[inline]
pub fn vram_plane_a_bytes(mat: &ExactFunnelMatrix) -> usize {
    mat.vram_plane_a_bytes()
}

/// Free-function wrapper returning `mat.reconstruct_row_f64(row)`.
///
/// Used by: `crate::codec` callers and tests.
/// Calls: `ExactFunnelMatrix::reconstruct_row_f64`.
#[inline]
pub fn reconstruct_row_f64(mat: &ExactFunnelMatrix, row: usize) -> Vec<f64> {
    mat.reconstruct_row_f64(row)
}

/// Free-function wrapper returning `mat.eval_row_exact_f64(row, x)`.
///
/// Used by: `crate::codec` callers and tests.
/// Calls: `ExactFunnelMatrix::eval_row_exact_f64`.
#[inline]
pub fn eval_row_exact_f64<X: FloatSlice + ?Sized>(
    mat: &ExactFunnelMatrix,
    row: usize,
    x: &X,
) -> f64 {
    mat.eval_row_exact_f64(row, x)
}

/// Extract the exact floor(log2(|v|)) unbiased base-2 exponent of a finite non-zero `f64` (`i32::MIN` at `0.0`).
///
/// Used by: `pack_exact_funnel_matrix`.
/// Calls: `f64::to_bits`, `u64::leading_zeros`.
#[inline]
fn f64_unbiased_exponent(v: f64) -> i32 {
    let bits = v.abs().to_bits();
    let e = ((bits >> 52) & 0x7FF) as i32;
    if e == 0 {
        let frac = bits & ((1u64 << 52) - 1);
        if frac == 0 {
            i32::MIN
        } else {
            -1022 - (frac.leading_zeros() as i32 - 11)
        }
    } else {
        e - 1023
    }
}

/// Pack dense `[m, k]` (`k % 16 == 0`) floating-point weights from little-endian `raw_w_bytes` into
/// a Two-Plane `ExactFunnelMatrix` (`Plane-A` `i8 + emax` + `Plane-B` bit-exact `CODEC_CASCADE_V2` / raw rows).
///
/// Used by: `pack_exact_funnel_matrix_u64`, `pack_exact_funnel_matrix_u32`, `crate::verification`,
/// and `engine/tests/{exhaustive_parity.rs, bitlock_v3_codec_parity.rs}`.
/// Calls: `FloatFormat::spec`, `read_width_u64_le`, `FloatFormat::raw_bits_u64_to_f64`,
/// `f64_unbiased_exponent`, `encode_cascade_chunk`.
pub fn pack_exact_funnel_matrix(
    fmt: FloatFormat,
    raw_w_bytes: &[u8],
    m: usize,
    k: usize,
) -> ExactFunnelMatrix {
    assert_eq!(k % 16, 0, "ExactFunnelMatrix requires K % 16 == 0");
    let w = fmt.spec().byte_width;
    assert_eq!(raw_w_bytes.len(), m * k * w, "raw_w_bytes size mismatch");

    let num_blks = k / 16;
    let qwords_per_row = k / 4;
    let mut plane_a_i8_packed = vec![0u32; m * qwords_per_row];
    let mut emax_bytes = vec![0u8; m * num_blks];
    let mut row_res_l2_sq = vec![0.0_f64; m];
    let mut row_w_a_l2_sq = vec![0.0_f64; m];
    let mut row_max_res = vec![0.0_f64; m];
    let mut row_has_nonfinite = vec![false; m];

    let mut host_plane_b_offsets = Vec::with_capacity(m + 1);
    let mut host_plane_b_tags = Vec::with_capacity(m);
    let mut host_plane_b_bytes = Vec::new();
    let row_native_bytes = k * w;

    for row in 0..m {
        let row_byte_base = row * row_native_bytes;
        let row_slice = &raw_w_bytes[row_byte_base..row_byte_base + row_native_bytes];

        let mut res_l2_sq = 0.0_f64;
        let mut w_a_l2_sq = 0.0_f64;
        let mut max_res = 0.0_f64;
        let mut nonfinite = false;

        for blk in 0..num_blks {
            let mut max_abs = 0.0_f64;
            let mut vals = [0.0_f64; 16];
            let mut raw_elems = [0u64; 16];
            for j in 0..16 {
                let raw = read_width_u64_le(row_slice, w, blk * 16 + j);
                raw_elems[j] = raw;
                let vf = fmt.raw_bits_u64_to_f64(raw);
                vals[j] = vf;
                if !vf.is_finite() {
                    nonfinite = true;
                } else if vf.abs() > max_abs {
                    max_abs = vf.abs();
                }
            }

            let biased_e127 = if max_abs == 0.0 {
                0
            } else {
                f64_unbiased_exponent(max_abs) + 127
            };

            let (emax, scale_a) = if (1..=254).contains(&biased_e127) {
                (biased_e127 as u8, 2.0_f64.powi(biased_e127 - 133))
            } else if biased_e127 > 254 {
                (254u8, 2.0_f64.powi(254 - 133))
            } else {
                (0u8, 0.0)
            };

            emax_bytes[row * num_blks + blk] = emax;
            let mut q_blk = [0i8; 16];

            if emax != 0 {
                for j in 0..16 {
                    let vf = vals[j];
                    if !vf.is_finite() || vf == 0.0 {
                        continue;
                    }
                    let qhi: i8 = if fmt == FloatFormat::BF16 {
                        let raw16 = raw_elems[j] as u16;
                        let sign = (raw16 >> 15) & 1;
                        let exp = ((raw16 >> 7) & 0xFF) as u8;
                        let mant = (raw16 & 0x7F) as i32;
                        if exp != 0 && exp <= 254 && (emax as i32 - exp as i32) <= 3 {
                            let delta = emax - exp;
                            let ms = if sign != 0 { -(128 | mant) } else { 128 | mant };
                            let q = ms << (3 - delta);
                            (q + 7).div_euclid(16).clamp(-128, 127) as i8
                        } else {
                            (vf / scale_a).round().clamp(-128.0, 127.0) as i8
                        }
                    } else {
                        (vf / scale_a).round().clamp(-128.0, 127.0) as i8
                    };
                    q_blk[j] = qhi;
                    let w_a = (qhi as f64) * scale_a;
                    w_a_l2_sq += w_a * w_a;
                    let diff = (vf - w_a).abs();
                    res_l2_sq += diff * diff;
                    if diff > max_res {
                        max_res = diff;
                    }
                }
            } else {
                for j in 0..16 {
                    let vf = vals[j];
                    if vf.is_finite() {
                        let diff = vf.abs();
                        res_l2_sq += diff * diff;
                        if diff > max_res {
                            max_res = diff;
                        }
                    }
                }
            }

            let qw_base = row * qwords_per_row + blk * 4;
            for w_idx in 0..4 {
                let b0 = q_blk[w_idx * 4] as u8;
                let b1 = q_blk[w_idx * 4 + 1] as u8;
                let b2 = q_blk[w_idx * 4 + 2] as u8;
                let b3 = q_blk[w_idx * 4 + 3] as u8;
                plane_a_i8_packed[qw_base + w_idx] = u32::from_le_bytes([b0, b1, b2, b3]);
            }
        }

        row_res_l2_sq[row] = res_l2_sq;
        row_w_a_l2_sq[row] = w_a_l2_sq;
        row_max_res[row] = max_res;
        row_has_nonfinite[row] = nonfinite;

        host_plane_b_offsets.push(host_plane_b_bytes.len() as u64);
        let cascade_row = encode_cascade_chunk(fmt, row_slice, None, true);
        if !cascade_row.passthrough_preferred && cascade_row.payload.len() < row_native_bytes {
            host_plane_b_tags.push(1);
            host_plane_b_bytes.extend_from_slice(&cascade_row.payload);
        } else {
            host_plane_b_tags.push(0);
            host_plane_b_bytes.extend_from_slice(row_slice);
        }
    }
    host_plane_b_offsets.push(host_plane_b_bytes.len() as u64);

    let mut plane_a_exp_max_packed = Vec::with_capacity(emax_bytes.len().div_ceil(4));
    for ch in emax_bytes.chunks(4) {
        let mut word = 0u32;
        for (i, &b) in ch.iter().enumerate() {
            word |= (b as u32) << (8 * i);
        }
        plane_a_exp_max_packed.push(word);
    }
    if plane_a_exp_max_packed.is_empty() {
        plane_a_exp_max_packed.push(0);
    }

    ExactFunnelMatrix {
        m: m as u32,
        k: k as u32,
        fmt,
        plane_a_i8_packed,
        plane_a_exp_max_packed,
        row_res_l2_sq,
        row_w_a_l2_sq,
        row_max_res,
        row_has_nonfinite,
        host_plane_b_offsets,
        host_plane_b_tags,
        host_plane_b_bytes,
    }
}

/// Pack dense `[m, k]` weights from `&[u64]` raw bit elements (low `8`/`16`/`32`/`64` bits) into
/// `ExactFunnelMatrix` with zero bit truncation for `F64`.
///
/// Used by: `engine/tests/bitlock_v3_codec_parity.rs`.
/// Calls: `FloatFormat::spec`, `pack_exact_funnel_matrix`.
pub fn pack_exact_funnel_matrix_u64(
    fmt: FloatFormat,
    raw_w_elements: &[u64],
    m: usize,
    k: usize,
) -> ExactFunnelMatrix {
    assert_eq!(raw_w_elements.len(), m * k);
    let w = fmt.spec().byte_width;
    let mut raw_bytes = Vec::with_capacity(m * k * w);
    for &elem in raw_w_elements {
        match w {
            1 => raw_bytes.push(elem as u8),
            2 => raw_bytes.extend_from_slice(&(elem as u16).to_le_bytes()),
            4 => raw_bytes.extend_from_slice(&(elem as u32).to_le_bytes()),
            8 => raw_bytes.extend_from_slice(&elem.to_le_bytes()),
            _ => unreachable!(),
        }
    }
    pack_exact_funnel_matrix(fmt, &raw_bytes, m, k)
}

/// Pack dense `[m, k]` weights from `&[u32]` raw bit elements (`m * k` words for `<= 32`-bit formats,
/// or `2 * m * k` little-endian `[lo, hi]` `u32` pairs for `F64`) into `ExactFunnelMatrix`.
///
/// Used by: `crate::verification::gpu_verify_suite` and `engine/tests/{exhaustive_parity.rs, bitlock_v3_codec_parity.rs}`.
/// Calls: `FloatFormat::spec`, `pack_exact_funnel_matrix`.
pub fn pack_exact_funnel_matrix_u32(
    fmt: FloatFormat,
    raw_w_elements: &[u32],
    m: usize,
    k: usize,
) -> ExactFunnelMatrix {
    let w = fmt.spec().byte_width;
    if fmt == FloatFormat::F64 {
        assert_eq!(
            raw_w_elements.len(),
            2 * m * k,
            "pack_exact_funnel_matrix_u32 for F64 requires 2*m*k u32 [lo, hi] words to avoid << 32 truncation; use pack_exact_funnel_matrix_u64 or pack_exact_funnel_matrix"
        );
        let mut raw_bytes = Vec::with_capacity(m * k * 8);
        for pair in raw_w_elements.chunks_exact(2) {
            let bits = (pair[0] as u64) | ((pair[1] as u64) << 32);
            raw_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        return pack_exact_funnel_matrix(fmt, &raw_bytes, m, k);
    }
    assert_eq!(raw_w_elements.len(), m * k);
    let mut raw_bytes = Vec::with_capacity(m * k * w);
    for &elem in raw_w_elements {
        match w {
            1 => raw_bytes.push(elem as u8),
            2 => raw_bytes.extend_from_slice(&(elem as u16).to_le_bytes()),
            4 => raw_bytes.extend_from_slice(&elem.to_le_bytes()),
            _ => unreachable!(),
        }
    }
    pack_exact_funnel_matrix(fmt, &raw_bytes, m, k)
}

/// Split a 64-element IEEE floating-point block (`BF16`, `F16`, `F32`, or `F64`) into a 1-byte-per-coded-lane
/// `Plane-A` body (`(sign << 7) | (de << hi_m) | mant_hi` with midpoint reconstruction `w_a_mid`) and a
/// bit-packed `Plane-B` residual body (`mant_lo` bitstream + verbatim `esc_bytes`, `ENC_SPLIT3_BF16 = 18`).
///
/// Mathematical exactness: Bitwise ORing `raw_A_trunc | mant_lo` in `decode_exp_delta_two_plane_block64`
/// reconstructs every coded element's raw IEEE bit pattern with `0`-bit loss, while `w_a_mid` sets bit
/// `lo_m - 1` (`0.5` ULP of `mant_hi`) to halve the worst-case `Plane-A` residual norm.
///
/// Used by: `try_encode_exp_delta_two_plane_block64` and `try_encode_v3_two_plane_funnel_grid`.
/// Calls: `float_exp_delta_params`, `push_raw_elem_le`, `raw_elem_to_f64`, `pack_bitstream_le`.
fn encode_exp_delta_two_plane_with_de_bits(
    dtype: DtypeCode,
    raw_u64: &[u64; 64],
    de_bits: u32,
    force_no_masks: bool,
) -> Option<(Vec<u8>, Vec<u8>, [f64; 64])> {
    let (e_bits, p_bits, w_bytes, max_normal_exp, _) = float_exp_delta_params(dtype)?;
    let p_mask = (1u64 << p_bits) - 1;
    let e_mask = (1u64 << e_bits) - 1;
    let max_de = (1u32 << de_bits) - 1;
    let hi_m = 7 - de_bits;
    let lo_m = (p_bits - hi_m) as usize;
    let hi_mask = (1u64 << hi_m) - 1;
    let lo_mask = (1u64 << lo_m) - 1;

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

    let mut z_raw_mask = 0u64;
    let mut base_esc_mask = 0u64;
    for j in 0..64 {
        let raw = raw_u64[j];
        if raw == 0 {
            z_raw_mask |= 1u64 << j;
            continue;
        }
        let exp = ((raw >> p_bits) & e_mask) as u32;
        if exp == 0 || exp > max_normal_exp || (e_max - exp) > max_de {
            base_esc_mask |= 1u64 << j;
        }
    }
    if force_no_masks && (z_raw_mask != 0 || base_esc_mask != 0) {
        return None;
    }

    let z_cnt = z_raw_mask.count_ones() as usize;
    let base_esc_cnt = base_esc_mask.count_ones() as usize;
    let use_zero_mask = if z_cnt == 0 {
        false
    } else {
        !(base_esc_cnt > 0 && z_cnt * w_bytes < 8)
    };
    let (zero_mask, esc_mask) = if use_zero_mask {
        (z_raw_mask, base_esc_mask)
    } else {
        (0u64, base_esc_mask | z_raw_mask)
    };
    let esc_count = esc_mask.count_ones() as usize;
    let n_coded = 64 - (zero_mask.count_ones() as usize) - esc_count;

    let len_a = 4
        + if use_zero_mask { 8 } else { 0 }
        + if esc_count > 0 { 8 } else { 0 }
        + n_coded;
    let len_b = (n_coded * lo_m).div_ceil(8) + esc_count * w_bytes;

    let mut body_a = Vec::with_capacity(len_a);
    body_a.extend_from_slice(&(e_max as u16).to_le_bytes());
    let hdr_flags = (de_bits as u8) | if use_zero_mask { 0x80 } else { 0 };
    body_a.push(hdr_flags);
    body_a.push(esc_count as u8);
    if use_zero_mask {
        body_a.extend_from_slice(&zero_mask.to_le_bytes());
    }
    if esc_count > 0 {
        body_a.extend_from_slice(&esc_mask.to_le_bytes());
    }

    let mut lo_codes = [0u64; 64];
    let mut lo_len = 0usize;
    let mut esc_raw = [0u64; 64];
    let mut esc_len = 0usize;
    let mut w_a_mid = [0.0f64; 64];

    for j in 0..64 {
        if ((zero_mask >> j) & 1) != 0 {
            continue;
        }
        let raw = raw_u64[j];
        if ((esc_mask >> j) & 1) != 0 {
            esc_raw[esc_len] = raw;
            esc_len += 1;
            continue;
        }
        let sign = (raw >> (e_bits + p_bits)) & 1;
        let exp = ((raw >> p_bits) & e_mask) as u32;
        let mant = raw & p_mask;
        let de = (e_max - exp) as u64;
        let mant_hi = (mant >> lo_m) & hi_mask;
        let mant_lo = mant & lo_mask;
        body_a.push(((sign as u8) << 7) | ((de as u8) << hi_m) | (mant_hi as u8));
        lo_codes[lo_len] = mant_lo;
        lo_len += 1;

        let raw_a_mid = (sign << (e_bits + p_bits))
            | ((exp as u64) << p_bits)
            | (mant_hi << lo_m)
            | (1u64 << (lo_m - 1));
        w_a_mid[j] = raw_elem_to_f64(dtype, raw_a_mid);
    }
    debug_assert_eq!(body_a.len(), len_a);

    let mut body_b = pack_bitstream_le(&lo_codes[..lo_len], lo_m);
    if esc_len > 0 {
        body_b.reserve(esc_len * w_bytes);
        for &er in &esc_raw[..esc_len] {
            push_raw_elem_le(dtype, er, &mut body_b);
        }
    }
    debug_assert_eq!(body_b.len(), len_b);

    Some((body_a, body_b, w_a_mid))
}

/// Choose the smaller total byte size (`body_a.len() + body_b.len()`) between `de_bits = 3` (`8` octaves)
/// and `de_bits = 4` (`16` octaves) for a 64-element two-plane `ENC_SPLIT3_BF16` block.
///
/// Used by: `encode_v3_exact_funnel_grid`.
/// Calls: `float_exp_delta_params`, `encode_exp_delta_two_plane_with_de_bits`.
fn try_encode_exp_delta_two_plane_block64(
    dtype: DtypeCode,
    raw_u64: &[u64; 64],
) -> Option<(Vec<u8>, Vec<u8>, [f64; 64])> {
    let (e_bits, p_bits, w_bytes, max_normal_exp, _) = float_exp_delta_params(dtype)?;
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

    let two_plane_len = |base_esc_cnt: usize, de_bits: u32| -> usize {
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
        let hi_m = 7 - de_bits;
        let lo_m = (p_bits - hi_m) as usize;
        let len_a = 4
            + if use_zero_mask { 8 } else { 0 }
            + if esc_count > 0 { 8 } else { 0 }
            + n_coded;
        let len_b = (n_coded * lo_m).div_ceil(8) + esc_count * w_bytes;
        len_a + len_b
    };
    let len3 = two_plane_len(base_esc3, 3);
    let len4 = two_plane_len(base_esc4, 4);
    let chosen_de = if len3 <= len4 { 3 } else { 4 };
    let res = encode_exp_delta_two_plane_with_de_bits(dtype, raw_u64, chosen_de, false)?;
    debug_assert_eq!(
        res.0.len() + res.1.len(),
        if chosen_de == 3 { len3 } else { len4 }
    );
    Some(res)
}

/// Decode standalone `Plane-A` midpoint values (`w_a_mid`) from an `ENC_SPLIT3_BF16` `body_a` slice.
///
/// Used by: `crate::codec::cascade_selector` (`decode_block64_values` when `Plane-A` is inspected alone)
/// and `engine/tests/bitlock_v3_codec_parity.rs`.
/// Calls: `float_exp_delta_params`, `raw_elem_to_f64`.
pub fn decode_exp_delta_plane_a_mid_block64(
    dtype: DtypeCode,
    body_a: &[u8],
) -> Result<[f64; 64], String> {
    if body_a.len() < 4 {
        return Err("truncated ENC_SPLIT3_BF16 Plane-A header".to_string());
    }
    let (e_bits, p_bits, _, max_normal_exp, _) = float_exp_delta_params(dtype)
        .ok_or_else(|| format!("unsupported ENC_SPLIT3_BF16 dtype {:?}", dtype))?;
    let e_max = u16::from_le_bytes([body_a[0], body_a[1]]) as u64;
    let hdr_flags = body_a[2];
    let de_bits = (hdr_flags & 0x0F) as u32;
    if (de_bits != 3 && de_bits != 4) || e_max == 0 || e_max > (max_normal_exp as u64) {
        return Err("invalid ENC_SPLIT3_BF16 Plane-A header".to_string());
    }
    let has_zero = (hdr_flags & 0x80) != 0;
    let esc_count = body_a[3] as usize;
    if esc_count > 64 {
        return Err("ENC_SPLIT3_BF16 esc_count > 64".to_string());
    }
    let mut pos_a = 4usize;
    let zero_mask = if has_zero {
        if pos_a + 8 > body_a.len() {
            return Err("truncated ENC_SPLIT3_BF16 zero_mask".to_string());
        }
        let m = u64::from_le_bytes(body_a[pos_a..pos_a + 8].try_into().unwrap());
        pos_a += 8;
        m
    } else {
        0u64
    };
    let esc_mask = if esc_count > 0 {
        if pos_a + 8 > body_a.len() {
            return Err("truncated ENC_SPLIT3_BF16 esc_mask".to_string());
        }
        let m = u64::from_le_bytes(body_a[pos_a..pos_a + 8].try_into().unwrap());
        pos_a += 8;
        m
    } else {
        0u64
    };
    if (esc_mask.count_ones() as usize) != esc_count || (zero_mask & esc_mask) != 0 {
        return Err("corrupt ENC_SPLIT3_BF16 masks".to_string());
    }
    let n_coded = 64 - (zero_mask.count_ones() as usize) - esc_count;
    if body_a.len() != pos_a + n_coded {
        return Err("ENC_SPLIT3_BF16 Plane-A length mismatch".to_string());
    }
    let packed_a = &body_a[pos_a..pos_a + n_coded];
    let hi_m = 7 - de_bits;
    let lo_m = p_bits - hi_m;
    let hi_mask = (1u64 << hi_m) - 1;
    let de_mask = (1u64 << de_bits) - 1;
    let mut out = [0.0f64; 64];
    let mut c_idx = 0usize;
    for j in 0..64 {
        if ((zero_mask >> j) & 1) != 0 || ((esc_mask >> j) & 1) != 0 {
            out[j] = 0.0;
        } else {
            let ba = packed_a[c_idx] as u64;
            c_idx += 1;
            let sign = (ba >> 7) & 1;
            let de = (ba >> hi_m) & de_mask;
            let mant_hi = ba & hi_mask;
            if de >= e_max {
                return Err("ENC_SPLIT3_BF16 Plane-A exponent delta underflow".to_string());
            }
            let exp = e_max - de;
            let raw_a_mid = (sign << (e_bits + p_bits))
                | (exp << p_bits)
                | (mant_hi << lo_m)
                | (1u64 << (lo_m - 1));
            out[j] = raw_elem_to_f64(dtype, raw_a_mid);
        }
    }
    Ok(out)
}

/// Reconstruct `0`-bit exact raw IEEE bit patterns `[u64; 64]` from paired `ENC_SPLIT3_BF16`
/// `(body_a, body_b)` slices via bitwise OR `raw_A_trunc | mant_lo` (`encode_exp_delta_two_plane_with_de_bits` inverse).
///
/// Used by: `crate::codec::cascade_selector::decode_bitlock_v3_inner` and `engine/tests/bitlock_v3_codec_parity.rs`.
/// Calls: `float_exp_delta_params`, `unpack_bitstream_le`, `read_raw_elem_u64`.
pub fn decode_exp_delta_two_plane_block64(
    dtype: DtypeCode,
    body_a: &[u8],
    body_b: &[u8],
) -> Result<[u64; 64], String> {
    if body_a.len() < 4 {
        return Err("truncated ENC_SPLIT3_BF16 Plane-A header".to_string());
    }
    let (e_bits, p_bits, w_bytes, max_normal_exp, _) = float_exp_delta_params(dtype)
        .ok_or_else(|| format!("unsupported ENC_SPLIT3_BF16 dtype {:?}", dtype))?;
    let e_max = u16::from_le_bytes([body_a[0], body_a[1]]) as u64;
    let hdr_flags = body_a[2];
    let de_bits = (hdr_flags & 0x0F) as u32;
    if (de_bits != 3 && de_bits != 4) || e_max == 0 || e_max > (max_normal_exp as u64) {
        return Err("invalid ENC_SPLIT3_BF16 Plane-A header".to_string());
    }
    let has_zero = (hdr_flags & 0x80) != 0;
    let esc_count = body_a[3] as usize;
    if esc_count > 64 {
        return Err("ENC_SPLIT3_BF16 esc_count > 64".to_string());
    }
    let mut pos_a = 4usize;
    let zero_mask = if has_zero {
        if pos_a + 8 > body_a.len() {
            return Err("truncated ENC_SPLIT3_BF16 zero_mask".to_string());
        }
        let m = u64::from_le_bytes(body_a[pos_a..pos_a + 8].try_into().unwrap());
        pos_a += 8;
        m
    } else {
        0u64
    };
    let esc_mask = if esc_count > 0 {
        if pos_a + 8 > body_a.len() {
            return Err("truncated ENC_SPLIT3_BF16 esc_mask".to_string());
        }
        let m = u64::from_le_bytes(body_a[pos_a..pos_a + 8].try_into().unwrap());
        pos_a += 8;
        m
    } else {
        0u64
    };
    if (esc_mask.count_ones() as usize) != esc_count || (zero_mask & esc_mask) != 0 {
        return Err("corrupt ENC_SPLIT3_BF16 masks".to_string());
    }
    let n_coded = 64 - (zero_mask.count_ones() as usize) - esc_count;
    if body_a.len() != pos_a + n_coded {
        return Err("ENC_SPLIT3_BF16 Plane-A length mismatch".to_string());
    }
    let packed_a = &body_a[pos_a..pos_a + n_coded];

    let hi_m = 7 - de_bits;
    let lo_m = (p_bits - hi_m) as usize;
    let lo_packed_len = (n_coded * lo_m).div_ceil(8);
    let esc_bytes_len = esc_count * w_bytes;
    if body_b.len() != lo_packed_len + esc_bytes_len {
        return Err(format!(
            "ENC_SPLIT3_BF16 Plane-B length mismatch: got {}, expected {}",
            body_b.len(),
            lo_packed_len + esc_bytes_len
        ));
    }
    let lo_codes = unpack_bitstream_le(&body_b[0..lo_packed_len], n_coded, lo_m)?;
    let esc_slice = &body_b[lo_packed_len..lo_packed_len + esc_bytes_len];

    let hi_mask = (1u64 << hi_m) - 1;
    let de_mask = (1u64 << de_bits) - 1;
    let mut out = [0u64; 64];
    let mut c_idx = 0usize;
    let mut e_idx = 0usize;
    for j in 0..64 {
        if ((zero_mask >> j) & 1) != 0 {
            out[j] = 0;
        } else if ((esc_mask >> j) & 1) != 0 {
            out[j] = read_raw_elem_u64(dtype, esc_slice, e_idx);
            e_idx += 1;
        } else {
            let ba = packed_a[c_idx] as u64;
            let mant_lo = lo_codes[c_idx];
            c_idx += 1;
            let sign = (ba >> 7) & 1;
            let de = (ba >> hi_m) & de_mask;
            let mant_hi = ba & hi_mask;
            if de >= e_max {
                return Err("ENC_SPLIT3_BF16 exponent delta underflow".to_string());
            }
            let exp = e_max - de;
            let raw_a_trunc = (sign << (e_bits + p_bits)) | (exp << p_bits) | (mant_hi << lo_m);
            out[j] = raw_a_trunc | mant_lo;
        }
    }
    Ok(out)
}

/// Decode one `64`-element two-plane `ExactFunnel` block (`ENC_SPLIT3_BF16`) into `out` (`[f64; 64]`),
/// reconstructing midpoint `Plane-A` values when `body_b` is `None` and exact native IEEE-754 values
/// when `body_b` is `Some`.
#[inline]
pub(crate) fn decode_exp_delta_split_block64_f64(
    dtype: DtypeCode,
    body_a: &[u8],
    body_b: Option<&[u8]>,
    out: &mut [f64; 64],
) -> Result<(), String> {
    if let Some(b_bytes) = body_b {
        let raw_arr = decode_exp_delta_two_plane_block64(dtype, body_a, b_bytes)?;
        for j in 0..64 {
            out[j] = raw_elem_to_f64(dtype, raw_arr[j]);
        }
    } else {
        *out = decode_exp_delta_plane_a_mid_block64(dtype, body_a)?;
    }
    Ok(())
}

/// Return `(e_bits, p_bits, bias, w_raw_bits, max_normal_exp, float_tier_u8)` for swizzled `Plane-A`
/// (`subfmt {1, 2, 4, 5, 6, 7}`) + `Plane-B` two-plane `ExactFunnel` dtypes (`BF16`, `F16`, `F32`, `F64`),
/// certified by `Rdna4SubformatsAndFunnel.lean::funnel_multidtype_plane_a_and_fp64_plane_b_exact`.
///
/// Used by: `encode_v3_funnel_grid` and `decode_funnel_plane_b_row_raw`.
/// Calls: None.
#[inline]
fn funnel_plane_b_dtype_params(dtype: DtypeCode) -> Option<(u32, u32, i32, u32, u32, u8)> {
    match dtype {
        DtypeCode::BF16 => Some((8, 7, 127, 16, 254, 5)),
        DtypeCode::F16 => Some((5, 10, 15, 16, 30, 5)),
        DtypeCode::F32 => Some((8, 23, 127, 32, 254, 6)),
        DtypeCode::F64 => Some((11, 52, 1023, 64, 2046, 7)),
        _ => None,
    }
}

/// Return `true` when `subfmt` is a supported `ExactFunnel` `Plane-A` swizzled subformat (`{1, 2, 4, 5, 6, 7}`).
///
/// Used by: `payload_has_split3_plane_b`, `encode_v3_funnel_grid`,
/// `decode_funnel_plane_b_row_raw`, and `crate::codec::cascade_selector`.
/// Calls: None.
#[inline]
pub const fn is_supported_funnel_plane_a_subfmt(subfmt: u8) -> bool {
    matches!(
        subfmt,
        TILE_SUBFMT_SPARSE_INT4_2OF4
            | TILE_SUBFMT_DENSE_INT4_WMMA
            | TILE_SUBFMT_SPARSE_FINE_INT4
            | TILE_SUBFMT_SPARSE_INT8_2OF4
            | TILE_SUBFMT_DUAL_S4U4_INT8
            | TILE_SUBFMT_DENSE_INT8
    )
}

/// Compute the exact `Plane-B` bit-width (`lo_b = P_bits - m` when `q8 != 0`, or `w_raw` when `q8 == 0`)
/// implied by a signed `ExactFunnel` `Plane-A` integer `q8` (`-127..=127`, covering both `4`-bit `[-7, 7]` and
/// `8`-bit `[-127, 127]` `Plane-A` subformats).
///
/// Used by: `encode_v3_funnel_grid` and `decode_funnel_plane_b_row_raw`.
/// Calls: `i8::unsigned_abs`, `u32::leading_zeros`.
#[inline]
fn plane_b_residual_bits_for_i8(q8: i8, p_bits: u32, w_raw: u32) -> u32 {
    if q8 == 0 {
        return w_raw;
    }
    let aq = q8.unsigned_abs() as u32;
    let m = 31u32.saturating_sub(aq.leading_zeros()).min(6);
    p_bits - m
}

/// Reconstruct the exact raw IEEE-754 bit pattern (`u64`) from `(q8, e_top, val_bits)` using pure
/// integer bit arithmetic identical to `funnel_multidtype_plane_a_and_fp64_plane_b_exact`.
///
/// Used by: `encode_v3_funnel_grid` and `decode_funnel_plane_b_row_raw`.
/// Calls: `i8::unsigned_abs`, `u32::leading_zeros`.
#[inline]
fn reconstruct_funnel_plane_b_elem_raw(
    q8: i8,
    e_top: u8,
    val_bits: u64,
    e_bits: u32,
    p_bits: u32,
    bias: i32,
    max_normal_exp: u32,
) -> Option<u64> {
    if q8 == 0 {
        return Some(val_bits);
    }
    let aq = q8.unsigned_abs() as u32;
    if aq == 0 || aq > 127 {
        return None;
    }
    let sign = u64::from(q8 < 0);
    let m = 31u32 - aq.leading_zeros();
    let lo_b = p_bits - m;
    let exp_signed = (e_top as i32) - 141 + bias + (m as i32);
    if exp_signed < 1 || (exp_signed as u32) > max_normal_exp {
        return None;
    }
    let exp_ieee = exp_signed as u64;
    let mant = (((aq as u64) & ((1u64 << m) - 1)) << lo_b) | val_bits;
    Some((sign << (e_bits + p_bits)) | (exp_ieee << p_bits) | mant)
}

/// Return `true` when `plane_b_slice` carries the `16`-byte `LSI4_FUNNEL_PLANE_B_RESIDUAL_MAGIC` (`"LPB7"`) header.
///
/// Used by: `payload_has_split3_plane_b`, `decode_funnel_plane_b_row_raw`,
/// `crate::codec::cascade_selector`, and `crate::runtime::plan_binder`.
/// Calls: `u32::from_le_bytes`.
#[inline]
pub fn is_split3_plane_b(plane_b_slice: &[u8]) -> bool {
    plane_b_slice.len() >= 16
        && u32::from_le_bytes([
            plane_b_slice[0],
            plane_b_slice[1],
            plane_b_slice[2],
            plane_b_slice[3],
        ]) == LSI4_FUNNEL_PLANE_B_RESIDUAL_MAGIC
}

/// Return `true` when `payload` is a Version 0.3 multi-plane payload pairing a swizzled `ExactFunnel`
/// `Plane-A` (`subfmt {1, 2, 4, 5, 6, 7}`) with a compact row-indexed (`ENC_SPLIT3_BF16`) `Plane-B`.
///
/// Used by: `crate::runtime::{linear_executor, embedding_executor, funnel_executor}`.
/// Calls: `parse_v3_payload_directory`, `v3_plane_slice`, `parse_swizzled_tile_plane_header`,
/// `is_supported_funnel_plane_a_subfmt`, `is_split3_plane_b`.
pub fn payload_has_split3_plane_b(payload: &[u8]) -> bool {
    let Ok((_hdr, entries)) = parse_v3_payload_directory(payload) else {
        return false;
    };
    let has_swiz_pa = entries.iter().any(|e| {
        (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
            && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
            && (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
            && v3_plane_slice(payload, e)
                .ok()
                .and_then(|s| parse_swizzled_tile_plane_header(s).ok())
                .is_some_and(|sh| {
                    sh.idx_offset == 0 && is_supported_funnel_plane_a_subfmt(sh.subfmt)
                })
    });
    if !has_swiz_pa {
        return false;
    }
    entries.iter().any(|e| {
        (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
            && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
            && (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
            && e.encoding == ENC_SPLIT3_BF16
            && v3_plane_slice(payload, e)
                .ok()
                .is_some_and(is_split3_plane_b)
    })
}

/// Count how many rows in a two-plane `ExactFunnel` payload satisfy the certified runtime Voronoi
/// half-ULP `BF16` skip bound (`2^-9`, or `2^-6` when `0.0 < downstream_alpha <= 2^-3`, certified by
/// `ZeroDivergenceExpDeltaAndFunnel.lean::Dynamic_ExponentSkip_HalfULP_BF16_Absorption_Exact`), while
/// `100%` of exact residual bits remain stored inside `Plane-B` on disk (`Rule #1`).
///
/// Used by: `crate::codec::cascade_selector` (roofline `Pass-3` replay estimation) and unit tests.
/// Calls: `parse_v3_payload_directory`, `v3_plane_slice`, `row_voronoi_plane_b_runtime_skippable`.
pub fn count_voronoi_skippable_funnel_rows(
    payload: &[u8],
    dtype: DtypeCode,
    bitwise_strict: bool,
    downstream_alpha: f32,
) -> usize {
    if bitwise_strict || dtype != DtypeCode::BF16 {
        return 0;
    }
    let Ok((_hdr, entries)) = parse_v3_payload_directory(payload) else {
        return 0;
    };
    let Some(renv) = entries.iter().find(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE) else {
        return 0;
    };
    let Ok(sl) = v3_plane_slice(payload, renv) else {
        return 0;
    };
    let m_rows = sl.len() / 16;
    let mut skippable = 0usize;
    for r in 0..m_rows {
        let base = r * 16;
        let row_l2 = f32::from_le_bytes(sl[base..base + 4].try_into().unwrap()).max(0.0) as f64;
        let res_sq =
            f32::from_le_bytes(sl[base + 12..base + 16].try_into().unwrap()).max(0.0) as f64;
        if row_voronoi_plane_b_runtime_skippable(
            dtype,
            false,
            downstream_alpha,
            res_sq.sqrt(),
            row_l2,
        ) {
            skippable += 1;
        }
    }
    skippable
}

/// Reconstruct one logical row `row` (`[0..k_cols)`) of raw IEEE-754 element bit patterns (`u64`)
/// from a paired swizzled `Plane-A` (`subfmt {1, 2, 4, 5, 6, 7}`) and compact row-indexed
/// `Plane-B` (`plane_b_slice`) across `{BF16, FP16, FP32, FP64}` in `O(k_cols)`.
///
/// Mathematical exactness: Certified by `funnel_multidtype_plane_a_and_fp64_plane_b_exact`
/// (`Rdna4SubformatsAndFunnel.lean`), reading `row_offs[row..=row+1]` relative to `Plane-B[0]`
/// and `1`-byte biased block lengths (`blk_len_bias = 257` for `FP64` `w_raw == 64` in `368..=512 B`,
/// `blk_len_bias = 1` otherwise in `8..=256 B`), unpacking `64` sequential LSB-first `lo_b`-bit residuals.
///
/// Used by: `decode_funnel_plane_b_row_f64` and `decode_funnel_plane_b_into_bytes`.
/// Calls: `funnel_plane_b_dtype_params`, `is_split3_plane_b`, `parse_swizzled_tile_plane_header`,
/// `decode_swizzled_funnel_tile_row_q8_etop`, `plane_b_residual_bits_for_i8`, `reconstruct_funnel_plane_b_elem_raw`.
pub fn decode_funnel_plane_b_row_raw(
    dtype: DtypeCode,
    plane_a_slice: &[u8],
    plane_b_slice: &[u8],
    m_rows: usize,
    k_cols: usize,
    row: usize,
    out_raw: &mut [u64],
) -> Result<(), String> {
    let (e_bits, p_bits, bias, w_raw, max_normal_exp, _) = funnel_plane_b_dtype_params(dtype)
        .ok_or_else(|| format!("unsupported ExactFunnel Plane-B dtype {:?}", dtype))?;
    if m_rows == 0 || k_cols == 0 || k_cols % 64 != 0 || row >= m_rows || out_raw.len() < k_cols {
        return Err("invalid shape/row in decode_funnel_plane_b_row_raw".to_string());
    }
    if !is_split3_plane_b(plane_b_slice) {
        return Err("missing ExactFunnel Plane-B header magic".to_string());
    }
    if plane_b_slice.len() % 4 != 0 {
        return Err("ExactFunnel Plane-B byte length is not 4-byte aligned".to_string());
    }
    let shdr = parse_swizzled_tile_plane_header(plane_a_slice)?;
    if shdr.idx_offset != 0 || !is_supported_funnel_plane_a_subfmt(shdr.subfmt) {
        return Err("invalid swizzled Plane-A header for ExactFunnel Plane-B".to_string());
    }
    let blocks_per_row = k_cols / 64;
    let hdr_m_rows = u32::from_le_bytes([
        plane_b_slice[4],
        plane_b_slice[5],
        plane_b_slice[6],
        plane_b_slice[7],
    ]) as usize;
    let hdr_bpr = u32::from_le_bytes([
        plane_b_slice[8],
        plane_b_slice[9],
        plane_b_slice[10],
        plane_b_slice[11],
    ]) as usize;
    let hdr_reserved = u32::from_le_bytes([
        plane_b_slice[12],
        plane_b_slice[13],
        plane_b_slice[14],
        plane_b_slice[15],
    ]);
    if hdr_m_rows != m_rows || hdr_bpr != blocks_per_row || hdr_reserved != 0 {
        return Err("ExactFunnel Plane-B header shape/reserved mismatch".to_string());
    }
    let total_b64 = m_rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| "ExactFunnel Plane-B total_b64 overflow".to_string())?;
    let blk_len_off = m_rows
        .checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .and_then(|b| b.checked_add(16))
        .ok_or_else(|| "ExactFunnel Plane-B row_offs table overflow".to_string())?;
    let aligned_blk_len = (total_b64
        .checked_add(3)
        .ok_or_else(|| "ExactFunnel Plane-B blk_len_m1 align overflow".to_string())?)
        & !3usize;
    let expected_row0_off = blk_len_off
        .checked_add(aligned_blk_len)
        .ok_or_else(|| "ExactFunnel Plane-B row0 offset overflow".to_string())?;
    if plane_b_slice.len() < expected_row0_off {
        return Err("truncated ExactFunnel Plane-B row_offs or blk_len_m1 table".to_string());
    }
    let row0_off = u32::from_le_bytes(plane_b_slice[16..20].try_into().unwrap()) as usize;
    let end_off_pos = 16 + m_rows * 4;
    let row_m_off =
        u32::from_le_bytes(plane_b_slice[end_off_pos..end_off_pos + 4].try_into().unwrap())
            as usize;
    if row0_off != expected_row0_off || row_m_off != plane_b_slice.len() {
        return Err("corrupt ExactFunnel Plane-B sentinel row offsets".to_string());
    }
    let row_off_pos = 16 + row * 4;
    let row_beg =
        u32::from_le_bytes(plane_b_slice[row_off_pos..row_off_pos + 4].try_into().unwrap())
            as usize;
    let row_end =
        u32::from_le_bytes(plane_b_slice[row_off_pos + 4..row_off_pos + 8].try_into().unwrap())
            as usize;
    if row_beg < row0_off || row_beg > row_end || row_end > plane_b_slice.len() {
        return Err("corrupt ExactFunnel Plane-B row span offsets".to_string());
    }

    let tile_m = row / 16;
    let r = row & 15;
    let blk_len_bias = if w_raw == 64 { 257usize } else { 1usize };
    let min_bit_bytes = if w_raw == 64 { 368usize } else { 8usize };

    let read_u64_clamped = |buf: &[u8], byte_off: usize, limit: usize| -> u64 {
        if byte_off >= limit {
            return 0;
        }
        if byte_off + 8 <= limit {
            u64::from_le_bytes(buf[byte_off..byte_off + 8].try_into().unwrap())
        } else {
            let mut tmp = [0u8; 8];
            let rem = limit - byte_off;
            tmp[..rem].copy_from_slice(&buf[byte_off..limit]);
            u64::from_le_bytes(tmp)
        }
    };

    let mut cb_body_off = row_beg;
    for cb in 0..blocks_per_row {
        let tile_id = tile_m * blocks_per_row + cb;
        if tile_id >= shdr.tile_count as usize {
            return Err("ExactFunnel tile_id out of Plane-A range".to_string());
        }
        let (q_row, e_top) = decode_swizzled_funnel_tile_row_q8_etop(&shdr, plane_a_slice, tile_id, r)?;

        let blk64 = row * blocks_per_row + cb;
        let bit_bytes = (plane_b_slice[blk_len_off + blk64] as usize) + blk_len_bias;
        let blk_end = cb_body_off
            .checked_add(bit_bytes)
            .ok_or_else(|| "ExactFunnel Plane-B block offset overflow".to_string())?;
        if bit_bytes < min_bit_bytes || blk_end > row_end {
            return Err("corrupt ExactFunnel Plane-B blk_len_m1 or row bitstream bounds".to_string());
        }

        let mut bit_pos = 0usize;
        for j in 0..64usize {
            let q8 = q_row[j];
            let bw = plane_b_residual_bits_for_i8(q8, p_bits, w_raw);
            let byte_p = cb_body_off + (bit_pos >> 3);
            let sh_b = (bit_pos & 7) as u32;
            let lo64 = read_u64_clamped(plane_b_slice, byte_p, blk_end) as u128;
            let hi8 = if byte_p + 8 < blk_end {
                plane_b_slice[byte_p + 8] as u128
            } else {
                0u128
            };
            let shifted = (lo64 | (hi8 << 64)) >> sh_b;
            let val_bits = if bw >= 64 {
                shifted as u64
            } else {
                (shifted as u64) & ((1u64 << bw) - 1)
            };
            let raw = reconstruct_funnel_plane_b_elem_raw(
                q8,
                e_top,
                val_bits,
                e_bits,
                p_bits,
                bias,
                max_normal_exp,
            )
            .ok_or_else(|| "corrupt ExactFunnel Plane-B reconstructed exponent".to_string())?;
            out_raw[cb * 64 + j] = raw;
            bit_pos += bw as usize;
        }
        if bit_pos.div_ceil(8) != bit_bytes {
            return Err("ExactFunnel Plane-B blk_len_m1 mismatch against decoded bit-width sum".to_string());
        }
        cb_body_off = blk_end;
    }
    if row + 1 < m_rows {
        if cb_body_off != row_end {
            return Err("ExactFunnel Plane-B non-contiguous row bitstream boundary".to_string());
        }
    } else if row_end - cb_body_off >= 4 {
        return Err("ExactFunnel Plane-B excessive tail alignment padding".to_string());
    }
    Ok(())
}

/// Reconstruct one logical row `row` (`[0..k_cols)`) of `f64` weights from a paired swizzled
/// `Plane-A` and compact row-indexed `Plane-B` in `O(k_cols)`.
///
/// Used by: `crate::runtime::{linear_executor, embedding_executor}`.
/// Calls: `decode_funnel_plane_b_row_raw`, `raw_elem_to_f64`.
pub fn decode_funnel_plane_b_row_f64(
    dtype: DtypeCode,
    plane_a_slice: &[u8],
    plane_b_slice: &[u8],
    m_rows: usize,
    k_cols: usize,
    row: usize,
    out_f64: &mut [f64],
) -> Result<(), String> {
    if out_f64.len() < k_cols {
        return Err("out_f64 buffer too small in decode_funnel_plane_b_row_f64".to_string());
    }
    let mut raw_row = vec![0u64; k_cols];
    decode_funnel_plane_b_row_raw(
        dtype,
        plane_a_slice,
        plane_b_slice,
        m_rows,
        k_cols,
        row,
        &mut raw_row,
    )?;
    for c in 0..k_cols {
        out_f64[c] = raw_elem_to_f64(dtype, raw_row[c]);
    }
    Ok(())
}

/// Reconstruct all `m_rows * k_cols` raw IEEE-754 bytes from a paired swizzled `Plane-A`
/// and compact row-indexed `Plane-B` with `0`-bit loss (including `-0.0` and subnormals).
///
/// Used by: `crate::codec::cascade_selector::decode_bitlock_v3_inner`.
/// Calls: `decode_funnel_plane_b_row_raw`, `write_raw_elem_u64`.
pub fn decode_funnel_plane_b_into_bytes(
    dtype: DtypeCode,
    plane_a_slice: &[u8],
    plane_b_slice: &[u8],
    m_rows: usize,
    k_cols: usize,
    total_elems: usize,
    out_bytes: &mut [u8],
) -> Result<(), String> {
    let mut raw_row = vec![0u64; k_cols];
    for r in 0..m_rows {
        decode_funnel_plane_b_row_raw(
            dtype,
            plane_a_slice,
            plane_b_slice,
            m_rows,
            k_cols,
            r,
            &mut raw_row,
        )?;
        let base = r * k_cols;
        for c in 0..k_cols {
            let idx = base + c;
            if idx >= total_elems {
                break;
            }
            write_raw_elem_u64(dtype, out_bytes, idx, raw_row[c]);
        }
    }
    Ok(())
}

/// Encode a large (`m_rows >= 1024`, `m_rows % 16 == 0`, `k_cols % 64 == 0`) floating-point
/// `ExactFunnel` or dense `2D` matrix (`BF16`, `FP16`, `FP32`, or `FP64`) into a single `[16 x 64]`
/// Wave32-swizzled `Plane-A` (`subfmt_a in {1, 2, 4, 5, 6, 7}`) paired with a compact row-indexed
/// variable-width (`ENC_SPLIT3_BF16`) `Plane-B` placed strictly at the physical tail after
/// `RowEnvelope`, `W_SUM`, and zero-copy `Lsi4GpuExecMeta` (`cand_payload.len() < native_bytes`).
///
/// Mathematical exactness (`Rdna4SubformatsAndFunnel.lean::funnel_multidtype_plane_a_and_fp64_plane_b_exact`):
/// 1. Unified `EXP8_16` `exp_bias = 141`: `e_top = ((mx_exp - bias) + (141 - max_m)).clamp(1, 254)`
///    (`max_m = 2` / `+139` / `1 <= |q_a| <= 7` for `4`-bit `subfmt {1, 2}`, `max_m = 6` / `+135` /
///    `1 <= |q_a| <= 127` for `8`-bit `subfmt {4, 5, 6, 7}`, with `TILE_SCALE_BF16_PAIR_16` `sc_hi = 16 * sc_lo`
///    and `e_top in 15..=250` on `subfmt 4`).
/// 2. Every candidate `q_a != 0` (including after top-2 magnitude quad selection on `2:4` sparse
///    `subfmt {1, 4, 5}`) is verified against `reconstruct_funnel_plane_b_elem_raw == Some(raw)`;
///    any dropped or out-of-window lane sets `q_a = 0` and stores its full `w_raw` bits in `Plane-B`.
/// 3. Each `64`-column block stores `1`-byte biased byte length `(bit_bytes - blk_len_bias)`
///    (`blk_len_bias = 257` for `FP64` `w_raw == 64` in `368..=512 B`, `1` otherwise in `8..=256 B`).
///
/// Used by: `try_encode_v3_funnel_grid_default_subfmts`, `try_encode_v3_two_plane_funnel_grid`, and tests.
/// Calls: `funnel_plane_b_dtype_params`, `is_supported_funnel_plane_a_subfmt`, `read_raw_elem_u64`,
/// `raw_elem_to_f64`, `reconstruct_funnel_plane_b_elem_raw`, `peel_signed_coarse_plus_s4`,
/// `pack_swizzled_funnel_plane_a_tile`, `write_swizzled_plane_logical_dims`, `assemble_v3_payload`,
/// `compute_scale_folded_row_err_next_up`, `try_attach_gpu_exec_meta_to_payload`.
pub fn encode_v3_funnel_grid(
    spec: &BitLockV3EncodeSpec,
    eff_mode: AccuracyMode,
    work_buf: &[u8],
    m_rows: usize,
    k_cols: usize,
    subfmt_a: u8,
) -> Result<Option<BitLockV3Encoded>, String> {
    if spec.tied_embed_lm_head {
        return Ok(None);
    }
    let dtype = spec.native_dtype;
    let Some((e_bits, p_bits, bias, w_raw, max_normal_exp, float_tier_u8)) =
        funnel_plane_b_dtype_params(dtype)
    else {
        return Ok(None);
    };
    if !is_supported_funnel_plane_a_subfmt(subfmt_a) {
        return Ok(None);
    }
    let (
        pa_tier,
        pa_elem_dt,
        pa_enc,
        weight_slice_count,
        aux_stride_64,
        scale_fmt,
        max_m,
        max_pos_qa,
    ) = match subfmt_a {
        TILE_SUBFMT_SPARSE_INT4_2OF4 => (
            QuantTierV3::T1Sparse2of4,
            DtypeCode::I4,
            ENC_SPARSE_2OF4,
            1u8,
            2u8,
            TILE_SCALE_EXP8_16,
            2i32,
            7i8,
        ),
        TILE_SUBFMT_DENSE_INT4_WMMA => (
            QuantTierV3::T2H64Slice1OrFp4,
            DtypeCode::I4,
            ENC_MULTI_SLICE_INT4,
            2u8,
            0u8,
            TILE_SCALE_EXP8_16,
            2i32,
            7i8,
        ),
        TILE_SUBFMT_SPARSE_FINE_INT4 => (
            QuantTierV3::T3H64FineSlice,
            DtypeCode::I4,
            ENC_FINE_SLICE_2OF4,
            3u8,
            2u8,
            TILE_SCALE_BF16_PAIR_16,
            6i32,
            119i8,
        ),
        TILE_SUBFMT_SPARSE_INT8_2OF4 => (
            QuantTierV3::T4H64DualInt4Or8Bit,
            DtypeCode::I8,
            ENC_SWIZZLED_INT8,
            2u8,
            2u8,
            TILE_SCALE_EXP8_16,
            6i32,
            127i8,
        ),
        TILE_SUBFMT_DUAL_S4U4_INT8 => (
            QuantTierV3::T4H64DualInt4Or8Bit,
            DtypeCode::I4,
            ENC_MULTI_SLICE_INT4,
            4u8,
            0u8,
            TILE_SCALE_EXP8_16,
            6i32,
            127i8,
        ),
        _ => (
            QuantTierV3::T4H64DualInt4Or8Bit,
            DtypeCode::I8,
            ENC_SWIZZLED_INT8,
            4u8,
            0u8,
            TILE_SCALE_EXP8_16,
            6i32,
            127i8,
        ),
    };
    if !spec
        .disabled_dtypes
        .allows_swizzled_subfmt(subfmt_a, pa_elem_dt as u8)
    {
        return Ok(None);
    }
    if m_rows < 16 || m_rows % 16 != 0 || k_cols < 64 || k_cols % 64 != 0 {
        return Ok(None);
    }
    let native_bytes = work_buf.len();
    let blocks_per_row = k_cols / 64;
    let total_b64 = m_rows * blocks_per_row;
    let tiles_m = m_rows / 16;
    let total_tiles = tiles_m * blocks_per_row;
    let e_mask = (1u64 << e_bits) - 1;
    let p_mask = (1u64 << p_bits) - 1;
    let need_wsum = (spec.companion_flags & DESC_FLAG_HAS_QZEROS) != 0;

    let weight_slice_stride = (weight_slice_count as usize) * 256;
    let aux_stride = (aux_stride_64 as usize) * 64;
    let sc_stride = tile_scale_stride_bytes(scale_fmt);
    let weight_slice_offset = 256usize;
    let weight_slice_len = total_tiles * weight_slice_stride;
    let aux_offset = weight_slice_offset + weight_slice_len;
    let aux_len = total_tiles * aux_stride;
    let scale_offset = aux_offset + aux_len;
    let scale_len = total_tiles * sc_stride;
    let pa_total_len = scale_offset + scale_len;
    if pa_total_len >= native_bytes {
        return Ok(None);
    }

    let mut pdata_a = vec![0u8; pa_total_len];
    let shdr = SwizzledTilePlaneHeader {
        magic: V3_TILE_PLANE_MAGIC,
        subfmt: subfmt_a,
        scale_fmt,
        weight_slice_count,
        aux_stride_64,
        tile_count: total_tiles as u32,
        blocks_per_row: blocks_per_row as u32,
        weight_slice_offset: weight_slice_offset as u32,
        scale_offset: scale_offset as u32,
        aux_offset: aux_offset as u32,
        idx_offset: 0,
    };
    pdata_a[..core::mem::size_of::<SwizzledTilePlaneHeader>()]
        .copy_from_slice(bytemuck::bytes_of(&shdr));
    write_swizzled_plane_logical_dims(&mut pdata_a, m_rows as u32, k_cols as u32);

    let blk_len_off = 16usize.saturating_add((m_rows + 1) * 4);
    let aligned_blk_len = (total_b64.saturating_add(3)) & !3usize;
    let pb_row0_off = blk_len_off.saturating_add(aligned_blk_len);
    if pb_row0_off >= native_bytes || pb_row0_off > u32::MAX as usize {
        return Ok(None);
    }
    let mut pb_data = Vec::with_capacity((native_bytes / 2).max(pb_row0_off + 64));
    pb_data.resize(pb_row0_off, 0u8);
    pb_data[0..4].copy_from_slice(&LSI4_FUNNEL_PLANE_B_RESIDUAL_MAGIC.to_le_bytes());
    pb_data[4..8].copy_from_slice(&(m_rows as u32).to_le_bytes());
    pb_data[8..12].copy_from_slice(&(blocks_per_row as u32).to_le_bytes());
    pb_data[12..16].copy_from_slice(&0u32.to_le_bytes());
    let mut pb_row_offs = vec![0u32; m_rows + 1];

    let mut row_l2_sq = vec![0.0f64; m_rows];
    let mut row_l24_acc = vec![0.0f64; m_rows];
    let mut row_diff_sq = vec![0.0f64; m_rows];
    let mut row_wa_sq = vec![0.0f64; m_rows];
    let mut block_w_sums = if need_wsum {
        vec![0.0f32; total_b64]
    } else {
        Vec::new()
    };

    let mut tile_q8_buf = vec![[[0i8; 64]; 16]; blocks_per_row];
    let mut tile_etop_buf = vec![[0u8; 16]; blocks_per_row];
    let max_aq: u32 = if max_m == 2 { 7u32 } else { 127u32 };
    let etop_offset: i32 = 141 - max_m;
    let (etop_lo, etop_hi) = if subfmt_a == TILE_SUBFMT_SPARSE_FINE_INT4 {
        (15i32, 250i32)
    } else {
        (1i32, 254i32)
    };
    let blk_len_bias = if w_raw == 64 { 257usize } else { 1usize };

    for tm in 0..tiles_m {
        for r in 0..16usize {
            let row = tm * 16 + r;
            if pb_data.len() > u32::MAX as usize {
                return Ok(None);
            }
            pb_row_offs[row] = pb_data.len() as u32;
            for cb in 0..blocks_per_row {
                let blk64 = row * blocks_per_row + cb;
                let base_elem = blk64 * 64;
                let mut raw64 = [0u64; 64];
                let mut vals64 = [0.0f64; 64];
                let mut max_norm_exp: Option<i32> = None;
                let mut ws = 0.0f64;

                for j in 0..64usize {
                    let raw = read_raw_elem_u64(dtype, work_buf, base_elem + j);
                    let vf = raw_elem_to_f64(dtype, raw);
                    if !vf.is_finite() {
                        return Ok(None);
                    }
                    if vf != 0.0 {
                        row_l2_sq[row] += vf * vf;
                        row_l24_acc[row] += vf * vf * vf * vf;
                        ws += vf;
                    }
                    if raw != 0 {
                        let exp = ((raw >> p_bits) & e_mask) as u32;
                        if exp >= 1 && exp <= max_normal_exp {
                            let ei = exp as i32;
                            max_norm_exp = Some(max_norm_exp.map_or(ei, |cur| cur.max(ei)));
                        }
                    }
                    raw64[j] = raw;
                    vals64[j] = vf;
                }
                if need_wsum {
                    block_w_sums[blk64] = ws as f32;
                }

                let e_top: u8 = match max_norm_exp {
                    Some(mx_exp) => ((mx_exp - bias) + etop_offset).clamp(etop_lo, etop_hi) as u8,
                    None => 0u8,
                };
                let scale_a = if e_top == 0 {
                    0.0f64
                } else {
                    2.0_f64.powi((e_top as i32) - 141)
                };
                tile_etop_buf[cb][r] = e_top;

                let mut q8_signed = [0i8; 64];
                let mut pb_vals = [0u64; 64];
                let mut pb_widths = [0u8; 64];

                for j in 0..64usize {
                    let raw = raw64[j];
                    let mut chosen_q8: i8 = 0;
                    let mut chosen_val: u64 = raw;
                    let mut chosen_bw: u32 = w_raw;

                    if e_top != 0 && raw != 0 {
                        let sign = ((raw >> (e_bits + p_bits)) & 1) as u32;
                        let exp = ((raw >> p_bits) & e_mask) as u32;
                        let mant = raw & p_mask;
                        if exp >= 1 && exp <= max_normal_exp {
                            let m_signed = (exp as i32) - bias - ((e_top as i32) - 141);
                            if (0..=max_m).contains(&m_signed) {
                                let m = m_signed as u32;
                                let lo_b = p_bits - m;
                                let aq = (1u32 << m) | ((mant >> lo_b) as u32);
                                if (1..=max_aq).contains(&aq) {
                                    let cand_q8 = if sign != 0 { -(aq as i8) } else { aq as i8 };
                                    if cand_q8 <= max_pos_qa {
                                        let cand_val = mant & ((1u64 << lo_b) - 1);
                                        if reconstruct_funnel_plane_b_elem_raw(
                                            cand_q8,
                                            e_top,
                                            cand_val,
                                            e_bits,
                                            p_bits,
                                            bias,
                                            max_normal_exp,
                                        ) == Some(raw)
                                        {
                                            chosen_q8 = cand_q8;
                                            chosen_val = cand_val;
                                            chosen_bw = lo_b;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    q8_signed[j] = chosen_q8;
                    pb_vals[j] = chosen_val;
                    pb_widths[j] = chosen_bw as u8;
                }

                // Enforce `2:4` structured sparsity per 4-column quad on `subfmt {1, 4, 5}`,
                // dropping excess active lanes cleanly to `q_a = 0` (`bw = w_raw` in `Plane-B`).
                if matches!(
                    subfmt_a,
                    TILE_SUBFMT_SPARSE_INT4_2OF4
                        | TILE_SUBFMT_SPARSE_FINE_INT4
                        | TILE_SUBFMT_SPARSE_INT8_2OF4
                ) {
                    for q in 0..16usize {
                        let qb = q * 4;
                        let mut active_lanes: Vec<(usize, f64)> = Vec::with_capacity(4);
                        for l in 0..4usize {
                            let is_active = if subfmt_a == TILE_SUBFMT_SPARSE_FINE_INT4 {
                                let (_, lo_s4) =
                                    peel_signed_coarse_plus_s4(q8_signed[qb + l] as i32);
                                lo_s4 != 0
                            } else {
                                q8_signed[qb + l] != 0
                            };
                            if is_active {
                                active_lanes.push((l, vals64[qb + l].abs()));
                            }
                        }
                        if active_lanes.len() > 2 {
                            active_lanes.sort_by(|a, b| {
                                b.1.partial_cmp(&a.1)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                                    .then_with(|| a.0.cmp(&b.0))
                            });
                            for &(drop_l, _) in &active_lanes[2..] {
                                let j = qb + drop_l;
                                q8_signed[j] = 0;
                                pb_vals[j] = raw64[j];
                                pb_widths[j] = w_raw as u8;
                            }
                        }
                    }
                }

                for j in 0..64usize {
                    let chosen_q8 = q8_signed[j];
                    debug_assert_eq!(
                        pb_widths[j] as u32,
                        plane_b_residual_bits_for_i8(chosen_q8, p_bits, w_raw)
                    );
                    let w_a = if chosen_q8 == 0 || e_top == 0 {
                        0.0f64
                    } else {
                        (chosen_q8 as f64) * scale_a
                    };
                    let diff = vals64[j] - w_a;
                    row_diff_sq[row] += diff * diff;
                    row_wa_sq[row] += w_a * w_a;
                }

                tile_q8_buf[cb][r] = q8_signed;

                let total_bits: usize = pb_widths.iter().map(|&b| b as usize).sum();
                let bit_bytes = total_bits.div_ceil(8);
                debug_assert!(
                    bit_bytes >= blk_len_bias && bit_bytes - blk_len_bias <= u8::MAX as usize
                );
                pb_data[blk_len_off + blk64] = (bit_bytes - blk_len_bias) as u8;

                let body_start = pb_data.len();
                let Some(body_end) = body_start.checked_add(bit_bytes) else {
                    return Ok(None);
                };
                if body_end > u32::MAX as usize {
                    return Ok(None);
                }
                pb_data.resize(body_end, 0u8);

                let bits_slice = &mut pb_data[body_start..body_end];
                let mut bit_pos = 0usize;
                for j in 0..64usize {
                    let bw = pb_widths[j] as usize;
                    let v = if bw >= 64 {
                        pb_vals[j] as u128
                    } else {
                        (pb_vals[j] & ((1u64 << bw) - 1)) as u128
                    };
                    let byte_idx = bit_pos >> 3;
                    let sh = bit_pos & 7;
                    let shifted = v << sh;
                    let n_write = (sh + bw).div_ceil(8);
                    for bi in 0..n_write {
                        bits_slice[byte_idx + bi] |= ((shifted >> (bi * 8)) & 0xFF) as u8;
                    }
                    bit_pos += bw;
                }
            }
        }

        for cb in 0..blocks_per_row {
            let tile_id = tm * blocks_per_row + cb;
            pack_swizzled_funnel_plane_a_tile(
                &shdr,
                &mut pdata_a,
                tile_id,
                &tile_q8_buf[cb],
                &tile_etop_buf[cb],
            )?;
        }
    }

    let tail_pad = (4 - (pb_data.len() & 3)) & 3;
    if pb_data.len().saturating_add(tail_pad) > u32::MAX as usize {
        return Ok(None);
    }
    if tail_pad > 0 {
        pb_data.resize(pb_data.len() + tail_pad, 0u8);
    }
    pb_row_offs[m_rows] = pb_data.len() as u32;
    for (ri, &off) in pb_row_offs.iter().enumerate() {
        let pos = 16 + ri * 4;
        pb_data[pos..pos + 4].copy_from_slice(&off.to_le_bytes());
    }

    if pa_total_len.saturating_add(pb_data.len()) >= native_bytes {
        return Ok(None);
    }

    let u_f32 = 5.960_464_477_539_063e-8_f64;
    let ku = (k_cols as f64) * u_f32;
    let gamma_k = ku / (1.0 - ku).max(0.5);

    let mut row_env_plane = Vec::with_capacity(m_rows * 16);
    let mut row_err_l2_f64 = Vec::with_capacity(m_rows);
    for r in 0..m_rows {
        let row_l2 = row_l2_sq[r].sqrt() as f32;
        let w_l24 = row_l24_acc[r].powf(0.25) as f32;
        let ew_l24 = (0.353_553_390_593_273_8_f64 * (w_l24 as f64)) as f32;
        let total_err_l2 =
            row_diff_sq[r].sqrt() + (2.0 * gamma_k + 4.0 * u_f32) * row_wa_sq[r].sqrt();
        row_err_l2_f64.push(total_err_l2);
        let res_sq = if total_err_l2 == 0.0 {
            0.0f32
        } else {
            ((total_err_l2 * total_err_l2) as f32).next_up().next_up()
        };
        row_env_plane.extend_from_slice(&row_l2.to_le_bytes());
        row_env_plane.extend_from_slice(&w_l24.to_le_bytes());
        row_env_plane.extend_from_slice(&ew_l24.to_le_bytes());
        row_env_plane.extend_from_slice(&res_sq.to_le_bytes());
    }

    let pb_bytes_padded = (pb_data.len() + pad8(pb_data.len())) as u64;
    let float_tier = QuantTierV3::from_u8(float_tier_u8).unwrap_or(QuantTierV3::T5Bf16OrFp16);
    let tier_mask: u8 = (1u8 << (pa_tier as u8)) | (1u8 << float_tier_u8);
    let mut stats = QuantTierV3Stats::default();
    stats.native_bytes = native_bytes as u64;
    stats.total_blocks = total_b64 as u64;
    stats.total_elements = (m_rows * k_cols) as u64;
    stats.tier_blocks[float_tier as usize] = total_b64 as u64;
    stats.tier_elements[float_tier as usize] = (m_rows * k_cols) as u64;
    stats.tier_bytes[float_tier as usize] = (pa_total_len + pb_data.len()) as u64;

    let mut planes = Vec::with_capacity(4);
    planes.push(PlaneBuild {
        tier_id: pa_tier as u8,
        plane_flags: PLANE_FLAG_SWIZZLED_EVEN_ODD,
        elem_dtype: pa_elem_dt as u8,
        encoding: pa_enc,
        elem_count: (total_tiles * 1024) as u32,
        data: pdata_a,
    });
    planes.push(PlaneBuild {
        tier_id: PLANE_TIER_ROW_ENVELOPE,
        plane_flags: PLANE_FLAG_SIDEBAND,
        elem_dtype: DtypeCode::F32 as u8,
        encoding: ENC_ROW_ENVELOPE,
        elem_count: m_rows as u32,
        data: row_env_plane,
    });

    let mut desc_flags =
        spec.companion_flags | DESC_FLAG_EVEN_ODD_SINGLEBUF | DESC_FLAG_HAS_SIMHASH_FUNNEL;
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
    if need_wsum {
        let mut ws_data = Vec::with_capacity(total_b64 * 4);
        for &ws in &block_w_sums {
            ws_data.extend_from_slice(&ws.to_bits().to_le_bytes());
        }
        planes.push(PlaneBuild {
            tier_id: PLANE_TIER_W_SUM,
            plane_flags: PLANE_FLAG_SIDEBAND,
            elem_dtype: DtypeCode::F32 as u8,
            encoding: ENC_STATIC_W_SUM,
            elem_count: total_b64 as u32,
            data: ws_data,
        });
        desc_flags |= DESC_FLAG_HAS_W_SUM;
    }
    planes.push(PlaneBuild {
        tier_id: float_tier_u8,
        plane_flags: PLANE_FLAG_PLANE_B | PLANE_FLAG_NATIVE_REMAINDER,
        elem_dtype: dtype as u8,
        encoding: ENC_SPLIT3_BF16,
        elem_count: (total_b64 * 64) as u32,
        data: pb_data,
    });

    let mut cand_payload = assemble_v3_payload(64, 0x0002, planes);
    if cand_payload.len() >= native_bytes {
        return Ok(None);
    }

    let opt_row_scales: Option<Vec<f64>> =
        spec.optional_scales_bytes.as_ref().and_then(|sc_bytes| {
            let sdt = spec.optional_scales_dtype.unwrap_or(DtypeCode::F32);
            let ew = sdt.elem_byte_width().max(1);
            let n_sc = sc_bytes.len() / ew;
            if n_sc == 0 || n_sc % m_rows != 0 {
                return None;
            }
            let cols_per_row = n_sc / m_rows;
            let mut v = Vec::with_capacity(m_rows);
            for r in 0..m_rows {
                let mut mx = 0.0f64;
                for c in 0..cols_per_row {
                    let raw = read_raw_elem_u64(sdt, sc_bytes, r * cols_per_row + c);
                    mx = mx.max(raw_elem_to_f64(sdt, raw).abs());
                }
                v.push(mx);
            }
            Some(v)
        });
    let row_err_next_up = compute_scale_folded_row_err_next_up(
        &row_err_l2_f64,
        spec.tensor_scale_secondary,
        opt_row_scales.as_deref(),
    );
    let mut cand_desc = TensorRuntimeDesc {
        magic_ver: LSI4_DESC_MAGIC_V3,
        role: spec.role as u8,
        native_dtype: dtype as u8,
        transform_kind: TransformKind::None as u8,
        encoding_variant: EncodingVariant::BitAlignedOctave2of4Clz as u8,
        accuracy_mode: eff_mode as u8,
        residency_hint: ResidencyHint::VramHotPlaneA as u8,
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
        planes_byte_len: cand_payload.len() as u64,
    };
    let extra = GpuExecMetaExtraInputs {
        row_err_next_up: Some(&row_err_next_up),
        ..Default::default()
    };
    let Some(with_meta) = try_attach_gpu_exec_meta_to_payload(
        &cand_payload,
        &cand_desc,
        spec.activation_dtype,
        m_rows,
        k_cols,
        native_bytes,
        false,
        &extra,
    )?
    else {
        return Ok(None);
    };
    cand_payload = with_meta;
    stats.stored_bytes = cand_payload.len() as u64;
    cand_desc.planes_byte_len = cand_payload.len() as u64;
    let pa_bytes = (cand_payload.len() as u64).saturating_sub(pb_bytes_padded);
    let legacy_stats = stats.to_legacy_stats(dtype == DtypeCode::F64);
    Ok(Some(BitLockV3Encoded {
        desc: cand_desc,
        payload: cand_payload,
        tier_stats: stats,
        legacy_tier_stats: legacy_stats,
        passthrough_preferred: false,
        plane_a_bytes_est: pa_bytes,
    }))
}

/// Default wrapper around `encode_v3_funnel_grid` for `m_rows >= 1024`
/// untied vocabulary heads (`!spec.tied_embed_lm_head` across `BF16`, `FP16`, `FP32`, and `FP64`)
/// and dense `2D` projections (`subfmt {1, 2, 4, 5, 6, 7}`).
///
/// Used by: `try_encode_v3_two_plane_funnel_grid`.
/// Calls: `encode_v3_funnel_grid`.
fn try_encode_v3_funnel_grid_default_subfmts(
    spec: &BitLockV3EncodeSpec,
    eff_mode: AccuracyMode,
    work_buf: &[u8],
    m_rows: usize,
    k_cols: usize,
) -> Result<Option<BitLockV3Encoded>, String> {
    let min_funnel_m =
        if spec.role == crate::codec::descriptor_types::TensorRole::LinearWeight2D {
            256usize
        } else {
            1024usize
        };
    if m_rows < min_funnel_m || spec.tied_embed_lm_head {
        return Ok(None);
    }
    if spec.disabled_dtypes.allows_dtype_code(DtypeCode::I8) {
        return encode_v3_funnel_grid(
            spec,
            eff_mode,
            work_buf,
            m_rows,
            k_cols,
            TILE_SUBFMT_DENSE_INT8,
        );
    }
    if spec.role != crate::codec::descriptor_types::TensorRole::EmbedOrTiedLmHead {
        for sf in [
            TILE_SUBFMT_DUAL_S4U4_INT8,
            TILE_SUBFMT_SPARSE_FINE_INT4,
            TILE_SUBFMT_DENSE_INT4_WMMA,
            TILE_SUBFMT_SPARSE_INT4_2OF4,
        ] {
            if let Some(enc) =
                encode_v3_funnel_grid(spec, eff_mode, work_buf, m_rows, k_cols, sf)?
            {
                return Ok(Some(enc));
            }
        }
    }
    Ok(None)
}

/// Attempt Version 0.3 Two-Plane `ExactFunnel` (`ENC_SPLIT3_BF16` + upward-rounded `PLANE_TIER_ROW_ENVELOPE`)
/// encoding for `[m_rows, k_cols]` (`k_cols % 64 == 0`) floating-point embedding / `lm_head` / `2D` matrices
/// (`BF16`, `FP16`, `FP32`, `FP64`), returning `Ok(None)` if non-finite values are present or if total
/// bytes do not shrink `work_buf.len()`.
///
/// Mathematical exactness: Evaluates `[16 x 64]` Wave32-swizzled `Plane-B` on large (`m_rows >= 1024 && m_rows % 16 == 0`)
/// untied (`!spec.tied_embed_lm_head`) vocabulary heads and dense `2D` projections (`>= 1,024`-row non-`FP64`
/// `tied_embed_lm_head` tables route to `[16 x 64]` swizzled Wave32 tiles in `cascade_selector.rs` for
/// `100%` GPU-resident `embed_gather` + Matrix-Core `lm_head` on locked HIP and Vulkan, while `< 1,024`-row and
/// `FP64` heads use `ENC_SPLIT3_BF16` block-64 `ExactFunnel`),
/// placing `Plane-B` strictly at the physical tail and storing `res_sq` rounded strictly upward twice
/// (`next_up().next_up()`) so `FP32` GPU pruning never underestimates row error.
///
/// Used by: `crate::codec::cascade_selector::encode_bitlock_v3`.
/// Calls: `try_encode_v3_funnel_grid_default_subfmts`, `float_exp_delta_params`, `QuantTierV3::from_u8`,
/// `read_raw_elem_u64`, `raw_elem_to_f64`, `encode_exp_delta_two_plane_with_de_bits`,
/// `try_encode_exp_delta_two_plane_block64`, `pack_indexed_tier_plane`, `pad8`, `assemble_v3_payload`.
pub(crate) fn try_encode_v3_two_plane_funnel_grid(
    spec: &BitLockV3EncodeSpec,
    eff_mode: AccuracyMode,
    work_buf: &[u8],
    m_rows: usize,
    k_cols: usize,
) -> Result<Option<BitLockV3Encoded>, String> {
    let dtype = spec.native_dtype;
    let min_funnel_m =
        if spec.role == crate::codec::descriptor_types::TensorRole::LinearWeight2D {
            256usize
        } else {
            1024usize
        };
    if !spec.tied_embed_lm_head
        && m_rows >= min_funnel_m
        && m_rows % 16 == 0
        && k_cols >= 64
        && k_cols % 64 == 0
        && matches!(
            dtype,
            DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32 | DtypeCode::F64
        )
    {
        if spec.role == crate::codec::descriptor_types::TensorRole::EmbedOrTiedLmHead
            && !spec.disabled_dtypes.allows_dtype_code(DtypeCode::I8)
        {
            return Ok(None);
        }
        if let Some(funnel_enc) =
            try_encode_v3_funnel_grid_default_subfmts(spec, eff_mode, work_buf, m_rows, k_cols)?
        {
            return Ok(Some(funnel_enc));
        }
    }
    let Some((_, p_bits, _, _, float_tier_u8)) = float_exp_delta_params(dtype) else {
        return Ok(None);
    };
    let float_tier = QuantTierV3::from_u8(float_tier_u8).unwrap_or(QuantTierV3::T5Bf16OrFp16);
    let native_bytes = work_buf.len();
    let num_blocks = (m_rows * k_cols) / 64;
    let blocks_per_row = k_cols / 64;

    let mut all_raw = vec![[0u64; 64]; num_blocks];
    let mut all_vals = vec![[0.0f64; 64]; num_blocks];
    let mut all_zero_blk = vec![false; num_blocks];
    let mut row_l2_sq = vec![0.0f64; m_rows];
    let mut row_l24_acc = vec![0.0f64; m_rows];
    let mut block_w_sums = vec![0.0f32; num_blocks];
    let mut can_uniform_de3 = num_blocks > 0;
    let mut can_uniform_de4 = num_blocks > 0;

    for blk in 0..num_blocks {
        let row = blk / blocks_per_row;
        let base = blk * 64;
        let mut z = true;
        let mut ws = 0.0f64;
        for j in 0..64 {
            let r = read_raw_elem_u64(dtype, work_buf, base + j);
            let vf = raw_elem_to_f64(dtype, r);
            if !vf.is_finite() {
                return Ok(None);
            }
            if r != 0 {
                z = false;
            }
            if vf != 0.0 {
                row_l2_sq[row] += vf * vf;
                row_l24_acc[row] += vf * vf * vf * vf;
                ws += vf;
            }
            all_raw[blk][j] = r;
            all_vals[blk][j] = vf;
        }
        all_zero_blk[blk] = z;
        block_w_sums[blk] = ws as f32;
        if can_uniform_de3 || can_uniform_de4 {
            let (f3, f4) = exp_delta_block64_maskless_fits(dtype, &all_raw[blk]);
            can_uniform_de3 &= f3;
            can_uniform_de4 &= f4;
        }
    }

    let u_f32 = 5.960_464_477_539_063e-8_f64;
    let ku = (k_cols as f64) * u_f32;
    let gamma_k = ku / (1.0 - ku).max(0.5);
    let need_wsum = (spec.companion_flags & DESC_FLAG_HAS_QZEROS) != 0;

    let build_candidate = |force_de_bits: Option<u32>| -> Option<(
        Vec<u8>,
        QuantTierV3Stats,
        u8,
        u16,
        u64,
        Vec<f64>,
    )> {
        let mut row_diff_sq = vec![0.0f64; m_rows];
        let mut row_wa_mid_sq = vec![0.0f64; m_rows];
        let mut stats = QuantTierV3Stats::default();
            stats.native_bytes = native_bytes as u64;
            let mut tier_mask: u8 = 0;
            let mut planes = Vec::with_capacity(4);
            let pb_flags_base = PLANE_FLAG_PLANE_B | PLANE_FLAG_NATIVE_REMAINDER;
            let pb_bytes_padded: u64;
            let is_uniform_ab: bool;
            let tail_plane_b: PlaneBuild;

            if let Some(de_b) = force_de_bits {
                let hi_m = 7 - de_b;
                let lo_m = (p_bits - hi_m) as usize;
                let sa = 68usize;
                let sb = (64 * lo_m).div_ceil(8);
                let mut flat_a = Vec::with_capacity(num_blocks * sa);
                let mut flat_b = Vec::with_capacity(num_blocks * sb);
                let blen = (sa + sb) as u64;
                for blk in 0..num_blocks {
                    if all_zero_blk[blk] {
                        return None;
                    }
                    let (ba, bb, w_a_mid) =
                        encode_exp_delta_two_plane_with_de_bits(dtype, &all_raw[blk], de_b, true)?;
                    debug_assert_eq!(ba.len(), sa);
                    debug_assert_eq!(bb.len(), sb);
                    let row = blk / blocks_per_row;
                    for j in 0..64 {
                        let d = all_vals[blk][j] - w_a_mid[j];
                        row_diff_sq[row] += d * d;
                        row_wa_mid_sq[row] += w_a_mid[j] * w_a_mid[j];
                    }
                    flat_a.extend_from_slice(&ba);
                    flat_b.extend_from_slice(&bb);
                    stats.record_block(float_tier, 64, blen, false);
                }
                if num_blocks == 0 {
                    return None;
                }
                tier_mask |= 1 << float_tier_u8;
                planes.push(PlaneBuild {
                    tier_id: float_tier_u8,
                    plane_flags: 0,
                    elem_dtype: dtype as u8,
                    encoding: ENC_SPLIT3_BF16,
                    elem_count: (num_blocks * 64) as u32,
                    data: flat_a,
                });
                pb_bytes_padded = (flat_b.len() + pad8(flat_b.len())) as u64;
                tail_plane_b = PlaneBuild {
                    tier_id: float_tier_u8,
                    plane_flags: pb_flags_base,
                    elem_dtype: dtype as u8,
                    encoding: ENC_SPLIT3_BF16,
                    elem_count: (num_blocks * 64) as u32,
                    data: flat_b,
                };
                is_uniform_ab = sa > 0 && sb > 0;
            } else {
                let mut ids: Vec<u32> = Vec::with_capacity(num_blocks);
                let mut bodies_a: Vec<Vec<u8>> = Vec::with_capacity(num_blocks);
                let mut bodies_b: Vec<Vec<u8>> = Vec::with_capacity(num_blocks);
                let mut stride_a: Option<usize> = None;
                let mut stride_b: Option<usize> = None;

                for blk in 0..num_blocks {
                    if all_zero_blk[blk] {
                        tier_mask |= 1 << (QuantTierV3::T0Zero as u8);
                        stats.record_block(QuantTierV3::T0Zero, 64, 0, false);
                        continue;
                    }
                    let (ba, bb, w_a_mid) =
                        try_encode_exp_delta_two_plane_block64(dtype, &all_raw[blk])?;

                    let row = blk / blocks_per_row;
                    for j in 0..64 {
                        let d = all_vals[blk][j] - w_a_mid[j];
                        row_diff_sq[row] += d * d;
                        row_wa_mid_sq[row] += w_a_mid[j] * w_a_mid[j];
                    }

                    stride_a = match stride_a {
                        None => Some(ba.len()),
                        Some(s) if s == ba.len() => Some(s),
                        _ => Some(0),
                    };
                    stride_b = match stride_b {
                        None => Some(bb.len()),
                        Some(s) if s == bb.len() => Some(s),
                        _ => Some(0),
                    };
                    let blen = (ba.len() + bb.len()) as u64;
                    ids.push(blk as u32);
                    bodies_a.push(ba);
                    bodies_b.push(bb);
                    tier_mask |= 1 << float_tier_u8;
                    stats.record_block(float_tier, 64, blen, false);
                }

                if ids.is_empty() {
                    return None;
                }

                let sa = stride_a.unwrap_or(0);
                let sb = stride_b.unwrap_or(0);

                if ids.len() == num_blocks && sa > 0 {
                    let mut flat_a = Vec::with_capacity(num_blocks * sa);
                    for b in &bodies_a {
                        flat_a.extend_from_slice(b);
                    }
                    planes.push(PlaneBuild {
                        tier_id: float_tier_u8,
                        plane_flags: 0,
                        elem_dtype: dtype as u8,
                        encoding: ENC_SPLIT3_BF16,
                        elem_count: (num_blocks * 64) as u32,
                        data: flat_a,
                    });
                } else {
                    planes.push(pack_indexed_tier_plane(
                        float_tier_u8,
                        0,
                        dtype as u8,
                        ENC_SPLIT3_BF16,
                        &ids,
                        &bodies_a,
                        sa,
                    ));
                }

                tail_plane_b = if ids.len() == num_blocks && sb > 0 {
                    let mut flat_b = Vec::with_capacity(num_blocks * sb);
                    for b in &bodies_b {
                        flat_b.extend_from_slice(b);
                    }
                    PlaneBuild {
                        tier_id: float_tier_u8,
                        plane_flags: pb_flags_base,
                        elem_dtype: dtype as u8,
                        encoding: ENC_SPLIT3_BF16,
                        elem_count: (num_blocks * 64) as u32,
                        data: flat_b,
                    }
                } else {
                    pack_indexed_tier_plane(
                        float_tier_u8,
                        pb_flags_base,
                        dtype as u8,
                        ENC_SPLIT3_BF16,
                        &ids,
                        &bodies_b,
                        sb,
                    )
                };
                pb_bytes_padded =
                    (tail_plane_b.data.len() + pad8(tail_plane_b.data.len())) as u64;
                is_uniform_ab = ids.len() == num_blocks && sa > 0 && sb > 0;
            }

            let mut row_env_plane = Vec::with_capacity(m_rows * 16);
            let mut row_err_l2_f64 = Vec::with_capacity(m_rows);
            for r in 0..m_rows {
                let row_l2 = row_l2_sq[r].sqrt() as f32;
                let w_l24 = row_l24_acc[r].powf(0.25) as f32;
                let ew_l24 = (0.353_553_390_593_273_8_f64 * (w_l24 as f64)) as f32;
                let total_err_l2 = row_diff_sq[r].sqrt() + 2.0 * gamma_k * row_wa_mid_sq[r].sqrt();
                row_err_l2_f64.push(total_err_l2);
                let res_sq = if total_err_l2 == 0.0 {
                    0.0f32
                } else {
                    ((total_err_l2 * total_err_l2) as f32).next_up().next_up()
                };
                row_env_plane.extend_from_slice(&row_l2.to_le_bytes());
                row_env_plane.extend_from_slice(&w_l24.to_le_bytes());
                row_env_plane.extend_from_slice(&ew_l24.to_le_bytes());
                row_env_plane.extend_from_slice(&res_sq.to_le_bytes());
            }
            planes.push(PlaneBuild {
                tier_id: PLANE_TIER_ROW_ENVELOPE,
                plane_flags: PLANE_FLAG_SIDEBAND,
                elem_dtype: DtypeCode::F32 as u8,
                encoding: ENC_ROW_ENVELOPE,
                elem_count: m_rows as u32,
                data: row_env_plane,
            });

            let mut desc_flags = spec.companion_flags | DESC_FLAG_HAS_SIMHASH_FUNNEL;
            if spec.bitwise_strict {
                desc_flags |= DESC_FLAG_STRICT;
            }
            if spec.tied_embed_lm_head {
                desc_flags |= DESC_FLAG_TIED_EMBED_LM_HEAD;
            }
            if (spec.post_scale_f32 - 1.0).abs() > 0.0 {
                desc_flags |= DESC_FLAG_HAS_POST_SCALE;
            }
            if need_wsum {
                let mut ws_data = Vec::with_capacity(num_blocks * 4);
                for &ws in &block_w_sums {
                    ws_data.extend_from_slice(&ws.to_bits().to_le_bytes());
                }
                planes.push(PlaneBuild {
                    tier_id: PLANE_TIER_W_SUM,
                    plane_flags: PLANE_FLAG_SIDEBAND,
                    elem_dtype: DtypeCode::F32 as u8,
                    encoding: ENC_STATIC_W_SUM,
                    elem_count: num_blocks as u32,
                    data: ws_data,
                });
                desc_flags |= DESC_FLAG_HAS_W_SUM;
            }
            planes.push(tail_plane_b);

            let tag = if is_uniform_ab {
                (float_tier_u8 as u16) << 4
            } else {
                0x0002
            };
            let payload = assemble_v3_payload(64, tag, planes);
            if payload.len() >= native_bytes {
                return None;
            }
            stats.stored_bytes = payload.len() as u64;
            Some((
                payload,
                stats,
                tier_mask,
                desc_flags,
                pb_bytes_padded,
                row_err_l2_f64,
            ))
        };

    let opt_row_scales: Option<Vec<f64>> =
        spec.optional_scales_bytes.as_ref().and_then(|sc_bytes| {
            let sdt = spec.optional_scales_dtype.unwrap_or(DtypeCode::F32);
            let ew = sdt.elem_byte_width().max(1);
            let n_sc = sc_bytes.len() / ew;
            if n_sc == 0 || n_sc % m_rows != 0 {
                return None;
            }
            let cols_per_row = n_sc / m_rows;
            let mut v = Vec::with_capacity(m_rows);
            for r in 0..m_rows {
                let mut mx = 0.0f64;
                for c in 0..cols_per_row {
                    let raw = read_raw_elem_u64(sdt, sc_bytes, r * cols_per_row + c);
                    mx = mx.max(raw_elem_to_f64(sdt, raw).abs());
                }
                v.push(mx);
            }
            Some(v)
        });
    let uses_bfp24 = RuntimeIntPrecisionTier::select(dtype as u8, spec.activation_dtype).uses_bfp24();

    let mut best: Option<(bool, Vec<u8>, QuantTierV3Stats, TensorRuntimeDesc, u64)> = None;
    for mode_de in [Some(3u32), Some(4u32), None] {
        if mode_de == Some(3) && !can_uniform_de3 {
            continue;
        }
        if mode_de == Some(4) && !can_uniform_de4 {
            continue;
        }
        let Some((mut cand_payload, mut cand_stats, tier_mask, mut desc_flags, pb_bytes_padded, row_err_l2_f64)) =
            build_candidate(mode_de)
        else {
            continue;
        };
        if uses_bfp24 {
            desc_flags |= DESC_FLAG_USE_24BIT_ACT_LOW;
        }
        let row_err_next_up = compute_scale_folded_row_err_next_up(
            &row_err_l2_f64,
            spec.tensor_scale_secondary,
            opt_row_scales.as_deref(),
        );
        let mut cand_desc = TensorRuntimeDesc {
            magic_ver: LSI4_DESC_MAGIC_V3,
            role: spec.role as u8,
            native_dtype: dtype as u8,
            transform_kind: TransformKind::None as u8,
            encoding_variant: EncodingVariant::BitAlignedOctave2of4Clz as u8,
            accuracy_mode: eff_mode as u8,
            residency_hint: ResidencyHint::VramHotPlaneA as u8,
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
            planes_byte_len: cand_payload.len() as u64,
        };
        let extra = GpuExecMetaExtraInputs {
            row_err_next_up: Some(&row_err_next_up),
            ..Default::default()
        };
        let has_meta = if let Some(with_meta) = try_attach_gpu_exec_meta_to_payload(
            &cand_payload,
            &cand_desc,
            spec.activation_dtype,
            m_rows,
            k_cols,
            native_bytes,
            false,
            &extra,
        )? {
            cand_payload = with_meta;
            cand_stats.stored_bytes = cand_payload.len() as u64;
            cand_desc.planes_byte_len = cand_payload.len() as u64;
            true
        } else {
            false
        };
        let better = match &best {
            None => true,
            Some((best_has_meta, best_pl, _, _, _)) => {
                (has_meta && !*best_has_meta)
                    || (has_meta == *best_has_meta && cand_payload.len() < best_pl.len())
            }
        };
        if better {
            best = Some((has_meta, cand_payload, cand_stats, cand_desc, pb_bytes_padded));
        }
        if mode_de.is_some() && has_meta {
            break;
        }
    }

    let Some((_, payload, stats, desc, pb_bytes_padded)) = best else {
        return Ok(None);
    };
    let pa_bytes = (payload.len() as u64).saturating_sub(pb_bytes_padded);
    let legacy_stats = stats.to_legacy_stats(dtype == DtypeCode::F64);
    Ok(Some(BitLockV3Encoded {
        desc,
        payload,
        tier_stats: stats,
        legacy_tier_stats: legacy_stats,
        passthrough_preferred: false,
        plane_a_bytes_est: pa_bytes,
    }))
}

/// Encode an untied input token-embedding matrix `[m_rows, k_cols]` (`k_cols % 64 == 0`,
/// `role == EmbedOrTiedLmHead`, `enable_exact_funnel == false`) into a direct single-plane `O(1)`
/// row-indexed `ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ` layout with zero funnel sidebands.
///
/// Mathematical exactness: Evaluates uniform fixed-stride maskless `de_bits in {3, 4}` (yielding
/// unindexed `O(1)` byte-offset addressing `offset = plane_base + (row * blocks_per_row + col_blk) * stride`
/// on both GPU `lsi4_v3_embed_gather_gpu` and CPU `decode_row_from_v3_payload`) alongside adaptive
/// lossless `ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ` (`T0` zero + variable exponent-delta blocks, with exact raw fallback
/// on non-finite blocks), picking the smallest lossless payload strictly below `native_bytes` and
/// emitting `0` `PLANE_TIER_ROW_ENVELOPE`, `0` `PLANE_FLAG_PLANE_B`, and `0` `DESC_FLAG_HAS_SIMHASH_FUNNEL`.
///
/// Used by: `crate::codec::cascade_selector::encode_v3_h64_grid`.
/// Calls: `float_exp_delta_params`, `QuantTierV3::from_u8`, `read_raw_elem_u64`, `raw_elem_to_f64`,
/// `encode_exp_delta_single_with_de_bits`, `try_encode_exp_delta_single_block64`,
/// `pack_indexed_tier_plane`, `assemble_v3_payload`.
pub(crate) fn try_encode_v3_direct_o1_embed_grid(
    spec: &BitLockV3EncodeSpec,
    eff_mode: AccuracyMode,
    work_buf: &[u8],
    m_rows: usize,
    k_cols: usize,
) -> Result<Option<BitLockV3Encoded>, String> {
    let dtype = spec.native_dtype;
    let Some((_, p_bits, w_bytes, _, float_tier_u8)) = float_exp_delta_params(dtype) else {
        return Ok(None);
    };
    let float_tier = QuantTierV3::from_u8(float_tier_u8).unwrap_or(QuantTierV3::T5Bf16OrFp16);
    let native_bytes = work_buf.len();
    let native_blk_bytes = 64 * w_bytes;
    let num_blocks = (m_rows * k_cols) / 64;
    if num_blocks == 0 {
        return Ok(None);
    }

    let mut all_raw = vec![[0u64; 64]; num_blocks];
    let mut all_vals = vec![[0.0f64; 64]; num_blocks];
    let mut all_zero_blk = vec![false; num_blocks];
    let mut all_finite_blk = vec![true; num_blocks];
    let mut block_w_sums = vec![0.0f32; num_blocks];
    let mut any_nonfinite = false;
    let mut can_uniform_de3 = true;
    let mut can_uniform_de4 = true;

    for blk in 0..num_blocks {
        let base = blk * 64;
        let mut z = true;
        let mut fin = true;
        let mut ws = 0.0f64;
        for j in 0..64 {
            let r = read_raw_elem_u64(dtype, work_buf, base + j);
            let vf = raw_elem_to_f64(dtype, r);
            if !vf.is_finite() {
                fin = false;
                z = false;
            } else {
                if r != 0 {
                    z = false;
                }
                ws += vf;
            }
            all_raw[blk][j] = r;
            all_vals[blk][j] = vf;
        }
        if !fin {
            any_nonfinite = true;
            can_uniform_de3 = false;
            can_uniform_de4 = false;
        } else if can_uniform_de3 || can_uniform_de4 {
            let (f3, f4) = exp_delta_block64_maskless_fits(dtype, &all_raw[blk]);
            can_uniform_de3 &= f3;
            can_uniform_de4 &= f4;
        }
        all_zero_blk[blk] = z;
        all_finite_blk[blk] = fin;
        block_w_sums[blk] = ws as f32;
    }

    let need_wsum = (spec.companion_flags & DESC_FLAG_HAS_QZEROS) != 0;

    let build_candidate =
        |force_de_bits: Option<u32>| -> Option<(Vec<u8>, QuantTierV3Stats, u8, u16)> {
            if force_de_bits.is_some() && any_nonfinite {
                return None;
            }
            let mut stats = QuantTierV3Stats::default();
            stats.native_bytes = native_bytes as u64;
            let mut tier_mask: u8 = 0;
            let mut planes = Vec::with_capacity(3);

            if let Some(de_b) = force_de_bits {
                let stride = 4 + (64 * (1 + de_b + p_bits) as usize).div_ceil(8);
                if stride >= native_blk_bytes {
                    return None;
                }
                let mut flat = Vec::with_capacity(num_blocks * stride);
                for blk in 0..num_blocks {
                    let body =
                        encode_exp_delta_single_with_de_bits(dtype, &all_raw[blk], de_b, true)?;
                    if body.len() != stride {
                        return None;
                    }
                    stats.record_block(float_tier, 64, stride as u64, false);
                    flat.extend_from_slice(&body);
                }
                tier_mask |= 1 << float_tier_u8;
                planes.push(PlaneBuild {
                    tier_id: float_tier_u8,
                    plane_flags: 0,
                    elem_dtype: dtype as u8,
                    encoding: ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ,
                    elem_count: (num_blocks * 64) as u32,
                    data: flat,
                });
            } else {
                let mut exp_ids = Vec::with_capacity(num_blocks);
                let mut exp_bodies = Vec::with_capacity(num_blocks);
                let mut exp_stride: Option<usize> = None;
                let mut rem_ids = Vec::new();
                let mut rem_bodies = Vec::new();

                for blk in 0..num_blocks {
                    if all_zero_blk[blk] {
                        tier_mask |= 1 << (QuantTierV3::T0Zero as u8);
                        stats.record_block(QuantTierV3::T0Zero, 64, 0, false);
                        continue;
                    }
                    if all_finite_blk[blk] {
                        if let Some(qblk) = try_encode_exp_delta_single_block64(
                            dtype,
                            &all_raw[blk],
                            &all_vals[blk],
                        ) {
                            if qblk.payload.len() < native_blk_bytes {
                                exp_stride = match exp_stride {
                                    None => Some(qblk.payload.len()),
                                    Some(s) if s == qblk.payload.len() => Some(s),
                                    _ => Some(0),
                                };
                                stats.record_block(
                                    float_tier,
                                    64,
                                    qblk.payload.len() as u64,
                                    false,
                                );
                                exp_ids.push(blk as u32);
                                exp_bodies.push(qblk.payload);
                                tier_mask |= 1 << float_tier_u8;
                                continue;
                            }
                        }
                    }
                    let off = blk * native_blk_bytes;
                    rem_ids.push(blk as u32);
                    rem_bodies.push(work_buf[off..off + native_blk_bytes].to_vec());
                    tier_mask |= 1 << (QuantTierV3::T7Fp64OrPassthrough as u8);
                    stats.record_block(
                        QuantTierV3::T7Fp64OrPassthrough,
                        64,
                        native_blk_bytes as u64,
                        false,
                    );
                }

                if !exp_ids.is_empty() {
                    let s = exp_stride.unwrap_or(0);
                    if exp_ids.len() == num_blocks && rem_ids.is_empty() && s > 0 {
                        let mut flat = Vec::with_capacity(num_blocks * s);
                        for b in &exp_bodies {
                            flat.extend_from_slice(b);
                        }
                        planes.push(PlaneBuild {
                            tier_id: float_tier_u8,
                            plane_flags: 0,
                            elem_dtype: dtype as u8,
                            encoding: ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ,
                            elem_count: (num_blocks * 64) as u32,
                            data: flat,
                        });
                    } else {
                        planes.push(pack_indexed_tier_plane(
                            float_tier_u8,
                            0,
                            dtype as u8,
                            ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ,
                            &exp_ids,
                            &exp_bodies,
                            s,
                        ));
                    }
                }
                if !rem_ids.is_empty() {
                    planes.push(pack_indexed_tier_plane(
                        QuantTierV3::T7Fp64OrPassthrough as u8,
                        PLANE_FLAG_NATIVE_REMAINDER,
                        dtype as u8,
                        ENC_PASSTHROUGH,
                        &rem_ids,
                        &rem_bodies,
                        native_blk_bytes,
                    ));
                }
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
            if need_wsum {
                let mut ws_data = Vec::with_capacity(num_blocks * 4);
                for &ws in &block_w_sums {
                    ws_data.extend_from_slice(&ws.to_bits().to_le_bytes());
                }
                planes.push(PlaneBuild {
                    tier_id: PLANE_TIER_W_SUM,
                    plane_flags: PLANE_FLAG_SIDEBAND,
                    elem_dtype: DtypeCode::F32 as u8,
                    encoding: ENC_STATIC_W_SUM,
                    elem_count: num_blocks as u32,
                    data: ws_data,
                });
                desc_flags |= DESC_FLAG_HAS_W_SUM;
            }

            let is_uniform_flat = planes.len() == 1
                && (planes[0].plane_flags & PLANE_FLAG_SIDEBAND) == 0
                && planes[0].encoding == ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ
                && (tier_mask & 1) == 0
                && force_de_bits.is_some();
            let tag = if planes.is_empty() {
                0x0000
            } else if is_uniform_flat {
                (float_tier_u8 as u16) << 4
            } else {
                0x0002
            };
            let payload = assemble_v3_payload(64, tag, planes);
            if payload.len() >= native_bytes {
                return None;
            }
            stats.stored_bytes = payload.len() as u64;
            Some((payload, stats, tier_mask, desc_flags))
        };

    let mut best: Option<(Vec<u8>, QuantTierV3Stats, u8, u16)> = None;
    for mode_de in [Some(3u32), Some(4u32), None] {
        if mode_de == Some(3) && !can_uniform_de3 {
            continue;
        }
        if mode_de == Some(4) && !can_uniform_de4 {
            continue;
        }
        if let Some(cand) = build_candidate(mode_de) {
            if best.as_ref().is_none_or(|b| cand.0.len() < b.0.len()) {
                best = Some(cand);
            }
            if mode_de.is_some() {
                break;
            }
        }
    }

    let Some((payload, stats, tier_mask, mut desc_flags)) = best else {
        return Ok(None);
    };
    if RuntimeIntPrecisionTier::select(dtype as u8, spec.activation_dtype).uses_bfp24() {
        desc_flags |= DESC_FLAG_USE_24BIT_ACT_LOW;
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
        m_rows: spec.m_rows.max(1),
        k_cols: k_cols as u32,
        num_experts: spec.num_experts.max(1),
        disabled_dtypes_mask: spec.disabled_dtypes.0,
        sign_seed_u64: 0,
        tensor_scale_secondary: spec.tensor_scale_secondary,
        post_scale_f32: spec.post_scale_f32,
        input_scale_f32: spec.input_scale,
        downstream_alpha_f32: spec.downstream_alpha,
        planes_byte_len: payload.len() as u64,
    };
    let payload_len = payload.len() as u64;
    let legacy_stats = stats.to_legacy_stats(dtype == DtypeCode::F64);
    Ok(Some(BitLockV3Encoded {
        desc,
        payload,
        tier_stats: stats,
        legacy_tier_stats: legacy_stats,
        passthrough_preferred: false,
        plane_a_bytes_est: payload_len,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::cascade_selector::{decode_bitlock_v3_with_dtype, encode_bitlock_v3};
    use crate::codec::descriptor_types::{DisabledDtypesMask, TensorRole};
    use crate::codec::dyadic_bijections::canonical_neg_zero_flush;
    use crate::codec::gpu_execution_metadata::parse_gpu_exec_meta_from_payload;
    use crate::common::gpu_abi_layout::PLANE_ID_GPU_EXEC_META;

    #[test]
    fn test_funnel_plane_b_exact_roundtrip_and_shrink_all_float_dtypes() {
        let m = 1024usize;
        let k = 512usize;
        let bpr = k / 64;
        let total_b64 = m * bpr;
        let expected_blk_len_off = 16 + 4 * (m + 1);
        let expected_row0_off = expected_blk_len_off + ((total_b64 + 3) & !3);
        const OCT_DIST: [u64; 8] = [0, 0, 0, 1, 1, 1, 2, 3];
        for dtype in [DtypeCode::BF16, DtypeCode::F16, DtypeCode::F32] {
            let elem_w = dtype.elem_byte_width();
            let mut raw = vec![0u8; m * k * elem_w];
            for r in 0..m {
                for c in 0..k {
                    let idx = r * k + c;
                    let bits: u64 = if r == 7 {
                        0
                    } else if r < 32 && idx % 251 == 0 {
                        match dtype {
                            DtypeCode::F32 => 0x8000_0000,
                            _ => 0x8000,
                        }
                    } else if r < 32 && idx % 311 == 0 {
                        // Subnormal edge case
                        match dtype {
                            DtypeCode::F32 => 0x0000_0123,
                            _ => 0x0015,
                        }
                    } else if r < 32 && idx % 397 == 0 {
                        // Minimum normal exponent
                        match dtype {
                            DtypeCode::BF16 => 0x0080 | ((idx as u64) & 0x7F),
                            DtypeCode::F16 => 0x0400 | ((idx as u64) & 0x3FF),
                            DtypeCode::F32 => 0x0080_0000 | ((idx as u64) & 0x7F_FFFF),
                            _ => unreachable!(),
                        }
                    } else {
                        let sign = ((idx.wrapping_mul(17) >> 3) & 1) as u64;
                        let oct = if r < 32 && idx % 97 == 0 {
                            11u64
                        } else {
                            OCT_DIST[idx.wrapping_mul(13) & 7]
                        };
                        match dtype {
                            DtypeCode::BF16 => {
                                let exp = 124u64 - oct;
                                let mant = (idx.wrapping_mul(2_654_435_761) & 0x7F) as u64;
                                (sign << 15) | (exp << 7) | mant
                            }
                            DtypeCode::F16 => {
                                let exp = 13u64 - oct.min(12);
                                let mant = (idx.wrapping_mul(2_654_435_761) & 0x3FF) as u64;
                                (sign << 15) | (exp << 10) | mant
                            }
                            DtypeCode::F32 => {
                                let exp = 124u64 - oct;
                                let mant = (idx.wrapping_mul(2_654_435_761) & 0x7F_FFFF) as u64;
                                (sign << 31) | (exp << 23) | mant
                            }
                            _ => unreachable!(),
                        }
                    };
                    write_raw_elem_u64(dtype, &mut raw, idx, bits);
                }
            }

            for (strict, with_qzeros) in [(true, false), (false, false), (true, true)] {
                let spec = BitLockV3EncodeSpec {
                    native_dtype: dtype,
                    activation_dtype: dtype as u8,
                    role: TensorRole::EmbedOrTiedLmHead,
                    m_rows: m as u32,
                    k_cols: k as u32,
                    num_experts: 1,
                    accuracy_mode: if strict {
                        AccuracyMode::StrictBitwise
                    } else {
                        AccuracyMode::OutputReferred
                    },
                    disabled_dtypes: DisabledDtypesMask(0),
                    bitwise_strict: strict,
                    enable_exact_funnel: true,
                    companion_flags: if with_qzeros { DESC_FLAG_HAS_QZEROS } else { 0 },
                    ..Default::default()
                };
                let enc = encode_bitlock_v3(&spec, &raw).unwrap();
                assert!(!enc.passthrough_preferred, "unexpected passthrough for {:?}", dtype);
                assert!(
                    enc.payload.len() < raw.len(),
                    "Funnel Plane-B payload {} >= native {} for {:?}",
                    enc.payload.len(),
                    raw.len(),
                    dtype
                );
                assert!(
                    payload_has_split3_plane_b(&enc.payload),
                    "expected split3 Funnel Plane-B for {:?}",
                    dtype
                );

                let (_hdr, entries) = parse_v3_payload_directory(&enc.payload).unwrap();
                let pb_idx = entries
                    .iter()
                    .position(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0)
                    .unwrap();
                assert_eq!(
                    pb_idx,
                    entries.len() - 1,
                    "Plane-B must be strictly the very last physical plane (entries={:?})",
                    entries.iter().map(|e| (e.tier_id, e.plane_flags)).collect::<Vec<_>>()
                );
                let pb = &entries[pb_idx];
                let b_off = pb.offset_u32 as usize;
                assert_eq!(b_off % 4, 0);
                for (ei, e) in entries.iter().enumerate() {
                    let p_end = (e.offset_u32 as usize) + (e.byte_len_u32 as usize);
                    if ei < pb_idx {
                        assert_eq!(e.plane_flags & PLANE_FLAG_PLANE_B, 0);
                        assert!(
                            p_end <= b_off,
                            "non-Plane-B entry {} (tier 0x{:02x}) end {} exceeds b_off {}",
                            ei,
                            e.tier_id,
                            p_end,
                            b_off
                        );
                    } else {
                        assert!(p_end <= enc.payload.len());
                    }
                }
                assert!(entries.iter().any(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE));
                assert!(entries.iter().any(|e| e.tier_id == PLANE_ID_GPU_EXEC_META));
                if with_qzeros {
                    assert!(entries.iter().any(|e| e.tier_id == PLANE_TIER_W_SUM));
                }
                // Verify VRAM prefix `[..b_off]` parses `Lsi4GpuExecMeta` directly with 0 D2H reads from `[b_off..]`.
                let (m_off, meta_hdr, mslice) =
                    parse_gpu_exec_meta_from_payload(&enc.payload[..b_off])
                        .unwrap()
                        .expect("VRAM prefix [..b_off] must hold complete Lsi4GpuExecMeta");
                assert!(m_off + mslice.len() <= b_off);
                assert_eq!(meta_hdr.plane_b_entries_mask_u32, 1u32 << pb_idx);

                let pa = entries
                    .iter()
                    .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
                    .unwrap();
                let pa_s = v3_plane_slice(&enc.payload, pa).unwrap();
                let pb_s = v3_plane_slice(&enc.payload, pb).unwrap();

                // Verify frozen compact `ExactFunnel` Plane-B binary layout invariants.
                assert_eq!(pb_s.len() % 4, 0);
                assert_eq!(
                    u32::from_le_bytes(pb_s[0..4].try_into().unwrap()),
                    LSI4_FUNNEL_PLANE_B_RESIDUAL_MAGIC
                );
                assert_eq!(u32::from_le_bytes(pb_s[4..8].try_into().unwrap()) as usize, m);
                assert_eq!(u32::from_le_bytes(pb_s[8..12].try_into().unwrap()) as usize, bpr);
                assert_eq!(u32::from_le_bytes(pb_s[12..16].try_into().unwrap()), 0u32);
                let row0 = u32::from_le_bytes(pb_s[16..20].try_into().unwrap()) as usize;
                let row_last = u32::from_le_bytes(
                    pb_s[16 + m * 4..20 + m * 4].try_into().unwrap(),
                ) as usize;
                assert_eq!(row0, expected_row0_off);
                assert_eq!(row_last, pb_s.len());
                let mut cursor = row0;
                for r in 0..m {
                    let ro = u32::from_le_bytes(
                        pb_s[16 + r * 4..20 + r * 4].try_into().unwrap(),
                    ) as usize;
                    assert_eq!(ro, cursor);
                    for cb in 0..bpr {
                        let m1 = pb_s[expected_blk_len_off + r * bpr + cb];
                        assert!(m1 >= 7, "blk_len_m1={} < 7", m1);
                        cursor += (m1 as usize) + 1;
                    }
                }
                assert!(row_last >= cursor && row_last - cursor < 4);

                let mut dec = Vec::new();
                decode_bitlock_v3_with_dtype(dtype, m * k, 0, &enc.payload, &mut dec).unwrap();
                let mut expected = raw.clone();
                if !strict {
                    canonical_neg_zero_flush(dtype, &mut expected);
                }
                assert_eq!(
                    dec, expected,
                    "0-bit roundtrip mismatch for {:?} strict={}",
                    dtype, strict
                );

                let mut row_f64 = vec![0.0f64; k];
                for check_r in [0usize, 7, 33, 511, 1023] {
                    decode_funnel_plane_b_row_f64(dtype, pa_s, pb_s, m, k, check_r, &mut row_f64)
                        .unwrap();
                    for c in 0..k {
                        let exp_raw = read_raw_elem_u64(dtype, &expected, check_r * k + c);
                        let exp_f64 = raw_elem_to_f64(dtype, exp_raw);
                        assert_eq!(row_f64[c].to_bits(), exp_f64.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn test_wave1a_multidtype_funnel_plane_b_fp64_tied_and_voronoi_roundtrip() {
        use crate::codec::cascade_selector::{decode_bitlock_v3, encode_bitlock_v3};
        use crate::codec::descriptor_types::TensorRole;
        use crate::codec::gpu_execution_metadata::parse_gpu_exec_meta_from_payload;

        let m = 1024usize;
        let k = 512usize;

        // 1. Exhaustive roundtrip across all `6` `ExactFunnel` `Plane-A` subformats `{1, 2, 4, 5, 6, 7}`
        // and all `4` floating-point dtypes `{BF16, F16, F32, F64}` (`FP64` `blk_len_bias = 257`).
        for dtype in [DtypeCode::BF16, DtypeCode::F16, DtypeCode::F32, DtypeCode::F64] {
            let ew = dtype.elem_byte_width();
            let mut raw = vec![0u8; m * k * ew];
            let mut raw_sp = vec![0u8; m * k * ew];
            let mut raw_fine24 = vec![0u8; m * k * ew];
            for r in 0..m {
                for c in 0..k {
                    let idx = r * k + c;
                    let sign = ((idx * 17) & 1) as u64;
                    let oct = ((idx * 5) & 3) as u64;
                    let bits: u64 = match dtype {
                        DtypeCode::BF16 => {
                            (sign << 15) | ((125 - oct) << 7) | (((idx * 37) & 0x7F).max(1) as u64)
                        }
                        DtypeCode::F16 => {
                            (sign << 15) | ((14 - oct) << 10) | (((idx * 53) & 0x3FF).max(1) as u64)
                        }
                        DtypeCode::F32 => {
                            (sign << 31)
                                | ((125 - oct) << 23)
                                | (((idx.wrapping_mul(2_654_435_761)) & 0x7F_FFFF).max(1) as u64)
                        }
                        DtypeCode::F64 => {
                            (sign << 63)
                                | ((1021 - oct) << 52)
                                | (((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                                    & ((1u64 << 52) - 1))
                                    .max(1))
                        }
                        _ => unreachable!(),
                    };
                    // Top-octave active lanes on `raw_sp` so `2:4` sparse `Plane-A` (`subfmt 1` `max_m = 2`,
                    // `subfmt 5` `max_m = 6`, where `50%` zero lanes store `w_raw` bits in `Plane-B`) shrinks
                    // strictly below `native_bytes` even on `16`-bit `FP16` (`p_bits = 10`).
                    let active_sp_bits: u64 = match dtype {
                        DtypeCode::BF16 => {
                            (sign << 15) | (125u64 << 7) | (((idx * 37) & 0x7F).max(1) as u64)
                        }
                        DtypeCode::F16 => {
                            (sign << 15) | (14u64 << 10) | (((idx * 53) & 0x3FF).max(1) as u64)
                        }
                        DtypeCode::F32 => {
                            (sign << 31)
                                | (125u64 << 23)
                                | (((idx.wrapping_mul(2_654_435_761)) & 0x7F_FFFF).max(1) as u64)
                        }
                        DtypeCode::F64 => {
                            (sign << 63)
                                | (1021u64 << 52)
                                | (((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                                    & ((1u64 << 52) - 1))
                                    .max(1))
                        }
                        _ => unreachable!(),
                    };
                    // Coarse-aligned `aq = 96 = 6 * 16` (`lo_s4 == 0`) on `(c & 3) >= 2` so `subfmt 4`
                    // encodes all 64 lanes with `q_a != 0` and `<= 2` active fine nibbles per quad.
                    let fine_zero_bits: u64 = match dtype {
                        DtypeCode::BF16 => (sign << 15) | (125u64 << 7) | 0x40u64 | ((idx & 1) as u64),
                        DtypeCode::F16 => (sign << 15) | (14u64 << 10) | (0x40u64 << 3) | ((idx & 7) as u64),
                        DtypeCode::F32 => {
                            (sign << 31) | (125u64 << 23) | (0x40u64 << 16) | ((idx & 0xFFFF) as u64)
                        }
                        DtypeCode::F64 => {
                            (sign << 63)
                                | (1021u64 << 52)
                                | (0x40u64 << 45)
                                | ((idx as u64) & 0xFFFF_FFFF)
                        }
                        _ => unreachable!(),
                    };
                    write_raw_elem_u64(dtype, &mut raw, idx, bits);
                    let sp_bits = if (c & 3) >= 2 { 0u64 } else { active_sp_bits };
                    write_raw_elem_u64(dtype, &mut raw_sp, idx, sp_bits);
                    let f24_bits = if (c & 3) >= 2 { fine_zero_bits } else { bits };
                    write_raw_elem_u64(dtype, &mut raw_fine24, idx, f24_bits);
                }
            }

            let untied_spec = BitLockV3EncodeSpec {
                native_dtype: dtype,
                activation_dtype: if dtype == DtypeCode::F64 {
                    DtypeCode::F32 as u8
                } else {
                    dtype as u8
                },
                role: TensorRole::EmbedOrTiedLmHead,
                m_rows: m as u32,
                k_cols: k as u32,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                enable_exact_funnel: true,
                tied_embed_lm_head: false,
                ..Default::default()
            };

            for subfmt_a in [
                TILE_SUBFMT_SPARSE_INT4_2OF4,
                TILE_SUBFMT_DENSE_INT4_WMMA,
                TILE_SUBFMT_SPARSE_FINE_INT4,
                TILE_SUBFMT_SPARSE_INT8_2OF4,
                TILE_SUBFMT_DUAL_S4U4_INT8,
                TILE_SUBFMT_DENSE_INT8,
            ] {
                let src_buf = match subfmt_a {
                    TILE_SUBFMT_SPARSE_INT4_2OF4 | TILE_SUBFMT_SPARSE_INT8_2OF4 => &raw_sp,
                    TILE_SUBFMT_SPARSE_FINE_INT4 => &raw_fine24,
                    _ => &raw,
                };
                let enc = encode_v3_funnel_grid(
                    &untied_spec,
                    AccuracyMode::StrictBitwise,
                    src_buf,
                    m,
                    k,
                    subfmt_a,
                )
                .unwrap()
                .unwrap_or_else(|| {
                    panic!(
                        "expected untied Funnel encode to succeed for dtype={:?} subfmt_a={}",
                        dtype, subfmt_a
                    )
                });
                assert!(enc.payload.len() < src_buf.len());
                assert!(payload_has_split3_plane_b(&enc.payload));
                let (_, ents) = parse_v3_payload_directory(&enc.payload).unwrap();
                let pb_idx = ents
                    .iter()
                    .position(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0)
                    .unwrap();
                assert_eq!(pb_idx, ents.len() - 1);
                let b_off = ents[pb_idx].offset_u32 as usize;
                assert!(parse_gpu_exec_meta_from_payload(&enc.payload[..b_off])
                    .unwrap()
                    .is_some());
                let mut dec = Vec::new();
                decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec).unwrap();
                assert_eq!(
                    &dec, src_buf,
                    "Funnel bit-exact roundtrip mismatch for dtype={:?} subfmt_a={}",
                    dtype, subfmt_a
                );
            }

            // 2. Untied `lm_head` (`tied_embed_lm_head: false`, `>= 1024` rows) uses swizzled `Plane-B`,
            // while tied `EmbedOrTiedLmHead` (`tied_embed_lm_head: true`, `>= 1024` rows) skips `Plane-B`
            // and routes non-`FP64` to single-plane `[16 x 64]` swizzled Wave32 tiles (`100%` GPU-resident
            // `O(1)` `embed_gather` + fast Matrix-Core `lm_head` on both locked HIP and Vulkan, `#1183`)!
            let untied_enc = encode_bitlock_v3(&untied_spec, &raw).unwrap();
            assert!(!untied_enc.passthrough_preferred && untied_enc.payload.len() < raw.len());
            assert_eq!(untied_enc.desc.flags & DESC_FLAG_TIED_EMBED_LM_HEAD, 0);
            assert!(payload_has_split3_plane_b(&untied_enc.payload));
            let mut untied_dec = Vec::new();
            decode_bitlock_v3(&untied_enc.desc, &untied_enc.payload, &mut untied_dec).unwrap();
            assert_eq!(untied_dec, raw);

            let mut tied_spec = untied_spec.clone();
            tied_spec.tied_embed_lm_head = true;
            assert!(encode_v3_funnel_grid(
                &tied_spec,
                AccuracyMode::StrictBitwise,
                &raw,
                m,
                k,
                TILE_SUBFMT_DENSE_INT8,
            )
            .unwrap()
            .is_none());
            let tied_enc = encode_bitlock_v3(&tied_spec, &raw).unwrap();
            assert!(!tied_enc.passthrough_preferred && tied_enc.payload.len() < raw.len());
            assert_ne!(tied_enc.desc.flags & DESC_FLAG_TIED_EMBED_LM_HEAD, 0);
            assert!(!payload_has_split3_plane_b(&tied_enc.payload));
            let (_, tied_ents) = parse_v3_payload_directory(&tied_enc.payload).unwrap();
            if dtype != DtypeCode::F64 {
                assert_eq!(tied_enc.desc.flags & DESC_FLAG_HAS_SIMHASH_FUNNEL, 0);
                assert!(tied_ents
                    .iter()
                    .all(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) == 0));
                assert!(tied_ents
                    .iter()
                    .any(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0));
                assert!(parse_gpu_exec_meta_from_payload(&tied_enc.payload)
                    .unwrap()
                    .is_some());
            } else {
                assert_ne!(tied_enc.desc.flags & DESC_FLAG_HAS_SIMHASH_FUNNEL, 0);
                assert!(tied_ents
                    .iter()
                    .all(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) == 0));
            }
            let mut tied_dec = Vec::new();
            decode_bitlock_v3(&tied_enc.desc, &tied_enc.payload, &mut tied_dec).unwrap();
            assert_eq!(tied_dec, raw);
        }

        // 3. Strict `<` Voronoi boundary checks (`ZeroDivergenceExpDeltaAndFunnel.lean:981-985`):
        // exact equality `row_diff_l2 == rel_cap * row_l2` and `row_l2 == 0.0` MUST return `false`.
        let row_l2_ref = 4.0f64;
        let eq_a1 = 0.001_953_125_f64 * row_l2_ref; // 2^-9 * row_l2
        let eq_low = 0.015_625_f64 * row_l2_ref; // 2^-6 * row_l2
        assert!(!row_voronoi_plane_b_runtime_skippable(
            DtypeCode::BF16,
            false,
            1.0,
            eq_a1,
            row_l2_ref
        ));
        assert!(row_voronoi_plane_b_runtime_skippable(
            DtypeCode::BF16,
            false,
            1.0,
            eq_a1.next_down(),
            row_l2_ref
        ));
        assert!(!row_voronoi_plane_b_runtime_skippable(
            DtypeCode::BF16,
            false,
            0.125,
            eq_low,
            row_l2_ref
        ));
        assert!(row_voronoi_plane_b_runtime_skippable(
            DtypeCode::BF16,
            false,
            0.125,
            eq_low.next_down(),
            row_l2_ref
        ));
        assert!(!row_voronoi_plane_b_runtime_skippable(
            DtypeCode::BF16,
            false,
            0.125,
            0.0,
            0.0
        ));
        assert!(!row_voronoi_plane_b_runtime_skippable(
            DtypeCode::BF16,
            true,
            0.125,
            0.0,
            row_l2_ref
        ));
        assert!(!row_voronoi_plane_b_runtime_skippable(
            DtypeCode::F32,
            false,
            0.125,
            0.0,
            row_l2_ref
        ));

        // 3. Verify `BF16` Voronoi skip accounting (`2^-9` at `alpha = 1.0`, `2^-6` at `alpha = 0.125`)
        // while keeping `100%` of skipped residuals inside `Plane-B` (`decode_tcas_v3 == raw`)!
        let mut vor_bf16 = vec![0u8; m * k * 2];
        for r in 0..m {
            for c in 0..k {
                // Within 1 octave (`exp = 127` + `mant = 0x7F` on `c == 0`, tiny residual on `c == 1`):
                // `subfmt 7` captures `6` mantissa bits, leaving a `1`-LSB (`<= 2^-7` / `<= 2^-10` of L2) residual!
                let bits: u16 = if c == 0 {
                    (127u16 << 7) | 0x7Fu16
                } else {
                    (121u16 << 7) | ((c as u16) & 1)
                };
                let idx = r * k + c;
                vor_bf16[idx * 2..idx * 2 + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let vor_spec_a1 = BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: DtypeCode::BF16 as u8,
            role: TensorRole::EmbedOrTiedLmHead,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            bitwise_strict: false,
            enable_exact_funnel: true,
            downstream_alpha: 1.0,
            ..Default::default()
        };
        let vor_enc_a1 = encode_bitlock_v3(&vor_spec_a1, &vor_bf16).unwrap();
        let skip_a1 = count_voronoi_skippable_funnel_rows(
            &vor_enc_a1.payload,
            DtypeCode::BF16,
            false,
            1.0,
        );
        let mut vor_spec_low_alpha = vor_spec_a1.clone();
        vor_spec_low_alpha.downstream_alpha = 0.125; // <= 2^-3 -> relaxes bound from 2^-9 to 2^-6
        let vor_enc_low = encode_bitlock_v3(&vor_spec_low_alpha, &vor_bf16).unwrap();
        let skip_low = count_voronoi_skippable_funnel_rows(
            &vor_enc_low.payload,
            DtypeCode::BF16,
            false,
            0.125,
        );
        assert!(skip_low >= skip_a1 && skip_low == m);
        let mut vor_dec = Vec::new();
        decode_bitlock_v3(&vor_enc_low.desc, &vor_enc_low.payload, &mut vor_dec).unwrap();
        assert_eq!(
            vor_dec, vor_bf16,
            "Voronoi-skippable rows MUST retain 100% bit-exact residuals in Plane-B"
        );
    }
}
