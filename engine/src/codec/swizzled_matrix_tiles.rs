// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pre-swizzled `[16 x 64]` Wave32 Structure-of-Arrays (`SoA`) Matrix-Core tile packers and decoders.
//!
//! Packs `[16 rows x 64 columns]` weight tiles directly into `256`-byte-aligned Wave32 hardware
//! register layouts (`32 lanes x 8 bytes = 256 bytes` per `va` slice, populating both `half = 0`
//! lanes `0..15` and `half = 1` lanes `16..31`) matching AMD RDNA 4 (`gfx1201`/`gfx1200`) and
//! AMD Instinct (`CDNA` `gfx942`/`gfx950`) `32`-bit integer Matrix-Core instructions across
//! subformats `1..=21` (including direct-load `subfmt 20` `8`-octave `s8 + u4 + 2-of-4 u4`,
//! `1,552`-byte byte-aligned `subfmt 21` `sm_byte + sh_nib`, and `32`-bit float `subfmt 15`),
//! plus exact `f64` reference tile decoding.
//!
//! Used by: `crate::codec::cascade_selector`, `crate::tops_cascade`, `crate::runtime`, and `engine/tests/`.
//! Calls: `crate::codec::{descriptor_types, dyadic_bijections, orthogonal_transforms, cascade_selector}` and `bytemuck`.

use crate::codec::cascade_selector::try_encode_t2_h64_slice1_block64;
use crate::codec::descriptor_types::{
    assemble_v3_passthrough, assemble_v3_payload, csr_patch_record_bytes,
    estimate_tensor_swizzled_roofline_beats_native, estimate_tile_roofline_latency_sec,
    parse_swizzled_tile_plane_header, subfmt_effective_peak_tops_rdna4, tile_scale_stride_bytes,
    total_elems_u32, write_swizzled_plane_logical_dims, AccuracyMode, BasisFlags,
    DisabledDtypesMask, DtypeCode, EncodingVariant, PlaneBuild, ResidencyHint,
    RuntimeIntPrecisionTier, SwizzledTilePlaneHeader, TcasV3EncodeSpec, TcasV3Encoded, TensorRole,
    TensorRuntimeDesc, TopsTierV3, TopsTierV3Stats, TransformKind, V3PayloadHeader, V3PlaneEntry,
    CSR_PATCH_RECORD_BYTES_DEFAULT, DESC_FLAG_EV_OD_SINGLEBUF, DESC_FLAG_HAS_POST_SCALE_S_DOWN,
    DESC_FLAG_HAS_QZEROS, DESC_FLAG_HAS_SCALE, DESC_FLAG_HAS_SCALE2, DESC_FLAG_HAS_SIGN_MASK,
    DESC_FLAG_HAS_WEIGHT_SCALE_INV, DESC_FLAG_HAS_W_SUM, DESC_FLAG_IS_PASSTHROUGH,
    DESC_FLAG_STRICT, DESC_FLAG_TIED_EMBED_LM_HEAD, DESC_FLAG_USE_24_XLO, ENC_BLOCK_CSR_PATCH,
    ENC_BLOCK_SCALES, ENC_DIRECT_NVFP4, ENC_FINE_SLICE_2OF4, ENC_MULTI_SLICE_INT4, ENC_SIGN_MASK,
    ENC_SPARSE_2OF4, ENC_STATIC_W_SUM, ENC_SWIZZLED_INT8, LSI4_DESC_MAGIC_V3,
    Lsi4DyadicOutlierStrip32, Lsi4OutlierTileEntry, PLANE_FLAG_CSR_PATCH, PLANE_FLAG_H64,
    PLANE_FLAG_INDEXED_BLOCKS, PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EV_OD, PLANE_TIER_SCALE,
    PLANE_TIER_SIGN_MASK, PLANE_TIER_W_SUM, TILE_SCALE_BF16_16, TILE_SCALE_BF16_PAIR_16,
    TILE_SCALE_EXP8_16, TILE_SCALE_F32_16, TILE_SCALE_F32_AFFINE_16, TILE_SCALE_NONE,
    TILE_SUBFMT_BF16_SPLIT15_6P6, TILE_SUBFMT_BF16_SPLIT8_6P5, TILE_SUBFMT_BF16_TAPERED10,
    TILE_SUBFMT_BF16_TAPERED9, TILE_SUBFMT_BF16_SH2_SPLIT, TILE_SUBFMT_BF16_INT_PEEL,
    TILE_SUBFMT_PRELIM1_BF16_11B,
    TILE_SUBFMT_PRELIM1_FP16_14B, TILE_SUBFMT_PRELIM1_FP32_27B,
    TILE_SUBFMT_PRELIM1_FP8_7B, TILE_SUBFMT_T1_SWMMAC_IU4_2OF4, TILE_SUBFMT_T2_ASYM_AFFINE_IU4,
    TILE_SUBFMT_T2_NVFP4_WMMA_IU8, TILE_SUBFMT_T2_SWMMAC_EVOD_DENSE, TILE_SUBFMT_T2_WMMA_IU4_DENSE,
    TILE_SUBFMT_T3_SPARSE_FINE_IU4, TILE_SUBFMT_T4_DUAL_S4U4_SWMMAC,
    TILE_SUBFMT_T4_SWMMAC_IU8_2OF4, TILE_SUBFMT_T4_WMMA_IU8_DENSE,
    TILE_SUBFMT_T5_DIRECT_8OCT_IU8_IU4_SP4, TILE_SUBFMT_T5_DUAL_16B_IU8,
    TILE_SUBFMT_T5_DYADIC_EXPDELTA_IU8, TILE_SUBFMT_T5_HYBRID_12B_IU8_DN4,
    TILE_SUBFMT_T5_HYBRID_12B_IU8_SP4, TILE_SUBFMT_T5_HYBRID_16B_IU8_SP8,
    TILE_SUBFMT_T5_MEMSAVER_SM8_SH4, TILE_SUBFMT_T6_SPLIT3_24B_IU8,
    TILE_SUBFMT_T6_SPLIT4_28B_IU8_IU4, TILE_SUBFMT_T6_SPLIT4_32B_IU8, V3_TILE_PLANE_MAGIC,
};
use crate::codec::dyadic_bijections::{
    e2m1_nib_to_f32, exact_pow2_f32, f32_to_bf16_bits_rne_nan_safe, f64_to_nearest_raw_elem,
    mixed_s4u4_combine, mixed_s4u4_split, neg_zero_dtype_pattern, peel_signed_coarse_plus_s4,
    push_raw_elem_le, raw_elem_to_f64, read_raw_elem_u64, select_exact_2of4_pair_quad,
    sign_extend_i4, try_fit_exact_pow2_f32_scale_slice,
};
use crate::codec::gpu_execution_metadata::{
    encode_dyadic_outlier_lanes_for_elem, encode_dyadic_outlier_lanes_for_elem_capped,
    try_attach_gpu_exec_meta_to_payload, unpack_int4_qzeros_with_offset, GpuExecMetaExtraInputs,
};
use crate::codec::orthogonal_transforms::{
    block64_rademacher_signs, forward_h64_block_exact, inverse_h64_block_exact,
};
use crate::common::binary_io::{pad256, pad8};
use std::mem::size_of;

/// Internal encoded representation of a single `[16 x 64]` Wave32 Matrix-Core tile prior to
/// Structure-of-Arrays plane concatenation in `encode_v3_swizzled_wave32_grid`.
///
/// Used by: `try_tile_t1_sparse2of4`, `try_tile_natural_int4`, `try_tile_natural_int8`,
/// `try_tile_h64_cascade`, `try_tile_exact_natural_bitstrip`, and `encode_v3_swizzled_wave32_grid`.
/// Calls: None.
#[derive(Clone)]
struct EncodedWave32Tile {
    tier: TopsTierV3,
    encoding: u8,
    elem_dtype: DtypeCode,
    subfmt: u8,
    scale_fmt: u8,
    va_slices: u8,
    aux_stride_64: u8,
    h64: bool,
    va_bytes: Vec<u8>,
    aux_bytes: Vec<u8>,
    scale_bytes: Vec<u8>,
    nat_csr: Vec<(u32, f64)>,
    h64_csr: Vec<(u32, f64)>,
    row_w_sums: [f32; 16],
}

impl EncodedWave32Tile {
    /// Return the total serialized byte footprint of this tile (`va + aux + scales + csr_stride * outliers`).
    ///
    /// Used by: `encode_v3_swizzled_wave32_grid`.
    /// Calls: `Vec::len`.
    #[inline]
    fn total_tile_bytes(&self, csr_stride: usize) -> usize {
        self.va_bytes.len()
            + self.aux_bytes.len()
            + self.scale_bytes.len()
            + (self.nat_csr.len() + self.h64_csr.len()) * csr_stride
    }
}

/// Serialize 16 per-row `f32` scales into `64` little-endian bytes (`TILE_SCALE_F32_16`).
///
/// Used by: Swizzled tile encoders in this module and `crate::runtime::plan_binder`.
/// Calls: `f32::to_bits`, `u32::to_le_bytes`.
#[inline]
pub(crate) fn pack_f32_16_scales(sc: &[f32; 16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    for &s in sc {
        out.extend_from_slice(&s.to_bits().to_le_bytes());
    }
    out
}

/// Serialize 16 per-row `f32` scales followed by 16 per-row `f32` effective zero-point offsets
/// into `128` little-endian bytes (`TILE_SCALE_F32_AFFINE_16`).
///
/// Used by: `try_tile_natural_int4`.
/// Calls: `f32::to_bits`, `u32::to_le_bytes`.
#[inline]
fn pack_f32_affine_16_scales(sc: &[f32; 16], zp: &[f32; 16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(128);
    for &s in sc {
        out.extend_from_slice(&s.to_bits().to_le_bytes());
    }
    for &z in zp {
        out.extend_from_slice(&z.to_bits().to_le_bytes());
    }
    out
}

/// Serialize 16 per-row `f32` coarse scales followed by 16 per-row `f32` fine scales into `64`
/// little-endian `BF16` bytes (`TILE_SCALE_BF16_PAIR_16`: `[sc_hi: 16 x bf16 | sc_lo: 16 x bf16]`).
///
/// Mathematical exactness: Called exclusively on exact dyadic powers of two (`low 16 bits == 0`),
/// so `(s.to_bits() >> 16) as u16` is 100% lossless (`0` rounding).
///
/// Used by: `pack_subfmt4_fine_iu4_from_q8` (`subfmt 4`).
/// Calls: `f32::to_bits`, `u16::to_le_bytes`.
#[inline]
pub(crate) fn pack_bf16_pair_16_scales(sc_hi: &[f32; 16], sc_lo: &[f32; 16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    for &s in sc_hi {
        let bf = (s.to_bits() >> 16) as u16;
        out.extend_from_slice(&bf.to_le_bytes());
    }
    for &s in sc_lo {
        let bf = (s.to_bits() >> 16) as u16;
        out.extend_from_slice(&bf.to_le_bytes());
    }
    out
}

/// Serialize 16 per-row biased top exponents `e_top[r]: u8` (`0` = exact zero row scale `0.0`,
/// `1..=254` = exact power-of-two scale `2^(e_top - exp_bias)`) into `16` bytes (`TILE_SCALE_EXP8_16`).
///
/// Used by: `pack_subfmt9_iu8_sp4_from_q12` (`subfmt 9`), `try_tile_exact_natural_direct_load` (`subfmt 20`),
/// and `try_tile_exact_natural_dyadic_fallback` (`subfmt 21`).
/// Calls: `[u8]::to_vec`.
#[inline]
pub(crate) fn pack_exp8_16_scales(e_tops: &[u8; 16]) -> Vec<u8> {
    e_tops.to_vec()
}

/// Swizzle `[16 x 32]` 2-of-4 compressed 4-bit nibbles and `[16 x 16]` 4-bit selector nibbles into
/// `256` `va` bytes (`32 lanes x 8 B`) and `128` `aux` bytes (`32 lanes x 4 B` `vidx`) for
/// `v_swmmac_i32_16x16x64_iu4`.
///
/// Mathematical exactness: Lane `(half << 4) | row_m` receives quads `half * 8 .. half * 8 + 8`
/// (`16` compressed nibbles = `8` bytes in `va` and `8` 4-bit selectors = `32` bits in `aux`),
/// matching the exact Wave32 operand register mapping of `v_swmmac_i32_16x16x64_iu4`.
///
/// Used by: `try_tile_t1_sparse2of4` and `try_tile_h64_cascade`.
/// Calls: `u32::to_le_bytes`.
#[inline]
pub(crate) fn pack_va_swmmac_iu4_2of4_tile(
    nibs_32: &[[u8; 32]; 16],
    sels_16: &[[u8; 16]; 16],
) -> (Vec<u8>, Vec<u8>) {
    let mut va = vec![0u8; 256];
    let mut aux = vec![0u8; 128];
    for half in 0..2usize {
        for row_m in 0..16usize {
            let lane = (half << 4) | row_m;
            let mut vidx = 0u32;
            for q in 0..8usize {
                let gq = half * 8 + q;
                let a0 = nibs_32[row_m][gq * 2] & 0xF;
                let a1 = nibs_32[row_m][gq * 2 + 1] & 0xF;
                va[lane * 8 + q] = a0 | (a1 << 4);
                let sel4 = (sels_16[row_m][gq] & 0xF) as u32;
                vidx |= sel4 << (4 * q);
            }
            aux[lane * 4..lane * 4 + 4].copy_from_slice(&vidx.to_le_bytes());
        }
    }
    (va, aux)
}

/// Swizzle `[16 x 64]` dense 4-bit nibbles into `512` `va` bytes (`2` `256`-byte slices covering
/// `k = 0..31` and `k = 32..63`) for `v_wmma_i32_16x16x32_iu4`.
///
/// Used by: `try_tile_natural_int4`, `try_tile_h64_cascade`, and `try_tile_exact_natural_bitstrip`.
/// Calls: None.
#[inline]
pub(crate) fn pack_va_wmma_iu4_dense_tile(nibs_64: &[[u8; 64]; 16]) -> Vec<u8> {
    let mut va = vec![0u8; 512];
    for s in 0..2usize {
        for half in 0..2usize {
            for row_m in 0..16usize {
                let lane = (half << 4) | row_m;
                let base_j = s * 32 + half * 16;
                for b in 0..8usize {
                    let n0 = nibs_64[row_m][base_j + 2 * b] & 0xF;
                    let n1 = nibs_64[row_m][base_j + 2 * b + 1] & 0xF;
                    va[s * 256 + lane * 8 + b] = n0 | (n1 << 4);
                }
            }
        }
    }
    va
}

/// Swizzle `[16 x 64]` dense 4-bit nibbles into `512` `va` bytes split into an even-pair `{0,1}`
/// `256`-byte slice (`0..256`) and an odd-pair `{2,3}` `256`-byte slice (`256..512`) so two
/// `v_swmmac_i32_16x16x64_iu4` instructions with constant selectors `0x44444444` and `0xEEEEEEEE`
/// evaluate all 64 columns without dynamic selector loads.
///
/// Used by: `try_tile_h64_cascade` (`subfmt 3, 4, 6`).
/// Calls: None.
#[inline]
pub(crate) fn pack_va_swmmac_evod_dense_tile(nibs_64: &[[u8; 64]; 16]) -> Vec<u8> {
    let mut va = vec![0u8; 512];
    for half in 0..2usize {
        for row_m in 0..16usize {
            let lane = (half << 4) | row_m;
            for q in 0..8usize {
                let gq = half * 8 + q;
                let base_j = gq * 4;
                let e0 = nibs_64[row_m][base_j] & 0xF;
                let e1 = nibs_64[row_m][base_j + 1] & 0xF;
                let o0 = nibs_64[row_m][base_j + 2] & 0xF;
                let o1 = nibs_64[row_m][base_j + 3] & 0xF;
                va[lane * 8 + q] = e0 | (e1 << 4);
                va[256 + lane * 8 + q] = o0 | (o1 << 4);
            }
        }
    }
    va
}

/// Swizzle `[16 x 32]` 2-of-4 compressed 8-bit integers and `[16 x 16]` 4-bit selectors into
/// `512` `va` bytes (`2` `256`-byte slices) and `128` `aux` bytes (`2` `64`-byte `u16` selector
/// slices) for `v_swmmac_i32_16x16x32_iu8`.
///
/// Mathematical exactness: On AMD RDNA 4 (`gfx1201`), both `half = 0` and `half = 1` lanes read
/// `vidx[15:0]`, so each half stores its 4 quad selectors (`16` bits) in `aux[s * 64 + lane * 2 .. +2]`.
///
/// Used by: `try_tile_natural_int8`, `try_tile_h64_cascade`, and `try_tile_exact_natural_bitstrip`.
/// Calls: `u16::to_le_bytes`.
#[inline]
pub(crate) fn pack_va_swmmac_iu8_2of4_tile(
    vals_32: &[[u8; 32]; 16],
    sels_16: &[[u8; 16]; 16],
) -> (Vec<u8>, Vec<u8>) {
    let mut va = vec![0u8; 512];
    let mut aux = vec![0u8; 128];
    for s in 0..2usize {
        for half in 0..2usize {
            for row_m in 0..16usize {
                let lane = (half << 4) | row_m;
                let mut vidx16 = 0u16;
                for q in 0..4usize {
                    let gq = s * 8 + half * 4 + q;
                    va[s * 256 + lane * 8 + 2 * q] = vals_32[row_m][gq * 2];
                    va[s * 256 + lane * 8 + 2 * q + 1] = vals_32[row_m][gq * 2 + 1];
                    vidx16 |= ((sels_16[row_m][gq] & 0xF) as u16) << (4 * q);
                }
                let aux_off = s * 64 + lane * 2;
                aux[aux_off..aux_off + 2].copy_from_slice(&vidx16.to_le_bytes());
            }
        }
    }
    (va, aux)
}

/// Pack `[16 x 64]` 1-bit sign flags into `128` `aux` bytes (`32 lanes x 4 B` = `32` sign bits per lane)
/// aligned with the 4 `k = 16` Wave32 groups (`g = 0..3`, `jb = 0..7`) for `F16` `subfmt 16`.
///
/// Used by: `try_tile_exact_natural_bitstrip`.
/// Calls: `u32::to_le_bytes`.
#[inline]
pub(crate) fn pack_va_dyadic_sign_aux(sign_64: &[[u8; 64]; 16]) -> Vec<u8> {
    let mut aux = vec![0u8; 128];
    for half in 0..2usize {
        for r in 0..16usize {
            let lane = (half << 4) | r;
            let mut w = 0u32;
            for g in 0..4usize {
                let base_j = g * 16 + half * 8;
                for jb in 0..8usize {
                    if (sign_64[r][base_j + jb] & 1) != 0 {
                        w |= 1u32 << (g * 8 + jb);
                    }
                }
            }
            aux[lane * 4..lane * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    aux
}

/// Pack `[16 x 64]` 4-bit dyadic upper nibbles into `512` `va` bytes (`2` `256`-byte slices, each
/// holding two 32-bit words covering `8` 4-bit nibbles per group `g`) for `subfmt 16`.
///
/// Used by: `try_tile_exact_natural_bitstrip`.
/// Calls: `u32::to_le_bytes`.
#[inline]
fn pack_va_dyadic_nibble_slices(nib_64: &[[u8; 64]; 16]) -> Vec<u8> {
    let mut va = vec![0u8; 512];
    for g_pair in 0..2usize {
        for half in 0..2usize {
            for r in 0..16usize {
                let lane = (half << 4) | r;
                let dst = g_pair * 256 + lane * 8;
                for sub in 0..2usize {
                    let g = g_pair * 2 + sub;
                    let base_j = g * 16 + half * 8;
                    let mut w = 0u32;
                    for jb in 0..8usize {
                        w |= ((nib_64[r][base_j + jb] & 0xF) as u32) << (jb * 4);
                    }
                    va[dst + sub * 4..dst + sub * 4 + 4].copy_from_slice(&w.to_le_bytes());
                }
            }
        }
    }
    va
}

/// Pack `[16 x 64]` 2-bit dyadic crumbs into `256` `va` bytes (`1` `256`-byte slice, `32` crumbs =
/// `64` bits per lane across `g = 0..3`, `jb = 0..7`) for `F16` `subfmt 16`.
///
/// Used by: `try_tile_exact_natural_bitstrip`.
/// Calls: `u32::to_le_bytes`.
#[inline]
pub(crate) fn pack_va_dyadic_crumb_slice(crumb_64: &[[u8; 64]; 16]) -> Vec<u8> {
    let mut va = vec![0u8; 256];
    for half in 0..2usize {
        for r in 0..16usize {
            let lane = (half << 4) | r;
            let dst = lane * 8;
            for w_idx in 0..2usize {
                let mut w = 0u32;
                for sub in 0..2usize {
                    let g = w_idx * 2 + sub;
                    let base_j = g * 16 + half * 8;
                    for jb in 0..8usize {
                        w |= ((crumb_64[r][base_j + jb] & 0x3) as u32) << (sub * 16 + jb * 2);
                    }
                }
                va[dst + w_idx * 4..dst + w_idx * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
    }
    va
}

/// Swizzle `[16 x 64]` 8-bit bytes into `1,024` `va` bytes (`4` `256`-byte slices corresponding to
/// `k`-groups `0..15`, `16..31`, `32..47`, and `48..63`) for `v_wmma_i32_16x16x16_iu8`.
///
/// Mathematical exactness: Each `256`-byte slice places `bytes_64[row_m][g*16 + half*8 .. +8]` at
/// `g * 256 + ((half << 4) | row_m) * 8`, so a single coalesced `dwordx2` (`64`-bit) vector load per
/// Wave32 lane feeds `v_wmma_i32_16x16x16_iu8` directly (`va = *sp`).
///
/// Used by: Tile encoders in this module and `crate::runtime::plan_binder`.
/// Calls: `copy_from_slice`.
#[inline]
pub(crate) fn pack_va_wmma_iu8_dense_tile(bytes_64: &[[u8; 64]; 16]) -> Vec<u8> {
    let mut va = vec![0u8; 1024];
    for g in 0..4usize {
        for half in 0..2usize {
            for row_m in 0..16usize {
                let lane = (half << 4) | row_m;
                let src_off = g * 16 + half * 8;
                let dst_off = g * 256 + lane * 8;
                va[dst_off..dst_off + 8].copy_from_slice(&bytes_64[row_m][src_off..src_off + 8]);
            }
        }
    }
    va
}

/// Swizzle `[16 x 64]` 4-bit `NVFP4` `E2M1` nibbles into `512` `va` bytes (`4` `128`-byte `k = 16`
/// groups, pairing column `b` in the low nibble with column `b + 4` in the high nibble per lane
/// `u32` word) for `TILE_SUBFMT_T2_NVFP4_WMMA_IU8` (`subfmt 8`).
///
/// Used by: `encode_v3_swizzled_wave32_grid` and `crate::runtime`.
/// Calls: None.
#[inline]
pub fn pack_va_nvfp4_wmma_iu8_tile(nibs_64: &[[u8; 64]; 16]) -> Vec<u8> {
    let mut va = vec![0u8; 512];
    for g in 0..4usize {
        for half in 0..2usize {
            for row_m in 0..16usize {
                let lane = (half << 4) | row_m;
                let base_j = g * 16 + half * 8;
                let dst_off = g * 128 + lane * 4;
                for b in 0..4usize {
                    let lo = nibs_64[row_m][base_j + b] & 0xF;
                    let hi = nibs_64[row_m][base_j + b + 4] & 0xF;
                    va[dst_off + b] = lo | (hi << 4);
                }
            }
        }
    }
    va
}

/// Attempt pre-`H_64` natural 2-of-4 structured sparse 4-bit integer tile encoding (`subfmt 1`,
/// `1,531.0 TOPS`, `384 B/tile` unit-scaled or `448 B/tile` with `f32` row scales).
///
/// Mathematical exactness: Under `tol == 0.0` (the universal lossless invariant), succeeds iff every
/// 4-element quad has `<= 2` nonzeros and every row fits `[-8, +7] * 2^shift` with `0`-ULP exactness.
///
/// Used by: `encode_v3_swizzled_wave32_grid` and `encode_canonical_gptq_awq_matrix_core`.
/// Calls: `select_exact_2of4_pair_quad`, `e2m1_nib_to_f32`, `pack_va_swmmac_iu4_2of4_tile`,
/// `tile_scale_stride_bytes`, `try_fit_exact_pow2_f32_scale_slice`, `pack_f32_16_scales`.
fn try_tile_t1_sparse2of4(
    dtype: DtypeCode,
    raw_16: &[[u64; 64]; 16],
    vals_16: &[[f64; 64]; 16],
    native_tile_bytes: usize,
) -> Option<EncodedWave32Tile> {
    if dtype == DtypeCode::Nvfp4 {
        if 384 >= native_tile_bytes {
            return None;
        }
        let mut nibs_32 = [[0u8; 32]; 16];
        let mut sels_16 = [[0u8; 16]; 16];
        let mut row_w_sums = [0.0f32; 16];
        for r in 0..16 {
            let mut ws = 0.0f64;
            for q in 0..16 {
                let qb = q * 4;
                let active = [
                    ((raw_16[r][qb] & 0x7) as u8) != 0,
                    ((raw_16[r][qb + 1] & 0x7) as u8) != 0,
                    ((raw_16[r][qb + 2] & 0x7) as u8) != 0,
                    ((raw_16[r][qb + 3] & 0x7) as u8) != 0,
                ];
                let (sel, l0, l1) = select_exact_2of4_pair_quad(active)?;
                sels_16[r][q] = sel;
                let n0 = (raw_16[r][qb + l0] & 0xF) as u8;
                let n1 = (raw_16[r][qb + l1] & 0xF) as u8;
                nibs_32[r][q * 2] = n0;
                nibs_32[r][q * 2 + 1] = n1;
                ws += (e2m1_nib_to_f32(n0) + e2m1_nib_to_f32(n1)) as f64;
            }
            row_w_sums[r] = ws as f32;
        }
        let (va_bytes, aux_bytes) = pack_va_swmmac_iu4_2of4_tile(&nibs_32, &sels_16);
        return Some(EncodedWave32Tile {
            tier: TopsTierV3::T1Sparse2of4,
            encoding: ENC_SPARSE_2OF4,
            elem_dtype: DtypeCode::Nvfp4,
            subfmt: TILE_SUBFMT_T1_SWMMAC_IU4_2OF4,
            scale_fmt: TILE_SCALE_NONE,
            va_slices: 1,
            aux_stride_64: 2,
            h64: false,
            va_bytes,
            aux_bytes,
            scale_bytes: Vec::new(),
            nat_csr: Vec::new(),
            h64_csr: Vec::new(),
            row_w_sums,
        });
    }

    let is_int_unit = matches!(
        dtype,
        DtypeCode::I4 | DtypeCode::U4 | DtypeCode::I8 | DtypeCode::U8
    );
    let scale_fmt = if is_int_unit {
        TILE_SCALE_NONE
    } else {
        TILE_SCALE_F32_16
    };
    let est_bytes = 384 + tile_scale_stride_bytes(scale_fmt);
    if est_bytes >= native_tile_bytes {
        return None;
    }

    let mut nibs_32 = [[0u8; 32]; 16];
    let mut sels_16 = [[0u8; 16]; 16];
    let mut scales = [1.0f32; 16];
    let mut row_w_sums = [0.0f32; 16];

    for r in 0..16 {
        if is_int_unit {
            let mut ws = 0.0f64;
            for q in 0..16 {
                let qb = q * 4;
                let mut active = [false; 4];
                for l in 0..4 {
                    let v = vals_16[r][qb + l] as i64;
                    if !(-8..=7).contains(&v) {
                        return None;
                    }
                    active[l] = v != 0;
                }
                let (sel, l0, l1) = select_exact_2of4_pair_quad(active)?;
                sels_16[r][q] = sel;
                let q0 = vals_16[r][qb + l0] as i8;
                let q1 = vals_16[r][qb + l1] as i8;
                nibs_32[r][q * 2] = (q0 as u8) & 0xF;
                nibs_32[r][q * 2 + 1] = (q1 as u8) & 0xF;
                ws += (q0 as f64) + (q1 as f64);
            }
            row_w_sums[r] = ws as f32;
        } else {
            let (sc_hw, qs) =
                try_fit_exact_pow2_f32_scale_slice(dtype, &raw_16[r], &vals_16[r], -8, 7)?;
            let mut ws = 0.0f64;
            for q in 0..16 {
                let qb = q * 4;
                let active = [
                    qs[qb] != 0,
                    qs[qb + 1] != 0,
                    qs[qb + 2] != 0,
                    qs[qb + 3] != 0,
                ];
                let (sel, l0, l1) = select_exact_2of4_pair_quad(active)?;
                sels_16[r][q] = sel;
                let q0 = qs[qb + l0] as i8;
                let q1 = qs[qb + l1] as i8;
                nibs_32[r][q * 2] = (q0 as u8) & 0xF;
                nibs_32[r][q * 2 + 1] = (q1 as u8) & 0xF;
                ws += ((q0 as f64) + (q1 as f64)) * (sc_hw as f64);
            }
            scales[r] = sc_hw;
            row_w_sums[r] = ws as f32;
        }
    }

    let (va_bytes, aux_bytes) = pack_va_swmmac_iu4_2of4_tile(&nibs_32, &sels_16);
    let scale_bytes = if is_int_unit {
        Vec::new()
    } else {
        pack_f32_16_scales(&scales)
    };
    Some(EncodedWave32Tile {
        tier: TopsTierV3::T1Sparse2of4,
        encoding: ENC_SPARSE_2OF4,
        elem_dtype: DtypeCode::I4,
        subfmt: TILE_SUBFMT_T1_SWMMAC_IU4_2OF4,
        scale_fmt,
        va_slices: 1,
        aux_stride_64: 2,
        h64: false,
        va_bytes,
        aux_bytes,
        scale_bytes,
        nat_csr: Vec::new(),
        h64_csr: Vec::new(),
        row_w_sums,
    })
}

/// Attempt exact natural 4-bit integer tile encoding (`subfmt 2` symmetric `[-8, +7]` or `subfmt 14`
/// asymmetric affine `[0, 15] * scale + zp` shifted to `[-8, +7]`).
///
/// Used by: `encode_v3_swizzled_wave32_grid`.
/// Calls: `pack_va_wmma_iu4_dense_tile`, `try_fit_exact_pow2_f32_scale_slice`, `pack_f32_16_scales`,
/// `f64_to_nearest_raw_elem`, `pack_f32_affine_16_scales`.
fn try_tile_natural_int4(
    dtype: DtypeCode,
    raw_16: &[[u64; 64]; 16],
    vals_16: &[[f64; 64]; 16],
    native_tile_bytes: usize,
    allow_equal_size: bool,
) -> Option<EncodedWave32Tile> {
    if dtype == DtypeCode::I4 || dtype == DtypeCode::U4 {
        if !allow_equal_size && 512 >= native_tile_bytes {
            return None;
        }
        let mut nibs_64 = [[0u8; 64]; 16];
        let mut row_w_sums = [0.0f32; 16];
        for r in 0..16 {
            let mut ws = 0.0f64;
            for j in 0..64 {
                let v = vals_16[r][j] as i32;
                let q_i4 = if dtype == DtypeCode::U4 {
                    (v - 8) as i8
                } else {
                    v as i8
                };
                nibs_64[r][j] = (q_i4 as u8) & 0xF;
                ws += vals_16[r][j];
            }
            row_w_sums[r] = ws as f32;
        }
        return Some(EncodedWave32Tile {
            tier: TopsTierV3::T2H64Slice1OrFp4,
            encoding: ENC_MULTI_SLICE_INT4,
            elem_dtype: DtypeCode::I4,
            subfmt: TILE_SUBFMT_T2_WMMA_IU4_DENSE,
            scale_fmt: TILE_SCALE_NONE,
            va_slices: 2,
            aux_stride_64: 0,
            h64: false,
            va_bytes: pack_va_wmma_iu4_dense_tile(&nibs_64),
            aux_bytes: Vec::new(),
            scale_bytes: Vec::new(),
            nat_csr: Vec::new(),
            h64_csr: Vec::new(),
            row_w_sums,
        });
    }

    let is_int = matches!(dtype, DtypeCode::I8 | DtypeCode::U8);
    let sym_bytes = if is_int { 512 } else { 576 };
    if sym_bytes < native_tile_bytes {
        let mut ok_sym = true;
        let mut nibs_64 = [[0u8; 64]; 16];
        let mut scales = [1.0f32; 16];
        let mut row_w_sums = [0.0f32; 16];
        for r in 0..16 {
            if is_int {
                let mut ws = 0.0f64;
                for j in 0..64 {
                    let v = vals_16[r][j] as i32;
                    if !(-8..=7).contains(&v) {
                        ok_sym = false;
                        break;
                    }
                    nibs_64[r][j] = ((v as i8) as u8) & 0xF;
                    ws += v as f64;
                }
                if !ok_sym {
                    break;
                }
                row_w_sums[r] = ws as f32;
            } else if let Some((sc, qs)) =
                try_fit_exact_pow2_f32_scale_slice(dtype, &raw_16[r], &vals_16[r], -8, 7)
            {
                scales[r] = sc;
                let mut ws = 0.0f64;
                for j in 0..64 {
                    nibs_64[r][j] = ((qs[j] as i8) as u8) & 0xF;
                    ws += (qs[j] as f64) * (sc as f64);
                }
                row_w_sums[r] = ws as f32;
            } else {
                ok_sym = false;
                break;
            }
        }
        if ok_sym {
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T2H64Slice1OrFp4,
                encoding: ENC_MULTI_SLICE_INT4,
                elem_dtype: DtypeCode::I4,
                subfmt: TILE_SUBFMT_T2_WMMA_IU4_DENSE,
                scale_fmt: if is_int {
                    TILE_SCALE_NONE
                } else {
                    TILE_SCALE_F32_16
                },
                va_slices: 2,
                aux_stride_64: 0,
                h64: false,
                va_bytes: pack_va_wmma_iu4_dense_tile(&nibs_64),
                aux_bytes: Vec::new(),
                scale_bytes: if is_int {
                    Vec::new()
                } else {
                    pack_f32_16_scales(&scales)
                },
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }

    if 640 < native_tile_bytes {
        let mut ok_aff = true;
        let mut nibs_64 = [[0u8; 64]; 16];
        let mut scales = [1.0f32; 16];
        let mut zps_eff = [0.0f32; 16];
        let mut row_w_sums = [0.0f32; 16];
        for r in 0..16 {
            if is_int {
                let mut min_v = i32::MAX;
                let mut max_v = i32::MIN;
                for j in 0..64 {
                    let v = vals_16[r][j] as i32;
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                }
                if max_v - min_v > 15 {
                    ok_aff = false;
                    break;
                }
                let mut ws = 0.0f64;
                for j in 0..64 {
                    let u4 = (vals_16[r][j] as i32) - min_v;
                    let q_i4 = (u4 - 8) as i8;
                    nibs_64[r][j] = (q_i4 as u8) & 0xF;
                    ws += vals_16[r][j];
                }
                scales[r] = 1.0;
                zps_eff[r] = (min_v + 8) as f32;
                row_w_sums[r] = ws as f32;
            } else {
                let Some((sc, qs)) =
                    try_fit_exact_pow2_f32_scale_slice(dtype, &raw_16[r], &vals_16[r], -256, 256)
                else {
                    ok_aff = false;
                    break;
                };
                let mut min_q = i16::MAX;
                let mut max_q = i16::MIN;
                for &q in &qs {
                    min_q = min_q.min(q);
                    max_q = max_q.max(q);
                }
                if (max_q as i32) - (min_q as i32) > 15 {
                    ok_aff = false;
                    break;
                }
                let zp_eff = ((min_q as i32 + 8) as f64 * (sc as f64)) as f32;
                let mut ws = 0.0f64;
                for j in 0..64 {
                    let u4 = (qs[j] as i32) - (min_q as i32);
                    let q_i4 = (u4 - 8) as i8;
                    let rec = (q_i4 as f64) * (sc as f64) + (zp_eff as f64);
                    if f64_to_nearest_raw_elem(dtype, rec) != raw_16[r][j] {
                        ok_aff = false;
                        break;
                    }
                    nibs_64[r][j] = (q_i4 as u8) & 0xF;
                    ws += rec;
                }
                if !ok_aff {
                    break;
                }
                scales[r] = sc;
                zps_eff[r] = zp_eff;
                row_w_sums[r] = ws as f32;
            }
        }
        if ok_aff {
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T2H64Slice1OrFp4,
                encoding: ENC_MULTI_SLICE_INT4,
                elem_dtype: DtypeCode::I4,
                subfmt: TILE_SUBFMT_T2_ASYM_AFFINE_IU4,
                scale_fmt: TILE_SCALE_F32_AFFINE_16,
                va_slices: 2,
                aux_stride_64: 0,
                h64: false,
                va_bytes: pack_va_wmma_iu4_dense_tile(&nibs_64),
                aux_bytes: Vec::new(),
                scale_bytes: pack_f32_affine_16_scales(&scales, &zps_eff),
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }
    None
}

/// Pack a `[16 x 64]` signed integer tile `q8` (`q8[r][j] in [-136, +119]`) and exact power-of-two
/// fine row scales `scales_lo` into `subfmt 4` (`TILE_SUBFMT_T3_SPARSE_FINE_IU4`, `960 B` =
/// `512 B` dense `INT4` coarse + `256 B` `2:4` sparse `INT4` fine + `128 B` `aux` + `64 B`
/// `TILE_SCALE_BF16_PAIR_16` with `sc_hi[r] = 16.0 * sc_lo[r]`, `765.5 TOPS`).
///
/// Mathematical exactness: Certified by `Hadamard64AndResidualPeeling.lean::fine_slice_2of4_16x_distortion_cut`
/// (`L901`), `Hadamard64AndResidualPeeling.lean::signed_coarse_s4_2of4_peel_bijection_exact`
/// (`L1163`, `HiMin = -8, HiMax = 7, 16 * hi + lo_s4 == v` across `[-136, +119]`), and
/// `Sparse2of4AndCoalescing.lean::quad_3mode_2of4_decomposition_exact` (`L187`, `<= 2` nonzero `lo_s4` per quad).
///
/// Used by: `pack_swizzled_lpb7_plane_a_tile`, `try_tile_subfmt4_fine_iu4`, and `try_tile_h64_cascade`.
/// Calls: `peel_signed_coarse_plus_s4`, `select_exact_2of4_pair_quad`, `pack_va_swmmac_evod_dense_tile`,
/// `pack_va_swmmac_iu4_2of4_tile`, `pack_bf16_pair_16_scales`.
fn pack_subfmt4_fine_iu4_from_q8(
    q8: &[[i32; 64]; 16],
    scales_lo: &[f32; 16],
    h64: bool,
) -> Option<EncodedWave32Tile> {
    let mut hi_64 = [[0u8; 64]; 16];
    let mut lo_32 = [[0u8; 32]; 16];
    let mut sels_16 = [[0u8; 16]; 16];
    let mut sc_hi = [0.0f32; 16];
    let mut sc_lo = [0.0f32; 16];
    let mut row_w_sums = [0.0f32; 16];

    for r in 0..16 {
        let row_zero = q8[r].iter().all(|&v| v == 0) || scales_lo[r] == 0.0;
        if !row_zero {
            let bits = scales_lo[r].to_bits();
            let exp8 = ((bits >> 23) & 0xFF) as i32;
            if (bits & 0x807F_FFFF) != 0 || !(1..=250).contains(&exp8) {
                return None;
            }
            sc_lo[r] = scales_lo[r];
            sc_hi[r] = f32::from_bits(((exp8 + 4) as u32) << 23);
        }
        let mut ws = 0.0f64;
        for q in 0..16 {
            let qb = q * 4;
            let mut lo_quad = [0i8; 4];
            let mut active = [false; 4];
            for l in 0..4 {
                let v = if row_zero { 0 } else { q8[r][qb + l] };
                if !(-136..=119).contains(&v) {
                    return None;
                }
                let (hi, lo_s4) = peel_signed_coarse_plus_s4(v);
                debug_assert!((-8..=7).contains(&hi) && 16 * hi + (lo_s4 as i32) == v);
                hi_64[r][qb + l] = ((hi as i8) as u8) & 0xF;
                lo_quad[l] = lo_s4;
                active[l] = lo_s4 != 0;
                ws += (v as f64) * (sc_lo[r] as f64);
            }
            let (sel, l0, l1) = select_exact_2of4_pair_quad(active)?;
            sels_16[r][q] = sel;
            lo_32[r][q * 2] = (lo_quad[l0] as u8) & 0xF;
            lo_32[r][q * 2 + 1] = (lo_quad[l1] as u8) & 0xF;
        }
        row_w_sums[r] = ws as f32;
    }

    let mut va_bytes = pack_va_swmmac_evod_dense_tile(&hi_64);
    let (sp_va, aux_bytes) = pack_va_swmmac_iu4_2of4_tile(&lo_32, &sels_16);
    va_bytes.extend_from_slice(&sp_va);
    Some(EncodedWave32Tile {
        tier: TopsTierV3::T3H64FineSlice,
        encoding: ENC_FINE_SLICE_2OF4,
        elem_dtype: DtypeCode::I4,
        subfmt: TILE_SUBFMT_T3_SPARSE_FINE_IU4,
        scale_fmt: TILE_SCALE_BF16_PAIR_16,
        va_slices: 3,
        aux_stride_64: 2,
        h64,
        va_bytes,
        aux_bytes,
        scale_bytes: pack_bf16_pair_16_scales(&sc_hi, &sc_lo),
        nat_csr: Vec::new(),
        h64_csr: Vec::new(),
        row_w_sums,
    })
}

/// Pack one `[16 x 64]` `LPB7` `Plane-A` tile (`q8_tile` and unified `EXP8_16` `etops` at `exp_bias = 141`)
/// at `tile_id` into `pdata_a` according to `shdr` across `shdr.subfmt in {1, 2, 4, 5, 6, 7}`.
///
/// Mathematical exactness: Reuses the canonical Wave32 Structure-of-Arrays tile packers (including
/// `pack_subfmt4_fine_iu4_from_q8` for `subfmt 4`) so `ExactFunnel` `Plane-A` and standalone Matrix-Core
/// tiles share a single packing implementation (`Core Rule 2`).
///
/// Used by: `crate::codec::exact_funnel_planes::encode_v3_multidtype_lpb7_funnel_grid`.
/// Calls: `tile_scale_stride_bytes`, `pack_va_wmma_iu8_dense_tile`, `mixed_s4u4_split`,
/// `pack_va_swmmac_evod_dense_tile`, `select_exact_2of4_pair_quad`, `pack_va_swmmac_iu8_2of4_tile`,
/// `pack_subfmt4_fine_iu4_from_q8`, `pack_va_wmma_iu4_dense_tile`, `pack_va_swmmac_iu4_2of4_tile`.
pub(crate) fn pack_swizzled_lpb7_plane_a_tile(
    shdr: &SwizzledTilePlaneHeader,
    pdata_a: &mut [u8],
    tile_id: usize,
    q8_tile: &[[i8; 64]; 16],
    etops: &[u8; 16],
) -> Result<(), String> {
    let va_stride = (shdr.va_slices as usize) * 256;
    let aux_stride = (shdr.aux_stride_64 as usize) * 64;
    let sc_stride = tile_scale_stride_bytes(shdr.scale_fmt);
    let dst_va = (shdr.va_offset as usize) + tile_id * va_stride;
    let dst_aux = (shdr.aux_offset as usize) + tile_id * aux_stride;
    let dst_sc = (shdr.scale_offset as usize) + tile_id * sc_stride;
    match shdr.subfmt {
        TILE_SUBFMT_T4_WMMA_IU8_DENSE => {
            let mut b64 = [[0u8; 64]; 16];
            for rr in 0..16 {
                for j in 0..64 {
                    b64[rr][j] = q8_tile[rr][j] as u8;
                }
            }
            pdata_a[dst_va..dst_va + va_stride].copy_from_slice(&pack_va_wmma_iu8_dense_tile(&b64));
            pdata_a[dst_sc..dst_sc + sc_stride].copy_from_slice(etops);
        }
        TILE_SUBFMT_T4_DUAL_S4U4_SWMMAC => {
            let mut hi_64 = [[0u8; 64]; 16];
            let mut lo_64 = [[0u8; 64]; 16];
            for rr in 0..16 {
                for j in 0..64 {
                    let (h, l) = mixed_s4u4_split(q8_tile[rr][j]);
                    hi_64[rr][j] = (h as u8) & 0xF;
                    lo_64[rr][j] = l & 0xF;
                }
            }
            pdata_a[dst_va..dst_va + 512]
                .copy_from_slice(&pack_va_swmmac_evod_dense_tile(&hi_64));
            pdata_a[dst_va + 512..dst_va + 1024]
                .copy_from_slice(&pack_va_swmmac_evod_dense_tile(&lo_64));
            pdata_a[dst_sc..dst_sc + sc_stride].copy_from_slice(etops);
        }
        TILE_SUBFMT_T4_SWMMAC_IU8_2OF4 => {
            let mut vals_32 = [[0u8; 32]; 16];
            let mut sels_16 = [[0u8; 16]; 16];
            for rr in 0..16 {
                for q in 0..16 {
                    let qb = q * 4;
                    let active = [
                        q8_tile[rr][qb] != 0,
                        q8_tile[rr][qb + 1] != 0,
                        q8_tile[rr][qb + 2] != 0,
                        q8_tile[rr][qb + 3] != 0,
                    ];
                    let (sel, l0, l1) = select_exact_2of4_pair_quad(active)
                        .ok_or("LPB7 subfmt 5 2:4 invariant violated")?;
                    sels_16[rr][q] = sel;
                    vals_32[rr][q * 2] = q8_tile[rr][qb + l0] as u8;
                    vals_32[rr][q * 2 + 1] = q8_tile[rr][qb + l1] as u8;
                }
            }
            let (swiz_va, swiz_aux) = pack_va_swmmac_iu8_2of4_tile(&vals_32, &sels_16);
            pdata_a[dst_va..dst_va + va_stride].copy_from_slice(&swiz_va);
            pdata_a[dst_aux..dst_aux + aux_stride].copy_from_slice(&swiz_aux);
            pdata_a[dst_sc..dst_sc + sc_stride].copy_from_slice(etops);
        }
        TILE_SUBFMT_T3_SPARSE_FINE_IU4 => {
            let mut q8_i32 = [[0i32; 64]; 16];
            let mut sc_lo = [0.0f32; 16];
            for rr in 0..16 {
                let et = etops[rr] as u32;
                if et >= 15 {
                    sc_lo[rr] = f32::from_bits((et - 14) << 23);
                }
                for j in 0..64 {
                    q8_i32[rr][j] = q8_tile[rr][j] as i32;
                }
            }
            let enc = pack_subfmt4_fine_iu4_from_q8(&q8_i32, &sc_lo, false)
                .ok_or("LPB7 subfmt 4 tile pack invariant violated")?;
            pdata_a[dst_va..dst_va + va_stride].copy_from_slice(&enc.va_bytes);
            pdata_a[dst_aux..dst_aux + aux_stride].copy_from_slice(&enc.aux_bytes);
            pdata_a[dst_sc..dst_sc + sc_stride].copy_from_slice(&enc.scale_bytes);
        }
        TILE_SUBFMT_T2_WMMA_IU4_DENSE => {
            let mut nibs_64 = [[0u8; 64]; 16];
            for rr in 0..16 {
                for j in 0..64 {
                    nibs_64[rr][j] = (q8_tile[rr][j] as u8) & 0xF;
                }
            }
            pdata_a[dst_va..dst_va + va_stride].copy_from_slice(&pack_va_wmma_iu4_dense_tile(&nibs_64));
            pdata_a[dst_sc..dst_sc + sc_stride].copy_from_slice(etops);
        }
        TILE_SUBFMT_T1_SWMMAC_IU4_2OF4 => {
            let mut nibs_32 = [[0u8; 32]; 16];
            let mut sels_16 = [[0u8; 16]; 16];
            for rr in 0..16 {
                for q in 0..16 {
                    let qb = q * 4;
                    let active = [
                        q8_tile[rr][qb] != 0,
                        q8_tile[rr][qb + 1] != 0,
                        q8_tile[rr][qb + 2] != 0,
                        q8_tile[rr][qb + 3] != 0,
                    ];
                    let (sel, l0, l1) = select_exact_2of4_pair_quad(active)
                        .ok_or("LPB7 subfmt 1 2:4 invariant violated")?;
                    sels_16[rr][q] = sel;
                    nibs_32[rr][q * 2] = (q8_tile[rr][qb + l0] as u8) & 0xF;
                    nibs_32[rr][q * 2 + 1] = (q8_tile[rr][qb + l1] as u8) & 0xF;
                }
            }
            let (swiz_va, swiz_aux) = pack_va_swmmac_iu4_2of4_tile(&nibs_32, &sels_16);
            pdata_a[dst_va..dst_va + va_stride].copy_from_slice(&swiz_va);
            pdata_a[dst_aux..dst_aux + aux_stride].copy_from_slice(&swiz_aux);
            pdata_a[dst_sc..dst_sc + sc_stride].copy_from_slice(etops);
        }
        other => return Err(format!("unsupported LPB7 Plane-A subfmt {}", other)),
    }
    Ok(())
}

/// Attempt exact natural `T3` peeled `INT4 + 2:4 Sparse INT4` fine-slice tile encoding (`subfmt 4`,
/// `960 B/tile` < `1,024 B` native `INT8`/`FP8` and `< 2,048 B` native `BF16`/`FP16`, `765.5 TOPS`).
///
/// Used by: `encode_v3_swizzled_wave32_grid`.
/// Calls: `try_fit_exact_pow2_f32_scale_slice`, `pack_subfmt4_fine_iu4_from_q8`.
fn try_tile_subfmt4_fine_iu4(
    dtype: DtypeCode,
    raw_16: &[[u64; 64]; 16],
    vals_16: &[[f64; 64]; 16],
    max_tile_bytes: usize,
) -> Option<EncodedWave32Tile> {
    if 960 >= max_tile_bytes {
        return None;
    }
    let mut q8 = [[0i32; 64]; 16];
    let mut scales_lo = [1.0f32; 16];
    for r in 0..16 {
        if dtype == DtypeCode::I8 {
            for j in 0..64 {
                let q = (raw_16[r][j] as u8 as i8) as i32;
                if q > 119 {
                    return None;
                }
                q8[r][j] = q;
            }
        } else if dtype == DtypeCode::U8 {
            for j in 0..64 {
                let u = (raw_16[r][j] as u8) as i32;
                if u > 119 {
                    return None;
                }
                q8[r][j] = u;
            }
        } else {
            let (sc, qs) =
                try_fit_exact_pow2_f32_scale_slice(dtype, &raw_16[r], &vals_16[r], -136, 119)?;
            scales_lo[r] = sc;
            for j in 0..64 {
                q8[r][j] = qs[j] as i32;
            }
        }
    }
    pack_subfmt4_fine_iu4_from_q8(&q8, &scales_lo, false)
}

/// Pack a `[16 x 64]` signed `12`-bit integer tile `q12` (`q12[r][j] in [-2056, +2039]`) and exact
/// power-of-two fine row scales `scales_lo` into `subfmt 9` (`TILE_SUBFMT_T5_HYBRID_12B_IU8_SP4`,
/// `1,424 B` with `TILE_SCALE_EXP8_16` `exp_bias = 141` or `1,472 B` with `TILE_SCALE_F32_16`,
/// `306.2 TOPS` = dense `INT8` coarse + signed `2:4` sparse `INT4` fine).
///
/// Mathematical exactness: Certified by `Hadamard64AndResidualPeeling.lean::signed_coarse_s4_2of4_peel_bijection_exact`
/// (`L1163`, `HiMin = -128, HiMax = 127, 16 * hi + lo_s4 == v` across `[-2056, +2039]`) and
/// `Sparse2of4AndCoalescing.lean::quad_3mode_2of4_decomposition_exact` (`L187`, `<= 2` nonzero signed `lo_s4`
/// lanes per 4-column quad, matching `decode_swizzled_tile_rows_f64` and `gemm_direct_int_mc.hpp` `sign_extend_i4`).
///
/// Used by: `try_tile_subfmt9_iu8_sp4` and `try_tile_h64_cascade`.
/// Calls: `peel_signed_coarse_plus_s4`, `select_exact_2of4_pair_quad`, `pack_va_wmma_iu8_dense_tile`,
/// `pack_va_swmmac_iu4_2of4_tile`, `pack_exp8_16_scales`, `pack_f32_16_scales`.
fn pack_subfmt9_iu8_sp4_from_q12(
    q12: &[[i32; 64]; 16],
    scales_lo: &[f32; 16],
    h64: bool,
    max_tile_bytes: usize,
) -> Option<EncodedWave32Tile> {
    let mut hi8 = [[0u8; 64]; 16];
    let mut lo4_32 = [[0u8; 32]; 16];
    let mut sels_16 = [[0u8; 16]; 16];
    let mut e_top_u8 = [0u8; 16];
    let mut sc_f32 = [0.0f32; 16];
    let mut can_exp8 = !h64;
    let mut row_w_sums = [0.0f32; 16];

    for r in 0..16 {
        let row_zero = q12[r].iter().all(|&v| v == 0) || scales_lo[r] == 0.0;
        if !row_zero {
            let bits = scales_lo[r].to_bits();
            let exp8 = ((bits >> 23) & 0xFF) as i32;
            if (bits & 0x807F_FFFF) != 0 || !(1..=254).contains(&exp8) {
                return None;
            }
            sc_f32[r] = scales_lo[r];
            let pow2 = exp8 - 127;
            let et = pow2 + 141;
            if (1..=254).contains(&et) {
                e_top_u8[r] = et as u8;
            } else {
                can_exp8 = false;
            }
        }
        let mut ws = 0.0f64;
        for q in 0..16 {
            let qb = q * 4;
            let mut lo_quad = [0i8; 4];
            let mut active = [false; 4];
            for l in 0..4 {
                let v = if row_zero { 0 } else { q12[r][qb + l] };
                if !(-2056..=2039).contains(&v) {
                    return None;
                }
                let (hi, lo_s4) = peel_signed_coarse_plus_s4(v);
                debug_assert!((-128..=127).contains(&hi) && 16 * hi + (lo_s4 as i32) == v);
                hi8[r][qb + l] = (hi as i8) as u8;
                lo_quad[l] = lo_s4;
                active[l] = lo_s4 != 0;
                ws += (v as f64) * (sc_f32[r] as f64);
            }
            let (sel, l0, l1) = select_exact_2of4_pair_quad(active)?;
            sels_16[r][q] = sel;
            lo4_32[r][q * 2] = (lo_quad[l0] as u8) & 0xF;
            lo4_32[r][q * 2 + 1] = (lo_quad[l1] as u8) & 0xF;
        }
        row_w_sums[r] = ws as f32;
    }

    let (scale_fmt, scale_bytes) = if can_exp8 {
        if 1424 > max_tile_bytes {
            return None;
        }
        (TILE_SCALE_EXP8_16, pack_exp8_16_scales(&e_top_u8))
    } else {
        if 1472 > max_tile_bytes {
            return None;
        }
        (TILE_SCALE_F32_16, pack_f32_16_scales(&sc_f32))
    };

    let mut va_bytes = pack_va_wmma_iu8_dense_tile(&hi8);
    let (sp_va, aux_bytes) = pack_va_swmmac_iu4_2of4_tile(&lo4_32, &sels_16);
    va_bytes.extend_from_slice(&sp_va);
    Some(EncodedWave32Tile {
        tier: TopsTierV3::T5Bf16OrFp16,
        encoding: ENC_MULTI_SLICE_INT4,
        elem_dtype: DtypeCode::I4,
        subfmt: TILE_SUBFMT_T5_HYBRID_12B_IU8_SP4,
        scale_fmt,
        va_slices: 5,
        aux_stride_64: 2,
        h64,
        va_bytes,
        aux_bytes,
        scale_bytes,
        nat_csr: Vec::new(),
        h64_csr: Vec::new(),
        row_w_sums,
    })
}

/// Attempt exact zero-CSR natural `subfmt 9` (`TILE_SUBFMT_T5_HYBRID_12B_IU8_SP4`, `1,424 B`
/// `EXP8_16` / `1,472 B` `F32_16`) encoding on floating-point tiles (`BF16`, `FP16`, `FP64`).
///
/// Used by: `try_tile_exact_natural_direct_load`.
/// Calls: `DtypeCode::to_float_format`, `try_fit_exact_dyadic_f64_row64`, `f64_to_nearest_raw_elem`,
/// `pack_subfmt9_iu8_sp4_from_q12`.
fn try_tile_subfmt9_iu8_sp4(
    dtype: DtypeCode,
    raw_16: &[[u64; 64]; 16],
    vals_16: &[[f64; 64]; 16],
    max_tile_bytes: usize,
) -> Option<EncodedWave32Tile> {
    if 1424 > max_tile_bytes {
        return None;
    }
    dtype.to_float_format()?;
    let mut q12 = [[0i32; 64]; 16];
    let mut scales = [0.0f32; 16];
    for r in 0..16 {
        if vals_16[r].iter().all(|&v| v == 0.0) {
            continue;
        }
        let (sc, qs) = try_fit_exact_dyadic_f64_row64(&vals_16[r], -2056, 2039)?;
        scales[r] = sc;
        for j in 0..64 {
            let qi = qs[j];
            if qi != 0 {
                let rec = (qi as f64) * (sc as f64);
                if f64_to_nearest_raw_elem(dtype, rec) != raw_16[r][j] {
                    return None;
                }
            }
            q12[r][j] = qi;
        }
    }
    pack_subfmt9_iu8_sp4_from_q12(&q12, &scales, false, max_tile_bytes)
}

/// Attempt exact natural 8-bit integer tile encoding (`subfmt 5` 2-of-4 sparse `INT8` `640..704 B/tile`,
/// `subfmt 7` dense `INT8` `1024..1088 B/tile`, or `subfmt 6` `Dual-INT4` `ENC_MIXED_S4_U4` when `INT8`
/// is disabled and `dense-int4` is enabled).
///
/// Used by: `encode_v3_swizzled_wave32_grid`.
/// Calls: `try_fit_exact_pow2_f32_scale_slice`, `tile_scale_stride_bytes`, `select_exact_2of4_pair_quad`,
/// `pack_va_swmmac_iu8_2of4_tile`, `pack_va_wmma_iu8_dense_tile`, `pack_va_swmmac_evod_dense_tile`,
/// `mixed_s4u4_split`, `pack_f32_16_scales`.
fn try_tile_natural_int8(
    dtype: DtypeCode,
    raw_16: &[[u64; 64]; 16],
    vals_16: &[[f64; 64]; 16],
    disabled: DisabledDtypesMask,
    native_tile_bytes: usize,
    allow_equal_i8: bool,
) -> Option<EncodedWave32Tile> {
    let allow_i8 = disabled.allows_int8();
    let allow_d4 = disabled.allows_dense_int4();
    if !allow_i8 && !allow_d4 {
        return None;
    }
    let is_i8 = dtype == DtypeCode::I8;
    let is_u8 = dtype == DtypeCode::U8;
    let mut q8 = [[0i8; 64]; 16];
    let mut scales = [1.0f32; 16];
    let mut row_w_sums = [0.0f32; 16];

    for r in 0..16 {
        if is_i8 {
            let mut ws = 0.0f64;
            for j in 0..64 {
                let q = raw_16[r][j] as u8 as i8;
                q8[r][j] = q;
                ws += q as f64;
            }
            row_w_sums[r] = ws as f32;
        } else if is_u8 {
            let mut ws = 0.0f64;
            for j in 0..64 {
                let u = raw_16[r][j] as u8;
                if u > 127 {
                    return None;
                }
                q8[r][j] = u as i8;
                ws += u as f64;
            }
            row_w_sums[r] = ws as f32;
        } else {
            let (sc, qs) =
                try_fit_exact_pow2_f32_scale_slice(dtype, &raw_16[r], &vals_16[r], -128, 127)?;
            scales[r] = sc;
            let mut ws = 0.0f64;
            for j in 0..64 {
                q8[r][j] = qs[j] as i8;
                ws += (qs[j] as f64) * (sc as f64);
            }
            row_w_sums[r] = ws as f32;
        }
    }

    let unit_sc = is_i8 || is_u8;
    let sc_fmt = if unit_sc {
        TILE_SCALE_NONE
    } else {
        TILE_SCALE_F32_16
    };
    let sp_bytes = 640 + tile_scale_stride_bytes(sc_fmt);
    if allow_i8 && sp_bytes < native_tile_bytes {
        let mut is_sp24 = true;
        let mut vals_32 = [[0u8; 32]; 16];
        let mut sels_16 = [[0u8; 16]; 16];
        for r in 0..16 {
            for q in 0..16 {
                let qb = q * 4;
                let active = [
                    q8[r][qb] != 0,
                    q8[r][qb + 1] != 0,
                    q8[r][qb + 2] != 0,
                    q8[r][qb + 3] != 0,
                ];
                let Some((sel, l0, l1)) = select_exact_2of4_pair_quad(active) else {
                    is_sp24 = false;
                    break;
                };
                sels_16[r][q] = sel;
                vals_32[r][q * 2] = q8[r][qb + l0] as u8;
                vals_32[r][q * 2 + 1] = q8[r][qb + l1] as u8;
            }
            if !is_sp24 {
                break;
            }
        }
        if is_sp24 {
            let (va_bytes, aux_bytes) = pack_va_swmmac_iu8_2of4_tile(&vals_32, &sels_16);
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T4H64DualInt4Or8Bit,
                encoding: ENC_SWIZZLED_INT8,
                elem_dtype: DtypeCode::I8,
                subfmt: TILE_SUBFMT_T4_SWMMAC_IU8_2OF4,
                scale_fmt: sc_fmt,
                va_slices: 2,
                aux_stride_64: 2,
                h64: false,
                va_bytes,
                aux_bytes,
                scale_bytes: if unit_sc {
                    Vec::new()
                } else {
                    pack_f32_16_scales(&scales)
                },
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }

    let dn_bytes = 1024 + tile_scale_stride_bytes(sc_fmt);
    if dn_bytes < native_tile_bytes || (allow_equal_i8 && is_i8 && dn_bytes == native_tile_bytes) {
        if allow_i8 {
            let mut bytes_64 = [[0u8; 64]; 16];
            for r in 0..16 {
                for j in 0..64 {
                    bytes_64[r][j] = q8[r][j] as u8;
                }
            }
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T4H64DualInt4Or8Bit,
                encoding: ENC_SWIZZLED_INT8,
                elem_dtype: DtypeCode::I8,
                subfmt: TILE_SUBFMT_T4_WMMA_IU8_DENSE,
                scale_fmt: sc_fmt,
                va_slices: 4,
                aux_stride_64: 0,
                h64: false,
                va_bytes: pack_va_wmma_iu8_dense_tile(&bytes_64),
                aux_bytes: Vec::new(),
                scale_bytes: if unit_sc {
                    Vec::new()
                } else {
                    pack_f32_16_scales(&scales)
                },
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                row_w_sums,
            });
        } else if allow_d4 {
            let mut hi_64 = [[0u8; 64]; 16];
            let mut lo_64 = [[0u8; 64]; 16];
            for r in 0..16 {
                for j in 0..64 {
                    let (h, l) = mixed_s4u4_split(q8[r][j]);
                    hi_64[r][j] = (h as u8) & 0xF;
                    lo_64[r][j] = l & 0xF;
                }
            }
            let mut va_bytes = pack_va_swmmac_evod_dense_tile(&hi_64);
            va_bytes.extend_from_slice(&pack_va_swmmac_evod_dense_tile(&lo_64));
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T4H64DualInt4Or8Bit,
                encoding: ENC_MULTI_SLICE_INT4,
                elem_dtype: DtypeCode::I4,
                subfmt: TILE_SUBFMT_T4_DUAL_S4U4_SWMMAC,
                scale_fmt: sc_fmt,
                va_slices: 4,
                aux_stride_64: 0,
                h64: false,
                va_bytes,
                aux_bytes: Vec::new(),
                scale_bytes: if unit_sc {
                    Vec::new()
                } else {
                    pack_f32_16_scales(&scales)
                },
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }
    None
}

/// Fit an exact IEEE-754 normal `f32` power-of-two scale `sc = 2^pow2` (`pow2 in [-126, 127]`) and
/// 64 signed integers `qs[j] in [min_q, max_q]` such that `(qs[j] as f64) * (sc as f64) == row[j]`
/// with zero floating-point error across all 64 rotated `H_64` coefficients.
///
/// Mathematical exactness: Extracts the exact binary exponent of the least-significant set mantissa
/// bit of every nonzero `f64` entry (`exp_f64 - 1075 + trailing_zeros(sig53)`), choosing the minimum
/// across the 64 entries as `pow2` so every coefficient is an exact integer multiple of `2^pow2`.
///
/// Used by: `try_tile_h64_cascade` and `crate::codec::cascade_selector::encode_v3_h64_grid`.
/// Calls: `f64::to_bits`, `u64::trailing_zeros`, `f32::from_bits`.
pub(crate) fn try_fit_exact_dyadic_f64_row64(
    row: &[f64; 64],
    min_q: i32,
    max_q: i32,
) -> Option<(f32, [i32; 64])> {
    let mut any_nz = false;
    let mut min_lsb_exp = i32::MAX;
    let mut max_top_exp = i32::MIN;
    for &v in row {
        if !v.is_finite() {
            return None;
        }
        if v == 0.0 {
            continue;
        }
        let bits = v.to_bits();
        let exp_f64 = ((bits >> 52) & 0x7FF) as i32;
        if exp_f64 == 0 {
            return None;
        }
        let sig53 = (1u64 << 52) | (bits & 0x000F_FFFF_FFFF_FFFF);
        let tz = sig53.trailing_zeros() as i32;
        let lsb_exp = exp_f64 - 1075 + tz;
        let top_exp = exp_f64 - 1023;
        min_lsb_exp = min_lsb_exp.min(lsb_exp);
        max_top_exp = max_top_exp.max(top_exp);
        any_nz = true;
    }
    if !any_nz {
        return Some((1.0f32, [0i32; 64]));
    }
    if min_lsb_exp < -126 {
        return None;
    }
    let pow2 = min_lsb_exp.min(127);
    if (max_top_exp - pow2) > 30 {
        return None;
    }
    let sc = f32::from_bits(((pow2 + 127) as u32) << 23);
    let sc_f64 = sc as f64;
    let inv_s = 1.0 / sc_f64;
    let mut qs = [0i32; 64];
    let min_qf = min_q as f64;
    let max_qf = max_q as f64;
    for j in 0..64 {
        let v = row[j];
        if v == 0.0 {
            continue;
        }
        let qf = v * inv_s;
        if !qf.is_finite() || qf != qf.trunc() || qf < min_qf || qf > max_qf {
            return None;
        }
        let qi = qf as i32;
        if ((qi as f64) * sc_f64).to_bits() != v.to_bits() {
            return None;
        }
        qs[j] = qi;
    }
    Some((sc, qs))
}

/// Attempt lossless `Stage B1` `0.0`-ULP rotated integer `H_64` Matrix-Core cascade encoding across
/// `T1..T5` (`subfmt 1` `448 B`, `subfmt 3` `576 B`, `subfmt 4` `960 B`, `subfmt 5` `704 B`,
/// `subfmt 6`/`7` `1,088 B`, `subfmt 9` `1,472 B`, `subfmt 10` `1,600 B`, `subfmt 12` `2,112 B`)
/// on a `[16 x 64]` preconditioned tile `w_h64`.
///
/// Mathematical exactness: Every accepted row must fit an exact dyadic power-of-two `FP32` scale in `w_h64`
/// (`0.0` rotated error) AND reconstruct bit-identically in the natural domain:
/// `f64_to_nearest_raw_elem(dtype, inverse_h64_block_exact(&rec_h64, sign_bits)[j]) == raw_16[r][j]`
/// across all `64` columns (`0` rotated `CSR` patches, `0` lossy approximations).
///
/// Used by: `encode_v3_swizzled_wave32_grid`.
/// Calls: `try_encode_t2_h64_slice1_block64`, `try_fit_exact_dyadic_f64_row64`, `inverse_h64_block_exact`,
/// `f64_to_nearest_raw_elem`, `select_exact_2of4_pair_quad`, `pack_subfmt4_fine_iu4_from_q8`,
/// `pack_subfmt9_iu8_sp4_from_q12`, `pack_va_swmmac_iu4_2of4_tile`, `pack_va_swmmac_evod_dense_tile`,
/// `pack_va_swmmac_iu8_2of4_tile`, `pack_va_wmma_iu8_dense_tile`, `pack_va_wmma_iu4_dense_tile`,
/// `pack_f32_16_scales`, `mixed_s4u4_split`.
#[allow(clippy::too_many_arguments)]
fn try_tile_h64_cascade(
    dtype: DtypeCode,
    raw_16: &[[u64; 64]; 16],
    w_h64: &[[f64; 64]; 16],
    l2_16: &[f64; 16],
    sign_bits: u64,
    disabled: DisabledDtypesMask,
    max_tile_bytes: usize,
    min_tier: u8,
    max_tier: u8,
) -> Option<EncodedWave32Tile> {
    let allow_s4 = disabled.allows_sparse_int4();
    let allow_d4 = disabled.allows_dense_int4();
    let allow_i8 = disabled.allows_int8();

    let verify_lossless_inv = |r: usize, rec_row: &[f64; 64]| -> bool {
        let inv = inverse_h64_block_exact(rec_row, sign_bits);
        (0..64).all(|j| f64_to_nearest_raw_elem(dtype, inv[j]) == raw_16[r][j])
    };

    if min_tier <= 1 && max_tier >= 1 && allow_s4 && 448 <= max_tile_bytes {
        let mut ok1 = true;
        let mut nibs_32 = [[0u8; 32]; 16];
        let mut sels_16 = [[0u8; 16]; 16];
        let mut scales = [1.0f32; 16];
        let mut row_w_sums = [0.0f32; 16];
        for r in 0..16 {
            let Some((sc, qs)) = try_fit_exact_dyadic_f64_row64(&w_h64[r], -8, 7) else {
                ok1 = false;
                break;
            };
            let mut rec_row = [0.0f64; 64];
            let mut ws = 0.0f64;
            for q in 0..16 {
                let qb = q * 4;
                let active = [
                    qs[qb] != 0,
                    qs[qb + 1] != 0,
                    qs[qb + 2] != 0,
                    qs[qb + 3] != 0,
                ];
                let Some((sel, l0, l1)) = select_exact_2of4_pair_quad(active) else {
                    ok1 = false;
                    break;
                };
                sels_16[r][q] = sel;
                nibs_32[r][q * 2] = (qs[qb + l0] as i8 as u8) & 0xF;
                nibs_32[r][q * 2 + 1] = (qs[qb + l1] as i8 as u8) & 0xF;
                for l in 0..4 {
                    rec_row[qb + l] = (qs[qb + l] as f64) * (sc as f64);
                    ws += rec_row[qb + l];
                }
            }
            if !ok1 || !verify_lossless_inv(r, &rec_row) {
                ok1 = false;
                break;
            }
            scales[r] = sc;
            row_w_sums[r] = ws as f32;
        }
        if ok1 {
            let (va_bytes, aux_bytes) = pack_va_swmmac_iu4_2of4_tile(&nibs_32, &sels_16);
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T1Sparse2of4,
                encoding: ENC_SPARSE_2OF4,
                elem_dtype: DtypeCode::I4,
                subfmt: TILE_SUBFMT_T1_SWMMAC_IU4_2OF4,
                scale_fmt: TILE_SCALE_F32_16,
                va_slices: 1,
                aux_stride_64: 2,
                h64: true,
                va_bytes,
                aux_bytes,
                scale_bytes: pack_f32_16_scales(&scales),
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }

    if min_tier <= 2 && max_tier >= 2 && allow_d4 && 576 <= max_tile_bytes {
        let mut ok = true;
        let mut nibs_64 = [[0u8; 64]; 16];
        let mut scales = [1.0f32; 16];
        let mut row_w_sums = [0.0f32; 16];
        for r in 0..16 {
            if let Some(qblk) = try_encode_t2_h64_slice1_block64(&w_h64[r], l2_16[r], 0.0, true) {
                let sc =
                    f32::from_bits(u32::from_le_bytes(qblk.payload[0..4].try_into().unwrap()));
                let mut rec_row = [0.0f64; 64];
                for j in 0..64 {
                    let b = qblk.payload[4 + (j >> 1)];
                    let nib = if (j & 1) == 0 { b & 0xF } else { b >> 4 };
                    nibs_64[r][j] = nib;
                    rec_row[j] = (sign_extend_i4(nib) as f64) * (sc as f64);
                }
                if !verify_lossless_inv(r, &rec_row) {
                    ok = false;
                    break;
                }
                scales[r] = sc;
                row_w_sums[r] = qblk.w_sum;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T2H64Slice1OrFp4,
                encoding: ENC_MULTI_SLICE_INT4,
                elem_dtype: DtypeCode::I4,
                subfmt: TILE_SUBFMT_T2_SWMMAC_EVOD_DENSE,
                scale_fmt: TILE_SCALE_F32_16,
                va_slices: 2,
                aux_stride_64: 0,
                h64: true,
                va_bytes: pack_va_swmmac_evod_dense_tile(&nibs_64),
                aux_bytes: Vec::new(),
                scale_bytes: pack_f32_16_scales(&scales),
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }

    // `T4` `2:4` sparse `INT8` (`subfmt 5`, `704 B`, `765.5 TOPS`) precedes `960 B` `subfmt 4` when `704 <= max_tile_bytes`.
    if min_tier <= 4 && max_tier >= 4 && allow_i8 && 704 <= max_tile_bytes {
        let mut ok5 = true;
        let mut vals_32 = [[0u8; 32]; 16];
        let mut sels_16 = [[0u8; 16]; 16];
        let mut scales = [1.0f32; 16];
        let mut row_w_sums = [0.0f32; 16];
        for r in 0..16 {
            let Some((sc, qs)) = try_fit_exact_dyadic_f64_row64(&w_h64[r], -128, 127) else {
                ok5 = false;
                break;
            };
            let mut rec_row = [0.0f64; 64];
            let mut ws = 0.0f64;
            for q in 0..16 {
                let qb = q * 4;
                let active = [
                    qs[qb] != 0,
                    qs[qb + 1] != 0,
                    qs[qb + 2] != 0,
                    qs[qb + 3] != 0,
                ];
                let Some((sel, l0, l1)) = select_exact_2of4_pair_quad(active) else {
                    ok5 = false;
                    break;
                };
                sels_16[r][q] = sel;
                vals_32[r][q * 2] = qs[qb + l0] as i8 as u8;
                vals_32[r][q * 2 + 1] = qs[qb + l1] as i8 as u8;
                for l in 0..4 {
                    rec_row[qb + l] = (qs[qb + l] as f64) * (sc as f64);
                    ws += rec_row[qb + l];
                }
            }
            if !ok5 || !verify_lossless_inv(r, &rec_row) {
                ok5 = false;
                break;
            }
            scales[r] = sc;
            row_w_sums[r] = ws as f32;
        }
        if ok5 {
            let (va_bytes, aux_bytes) = pack_va_swmmac_iu8_2of4_tile(&vals_32, &sels_16);
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T4H64DualInt4Or8Bit,
                encoding: ENC_SWIZZLED_INT8,
                elem_dtype: DtypeCode::I8,
                subfmt: TILE_SUBFMT_T4_SWMMAC_IU8_2OF4,
                scale_fmt: TILE_SCALE_F32_16,
                va_slices: 2,
                aux_stride_64: 2,
                h64: true,
                va_bytes,
                aux_bytes,
                scale_bytes: pack_f32_16_scales(&scales),
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }

    if min_tier <= 3 && max_tier >= 3 && allow_d4 && allow_s4 && 960 <= max_tile_bytes {
        let mut ok4 = true;
        let mut q8_i32 = [[0i32; 64]; 16];
        let mut scales = [1.0f32; 16];
        for r in 0..16 {
            if let Some((sc, qs)) = try_fit_exact_dyadic_f64_row64(&w_h64[r], -136, 119) {
                let mut rec_row = [0.0f64; 64];
                for j in 0..64 {
                    rec_row[j] = (qs[j] as f64) * (sc as f64);
                }
                if !verify_lossless_inv(r, &rec_row) {
                    ok4 = false;
                    break;
                }
                q8_i32[r] = qs;
                scales[r] = sc;
            } else {
                ok4 = false;
                break;
            }
        }
        if ok4 {
            if let Some(t4) = pack_subfmt4_fine_iu4_from_q8(&q8_i32, &scales, true) {
                return Some(t4);
            }
        }
    }

    if min_tier <= 4 && max_tier >= 4 && (allow_d4 || allow_i8) && 1088 <= max_tile_bytes {
        let mut ok = true;
        let mut q8 = [[0i8; 64]; 16];
        let mut scales = [1.0f32; 16];
        let mut row_w_sums = [0.0f32; 16];
        for r in 0..16 {
            if let Some((sc, qs)) = try_fit_exact_dyadic_f64_row64(&w_h64[r], -128, 127) {
                let mut rec_row = [0.0f64; 64];
                let mut ws = 0.0f64;
                for j in 0..64 {
                    q8[r][j] = qs[j] as i8;
                    rec_row[j] = (qs[j] as f64) * (sc as f64);
                    ws += rec_row[j];
                }
                if !verify_lossless_inv(r, &rec_row) {
                    ok = false;
                    break;
                }
                scales[r] = sc;
                row_w_sums[r] = ws as f32;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            if allow_d4 {
                let mut hi_64 = [[0u8; 64]; 16];
                let mut lo_64 = [[0u8; 64]; 16];
                for r in 0..16 {
                    for j in 0..64 {
                        let (h, l) = mixed_s4u4_split(q8[r][j]);
                        hi_64[r][j] = (h as u8) & 0xF;
                        lo_64[r][j] = l & 0xF;
                    }
                }
                let mut va_bytes = pack_va_swmmac_evod_dense_tile(&hi_64);
                va_bytes.extend_from_slice(&pack_va_swmmac_evod_dense_tile(&lo_64));
                return Some(EncodedWave32Tile {
                    tier: TopsTierV3::T4H64DualInt4Or8Bit,
                    encoding: ENC_MULTI_SLICE_INT4,
                    elem_dtype: DtypeCode::I4,
                    subfmt: TILE_SUBFMT_T4_DUAL_S4U4_SWMMAC,
                    scale_fmt: TILE_SCALE_F32_16,
                    va_slices: 4,
                    aux_stride_64: 0,
                    h64: true,
                    va_bytes,
                    aux_bytes: Vec::new(),
                    scale_bytes: pack_f32_16_scales(&scales),
                    nat_csr: Vec::new(),
                    h64_csr: Vec::new(),
                    row_w_sums,
                });
            } else {
                let mut b64 = [[0u8; 64]; 16];
                for r in 0..16 {
                    for j in 0..64 {
                        b64[r][j] = q8[r][j] as u8;
                    }
                }
                return Some(EncodedWave32Tile {
                    tier: TopsTierV3::T4H64DualInt4Or8Bit,
                    encoding: ENC_SWIZZLED_INT8,
                    elem_dtype: DtypeCode::I8,
                    subfmt: TILE_SUBFMT_T4_WMMA_IU8_DENSE,
                    scale_fmt: TILE_SCALE_F32_16,
                    va_slices: 4,
                    aux_stride_64: 0,
                    h64: true,
                    va_bytes: pack_va_wmma_iu8_dense_tile(&b64),
                    aux_bytes: Vec::new(),
                    scale_bytes: pack_f32_16_scales(&scales),
                    nat_csr: Vec::new(),
                    h64_csr: Vec::new(),
                    row_w_sums,
                });
            }
        }
    }

    if min_tier <= 5 && max_tier >= 5 && allow_i8 && allow_s4 && 1472 <= max_tile_bytes {
        let mut ok9 = true;
        let mut q12_i32 = [[0i32; 64]; 16];
        let mut scales = [1.0f32; 16];
        for r in 0..16 {
            if let Some((sc, qs)) = try_fit_exact_dyadic_f64_row64(&w_h64[r], -2056, 2039) {
                let mut rec_row = [0.0f64; 64];
                for j in 0..64 {
                    rec_row[j] = (qs[j] as f64) * (sc as f64);
                }
                if !verify_lossless_inv(r, &rec_row) {
                    ok9 = false;
                    break;
                }
                q12_i32[r] = qs;
                scales[r] = sc;
            } else {
                ok9 = false;
                break;
            }
        }
        if ok9 {
            if let Some(t9) = pack_subfmt9_iu8_sp4_from_q12(&q12_i32, &scales, true, max_tile_bytes) {
                return Some(t9);
            }
        }
    }

    if min_tier <= 5 && max_tier >= 5 && allow_i8 && allow_d4 && 1600 <= max_tile_bytes {
        let mut ok10 = true;
        let mut hi8 = [[0u8; 64]; 16];
        let mut u4_64 = [[0u8; 64]; 16];
        let mut scales = [1.0f32; 16];
        let mut row_w_sums = [0.0f32; 16];
        for r in 0..16 {
            if let Some((sc, qs)) = try_fit_exact_dyadic_f64_row64(&w_h64[r], -2048, 2047) {
                let mut rec_row = [0.0f64; 64];
                let mut ws = 0.0f64;
                for j in 0..64 {
                    let q12 = qs[j];
                    hi8[r][j] = ((q12 >> 4) as i8) as u8;
                    u4_64[r][j] = (q12 & 0xF) as u8;
                    rec_row[j] = (q12 as f64) * (sc as f64);
                    ws += rec_row[j];
                }
                if !verify_lossless_inv(r, &rec_row) {
                    ok10 = false;
                    break;
                }
                scales[r] = sc;
                row_w_sums[r] = ws as f32;
            } else {
                ok10 = false;
                break;
            }
        }
        if ok10 {
            let mut va_bytes = pack_va_wmma_iu8_dense_tile(&hi8);
            va_bytes.extend_from_slice(&pack_va_wmma_iu4_dense_tile(&u4_64));
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T5Bf16OrFp16,
                encoding: ENC_MULTI_SLICE_INT4,
                elem_dtype: DtypeCode::I4,
                subfmt: TILE_SUBFMT_T5_HYBRID_12B_IU8_DN4,
                scale_fmt: TILE_SCALE_F32_16,
                va_slices: 6,
                aux_stride_64: 0,
                h64: true,
                va_bytes,
                aux_bytes: Vec::new(),
                scale_bytes: pack_f32_16_scales(&scales),
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }

    if min_tier <= 5 && max_tier >= 5 && allow_i8 && 2112 <= max_tile_bytes {
        let mut ok12 = true;
        let mut hi8 = [[0u8; 64]; 16];
        let mut lo8 = [[0u8; 64]; 16];
        let mut scales = [1.0f32; 16];
        let mut row_w_sums = [0.0f32; 16];
        for r in 0..16 {
            if let Some((sc, qs)) = try_fit_exact_dyadic_f64_row64(&w_h64[r], -32768, 32767) {
                let mut rec_row = [0.0f64; 64];
                let mut ws = 0.0f64;
                for j in 0..64 {
                    let q16 = qs[j];
                    hi8[r][j] = ((q16 >> 8) as i8) as u8;
                    lo8[r][j] = (q16 & 0xFF) as u8;
                    rec_row[j] = (q16 as f64) * (sc as f64);
                    ws += rec_row[j];
                }
                if !verify_lossless_inv(r, &rec_row) {
                    ok12 = false;
                    break;
                }
                scales[r] = sc;
                row_w_sums[r] = ws as f32;
            } else {
                ok12 = false;
                break;
            }
        }
        if ok12 {
            let mut va_bytes = pack_va_wmma_iu8_dense_tile(&hi8);
            va_bytes.extend_from_slice(&pack_va_wmma_iu8_dense_tile(&lo8));
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T5Bf16OrFp16,
                encoding: ENC_SWIZZLED_INT8,
                elem_dtype: DtypeCode::I8,
                subfmt: TILE_SUBFMT_T5_DUAL_16B_IU8,
                scale_fmt: TILE_SCALE_F32_16,
                va_slices: 8,
                aux_stride_64: 0,
                h64: true,
                va_bytes,
                aux_bytes: Vec::new(),
                scale_bytes: pack_f32_16_scales(&scales),
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }

    None
}

/// Attempt exact `0.0`-ULP direct-load (`va = *sp`, zero runtime bit-unpacking) natural shared-exponent
/// Matrix-Core tile encoding in priority order:
///   1. `subfmt 10` (`TILE_SUBFMT_T5_HYBRID_12B_IU8_DN4`, `1,600 B`, `12`-bit `s8 + u4`)
///   2. `subfmt 11` (`TILE_SUBFMT_T5_HYBRID_16B_IU8_SP8`, `1,728 B`, `16`-bit `s8 + 2-of-4 s8`, including `FP16` 5-octave)
///   3. `subfmt 20` (`TILE_SUBFMT_T5_DIRECT_8OCT_IU8_IU4_SP4`, `1,936 B`, `BF16` 8-octave / `FP16` 5-octave `q_hi8 + u_mid4 + 2-of-4 u_lo4`, `TILE_SCALE_EXP8_16`)
///   4. `subfmt 12` (`TILE_SUBFMT_T5_DUAL_16B_IU8`, `2,112 B`, `s8 + u8` dense multi-limb promotion for `BF16` 9-octave, `FP16` 6-octave, `FP32`, `FP64`)
///   5. `subfmt 13` (`TILE_SUBFMT_T6_SPLIT3_24B_IU8`, `3,136 B`, `3x iu8` dense multi-limb promotion for `BF16` 17-octave, `FP16` 14-octave, `FP32`, `FP64`)
///   6. `subfmt 15` (`TILE_SUBFMT_T6_SPLIT4_28B_IU8_IU4`, `3,648 B`, `3x iu8 + u4` for `FP32`/`FP64` 28-bit)
///   7. `subfmt 17` (`TILE_SUBFMT_T6_SPLIT4_32B_IU8`, `4,160 B`, `4x iu8` for `FP32`/`FP64` 32-bit)
///
/// Mathematical exactness (`subfmt20_eight_octave_mixed_radix_and_fine_zero_exact`):
/// When `allow_csr == false` (the primary pass), zero `CSR` patches are permitted: any tile exceeding
/// `subfmt 20`'s `2-of-4` low-nibble sparsity or `8`-octave window promotes offline to dense multi-limb
/// `subfmt 12` (`2,112 B`) or `subfmt 13` (`3,136 B`) rather than emitting scalar `CSR` outlier records.
/// `allow_csr == true` is invoked strictly as a last-resort fallback for extreme `> 17`-octave exponent gaps.
///
/// Used by: `encode_v3_swizzled_wave32_grid`.
/// Calls: `DtypeCode::to_float_format`, `FloatFormat::spec`, `csr_patch_record_bytes`,
/// `f32_to_bf16_bits_rne_nan_safe`, `f64_to_nearest_raw_elem`, `canonical_selector_for_pair`,
/// `pack_va_wmma_iu8_dense_tile`, `pack_va_wmma_iu4_dense_tile`, `pack_va_swmmac_iu8_2of4_tile`,
/// `pack_va_swmmac_iu4_2of4_tile`, `pack_f32_16_scales`, `pack_exp8_16_scales`.
#[allow(clippy::too_many_arguments)]
fn try_tile_exact_natural_direct_load(
    dtype: DtypeCode,
    raw_16: &[[u64; 64]; 16],
    vals_16: &[[f64; 64]; 16],
    disabled: DisabledDtypesMask,
    tile_m: usize,
    col_blk: usize,
    k_cols: usize,
    max_tile_bytes: usize,
    csr_plane_hdr: usize,
    csr_elem_dtype: Option<DtypeCode>,
    extra_neg_zero_csr: usize,
    allow_csr: bool,
) -> Option<EncodedWave32Tile> {
    let ff = dtype.to_float_format()?;
    let fspec = ff.spec();
    if !matches!(
        dtype,
        DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32 | DtypeCode::F64
    ) {
        return None;
    }
    let allow_i8 = disabled.allows_int8();
    let allow_d4 = disabled.allows_dense_int4();
    let allow_s4 = disabled.allows_sparse_int4();
    let e_mask = (1u64 << fspec.e_bits) - 1;
    let p_bits = fspec.p_bits;
    let mant_mask = (1u64 << p_bits) - 1;
    let sign_bit_pos = p_bits + fspec.e_bits;
    let mag_mask = (1u64 << sign_bit_pos) - 1;
    let csr_stride = csr_elem_dtype
        .map(|c| csr_patch_record_bytes(c as u8))
        .unwrap_or(CSR_PATCH_RECORD_BYTES_DEFAULT);

    let mut row_e_max_norm = [0u32; 16];
    let mut row_e_top = [1u32; 16];
    for r in 0..16 {
        let mut me = 0u32;
        for j in 0..64 {
            let raw = raw_16[r][j];
            if (raw & mag_mask) != 0 {
                let e = ((raw >> p_bits) & e_mask) as u32;
                if e >= 1 && e <= fspec.max_normal_exp {
                    me = me.max(e);
                }
            }
        }
        row_e_max_norm[r] = me;
        row_e_top[r] = me.max(1);
    }

    let push_exact_csr =
        |csr_vec: &mut Vec<(u32, f64)>, r: usize, j: usize, raw: u64, val: f64| -> bool {
            if !allow_csr {
                return false;
            }
            let Some(cdt) = csr_elem_dtype else {
                return false;
            };
            let pv: f64 = if cdt == DtypeCode::F64 {
                f64::from_bits(raw)
            } else if cdt == DtypeCode::BF16 {
                let bf = f32_to_bf16_bits_rne_nan_safe(val as f32);
                f32::from_bits((bf as u32) << 16) as f64
            } else {
                (val as f32) as f64
            };
            if f64_to_nearest_raw_elem(dtype, pv) != raw {
                return false;
            }
            let e_idx = ((tile_m * 16 + r) * k_cols + col_blk * 64 + j) as u32;
            csr_vec.push((e_idx, pv));
            true
        };

    let elem_csr_lanes: usize = match dtype {
        DtypeCode::BF16 | DtypeCode::F16 => 1,
        DtypeCode::F32 => 2,
        _ => 0,
    };
    let tile_fits_with_csr = |base_bytes: usize, csr_count: usize| -> bool {
        if csr_count > 0 && !allow_csr {
            return false;
        }
        if dtype != DtypeCode::F64 {
            let val_lanes = csr_count * elem_csr_lanes;
            return extra_neg_zero_csr + val_lanes <= 32 && base_bytes <= max_tile_bytes;
        }
        let total_csr = extra_neg_zero_csr + csr_count;
        let csr_bytes = if total_csr == 0 {
            0
        } else {
            csr_plane_hdr + total_csr * csr_stride
        };
        base_bytes + csr_bytes <= max_tile_bytes
    };

    // 0. Direct-load `subfmt 9` (`1,424` bytes `EXP8_16` / `1,472` bytes `F32_16`: `hi8 + 2:4 signed s4`).
    if !allow_csr
        && dtype != DtypeCode::F32
        && allow_i8
        && allow_s4
        && tile_fits_with_csr(1424, 0)
    {
        if let Some(t9) = try_tile_subfmt9_iu8_sp4(dtype, raw_16, vals_16, max_tile_bytes) {
            return Some(t9);
        }
    }

    // 1. Direct-load `subfmt 10` (`1,600` bytes: `hi8 + u4` 12-bit dense).
    if (!allow_csr || dtype == DtypeCode::F64)
        && allow_i8
        && allow_d4
        && tile_fits_with_csr(1600, 0)
    {
        let oct_shift: i32 = match dtype {
            DtypeCode::BF16 => 3,
            DtypeCode::F16 => 0,
            _ => 0,
        };
        let mut ok = true;
        let mut hi8 = [[0u8; 64]; 16];
        let mut u4_64 = [[0u8; 64]; 16];
        let mut scales = [1.0f32; 16];
        let mut row_w_sums = [0.0f32; 16];
        let mut nat_csr = Vec::new();

        for r in 0..16 {
            let pow2 = if dtype == DtypeCode::F64 {
                ((row_e_top[r] as i32) - fspec.bias - 10).clamp(-126, 127)
            } else {
                (row_e_top[r] as i32) - fspec.bias - (p_bits as i32) - oct_shift
            };
            if !(-126..=127).contains(&pow2) {
                ok = false;
                break;
            }
            let sc = f32::from_bits(((pow2 + 127) as u32) << 23);
            let inv_s = 1.0 / (sc as f64);
            let mut ws = 0.0f64;
            for j in 0..64 {
                let raw = raw_16[r][j];
                let val = vals_16[r][j];
                if val == 0.0 {
                    continue;
                }
                let qf = (val * inv_s).round_ties_even();
                if (-2048.0..=2047.0).contains(&qf) {
                    let q12 = qf as i32;
                    let rec = (q12 as f64) * (sc as f64);
                    if f64_to_nearest_raw_elem(dtype, rec) == raw {
                        hi8[r][j] = ((q12 >> 4) as i8) as u8;
                        u4_64[r][j] = (q12 & 0xF) as u8;
                        ws += rec;
                        continue;
                    }
                }
                if !tile_fits_with_csr(1600, nat_csr.len() + 1)
                    || !push_exact_csr(&mut nat_csr, r, j, raw, val)
                {
                    ok = false;
                    break;
                }
                ws += val;
            }
            if !ok {
                break;
            }
            scales[r] = sc;
            row_w_sums[r] = ws as f32;
        }
        if ok && tile_fits_with_csr(1600, nat_csr.len()) {
            let mut va_bytes = pack_va_wmma_iu8_dense_tile(&hi8);
            va_bytes.extend_from_slice(&pack_va_wmma_iu4_dense_tile(&u4_64));
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T5Bf16OrFp16,
                encoding: ENC_MULTI_SLICE_INT4,
                elem_dtype: DtypeCode::I4,
                subfmt: TILE_SUBFMT_T5_HYBRID_12B_IU8_DN4,
                scale_fmt: TILE_SCALE_F32_16,
                va_slices: 6,
                aux_stride_64: 0,
                h64: false,
                va_bytes,
                aux_bytes: Vec::new(),
                scale_bytes: pack_f32_16_scales(&scales),
                nat_csr,
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }

    // 2. Direct-load `subfmt 11` (`1,728` bytes: `hi8 + 2-of-4 lo8`, including `F16` 5-octave).
    if (!allow_csr || dtype == DtypeCode::F64) && allow_i8 && tile_fits_with_csr(1728, 0) {
        let oct_shift: i32 = match dtype {
            DtypeCode::BF16 => 7,
            DtypeCode::F16 => 4,
            _ => 0,
        };
        let mut ok = true;
        let mut hi8 = [[0u8; 64]; 16];
        let mut lo8_32 = [[0u8; 32]; 16];
        let mut sels_16 = [[0u8; 16]; 16];
        let mut scales = [1.0f32; 16];
        let mut row_w_sums = [0.0f32; 16];
        let mut nat_csr = Vec::new();

        for r in 0..16 {
            let pow2 = if dtype == DtypeCode::F64 {
                (row_e_top[r] as i32) - fspec.bias - 14
            } else {
                (row_e_top[r] as i32) - fspec.bias - (p_bits as i32) - oct_shift
            };
            let pow2_clamped = pow2.clamp(-126, 127);
            let sc = f32::from_bits(((pow2_clamped + 127) as u32) << 23);
            let s_hi = 256.0 * (sc as f64);
            let inv_hi = 1.0 / s_hi;
            let inv_lo = 1.0 / (sc as f64);
            let mut ws = 0.0f64;

            for q in 0..16 {
                let qb = q * 4;
                let mut rem_q = [0i32; 4];
                let mut need_lo = [false; 4];
                let mut nnz_lo = 0usize;
                for l in 0..4 {
                    let j = qb + l;
                    let raw = raw_16[r][j];
                    let val = vals_16[r][j];
                    if val == 0.0 {
                        continue;
                    }
                    let qh = (val * inv_hi).round_ties_even().clamp(-128.0, 127.0) as i8;
                    let rec_h = (qh as f64) * s_hi;
                    let rem_v = val - rec_h;
                    let ql_f = (rem_v * inv_lo).round_ties_even();
                    if (-128.0..=127.0).contains(&ql_f) {
                        let ql = ql_f as i32;
                        let rec = rec_h + (ql as f64) * (sc as f64);
                        if f64_to_nearest_raw_elem(dtype, rec) == raw {
                            hi8[r][j] = qh as u8;
                            rem_q[l] = ql;
                            if ql != 0 {
                                need_lo[l] = true;
                                nnz_lo += 1;
                            } else {
                                ws += rec_h;
                            }
                            continue;
                        }
                    }
                    if !tile_fits_with_csr(1728, nat_csr.len() + 1)
                        || !push_exact_csr(&mut nat_csr, r, j, raw, val)
                    {
                        ok = false;
                        break;
                    }
                    ws += val;
                }
                if !ok {
                    break;
                }
                if nnz_lo > 2 {
                    let mut order = [0usize, 1, 2, 3];
                    order.sort_by(|&a, &b| rem_q[b].abs().cmp(&rem_q[a].abs()));
                    for &l in &order[2..] {
                        if need_lo[l] {
                            let j = qb + l;
                            if dtype != DtypeCode::F64 {
                                let raw = raw_16[r][j];
                                let val = vals_16[r][j];
                                if !tile_fits_with_csr(1728, nat_csr.len() + 1)
                                    || !push_exact_csr(&mut nat_csr, r, j, raw, val)
                                {
                                    ok = false;
                                    break;
                                }
                                hi8[r][j] = 0;
                                ws += val;
                                need_lo[l] = false;
                                rem_q[l] = 0;
                                continue;
                            }
                            let rem_delta = vals_16[r][j] - ((hi8[r][j] as i8 as f64) * s_hi);
                            let Some(cdt) = csr_elem_dtype else {
                                ok = false;
                                break;
                            };
                            let pv: f64 = if cdt == DtypeCode::F64 {
                                rem_delta
                            } else if cdt == DtypeCode::BF16 {
                                f32::from_bits(
                                    (f32_to_bf16_bits_rne_nan_safe(rem_delta as f32) as u32) << 16,
                                ) as f64
                            } else {
                                (rem_delta as f32) as f64
                            };
                            let rec = ((hi8[r][j] as i8 as f64) * s_hi) + pv;
                            if !tile_fits_with_csr(1728, nat_csr.len() + 1)
                                || f64_to_nearest_raw_elem(dtype, rec) != raw_16[r][j]
                            {
                                ok = false;
                                break;
                            }
                            let e_idx = ((tile_m * 16 + r) * k_cols + col_blk * 64 + j) as u32;
                            nat_csr.push((e_idx, pv));
                            ws += rec;
                            need_lo[l] = false;
                            rem_q[l] = 0;
                        }
                    }
                }
                if !ok {
                    break;
                }
                let (sel, l0, l1) = select_exact_2of4_pair_quad(need_lo)?;
                sels_16[r][q] = sel;
                lo8_32[r][q * 2] = (rem_q[l0] as i8) as u8;
                lo8_32[r][q * 2 + 1] = (rem_q[l1] as i8) as u8;
                if need_lo[l0] {
                    ws += ((hi8[r][qb + l0] as i8 as f64) * s_hi) + (rem_q[l0] as f64) * (sc as f64);
                }
                if need_lo[l1] {
                    ws += ((hi8[r][qb + l1] as i8 as f64) * s_hi) + (rem_q[l1] as f64) * (sc as f64);
                }
            }
            if !ok {
                break;
            }
            scales[r] = sc;
            row_w_sums[r] = ws as f32;
        }
        if ok && tile_fits_with_csr(1728, nat_csr.len()) {
            let mut va_bytes = pack_va_wmma_iu8_dense_tile(&hi8);
            let (sp_va, aux_bytes) = pack_va_swmmac_iu8_2of4_tile(&lo8_32, &sels_16);
            va_bytes.extend_from_slice(&sp_va);
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T5Bf16OrFp16,
                encoding: ENC_SWIZZLED_INT8,
                elem_dtype: DtypeCode::I8,
                subfmt: TILE_SUBFMT_T5_HYBRID_16B_IU8_SP8,
                scale_fmt: TILE_SCALE_F32_16,
                va_slices: 6,
                aux_stride_64: 2,
                h64: false,
                va_bytes,
                aux_bytes,
                scale_bytes: pack_f32_16_scales(&scales),
                nat_csr,
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }

    // 3. Direct-load `subfmt 20` (`1,936` bytes: `BF16` 8-octave / `F16` 5-octave `q_hi8 + u_mid4 + 2-of-4 u_lo4`,
    //    `va_slices = 7`, `aux_stride_64 = 2`, `TILE_SCALE_EXP8_16`, `subfmt20_eight_octave_mixed_radix_and_fine_zero_exact`).
    if matches!(dtype, DtypeCode::BF16 | DtypeCode::F16)
        && allow_i8
        && allow_d4
        && allow_s4
        && tile_fits_with_csr(1936, 0)
    {
        let max_oct: u32 = if dtype == DtypeCode::BF16 { 7 } else { 4 };
        let exp_bias: i32 = if dtype == DtypeCode::BF16 { 141 } else { 29 };
        let implicit_bit: i32 = 1i32 << p_bits;
        let mut ok20 = true;
        let mut q_hi8 = [[0u8; 64]; 16];
        let mut u_mid4 = [[0u8; 64]; 16];
        let mut lo4_32 = [[0u8; 32]; 16];
        let mut sels_16 = [[0u8; 16]; 16];
        let mut e_top_u8 = [0u8; 16];
        let mut row_w_sums = [0.0f32; 16];
        let mut nat_csr = Vec::new();

        for r in 0..16 {
            let e_max = row_e_max_norm[r];
            e_top_u8[r] = e_max as u8;
            let sc_r_f64 = if e_max == 0 {
                0.0
            } else {
                2.0_f64.powi((e_max as i32) - exp_bias)
            };
            let mut ws = 0.0f64;

            for q in 0..16 {
                let qb = q * 4;
                let mut ql_quad = [0u8; 4];
                let mut in_tile = [false; 4];
                let mut need_lo = [false; 4];
                let mut nnz_lo = 0usize;

                for l in 0..4 {
                    let j = qb + l;
                    let raw = raw_16[r][j];
                    let val = vals_16[r][j];
                    if (raw & mag_mask) == 0 {
                        in_tile[l] = true;
                        continue;
                    }
                    let exp = ((raw >> p_bits) & e_mask) as u32;
                    if e_max > 0 && exp >= 1 && exp <= e_max && (e_max - exp) <= max_oct {
                        let sign = (raw >> sign_bit_pos) & 1;
                        let mant = (raw & mant_mask) as i32;
                        let shift = max_oct - (e_max - exp);
                        let sig = (implicit_bit | mant) << shift;
                        let q16 = if sign != 0 { -sig } else { sig };
                        let qh = (q16 >> 8) as i8;
                        let um = ((q16 >> 4) & 0xF) as u8;
                        let ul = (q16 & 0xF) as u8;
                        debug_assert_eq!(
                            ((qh as i32) << 8) + ((um as i32) << 4) + (ul as i32),
                            q16
                        );
                        q_hi8[r][j] = qh as u8;
                        u_mid4[r][j] = um;
                        ql_quad[l] = ul;
                        in_tile[l] = true;
                        if ul != 0 {
                            need_lo[l] = true;
                            nnz_lo += 1;
                        }
                        continue;
                    }
                    if !tile_fits_with_csr(1936, nat_csr.len() + 1)
                        || !push_exact_csr(&mut nat_csr, r, j, raw, val)
                    {
                        ok20 = false;
                        break;
                    }
                    ws += val;
                }
                if !ok20 {
                    break;
                }

                if nnz_lo > 2 {
                    let mut active_lanes = Vec::with_capacity(nnz_lo);
                    for l in 0..4 {
                        if need_lo[l] {
                            active_lanes.push(l);
                        }
                    }
                    active_lanes.sort_by(|&a, &b| {
                        vals_16[r][qb + b]
                            .abs()
                            .partial_cmp(&vals_16[r][qb + a].abs())
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.cmp(&b))
                    });
                    for &l in &active_lanes[2..] {
                        let j = qb + l;
                        let raw = raw_16[r][j];
                        let val = vals_16[r][j];
                        q_hi8[r][j] = 0;
                        u_mid4[r][j] = 0;
                        ql_quad[l] = 0;
                        in_tile[l] = false;
                        need_lo[l] = false;
                        if !tile_fits_with_csr(1936, nat_csr.len() + 1)
                            || !push_exact_csr(&mut nat_csr, r, j, raw, val)
                        {
                            ok20 = false;
                            break;
                        }
                        ws += val;
                    }
                }
                if !ok20 {
                    break;
                }

                let (sel, l0, l1) = select_exact_2of4_pair_quad(need_lo)?;
                sels_16[r][q] = sel;
                lo4_32[r][q * 2] = ql_quad[l0] & 0xF;
                lo4_32[r][q * 2 + 1] = ql_quad[l1] & 0xF;

                for l in 0..4 {
                    if in_tile[l] {
                        let j = qb + l;
                        let q16 = ((q_hi8[r][j] as i8 as i32) << 8)
                            + ((u_mid4[r][j] as i32) << 4)
                            + (ql_quad[l] as i32);
                        ws += (q16 as f64) * sc_r_f64;
                    }
                }
            }
            if !ok20 {
                break;
            }
            row_w_sums[r] = ws as f32;
        }

        if ok20 && tile_fits_with_csr(1936, nat_csr.len()) {
            let mut va_bytes = pack_va_wmma_iu8_dense_tile(&q_hi8);
            va_bytes.extend_from_slice(&pack_va_wmma_iu4_dense_tile(&u_mid4));
            let (sp_va, aux_bytes) = pack_va_swmmac_iu4_2of4_tile(&lo4_32, &sels_16);
            va_bytes.extend_from_slice(&sp_va);
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T5Bf16OrFp16,
                encoding: ENC_MULTI_SLICE_INT4,
                elem_dtype: DtypeCode::I4,
                subfmt: TILE_SUBFMT_T5_DIRECT_8OCT_IU8_IU4_SP4,
                scale_fmt: TILE_SCALE_EXP8_16,
                va_slices: 7,
                aux_stride_64: 2,
                h64: false,
                va_bytes,
                aux_bytes,
                scale_bytes: pack_exp8_16_scales(&e_top_u8),
                nat_csr,
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }

    // 4. Direct-load `subfmt 12` (`2,112` bytes: `hi8 + lo8` 16-bit dual `s8 + u8` for `BF16` 9-octave,
    //    `FP16` 6-octave, `FP32`, and `FP64` — promoting dense-quad tiles without `CSR` outliers, or
    //    compact single-tile `[16 x 64]` `FP32` matrices whose `< 3,136`-byte tile budget excludes `subfmt 13`/`24`).
    let allow_sub12_promo = dtype == DtypeCode::F64
        || (dtype == DtypeCode::F32 && (!allow_csr || max_tile_bytes < 3136))
        || (matches!(dtype, DtypeCode::BF16 | DtypeCode::F16) && allow_d4 && allow_s4 && !allow_csr);
    let allow_sub12_13_promo = matches!(dtype, DtypeCode::F32 | DtypeCode::F64)
        || (matches!(dtype, DtypeCode::BF16 | DtypeCode::F16) && allow_d4 && allow_s4 && !allow_csr);
    if allow_sub12_promo && allow_i8 && tile_fits_with_csr(2112, 0) {
        let mut ok12 = true;
        let mut hi8 = [[0u8; 64]; 16];
        let mut lo8 = [[0u8; 64]; 16];
        let mut scales = [1.0f32; 16];
        let mut row_w_sums = [0.0f32; 16];
        let mut nat_csr = Vec::new();
        for r in 0..16 {
            let pow2 = match dtype {
                DtypeCode::BF16 => (row_e_top[r] as i32) - fspec.bias - (p_bits as i32) - 7,
                DtypeCode::F16 => (row_e_top[r] as i32) - fspec.bias - (p_bits as i32) - 4,
                _ => ((row_e_top[r] as i32) - fspec.bias - 14).clamp(-126, 127),
            };
            if !(-126..=127).contains(&pow2) {
                ok12 = false;
                break;
            }
            let sc = f32::from_bits(((pow2 + 127) as u32) << 23);
            let inv_s = 1.0 / (sc as f64);
            let mut ws = 0.0f64;
            for j in 0..64 {
                let raw = raw_16[r][j];
                let val = vals_16[r][j];
                if val == 0.0 {
                    continue;
                }
                let qf = (val * inv_s).round_ties_even();
                if (-32768.0..=32767.0).contains(&qf) {
                    let q16 = qf as i32;
                    let rec = (q16 as f64) * (sc as f64);
                    if f64_to_nearest_raw_elem(dtype, rec) == raw {
                        hi8[r][j] = ((q16 >> 8) as i8) as u8;
                        lo8[r][j] = (q16 & 0xFF) as u8;
                        ws += rec;
                        continue;
                    }
                }
                if !tile_fits_with_csr(2112, nat_csr.len() + 1)
                    || !push_exact_csr(&mut nat_csr, r, j, raw, val)
                {
                    ok12 = false;
                    break;
                }
                ws += val;
            }
            if !ok12 {
                break;
            }
            scales[r] = sc;
            row_w_sums[r] = ws as f32;
        }
        if ok12 && tile_fits_with_csr(2112, nat_csr.len()) {
            let mut va_bytes = pack_va_wmma_iu8_dense_tile(&hi8);
            va_bytes.extend_from_slice(&pack_va_wmma_iu8_dense_tile(&lo8));
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T5Bf16OrFp16,
                encoding: ENC_SWIZZLED_INT8,
                elem_dtype: DtypeCode::I8,
                subfmt: TILE_SUBFMT_T5_DUAL_16B_IU8,
                scale_fmt: TILE_SCALE_F32_16,
                va_slices: 8,
                aux_stride_64: 0,
                h64: false,
                va_bytes,
                aux_bytes: Vec::new(),
                scale_bytes: pack_f32_16_scales(&scales),
                nat_csr,
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }

    // 5. Direct-load `subfmt 13` (`3,136` bytes: `3x iu8` 24-bit split-3 for `BF16` 17-octave,
    //    `FP16` 14-octave, `FP32`, and `FP64`).
    if allow_sub12_13_promo && allow_i8 && tile_fits_with_csr(3136, 0) {
        let mut ok13 = true;
        let mut b2 = [[0u8; 64]; 16];
        let mut b1 = [[0u8; 64]; 16];
        let mut b0 = [[0u8; 64]; 16];
        let mut scales = [1.0f32; 16];
        let mut row_w_sums = [0.0f32; 16];
        let mut nat_csr = Vec::new();
        for r in 0..16 {
            let pow2 = match dtype {
                DtypeCode::BF16 => {
                    ((row_e_top[r] as i32) - fspec.bias - (p_bits as i32) - 15).clamp(-126, 127)
                }
                DtypeCode::F16 => {
                    ((row_e_top[r] as i32) - fspec.bias - (p_bits as i32) - 12).clamp(-126, 127)
                }
                _ => ((row_e_top[r] as i32) - fspec.bias - 22).clamp(-126, 127),
            };
            let sc = f32::from_bits(((pow2 + 127) as u32) << 23);
            let inv_s = 1.0 / (sc as f64);
            let mut ws = 0.0f64;
            for j in 0..64 {
                let raw = raw_16[r][j];
                let val = vals_16[r][j];
                if val == 0.0 {
                    continue;
                }
                let qf = (val * inv_s).round_ties_even();
                if (-8_388_608.0..=8_388_607.0).contains(&qf) {
                    let q24 = qf as i32;
                    let rec = (q24 as f64) * (sc as f64);
                    if f64_to_nearest_raw_elem(dtype, rec) == raw {
                        b2[r][j] = ((q24 >> 16) as i8) as u8;
                        b1[r][j] = ((q24 >> 8) & 0xFF) as u8;
                        b0[r][j] = (q24 & 0xFF) as u8;
                        ws += rec;
                        continue;
                    }
                }
                if !tile_fits_with_csr(3136, nat_csr.len() + 1)
                    || !push_exact_csr(&mut nat_csr, r, j, raw, val)
                {
                    ok13 = false;
                    break;
                }
                ws += val;
            }
            if !ok13 {
                break;
            }
            scales[r] = sc;
            row_w_sums[r] = ws as f32;
        }
        if ok13 && tile_fits_with_csr(3136, nat_csr.len()) {
            let mut va_bytes = pack_va_wmma_iu8_dense_tile(&b2);
            va_bytes.extend_from_slice(&pack_va_wmma_iu8_dense_tile(&b1));
            va_bytes.extend_from_slice(&pack_va_wmma_iu8_dense_tile(&b0));
            let tier = if matches!(dtype, DtypeCode::BF16 | DtypeCode::F16) {
                TopsTierV3::T5Bf16OrFp16
            } else {
                TopsTierV3::T6Fp32OrCsr
            };
            return Some(EncodedWave32Tile {
                tier,
                encoding: ENC_SWIZZLED_INT8,
                elem_dtype: DtypeCode::I8,
                subfmt: TILE_SUBFMT_T6_SPLIT3_24B_IU8,
                scale_fmt: TILE_SCALE_F32_16,
                va_slices: 12,
                aux_stride_64: 0,
                h64: false,
                va_bytes,
                aux_bytes: Vec::new(),
                scale_bytes: pack_f32_16_scales(&scales),
                nat_csr,
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }

    // 6. Direct-load `subfmt 15` (`3,648` bytes: `3x iu8 + u4` 28-bit split-4) and
    //    `subfmt 17` (`4,160` bytes: `4x iu8` 32-bit split-4) for `FP32` and `FP64`.
    if matches!(dtype, DtypeCode::F32 | DtypeCode::F64) && allow_i8 {
        if allow_d4 && tile_fits_with_csr(3648, 0) {
            let mut ok15 = true;
            let mut b2 = [[0u8; 64]; 16];
            let mut b1 = [[0u8; 64]; 16];
            let mut b0 = [[0u8; 64]; 16];
            let mut u4_64 = [[0u8; 64]; 16];
            let mut scales = [1.0f32; 16];
            let mut row_w_sums = [0.0f32; 16];
            let mut nat_csr = Vec::new();
            for r in 0..16 {
                let pow2 = ((row_e_top[r] as i32) - fspec.bias - 26).clamp(-126, 127);
                let sc = f32::from_bits(((pow2 + 127) as u32) << 23);
                let inv_s = 1.0 / (sc as f64);
                let mut ws = 0.0f64;
                for j in 0..64 {
                    let raw = raw_16[r][j];
                    let val = vals_16[r][j];
                    if val == 0.0 {
                        continue;
                    }
                    let qf = (val * inv_s).round_ties_even();
                    if (-134_217_728.0..=134_217_727.0).contains(&qf) {
                        let q28 = qf as i32;
                        let rec = (q28 as f64) * (sc as f64);
                        if f64_to_nearest_raw_elem(dtype, rec) == raw {
                            let q24 = q28 >> 4;
                            b2[r][j] = ((q24 >> 16) as i8) as u8;
                            b1[r][j] = ((q24 >> 8) & 0xFF) as u8;
                            b0[r][j] = (q24 & 0xFF) as u8;
                            u4_64[r][j] = (q28 & 0xF) as u8;
                            ws += rec;
                            continue;
                        }
                    }
                    if !tile_fits_with_csr(3648, nat_csr.len() + 1)
                        || !push_exact_csr(&mut nat_csr, r, j, raw, val)
                    {
                        ok15 = false;
                        break;
                    }
                    ws += val;
                }
                if !ok15 {
                    break;
                }
                scales[r] = sc;
                row_w_sums[r] = ws as f32;
            }
            if ok15 && tile_fits_with_csr(3648, nat_csr.len()) {
                let mut va_bytes = pack_va_wmma_iu8_dense_tile(&b2);
                va_bytes.extend_from_slice(&pack_va_wmma_iu8_dense_tile(&b1));
                va_bytes.extend_from_slice(&pack_va_wmma_iu8_dense_tile(&b0));
                va_bytes.extend_from_slice(&pack_va_wmma_iu4_dense_tile(&u4_64));
                return Some(EncodedWave32Tile {
                    tier: TopsTierV3::T6Fp32OrCsr,
                    encoding: ENC_MULTI_SLICE_INT4,
                    elem_dtype: DtypeCode::I4,
                    subfmt: TILE_SUBFMT_T6_SPLIT4_28B_IU8_IU4,
                    scale_fmt: TILE_SCALE_F32_16,
                    va_slices: 14,
                    aux_stride_64: 0,
                    h64: false,
                    va_bytes,
                    aux_bytes: Vec::new(),
                    scale_bytes: pack_f32_16_scales(&scales),
                    nat_csr,
                    h64_csr: Vec::new(),
                    row_w_sums,
                });
            }
        }

        if !allow_csr && tile_fits_with_csr(4160, 0) {
            let mut ok17 = true;
            let mut b3 = [[0u8; 64]; 16];
            let mut b2 = [[0u8; 64]; 16];
            let mut b1 = [[0u8; 64]; 16];
            let mut b0 = [[0u8; 64]; 16];
            let mut scales = [1.0f32; 16];
            let mut row_w_sums = [0.0f32; 16];
            for r in 0..16 {
                let pow2 = ((row_e_top[r] as i32) - fspec.bias - 30).clamp(-126, 127);
                let sc = f32::from_bits(((pow2 + 127) as u32) << 23);
                let inv_s = 1.0 / (sc as f64);
                let mut ws = 0.0f64;
                for j in 0..64 {
                    let raw = raw_16[r][j];
                    let val = vals_16[r][j];
                    if val == 0.0 {
                        continue;
                    }
                    let qf = (val * inv_s).round_ties_even();
                    if (-2_147_483_648.0..=2_147_483_647.0).contains(&qf) {
                        let q32 = qf as i64;
                        let rec = (q32 as f64) * (sc as f64);
                        if f64_to_nearest_raw_elem(dtype, rec) == raw {
                            b3[r][j] = ((q32 >> 24) as i8) as u8;
                            b2[r][j] = ((q32 >> 16) & 0xFF) as u8;
                            b1[r][j] = ((q32 >> 8) & 0xFF) as u8;
                            b0[r][j] = (q32 & 0xFF) as u8;
                            ws += rec;
                            continue;
                        }
                    }
                    ok17 = false;
                    break;
                }
                if !ok17 {
                    break;
                }
                scales[r] = sc;
                row_w_sums[r] = ws as f32;
            }
            if ok17 {
                let mut va_bytes = pack_va_wmma_iu8_dense_tile(&b3);
                va_bytes.extend_from_slice(&pack_va_wmma_iu8_dense_tile(&b2));
                va_bytes.extend_from_slice(&pack_va_wmma_iu8_dense_tile(&b1));
                va_bytes.extend_from_slice(&pack_va_wmma_iu8_dense_tile(&b0));
                return Some(EncodedWave32Tile {
                    tier: TopsTierV3::T6Fp32OrCsr,
                    encoding: ENC_SWIZZLED_INT8,
                    elem_dtype: DtypeCode::I8,
                    subfmt: TILE_SUBFMT_T6_SPLIT4_32B_IU8,
                    scale_fmt: TILE_SCALE_F32_16,
                    va_slices: 16,
                    aux_stride_64: 0,
                    h64: false,
                    va_bytes,
                    aux_bytes: Vec::new(),
                    scale_bytes: pack_f32_16_scales(&scales),
                    nat_csr: Vec::new(),
                    h64_csr: Vec::new(),
                    row_w_sums,
                });
            }
        }
    }

    None
}

/// Encode a raw `16`-bit `BF16` bit pattern into `(sm_byte, sh_nib)` relative to row exponent `e_top`
/// (`0` for all-zero rows, `1..=254` for active rows), matching Lean `subfmt21EncodeLane` (`subfmt21_byte_sm_nib_sh_bijection_exact`):
/// - `+0.0` / `-0.0` (`exp == 0 && mant == 0`): `(sign << 7, 0)` across all `e_top` (`0..=254`),
/// - IEEE-754 `BF16` subnormals (`exp == 0 && mant != 0`, valid when `1 <= e_top <= 14`): `((sign << 7) | mant, e_top + 1)`,
/// - `15`-octave `BF16` normals (`1 <= exp <= e_top <= 254` with `e_top - exp <= 14`): `((sign << 7) | mant, e_top - exp + 1)`.
///
/// Exactness: Because `sh_nib = 0` is reserved exclusively for signed zero, `1 <= sh_nib <= e_top` covers
/// up to `15` normal octaves and `sh_nib = e_top + 1` (`2..=15` whenever `1 <= e_top <= 14`) bijects every
/// `BF16` subnormal with zero collisions and zero bit loss.
///
/// Used by: `try_tile_exact_natural_dyadic_fallback` and `engine/tests/{tcas_v3_codec_parity, cdna_wave64_semantic_audit}.rs`.
/// Calls: None (pure bitwise arithmetic).
#[inline]
pub fn subfmt21_encode_lane(e_top: u8, raw_bf16: u16) -> Option<(u8, u8)> {
    let sign = ((raw_bf16 >> 15) & 1) as u8;
    let exp = ((raw_bf16 >> 7) & 0xFF) as u8;
    let mant = (raw_bf16 & 0x7F) as u8;
    if exp == 255 || e_top == 255 {
        return None;
    }
    if exp == 0 && mant == 0 {
        return Some((sign << 7, 0));
    }
    if e_top == 0 {
        return None;
    }
    if exp == 0 {
        if e_top <= 14 {
            Some(((sign << 7) | mant, e_top + 1))
        } else {
            None
        }
    } else if exp <= e_top && (e_top - exp) <= 14 {
        Some(((sign << 7) | mant, e_top - exp + 1))
    } else {
        None
    }
}

/// Reconstruct the exact raw `16`-bit `BF16` bit pattern from `(e_top, sm_byte, sh_nib)`, matching
/// Lean `subfmt21DecodeRaw` (`subfmt21_byte_sm_nib_sh_bijection_exact`).
///
/// Exactness: Guards `e_top == 0 || sh_nib == 0` first to recover `+0.0` (`0x0000`) and `-0.0` (`0x8000`)
/// without subtraction underflow, then recovers both `15`-octave normals (`1 <= sh_nib <= e_top`) and
/// IEEE-754 subnormals (`sh_nib == e_top + 1` -> `exp = 0`) via `exp = (e_top + 1) - sh_nib`.
///
/// Used by: `decode_swizzled_tile_rows_f64` and `engine/tests/{tcas_v3_codec_parity, cdna_wave64_semantic_audit}.rs`.
/// Calls: None (pure bitwise arithmetic).
#[inline]
pub fn subfmt21_decode_raw(e_top: u8, sm_byte: u8, sh_nib: u8) -> Option<u16> {
    if e_top == 255 || sh_nib > 15 {
        return None;
    }
    let sign = ((sm_byte >> 7) & 1) as u16;
    let mant = (sm_byte & 0x7F) as u16;
    if e_top == 0 || sh_nib == 0 {
        return Some(sign << 15);
    }
    let et = e_top as u16;
    let sh = sh_nib as u16;
    if sh > et + 1 {
        return None;
    }
    let exp = (et + 1) - sh;
    if exp >= 255 {
        return None;
    }
    Some((sign << 15) | (exp << 7) | mant)
}

/// Reconstruct the exact signed `24`-bit dyadic integer significand `Z` (`|Z| <= 4,177,920 < 2^23`)
/// for `(e_top, sm_byte, sh_nib)` at row power-of-two scale `2^(e_top - 148)`, matching Lean
/// `subfmt21DecodeDyadicInt` (`subfmt21_byte_sm_nib_sh_bijection_exact`).
///
/// Exactness: Normals (`1 <= sh_nib <= e_top`) evaluate `(-1)^sign * ((128 + mant) << (15 - sh_nib))`
/// (`= (-1)^sign * (128 + mant) * 2^(exp - 134) / 2^(e_top - 148)`), while IEEE-754 subnormals
/// (`sh_nib == e_top + 1 <= 15`) evaluate `(-1)^sign * (mant << (16 - sh_nib))`
/// (`= (-1)^sign * mant * 2^-133 / 2^(e_top - 148)`).
///
/// Used by: `crate::backends::cpu::swizzled_tile_cpu` and `engine/tests/{tcas_v3_codec_parity, cdna_wave64_semantic_audit}.rs`.
/// Calls: None (pure bitwise arithmetic).
#[inline]
pub fn subfmt21_decode_dyadic_int(e_top: u8, sm_byte: u8, sh_nib: u8) -> i32 {
    if e_top == 0 || e_top == 255 || sh_nib == 0 || sh_nib > 15 {
        return 0;
    }
    let sign = (sm_byte >> 7) & 1;
    let mant = (sm_byte & 0x7F) as u32;
    let et = e_top as u32;
    let sh = sh_nib as u32;
    let mag: i32 = if sh <= et {
        ((128u32 | mant) << (15 - sh)) as i32
    } else if sh == et + 1 {
        (mant << (16 - sh)) as i32
    } else {
        return 0;
    };
    if sign != 0 {
        -mag
    } else {
        mag
    }
}

/// Attempt exact `0.0-ULP` wide-octave / `--disable-*` dyadic exponent-delta tile fallbacks AFTER
/// direct-load tiles and `Stage B1` `H_64`:
///   1. `subfmt 21` (`TILE_SUBFMT_T5_MEMSAVER_SM8_SH4`, `1,552` bytes fixed for `BF16` 15-octave + IEEE subnormals:
///      `sm_byte = (sign << 7) | mant` in `va[0..1024]`, `sh_nib` in `va[1024..1536]`,
///      `TILE_SCALE_EXP8_16` `16` bytes, `subfmt21_byte_sm_nib_sh_bijection_exact`)
///   2. `subfmt 16` (`TILE_SUBFMT_T5_DYADIC_EXPDELTA_IU8` for `FP16` `1,984 B` and `FP32` `3,648 B`)
///
/// Used by: `encode_v3_swizzled_wave32_grid`.
/// Calls: `subfmt21_encode_lane`, `pack_va_wmma_iu8_dense_tile`, `pack_va_wmma_iu4_dense_tile`,
/// `pack_f32_16_scales`, `encode_csr_patch_record_le`.
#[allow(clippy::too_many_arguments)]
fn try_tile_exact_natural_dyadic_fallback(
    dtype: DtypeCode,
    raw_16: &[[u64; 64]; 16],
    vals_16: &[[f64; 64]; 16],
    disabled: DisabledDtypesMask,
    tile_m: usize,
    col_blk: usize,
    k_cols: usize,
    max_tile_bytes: usize,
    csr_plane_hdr: usize,
    csr_elem_dtype: Option<DtypeCode>,
    extra_neg_zero_csr: usize,
    allow_csr: bool,
    use_bf16_split_mantissa: bool,
) -> Option<EncodedWave32Tile> {
    let ff = dtype.to_float_format()?;
    let fspec = ff.spec();
    if !matches!(dtype, DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32)
        || !disabled.allows_int8()
    {
        return None;
    }
    let e_mask = (1u64 << fspec.e_bits) - 1;
    let p_bits = fspec.p_bits;
    let sign_bit_pos = p_bits + fspec.e_bits;
    let mag_mask = (1u64 << sign_bit_pos) - 1;
    let csr_stride = csr_elem_dtype
        .map(|c| csr_patch_record_bytes(c as u8))
        .unwrap_or(CSR_PATCH_RECORD_BYTES_DEFAULT);

    let mut row_e_max_norm = [0u32; 16];
    let mut row_has_subnormal = [false; 16];
    let mut row_e_top = [1u32; 16];
    for r in 0..16 {
        let mut me = 0u32;
        let mut has_sub = false;
        for j in 0..64 {
            let raw = raw_16[r][j];
            if (raw & mag_mask) != 0 {
                let e = ((raw >> p_bits) & e_mask) as u32;
                if e >= 1 && e <= fspec.max_normal_exp {
                    me = me.max(e);
                } else if e == 0 {
                    has_sub = true;
                }
            }
        }
        row_e_max_norm[r] = me;
        row_has_subnormal[r] = has_sub;
        row_e_top[r] = me.max(1);
    }

    let push_exact_csr =
        |csr_vec: &mut Vec<(u32, f64)>, r: usize, j: usize, raw: u64, val: f64| -> bool {
            if !allow_csr {
                return false;
            }
            let Some(cdt) = csr_elem_dtype else {
                return false;
            };
            let pv: f64 = if cdt == DtypeCode::F64 {
                f64::from_bits(raw)
            } else if cdt == DtypeCode::BF16 {
                let bf = f32_to_bf16_bits_rne_nan_safe(val as f32);
                f32::from_bits((bf as u32) << 16) as f64
            } else {
                (val as f32) as f64
            };
            if f64_to_nearest_raw_elem(dtype, pv) != raw {
                return false;
            }
            let e_idx = ((tile_m * 16 + r) * k_cols + col_blk * 64 + j) as u32;
            csr_vec.push((e_idx, pv));
            true
        };

    let elem_csr_lanes: usize = match dtype {
        DtypeCode::BF16 | DtypeCode::F16 => 1,
        DtypeCode::F32 => 2,
        _ => 0,
    };
    let tile_fits_with_csr = |base_bytes: usize, csr_count: usize| -> bool {
        if csr_count > 0 && !allow_csr {
            return false;
        }
        if dtype != DtypeCode::F64 {
            let val_lanes = csr_count * elem_csr_lanes;
            return extra_neg_zero_csr + val_lanes <= 32 && base_bytes <= max_tile_bytes;
        }
        let total_csr = extra_neg_zero_csr + csr_count;
        let csr_bytes = if total_csr == 0 {
            0
        } else {
            csr_plane_hdr + total_csr * csr_stride
        };
        base_bytes + csr_bytes <= max_tile_bytes
    };

    let tile_fits_21 = |csr_count: usize| -> bool {
        if csr_count > 0 && !allow_csr {
            return false;
        }
        csr_count <= 32 && 1552 <= max_tile_bytes
    };

    // 1. Byte-aligned `1,552`-byte `subfmt 21` (`BF16` 15-octave + IEEE subnormals `sm_byte + sh_nib`,
    //    `-24.2%` vs native `BF16`, `subfmt21_byte_sm_nib_sh_bijection_exact`, guarding `e_top == 0` exact zero rows,
    //    and encoding `-0.0` natively via `(0x80, 0)` with zero negative-zero CSR escapes).
    if dtype == DtypeCode::BF16 && tile_fits_21(0) {
        let mut ok21 = true;
        let mut sm_byte = [[0u8; 64]; 16];
        let mut sh_nib = [[0u8; 64]; 16];
        let mut e_top_u8 = [0u8; 16];
        let mut row_w_sums = [0.0f32; 16];
        let mut nat_csr = Vec::new();
        for r in 0..16 {
            let e_top: u8 = if row_e_max_norm[r] > 0 {
                row_e_max_norm[r] as u8
            } else if row_has_subnormal[r] {
                1u8
            } else {
                0u8
            };
            e_top_u8[r] = e_top;
            let sc_r_f64 = if e_top == 0 {
                0.0
            } else {
                2.0_f64.powi((e_top as i32) - 148)
            };
            let mut z_sum: i64 = 0;
            let mut csr_ws: f64 = 0.0;
            for j in 0..64 {
                let raw = raw_16[r][j];
                let raw16 = (raw & 0xFFFF) as u16;
                if let Some((sm, sh)) = subfmt21_encode_lane(e_top, raw16) {
                    sm_byte[r][j] = sm;
                    sh_nib[r][j] = sh;
                    z_sum += subfmt21_decode_dyadic_int(e_top, sm, sh) as i64;
                    continue;
                }
                let val = vals_16[r][j];
                if !tile_fits_21(nat_csr.len() + 1)
                    || !push_exact_csr(&mut nat_csr, r, j, raw, val)
                {
                    ok21 = false;
                    break;
                }
                sm_byte[r][j] = (((raw16 >> 15) & 1) as u8) << 7;
                sh_nib[r][j] = 0;
                csr_ws += val;
            }
            if !ok21 {
                break;
            }
            row_w_sums[r] = ((z_sum as f64) * sc_r_f64 + csr_ws) as f32;
        }
        if ok21 && tile_fits_21(nat_csr.len()) {
            if use_bf16_split_mantissa {
                let mut sm_hi4 = [[0u8; 64]; 16];
                let mut m_lo4 = [[0u8; 64]; 16];
                for r in 0..16 {
                    for j in 0..64 {
                        let sm = sm_byte[r][j];
                        sm_hi4[r][j] = (sm >> 4) & 0xF;
                        m_lo4[r][j] = sm & 0xF;
                    }
                }
                let mut va_bytes = pack_va_dyadic_nibble_slices(&sh_nib);
                va_bytes.extend_from_slice(&pack_va_dyadic_nibble_slices(&sm_hi4));
                let aux_bytes = pack_va_dyadic_nibble_slices(&m_lo4);
                return Some(EncodedWave32Tile {
                    tier: TopsTierV3::T5Bf16OrFp16,
                    encoding: ENC_SWIZZLED_INT8,
                    elem_dtype: DtypeCode::I8,
                    subfmt: TILE_SUBFMT_BF16_SPLIT15_6P6,
                    scale_fmt: TILE_SCALE_EXP8_16,
                    va_slices: 4,
                    aux_stride_64: 8,
                    h64: false,
                    va_bytes,
                    aux_bytes,
                    scale_bytes: pack_exp8_16_scales(&e_top_u8),
                    nat_csr,
                    h64_csr: Vec::new(),
                    row_w_sums,
                });
            }
            let mut va_bytes = pack_va_wmma_iu8_dense_tile(&sm_byte);
            va_bytes.extend_from_slice(&pack_va_dyadic_nibble_slices(&sh_nib));
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T5Bf16OrFp16,
                encoding: ENC_SWIZZLED_INT8,
                elem_dtype: DtypeCode::I8,
                subfmt: TILE_SUBFMT_T5_MEMSAVER_SM8_SH4,
                scale_fmt: TILE_SCALE_EXP8_16,
                va_slices: 6,
                aux_stride_64: 0,
                h64: false,
                va_bytes,
                aux_bytes: Vec::new(),
                scale_bytes: pack_exp8_16_scales(&e_top_u8),
                nat_csr,
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }

    // 2. Legacy `subfmt 16` (`F16` `1,984` bytes 12-octave and `F32` `3,648` bytes 15-octave).
    if dtype == DtypeCode::F16 && tile_fits_with_csr(1984, 0) {
        let mut ok16 = true;
        let mut lo8 = [[0u8; 64]; 16];
        let mut nib4 = [[0u8; 64]; 16];
        let mut cr2 = [[0u8; 64]; 16];
        let mut sgn1 = [[0u8; 64]; 16];
        let mut scales = [1.0f32; 16];
        let mut row_w_sums = [0.0f32; 16];
        let mut nat_csr = Vec::new();
        for r in 0..16 {
            let eff_e_top = row_e_top[r].clamp(1, 30);
            let sc = exact_pow2_f32((eff_e_top as i32) - 36).unwrap();
            let mut z_sum: i64 = 0;
            let mut csr_ws: f64 = 0.0;
            for j in 0..64 {
                let raw = raw_16[r][j];
                if (raw & 0x7FFF) == 0 {
                    continue;
                }
                let sign = ((raw >> 15) & 1) as u32;
                let exp = ((raw >> 10) & 0x1F) as u32;
                let mant = (raw & 0x3FF) as u32;
                let mut handled = false;
                if (1..=30).contains(&exp) && exp <= eff_e_top && (eff_e_top - exp) <= 11 {
                    let exp_delta_plus1 = eff_e_top - exp + 1;
                    let code14 = (exp_delta_plus1 << 10) | mant;
                    lo8[r][j] = (code14 & 0xFF) as u8;
                    nib4[r][j] = ((code14 >> 8) & 0xF) as u8;
                    cr2[r][j] = ((code14 >> 12) & 0x3) as u8;
                    sgn1[r][j] = sign as u8;
                    let mag = ((1024u32 | mant) << (12 - exp_delta_plus1)) as i64;
                    z_sum += if sign != 0 { -mag } else { mag };
                    handled = true;
                } else if exp == 0 && mant != 0 && eff_e_top <= 12 {
                    let exp_delta_plus1 = 13u32;
                    let code14 = (exp_delta_plus1 << 10) | mant;
                    lo8[r][j] = (code14 & 0xFF) as u8;
                    nib4[r][j] = ((code14 >> 8) & 0xF) as u8;
                    cr2[r][j] = ((code14 >> 12) & 0x3) as u8;
                    sgn1[r][j] = sign as u8;
                    let mag = (mant << (12 - eff_e_top)) as i64;
                    z_sum += if sign != 0 { -mag } else { mag };
                    handled = true;
                }
                if handled {
                    continue;
                }
                let val = vals_16[r][j];
                if !tile_fits_with_csr(1984, nat_csr.len() + 1)
                    || !push_exact_csr(&mut nat_csr, r, j, raw, val)
                {
                    ok16 = false;
                    break;
                }
                csr_ws += val;
            }
            if !ok16 {
                break;
            }
            scales[r] = sc;
            row_w_sums[r] = ((z_sum as f64) * (sc as f64) + csr_ws) as f32;
        }
        if ok16 && tile_fits_with_csr(1984, nat_csr.len()) {
            let mut va_bytes = pack_va_wmma_iu8_dense_tile(&lo8);
            va_bytes.extend_from_slice(&pack_va_dyadic_nibble_slices(&nib4));
            va_bytes.extend_from_slice(&pack_va_dyadic_crumb_slice(&cr2));
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T5Bf16OrFp16,
                encoding: ENC_SWIZZLED_INT8,
                elem_dtype: DtypeCode::I8,
                subfmt: TILE_SUBFMT_T5_DYADIC_EXPDELTA_IU8,
                scale_fmt: TILE_SCALE_F32_16,
                va_slices: 7,
                aux_stride_64: 2,
                h64: false,
                va_bytes,
                aux_bytes: pack_va_dyadic_sign_aux(&sgn1),
                scale_bytes: pack_f32_16_scales(&scales),
                nat_csr,
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    } else if dtype == DtypeCode::F32 && tile_fits_with_csr(3648, 0) {
        let mut ok16 = true;
        let mut b0 = [[0u8; 64]; 16];
        let mut b1 = [[0u8; 64]; 16];
        let mut b2 = [[0u8; 64]; 16];
        let mut nib3 = [[0u8; 64]; 16];
        let mut scales = [1.0f32; 16];
        let mut row_w_sums = [0.0f32; 16];
        let mut nat_csr = Vec::new();
        for r in 0..16 {
            let eff_e_top = row_e_top[r].clamp(38, 254);
            let sc = exact_pow2_f32((eff_e_top as i32) - 164).unwrap();
            let mut z_sum: i64 = 0;
            let mut csr_ws: f64 = 0.0;
            for j in 0..64 {
                let raw = raw_16[r][j];
                if (raw & 0x7FFF_FFFF) == 0 {
                    continue;
                }
                let sign = ((raw >> 31) & 1) as u32;
                let exp = ((raw >> 23) & 0xFF) as u32;
                let mant = (raw & 0x7F_FFFF) as u32;
                if (1..=254).contains(&exp) && exp <= eff_e_top && (eff_e_top - exp) <= 14 {
                    let exp_delta_plus1 = eff_e_top - exp + 1;
                    let code28 = (sign << 27) | (exp_delta_plus1 << 23) | mant;
                    b0[r][j] = (code28 & 0xFF) as u8;
                    b1[r][j] = ((code28 >> 8) & 0xFF) as u8;
                    b2[r][j] = ((code28 >> 16) & 0xFF) as u8;
                    nib3[r][j] = ((code28 >> 24) & 0xF) as u8;
                    let mag = ((0x80_0000u64 | (mant as u64)) << (15 - exp_delta_plus1)) as i64;
                    z_sum += if sign != 0 { -mag } else { mag };
                    continue;
                }
                let val = vals_16[r][j];
                if !tile_fits_with_csr(3648, nat_csr.len() + 1)
                    || !push_exact_csr(&mut nat_csr, r, j, raw, val)
                {
                    ok16 = false;
                    break;
                }
                csr_ws += val;
            }
            if !ok16 {
                break;
            }
            scales[r] = sc;
            row_w_sums[r] = ((z_sum as f64) * (sc as f64) + csr_ws) as f32;
        }
        if ok16 && tile_fits_with_csr(3648, nat_csr.len()) {
            let mut va_bytes = pack_va_wmma_iu8_dense_tile(&b0);
            va_bytes.extend_from_slice(&pack_va_wmma_iu8_dense_tile(&b1));
            va_bytes.extend_from_slice(&pack_va_wmma_iu8_dense_tile(&b2));
            va_bytes.extend_from_slice(&pack_va_dyadic_nibble_slices(&nib3));
            return Some(EncodedWave32Tile {
                tier: TopsTierV3::T6Fp32OrCsr,
                encoding: ENC_SWIZZLED_INT8,
                elem_dtype: DtypeCode::I8,
                subfmt: TILE_SUBFMT_T5_DYADIC_EXPDELTA_IU8,
                scale_fmt: TILE_SCALE_F32_16,
                va_slices: 14,
                aux_stride_64: 0,
                h64: false,
                va_bytes,
                aux_bytes: Vec::new(),
                scale_bytes: pack_f32_16_scales(&scales),
                nat_csr,
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }
    }

    None
}

/// Decode one `Preliminary #1` (`de3` `8`-octave) element into exact raw IEEE bits (`u64`) for
/// `BF16` (`subfmt 22`), `F16` (`subfmt 23`), `F32` (`subfmt 24`), or `F8E4M3` (`subfmt 25`).
///
/// Exactness: `(sign == 0 && mant == 0 && de3 == 7)` or `e_top == 0` decodes to `+0.0` (`0`);
/// every other finite lane recovers exact `(sign << (p_bits + e_bits)) | ((e_top - de3) << p_bits) | mant`.
#[inline]
pub fn prelim1_de3_decode_raw(
    dtype: DtypeCode,
    e_top: u8,
    sign: u32,
    mant: u32,
    de3: u32,
) -> Option<u64> {
    if e_top == 0 || de3 > 7 {
        return Some(0);
    }
    if sign == 0 && mant == 0 && de3 == 7 {
        return Some(0);
    }
    let et = e_top as u32;
    if de3 >= et {
        return None;
    }
    let exp = et - de3;
    let (p_bits, e_bits) = match dtype {
        DtypeCode::BF16 => (7u32, 8u32),
        DtypeCode::F16 => (10u32, 5u32),
        DtypeCode::F32 => (23u32, 8u32),
        DtypeCode::F8E4M3 => (3u32, 4u32),
        _ => return None,
    };
    let max_exp = (1u32 << e_bits) - 1;
    if dtype != DtypeCode::F8E4M3 && exp >= max_exp {
        return None;
    }
    let sign_pos = p_bits + e_bits;
    Some((((sign & 1) as u64) << sign_pos) | ((exp as u64) << p_bits) | (mant as u64))
}

/// Reconstruct exact signed dyadic integer significand `(-1)^sign * ((1 << p_bits) | mant) << (7 - de3)`
/// (`0` for sentinel/zero row) matching `prelim1_de3_decode_raw`.
#[inline]
pub fn prelim1_de3_decode_dyadic_int(
    p_bits: u32,
    e_top: u8,
    sign: u32,
    mant: u32,
    de3: u32,
) -> i32 {
    if e_top == 0 || de3 > 7 || (sign == 0 && mant == 0 && de3 == 7) {
        return 0;
    }
    let mag = (((1u32 << p_bits) | mant) << (7 - de3)) as i32;
    if (sign & 1) != 0 { -mag } else { mag }
}

/// Attempt `Preliminary #1` (`8`-octave `3`-bit exponent-delta `de3` + optimal per-row anchor
/// `drop in {0, 1, 2}` + flat `u32` dyadic outlier words) for `BF16` (`subfmt 22`, `1,424 B`),
/// `F16` (`subfmt 23`, `1,808 B`), `F32` (`subfmt 24`, `3,472 B`), and `F8E4M3` (`subfmt 25`, `912 B`).
/// Attempt `Preliminary #1` `8`-octave `de3` (`3`-bit exponent delta `0..=7`) + sign + explicit
/// mantissa tile encoding (`subfmt 22..25`) with adaptive flat dyadic outlier word caps.
///
/// Used by: `encode_v3_swizzled_wave32_grid`.
/// Calls: `DtypeCode::to_float_format`, `pack_prelim1_bf16_11b_tile`, `pack_prelim1_fp16_14b_tile`,
/// `pack_prelim1_fp32_27b_tile`, `pack_prelim1_fp8_7b_tile`, `pack_exp8_16_scales`.
#[allow(clippy::too_many_arguments)]
fn try_tile_prelim1_de3(
    dtype: DtypeCode,
    raw_16: &[[u64; 64]; 16],
    vals_16: &[[f64; 64]; 16],
    disabled: DisabledDtypesMask,
    tile_m: usize,
    col_blk: usize,
    k_cols: usize,
    max_tile_bytes: usize,
    per_tile_word_cap: usize,
    max_outlier_count_opt: Option<usize>,
    use_bf16_split_mantissa: bool,
) -> Option<EncodedWave32Tile> {
    if !disabled.allows_int8() {
        return None;
    }
    let split_bf16_27 =
        dtype == DtypeCode::BF16 && use_bf16_split_mantissa && per_tile_word_cap == 0;
    let (
        subfmt,
        va_slices,
        aux_stride_64,
        base_tile_bytes,
        p_bits,
        e_bits,
        max_norm_exp,
        exp_bias,
        elem_dtype,
        tier,
    ) = match dtype {
        DtypeCode::BF16 if split_bf16_27 => (
            TILE_SUBFMT_BF16_SPLIT8_6P5,
            3u8,
            10u8,
            1424usize,
            7u32,
            8u32,
            254u32,
            141i32,
            DtypeCode::I8,
            TopsTierV3::T5Bf16OrFp16,
        ),
        DtypeCode::BF16 => (
            TILE_SUBFMT_PRELIM1_BF16_11B,
            5u8,
            2u8,
            1424usize,
            7u32,
            8u32,
            254u32,
            141i32,
            DtypeCode::I8,
            TopsTierV3::T5Bf16OrFp16,
        ),
        DtypeCode::F16 => {
            if !disabled.allows_dense_int4() {
                return None;
            }
            (
                TILE_SUBFMT_PRELIM1_FP16_14B,
                7u8,
                0u8,
                1808usize,
                10u32,
                5u32,
                30u32,
                32i32,
                DtypeCode::I4,
                TopsTierV3::T5Bf16OrFp16,
            )
        }
        DtypeCode::F32 => (
            TILE_SUBFMT_PRELIM1_FP32_27B,
            13u8,
            2u8,
            3472usize,
            23u32,
            8u32,
            254u32,
            157i32,
            DtypeCode::I8,
            TopsTierV3::T6Fp32OrCsr,
        ),
        DtypeCode::F8E4M3 => {
            if !disabled.allows_dense_int4() {
                return None;
            }
            (
                TILE_SUBFMT_PRELIM1_FP8_7B,
                3u8,
                2u8,
                912usize,
                3u32,
                4u32,
                15u32,
                17i32,
                DtypeCode::I4,
                TopsTierV3::T4H64DualInt4Or8Bit,
            )
        }
        _ => return None,
    };

    if base_tile_bytes + 4 > max_tile_bytes {
        return None;
    }

    let e_mask = (1u64 << e_bits) - 1;
    let mant_mask = (1u64 << p_bits) - 1;
    let sign_pos = p_bits + e_bits;
    let mag_mask = (1u64 << sign_pos) - 1;

    let mut row_e_max_norm = [0u32; 16];
    let mut row_all_zero = [true; 16];
    for r in 0..16 {
        let mut me = 0u32;
        let mut az = true;
        for j in 0..64 {
            let raw = raw_16[r][j];
            if (raw & mag_mask) != 0 {
                az = false;
                let e = ((raw >> p_bits) & e_mask) as u32;
                if e >= 1 && e <= max_norm_exp {
                    me = me.max(e);
                }
            }
        }
        row_e_max_norm[r] = me;
        row_all_zero[r] = az;
    }

    let outlier_word_cost = |raw: u64| -> Option<usize> {
        if dtype == DtypeCode::F32 {
            let r32 = raw as u32;
            let ef = (r32 >> 23) & 0xFF;
            let frac23 = r32 & 0x7F_FFFF;
            if ef == 255 || (ef == 0 && frac23 != 0) {
                return None;
            }
            let sig24 = (1u32 << 23) | frac23;
            if (sig24 & 0xFFF) != 0 {
                if ef < 12 {
                    return None;
                }
                Some(2)
            } else {
                Some(1)
            }
        } else {
            Some(1)
        }
    };

    let mut e_top_u8 = [0u8; 16];
    let mut sign_arr = [[0u32; 64]; 16];
    let mut mant_arr = [[0u32; 64]; 16];
    let mut de3_arr = [[7u8; 64]; 16];
    let mut row_w_sums = [0.0f32; 16];
    let mut nat_csr = Vec::new();
    let max_outlier_count = max_outlier_count_opt.unwrap_or(usize::MAX);
    let max_flat_words = if max_outlier_count == 0 || max_tile_bytes <= base_tile_bytes + 4 {
        0usize
    } else {
        ((max_tile_bytes - base_tile_bytes - 4) / 4).min(per_tile_word_cap)
    };
    let mut total_flat_words = 0usize;
    let mut total_outliers = 0usize;

    for r in 0..16 {
        if row_all_zero[r] {
            e_top_u8[r] = 0;
            continue;
        }
        if row_e_max_norm[r] == 0 {
            e_top_u8[r] = 0;
            let mut ws = 0.0f64;
            for j in 0..64 {
                let raw = raw_16[r][j];
                if (raw & mag_mask) != 0 {
                    let cost = outlier_word_cost(raw)?;
                    total_outliers += 1;
                    total_flat_words += cost;
                    if total_outliers > max_outlier_count || total_flat_words > max_flat_words {
                        return None;
                    }
                    let e_idx = ((tile_m * 16 + r) * k_cols + col_blk * 64 + j) as u32;
                    nat_csr.push((e_idx, vals_16[r][j]));
                    ws += vals_16[r][j];
                }
            }
            row_w_sums[r] = ws as f32;
            continue;
        }

        let rem_outlier_cap = max_outlier_count.saturating_sub(total_outliers);
        let mut best_drop = None;
        let mut best_words = usize::MAX;
        let mut best_out_cnt = usize::MAX;
        let max_drop = if matches!(dtype, DtypeCode::F16 | DtypeCode::BF16) {
            0i32
        } else {
            2i32
        };
        for drop in 0..=max_drop {
            let et = ((row_e_max_norm[r] as i32) - drop).max(1) as u32;
            let mut words = 0usize;
            let mut out_cnt = 0usize;
            let mut valid = true;
            for j in 0..64 {
                let raw = raw_16[r][j];
                if (raw & mag_mask) == 0 {
                    continue;
                }
                let sign = ((raw >> sign_pos) & 1) as u32;
                let exp = ((raw >> p_bits) & e_mask) as u32;
                let mant = (raw & mant_mask) as u32;
                let is_res = sign == 0 && mant == 0 && exp <= et && (et - exp) == 7;
                if exp >= 1 && exp <= et && (et - exp) <= 7 && !is_res {
                    continue;
                }
                let Some(c) = outlier_word_cost(raw) else {
                    valid = false;
                    break;
                };
                out_cnt += 1;
                words += c;
            }
            if valid && out_cnt <= rem_outlier_cap && words < best_words {
                best_words = words;
                best_out_cnt = out_cnt;
                best_drop = Some(et);
            }
        }
        let et = best_drop?;
        total_outliers += best_out_cnt;
        total_flat_words += best_words;
        if total_outliers > max_outlier_count || total_flat_words > max_flat_words {
            return None;
        }
        e_top_u8[r] = et as u8;
        let sc_r_f64 = 2.0_f64.powi((et as i32) - exp_bias);
        let mut z_sum: i64 = 0;
        let mut csr_ws: f64 = 0.0;
        for j in 0..64 {
            let raw = raw_16[r][j];
            if (raw & mag_mask) == 0 {
                continue;
            }
            let sign = ((raw >> sign_pos) & 1) as u32;
            let exp = ((raw >> p_bits) & e_mask) as u32;
            let mant = (raw & mant_mask) as u32;
            let is_res = sign == 0 && mant == 0 && exp <= et && (et - exp) == 7;
            if exp >= 1 && exp <= et && (et - exp) <= 7 && !is_res {
                let de = et - exp;
                sign_arr[r][j] = sign;
                mant_arr[r][j] = mant;
                de3_arr[r][j] = de as u8;
                z_sum += prelim1_de3_decode_dyadic_int(p_bits, et as u8, sign, mant, de) as i64;
            } else {
                let e_idx = ((tile_m * 16 + r) * k_cols + col_blk * 64 + j) as u32;
                nat_csr.push((e_idx, vals_16[r][j]));
                csr_ws += vals_16[r][j];
            }
        }
        row_w_sums[r] = ((z_sum as f64) * sc_r_f64 + csr_ws) as f32;
    }

    let (va_bytes, aux_bytes) = match dtype {
        DtypeCode::BF16 if split_bf16_27 => {
            let mut sde4 = [[0u8; 64]; 16];
            let mut m_hi2 = [[0u8; 64]; 16];
            let mut m_lo4 = [[0u8; 64]; 16];
            let mut m_b4 = [[0u8; 64]; 16];
            for r in 0..16 {
                for j in 0..64 {
                    let s = (sign_arr[r][j] as u8) & 1;
                    let m = mant_arr[r][j] as u8;
                    sde4[r][j] = (s << 3) | (de3_arr[r][j] & 0x7);
                    m_hi2[r][j] = (m >> 5) & 0x3;
                    m_lo4[r][j] = m & 0xF;
                    m_b4[r][j] = (m >> 4) & 0x1;
                }
            }
            let mut va = pack_va_dyadic_nibble_slices(&sde4);
            va.extend_from_slice(&pack_va_dyadic_crumb_slice(&m_hi2));
            let mut aux = pack_va_dyadic_nibble_slices(&m_lo4);
            aux.extend_from_slice(&pack_va_dyadic_sign_aux(&m_b4));
            (va, aux)
        }
        DtypeCode::BF16 => {
            let mut sm8 = [[0u8; 64]; 16];
            let mut de_lo2 = [[0u8; 64]; 16];
            let mut de_hi1 = [[0u8; 64]; 16];
            for r in 0..16 {
                for j in 0..64 {
                    sm8[r][j] =
                        (((sign_arr[r][j] as u8) & 1) << 7) | ((mant_arr[r][j] as u8) & 0x7F);
                    de_lo2[r][j] = de3_arr[r][j] & 0x3;
                    de_hi1[r][j] = (de3_arr[r][j] >> 2) & 1;
                }
            }
            let mut va = pack_va_wmma_iu8_dense_tile(&sm8);
            va.extend_from_slice(&pack_va_dyadic_crumb_slice(&de_lo2));
            (va, pack_va_dyadic_sign_aux(&de_hi1))
        }
        DtypeCode::F16 => {
            let mut sm_hi8 = [[0u8; 64]; 16];
            let mut nib4 = [[0u8; 64]; 16];
            let mut de_hi2 = [[0u8; 64]; 16];
            for r in 0..16 {
                for j in 0..64 {
                    let m = mant_arr[r][j];
                    let d = de3_arr[r][j] as u32;
                    sm_hi8[r][j] =
                        ((((sign_arr[r][j] & 1) << 7) | ((m >> 3) & 0x7F)) & 0xFF) as u8;
                    nib4[r][j] = ((m & 0x7) | ((d & 1) << 3)) as u8;
                    de_hi2[r][j] = ((d >> 1) & 0x3) as u8;
                }
            }
            let mut va = pack_va_wmma_iu8_dense_tile(&sm_hi8);
            va.extend_from_slice(&pack_va_dyadic_nibble_slices(&nib4));
            va.extend_from_slice(&pack_va_dyadic_crumb_slice(&de_hi2));
            (va, Vec::new())
        }
        DtypeCode::F32 => {
            let mut sm_hi8 = [[0u8; 64]; 16];
            let mut m_mid8 = [[0u8; 64]; 16];
            let mut m_lo8 = [[0u8; 64]; 16];
            let mut de_lo2 = [[0u8; 64]; 16];
            let mut de_hi1 = [[0u8; 64]; 16];
            for r in 0..16 {
                for j in 0..64 {
                    let m = mant_arr[r][j];
                    sm_hi8[r][j] =
                        ((((sign_arr[r][j] & 1) << 7) | ((m >> 16) & 0x7F)) & 0xFF) as u8;
                    m_mid8[r][j] = ((m >> 8) & 0xFF) as u8;
                    m_lo8[r][j] = (m & 0xFF) as u8;
                    de_lo2[r][j] = de3_arr[r][j] & 0x3;
                    de_hi1[r][j] = (de3_arr[r][j] >> 2) & 1;
                }
            }
            let mut va = pack_va_wmma_iu8_dense_tile(&sm_hi8);
            va.extend_from_slice(&pack_va_wmma_iu8_dense_tile(&m_mid8));
            va.extend_from_slice(&pack_va_wmma_iu8_dense_tile(&m_lo8));
            va.extend_from_slice(&pack_va_dyadic_crumb_slice(&de_lo2));
            (va, pack_va_dyadic_sign_aux(&de_hi1))
        }
        DtypeCode::F8E4M3 => {
            let mut sm4 = [[0u8; 64]; 16];
            let mut de_lo2 = [[0u8; 64]; 16];
            let mut de_hi1 = [[0u8; 64]; 16];
            for r in 0..16 {
                for j in 0..64 {
                    sm4[r][j] =
                        (((sign_arr[r][j] as u8) & 1) << 3) | ((mant_arr[r][j] as u8) & 0x7);
                    de_lo2[r][j] = de3_arr[r][j] & 0x3;
                    de_hi1[r][j] = (de3_arr[r][j] >> 2) & 1;
                }
            }
            let mut va = pack_va_dyadic_nibble_slices(&sm4);
            va.extend_from_slice(&pack_va_dyadic_crumb_slice(&de_lo2));
            (va, pack_va_dyadic_sign_aux(&de_hi1))
        }
        _ => return None,
    };

    Some(EncodedWave32Tile {
        tier,
        encoding: ENC_SWIZZLED_INT8,
        elem_dtype,
        subfmt,
        scale_fmt: TILE_SCALE_EXP8_16,
        va_slices,
        aux_stride_64,
        h64: false,
        va_bytes,
        aux_bytes,
        scale_bytes: pack_exp8_16_scales(&e_top_u8),
        nat_csr,
        h64_csr: Vec::new(),
        row_w_sums,
    })
}

/// Branchless post-lift tapered `9`-bit magnitude decoder (`subfmt 29`), matching Lean
/// `decodeTapered9Mag` (`proofs/LosslessSparseInt4/IntegerMantissaReductionAndZeroTies.lean`).
#[inline]
pub(crate) fn decode_tapered9_mag(c8: u8) -> u32 {
    let c = c8 as u32;
    if c == 1 {
        512
    } else {
        let top2 = c >> 6;
        let sh = top2.saturating_sub(1);
        (c - (sh << 6)) << sh
    }
}

/// Inverse post-lift tapered `9`-bit magnitude encoder (`subfmt 29`), matching Lean
/// `encodeTapered9Mag`.
#[cfg(test)]
#[inline]
pub(crate) fn encode_tapered9_mag(q: u32) -> u8 {
    if q <= 1 {
        0
    } else if q == 512 {
        1
    } else if q < 128 {
        q as u8
    } else if q < 256 {
        (64 + (q >> 1)) as u8
    } else {
        (128 + (q >> 2)) as u8
    }
}

/// Branchless post-lift tapered `10`-bit magnitude decoder (`subfmt 28`), matching Lean
/// `decodeTapered10Mag`.
#[inline]
pub(crate) fn decode_tapered10_mag(c9: u16) -> u32 {
    let c = (c9 as u32) & 0x1FF;
    let top2 = c >> 7;
    let sh = top2.saturating_sub(1);
    (c - (sh << 7)) << sh
}

/// Inverse post-lift tapered `10`-bit magnitude encoder (`subfmt 28`), matching Lean
/// `encodeTapered10Mag`.
#[cfg(test)]
#[inline]
pub(crate) fn encode_tapered10_mag(q: u32) -> u16 {
    if q < 256 {
        q as u16
    } else if q < 512 {
        (128 + (q >> 1)) as u16
    } else {
        (256 + (q >> 2)) as u16
    }
}

/// Convert an exact post-lift tapered integer magnitude `q_abs` (`<= 1020`), sign bit `sgn`,
/// row `e_top`, and `exp_bias` (`135` for `subfmt 29`, `136` for `subfmt 28`) directly to its
/// exact `IEEE-754 BF16` `u16` bit pattern in pure integer math (`0` float ops, `0` FTZ risk).
#[inline]
pub(crate) fn tapered_q_to_bf16_u16(q_abs: u32, sgn: u8, e_top: u8, exp_bias: i32) -> u16 {
    if q_abs == 0 || e_top == 0 {
        return 0u16;
    }
    let msb = 31 - q_abs.leading_zeros() as i32;
    let e_bf = (e_top as i32) - (exp_bias - 127) + msb;
    let sign_bit = ((sgn as u16) & 1) << 15;
    if e_bf >= 1 {
        let mant7 = if msb >= 7 {
            ((q_abs >> (msb - 7)) & 0x7F) as u16
        } else {
            ((q_abs << (7 - msb)) & 0x7F) as u16
        };
        sign_bit | (((e_bf as u16) & 0xFF) << 7) | mant7
    } else {
        let sh = ((e_top as i32) - (exp_bias - 133)).max(0) as u32;
        let mant7 = ((q_abs << sh) & 0x7F) as u16;
        sign_bit | mant7
    }
}

/// Encode a `[16 x 64]` finite `BF16` tile into `TILE_SUBFMT_BF16_SH2_SPLIT` (`subfmt 30`, Lean
/// `Primary Theorem 9` `bf16_opt_anchor8_separated_mantissa_lane_mask_patch_exact`):
/// - `va_bytes` (`1,280 B`, `va_slices = 5`): `[sm_hi4 (512 B) | de_hi2 (256 B) | m_lo4 (512 B)]`,
///   where `de3 = (de_hi2 << 1) | de_b0` encodes `8` octaves `de ∈ {0..7}` inline via constant-shift
///   SWAR (`~97.2%–98.5%` of LLM weights, `+0.0` inline at `(sign=0, mant7=0, de3=7)`).
/// - `aux_bytes` (per-tile buffer before bucket section split):
///   `[de_b0 (128 B = 32 u32s) | hdr_flags (4 B, bit 31 = any_lane_gt2) | lane_mask32 (4 B) | patch_words (u32[])]`.
///   When serialized across `tcount` tiles, `aux_region` lays out `[Section A: tcount * 128 B de_b0 |
///   Section B: tcount * 8 B (word0, lane_mask32) | Section C: active-lane u32 patch pool]` (`8 B`-padded),
///   giving `0` `subgroupShuffle`, `0` barriers, and `98.3%–99.3%` zero-loop lanes.
/// - `scale_bytes` (`16 B` `EXP8_16`): `et = 0` iff all `64` `raw16 == 0`, else optimal per-row
///   anchor `et ∈ [max(max_exp - 5, 8) ..= max(max_exp, 8)]`.
///
/// Used by: `encode_v3_swizzled_wave32_grid` (`--compact` `BF16` `LinearWeight2D`) and unit tests.
/// Calls: `pack_va_dyadic_nibble_slices`, `pack_va_dyadic_crumb_slice`, `pack_exp8_16_scales`,
/// `raw_elem_to_f64`.
fn encode_tile_bf16_sh2_split(raw_16: &[[u64; 64]; 16]) -> EncodedWave32Tile {
    let mut e_top_u8 = [0u8; 16];
    let mut sm_hi4 = [[0u8; 64]; 16];
    let mut m_lo4 = [[0u8; 64]; 16];
    let mut de_hi2 = [[0u8; 64]; 16];
    let mut de_b0 = [[0u8; 64]; 16];
    let mut row_w_sums = [0.0f32; 16];

    for r in 0..16 {
        let mut any_nz_raw = false;
        let mut max_exp = 0u8;
        let mut rsum = 0.0f64;
        for j in 0..64 {
            let raw16 = (raw_16[r][j] & 0xFFFF) as u16;
            if raw16 != 0 {
                any_nz_raw = true;
                let exp8 = ((raw16 >> 7) & 0xFF) as u8;
                if exp8 > max_exp {
                    max_exp = exp8;
                }
                rsum += raw_elem_to_f64(DtypeCode::BF16, raw16 as u64);
            }
        }
        row_w_sums[r] = rsum as f32;
        if !any_nz_raw {
            e_top_u8[r] = 0;
            continue;
        }
        // Choose optimal per-row anchor `et in [max(max_exp - 5, 8) ..= max(max_exp, 8)]`
        // maximizing inline `8`-octave coverage in this `64`-col row (`0` extra storage bytes).
        let hi_e = max_exp.max(8);
        let lo_e = max_exp.saturating_sub(5).max(8);
        let mut best_e = hi_e;
        let mut best_in = 0usize;
        for cand_e in (lo_e..=hi_e).rev() {
            let mut in_cnt = 0usize;
            for j in 0..64 {
                let raw16 = (raw_16[r][j] & 0xFFFF) as u16;
                if raw16 == 0 {
                    in_cnt += 1;
                    continue;
                }
                let sign = ((raw16 >> 15) & 1) as u8;
                let exp8 = ((raw16 >> 7) & 0xFF) as u8;
                let mant7 = (raw16 & 0x7F) as u8;
                if exp8 >= 1 && exp8 <= cand_e {
                    let de = cand_e - exp8;
                    if de <= 7 && !(sign == 0 && mant7 == 0 && de == 7) {
                        in_cnt += 1;
                    }
                }
            }
            if in_cnt > best_in {
                best_in = in_cnt;
                best_e = cand_e;
                if best_in == 64 {
                    break;
                }
            }
        }
        e_top_u8[r] = best_e;
    }

    let mut lane_mask32 = 0u32;
    let mut lane_outliers: [Vec<u16>; 32] = std::array::from_fn(|_| Vec::new());
    let mut de_b0_words = [0u32; 32];

    for lane in 0..32usize {
        let r = lane & 15;
        let half = lane >> 4;
        let et = e_top_u8[r];
        let mut b0_word = 0u32;
        for b in 0..32usize {
            let g = b >> 3;
            let jb = b & 7;
            let j = g * 16 + half * 8 + jb;
            let raw16 = (raw_16[r][j] & 0xFFFF) as u16;
            let sign = ((raw16 >> 15) & 1) as u8;
            let exp8 = ((raw16 >> 7) & 0xFF) as u8;
            let mant7 = (raw16 & 0x7F) as u8;
            sm_hi4[r][j] = (sign << 3) | (mant7 >> 4);
            m_lo4[r][j] = mant7 & 0xF;
            if et == 0 {
                de_hi2[r][j] = 0;
                de_b0[r][j] = 0;
                continue;
            }
            if raw16 == 0 {
                // `+0.0` inline sentinel `(sign=0, mant7=0, de3=7)` -> `0` patch bytes.
                de_hi2[r][j] = 3;
                de_b0[r][j] = 1;
                b0_word |= 1u32 << b;
                continue;
            }
            let inline_ok = exp8 >= 1 && exp8 <= et && {
                let de = et - exp8;
                de <= 7 && !(sign == 0 && mant7 == 0 && de == 7)
            };
            if inline_ok {
                let de = et - exp8;
                de_hi2[r][j] = (de >> 1) & 3;
                de_b0[r][j] = de & 1;
                b0_word |= ((de & 1) as u32) << b;
            } else {
                // Outlier (`-0.0`, subnormal, `exp8 > et`, `et - exp8 >= 8`, or `(0,0,et-7)`):
                // store `de3 = 0` so `(0,0,7)` zero-mask never clears `sign`/`mant7`, and emit `h16`.
                de_hi2[r][j] = 0;
                de_b0[r][j] = 0;
                let h16 = 0x8000u16 | ((exp8 as u16) << 5) | (b as u16);
                lane_outliers[lane].push(h16);
            }
        }
        de_b0_words[lane] = b0_word;
        if !lane_outliers[lane].is_empty() {
            lane_mask32 |= 1u32 << lane;
        }
    }

    let active_lanes = lane_mask32.count_ones() as usize;
    let mut primary_words: Vec<u32> = Vec::with_capacity(active_lanes);
    let mut overflow_words: Vec<u32> = Vec::new();
    let mut any_lane_gt2 = false;

    for lane in 0..32usize {
        let outs = &lane_outliers[lane];
        match outs.len() {
            0 => {}
            1 => {
                primary_words.push(outs[0] as u32);
            }
            2 => {
                primary_words.push((outs[0] as u32) | ((outs[1] as u32) << 16));
            }
            m => {
                any_lane_gt2 = true;
                let extra_rel_w = active_lanes + overflow_words.len();
                let extra_cnt_w = (m - 1).div_ceil(2);
                debug_assert!(extra_cnt_w >= 1 && extra_cnt_w <= 16);
                debug_assert!(extra_rel_w < 4096);
                let mut idx = 1usize;
                while idx < m {
                    let lo = outs[idx] as u32;
                    let hi = if idx + 1 < m { outs[idx + 1] as u32 } else { 0u32 };
                    overflow_words.push(lo | (hi << 16));
                    idx += 2;
                }
                let raw_pk = (outs[0] as u32)
                    | 0x4000u32
                    | (((extra_cnt_w as u32 - 1) & 0xF) << 16)
                    | ((extra_rel_w as u32) << 20);
                primary_words.push(raw_pk);
            }
        }
    }

    let hdr_flags: u32 = if any_lane_gt2 { 0x8000_0000 } else { 0 };
    let mut aux_bytes = Vec::with_capacity(136 + (primary_words.len() + overflow_words.len()) * 4);
    for &w in &de_b0_words {
        aux_bytes.extend_from_slice(&w.to_le_bytes());
    }
    aux_bytes.extend_from_slice(&hdr_flags.to_le_bytes());
    aux_bytes.extend_from_slice(&lane_mask32.to_le_bytes());
    for &w in &primary_words {
        aux_bytes.extend_from_slice(&w.to_le_bytes());
    }
    for &w in &overflow_words {
        aux_bytes.extend_from_slice(&w.to_le_bytes());
    }

    let mut va_bytes = Vec::with_capacity(1280);
    va_bytes.extend_from_slice(&pack_va_dyadic_nibble_slices(&sm_hi4));
    va_bytes.extend_from_slice(&pack_va_dyadic_crumb_slice(&de_hi2));
    va_bytes.extend_from_slice(&pack_va_dyadic_nibble_slices(&m_lo4));

    EncodedWave32Tile {
        tier: TopsTierV3::T5Bf16OrFp16,
        encoding: ENC_SWIZZLED_INT8,
        elem_dtype: DtypeCode::I8,
        subfmt: TILE_SUBFMT_BF16_SH2_SPLIT,
        scale_fmt: TILE_SCALE_EXP8_16,
        va_slices: 5,
        aux_stride_64: 0,
        h64: false,
        va_bytes,
        aux_bytes,
        scale_bytes: pack_exp8_16_scales(&e_top_u8),
        nat_csr: Vec::new(),
        h64_csr: Vec::new(),
        row_w_sums,
    }
}

/// Compute branchless `clz`-guided residual shift `sh` (`0..=7`) and bit-width `bw` (`0..=8`)
/// for `a = |qA| ∈ 0..=127`, matching Lean `sub31ClzOctaveShift` and `sub31ClzOctaveBwHw`
/// (`proofs/LosslessSparseInt4/IntegerMantissaReductionAndZeroTies.lean`).
///
/// Used by: `encode_tile_bf16_int_peel` and `decode_swizzled_tile_rows_f64`.
/// Calls: `u32::leading_zeros`.
#[inline]
pub(crate) const fn sub31_clz_octave_sh_bw(a: u32) -> (u32, u32) {
    if a == 0 {
        (0, 0)
    } else {
        let sh = if a == 1 {
            0
        } else {
            32 - (a - 1).leading_zeros()
        };
        let bw = if a == 127 { 2 } else { 8 - sh };
        (sh, bw)
    }
}

/// Compute exact serialized `aux` byte length (`8 B`-aligned) for a `TILE_SUBFMT_BF16_INT_PEEL`
/// (`subfmt 31`) bucket of `tcount` tiles with `total_rb_u16` `u16` residual halfwords and
/// `total_patch_words` `u32` patch pool words across Sections `B1..B4`.
///
/// Used by: `encode_v3_swizzled_wave32_grid` (`exact_serialized_info` and `build_serialized`).
/// Calls: None.
#[inline]
const fn sub31_bucket_aux_len(
    tcount: usize,
    total_rb_u16: usize,
    total_patch_words: usize,
) -> usize {
    let sec_b1_bytes = ((tcount + 2) & !1) * 4;
    let sec_b2_bytes = (total_rb_u16 * 2 + 7) & !7;
    let sec_b3_bytes = tcount * 8;
    let sec_b4_bytes = (total_patch_words * 4 + 7) & !7;
    sec_b1_bytes + sec_b2_bytes + sec_b3_bytes + sec_b4_bytes
}

/// Encode a `[16 x 64]` finite `BF16` tile into `TILE_SUBFMT_BF16_INT_PEEL` (`subfmt 31`, Lean
/// `Primary Theorem 15` `bf16_post_lift_cascade_qa_and_clz_octave_trimmed_rb_exact`, `100%` integer):
/// - Contiguous `Plane-A` (`1,040 B/tile` = `8.125 bpw`, `0` touches to `Plane-B` during `N = 1` draft):
///   - `va_bytes` (`1,024 B`, `va_slices = 4`): `pack_va_wmma_iu8_dense_tile(&qa_u8)` (`subfmt 7`-identical).
///   - `scale_bytes` (`16 B` `EXP8_16`): optimal `e_top[r]` (`0` iff all `64` `raw16 == 0`, else selected
///     over `cand_e ∈ [max_exp.saturating_sub(5).max(8) ..= max_exp.max(8)]` using exact `u128`/`i128`
///     dyadic squared-error / squared-norm arithmetic `row_err2 * 10000 <= 25 * row_nrm2`, `exp_bias = 133`
///     for `Plane-A` `qA` and `141` for `z`).
/// - Contiguous `Plane-B` (`aux`, `aux_stride_64 = 0`, assembled across `tcount` tiles into Sections `B1..B4`):
///   - Section B1: `u32 rb_tile_u16_offs[tcount + 1]` (`0u32`-padded to even word count).
///   - Section B2: `clz`-octave `u16` `rB` bit-stream (`u == 3` at `|qA| == 127` signals high-escape `zDense = 0`).
///   - Section B3: `tcount` `(ck_rel_w, lane_mask32)` `u32` pairs (`8 B/tile`).
///   - Section B4: non-duplicating `u32` patch pool (`cnt == 1` inline `1` word; `cnt >= 2` `cnt` words total).
///
/// Used by: `encode_v3_swizzled_wave32_grid` (`--compact` `BF16` `LinearWeight2D`) and unit tests.
/// Calls: `sub31_clz_octave_sh_bw`, `pack_va_wmma_iu8_dense_tile`, `pack_exp8_16_scales`.
fn encode_tile_bf16_int_peel(raw_16: &[[u64; 64]; 16]) -> EncodedWave32Tile {
    let mut e_top_u8 = [0u8; 16];
    let mut qa_u8 = [[0u8; 64]; 16];
    let row_w_sums = [0.0f32; 16];

    for r in 0..16 {
        let mut any_nz_raw = false;
        let mut max_exp = 0u8;
        for j in 0..64 {
            let raw16 = (raw_16[r][j] & 0xFFFF) as u16;
            if raw16 != 0 {
                any_nz_raw = true;
                let exp8 = ((raw16 >> 7) & 0xFF) as u8;
                if exp8 < 255 && exp8 > max_exp {
                    max_exp = exp8;
                }
            }
        }
        if !any_nz_raw {
            e_top_u8[r] = 0;
            continue;
        }

        let hi_e = max_exp.max(8);
        let lo_e = max_exp.saturating_sub(5).max(8);
        let ref_e = hi_e as u32;

        // Exact `u128`/`i128` dyadic integer row norm relative to quantum `Q = 2^(ref_e - 179)` (`0` float ops):
        // normal `|w| = (128 + mant7) * 2^(exp8 - 134)` -> shift `45 - (ref_e - exp8)`;
        // `Plane-A` `|w_A| = |qA| * 2^(cand_e - 133)` -> shift `46 - (ref_e - cand_e)`.
        let mut w_signed = [0i128; 64];
        let mut below_quantum_nz = [false; 64];
        let mut row_nrm2_u128 = 0u128;
        for j in 0..64 {
            let raw16 = (raw_16[r][j] & 0xFFFF) as u16;
            if (raw16 & 0x7FFF) == 0 {
                continue;
            }
            let sign = (raw16 >> 15) & 1;
            let exp8 = ((raw16 >> 7) & 0xFF) as u32;
            let mant7 = (raw16 & 0x7F) as u128;
            if exp8 >= 1 && exp8 < 255 && (ref_e - exp8) <= 45 {
                let w_u128 = (128u128 + mant7) << (45 - (ref_e - exp8));
                row_nrm2_u128 += w_u128 * w_u128;
                w_signed[j] = if sign != 0 {
                    -(w_u128 as i128)
                } else {
                    w_u128 as i128
                };
            } else if exp8 == 0 && ref_e <= 46 {
                let w_u128 = mant7 << (45 - (ref_e - 1));
                row_nrm2_u128 += w_u128 * w_u128;
                w_signed[j] = if sign != 0 {
                    -(w_u128 as i128)
                } else {
                    w_u128 as i128
                };
            } else if exp8 < 255 {
                below_quantum_nz[j] = true;
            }
        }

        let mut best_e = hi_e;
        let mut best_bits = usize::MAX;
        for cand_e in (lo_e..=hi_e).rev() {
            let mut lane0_bits = 0usize;
            let mut lane1_bits = 0usize;
            let mut row_patch_cnt = 0usize;
            let mut row_err2_u128 = 0u128;
            let qa_shift = 46 - (ref_e - (cand_e as u32));

            for half in 0..2usize {
                for g in 0..4usize {
                    for jb in 0..8usize {
                        let j = g * 16 + half * 8 + jb;
                        let raw16 = (raw_16[r][j] & 0xFFFF) as u16;
                        let (qa_i8, bw, is_patch) = if raw16 == 0 {
                            (0i8, 0u32, false)
                        } else {
                            let sign = (raw16 >> 15) & 1;
                            let exp8 = ((raw16 >> 7) & 0xFF) as u8;
                            let mant7 = (raw16 & 0x7F) as u32;
                            if exp8 >= 1 && exp8 <= cand_e && (cand_e - exp8) <= 7 {
                                let de = (cand_e - exp8) as u32;
                                let mag = (128u32 + mant7) << (7 - de);
                                let a = ((mag + 128) >> 8).min(127);
                                let qa = if sign != 0 { -(a as i8) } else { a as i8 };
                                let (_sh, bw) = sub31_clz_octave_sh_bw(a);
                                (qa, bw, false)
                            } else if exp8 > cand_e && exp8 < 255 {
                                let qa = if sign != 0 { -127i8 } else { 127i8 };
                                (qa, 2u32, true)
                            } else {
                                (0i8, 0u32, true)
                            }
                        };
                        if half == 0 {
                            lane0_bits += bw as usize;
                        } else {
                            lane1_bits += bw as usize;
                        }
                        if is_patch {
                            row_patch_cnt += 1;
                        }
                        if below_quantum_nz[j] {
                            // Non-zero low escape below `Q = 2^(ref_e - 179)` has `|w / Q| < 128` -> `(w / Q)^2 < 16384`.
                            row_err2_u128 += 16_384u128;
                        } else {
                            let qa_u128 = (qa_i8.unsigned_abs() as u128) << qa_shift;
                            let qa_signed = if qa_i8 < 0 {
                                -(qa_u128 as i128)
                            } else {
                                qa_u128 as i128
                            };
                            let err_abs = (w_signed[j] - qa_signed).unsigned_abs();
                            row_err2_u128 += err_abs * err_abs;
                        }
                    }
                }
            }

            if cand_e == hi_e || row_err2_u128 * 10_000u128 <= 25u128 * row_nrm2_u128 {
                let cand_bits =
                    ((lane0_bits + 15) / 16 + (lane1_bits + 15) / 16) * 16 + 32 * row_patch_cnt;
                if cand_bits < best_bits {
                    best_bits = cand_bits;
                    best_e = cand_e;
                }
            }
        }
        e_top_u8[r] = best_e;
    }

    let mut lane_mask32 = 0u32;
    let mut all_rb_hws: Vec<u16> = Vec::with_capacity(256);
    let mut lane_patches: [Vec<(u16, u32)>; 32] = std::array::from_fn(|_| Vec::new());

    for lane in 0..32usize {
        let r = lane & 15;
        let half = lane >> 4;
        let et = e_top_u8[r];
        let mut lane_hws = [0u16; 16];
        let mut bit_pos = 0usize;

        for b in 0..32usize {
            let g = b >> 3;
            let jb = b & 7;
            let j = g * 16 + half * 8 + jb;
            let raw16 = (raw_16[r][j] & 0xFFFF) as u16;
            if et == 0 || raw16 == 0 {
                qa_u8[r][j] = 0;
                continue;
            }
            let sign = (raw16 >> 15) & 1;
            let exp8 = ((raw16 >> 7) & 0xFF) as u8;
            let mant7 = (raw16 & 0x7F) as u32;
            let (qa_i8, bw, u_val) = if exp8 >= 1 && exp8 <= et && (et - exp8) <= 7 {
                let de = (et - exp8) as u32;
                let mag = (128u32 + mant7) << (7 - de);
                let a = ((mag + 128) >> 8).min(127);
                let qa = if sign != 0 { -(a as i8) } else { a as i8 };
                let (sh, bw) = sub31_clz_octave_sh_bw(a);
                let u = (mag - ((a << 8) - 128)) >> sh;
                debug_assert!(u < (1u32 << bw));
                debug_assert!(!(a == 127 && u == 3));
                (qa, bw as usize, u)
            } else if exp8 > et && exp8 < 255 {
                let qa = if sign != 0 { -127i8 } else { 127i8 };
                lane_patches[lane].push((raw16, b as u32));
                (qa, 2usize, 3u32)
            } else {
                lane_patches[lane].push((raw16, b as u32));
                (0i8, 0usize, 0u32)
            };
            qa_u8[r][j] = qa_i8 as u8;
            if bw > 0 {
                let hw_idx = bit_pos >> 4;
                let bit_in_hw = bit_pos & 15;
                lane_hws[hw_idx] |= ((u_val << bit_in_hw) & 0xFFFF) as u16;
                if bit_in_hw + bw > 16 {
                    lane_hws[hw_idx + 1] |= (u_val >> (16 - bit_in_hw)) as u16;
                }
                bit_pos += bw;
            }
        }

        let hw_cnt = (bit_pos + 15) / 16;
        debug_assert!(hw_cnt <= 16);
        all_rb_hws.extend_from_slice(&lane_hws[..hw_cnt]);
        if !lane_patches[lane].is_empty() {
            lane_mask32 |= 1u32 << lane;
        }
    }

    let active_lanes = lane_mask32.count_ones() as usize;
    let mut primary_words: Vec<u32> = Vec::with_capacity(active_lanes);
    let mut overflow_words: Vec<u32> = Vec::new();
    for lane in 0..32usize {
        let patches = &lane_patches[lane];
        match patches.len() {
            0 => {}
            1 => {
                let (r0, p0) = patches[0];
                let pw = ((r0 as u32) << 5) | (p0 & 31);
                debug_assert!((pw & 0x8000_0000) == 0);
                primary_words.push(pw);
            }
            cnt => {
                debug_assert!((2..=32).contains(&cnt));
                let extra_rel_w = active_lanes + overflow_words.len();
                debug_assert!(extra_rel_w < 1024);
                let (r0, p0) = patches[0];
                let pw = 0x8000_0000u32
                    | ((extra_rel_w as u32) << 21)
                    | ((r0 as u32) << 5)
                    | (p0 & 31);
                primary_words.push(pw);
                let (r1, p1) = patches[1];
                overflow_words
                    .push((((cnt - 1) as u32) << 21) | ((r1 as u32) << 5) | (p1 & 31));
                for &(rk, pk) in &patches[2..] {
                    overflow_words.push(((rk as u32) << 5) | (pk & 31));
                }
            }
        }
    }

    let tile_rb_u16 = all_rb_hws.len();
    let tile_patch_words = primary_words.len() + overflow_words.len();
    debug_assert!(tile_rb_u16 <= 512 && tile_patch_words <= 1024);
    let mut aux_bytes = Vec::with_capacity(8 + tile_rb_u16 * 2 + tile_patch_words * 4);
    aux_bytes.extend_from_slice(&lane_mask32.to_le_bytes());
    aux_bytes.extend_from_slice(&(tile_rb_u16 as u16).to_le_bytes());
    aux_bytes.extend_from_slice(&(tile_patch_words as u16).to_le_bytes());
    for &hw in &all_rb_hws {
        aux_bytes.extend_from_slice(&hw.to_le_bytes());
    }
    for &w in &primary_words {
        aux_bytes.extend_from_slice(&w.to_le_bytes());
    }
    for &w in &overflow_words {
        aux_bytes.extend_from_slice(&w.to_le_bytes());
    }

    EncodedWave32Tile {
        tier: TopsTierV3::T4H64DualInt4Or8Bit,
        encoding: ENC_SWIZZLED_INT8,
        elem_dtype: DtypeCode::I8,
        subfmt: TILE_SUBFMT_BF16_INT_PEEL,
        scale_fmt: TILE_SCALE_EXP8_16,
        va_slices: 4,
        aux_stride_64: 0,
        h64: false,
        va_bytes: pack_va_wmma_iu8_dense_tile(&qa_u8),
        aux_bytes,
        scale_bytes: pack_exp8_16_scales(&e_top_u8),
        nat_csr: Vec::new(),
        h64_csr: Vec::new(),
        row_w_sums,
    }
}

/// Encode an `[m_rows x k_cols]` (`m_rows >= 1`, `k_cols >= 1`) matrix into `256`-byte-aligned
/// `PLANE_FLAG_SWIZZLED_EV_OD` Wave32 `[16 x 64]` Matrix-Core tile planes (zero-padding boundary
/// rows/columns offline via $0 \cdot x = 0$), falling back to full-tensor `assemble_v3_passthrough`
/// (`passthrough_preferred = true`, `0` `PLANE_FLAG_NATIVE_REMAINDER` mixed blocks) whenever any tile
/// cannot be encoded into integer Matrix-Core slices or serialized plane bytes do not strictly shrink
/// `orig_raw_bytes`.
///
/// Lossless speed-gated cascade order (`StrictBitwise` and `OutputReferredBH7`):
///   1. Natural `T0` (`0` bytes), `T1` (`subfmt 1`), `NVFP4` (`subfmt 8`), natural `INT4` (`subfmt 2`/`14`),
///      and natural `INT8` (`subfmt 5`/`7`).
///   2. Exact `4`-bit `T2` `H_64` (`subfmt 3`, when `k_cols % 64 == 0`).
///   3. Zero-`CSR` natural direct-load (`va = *sp`, `0` bit-unpacking): `subfmt 10 -> 11 -> 20 -> 12 -> 13 -> 15 -> 17`,
///      promoting dense-quad / wide-octave tiles to `subfmt 12`/`13`/`17` when tensor byte headroom permits.
///   4. `Stage B1` lossless integer `H_64` (`subfmt 6/7/10/12`, when `k_cols % 64 == 0`).
///   5. Zero-`CSR` natural dyadic compact formats (`subfmt 21` `1,552 B` `BF16`, `subfmt 16` `1,984 B` `FP16` / `3,648 B` `FP32`),
///      also recorded as compact demotion candidates if promoted tiles push `payload.len() >= native_bytes`.
///   6. Extreme `> 17`-octave `CSR`-assisted natural fallback (`subfmt 21/16/10/11/20`), or full-tensor native passthrough.
///
/// Used by: `crate::codec::cascade_selector::encode_tcas_v3` and `encode_v3_h64_grid`.
/// Calls: `neg_zero_dtype_pattern`, `read_raw_elem_u64`, `raw_elem_to_f64`, `try_tile_t1_sparse2of4`,
/// `pack_va_nvfp4_wmma_iu8_tile`, `try_tile_natural_int4`, `try_tile_natural_int8`,
/// `block64_rademacher_signs`, `forward_h64_block_exact`, `try_tile_h64_cascade`,
/// `try_tile_exact_natural_direct_load`, `try_tile_exact_natural_dyadic_fallback`,
/// `write_swizzled_plane_logical_dims`, `RuntimeIntPrecisionTier::select`, `assemble_v3_payload`,
/// `assemble_v3_passthrough`.
pub(crate) fn encode_v3_swizzled_wave32_grid(
    spec: &TcasV3EncodeSpec,
    eff_mode: AccuracyMode,
    work_buf: &[u8],
    orig_raw_bytes: &[u8],
    m_rows: usize,
    k_cols: usize,
) -> Result<TcasV3Encoded, String> {
    let dtype = spec.native_dtype;
    let native_bytes = orig_raw_bytes.len();
    let num_tile_m = m_rows.max(1).div_ceil(16);
    let blks_per_row = k_cols.max(1).div_ceil(64);
    let total_tiles = num_tile_m * blks_per_row;
    let num_blocks = total_tiles * 16;
    let use_bf16_split_mantissa = dtype == DtypeCode::BF16
        && !spec.bitwise_strict
        && eff_mode != AccuracyMode::StrictBitwise
        && matches!(spec.role, TensorRole::LinearWeight2D)
        && spec.num_experts <= 1
        && spec.disabled_dtypes.allows_bf16();
    let force_legacy_sub30 =
        std::env::var("LSI4_BF16_SUBFMT30").ok().as_deref() == Some("1");
    let use_bf16_int_peel = use_bf16_split_mantissa
        && !force_legacy_sub30
        && spec.disabled_dtypes.allows_int8()
        && total_tiles >= 16
        && (k_cols % 64) == 0;
    let use_bf16_sh2_split = use_bf16_split_mantissa
        && force_legacy_sub30
        && spec.disabled_dtypes.allows_int8()
        && total_tiles >= 16
        && (k_cols % 64) == 0;
    let allow_companion_preswizzle = spec.allow_companion_preswizzle
        && eff_mode != AccuracyMode::StrictBitwise
        && total_tiles >= 16
        && (spec.companion_flags & (DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_QZEROS)) != 0
        && matches!(
            dtype,
            DtypeCode::U4 | DtypeCode::I4 | DtypeCode::Nvfp4 | DtypeCode::I8
        );
    let companion_preswizzle_cap = if allow_companion_preswizzle {
        native_bytes.saturating_add(4096)
    } else {
        native_bytes
    };
    let native_tile_bytes = if dtype.is_packed_4bit() {
        (16 * 64) / 2
    } else {
        16 * 64 * dtype.elem_byte_width()
    };
    let amortized_hdr_bytes = if total_tiles == 1
        && dtype == DtypeCode::F32
        && spec.role.is_matrix_core_2d3d()
    {
        1024usize
    } else {
        512usize.div_ceil(total_tiles.max(1))
    };
    let strict_tile_bytes = native_tile_bytes.saturating_sub(amortized_hdr_bytes);
    let promo_tile_bytes = if total_tiles > 1 {
        match dtype {
            DtypeCode::BF16 | DtypeCode::F16 => 3200usize.max(strict_tile_bytes),
            DtypeCode::F32 | DtypeCode::F64 => 4608usize.max(strict_tile_bytes),
            DtypeCode::F8E4M3 | DtypeCode::F8E5M2 => 1536usize.max(strict_tile_bytes),
            _ => strict_tile_bytes,
        }
    } else {
        strict_tile_bytes
    };
    let csr_plane_hdr = 256usize.div_ceil(total_tiles.max(1));

    let csr_elem_dtype: Option<DtypeCode> =
        if dtype == DtypeCode::F64 && spec.disabled_dtypes.allows_f64() {
            Some(DtypeCode::F64)
        } else if spec.disabled_dtypes.allows_fp32() {
            Some(DtypeCode::F32)
        } else if spec.disabled_dtypes.allows_bf16() && dtype == DtypeCode::BF16 {
            Some(DtypeCode::BF16)
        } else {
            None
        };
    let csr_stride = csr_elem_dtype
        .map(|c| csr_patch_record_bytes(c as u8))
        .unwrap_or(CSR_PATCH_RECORD_BYTES_DEFAULT);

    #[derive(Hash, PartialEq, Eq, Clone, Copy)]
    struct TileBucketKey {
        tier: u8,
        encoding: u8,
        elem_dtype: u8,
        subfmt: u8,
        scale_fmt: u8,
        va_slices: u8,
        aux_stride_64: u8,
        h64: bool,
    }

    struct SelectedTileSlot {
        tile_id: u32,
        tile_m: usize,
        col_blk: usize,
        neg_zeros: Vec<u32>,
        chosen: Option<EncodedWave32Tile>,
        demote_alt: Option<EncodedWave32Tile>,
    }

    let nz_pat = if spec.bitwise_strict {
        neg_zero_dtype_pattern(dtype)
    } else {
        None
    };

    let make_full_passthrough = || -> TcasV3Encoded {
        let payload = assemble_v3_passthrough(dtype, work_buf, total_elems_u32(m_rows * k_cols));
        let mut st = TopsTierV3Stats::default();
        st.native_bytes = native_bytes as u64;
        st.stored_bytes = native_bytes as u64;
        st.record_block(
            TopsTierV3::T7Fp64OrPassthrough,
            (m_rows * k_cols) as u64,
            native_bytes as u64,
            false,
        );
        let mut dflags = spec.companion_flags | DESC_FLAG_IS_PASSTHROUGH;
        if spec.bitwise_strict {
            dflags |= DESC_FLAG_STRICT;
        }
        if spec.tied_embed_lm_head {
            dflags |= DESC_FLAG_TIED_EMBED_LM_HEAD;
        }
        if (spec.post_scale_s_down - 1.0).abs() > 0.0 {
            dflags |= DESC_FLAG_HAS_POST_SCALE_S_DOWN;
        }
        if RuntimeIntPrecisionTier::select(dtype as u8, spec.activation_dtype).uses_bfp24() {
            dflags |= DESC_FLAG_USE_24_XLO;
        }
        let desc = TensorRuntimeDesc {
            magic_ver: LSI4_DESC_MAGIC_V3,
            role: spec.role as u8,
            native_dtype: dtype as u8,
            transform_kind: TransformKind::None as u8,
            encoding_variant: EncodingVariant::Passthrough as u8,
            accuracy_mode: eff_mode as u8,
            residency_hint: ResidencyHint::Passthrough as u8,
            flags: dflags,
            tier_mask: 1 << 7,
            basis_flags: BasisFlags::Natural as u8,
            dispersion_mod_b: spec.dispersion_mod_b,
            m_rows: spec.m_rows.max(1),
            k_cols: k_cols as u32,
            num_experts: spec.num_experts.max(1),
            disabled_dtypes_mask: spec.disabled_dtypes.0,
            sign_seed_u64: spec.sign_seed_u64,
            tensor_scale_s2: spec.tensor_scale_s2,
            post_scale_f32: spec.post_scale_s_down,
            input_scale_f32: spec.input_scale,
            downstream_alpha_f32: spec.downstream_alpha,
            planes_byte_len: payload.len() as u64,
        };
        let legacy_stats = st.to_legacy_stats(dtype == DtypeCode::F64);
        TcasV3Encoded {
            desc,
            payload,
            tier_stats: st,
            legacy_tier_stats: legacy_stats,
            passthrough_preferred: true,
            plane_a_bytes_est: native_bytes as u64,
        }
    };

    let mut slots: Vec<SelectedTileSlot> = Vec::with_capacity(total_tiles);

    for tile_id in 0..total_tiles {
        let tile_m = tile_id / blks_per_row;
        let col_blk = tile_id % blks_per_row;
        let mut raw_16 = [[0u64; 64]; 16];
        let mut vals_16 = [[0.0f64; 64]; 16];
        let mut l2_16 = [0.0f64; 16];
        let mut all_zero_tile = true;
        let mut all_finite_tile = true;
        let mut tile_neg_zeros: Vec<u32> = Vec::new();

        for row_m in 0..16 {
            let row = tile_m * 16 + row_m;
            let valid_k = if row < m_rows {
                k_cols.saturating_sub(col_blk * 64).min(64)
            } else {
                0
            };
            let base = row * k_cols + col_blk * 64;
            let mut sq = 0.0f64;
            for j in 0..valid_k {
                let r = read_raw_elem_u64(dtype, work_buf, base + j);
                raw_16[row_m][j] = r;
                let vf = raw_elem_to_f64(dtype, r);
                vals_16[row_m][j] = vf;
                if !vf.is_finite() {
                    all_finite_tile = false;
                    all_zero_tile = false;
                } else if vf != 0.0 {
                    all_zero_tile = false;
                    sq += vf * vf;
                } else if let Some(nzp) = nz_pat {
                    if r == nzp {
                        all_zero_tile = false;
                        tile_neg_zeros.push((base + j) as u32);
                    }
                }
            }
            l2_16[row_m] = sq.sqrt();
        }

        if !all_finite_tile {
            return Ok(make_full_passthrough());
        }

        if all_zero_tile
            && tile_neg_zeros.is_empty()
            && (spec.companion_flags & DESC_FLAG_HAS_QZEROS) == 0
        {
            slots.push(SelectedTileSlot {
                tile_id: tile_id as u32,
                tile_m,
                col_blk,
                neg_zeros: Vec::new(),
                chosen: None,
                demote_alt: None,
            });
            continue;
        }

        let mut chosen: Option<EncodedWave32Tile> = None;
        let mut demote_alt: Option<EncodedWave32Tile> = None;
        let sub16_companion_scaled = !matches!(
            dtype,
            DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32 | DtypeCode::F64
        ) && (spec.companion_flags
            & (DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_QZEROS | DESC_FLAG_HAS_WEIGHT_SCALE_INV))
            != 0;

        let nz_csr_bytes = if tile_neg_zeros.is_empty() {
            0
        } else {
            csr_plane_hdr + tile_neg_zeros.len() * csr_stride
        };
        let nat_int_tile_cap = native_tile_bytes.saturating_sub(nz_csr_bytes);

        let i4_sub64_comp = matches!(dtype, DtypeCode::I4 | DtypeCode::U4)
            && (spec.companion_flags & DESC_FLAG_HAS_SCALE) != 0
            && spec.optional_group_size > 0
            && (spec.optional_group_size as usize) < k_cols;
        let large_nat_float = total_tiles >= 64
            && (spec.role.is_matrix_core_2d3d() || spec.role == TensorRole::EmbedOrTiedLmHead);
        let i8_comp_scaled =
            dtype == DtypeCode::I8 && (spec.companion_flags & DESC_FLAG_HAS_SCALE) != 0;
        let w8a8_sf7_only = allow_companion_preswizzle && dtype == DtypeCode::I8;
        let can_t1 = spec.disabled_dtypes.allows_sparse_int4()
            && (spec.companion_flags & DESC_FLAG_HAS_QZEROS) == 0
            && !i4_sub64_comp
            && (dtype != DtypeCode::Nvfp4 || spec.disabled_dtypes.allows_fp4())
            && (tile_neg_zeros.is_empty() || csr_elem_dtype.is_some())
            && !(large_nat_float && dtype == DtypeCode::F8E4M3)
            && !w8a8_sf7_only;
        if can_t1 {
            chosen = try_tile_t1_sparse2of4(dtype, &raw_16, &vals_16, nat_int_tile_cap);
        }

        if chosen.is_none() && dtype == DtypeCode::Nvfp4 && spec.disabled_dtypes.allows_fp4() {
            let mut nibs_64 = [[0u8; 64]; 16];
            let mut row_w_sums = [0.0f32; 16];
            for r in 0..16 {
                let mut ws = 0.0f64;
                for j in 0..64 {
                    let n = (raw_16[r][j] & 0xF) as u8;
                    nibs_64[r][j] = n;
                    ws += e2m1_nib_to_f32(n) as f64;
                }
                row_w_sums[r] = ws as f32;
            }
            chosen = Some(EncodedWave32Tile {
                tier: TopsTierV3::T2H64Slice1OrFp4,
                encoding: ENC_DIRECT_NVFP4,
                elem_dtype: DtypeCode::Nvfp4,
                subfmt: TILE_SUBFMT_T2_NVFP4_WMMA_IU8,
                scale_fmt: TILE_SCALE_NONE,
                va_slices: 2,
                aux_stride_64: 0,
                h64: false,
                va_bytes: pack_va_nvfp4_wmma_iu8_tile(&nibs_64),
                aux_bytes: Vec::new(),
                scale_bytes: Vec::new(),
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                row_w_sums,
            });
        }

        if chosen.is_none()
            && spec.disabled_dtypes.allows_dense_int4()
            && dtype != DtypeCode::Nvfp4
            && (tile_neg_zeros.is_empty() || csr_elem_dtype.is_some())
            && !(large_nat_float && dtype == DtypeCode::F8E4M3)
            && !w8a8_sf7_only
        {
            chosen = try_tile_natural_int4(dtype, &raw_16, &vals_16, nat_int_tile_cap, true);
        }

        if chosen.is_none()
            && spec.disabled_dtypes.allows_dense_int4()
            && spec.disabled_dtypes.allows_sparse_int4()
            && !dtype.is_packed_4bit()
            && (tile_neg_zeros.is_empty() || csr_elem_dtype.is_some())
            && !(large_nat_float && dtype == DtypeCode::F8E4M3)
            && !i8_comp_scaled
        {
            let f4_cap = if matches!(dtype, DtypeCode::F8E4M3 | DtypeCode::F8E5M2) {
                strict_tile_bytes.saturating_sub(nz_csr_bytes)
            } else {
                nat_int_tile_cap
            };
            chosen = try_tile_subfmt4_fine_iu4(dtype, &raw_16, &vals_16, f4_cap);
        }

        if chosen.is_none()
            && (spec.disabled_dtypes.allows_int8() || spec.disabled_dtypes.allows_dense_int4())
            && !dtype.is_packed_4bit()
            && (tile_neg_zeros.is_empty() || csr_elem_dtype.is_some())
            && !(large_nat_float && dtype == DtypeCode::F8E4M3)
        {
            if w8a8_sf7_only && spec.disabled_dtypes.allows_int8() {
                let mut bytes_64 = [[0u8; 64]; 16];
                let mut row_w_sums = [0.0f32; 16];
                for r in 0..16 {
                    let mut ws = 0.0f64;
                    for j in 0..64 {
                        let v = (raw_16[r][j] as u8 as i8) as i32;
                        bytes_64[r][j] = v as i8 as u8;
                        ws += v as f64;
                    }
                    row_w_sums[r] = ws as f32;
                }
                chosen = Some(EncodedWave32Tile {
                    tier: TopsTierV3::T4H64DualInt4Or8Bit,
                    encoding: ENC_SWIZZLED_INT8,
                    elem_dtype: DtypeCode::I8,
                    subfmt: TILE_SUBFMT_T4_WMMA_IU8_DENSE,
                    scale_fmt: TILE_SCALE_NONE,
                    va_slices: 4,
                    aux_stride_64: 0,
                    h64: false,
                    va_bytes: pack_va_wmma_iu8_dense_tile(&bytes_64),
                    aux_bytes: Vec::new(),
                    scale_bytes: Vec::new(),
                    nat_csr: Vec::new(),
                    h64_csr: Vec::new(),
                    row_w_sums,
                });
            } else {
                let i8_cap = if matches!(dtype, DtypeCode::F8E4M3 | DtypeCode::F8E5M2) {
                    strict_tile_bytes.saturating_sub(nz_csr_bytes)
                } else {
                    nat_int_tile_cap
                };
                chosen = try_tile_natural_int8(
                    dtype,
                    &raw_16,
                    &vals_16,
                    spec.disabled_dtypes,
                    i8_cap,
                    tile_neg_zeros.is_empty(),
                );
            }
        }

        let can_h64 = !sub16_companion_scaled
            && k_cols >= 64
            && k_cols % 64 == 0
            && tile_neg_zeros.is_empty()
            && matches!(spec.transform_kind, Some(TransformKind::Wht64Dyadic));
        let can_nat_float = matches!(
            dtype,
            DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32 | DtypeCode::F64
        ) && (tile_neg_zeros.is_empty() || csr_elem_dtype.is_some());

        // Screen row `0` directly in the exact transformed `H_64` domain (`forward_h64_block_exact`),
        // testing both exact dyadic power-of-two `f32` grids (`[-32768, 32767]`, covering `subfmt 1, 4..12`)
        // and `T2` `BF16`-scaled `subfmt 3` (`try_encode_t2_h64_slice1_block64`) with `0` false rejections.
        let mut cached_r0_h64: Option<(u64, [f64; 64], bool)> = None;
        let mut cached_h64: Option<(u64, [[f64; 64]; 16])> = None;

        if chosen.is_none()
            && can_h64
            && (spec.disabled_dtypes.allows_sparse_int4()
                || spec.disabled_dtypes.allows_dense_int4())
            && 448 <= strict_tile_bytes
        {
            let sign_bits = block64_rademacher_signs(spec.sign_seed_u64, col_blk as u64);
            let r0_h64 = forward_h64_block_exact(dtype, &raw_16[0], &vals_16[0], sign_bits);
            let r0_dyadic_ok = try_fit_exact_dyadic_f64_row64(&r0_h64, -32768, 32767).is_some();
            let r0_t2_ok = !r0_dyadic_ok
                && spec.disabled_dtypes.allows_dense_int4()
                && 576 <= strict_tile_bytes
                && try_encode_t2_h64_slice1_block64(&r0_h64, l2_16[0], 0.0, true).is_some();
            cached_r0_h64 = Some((sign_bits, r0_h64, r0_dyadic_ok));
            if r0_dyadic_ok || r0_t2_ok {
                let mut w_h64 = [[0.0f64; 64]; 16];
                w_h64[0] = r0_h64;
                for r in 1..16 {
                    w_h64[r] = forward_h64_block_exact(dtype, &raw_16[r], &vals_16[r], sign_bits);
                }
                chosen = try_tile_h64_cascade(
                    dtype,
                    &raw_16,
                    &w_h64,
                    &l2_16,
                    sign_bits,
                    spec.disabled_dtypes,
                    strict_tile_bytes,
                    1,
                    3,
                );
                cached_h64 = Some((sign_bits, w_h64));
            }
        }

        // Un-gated zero-CSR direct-load (`subfmt 9/10/11/20/12/13/15`) vs adaptive outlier-capped
        // `8`-octave `subfmt 22..25`, ranked by calibrated roofline latency (`T_candidate <= T_native`).
        let cand_direct = if chosen.is_none() && can_nat_float {
            try_tile_exact_natural_direct_load(
                dtype,
                &raw_16,
                &vals_16,
                spec.disabled_dtypes,
                tile_m,
                col_blk,
                k_cols,
                strict_tile_bytes,
                csr_plane_hdr,
                csr_elem_dtype,
                tile_neg_zeros.len(),
                false,
            )
        } else {
            None
        };

        let need_prelim1 = chosen.is_none()
            && (large_nat_float || cand_direct.is_none())
            && matches!(
                dtype,
                DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32 | DtypeCode::F8E4M3
            )
            && (tile_neg_zeros.is_empty() || csr_elem_dtype.is_some());
        let cand_prelim1 = if need_prelim1 {
            let bf16_prelim1_word_cap = if spec.bitwise_strict && total_tiles <= 128 {
                24usize
            } else {
                0usize
            };
            let per_tile_word_cap = if !spec.bitwise_strict {
                match dtype {
                    DtypeCode::BF16 => 0usize,
                    DtypeCode::F8E4M3 => 48usize,
                    DtypeCode::F16 => 58usize,
                    _ => 64usize,
                }
            } else if large_nat_float {
                match dtype {
                    DtypeCode::BF16 => bf16_prelim1_word_cap,
                    DtypeCode::F16 => 26usize,
                    DtypeCode::F8E4M3 => 24usize,
                    _ => 28usize,
                }
            } else {
                usize::MAX
            };
            let (prelim1_exceeds_nz_cap, prelim1_outlier_cap) = if per_tile_word_cap < usize::MAX {
                if tile_neg_zeros.len() > per_tile_word_cap {
                    (true, Some(0usize))
                } else {
                    (false, Some(per_tile_word_cap - tile_neg_zeros.len()))
                }
            } else {
                (false, None)
            };
            let prelim1_max_tile_bytes =
                if dtype == DtypeCode::F8E4M3 && !spec.bitwise_strict && total_tiles > 1 {
                    strict_tile_bytes.max(912 + 4 + 48 * 4)
                } else {
                    strict_tile_bytes
                };
            if !prelim1_exceeds_nz_cap {
                let mut p_opt = try_tile_prelim1_de3(
                    dtype,
                    &raw_16,
                    &vals_16,
                    spec.disabled_dtypes,
                    tile_m,
                    col_blk,
                    k_cols,
                    prelim1_max_tile_bytes,
                    per_tile_word_cap,
                    prelim1_outlier_cap,
                    use_bf16_split_mantissa,
                );
                let prelim1_rec_bytes = if total_tiles >= 64 && dtype != DtypeCode::F64 {
                    if dtype == DtypeCode::F32 { 8usize } else { 4usize }
                } else {
                    csr_stride
                };
                if p_opt.as_ref().is_some_and(|t| {
                    t.total_tile_bytes(prelim1_rec_bytes) + tile_neg_zeros.len() * prelim1_rec_bytes
                        > prelim1_max_tile_bytes
                }) {
                    p_opt = None;
                }
                p_opt
            } else {
                None
            }
        } else {
            None
        };

        if chosen.is_none() {
            match (cand_direct, cand_prelim1) {
                (Some(d), None) => {
                    chosen = Some(d);
                }
                (None, Some(p)) => {
                    chosen = Some(p);
                }
                (Some(d), Some(p)) => {
                    if !large_nat_float {
                        chosen = Some(d);
                        demote_alt = Some(p);
                    } else {
                        let prelim1_rec_bytes = if dtype == DtypeCode::F32 { 8usize } else { 4usize };
                        let d_bytes = d.total_tile_bytes(csr_stride);
                        let p_bytes = p.total_tile_bytes(prelim1_rec_bytes)
                            + tile_neg_zeros.len() * prelim1_rec_bytes;
                        let p_words_mult = if dtype == DtypeCode::F32 { 2usize } else { 1usize };
                        let p_out_words = (p.nat_csr.len() + tile_neg_zeros.len()) * p_words_mult;
                        let tops_d =
                            subfmt_effective_peak_tops_rdna4(d.subfmt, d.va_slices, dtype);
                        let tops_p =
                            subfmt_effective_peak_tops_rdna4(p.subfmt, p.va_slices, dtype);
                        let lat_d = estimate_tile_roofline_latency_sec(
                            d_bytes, tops_d, 0, false, m_rows,
                        );
                        let lat_p = estimate_tile_roofline_latency_sec(
                            p_bytes,
                            tops_p,
                            p_out_words,
                            false,
                            m_rows,
                        );
                        // Break equal-latency, equal-byte ties (`1,424 B` `subfmt 9` vs `subfmt 22`) by
                        // higher Matrix-Core TOPS (`VulkanPortableRuntime.lean::vulkan_gddr6_multislice_vs_packed_float_roofline_law`),
                        // preserving `demote_alt = Some(p)` so mixed-family tensors still coalesce to 1 launch.
                        if lat_d + 1e-15 < lat_p
                            || ((lat_d - lat_p).abs() <= 1e-15
                                && (d_bytes < p_bytes
                                    || (d_bytes == p_bytes && tops_d > tops_p)))
                        {
                            chosen = Some(d);
                            demote_alt = Some(p);
                        } else {
                            chosen = Some(p);
                        }
                    }
                }
                (None, None) => {}
            }
        }

        // On `>= 64`-tile float tensors whose 8-octave spread exceeded `Preliminary #1`'s outlier cap,
        // immediately try 12..15-octave `subfmt 21` (`BF16` `1,552 B`, `<= 32` outliers) or `subfmt 16`
        // (`FP16` `1,984 B` / `FP32` `3,648 B`, `0` outliers first, then `<= 32` outliers) BEFORE
        // direct-load promotions so mixed tiles stay in a single dyadic Matrix-Core family.
        if chosen.is_none()
            && large_nat_float
            && can_nat_float
            && matches!(dtype, DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32)
        {
            chosen = try_tile_exact_natural_dyadic_fallback(
                dtype,
                &raw_16,
                &vals_16,
                spec.disabled_dtypes,
                tile_m,
                col_blk,
                k_cols,
                strict_tile_bytes,
                csr_plane_hdr,
                csr_elem_dtype,
                tile_neg_zeros.len(),
                false,
                use_bf16_split_mantissa,
            )
            .or_else(|| {
                try_tile_exact_natural_dyadic_fallback(
                    dtype,
                    &raw_16,
                    &vals_16,
                    spec.disabled_dtypes,
                    tile_m,
                    col_blk,
                    k_cols,
                    strict_tile_bytes,
                    csr_plane_hdr,
                    csr_elem_dtype,
                    tile_neg_zeros.len(),
                    true,
                    use_bf16_split_mantissa,
                )
            });
        }

        // Fallback zero-CSR promoted direct-load pass (`subfmt 12/13/17` up to `promo_tile_bytes`)
        // when a synthetic/wide tile exceeded Preliminary #1's 8-octave outlier budget.
        if chosen.is_none() && can_nat_float {
            chosen = try_tile_exact_natural_direct_load(
                dtype,
                &raw_16,
                &vals_16,
                spec.disabled_dtypes,
                tile_m,
                col_blk,
                k_cols,
                promo_tile_bytes,
                csr_plane_hdr,
                csr_elem_dtype,
                tile_neg_zeros.len(),
                false,
            );
        }

        // Screen row `0` in exact transformed `H_64` domain before `Stage B1` `H_64` `T4..T5`
        // (`subfmt 5, 6/7, 9, 10, 12`) whenever `chosen` is `None` or larger than `704 B`,
        // accepting `h64_tile` only if strictly smaller AND roofline-faster (billing `H_64` slicer cost).
        let can_try_h64_t45 = can_h64
            && chosen
                .as_ref()
                .map(|t| !t.h64 && t.total_tile_bytes(csr_stride) > 704)
                .unwrap_or(true);

        if can_try_h64_t45 {
            let (sign_bits, r0_h64, r0_dyadic_ok) = match cached_r0_h64 {
                Some(t) => t,
                None => {
                    let sb = block64_rademacher_signs(spec.sign_seed_u64, col_blk as u64);
                    let r0 = forward_h64_block_exact(dtype, &raw_16[0], &vals_16[0], sb);
                    let ok = try_fit_exact_dyadic_f64_row64(&r0, -32768, 32767).is_some();
                    (sb, r0, ok)
                }
            };
            if r0_dyadic_ok {
                let h64_cap = chosen
                    .as_ref()
                    .map(|t| t.total_tile_bytes(csr_stride).saturating_sub(1))
                    .unwrap_or(strict_tile_bytes);
                let w_h64 = match cached_h64 {
                    Some((_, wh)) => wh,
                    None => {
                        let mut wh = [[0.0f64; 64]; 16];
                        wh[0] = r0_h64;
                        for r in 1..16 {
                            wh[r] = forward_h64_block_exact(dtype, &raw_16[r], &vals_16[r], sign_bits);
                        }
                        wh
                    }
                };
                if let Some(h64_tile) = try_tile_h64_cascade(
                    dtype,
                    &raw_16,
                    &w_h64,
                    &l2_16,
                    sign_bits,
                    spec.disabled_dtypes,
                    h64_cap,
                    4,
                    5,
                ) {
                    let accept_h64 = match chosen.as_ref() {
                        None => true,
                        Some(cur) if cur.total_tile_bytes(csr_stride) > strict_tile_bytes => true,
                        Some(cur) => {
                            let cur_b = cur.total_tile_bytes(csr_stride);
                            let h64_b = h64_tile.total_tile_bytes(csr_stride);
                            let cur_lat = estimate_tile_roofline_latency_sec(
                                cur_b,
                                subfmt_effective_peak_tops_rdna4(cur.subfmt, cur.va_slices, dtype),
                                cur.nat_csr.len() + tile_neg_zeros.len(),
                                false,
                                m_rows,
                            );
                            let h64_lat = estimate_tile_roofline_latency_sec(
                                h64_b,
                                subfmt_effective_peak_tops_rdna4(
                                    h64_tile.subfmt,
                                    h64_tile.va_slices,
                                    dtype,
                                ),
                                0,
                                true,
                                m_rows,
                            );
                            h64_b < cur_b && h64_lat <= cur_lat
                        }
                    };
                    if accept_h64 {
                        if demote_alt.is_none() {
                            demote_alt = chosen.take();
                        }
                        chosen = Some(h64_tile);
                    }
                }
            }
        }

        // Zero-CSR dyadic pass (`subfmt 21` `1,552 B` `BF16`, `subfmt 16` `1,984 B` `FP16` / `3,648 B` `FP32`)
        // before inline-outlier passes so wide-octave / subnormal tiles with zero outliers need zero strips.
        if chosen.is_none()
            && can_nat_float
            && matches!(dtype, DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32)
            && (dtype == DtypeCode::BF16 || tile_neg_zeros.is_empty())
        {
            chosen = try_tile_exact_natural_dyadic_fallback(
                dtype,
                &raw_16,
                &vals_16,
                spec.disabled_dtypes,
                tile_m,
                col_blk,
                k_cols,
                native_tile_bytes,
                csr_plane_hdr,
                csr_elem_dtype,
                tile_neg_zeros.len(),
                false,
                use_bf16_split_mantissa,
            );
        }

        // Inline-outlier (`Lsi4DyadicOutlierStrip32`, or `FP64` CSR) direct-load pass (`subfmt 20` / `subfmt 13` / `subfmt 15`)
        // preferred over `allow_csr = true` dyadic (`subfmt 21` / `subfmt 16`) for zero-unpack Matrix-Core execution
        // and compact `FP16`/`FP32` tile footprints (`1,936 B < 1,984 B`; `3,136 B < 3,648 B`).
        if chosen.is_none() && can_nat_float {
            chosen = try_tile_exact_natural_direct_load(
                dtype,
                &raw_16,
                &vals_16,
                spec.disabled_dtypes,
                tile_m,
                col_blk,
                k_cols,
                strict_tile_bytes,
                csr_plane_hdr,
                csr_elem_dtype,
                tile_neg_zeros.len(),
                true,
            )
            .or_else(|| {
                if matches!(dtype, DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32) {
                    try_tile_exact_natural_dyadic_fallback(
                        dtype,
                        &raw_16,
                        &vals_16,
                        spec.disabled_dtypes,
                        tile_m,
                        col_blk,
                        k_cols,
                        native_tile_bytes,
                        csr_plane_hdr,
                        csr_elem_dtype,
                        tile_neg_zeros.len(),
                        true,
                        use_bf16_split_mantissa,
                    )
                } else {
                    None
                }
            });
        }

        let want_demote_alt = chosen.as_ref().is_some_and(|t| {
            !matches!(
                t.subfmt,
                TILE_SUBFMT_PRELIM1_BF16_11B
                    | TILE_SUBFMT_BF16_SPLIT8_6P5
                    | TILE_SUBFMT_PRELIM1_FP16_14B
                    | TILE_SUBFMT_PRELIM1_FP32_27B
                    | TILE_SUBFMT_PRELIM1_FP8_7B
            ) && t.total_tile_bytes(csr_stride) > strict_tile_bytes
        });
        if want_demote_alt
            && can_nat_float
            && matches!(dtype, DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32)
        {
            demote_alt = try_tile_exact_natural_dyadic_fallback(
                dtype,
                &raw_16,
                &vals_16,
                spec.disabled_dtypes,
                tile_m,
                col_blk,
                k_cols,
                native_tile_bytes,
                csr_plane_hdr,
                csr_elem_dtype,
                tile_neg_zeros.len(),
                false,
                use_bf16_split_mantissa,
            )
            .or_else(|| {
                try_tile_exact_natural_dyadic_fallback(
                    dtype,
                    &raw_16,
                    &vals_16,
                    spec.disabled_dtypes,
                    tile_m,
                    col_blk,
                    k_cols,
                    native_tile_bytes,
                    csr_plane_hdr,
                    csr_elem_dtype,
                    tile_neg_zeros.len(),
                    true,
                    use_bf16_split_mantissa,
                )
            });
        }

        let tenc = if let Some(t) = chosen {
            t
        } else if use_bf16_int_peel {
            encode_tile_bf16_int_peel(&raw_16)
        } else if use_bf16_sh2_split {
            encode_tile_bf16_sh2_split(&raw_16)
        } else {
            return Ok(make_full_passthrough());
        };
        slots.push(SelectedTileSlot {
            tile_id: tile_id as u32,
            tile_m,
            col_blk,
            neg_zeros: tile_neg_zeros,
            chosen: Some(tenc),
            demote_alt,
        });
    }

    // Build payload helper so we can greedily demote promoted tiles (`subfmt 12/13/17 -> subfmt 21/16`)
    // if multi-limb promotion pushed serialized bytes >= `native_bytes`.
    let build_serialized = |slots_ref: &[SelectedTileSlot], emit_csr_plane: bool|
     -> (
        Vec<u8>,
        TopsTierV3Stats,
        u8,
        u16,
        bool,
        bool,
        EncodingVariant,
    ) {
        let mut tile_buckets: Vec<(TileBucketKey, Vec<u32>, Vec<&EncodedWave32Tile>)> = Vec::new();
        let mut all_nat_csr: Vec<(u32, f64)> = Vec::new();
        let mut all_h64_csr: Vec<(u32, f64)> = Vec::new();
        let mut block_w_sums = vec![0.0f32; num_blocks];
        let mut stats = TopsTierV3Stats::default();
        stats.native_bytes = native_bytes as u64;
        let mut tier_mask: u8 = 0;
        let mut any_h64 = false;
        let mut any_nat = false;
        let mut primary_variant = EncodingVariant::AutoMixed;

        for slot in slots_ref {
            let Some(ref tenc) = slot.chosen else {
                tier_mask |= 1 << (TopsTierV3::T0Zero as u8);
                any_nat = true;
                for _ in 0..16 {
                    stats.record_block(TopsTierV3::T0Zero, 64, 0, false);
                }
                continue;
            };
            let tbytes = tenc.total_tile_bytes(csr_stride);
            tier_mask |= 1 << (tenc.tier as u8);
            if tenc.h64 {
                any_h64 = true;
            } else {
                any_nat = true;
                if !matches!(
                    tenc.subfmt,
                    TILE_SUBFMT_T5_MEMSAVER_SM8_SH4
                        | TILE_SUBFMT_BF16_SPLIT15_6P6
                        | TILE_SUBFMT_BF16_TAPERED10
                        | TILE_SUBFMT_BF16_TAPERED9
                        | TILE_SUBFMT_BF16_SH2_SPLIT
                        | TILE_SUBFMT_BF16_INT_PEEL
                ) {
                    for &nz_idx in &slot.neg_zeros {
                        all_nat_csr.push((nz_idx, -0.0f64));
                    }
                }
            }
            if primary_variant == EncodingVariant::AutoMixed {
                primary_variant = match tenc.subfmt {
                    TILE_SUBFMT_T1_SWMMAC_IU4_2OF4 | TILE_SUBFMT_T2_ASYM_AFFINE_IU4 => {
                        EncodingVariant::AsymAffineInt4
                    }
                    TILE_SUBFMT_T4_DUAL_S4U4_SWMMAC => EncodingVariant::MixedS4U4,
                    TILE_SUBFMT_T2_NVFP4_WMMA_IU8 => EncodingVariant::DirectNvfp4,
                    _ => EncodingVariant::AutoMixed,
                };
            }
            for r in 0..16 {
                let blk_id = (slot.tile_m * 16 + r) * blks_per_row + slot.col_blk;
                block_w_sums[blk_id] = tenc.row_w_sums[r];
                stats.record_block(tenc.tier, 64, (tbytes / 16) as u64, tenc.h64);
            }
            all_nat_csr.extend_from_slice(&tenc.nat_csr);
            all_h64_csr.extend_from_slice(&tenc.h64_csr);

            let key = TileBucketKey {
                tier: tenc.tier as u8,
                encoding: tenc.encoding,
                elem_dtype: tenc.elem_dtype as u8,
                subfmt: tenc.subfmt,
                scale_fmt: tenc.scale_fmt,
                va_slices: tenc.va_slices,
                aux_stride_64: tenc.aux_stride_64,
                h64: tenc.h64,
            };
            if let Some(b) = tile_buckets.iter_mut().find(|x| x.0 == key) {
                b.1.push(slot.tile_id);
                b.2.push(tenc);
            } else {
                tile_buckets.push((key, vec![slot.tile_id], vec![tenc]));
            }
        }

        let mut planes: Vec<PlaneBuild> = Vec::new();
        for (key, tids, tiles) in &tile_buckets {
            let tcount = tids.len();
            let indexed = tcount < total_tiles;
            let va_offset = 256usize;
            let va_len = tcount * (key.va_slices as usize) * 256;
            let aux_offset = va_offset + va_len;
            let is_var_aux_sub30 = key.subfmt == TILE_SUBFMT_BF16_SH2_SPLIT;
            let is_var_aux_sub31 = key.subfmt == TILE_SUBFMT_BF16_INT_PEEL;
            let (sub31_total_rb_u16, sub31_total_patch_w) = if is_var_aux_sub31 {
                let mut rb_sum = 0usize;
                let mut pw_sum = 0usize;
                for t in tiles {
                    debug_assert!(t.aux_bytes.len() >= 8);
                    rb_sum += u16::from_le_bytes([t.aux_bytes[4], t.aux_bytes[5]]) as usize;
                    pw_sum += u16::from_le_bytes([t.aux_bytes[6], t.aux_bytes[7]]) as usize;
                }
                (rb_sum, pw_sum)
            } else {
                (0usize, 0usize)
            };
            let aux_len = if is_var_aux_sub30 {
                let raw_var: usize = tiles.iter().map(|t| t.aux_bytes.len()).sum();
                (raw_var + 7) & !7
            } else if is_var_aux_sub31 {
                sub31_bucket_aux_len(tcount, sub31_total_rb_u16, sub31_total_patch_w)
            } else {
                tcount * (key.aux_stride_64 as usize) * 64
            };
            let scale_offset = aux_offset + aux_len;
            let sc_stride = tile_scale_stride_bytes(key.scale_fmt);
            let scale_len = tcount * sc_stride;
            let idx_offset = if indexed { scale_offset + scale_len } else { 0 };
            let total_plane_len = if indexed {
                idx_offset + tcount * 4
            } else {
                scale_offset + scale_len
            };

            let hdr = SwizzledTilePlaneHeader {
                magic: V3_TILE_PLANE_MAGIC,
                subfmt: key.subfmt,
                scale_fmt: key.scale_fmt,
                va_slices: key.va_slices,
                aux_stride_64: key.aux_stride_64,
                tile_count: tcount as u32,
                blks_per_row: blks_per_row as u32,
                va_offset: va_offset as u32,
                scale_offset: scale_offset as u32,
                aux_offset: aux_offset as u32,
                idx_offset: idx_offset as u32,
            };
            let mut pdata = Vec::with_capacity(total_plane_len);
            pdata.extend_from_slice(bytemuck::bytes_of(&hdr));
            pdata.resize(va_offset, 0u8);
            write_swizzled_plane_logical_dims(&mut pdata, m_rows as u32, k_cols as u32);
            for t in tiles {
                pdata.extend_from_slice(&t.va_bytes);
            }
            debug_assert_eq!(pdata.len(), aux_offset);
            if is_var_aux_sub30 {
                // Section A (`tcount * 128 B`): contiguous fixed `de_b0` (`32 u32/tile`).
                for t in tiles {
                    debug_assert!(t.aux_bytes.len() >= 136 && t.aux_bytes.len() % 4 == 0);
                    pdata.extend_from_slice(&t.aux_bytes[0..128]);
                }
                // Section B (`tcount * 8 B`): contiguous `(word0, lane_mask32)` patch headers.
                let mut ck_rel_w = 0u32;
                for t in tiles {
                    let hdr_flags = u32::from_le_bytes(t.aux_bytes[128..132].try_into().unwrap());
                    let lane_mask = u32::from_le_bytes(t.aux_bytes[132..136].try_into().unwrap());
                    debug_assert!(ck_rel_w < 0x8000_0000);
                    let word0 = ck_rel_w | (hdr_flags & 0x8000_0000);
                    pdata.extend_from_slice(&word0.to_le_bytes());
                    pdata.extend_from_slice(&lane_mask.to_le_bytes());
                    let pw = ((t.aux_bytes.len() - 136) / 4) as u32;
                    ck_rel_w = ck_rel_w
                        .checked_add(pw)
                        .expect("subfmt 30 patch pool word offset overflow");
                }
                // Section C: contiguous active-lane `u32` patch pool (`primary_words + overflow_words`).
                for t in tiles {
                    pdata.extend_from_slice(&t.aux_bytes[136..]);
                }
                while pdata.len() < scale_offset {
                    pdata.push(0u8);
                }
            } else if is_var_aux_sub31 {
                let sec_b1_bytes = ((tcount + 2) & !1) * 4;
                let sec_b2_bytes = (sub31_total_rb_u16 * 2 + 7) & !7;
                // Section B1 (`((tcount + 2) & !1) * 4 B`): `u32 rb_tile_u16_offs[tcount + 1]` (`0u32`-padded to even words).
                let mut rb_u16_cur = 0u32;
                for t in tiles {
                    pdata.extend_from_slice(&rb_u16_cur.to_le_bytes());
                    let tile_rb = u16::from_le_bytes([t.aux_bytes[4], t.aux_bytes[5]]) as u32;
                    rb_u16_cur = rb_u16_cur
                        .checked_add(tile_rb)
                        .expect("subfmt 31 rb_tile_u16_offs overflow");
                }
                debug_assert_eq!(rb_u16_cur as usize, sub31_total_rb_u16);
                pdata.extend_from_slice(&rb_u16_cur.to_le_bytes());
                if ((tcount + 1) & 1) != 0 {
                    pdata.extend_from_slice(&0u32.to_le_bytes());
                }
                debug_assert_eq!(pdata.len(), aux_offset + sec_b1_bytes);

                // Section B2 (`((total_rb_u16 * 2 + 7) & !7) B`): contiguous `u16` `rB` halfwords.
                for t in tiles {
                    let rb_bytes =
                        (u16::from_le_bytes([t.aux_bytes[4], t.aux_bytes[5]]) as usize) * 2;
                    pdata.extend_from_slice(&t.aux_bytes[8..8 + rb_bytes]);
                }
                let sec_b3_target = aux_offset + sec_b1_bytes + sec_b2_bytes;
                while pdata.len() < sec_b3_target {
                    pdata.push(0u8);
                }
                debug_assert_eq!(pdata.len(), sec_b3_target);

                // Section B3 (`tcount * 8 B`): contiguous `(ck_rel_w, lane_mask32)` `u32` pairs.
                let mut ck_rel_w = 0u32;
                for t in tiles {
                    let lane_mask = u32::from_le_bytes(t.aux_bytes[0..4].try_into().unwrap());
                    let pw = u16::from_le_bytes([t.aux_bytes[6], t.aux_bytes[7]]) as u32;
                    pdata.extend_from_slice(&ck_rel_w.to_le_bytes());
                    pdata.extend_from_slice(&lane_mask.to_le_bytes());
                    ck_rel_w = ck_rel_w
                        .checked_add(pw)
                        .expect("subfmt 31 patch pool word offset overflow");
                }

                // Section B4 (`8 B`-padded up to `scale_offset`): non-duplicating `u32` patch pool.
                for t in tiles {
                    let rb_bytes =
                        (u16::from_le_bytes([t.aux_bytes[4], t.aux_bytes[5]]) as usize) * 2;
                    pdata.extend_from_slice(&t.aux_bytes[8 + rb_bytes..]);
                }
                while pdata.len() < scale_offset {
                    pdata.push(0u8);
                }
            } else {
                for t in tiles {
                    pdata.extend_from_slice(&t.aux_bytes);
                }
            }
            debug_assert_eq!(pdata.len(), scale_offset);
            for t in tiles {
                pdata.extend_from_slice(&t.scale_bytes);
            }
            if indexed {
                debug_assert_eq!(pdata.len(), idx_offset);
                for &tid in tids {
                    pdata.extend_from_slice(&tid.to_le_bytes());
                }
            }
            let mut pflags = PLANE_FLAG_SWIZZLED_EV_OD;
            if key.h64 {
                pflags |= PLANE_FLAG_H64;
            }
            if indexed {
                pflags |= PLANE_FLAG_INDEXED_BLOCKS;
            }
            planes.push(PlaneBuild {
                tier_id: key.tier,
                plane_flags: pflags,
                elem_dtype: key.elem_dtype,
                encoding: key.encoding,
                elem_count: (tcount * 1024) as u32,
                data: pdata,
            });
        }

        if emit_csr_plane {
            if let Some(cdt) = csr_elem_dtype {
                let rec_bytes = csr_patch_record_bytes(cdt as u8);
                for (is_h64_csr, list) in [(false, &all_nat_csr), (true, &all_h64_csr)] {
                    if list.is_empty() {
                        continue;
                    }
                    let mut cdata = Vec::with_capacity(list.len() * rec_bytes);
                    for &(e_idx, val_f64) in list {
                        cdata.extend_from_slice(&e_idx.to_le_bytes());
                        if cdt == DtypeCode::F64 {
                            let bits = if val_f64 == 0.0 && val_f64.is_sign_negative() {
                                0x8000_0000_0000_0000u64
                            } else {
                                val_f64.to_bits()
                            };
                            cdata.extend_from_slice(&bits.to_le_bytes());
                        } else if cdt == DtypeCode::BF16 {
                            let val_f32 = val_f64 as f32;
                            let bf = if val_f32 == 0.0 && val_f32.is_sign_negative() {
                                0x8000u16
                            } else {
                                (val_f32.to_bits() >> 16) as u16
                            };
                            cdata.extend_from_slice(&bf.to_le_bytes());
                            cdata.extend_from_slice(&0u16.to_le_bytes());
                        } else {
                            let val_f32 = val_f64 as f32;
                            let bits = if val_f32 == 0.0 && val_f32.is_sign_negative() {
                                0x8000_0000u32
                            } else {
                                val_f32.to_bits()
                            };
                            cdata.extend_from_slice(&bits.to_le_bytes());
                        }
                    }
                    let pf = PLANE_FLAG_CSR_PATCH | if is_h64_csr { PLANE_FLAG_H64 } else { 0 };
                    let csr_tier = match cdt {
                        DtypeCode::BF16 => 5,
                        DtypeCode::F64 => 7,
                        _ => 6,
                    };
                    tier_mask |= 1 << csr_tier;
                    planes.push(PlaneBuild {
                        tier_id: csr_tier,
                        plane_flags: pf,
                        elem_dtype: cdt as u8,
                        encoding: ENC_BLOCK_CSR_PATCH,
                        elem_count: list.len() as u32,
                        data: cdata,
                    });
                }
            }
        }

        let mut desc_flags = spec.companion_flags | DESC_FLAG_EV_OD_SINGLEBUF;
        if spec.bitwise_strict {
            desc_flags |= DESC_FLAG_STRICT;
        }
        if spec.tied_embed_lm_head {
            desc_flags |= DESC_FLAG_TIED_EMBED_LM_HEAD;
        }
        if (spec.post_scale_s_down - 1.0).abs() > 0.0 {
            desc_flags |= DESC_FLAG_HAS_POST_SCALE_S_DOWN;
        }
        if RuntimeIntPrecisionTier::select(dtype as u8, spec.activation_dtype).uses_bfp24() {
            desc_flags |= DESC_FLAG_USE_24_XLO;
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

        if any_h64 {
            planes.push(PlaneBuild {
                tier_id: PLANE_TIER_SIGN_MASK,
                plane_flags: PLANE_FLAG_SIDEBAND,
                elem_dtype: DtypeCode::U32 as u8,
                encoding: ENC_SIGN_MASK,
                elem_count: blks_per_row as u32,
                data: spec.sign_seed_u64.to_le_bytes().to_vec(),
            });
            if spec.sign_seed_u64 != 0 {
                desc_flags |= DESC_FLAG_HAS_SIGN_MASK;
            }
        }
        let need_wsum = (spec.companion_flags & DESC_FLAG_HAS_QZEROS) != 0
            && !allow_companion_preswizzle;
        let wsum_bytes = block_w_sums.len() * 4;
        if need_wsum && wsum_bytes < native_bytes {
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

        let is_uniform_single = tile_buckets.len() == 1
            && tile_buckets[0].1.len() == total_tiles
            && (tier_mask & 1) == 0
            && all_nat_csr.is_empty()
            && all_h64_csr.is_empty();
        let tag_fmt = if planes.is_empty() {
            0x0000
        } else if is_uniform_single {
            (tile_buckets[0].0.tier as u16) << 4
        } else {
            0x0002
        };

        let payload = assemble_v3_payload(64, tag_fmt, planes);
        (
            payload,
            stats,
            tier_mask,
            desc_flags,
            any_h64,
            any_nat,
            primary_variant,
        )
    };

    let extract_dyadic_strips = |slots_ref: &[SelectedTileSlot]|
     -> Option<(Vec<Lsi4OutlierTileEntry>, Vec<Lsi4DyadicOutlierStrip32>, bool)> {
        if dtype == DtypeCode::F64 {
            return Some((Vec::new(), Vec::new(), false));
        }
        let mut odir: Vec<Lsi4OutlierTileEntry> = Vec::new();
        let mut ostrips: Vec<Lsi4DyadicOutlierStrip32> = Vec::new();
        let mut any_non_zero_val_outlier = false;
        let max_outlier_tiles = total_tiles;
        for slot in slots_ref {
            let Some(ref tenc) = slot.chosen else {
                continue;
            };
            if !tenc.h64_csr.is_empty() {
                return None;
            }
            let emit_nz = !tenc.h64
                && !matches!(
                    tenc.subfmt,
                    TILE_SUBFMT_T5_MEMSAVER_SM8_SH4
                        | TILE_SUBFMT_BF16_SPLIT15_6P6
                        | TILE_SUBFMT_BF16_TAPERED10
                        | TILE_SUBFMT_BF16_TAPERED9
                        | TILE_SUBFMT_BF16_SH2_SPLIT
                        | TILE_SUBFMT_BF16_INT_PEEL
                );
            if tenc.nat_csr.is_empty() && (!emit_nz || slot.neg_zeros.is_empty()) {
                continue;
            }
            let mut lanes: Vec<u32> = Vec::new();
            if emit_nz {
                if let Some(nzp) = nz_pat {
                    for &nz_idx in &slot.neg_zeros {
                        let r_in_t = ((nz_idx as usize) / k_cols.max(1)) % 16;
                        let c_in_t = ((nz_idx as usize) % k_cols.max(1)) % 64;
                        if !encode_dyadic_outlier_lanes_for_elem(
                            dtype,
                            r_in_t,
                            c_in_t,
                            nzp,
                            &mut lanes,
                        ) {
                            return None;
                        }
                    }
                }
            }
            for &(e_idx, _vf) in &tenc.nat_csr {
                any_non_zero_val_outlier = true;
                let r_in_t = ((e_idx as usize) / k_cols.max(1)) % 16;
                let c_in_t = ((e_idx as usize) % k_cols.max(1)) % 64;
                let raw = read_raw_elem_u64(dtype, work_buf, e_idx as usize);
                if !encode_dyadic_outlier_lanes_for_elem(dtype, r_in_t, c_in_t, raw, &mut lanes) {
                    return None;
                }
            }
            if !lanes.is_empty() {
                if any_non_zero_val_outlier && odir.len() + 1 > max_outlier_tiles {
                    return None;
                }
                let strip_idx = ostrips.len() as u16;
                let mut strip = Lsi4DyadicOutlierStrip32::default();
                for (li, &w) in lanes.iter().enumerate() {
                    strip.lanes[li] = w;
                }
                ostrips.push(strip);
                odir.push(Lsi4OutlierTileEntry {
                    tile_linear_idx_u32: slot.tile_id,
                    strip_idx_u16: strip_idx,
                    lane_count_u16: lanes.len() as u16,
                });
            }
        }
        Some((odir, ostrips, any_non_zero_val_outlier))
    };

    let extract_flat_dyadic_outliers =
        |slots_ref: &[SelectedTileSlot]| -> Option<(Vec<u32>, Vec<u32>, bool)> {
            if dtype == DtypeCode::F64 {
                return Some((Vec::new(), Vec::new(), false));
            }
            let mut offs = vec![0u32; total_tiles + 1];
            let mut words: Vec<u32> = Vec::new();
            let mut any_non_zero_val_outlier = false;
            for slot in slots_ref {
                offs[slot.tile_id as usize] = words.len() as u32;
                let Some(ref tenc) = slot.chosen else {
                    continue;
                };
                if !tenc.h64_csr.is_empty() {
                    return None;
                }
                let emit_nz = !tenc.h64
                && !matches!(
                    tenc.subfmt,
                    TILE_SUBFMT_T5_MEMSAVER_SM8_SH4
                        | TILE_SUBFMT_BF16_SPLIT15_6P6
                        | TILE_SUBFMT_BF16_TAPERED10
                        | TILE_SUBFMT_BF16_TAPERED9
                        | TILE_SUBFMT_BF16_SH2_SPLIT
                        | TILE_SUBFMT_BF16_INT_PEEL
                );
                if emit_nz {
                    if let Some(nzp) = nz_pat {
                        for &nz_idx in &slot.neg_zeros {
                            let r_in_t = ((nz_idx as usize) / k_cols.max(1)) % 16;
                            let c_in_t = ((nz_idx as usize) % k_cols.max(1)) % 64;
                            if !encode_dyadic_outlier_lanes_for_elem_capped(
                                dtype,
                                r_in_t,
                                c_in_t,
                                nzp,
                                &mut words,
                                usize::MAX,
                            ) {
                                return None;
                            }
                        }
                    }
                }
                for &(e_idx, _vf) in &tenc.nat_csr {
                    any_non_zero_val_outlier = true;
                    let r_in_t = ((e_idx as usize) / k_cols.max(1)) % 16;
                    let c_in_t = ((e_idx as usize) % k_cols.max(1)) % 64;
                    let raw = read_raw_elem_u64(dtype, work_buf, e_idx as usize);
                    if !encode_dyadic_outlier_lanes_for_elem_capped(
                        dtype,
                        r_in_t,
                        c_in_t,
                        raw,
                        &mut words,
                        usize::MAX,
                    ) {
                        return None;
                    }
                }
            }
            offs[total_tiles] = words.len() as u32;
            Some((offs, words, any_non_zero_val_outlier))
        };

    let subfmt_mc_fam_bit = |subfmt: u8, va_slices: u8| -> u32 {
        match subfmt {
            1 | 2 | 3 | 4 | 6 => 1u32 << 0,
            5 | 7 | 8 | 9 | 11 | 31 => 1u32 << 1,
            10 | 12 | 14 | 20 => 1u32 << 2,
            13 | 15 | 17 => 1u32 << 3,
            16 if va_slices == 14 => 1u32 << 4,
            18 | 24 => 1u32 << 4,
            16 | 19 | 21 | 22 | 23 | 25 | 26 | 27 | 28 | 29 | 30 => 1u32 << 5,
            _ => 0,
        }
    };
    let is_direct_float_subfmt = |subfmt: u8| -> bool {
        matches!(
            subfmt,
            TILE_SUBFMT_T5_HYBRID_12B_IU8_SP4
                | TILE_SUBFMT_T5_HYBRID_12B_IU8_DN4
                | TILE_SUBFMT_T5_HYBRID_16B_IU8_SP8
                | TILE_SUBFMT_T5_DIRECT_8OCT_IU8_IU4_SP4
                | TILE_SUBFMT_T5_DUAL_16B_IU8
                | TILE_SUBFMT_T6_SPLIT3_24B_IU8
                | TILE_SUBFMT_T6_SPLIT4_28B_IU8_IU4
                | TILE_SUBFMT_T6_SPLIT4_32B_IU8
        )
    };

    // Compute exact serialized byte length, `PLANE_ID_GPU_EXEC_META` upper-bound byte reserve,
    // and Matrix-Core kernel-family distribution in `O(total_tiles)` without copying plane bytes.
    let exact_serialized_info = |slots_ref: &[SelectedTileSlot], emit_csr_plane: bool|
     -> (usize, usize, usize, bool, usize, u32, usize, usize, bool, bool) {
        let mut bucket_counts: Vec<(TileBucketKey, usize, usize, usize, usize)> =
            Vec::with_capacity(8);
        let mut all_nat_csr_len = 0usize;
        let mut all_h64_csr_len = 0usize;
        let mut any_h64 = false;
        let mut any_t0 = false;
        let mut outlier_tile_count = 0usize;
        let mut any_val_outlier = false;
        let mut any_promoted = false;
        let mut fam_mask = 0u32;
        let mut dyadic_tiles = 0usize;
        let mut direct_float_tiles = 0usize;

        for slot in slots_ref {
            let Some(ref tenc) = slot.chosen else {
                any_t0 = true;
                continue;
            };
            let raw_tbytes = tenc.va_bytes.len() + tenc.aux_bytes.len() + tenc.scale_bytes.len();
            if raw_tbytes > native_tile_bytes {
                any_promoted = true;
            }
            let fbit = subfmt_mc_fam_bit(tenc.subfmt, tenc.va_slices);
            fam_mask |= fbit;
            if matches!(
                tenc.subfmt,
                TILE_SUBFMT_T5_MEMSAVER_SM8_SH4
                    | TILE_SUBFMT_BF16_SPLIT15_6P6
                    | TILE_SUBFMT_BF16_TAPERED10
                    | TILE_SUBFMT_BF16_TAPERED9
                    | TILE_SUBFMT_BF16_SH2_SPLIT
                    | TILE_SUBFMT_BF16_INT_PEEL
                    | TILE_SUBFMT_T5_DYADIC_EXPDELTA_IU8
            ) {
                dyadic_tiles += 1;
            } else if !tenc.h64 && is_direct_float_subfmt(tenc.subfmt) {
                direct_float_tiles += 1;
            }
            let emit_nz = !tenc.h64
                && !matches!(
                    tenc.subfmt,
                    TILE_SUBFMT_T5_MEMSAVER_SM8_SH4
                        | TILE_SUBFMT_BF16_SPLIT15_6P6
                        | TILE_SUBFMT_BF16_TAPERED10
                        | TILE_SUBFMT_BF16_TAPERED9
                        | TILE_SUBFMT_BF16_SH2_SPLIT
                        | TILE_SUBFMT_BF16_INT_PEEL
                );
            if tenc.h64 {
                any_h64 = true;
            } else if emit_nz {
                all_nat_csr_len += slot.neg_zeros.len();
            }
            if !tenc.nat_csr.is_empty() {
                any_val_outlier = true;
            }
            if !tenc.nat_csr.is_empty() || (emit_nz && !slot.neg_zeros.is_empty()) {
                outlier_tile_count += 1;
            }
            all_nat_csr_len += tenc.nat_csr.len();
            all_h64_csr_len += tenc.h64_csr.len();

            let key = TileBucketKey {
                tier: tenc.tier as u8,
                encoding: tenc.encoding,
                elem_dtype: tenc.elem_dtype as u8,
                subfmt: tenc.subfmt,
                scale_fmt: tenc.scale_fmt,
                va_slices: tenc.va_slices,
                aux_stride_64: tenc.aux_stride_64,
                h64: tenc.h64,
            };
            let var_aux_b = if tenc.subfmt == TILE_SUBFMT_BF16_SH2_SPLIT {
                tenc.aux_bytes.len()
            } else {
                0usize
            };
            let (s31_rb, s31_pw) = if tenc.subfmt == TILE_SUBFMT_BF16_INT_PEEL {
                (
                    u16::from_le_bytes([tenc.aux_bytes[4], tenc.aux_bytes[5]]) as usize,
                    u16::from_le_bytes([tenc.aux_bytes[6], tenc.aux_bytes[7]]) as usize,
                )
            } else {
                (0usize, 0usize)
            };
            if let Some(b) = bucket_counts.iter_mut().find(|x| x.0 == key) {
                b.1 += 1;
                b.2 += var_aux_b;
                b.3 += s31_rb;
                b.4 += s31_pw;
            } else {
                bucket_counts.push((key, 1, var_aux_b, s31_rb, s31_pw));
            }
        }

        let mut plane_specs: Vec<(bool, usize)> = Vec::with_capacity(bucket_counts.len() + 5);
        for &(key, tcount, var_aux_sum, s31_rb_sum, s31_pw_sum) in &bucket_counts {
            let indexed = tcount < total_tiles;
            let va_len = tcount * (key.va_slices as usize) * 256;
            let aux_len = if key.subfmt == TILE_SUBFMT_BF16_SH2_SPLIT {
                (var_aux_sum + 7) & !7
            } else if key.subfmt == TILE_SUBFMT_BF16_INT_PEEL {
                sub31_bucket_aux_len(tcount, s31_rb_sum, s31_pw_sum)
            } else {
                tcount * (key.aux_stride_64 as usize) * 64
            };
            let scale_len = tcount * tile_scale_stride_bytes(key.scale_fmt);
            let total_plane_len =
                256 + va_len + aux_len + scale_len + if indexed { tcount * 4 } else { 0 };
            plane_specs.push((true, total_plane_len));
        }

        if emit_csr_plane {
            if let Some(cdt) = csr_elem_dtype {
                let rec_bytes = csr_patch_record_bytes(cdt as u8);
                if all_nat_csr_len > 0 {
                    plane_specs.push((false, all_nat_csr_len * rec_bytes));
                }
                if all_h64_csr_len > 0 {
                    plane_specs.push((false, all_h64_csr_len * rec_bytes));
                }
            }
        }

        if let Some(ref sc) = spec.optional_scales_bytes {
            plane_specs.push((false, sc.len()));
        }
        if any_h64 {
            plane_specs.push((false, 8));
        }
        let need_wsum = (spec.companion_flags & DESC_FLAG_HAS_QZEROS) != 0
            && !allow_companion_preswizzle;
        let wsum_bytes = num_blocks * 4;
        if need_wsum && wsum_bytes < native_bytes {
            plane_specs.push((false, wsum_bytes));
        }

        let plane_count = plane_specs.len();
        let dir_bytes = size_of::<V3PayloadHeader>() + plane_count * size_of::<V3PlaneEntry>();
        let mut total_size = dir_bytes + pad8(dir_bytes);
        for (align256, plen) in plane_specs {
            if align256 {
                total_size += pad256(total_size);
            }
            total_size += plen + pad8(plen);
        }

        let uses_prelim1_flat = (total_tiles >= 64 && dtype != DtypeCode::F64)
            || bucket_counts.iter().any(|&(k, _, _, _, _)| {
                matches!(
                    k.subfmt,
                    TILE_SUBFMT_PRELIM1_BF16_11B
                        | TILE_SUBFMT_BF16_SPLIT8_6P5
                        | TILE_SUBFMT_PRELIM1_FP16_14B
                        | TILE_SUBFMT_PRELIM1_FP32_27B
                        | TILE_SUBFMT_PRELIM1_FP8_7B
                )
            });
        let meta_overhead_est = if dtype == DtypeCode::F64 {
            0usize
        } else {
            let dir_shift = if plane_count + 1 >= 15 { 256usize } else { 0usize };
            let first_hdr_uniform = bucket_counts.len() == 1 && !any_t0;
            let tile_dir_bytes = if first_hdr_uniform {
                0usize
            } else {
                total_tiles * 8
            };
            let outlier_bytes = if uses_prelim1_flat {
                let word_mult = if dtype == DtypeCode::F32 { 8 } else { 4 };
                if any_val_outlier || all_nat_csr_len > 0 {
                    32 + (total_tiles + 1) * 4 + all_nat_csr_len * word_mult
                } else {
                    0
                }
            } else if outlier_tile_count > 0 {
                128 + outlier_tile_count * 136
            } else {
                0
            };
            let qz_bytes = spec
                .optional_qzeros_bytes
                .as_ref()
                .map_or(0, |q| q.len() * 2 + 16);
            let sign_bytes = if any_h64 { 16 } else { 0 };
            256 + dir_shift
                + 256
                + bucket_counts.len() * 32
                + tile_dir_bytes
                + outlier_bytes
                + qz_bytes
                + sign_bytes
        };

        let is_uniform_single = bucket_counts.len() == 1
            && bucket_counts[0].1 == total_tiles
            && !any_t0
            && all_nat_csr_len == 0
            && all_h64_csr_len == 0;
        (
            total_size,
            meta_overhead_est,
            bucket_counts.len(),
            is_uniform_single,
            all_nat_csr_len + all_h64_csr_len,
            fam_mask,
            dyadic_tiles,
            direct_float_tiles,
            any_val_outlier,
            any_promoted,
        )
    };

    let emit_legacy_f64_csr = dtype == DtypeCode::F64;
    let (
        mut cur_payload_len,
        mut cur_meta_est,
        init_num_buckets,
        init_uniform_single,
        init_csr_recs,
        mut cur_fam_mask,
        mut cur_dyadic_tiles,
        mut cur_direct_float_tiles,
        mut cur_has_vo,
        mut cur_any_promo,
    ) = exact_serialized_info(&slots, emit_legacy_f64_csr);
    let mut cur_num_buckets = init_num_buckets;

    let demote_budget = companion_preswizzle_cap;
    let meta_cap = companion_preswizzle_cap;
    let need_meta_fit = |has_vo: bool, any_promo: bool| -> bool {
        dtype != DtypeCode::F64
            && (has_vo
                || any_promo
                || total_tiles >= 64
                || spec.optional_qzeros_bytes.is_some())
    };
    let effective_len = |psz: usize, msz: usize, has_vo: bool, any_promo: bool| -> usize {
        if need_meta_fit(has_vo, any_promo) {
            psz.saturating_add(msz)
        } else {
            psz
        }
    };
    let slot_tile_plus_meta_cost = |s: &SelectedTileSlot, t: &EncodedWave32Tile| -> usize {
        let base = t.va_bytes.len() + t.aux_bytes.len() + t.scale_bytes.len();
        let extra = if dtype == DtypeCode::F64 {
            t.nat_csr.len() * csr_stride
        } else {
            let emit_nz = !t.h64
                && !matches!(
                    t.subfmt,
                    TILE_SUBFMT_T5_MEMSAVER_SM8_SH4
                        | TILE_SUBFMT_BF16_SPLIT15_6P6
                        | TILE_SUBFMT_BF16_TAPERED10
                        | TILE_SUBFMT_BF16_TAPERED9
                        | TILE_SUBFMT_BF16_SH2_SPLIT
                        | TILE_SUBFMT_BF16_INT_PEEL
                );
            if !t.nat_csr.is_empty() || (emit_nz && !s.neg_zeros.is_empty()) {
                136
            } else {
                0
            }
        };
        base + extra
    };

    if allow_companion_preswizzle
        && effective_len(cur_payload_len, cur_meta_est, cur_has_vo, cur_any_promo) >= native_bytes
        && (cur_num_buckets > 1 || slots.iter().any(|s| s.chosen.is_none()))
    {
        let uni_ok = match dtype {
            DtypeCode::I8 => spec.disabled_dtypes.allows_int8(),
            DtypeCode::Nvfp4 => spec.disabled_dtypes.allows_fp4(),
            DtypeCode::U4 | DtypeCode::I4 => spec.disabled_dtypes.allows_dense_int4(),
            _ => false,
        };
        if uni_ok {
            for slot in slots.iter_mut() {
                let tile_m = slot.tile_m;
                let col_blk = slot.col_blk;
                let mut row_w_sums = [0.0f32; 16];
                let uni_tile = match dtype {
                    DtypeCode::I8 => {
                        let mut bytes_64 = [[0u8; 64]; 16];
                        for r in 0..16 {
                            let row = tile_m * 16 + r;
                            let valid_k = if row < m_rows {
                                k_cols.saturating_sub(col_blk * 64).min(64)
                            } else {
                                0
                            };
                            let base = row * k_cols + col_blk * 64;
                            let mut ws = 0.0f64;
                            for j in 0..valid_k {
                                let b = (read_raw_elem_u64(dtype, work_buf, base + j) & 0xFF) as u8;
                                bytes_64[r][j] = b;
                                ws += (b as i8) as f64;
                            }
                            row_w_sums[r] = ws as f32;
                        }
                        EncodedWave32Tile {
                            tier: TopsTierV3::T4H64DualInt4Or8Bit,
                            encoding: ENC_SWIZZLED_INT8,
                            elem_dtype: DtypeCode::I8,
                            subfmt: TILE_SUBFMT_T4_WMMA_IU8_DENSE,
                            scale_fmt: TILE_SCALE_NONE,
                            va_slices: 4,
                            aux_stride_64: 0,
                            h64: false,
                            va_bytes: pack_va_wmma_iu8_dense_tile(&bytes_64),
                            aux_bytes: Vec::new(),
                            scale_bytes: Vec::new(),
                            nat_csr: Vec::new(),
                            h64_csr: Vec::new(),
                            row_w_sums,
                        }
                    }
                    DtypeCode::Nvfp4 => {
                        let mut nibs_64 = [[0u8; 64]; 16];
                        for r in 0..16 {
                            let row = tile_m * 16 + r;
                            let valid_k = if row < m_rows {
                                k_cols.saturating_sub(col_blk * 64).min(64)
                            } else {
                                0
                            };
                            let base = row * k_cols + col_blk * 64;
                            let mut ws = 0.0f64;
                            for j in 0..valid_k {
                                let n = (read_raw_elem_u64(dtype, work_buf, base + j) & 0xF) as u8;
                                nibs_64[r][j] = n;
                                ws += e2m1_nib_to_f32(n) as f64;
                            }
                            row_w_sums[r] = ws as f32;
                        }
                        EncodedWave32Tile {
                            tier: TopsTierV3::T2H64Slice1OrFp4,
                            encoding: ENC_DIRECT_NVFP4,
                            elem_dtype: DtypeCode::Nvfp4,
                            subfmt: TILE_SUBFMT_T2_NVFP4_WMMA_IU8,
                            scale_fmt: TILE_SCALE_NONE,
                            va_slices: 2,
                            aux_stride_64: 0,
                            h64: false,
                            va_bytes: pack_va_nvfp4_wmma_iu8_tile(&nibs_64),
                            aux_bytes: Vec::new(),
                            scale_bytes: Vec::new(),
                            nat_csr: Vec::new(),
                            h64_csr: Vec::new(),
                            row_w_sums,
                        }
                    }
                    DtypeCode::U4 | DtypeCode::I4 => {
                        let fill_n = if dtype == DtypeCode::U4 { 0x8u8 } else { 0u8 };
                        let mut nibs_64 = [[fill_n; 64]; 16];
                        for r in 0..16 {
                            let row = tile_m * 16 + r;
                            let valid_k = if row < m_rows {
                                k_cols.saturating_sub(col_blk * 64).min(64)
                            } else {
                                0
                            };
                            let base = row * k_cols + col_blk * 64;
                            let mut ws = 0.0f64;
                            for j in 0..valid_k {
                                let raw_e = read_raw_elem_u64(dtype, work_buf, base + j);
                                let vf = raw_elem_to_f64(dtype, raw_e);
                                let v = vf as i32;
                                let q_i4 = if dtype == DtypeCode::U4 {
                                    (v - 8) as i8
                                } else {
                                    v as i8
                                };
                                nibs_64[r][j] = (q_i4 as u8) & 0xF;
                                ws += vf;
                            }
                            row_w_sums[r] = ws as f32;
                        }
                        EncodedWave32Tile {
                            tier: TopsTierV3::T2H64Slice1OrFp4,
                            encoding: ENC_MULTI_SLICE_INT4,
                            elem_dtype: DtypeCode::I4,
                            subfmt: TILE_SUBFMT_T2_WMMA_IU4_DENSE,
                            scale_fmt: TILE_SCALE_NONE,
                            va_slices: 2,
                            aux_stride_64: 0,
                            h64: false,
                            va_bytes: pack_va_wmma_iu4_dense_tile(&nibs_64),
                            aux_bytes: Vec::new(),
                            scale_bytes: Vec::new(),
                            nat_csr: Vec::new(),
                            h64_csr: Vec::new(),
                            row_w_sums,
                        }
                    }
                    _ => unreachable!(),
                };
                slot.chosen = Some(uni_tile);
                slot.demote_alt = None;
            }
            let info_u = exact_serialized_info(&slots, emit_legacy_f64_csr);
            cur_payload_len = info_u.0;
            cur_meta_est = info_u.1;
            cur_num_buckets = info_u.2;
            cur_fam_mask = info_u.5;
            cur_dyadic_tiles = info_u.6;
            cur_direct_float_tiles = info_u.7;
            cur_has_vo = info_u.8;
            cur_any_promo = info_u.9;
        }
    }

    if effective_len(cur_payload_len, cur_meta_est, cur_has_vo, cur_any_promo) >= demote_budget {
        let mut demotable: Vec<(usize, usize, bool)> = slots
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| {
                let t_cur = s.chosen.as_ref()?;
                let t_alt = s.demote_alt.as_ref()?;
                let cur = slot_tile_plus_meta_cost(s, t_cur);
                let alt = slot_tile_plus_meta_cost(s, t_alt);
                if alt < cur {
                    let adds_csr = t_cur.nat_csr.is_empty() && !t_alt.nat_csr.is_empty();
                    Some((idx, cur - alt, adds_csr))
                } else {
                    None
                }
            })
            .collect();
        demotable.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| b.1.cmp(&a.1)));

        if demotable.is_empty() {
            if cur_payload_len >= companion_preswizzle_cap {
                return Ok(make_full_passthrough());
            }
        } else {
            let max_possible_savings: usize =
                demotable.iter().map(|&(_, saving, _)| saving).sum();
            let max_bucket_collapse_savings = if init_num_buckets > 1 {
                total_tiles * 12 + init_num_buckets * 560
            } else {
                0
            };
            let max_csr_plane_savings = if emit_legacy_f64_csr && init_csr_recs > 0 {
                init_csr_recs * csr_stride + 64
            } else {
                0
            };
            let max_total_reduction = max_possible_savings
                .saturating_add(max_bucket_collapse_savings)
                .saturating_add(max_csr_plane_savings);

            let cur_eff = effective_len(cur_payload_len, cur_meta_est, cur_has_vo, cur_any_promo);
            if cur_eff.saturating_sub(max_total_reduction) >= demote_budget {
                for &(idx, _, _) in &demotable {
                    if let Some(alt) = slots[idx].demote_alt.take() {
                        slots[idx].chosen = Some(alt);
                    }
                }
                let info = exact_serialized_info(&slots, emit_legacy_f64_csr);
                cur_payload_len = info.0;
                cur_meta_est = info.1;
                cur_num_buckets = info.2;
                cur_fam_mask = info.5;
                cur_dyadic_tiles = info.6;
                cur_direct_float_tiles = info.7;
                cur_has_vo = info.8;
                cur_any_promo = info.9;
            } else {
                let split_uniform_overhead = if init_uniform_single {
                    total_tiles * 12 + 560
                } else {
                    0
                };
                let needed_batch1 = cur_eff
                    .saturating_sub(demote_budget)
                    .saturating_add(1)
                    .saturating_add(split_uniform_overhead);
                let mut saved = 0usize;
                let mut cursor = 0usize;
                while cursor < demotable.len() && saved < needed_batch1 {
                    let (idx, saving, _) = demotable[cursor];
                    if let Some(alt) = slots[idx].demote_alt.take() {
                        slots[idx].chosen = Some(alt);
                    }
                    saved += saving;
                    cursor += 1;
                }
                let info1 = exact_serialized_info(&slots, emit_legacy_f64_csr);
                cur_payload_len = info1.0;
                cur_meta_est = info1.1;
                cur_num_buckets = info1.2;
                cur_fam_mask = info1.5;
                cur_dyadic_tiles = info1.6;
                cur_direct_float_tiles = info1.7;
                cur_has_vo = info1.8;
                cur_any_promo = info1.9;

                let cur_eff2 =
                    effective_len(cur_payload_len, cur_meta_est, cur_has_vo, cur_any_promo);
                if cur_eff2 >= demote_budget && cursor < demotable.len() {
                    let rem_needed = cur_eff2.saturating_sub(demote_budget) + 1;
                    let min_step = ((demotable.len() - cursor) / 2).max(1);
                    let mut batch2_saved = 0usize;
                    let mut batch2_cnt = 0usize;
                    while cursor < demotable.len()
                        && (batch2_saved < rem_needed || batch2_cnt < min_step)
                    {
                        let (idx, saving, _) = demotable[cursor];
                        if let Some(alt) = slots[idx].demote_alt.take() {
                            slots[idx].chosen = Some(alt);
                        }
                        batch2_saved += saving;
                        batch2_cnt += 1;
                        cursor += 1;
                    }
                    let info2 = exact_serialized_info(&slots, emit_legacy_f64_csr);
                    cur_payload_len = info2.0;
                    cur_meta_est = info2.1;
                    cur_num_buckets = info2.2;
                    cur_fam_mask = info2.5;
                    cur_dyadic_tiles = info2.6;
                    cur_direct_float_tiles = info2.7;
                    cur_has_vo = info2.8;
                    cur_any_promo = info2.9;
                }

                if effective_len(cur_payload_len, cur_meta_est, cur_has_vo, cur_any_promo)
                    >= demote_budget
                    && cursor < demotable.len()
                {
                    for &(idx, _, _) in &demotable[cursor..] {
                        if let Some(alt) = slots[idx].demote_alt.take() {
                            slots[idx].chosen = Some(alt);
                        }
                    }
                    let info3 = exact_serialized_info(&slots, emit_legacy_f64_csr);
                    cur_payload_len = info3.0;
                    cur_meta_est = info3.1;
                    cur_num_buckets = info3.2;
                    cur_fam_mask = info3.5;
                    cur_dyadic_tiles = info3.6;
                    cur_direct_float_tiles = info3.7;
                    cur_has_vo = info3.8;
                    cur_any_promo = info3.9;
                }
            }
        }
    }

    // Eliminate multi-family `direct` + `dyadic` kernel splits on non-Matrix-Core projections
    // when legacy `subfmt 21/16` tiles exist (never emitting `subfmt 21/16` on real Matrix-Core roles
    // or alongside `Preliminary #1` `subfmt 22..=25` planes).
    let any_prelim1_tiles = slots.iter().any(|s| {
        s.chosen.as_ref().is_some_and(|t| {
            matches!(
                t.subfmt,
                TILE_SUBFMT_PRELIM1_BF16_11B
                    | TILE_SUBFMT_BF16_SPLIT8_6P5
                    | TILE_SUBFMT_PRELIM1_FP16_14B
                    | TILE_SUBFMT_PRELIM1_FP32_27B
                    | TILE_SUBFMT_PRELIM1_FP8_7B
            )
        })
    });
    // Coalesce multi-family `direct_load` (`subfmt 9/10/11/12/13/15/17/20`) + `dyadic`/`prelim1`
    // splits into a single kernel family whenever `demote_alt` collapses `cur_fam_mask` to `1`
    // launch without exceeding `meta_cap` (and on `FP32` when saving the `2.5 us` extra launch
    // beats the `direct_load` byte delta).
    let any_h64_on_large_float = total_tiles >= 64
        && slots
            .iter()
            .any(|s| s.chosen.as_ref().is_some_and(|t| t.h64));
    if (cur_fam_mask.count_ones() > 1 || (any_h64_on_large_float && (cur_dyadic_tiles > 0 || any_prelim1_tiles)))
        && spec.num_experts <= 1
        && matches!(dtype, DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32)
        && (cur_direct_float_tiles > 0 || any_h64_on_large_float)
        && (cur_dyadic_tiles > 0 || any_prelim1_tiles)
    {
        let allow_new_vo = cur_has_vo
            || any_prelim1_tiles
            || (dtype == DtypeCode::F16 && total_tiles >= 64)
            || (total_tiles >= 64
                && effective_len(cur_payload_len, cur_meta_est, cur_has_vo, cur_any_promo) * 100
                    >= native_bytes * 99);
        let mut swappable_indices: Vec<usize> = Vec::with_capacity(cur_direct_float_tiles + 16);
        let mut all_have_dyadic_alt = true;
        for (idx, s) in slots.iter().enumerate() {
            if let Some(ref t) = s.chosen {
                if (!t.h64 && is_direct_float_subfmt(t.subfmt))
                    || (total_tiles >= 64 && t.h64)
                {
                    if let Some(ref alt) = s.demote_alt {
                        if !allow_new_vo && !alt.nat_csr.is_empty() {
                            all_have_dyadic_alt = false;
                            break;
                        }
                        swappable_indices.push(idx);
                    } else {
                        all_have_dyadic_alt = false;
                        break;
                    }
                }
            }
        }
        if all_have_dyadic_alt && !swappable_indices.is_empty() {
            let old_eff = effective_len(cur_payload_len, cur_meta_est, cur_has_vo, cur_any_promo);
            for &idx in &swappable_indices {
                let slot = &mut slots[idx];
                std::mem::swap(&mut slot.chosen, &mut slot.demote_alt);
            }
            let uinfo = exact_serialized_info(&slots, emit_legacy_f64_csr);
            let new_eff = effective_len(uinfo.0, uinfo.1, uinfo.8, uinfo.9);
            let saved_launches = cur_fam_mask
                .count_ones()
                .saturating_sub(uinfo.5.count_ones());
            let launch_worth_bytes = (saved_launches as usize) * 1300;
            let worth_coalescing = new_eff < meta_cap
                && saved_launches > 0
                && (dtype != DtypeCode::F32
                    || total_tiles >= 64 && new_eff <= old_eff.saturating_add(launch_worth_bytes));
            if worth_coalescing {
                cur_payload_len = uinfo.0;
                cur_num_buckets = uinfo.2;
                cur_fam_mask = uinfo.5;
            } else {
                for &idx in &swappable_indices {
                    let slot = &mut slots[idx];
                    std::mem::swap(&mut slot.chosen, &mut slot.demote_alt);
                }
            }
        }
    }

    // Coalesce minority `subfmt 27` (`8`-octave `1,424 B`) tiles into `subfmt 26` (`15`-octave `1,552 B`)
    // when a `Compact` `BF16` matrix contains both `26` and `27`, eliminating `tile_dir` indirection
    // (`8 B/tile`) and unlocking the uniform single-bucket `uvec2` burst-load `Plane-A`/`Plane-A+B` fast path.
    if use_bf16_split_mantissa && total_tiles >= 16 {
        let mut cnt_26 = 0usize;
        let mut cnt_27 = 0usize;
        let mut all_split_bf16 = true;
        for s in &slots {
            match s.chosen.as_ref() {
                Some(t) if t.subfmt == TILE_SUBFMT_BF16_SPLIT15_6P6 => {
                    cnt_26 += 1;
                }
                Some(t) if t.subfmt == TILE_SUBFMT_BF16_SPLIT8_6P5 && t.nat_csr.is_empty() => {
                    cnt_27 += 1;
                }
                _ => {
                    all_split_bf16 = false;
                    break;
                }
            }
        }
        if all_split_bf16 && cnt_26 > 0 && cnt_27 > 0 {
            let mut backup: Vec<(usize, EncodedWave32Tile)> = Vec::with_capacity(cnt_27);
            for (idx, s) in slots.iter_mut().enumerate() {
                if let Some(ref t) = s.chosen {
                    if t.subfmt == TILE_SUBFMT_BF16_SPLIT8_6P5 {
                        let mut sh_nib = [[0u8; 64]; 16];
                        let mut sm_hi4 = [[0u8; 64]; 16];
                        let mut m_lo4 = [[0u8; 64]; 16];
                        for g in 0..4usize {
                            let g_pair = g >> 1;
                            let sub = g & 1;
                            for half in 0..2usize {
                                for r in 0..16usize {
                                    let e_top = t.scale_bytes[r];
                                    let lane = (half << 4) | r;
                                    let base_j = g * 16 + half * 8;
                                    let noff = g_pair * 256 + lane * 8 + sub * 4;
                                    let coff = 512 + lane * 8 + g_pair * 4;
                                    let nw_sde = u32::from_le_bytes(t.va_bytes[noff..noff + 4].try_into().unwrap());
                                    let cw_mh = u32::from_le_bytes(t.va_bytes[coff..coff + 4].try_into().unwrap());
                                    let nw_lo = u32::from_le_bytes(t.aux_bytes[noff..noff + 4].try_into().unwrap());
                                    let b4w = u32::from_le_bytes(t.aux_bytes[512 + lane * 4..512 + lane * 4 + 4].try_into().unwrap());
                                    for jb in 0..8usize {
                                        let sde4 = ((nw_sde >> (jb * 4)) & 0xF) as u8;
                                        let sign = (sde4 >> 3) & 1;
                                        let de3 = sde4 & 7;
                                        let m_hi2_v = ((cw_mh >> (sub * 16 + jb * 2)) & 3) as u8;
                                        let m_lo4_v = ((nw_lo >> (jb * 4)) & 0xF) as u8;
                                        let m_b4_v = ((b4w >> (g * 8 + jb)) & 1) as u8;
                                        let mant7 = (m_hi2_v << 5) | (m_b4_v << 4) | m_lo4_v;
                                        let is_z = e_top == 0 || (sign == 0 && mant7 == 0 && de3 == 7);
                                        let j = base_j + jb;
                                        if is_z {
                                            sh_nib[r][j] = 0;
                                            sm_hi4[r][j] = 0;
                                            m_lo4[r][j] = 0;
                                        } else {
                                            sh_nib[r][j] = de3 + 1;
                                            let sm = (sign << 7) | mant7;
                                            sm_hi4[r][j] = (sm >> 4) & 0xF;
                                            m_lo4[r][j] = sm & 0xF;
                                        }
                                    }
                                }
                            }
                        }
                        let mut va_bytes = pack_va_dyadic_nibble_slices(&sh_nib);
                        va_bytes.extend_from_slice(&pack_va_dyadic_nibble_slices(&sm_hi4));
                        let aux_bytes = pack_va_dyadic_nibble_slices(&m_lo4);
                        let new_tile = EncodedWave32Tile {
                            tier: t.tier,
                            encoding: t.encoding,
                            elem_dtype: t.elem_dtype,
                            subfmt: TILE_SUBFMT_BF16_SPLIT15_6P6,
                            scale_fmt: t.scale_fmt,
                            va_slices: 4,
                            aux_stride_64: 8,
                            h64: false,
                            va_bytes,
                            aux_bytes,
                            scale_bytes: t.scale_bytes.clone(),
                            nat_csr: Vec::new(),
                            h64_csr: Vec::new(),
                            row_w_sums: t.row_w_sums,
                        };
                        let old_tile = s.chosen.replace(new_tile).unwrap();
                        backup.push((idx, old_tile));
                    }
                }
            }
            let uinfo = exact_serialized_info(&slots, emit_legacy_f64_csr);
            let new_eff = effective_len(uinfo.0, uinfo.1, uinfo.8, uinfo.9);
            if new_eff < meta_cap {
                cur_payload_len = uinfo.0;
            } else {
                for (idx, old_tile) in backup {
                    slots[idx].chosen = Some(old_tile);
                }
            }
        }
    }

    // Uniform `TILE_SUBFMT_BF16_INT_PEEL` (`subfmt 31`, Phase V.68, Lean Primary Theorem 15)
    // competition (`--compact` `BF16` `LinearWeight2D`, `0 OpTypeFloat`):
    // - Step A (`rB == 0` pure-integer cascade): ANY `0`-CSR, `0`-packed-float pure-integer
    //   swizzled cascade (`T0`, `subfmt 1, 2, 3, 4, 5, 6, 7, 9, 10` — natural or `H_64`, single-
    //   or multi-bucket) with `cur_eff < meta_cap` (and passing tensor roofline) wins directly (`0` `Plane-B`).
    // - Step B (`subfmt 31`): Otherwise, adopt uniform `subfmt 31` (`Plane-A = 1,040 B/tile = 8.125 bpw`,
    //   `clz`-octave `Plane-B`, `100%` `2^16` bit-exact).
    if use_bf16_int_peel && total_tiles >= 16 {
        let cur_info = exact_serialized_info(&slots, emit_legacy_f64_csr);
        let cur_eff = effective_len(cur_info.0, cur_info.1, cur_info.8, cur_info.9);
        let all_pure_int_zero_csr = cur_info.4 == 0
            && !cur_info.8
            && slots.iter().all(|s| match s.chosen.as_ref() {
                None => true,
                Some(t) => {
                    t.nat_csr.is_empty()
                        && t.h64_csr.is_empty()
                        && matches!(
                            t.subfmt,
                            TILE_SUBFMT_T1_SWMMAC_IU4_2OF4
                                | TILE_SUBFMT_T2_WMMA_IU4_DENSE
                                | TILE_SUBFMT_T2_SWMMAC_EVOD_DENSE
                                | TILE_SUBFMT_T3_SPARSE_FINE_IU4
                                | TILE_SUBFMT_T4_SWMMAC_IU8_2OF4
                                | TILE_SUBFMT_T4_DUAL_S4U4_SWMMAC
                                | TILE_SUBFMT_T4_WMMA_IU8_DENSE
                                | TILE_SUBFMT_T5_HYBRID_12B_IU8_SP4
                                | TILE_SUBFMT_T5_HYBRID_12B_IU8_DN4
                        )
                }
            });
        let pure_int_roofline_ok = if all_pure_int_zero_csr
            && cur_eff < meta_cap
            && cur_info.0 < companion_preswizzle_cap
            && total_tiles >= 64
            && spec.role.is_matrix_core_2d3d()
        {
            let mut st_tmp = TopsTierV3Stats::default();
            for s in &slots {
                match s.chosen.as_ref() {
                    None => st_tmp.record_block(TopsTierV3::T0Zero, 1024, 0, false),
                    Some(t) => st_tmp.record_block(t.tier, 1024, 0, t.h64),
                }
            }
            let any_h64_cur = slots.iter().any(|s| s.chosen.as_ref().is_some_and(|t| t.h64));
            estimate_tensor_swizzled_roofline_beats_native(
                dtype,
                native_bytes,
                cur_eff,
                total_tiles,
                k_cols,
                st_tmp.weighted_effective_tops().max(1.0),
                0,
                any_h64_cur,
                cur_info.5.count_ones(),
                cur_info.2,
                cur_info.5,
            )
        } else {
            cur_eff < meta_cap && cur_info.0 < companion_preswizzle_cap
        };
        let pure_int_cascade_won = all_pure_int_zero_csr && pure_int_roofline_ok;
        if !pure_int_cascade_won {
            let mut slots_31: Vec<SelectedTileSlot> = Vec::with_capacity(total_tiles);
            for tile_id in 0..total_tiles {
                let tile_m = tile_id / blks_per_row;
                let col_blk = tile_id % blks_per_row;
                let mut raw_16 = [[0u64; 64]; 16];
                for row_m in 0..16 {
                    let row = tile_m * 16 + row_m;
                    let valid_k = if row < m_rows {
                        k_cols.saturating_sub(col_blk * 64).min(64)
                    } else {
                        0
                    };
                    let base = row * k_cols + col_blk * 64;
                    for j in 0..valid_k {
                        raw_16[row_m][j] = read_raw_elem_u64(dtype, work_buf, base + j);
                    }
                }
                let t31 = encode_tile_bf16_int_peel(&raw_16);
                slots_31.push(SelectedTileSlot {
                    tile_id: tile_id as u32,
                    tile_m,
                    col_blk,
                    neg_zeros: Vec::new(),
                    chosen: Some(t31),
                    demote_alt: None,
                });
            }
            let info31 = exact_serialized_info(&slots_31, false);
            let eff31 = effective_len(info31.0, info31.1, info31.8, info31.9);
            if eff31 < meta_cap && info31.0 < companion_preswizzle_cap {
                slots = slots_31;
                cur_payload_len = info31.0;
                cur_num_buckets = info31.2;
                cur_fam_mask = info31.5;
            }
        }
    }

    // Uniform `TILE_SUBFMT_BF16_SH2_SPLIT` (`subfmt 30`) competition (legacy opt-in via `LSI4_BF16_SUBFMT30=1`):
    // adopt `subfmt 30` iff it is strictly smaller than the cascade winner (preserving smaller/faster
    // `T0`/`T1`/`subfmt 4`/`subfmt 9` synthetic/sparse matrices while winning `-9%` over `subfmt 26`
    // and `-31%` over native `BF16` on real LLM weight matrices with `0` `tile_dir` and `0` CSR).
    if use_bf16_sh2_split && total_tiles >= 16 {
        let cur_info = exact_serialized_info(&slots, emit_legacy_f64_csr);
        let cur_eff = effective_len(cur_info.0, cur_info.1, cur_info.8, cur_info.9);
        let has_bf16_packed_float = slots.iter().any(|s| {
            s.chosen.as_ref().is_some_and(|t| {
                matches!(
                    t.subfmt,
                    TILE_SUBFMT_T5_MEMSAVER_SM8_SH4
                        | TILE_SUBFMT_PRELIM1_BF16_11B
                        | TILE_SUBFMT_BF16_SPLIT15_6P6
                        | TILE_SUBFMT_BF16_SPLIT8_6P5
                        | TILE_SUBFMT_T5_DYADIC_EXPDELTA_IU8
                )
            })
        });
        // Uniform `subfmt 30` (`8`-octave optimal-anchor SWAR + `8 B/tile` `(word0, lane_mask32)`
        // `2`-slot inline patch) uses `~9.5` VALU ops/wt (`0` shuffles, `0` barriers) so it beats
        // `subfmt 26` across all `--compact` `BF16` `LinearWeight2D` matrices (`total_tiles >= 16`).
        let any_sub30 = slots.iter().any(|s| {
            s.chosen
                .as_ref()
                .is_some_and(|t| t.subfmt == TILE_SUBFMT_BF16_SH2_SPLIT)
        });
        if cur_eff >= meta_cap || any_sub30 || has_bf16_packed_float || cur_info.2 > 1 {
            let mut slots_30: Vec<SelectedTileSlot> = Vec::with_capacity(total_tiles);
            for tile_id in 0..total_tiles {
                let tile_m = tile_id / blks_per_row;
                let col_blk = tile_id % blks_per_row;
                let mut raw_16 = [[0u64; 64]; 16];
                for row_m in 0..16 {
                    let row = tile_m * 16 + row_m;
                    let valid_k = if row < m_rows {
                        k_cols.saturating_sub(col_blk * 64).min(64)
                    } else {
                        0
                    };
                    let base = row * k_cols + col_blk * 64;
                    for j in 0..valid_k {
                        raw_16[row_m][j] = read_raw_elem_u64(dtype, work_buf, base + j);
                    }
                }
                let t30 = encode_tile_bf16_sh2_split(&raw_16);
                slots_30.push(SelectedTileSlot {
                    tile_id: tile_id as u32,
                    tile_m,
                    col_blk,
                    neg_zeros: Vec::new(),
                    chosen: Some(t30),
                    demote_alt: None,
                });
            }
            let info30 = exact_serialized_info(&slots_30, false);
            let eff30 = effective_len(info30.0, info30.1, info30.8, info30.9);
            if (eff30 < cur_eff || any_sub30)
                && eff30 < meta_cap
                && info30.0 < companion_preswizzle_cap
            {
                slots = slots_30;
                cur_payload_len = info30.0;
            }
        }
    }

    if cur_payload_len >= companion_preswizzle_cap {
        return Ok(make_full_passthrough());
    }

    let uses_prelim1_flat = (total_tiles >= 64 && dtype != DtypeCode::F64)
        || slots.iter().any(|s| {
            s.chosen.as_ref().is_some_and(|t| {
                matches!(
                    t.subfmt,
                    TILE_SUBFMT_PRELIM1_BF16_11B
                        | TILE_SUBFMT_BF16_SPLIT8_6P5
                        | TILE_SUBFMT_PRELIM1_FP16_14B
                        | TILE_SUBFMT_PRELIM1_FP32_27B
                        | TILE_SUBFMT_PRELIM1_FP8_7B
                )
            })
        });
    let can_small_fp32_subnorm_csr = || -> bool {
        dtype == DtypeCode::F32
            && total_tiles < 64
            && spec.num_experts <= 1
            && csr_elem_dtype.is_some()
            && slots
                .iter()
                .all(|s| s.chosen.as_ref().is_none_or(|t| t.h64_csr.is_empty()))
    };
    let mut emit_small_csr_fallback = false;
    let (outlier_dir, outlier_strips, flat_tile_offs, flat_out_words, any_val_outlier) =
        if uses_prelim1_flat {
            match extract_flat_dyadic_outliers(&slots) {
                Some((foffs, fwords, has_vo)) => (Vec::new(), Vec::new(), foffs, fwords, has_vo),
                None => {
                    if !can_small_fp32_subnorm_csr() {
                        return Ok(make_full_passthrough());
                    }
                    emit_small_csr_fallback = true;
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new(), true)
                }
            }
        } else {
            match extract_dyadic_strips(&slots) {
                Some((odir, ostrips, has_vo)) => (odir, ostrips, Vec::new(), Vec::new(), has_vo),
                None => {
                    if !can_small_fp32_subnorm_csr() {
                        return Ok(make_full_passthrough());
                    }
                    emit_small_csr_fallback = true;
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new(), true)
                }
            }
        };

    let (
        mut payload,
        mut stats,
        tier_mask,
        desc_flags,
        any_h64,
        any_nat,
        primary_variant,
    ) = build_serialized(&slots, emit_legacy_f64_csr || emit_small_csr_fallback);
    if !emit_small_csr_fallback {
        debug_assert_eq!(payload.len(), cur_payload_len);
    } else if payload.len() >= native_bytes {
        return Ok(make_full_passthrough());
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
        residency_hint: ResidencyHint::Auto as u8,
        flags: desc_flags,
        tier_mask,
        basis_flags: basis_flags as u8,
        dispersion_mod_b: spec.dispersion_mod_b,
        m_rows: spec.m_rows.max(1),
        k_cols: k_cols as u32,
        num_experts: spec.num_experts.max(1),
        disabled_dtypes_mask: spec.disabled_dtypes.0,
        sign_seed_u64: spec.sign_seed_u64,
        tensor_scale_s2: spec.tensor_scale_s2,
        post_scale_f32: spec.post_scale_s_down,
        input_scale_f32: spec.input_scale,
        downstream_alpha_f32: spec.downstream_alpha,
        planes_byte_len: payload.len() as u64,
    };

    if dtype != DtypeCode::F64 && !emit_small_csr_fallback {
        let unpacked_qz = spec
            .optional_qzeros_bytes
            .as_ref()
            .map(|qz| unpack_int4_qzeros_with_offset(qz, true));
        let extra = GpuExecMetaExtraInputs {
            row_err_next_up: None,
            outlier_dir: if outlier_dir.is_empty() {
                None
            } else {
                Some(&outlier_dir)
            },
            outlier_strips: if outlier_strips.is_empty() {
                None
            } else {
                Some(&outlier_strips)
            },
            flat_tile_out_offs: if flat_out_words.is_empty() {
                None
            } else {
                Some(&flat_tile_offs)
            },
            flat_outlier_words: if flat_out_words.is_empty() {
                None
            } else {
                Some(&flat_out_words)
            },
            canon_qzeros_p1: unpacked_qz.as_deref(),
            canon_group_size: spec.optional_group_size,
        };
        if let Some(with_meta) = try_attach_gpu_exec_meta_to_payload(
            &payload,
            &desc,
            spec.activation_dtype,
            m_rows,
            k_cols,
            meta_cap,
            false,
            &extra,
        )? {
            // Tensor-level AMD RDNA 4 (`gfx1201`) decode roofline gate: reject compression whenever
            // total payload+meta fails strict `< native_bytes` or modeled decode time + `H_64` slicer +
            // multi-family kernel-launch overhead exceeds native execution (`T_candidate <= T_native`).
            if eff_mode != AccuracyMode::StrictBitwise
                && total_tiles >= 64
                && spec.role.is_matrix_core_2d3d()
                && matches!(
                    dtype,
                    DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32 | DtypeCode::F8E4M3
                )
            {
                let total_outlier_words = flat_out_words.len() + outlier_strips.len() * 16;
                if !estimate_tensor_swizzled_roofline_beats_native(
                    dtype,
                    native_bytes,
                    with_meta.len(),
                    total_tiles,
                    k_cols,
                    stats.weighted_effective_tops().max(1.0),
                    total_outlier_words,
                    any_h64,
                    cur_fam_mask.count_ones(),
                    cur_num_buckets,
                    cur_fam_mask,
                ) {
                    return Ok(make_full_passthrough());
                }
            }
            payload = with_meta;
        } else if total_tiles >= 64 && spec.role.is_matrix_core_2d3d() {
            return Ok(make_full_passthrough());
        } else if !outlier_dir.is_empty() || !flat_out_words.is_empty() {
            let can_small_csr_patch = csr_elem_dtype.is_some()
                && spec.num_experts <= 1
                && (!any_val_outlier || dtype != DtypeCode::F32);
            if can_small_csr_patch {
                let rebuilt = build_serialized(&slots, true);
                if rebuilt.0.len() >= native_bytes {
                    return Ok(make_full_passthrough());
                }
                payload = rebuilt.0;
                stats = rebuilt.1;
                desc.tier_mask = rebuilt.2;
                desc.flags = rebuilt.3;
            } else {
                return Ok(make_full_passthrough());
            }
        }
    }

    let final_payload_len = payload.len() as u64;
    stats.stored_bytes = final_payload_len;
    desc.planes_byte_len = final_payload_len;
    let legacy_stats = stats.to_legacy_stats(dtype == DtypeCode::F64);
    Ok(TcasV3Encoded {
        desc,
        payload,
        tier_stats: stats,
        legacy_tier_stats: legacy_stats,
        passthrough_preferred: false,
        plane_a_bytes_est: final_payload_len,
    })
}

/// Unpack row `r` (`0..16`) of signed `INT4` `2:4` structured-sparse values (`[-8, +7]`) from a
/// `256`-byte `va` slice and `128`-byte `aux` selector slice (`pack_va_swmmac_iu4_2of4_tile` inverse).
#[inline]
pub(crate) fn unpack_va_swmmac_iu4_2of4_row_i8(va_256: &[u8], aux_128: &[u8], r: usize) -> [i8; 64] {
    let mut row = [0i8; 64];
    for half in 0..2usize {
        let lane = (half << 4) | r;
        let vidx = u32::from_le_bytes(aux_128[lane * 4..lane * 4 + 4].try_into().unwrap());
        for q in 0..8usize {
            let qb = (half * 8 + q) * 4;
            let sel = ((vidx >> (4 * q)) & 0xF) as usize;
            let l0 = sel & 3;
            let l1 = (sel >> 2) & 3;
            let sb = va_256[lane * 8 + q];
            if l0 != l1 {
                row[qb + l0] = sign_extend_i4(sb & 0xF) as i8;
                row[qb + l1] = sign_extend_i4(sb >> 4) as i8;
            }
        }
    }
    row
}

/// Unpack row `r` (`0..16`) of dense signed `INT4` nibbles (`[-8, +7]`) from a `512`-byte `WMMA`
/// `va` slice (`pack_va_wmma_iu4_dense_tile` inverse).
#[inline]
fn unpack_va_wmma_iu4_dense_row_i8(va_512: &[u8], r: usize) -> [i8; 64] {
    let mut row = [0i8; 64];
    for s in 0..2usize {
        for half in 0..2usize {
            let lane = (half << 4) | r;
            let base_j = s * 32 + half * 16;
            let off = s * 256 + lane * 8;
            for b in 0..8usize {
                let pk = va_512[off + b];
                row[base_j + 2 * b] = sign_extend_i4(pk & 0xF) as i8;
                row[base_j + 2 * b + 1] = sign_extend_i4(pk >> 4) as i8;
            }
        }
    }
    row
}

/// Unpack row `r` (`0..16`) of dense even/odd-split signed `INT4` nibbles (`[-8, +7]`) from a
/// `512`-byte `SWMMAC` `va` slice (`pack_va_swmmac_evod_dense_tile` inverse).
#[inline]
pub(crate) fn unpack_va_swmmac_evod_dense_row_i8(va_512: &[u8], r: usize) -> [i8; 64] {
    let mut row = [0i8; 64];
    for half in 0..2usize {
        let lane = (half << 4) | r;
        for q in 0..8usize {
            let qb = (half * 8 + q) * 4;
            let ev = va_512[lane * 8 + q];
            let od = va_512[256 + lane * 8 + q];
            row[qb] = sign_extend_i4(ev & 0xF) as i8;
            row[qb + 1] = sign_extend_i4(ev >> 4) as i8;
            row[qb + 2] = sign_extend_i4(od & 0xF) as i8;
            row[qb + 3] = sign_extend_i4(od >> 4) as i8;
        }
    }
    row
}

/// Unpack row `r` (`0..16`) of signed `INT8` `2:4` structured-sparse values (`[-128, +127]`) from a
/// `512`-byte `va` slice and `128`-byte `aux` selector slice (`pack_va_swmmac_iu8_2of4_tile` inverse).
#[inline]
pub(crate) fn unpack_va_swmmac_iu8_2of4_row_i8(va_512: &[u8], aux_128: &[u8], r: usize) -> [i8; 64] {
    let mut row = [0i8; 64];
    for s in 0..2usize {
        for half in 0..2usize {
            let lane = (half << 4) | r;
            let aux_o = s * 64 + lane * 2;
            let vidx16 = u16::from_le_bytes([aux_128[aux_o], aux_128[aux_o + 1]]);
            for q in 0..4usize {
                let qb = s * 32 + half * 16 + q * 4;
                let sel = ((vidx16 >> (4 * q)) & 0xF) as usize;
                let l0 = sel & 3;
                let l1 = (sel >> 2) & 3;
                if l0 != l1 {
                    row[qb + l0] = va_512[s * 256 + lane * 8 + 2 * q] as i8;
                    row[qb + l1] = va_512[s * 256 + lane * 8 + 2 * q + 1] as i8;
                }
            }
        }
    }
    row
}

/// Unpack row `r` (`0..16`) of dense signed `INT8` bytes (`[-128, +127]`) from a `1,024`-byte `WMMA`
/// `va` slice (`pack_va_wmma_iu8_dense_tile` inverse).
#[inline]
fn unpack_va_wmma_iu8_dense_row_i8(va_1024: &[u8], r: usize) -> [i8; 64] {
    let mut row = [0i8; 64];
    for g in 0..4usize {
        for half in 0..2usize {
            let off = g * 256 + ((half << 4) | r) * 8;
            let base_j = g * 16 + half * 8;
            for b in 0..8usize {
                row[base_j + b] = va_1024[off + b] as i8;
            }
        }
    }
    row
}

/// Decode one row `r` (`0..16`) of `[i8; 64]` `LPB7` `Plane-A` quantized integers and its unified
/// `e_top` (`exp_bias = 141`) from tile `tile_id` of a swizzled `Plane-A` (`subfmt {1, 2, 4, 5, 6, 7}`).
///
/// Mathematical exactness: Reuses the canonical Wave32 Structure-of-Arrays row unpackers shared with
/// `decode_swizzled_tile_rows_f64` (`0` duplicated lane/aux/scale decoding, `Core Rule 2`).
///
/// Used by: `crate::codec::exact_funnel_planes::decode_subfmt7_split3_row_raw`.
/// Calls: `tile_scale_stride_bytes`, `unpack_va_wmma_iu8_dense_row_i8`,
/// `unpack_va_swmmac_evod_dense_row_i8`, `mixed_s4u4_combine`, `unpack_va_swmmac_iu8_2of4_row_i8`,
/// `unpack_va_swmmac_iu4_2of4_row_i8`, `unpack_va_wmma_iu4_dense_row_i8`.
pub(crate) fn decode_swizzled_lpb7_tile_row_q8_etop(
    shdr: &SwizzledTilePlaneHeader,
    pa_slice: &[u8],
    tile_id: usize,
    r: usize,
) -> Result<([i8; 64], u8), String> {
    let va_stride = (shdr.va_slices as usize) * 256;
    let aux_stride = (shdr.aux_stride_64 as usize) * 64;
    let sc_stride = tile_scale_stride_bytes(shdr.scale_fmt);
    let va_off = (shdr.va_offset as usize)
        .checked_add(tile_id.checked_mul(va_stride).ok_or("LPB7 va_off overflow")?)
        .ok_or("LPB7 va_off overflow")?;
    let aux_off = (shdr.aux_offset as usize)
        .checked_add(tile_id.checked_mul(aux_stride).ok_or("LPB7 aux_off overflow")?)
        .ok_or("LPB7 aux_off overflow")?;
    let sc_off = (shdr.scale_offset as usize)
        .checked_add(tile_id.checked_mul(sc_stride).ok_or("LPB7 sc_off overflow")?)
        .ok_or("LPB7 sc_off overflow")?;
    if va_off + va_stride > pa_slice.len()
        || aux_off + aux_stride > pa_slice.len()
        || sc_off + sc_stride > pa_slice.len()
    {
        return Err("truncated LPB7 Plane-A tile".to_string());
    }
    let va = &pa_slice[va_off..va_off + va_stride];
    let aux = &pa_slice[aux_off..aux_off + aux_stride];
    let sc = &pa_slice[sc_off..sc_off + sc_stride];

    let e_top: u8 = match shdr.scale_fmt {
        TILE_SCALE_EXP8_16 => sc[r],
        TILE_SCALE_BF16_PAIR_16 if shdr.subfmt == TILE_SUBFMT_T3_SPARSE_FINE_IU4 => {
            let bl = u16::from_le_bytes([sc[32 + 2 * r], sc[32 + 2 * r + 1]]);
            let eb_lo = ((bl >> 7) & 0xFF) as u32;
            if eb_lo == 0 {
                0u8
            } else {
                (eb_lo + 14).min(254) as u8
            }
        }
        _ => return Err(format!("unsupported LPB7 Plane-A scale_fmt {}", shdr.scale_fmt)),
    };

    let q_row = match shdr.subfmt {
        TILE_SUBFMT_T4_WMMA_IU8_DENSE if shdr.va_slices == 4 && shdr.aux_stride_64 == 0 => {
            unpack_va_wmma_iu8_dense_row_i8(va, r)
        }
        TILE_SUBFMT_T4_DUAL_S4U4_SWMMAC if shdr.va_slices == 4 && shdr.aux_stride_64 == 0 => {
            let hi = unpack_va_swmmac_evod_dense_row_i8(&va[0..512], r);
            let lo = unpack_va_swmmac_evod_dense_row_i8(&va[512..1024], r);
            let mut row = [0i8; 64];
            for j in 0..64 {
                row[j] = mixed_s4u4_combine(hi[j], (lo[j] as u8) & 0xF);
            }
            row
        }
        TILE_SUBFMT_T4_SWMMAC_IU8_2OF4 if shdr.va_slices == 2 && shdr.aux_stride_64 == 2 => {
            unpack_va_swmmac_iu8_2of4_row_i8(va, aux, r)
        }
        TILE_SUBFMT_T3_SPARSE_FINE_IU4 if shdr.va_slices == 3 && shdr.aux_stride_64 == 2 => {
            let hi = unpack_va_swmmac_evod_dense_row_i8(&va[0..512], r);
            let lo = unpack_va_swmmac_iu4_2of4_row_i8(&va[512..768], aux, r);
            let mut row = [0i8; 64];
            for j in 0..64 {
                row[j] = (((hi[j] as i32) << 4) + (lo[j] as i32)).clamp(-127, 127) as i8;
            }
            row
        }
        TILE_SUBFMT_T2_WMMA_IU4_DENSE if shdr.va_slices == 2 && shdr.aux_stride_64 == 0 => {
            unpack_va_wmma_iu4_dense_row_i8(va, r)
        }
        TILE_SUBFMT_T1_SWMMAC_IU4_2OF4 if shdr.va_slices == 1 && shdr.aux_stride_64 == 2 => {
            unpack_va_swmmac_iu4_2of4_row_i8(va, aux, r)
        }
        _ => {
            return Err(format!(
                "unsupported LPB7 Plane-A subfmt={} va_slices={} aux_stride_64={}",
                shdr.subfmt, shdr.va_slices, shdr.aux_stride_64
            ))
        }
    };
    Ok((q_row, e_top))
}

/// Decode a single `[16 x 64]` tile (`t_idx`) from a `SwizzledTilePlaneHeader` plane (`subfmt 1..=21`)
/// into 16 exact `f64` rows `[f64; 64]`.
///
/// Mathematical exactness: Mirrors the exact Wave32 lane-to-`(row_m, col_k)` mapping and scale/zero-point
/// arithmetic of every `TILE_SUBFMT_*` packer above in IEEE `f64` precision, including `TILE_SCALE_EXP8_16`
/// (`e_top == 0 => 0.0`, else exact `2^(e_top - exp_bias)`), direct-load `subfmt 20` (unsigned `u_mid4`
/// and `u_lo4`, zero sign extension), and byte-aligned `subfmt 21` (`sm_byte + sh_nib`).
///
/// Used by: `decode_swizzled_tile_plane_blocks` and `crate::runtime::{linear_executor, embedding_executor}`.
/// Calls: `tile_scale_stride_bytes`, `e2m1_nib_to_f32`, `unpack_va_*_row_i8`, `sign_extend_i4`,
/// `mixed_s4u4_combine`, `raw_elem_to_f64`.
pub fn decode_swizzled_tile_rows_f64(
    pslice: &[u8],
    hdr: &SwizzledTilePlaneHeader,
    t_idx: usize,
    native_dtype: DtypeCode,
    elem_dtype: DtypeCode,
) -> Result<[[f64; 64]; 16], String> {
    let va_stride = (hdr.va_slices as usize) * 256;
    let aux_stride = (hdr.aux_stride_64 as usize) * 64;
    let sc_stride = tile_scale_stride_bytes(hdr.scale_fmt);
    let va_off = (hdr.va_offset as usize) + t_idx * va_stride;
    let aux_off = (hdr.aux_offset as usize) + t_idx * aux_stride;
    let sc_off = (hdr.scale_offset as usize) + t_idx * sc_stride;
    if va_off + va_stride > pslice.len()
        || aux_off + aux_stride > pslice.len()
        || sc_off + sc_stride > pslice.len()
    {
        return Err("V3 swizzled tile slice out of bounds".to_string());
    }
    let va = &pslice[va_off..va_off + va_stride];
    let aux = &pslice[aux_off..aux_off + aux_stride];
    let sc_raw = &pslice[sc_off..sc_off + sc_stride];

    let mut sc16 = [1.0f64; 16];
    let mut sc16_lo = [0.0f64; 16];
    let mut zp16 = [0.0f64; 16];
    match hdr.scale_fmt {
        TILE_SCALE_NONE => {}
        TILE_SCALE_BF16_16 => {
            for r in 0..16 {
                let bf = u16::from_le_bytes([sc_raw[2 * r], sc_raw[2 * r + 1]]);
                sc16[r] = f32::from_bits((bf as u32) << 16) as f64;
            }
        }
        TILE_SCALE_F32_16 => {
            for r in 0..16 {
                sc16[r] =
                    f32::from_bits(u32::from_le_bytes(sc_raw[4 * r..4 * r + 4].try_into().unwrap()))
                        as f64;
            }
        }
        TILE_SCALE_BF16_PAIR_16 => {
            for r in 0..16 {
                let bh = u16::from_le_bytes([sc_raw[2 * r], sc_raw[2 * r + 1]]);
                let bl = u16::from_le_bytes([sc_raw[32 + 2 * r], sc_raw[32 + 2 * r + 1]]);
                sc16[r] = f32::from_bits((bh as u32) << 16) as f64;
                sc16_lo[r] = f32::from_bits((bl as u32) << 16) as f64;
            }
        }
        TILE_SCALE_F32_AFFINE_16 => {
            for r in 0..16 {
                sc16[r] =
                    f32::from_bits(u32::from_le_bytes(sc_raw[4 * r..4 * r + 4].try_into().unwrap()))
                        as f64;
                zp16[r] = f32::from_bits(u32::from_le_bytes(
                    sc_raw[64 + 4 * r..64 + 4 * r + 4].try_into().unwrap(),
                )) as f64;
            }
        }
        TILE_SCALE_EXP8_16 => {
            let exp_bias: i32 = match hdr.subfmt {
                TILE_SUBFMT_T5_DIRECT_8OCT_IU8_IU4_SP4 => {
                    if native_dtype == DtypeCode::F16 {
                        29
                    } else {
                        141
                    }
                }
                TILE_SUBFMT_T5_MEMSAVER_SM8_SH4 | TILE_SUBFMT_BF16_SPLIT15_6P6 => 148,
                TILE_SUBFMT_PRELIM1_BF16_11B
                | TILE_SUBFMT_BF16_SPLIT8_6P5
                | TILE_SUBFMT_BF16_SH2_SPLIT
                | TILE_SUBFMT_BF16_INT_PEEL => 141,
                TILE_SUBFMT_BF16_TAPERED10 => 136,
                TILE_SUBFMT_BF16_TAPERED9 => 135,
                TILE_SUBFMT_PRELIM1_FP16_14B => 32,
                TILE_SUBFMT_PRELIM1_FP32_27B => 157,
                TILE_SUBFMT_PRELIM1_FP8_7B => 17,
                _ => 141,
            };
            for r in 0..16 {
                let e_top = sc_raw[r];
                sc16[r] = if e_top == 0 {
                    0.0
                } else {
                    2.0_f64.powi((e_top as i32) - exp_bias)
                };
            }
        }
        _ => return Err(format!("unknown tile scale_fmt {}", hdr.scale_fmt)),
    }

    let mut out = [[0.0f64; 64]; 16];
    match hdr.subfmt {
        TILE_SUBFMT_T1_SWMMAC_IU4_2OF4 => {
            if elem_dtype == DtypeCode::Nvfp4 {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane = (half << 4) | r;
                        let vidx =
                            u32::from_le_bytes(aux[lane * 4..lane * 4 + 4].try_into().unwrap());
                        for q in 0..8usize {
                            let sel = ((vidx >> (4 * q)) & 0xF) as usize;
                            let l0 = sel & 3;
                            let l1 = (sel >> 2) & 3;
                            let vb = va[lane * 8 + q];
                            let qb = (half * 8 + q) * 4;
                            if l0 != l1 {
                                out[r][qb + l0] = (e2m1_nib_to_f32(vb & 0xF) as f64) * sc16[r];
                                out[r][qb + l1] = (e2m1_nib_to_f32(vb >> 4) as f64) * sc16[r];
                            }
                        }
                    }
                }
            } else {
                for r in 0..16usize {
                    let qr = unpack_va_swmmac_iu4_2of4_row_i8(va, aux, r);
                    for j in 0..64usize {
                        out[r][j] = (qr[j] as f64) * sc16[r];
                    }
                }
            }
        }
        TILE_SUBFMT_T2_WMMA_IU4_DENSE | TILE_SUBFMT_T2_ASYM_AFFINE_IU4 => {
            let add_u4_8 = if native_dtype == DtypeCode::U4 && hdr.scale_fmt == TILE_SCALE_NONE {
                8.0f64
            } else {
                0.0f64
            };
            for r in 0..16usize {
                let qr = unpack_va_wmma_iu4_dense_row_i8(va, r);
                for j in 0..64usize {
                    out[r][j] = ((qr[j] as f64) + add_u4_8) * sc16[r] + zp16[r];
                }
            }
        }
        TILE_SUBFMT_T2_SWMMAC_EVOD_DENSE => {
            for r in 0..16usize {
                let qr = unpack_va_swmmac_evod_dense_row_i8(va, r);
                for j in 0..64usize {
                    out[r][j] = (qr[j] as f64) * sc16[r];
                }
            }
        }
        TILE_SUBFMT_T3_SPARSE_FINE_IU4 => {
            for r in 0..16usize {
                let hi = unpack_va_swmmac_evod_dense_row_i8(&va[0..512], r);
                let lo = unpack_va_swmmac_iu4_2of4_row_i8(&va[512..768], aux, r);
                for j in 0..64usize {
                    out[r][j] = (hi[j] as f64) * sc16[r] + (lo[j] as f64) * sc16_lo[r];
                }
            }
        }
        TILE_SUBFMT_T4_SWMMAC_IU8_2OF4 => {
            for r in 0..16usize {
                let qr = unpack_va_swmmac_iu8_2of4_row_i8(va, aux, r);
                for j in 0..64usize {
                    out[r][j] = (qr[j] as f64) * sc16[r];
                }
            }
        }
        TILE_SUBFMT_T4_DUAL_S4U4_SWMMAC => {
            for r in 0..16usize {
                let hi = unpack_va_swmmac_evod_dense_row_i8(&va[0..512], r);
                let lo = unpack_va_swmmac_evod_dense_row_i8(&va[512..1024], r);
                for j in 0..64usize {
                    let q = mixed_s4u4_combine(hi[j], (lo[j] as u8) & 0xF);
                    out[r][j] = (q as f64) * sc16[r];
                }
            }
        }
        TILE_SUBFMT_T4_WMMA_IU8_DENSE => {
            for r in 0..16usize {
                let qr = unpack_va_wmma_iu8_dense_row_i8(va, r);
                for j in 0..64usize {
                    out[r][j] = (qr[j] as f64) * sc16[r];
                }
            }
        }
        TILE_SUBFMT_T2_NVFP4_WMMA_IU8 => {
            for g in 0..4usize {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane = (half << 4) | r;
                        let base_j = g * 16 + half * 8;
                        let off = g * 128 + lane * 4;
                        for b in 0..4usize {
                            let pk = va[off + b];
                            out[r][base_j + b] = e2m1_nib_to_f32(pk & 0xF) as f64;
                            out[r][base_j + b + 4] = e2m1_nib_to_f32(pk >> 4) as f64;
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_T5_HYBRID_12B_IU8_SP4 => {
            for r in 0..16usize {
                let hi = unpack_va_wmma_iu8_dense_row_i8(&va[0..1024], r);
                let lo = unpack_va_swmmac_iu4_2of4_row_i8(&va[1024..1280], aux, r);
                let s_hi = 16.0 * sc16[r];
                for j in 0..64usize {
                    out[r][j] = (hi[j] as f64) * s_hi + (lo[j] as f64) * sc16[r];
                }
            }
        }
        TILE_SUBFMT_T5_HYBRID_12B_IU8_DN4 => {
            for g in 0..4usize {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane = (half << 4) | r;
                        let base_j = g * 16 + half * 8;
                        let off = g * 256 + lane * 8;
                        for b in 0..8usize {
                            out[r][base_j + b] =
                                (((va[off + b] as i8) as i32) << 4) as f64 * sc16[r];
                        }
                    }
                }
            }
            for s in 0..2usize {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane = (half << 4) | r;
                        let base_j = s * 32 + half * 16;
                        let off = 1024 + s * 256 + lane * 8;
                        for b in 0..8usize {
                            let vb = va[off + b];
                            out[r][base_j + 2 * b] += ((vb & 0xF) as f64) * sc16[r];
                            out[r][base_j + 2 * b + 1] += ((vb >> 4) as f64) * sc16[r];
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_T5_HYBRID_16B_IU8_SP8 => {
            for g in 0..4usize {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane = (half << 4) | r;
                        let base_j = g * 16 + half * 8;
                        let off = g * 256 + lane * 8;
                        let s_hi = 256.0 * sc16[r];
                        for b in 0..8usize {
                            out[r][base_j + b] = ((va[off + b] as i8) as f64) * s_hi;
                        }
                    }
                }
            }
            for s in 0..2usize {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane = (half << 4) | r;
                        let aux_o = s * 64 + lane * 2;
                        let vidx16 = u16::from_le_bytes([aux[aux_o], aux[aux_o + 1]]);
                        for q in 0..4usize {
                            let qb = s * 32 + half * 16 + q * 4;
                            let sel = ((vidx16 >> (4 * q)) & 0xF) as usize;
                            let l0 = sel & 3;
                            let l1 = (sel >> 2) & 3;
                            let a0 = va[1024 + s * 256 + lane * 8 + 2 * q] as i8;
                            let a1 = va[1024 + s * 256 + lane * 8 + 2 * q + 1] as i8;
                            if l0 != l1 {
                                out[r][qb + l0] += (a0 as f64) * sc16[r];
                                out[r][qb + l1] += (a1 as f64) * sc16[r];
                            }
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_T5_DUAL_16B_IU8 => {
            for g in 0..4usize {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane = (half << 4) | r;
                        let base_j = g * 16 + half * 8;
                        let off_h = g * 256 + lane * 8;
                        let off_l = 1024 + g * 256 + lane * 8;
                        for b in 0..8usize {
                            let q16 =
                                (((va[off_h + b] as i8) as i32) << 8) | (va[off_l + b] as i32);
                            out[r][base_j + b] = (q16 as f64) * sc16[r];
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_T6_SPLIT3_24B_IU8 => {
            for g in 0..4usize {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane = (half << 4) | r;
                        let base_j = g * 16 + half * 8;
                        let o2 = g * 256 + lane * 8;
                        let o1 = 1024 + g * 256 + lane * 8;
                        let o0 = 2048 + g * 256 + lane * 8;
                        for b in 0..8usize {
                            let q24 = (((va[o2 + b] as i8) as i32) << 16)
                                | ((va[o1 + b] as i32) << 8)
                                | (va[o0 + b] as i32);
                            out[r][base_j + b] = (q24 as f64) * sc16[r] + zp16[r];
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_T6_SPLIT4_28B_IU8_IU4 => {
            for g in 0..4usize {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane = (half << 4) | r;
                        let base_j = g * 16 + half * 8;
                        let o2 = g * 256 + lane * 8;
                        let o1 = 1024 + g * 256 + lane * 8;
                        let o0 = 2048 + g * 256 + lane * 8;
                        for b in 0..8usize {
                            let q24 = (((va[o2 + b] as i8) as i32) << 16)
                                | ((va[o1 + b] as i32) << 8)
                                | (va[o0 + b] as i32);
                            out[r][base_j + b] = ((q24 as i64) << 4) as f64 * sc16[r];
                        }
                    }
                }
            }
            for s in 0..2usize {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane = (half << 4) | r;
                        let base_j = s * 32 + half * 16;
                        let off = 3072 + s * 256 + lane * 8;
                        for b in 0..8usize {
                            let vb = va[off + b];
                            out[r][base_j + 2 * b] += ((vb & 0xF) as f64) * sc16[r];
                            out[r][base_j + 2 * b + 1] += ((vb >> 4) as f64) * sc16[r];
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_T5_DYADIC_EXPDELTA_IU8 => {
            if hdr.va_slices == 6 {
                for g in 0..4usize {
                    let g_pair = g >> 1;
                    let sub = g & 1;
                    for half in 0..2usize {
                        for r in 0..16usize {
                            let lane = (half << 4) | r;
                            let base_j = g * 16 + half * 8;
                            let o0 = g * 256 + lane * 8;
                            let noff = 1024 + g_pair * 256 + lane * 8 + sub * 4;
                            let nw = u32::from_le_bytes(va[noff..noff + 4].try_into().unwrap());
                            for jb in 0..8usize {
                                let lo = va[o0 + jb] as u32;
                                let hi_nib = (nw >> (jb * 4)) & 0xF;
                                let packed_word12 = lo | (hi_nib << 8);
                                let exp_delta_plus1 = (packed_word12 >> 7) & 0xF;
                                if exp_delta_plus1 != 0 {
                                    let sign = (packed_word12 >> 11) & 1;
                                    let mant = packed_word12 & 0x7F;
                                    let mag = ((128u32 | mant) << (15 - exp_delta_plus1)) as i64;
                                    let z = if sign != 0 { -mag } else { mag };
                                    out[r][base_j + jb] = (z as f64) * sc16[r];
                                }
                            }
                        }
                    }
                }
            } else if hdr.va_slices == 7 {
                if aux.len() < 128 {
                    return Err("subfmt 16 FP16 missing sign aux plane".to_string());
                }
                for g in 0..4usize {
                    let g_pair = g >> 1;
                    let sub = g & 1;
                    for half in 0..2usize {
                        for r in 0..16usize {
                            let lane = (half << 4) | r;
                            let base_j = g * 16 + half * 8;
                            let o0 = g * 256 + lane * 8;
                            let noff = 1024 + g_pair * 256 + lane * 8 + sub * 4;
                            let nw = u32::from_le_bytes(va[noff..noff + 4].try_into().unwrap());
                            let coff = 1536 + lane * 8 + g_pair * 4;
                            let cw = u32::from_le_bytes(va[coff..coff + 4].try_into().unwrap());
                            let sgn_w =
                                u32::from_le_bytes(aux[lane * 4..lane * 4 + 4].try_into().unwrap());
                            let sc_bits =
                                u32::from_le_bytes(sc_raw[4 * r..4 * r + 4].try_into().unwrap());
                            let e_top = (sc_bits >> 23).wrapping_sub(91);
                            for jb in 0..8usize {
                                let lo = va[o0 + jb] as u32;
                                let mid = (nw >> (jb * 4)) & 0xF;
                                let cr = (cw >> (sub * 16 + jb * 2)) & 0x3;
                                let code14 = lo | (mid << 8) | (cr << 12);
                                let exp_delta_plus1 = (code14 >> 10) & 0xF;
                                if exp_delta_plus1 != 0 {
                                    let sign = (sgn_w >> (g * 8 + jb)) & 1;
                                    let mant = code14 & 0x3FF;
                                    let raw16 = if exp_delta_plus1 <= 12 {
                                        let exp = e_top + 1 - exp_delta_plus1;
                                        ((sign << 15) | (exp << 10) | mant) as u64
                                    } else {
                                        ((sign << 15) | mant) as u64
                                    };
                                    out[r][base_j + jb] = raw_elem_to_f64(DtypeCode::F16, raw16);
                                }
                            }
                        }
                    }
                }
            } else if hdr.va_slices == 14 {
                for g in 0..4usize {
                    let g_pair = g >> 1;
                    let sub = g & 1;
                    for half in 0..2usize {
                        for r in 0..16usize {
                            let lane = (half << 4) | r;
                            let base_j = g * 16 + half * 8;
                            let o0 = g * 256 + lane * 8;
                            let o1 = 1024 + g * 256 + lane * 8;
                            let o2 = 2048 + g * 256 + lane * 8;
                            let noff = 3072 + g_pair * 256 + lane * 8 + sub * 4;
                            let nw = u32::from_le_bytes(va[noff..noff + 4].try_into().unwrap());
                            let sc_bits =
                                u32::from_le_bytes(sc_raw[4 * r..4 * r + 4].try_into().unwrap());
                            let e_top = (sc_bits >> 23) + 37;
                            for jb in 0..8usize {
                                let b0v = va[o0 + jb] as u32;
                                let b1v = va[o1 + jb] as u32;
                                let b2v = va[o2 + jb] as u32;
                                let b3n = (nw >> (jb * 4)) & 0xF;
                                let code28 = b0v | (b1v << 8) | (b2v << 16) | (b3n << 24);
                                let exp_delta_plus1 = (code28 >> 23) & 0xF;
                                if exp_delta_plus1 != 0 {
                                    let sign = (code28 >> 27) & 1;
                                    let exp = e_top + 1 - exp_delta_plus1;
                                    let mant = code28 & 0x7F_FFFF;
                                    let raw32 = (sign << 31) | (exp << 23) | mant;
                                    out[r][base_j + jb] = f32::from_bits(raw32) as f64;
                                }
                            }
                        }
                    }
                }
            } else {
                return Err(format!("invalid subfmt 16 va_slices {}", hdr.va_slices));
            }
        }
        TILE_SUBFMT_T6_SPLIT4_32B_IU8 => {
            if hdr.va_slices != 16 {
                return Err(format!("invalid subfmt 17 va_slices {}", hdr.va_slices));
            }
            for g in 0..4usize {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane = (half << 4) | r;
                        let base_j = g * 16 + half * 8;
                        let bo = g * 256 + lane * 8;
                        for jb in 0..8usize {
                            let b3 = (va[bo + jb] as i8) as i32;
                            let b2 = va[1024 + bo + jb] as i32;
                            let b1 = va[2048 + bo + jb] as i32;
                            let b0 = va[3072 + bo + jb] as i32;
                            let z = (b3 << 24) | (b2 << 16) | (b1 << 8) | b0;
                            out[r][base_j + jb] = (z as f64) * sc16[r] + zp16[r];
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_T5_DIRECT_8OCT_IU8_IU4_SP4 => {
            if hdr.va_slices != 7 || aux.len() < 128 {
                return Err(format!(
                    "invalid subfmt 20 layout (va_slices={}, aux_len={})",
                    hdr.va_slices,
                    aux.len()
                ));
            }
            for g in 0..4usize {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane = (half << 4) | r;
                        let base_j = g * 16 + half * 8;
                        let off = g * 256 + lane * 8;
                        for b in 0..8usize {
                            out[r][base_j + b] =
                                (((va[off + b] as i8) as i32) << 8) as f64 * sc16[r];
                        }
                    }
                }
            }
            for s in 0..2usize {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane = (half << 4) | r;
                        let base_j = s * 32 + half * 16;
                        let off = 1024 + s * 256 + lane * 8;
                        for b in 0..8usize {
                            let vb = va[off + b];
                            out[r][base_j + 2 * b] += (((vb & 0xF) as i32) << 4) as f64 * sc16[r];
                            out[r][base_j + 2 * b + 1] +=
                                (((vb >> 4) as i32) << 4) as f64 * sc16[r];
                        }
                    }
                }
            }
            for half in 0..2usize {
                for r in 0..16usize {
                    let lane = (half << 4) | r;
                    let vidx = u32::from_le_bytes(aux[lane * 4..lane * 4 + 4].try_into().unwrap());
                    for q in 0..8usize {
                        let qb = (half * 8 + q) * 4;
                        let sel = ((vidx >> (4 * q)) & 0xF) as usize;
                        let l0 = sel & 3;
                        let l1 = (sel >> 2) & 3;
                        let sb = va[1536 + lane * 8 + q];
                        if l0 != l1 {
                            out[r][qb + l0] += ((sb & 0xF) as f64) * sc16[r];
                            out[r][qb + l1] += ((sb >> 4) as f64) * sc16[r];
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_BF16_SPLIT15_6P6 => {
            if hdr.va_slices != 4 || va.len() < 1024 || aux.len() < 512 || hdr.scale_fmt != TILE_SCALE_EXP8_16 {
                return Err(format!(
                    "invalid subfmt 26 layout (va_slices={}, va_len={}, aux_len={}, scale_fmt={})",
                    hdr.va_slices,
                    va.len(),
                    aux.len(),
                    hdr.scale_fmt
                ));
            }
            for g in 0..4usize {
                let g_pair = g >> 1;
                let sub = g & 1;
                for half in 0..2usize {
                    for r in 0..16usize {
                        let e_top = sc_raw[r];
                        let lane = (half << 4) | r;
                        let base_j = g * 16 + half * 8;
                        let noff = g_pair * 256 + lane * 8 + sub * 4;
                        let nw_sh = u32::from_le_bytes(va[noff..noff + 4].try_into().unwrap());
                        let nw_hi = u32::from_le_bytes(va[512 + noff..512 + noff + 4].try_into().unwrap());
                        let nw_lo = u32::from_le_bytes(aux[noff..noff + 4].try_into().unwrap());
                        for jb in 0..8usize {
                            let sh_nib = ((nw_sh >> (jb * 4)) & 0xF) as u8;
                            let sm_hi4 = ((nw_hi >> (jb * 4)) & 0xF) as u8;
                            let m_lo4 = ((nw_lo >> (jb * 4)) & 0xF) as u8;
                            let sm = (sm_hi4 << 4) | m_lo4;
                            let raw16 = subfmt21_decode_raw(e_top, sm, sh_nib).ok_or_else(|| {
                                format!(
                                    "invalid subfmt 26 lane (e_top={}, sm=0x{:02x}, sh_nib={})",
                                    e_top, sm, sh_nib
                                )
                            })?;
                            out[r][base_j + jb] = raw_elem_to_f64(DtypeCode::BF16, raw16 as u64);
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_BF16_SPLIT8_6P5 => {
            if hdr.va_slices != 3 || aux.len() < 640 || hdr.scale_fmt != TILE_SCALE_EXP8_16 {
                return Err(format!(
                    "invalid subfmt 27 layout (va_slices={}, aux_len={}, scale_fmt={})",
                    hdr.va_slices,
                    aux.len(),
                    hdr.scale_fmt
                ));
            }
            for g in 0..4usize {
                let g_pair = g >> 1;
                let sub = g & 1;
                for half in 0..2usize {
                    for r in 0..16usize {
                        let e_top = sc_raw[r];
                        let lane = (half << 4) | r;
                        let base_j = g * 16 + half * 8;
                        let noff = g_pair * 256 + lane * 8 + sub * 4;
                        let coff = 512 + lane * 8 + g_pair * 4;
                        let nw_sde = u32::from_le_bytes(va[noff..noff + 4].try_into().unwrap());
                        let cw_mhi = u32::from_le_bytes(va[coff..coff + 4].try_into().unwrap());
                        let nw_mlo = u32::from_le_bytes(aux[noff..noff + 4].try_into().unwrap());
                        let b4w = u32::from_le_bytes(aux[512 + lane * 4..512 + lane * 4 + 4].try_into().unwrap());
                        for jb in 0..8usize {
                            let sde4 = (nw_sde >> (jb * 4)) & 0xF;
                            let sign = (sde4 >> 3) & 1;
                            let de3 = sde4 & 0x7;
                            let m_hi2 = (cw_mhi >> (sub * 16 + jb * 2)) & 0x3;
                            let m_lo4 = (nw_mlo >> (jb * 4)) & 0xF;
                            let m_b4 = (b4w >> (g * 8 + jb)) & 1;
                            let mant = (m_hi2 << 5) | (m_b4 << 4) | m_lo4;
                            let raw16 = prelim1_de3_decode_raw(DtypeCode::BF16, e_top, sign, mant, de3)
                                .ok_or_else(|| "invalid subfmt 27 lane".to_string())?;
                            out[r][base_j + jb] = raw_elem_to_f64(DtypeCode::BF16, raw16);
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_BF16_TAPERED9 => {
            if hdr.va_slices != 4 || va.len() < 1024 || aux.len() < 128 || hdr.scale_fmt != TILE_SCALE_EXP8_16 {
                return Err(format!(
                    "invalid subfmt 29 layout (va_slices={}, va_len={}, aux_len={}, scale_fmt={})",
                    hdr.va_slices,
                    va.len(),
                    aux.len(),
                    hdr.scale_fmt
                ));
            }
            for half in 0..2usize {
                for r in 0..16usize {
                    let e_top = sc_raw[r];
                    let lane = (half << 4) | r;
                    let sw = u32::from_le_bytes(aux[lane * 4..lane * 4 + 4].try_into().unwrap());
                    for g in 0..4usize {
                        let base_j = g * 16 + half * 8;
                        let o0 = g * 256 + lane * 8;
                        for jb in 0..8usize {
                            let c8 = va[o0 + jb];
                            let q_abs = decode_tapered9_mag(c8);
                            let sgn = ((sw >> (g * 8 + jb)) & 1) as u8;
                            let raw16 = tapered_q_to_bf16_u16(q_abs, sgn, e_top, 135);
                            out[r][base_j + jb] = raw_elem_to_f64(DtypeCode::BF16, raw16 as u64);
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_BF16_TAPERED10 => {
            if hdr.va_slices != 4 || va.len() < 1024 || aux.len() < 256 || hdr.scale_fmt != TILE_SCALE_EXP8_16 {
                return Err(format!(
                    "invalid subfmt 28 layout (va_slices={}, va_len={}, aux_len={}, scale_fmt={})",
                    hdr.va_slices,
                    va.len(),
                    aux.len(),
                    hdr.scale_fmt
                ));
            }
            for half in 0..2usize {
                for r in 0..16usize {
                    let e_top = sc_raw[r];
                    let lane = (half << 4) | r;
                    let sw = u32::from_le_bytes(aux[lane * 8..lane * 8 + 4].try_into().unwrap());
                    let hw = u32::from_le_bytes(aux[lane * 8 + 4..lane * 8 + 8].try_into().unwrap());
                    for g in 0..4usize {
                        let base_j = g * 16 + half * 8;
                        let o0 = g * 256 + lane * 8;
                        for jb in 0..8usize {
                            let bit = g * 8 + jb;
                            let c9 = (va[o0 + jb] as u16) | ((((hw >> bit) & 1) as u16) << 8);
                            let q_abs = decode_tapered10_mag(c9);
                            let sgn = ((sw >> bit) & 1) as u8;
                            let raw16 = tapered_q_to_bf16_u16(q_abs, sgn, e_top, 136);
                            out[r][base_j + jb] = raw_elem_to_f64(DtypeCode::BF16, raw16 as u64);
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_BF16_SH2_SPLIT => {
            if hdr.va_slices != 5 || va.len() < 1280 || hdr.scale_fmt != TILE_SCALE_EXP8_16 {
                return Err(format!(
                    "invalid subfmt 30 layout (va_slices={}, va_len={}, scale_fmt={})",
                    hdr.va_slices,
                    va.len(),
                    hdr.scale_fmt
                ));
            }
            let tcount = hdr.tile_count as usize;
            let aux_base = hdr.aux_offset as usize;
            let de_b0_off = aux_base + t_idx * 128;
            let hdr_off = aux_base + tcount * 128 + t_idx * 8;
            let patch_pool_base = aux_base + tcount * 136;
            if de_b0_off + 128 > pslice.len() || hdr_off + 8 > pslice.len() {
                return Err("subfmt 30 aux section out of bounds".to_string());
            }
            let word0 = u32::from_le_bytes(pslice[hdr_off..hdr_off + 4].try_into().unwrap());
            let lane_mask32 =
                u32::from_le_bytes(pslice[hdr_off + 4..hdr_off + 8].try_into().unwrap());
            let ck_base_b = patch_pool_base + ((word0 & 0x7FFF_FFFF) as usize) * 4;
            let read_pool_u32 = |rel_w: usize| -> Result<u32, String> {
                let bo = ck_base_b + rel_w * 4;
                if bo + 4 > pslice.len() {
                    return Err(format!("subfmt 30 patch word {rel_w} out of bounds"));
                }
                Ok(u32::from_le_bytes(pslice[bo..bo + 4].try_into().unwrap()))
            };

            let mut tile_u16 = [[0u16; 64]; 16];
            for lane in 0..32usize {
                let r = lane & 15;
                let half = lane >> 4;
                let et = sc_raw[r];
                let de_hi_lo = u32::from_le_bytes(
                    va[512 + lane * 8..512 + lane * 8 + 4].try_into().unwrap(),
                );
                let de_hi_hi = u32::from_le_bytes(
                    va[512 + lane * 8 + 4..512 + lane * 8 + 8].try_into().unwrap(),
                );
                let de_b0_w = u32::from_le_bytes(
                    pslice[de_b0_off + lane * 4..de_b0_off + lane * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                for b in 0..32usize {
                    let g = b >> 3;
                    let g_pair = g >> 1;
                    let sub = g & 1;
                    let jb = b & 7;
                    let j = g * 16 + half * 8 + jb;
                    if et == 0 {
                        tile_u16[r][j] = 0;
                        continue;
                    }
                    let noff = g_pair * 256 + lane * 8 + sub * 4;
                    let nw_hi = u32::from_le_bytes(va[noff..noff + 4].try_into().unwrap());
                    let nw_lo = u32::from_le_bytes(va[768 + noff..768 + noff + 4].try_into().unwrap());
                    let sm_hi4 = ((nw_hi >> (jb * 4)) & 0xF) as u16;
                    let m_lo4 = ((nw_lo >> (jb * 4)) & 0xF) as u16;
                    let sign = (sm_hi4 >> 3) & 1;
                    let mant7 = ((sm_hi4 & 7) << 4) | m_lo4;
                    let hi2_w = if b < 16 { de_hi_lo } else { de_hi_hi };
                    let hi2 = ((hi2_w >> ((b & 15) * 2)) & 3) as u8;
                    let b0 = ((de_b0_w >> b) & 1) as u8;
                    let de3 = (hi2 << 1) | b0;
                    tile_u16[r][j] = if sign == 0 && mant7 == 0 && de3 == 7 {
                        0u16
                    } else {
                        let exp8 = et.wrapping_sub(de3) as u16;
                        (sign << 15) | (exp8 << 7) | mant7
                    };
                }

                if ((lane_mask32 >> lane) & 1) != 0 {
                    let rank = (lane_mask32 & ((1u32 << lane) - 1)).count_ones() as usize;
                    let raw_pk = read_pool_u32(rank)?;
                    let apply_h16 = |h16: u16, grid: &mut [[u16; 64]; 16]| {
                        if (h16 & 0x8000) != 0 {
                            let b = (h16 & 0x1F) as usize;
                            let exp8 = ((h16 >> 5) & 0xFF) as u16;
                            let g = b >> 3;
                            let jb = b & 7;
                            let j = g * 16 + half * 8 + jb;
                            grid[r][j] = (grid[r][j] & !0x7F80u16) | (exp8 << 7);
                        }
                    };
                    apply_h16((raw_pk & 0xBFFF) as u16, &mut tile_u16);
                    if (raw_pk & 0x4000) == 0 {
                        apply_h16((raw_pk >> 16) as u16, &mut tile_u16);
                    } else {
                        let extra_cnt_w = (((raw_pk >> 16) & 0xF) as usize) + 1;
                        let extra_rel_w = (raw_pk >> 20) as usize;
                        for wi in 0..extra_cnt_w {
                            let ew = read_pool_u32(extra_rel_w + wi)?;
                            apply_h16((ew & 0xFFFF) as u16, &mut tile_u16);
                            apply_h16((ew >> 16) as u16, &mut tile_u16);
                        }
                    }
                }
            }
            for r in 0..16usize {
                for j in 0..64usize {
                    out[r][j] = raw_elem_to_f64(DtypeCode::BF16, tile_u16[r][j] as u64);
                }
            }
        }
        TILE_SUBFMT_BF16_INT_PEEL => {
            if hdr.va_slices != 4 || va.len() < 1024 || hdr.scale_fmt != TILE_SCALE_EXP8_16 {
                return Err(format!(
                    "invalid subfmt 31 layout (va_slices={}, va_len={}, scale_fmt={})",
                    hdr.va_slices,
                    va.len(),
                    hdr.scale_fmt
                ));
            }
            let tcount = hdr.tile_count as usize;
            let aux_base = hdr.aux_offset as usize;
            let sec_b1_bytes = ((tcount + 2) & !1) * 4;
            if aux_base + sec_b1_bytes > pslice.len() || t_idx >= tcount {
                return Err("subfmt 31 Section B1 out of bounds".to_string());
            }
            let rb_u16_tile_off = u32::from_le_bytes(
                pslice[aux_base + t_idx * 4..aux_base + t_idx * 4 + 4]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let total_rb_u16 = u32::from_le_bytes(
                pslice[aux_base + tcount * 4..aux_base + tcount * 4 + 4]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let sec_b2_off = aux_base + sec_b1_bytes;
            let sec_b2_bytes = (total_rb_u16 * 2 + 7) & !7;
            let sec_b3_off = sec_b2_off + sec_b2_bytes;
            let hdr_off = sec_b3_off + t_idx * 8;
            let patch_pool_base = sec_b3_off + tcount * 8;
            if hdr_off + 8 > pslice.len() || patch_pool_base > pslice.len() {
                return Err("subfmt 31 Section B2/B3 out of bounds".to_string());
            }
            let ck_rel_w =
                u32::from_le_bytes(pslice[hdr_off..hdr_off + 4].try_into().unwrap()) as usize;
            let lane_mask32 =
                u32::from_le_bytes(pslice[hdr_off + 4..hdr_off + 8].try_into().unwrap());
            let ck_base_b = patch_pool_base + ck_rel_w * 4;
            let read_pool_u32 = |rel_w: usize| -> Result<u32, String> {
                let bo = ck_base_b + rel_w * 4;
                if bo + 4 > pslice.len() {
                    return Err(format!("subfmt 31 patch word {rel_w} out of bounds"));
                }
                Ok(u32::from_le_bytes(pslice[bo..bo + 4].try_into().unwrap()))
            };

            let mut tile_u16 = [[0u16; 64]; 16];
            let mut cur_lane_u16_off = rb_u16_tile_off;
            for lane in 0..32usize {
                let r = lane & 15;
                let half = lane >> 4;
                let et = sc_raw[r];
                let mut qa_lane = [0i8; 32];
                let mut sh_lane = [0u32; 32];
                let mut bw_lane = [0usize; 32];
                let mut lane_bits = 0usize;
                for b in 0..32usize {
                    let g = b >> 3;
                    let jb = b & 7;
                    let qa = va[g * 256 + lane * 8 + jb] as i8;
                    qa_lane[b] = qa;
                    let (sh, bw) = sub31_clz_octave_sh_bw(qa.unsigned_abs() as u32);
                    sh_lane[b] = sh;
                    bw_lane[b] = bw as usize;
                    lane_bits += bw as usize;
                }
                let hw_cnt = (lane_bits + 15) / 16;
                if cur_lane_u16_off + hw_cnt > total_rb_u16
                    || sec_b2_off + (cur_lane_u16_off + hw_cnt) * 2 > pslice.len()
                {
                    return Err("subfmt 31 lane rB halfword slice out of bounds".to_string());
                }
                let lane_rb_bytes =
                    &pslice[sec_b2_off + cur_lane_u16_off * 2..sec_b2_off + (cur_lane_u16_off + hw_cnt) * 2];
                cur_lane_u16_off += hw_cnt;

                let mut bit_pos = 0usize;
                for b in 0..32usize {
                    let g = b >> 3;
                    let jb = b & 7;
                    let j = g * 16 + half * 8 + jb;
                    let qa = qa_lane[b];
                    let bw = bw_lane[b];
                    let u_val = if bw == 0 {
                        0u32
                    } else {
                        let hw_idx = bit_pos >> 4;
                        let bit_in_hw = bit_pos & 15;
                        let lo16 = u16::from_le_bytes([
                            lane_rb_bytes[hw_idx * 2],
                            lane_rb_bytes[hw_idx * 2 + 1],
                        ]) as u32;
                        let hi16 = if bit_in_hw + bw > 16 {
                            u16::from_le_bytes([
                                lane_rb_bytes[(hw_idx + 1) * 2],
                                lane_rb_bytes[(hw_idx + 1) * 2 + 1],
                            ]) as u32
                        } else {
                            0u32
                        };
                        bit_pos += bw;
                        ((lo16 | (hi16 << 16)) >> bit_in_hw) & ((1u32 << bw) - 1)
                    };

                    if et == 0 || qa == 0 {
                        tile_u16[r][j] = 0u16;
                    } else {
                        let a = qa.unsigned_abs() as u32;
                        if a == 127 && u_val == 3 {
                            // High-escape sentinel (`zDense = 0`); exact `raw16` applied from Section B4.
                            tile_u16[r][j] = 0u16;
                        } else {
                            let mag = ((a << 8) - 128) + (u_val << sh_lane[b]);
                            let msb = 31 - mag.leading_zeros();
                            let de = 14u32.saturating_sub(msb);
                            let exp8 = (et as u32).wrapping_sub(de) & 0xFF;
                            let mant7 = ((mag >> (7 - de)) - 128) & 0x7F;
                            let sign = if qa < 0 { 1u16 } else { 0u16 };
                            tile_u16[r][j] =
                                (sign << 15) | ((exp8 as u16) << 7) | (mant7 as u16);
                        }
                    }
                }

                if ((lane_mask32 >> lane) & 1) != 0 {
                    let rank = (lane_mask32 & ((1u32 << lane) - 1)).count_ones() as usize;
                    let pw = read_pool_u32(rank)?;
                    let apply_patch = |w: u32, grid: &mut [[u16; 64]; 16]| {
                        let b = (w & 31) as usize;
                        let raw16 = ((w >> 5) & 0xFFFF) as u16;
                        let g = b >> 3;
                        let jb = b & 7;
                        let j = g * 16 + half * 8 + jb;
                        grid[r][j] = raw16;
                    };
                    apply_patch(pw, &mut tile_u16);
                    if (pw & 0x8000_0000) != 0 {
                        let extra_rel_w = ((pw >> 21) & 0x3FF) as usize;
                        let ew0 = read_pool_u32(extra_rel_w)?;
                        let cnt_m1 = ((ew0 >> 21) & 0x1F) as usize;
                        if cnt_m1 == 0 {
                            return Err("subfmt 31 overflow patch cnt_m1 == 0".to_string());
                        }
                        apply_patch(ew0, &mut tile_u16);
                        for wi in 1..cnt_m1 {
                            let ew = read_pool_u32(extra_rel_w + wi)?;
                            apply_patch(ew, &mut tile_u16);
                        }
                    }
                }
            }
            for r in 0..16usize {
                for j in 0..64usize {
                    out[r][j] = raw_elem_to_f64(DtypeCode::BF16, tile_u16[r][j] as u64);
                }
            }
        }
        TILE_SUBFMT_T5_MEMSAVER_SM8_SH4 => {
            if hdr.va_slices != 6 || hdr.scale_fmt != TILE_SCALE_EXP8_16 {
                return Err(format!(
                    "invalid subfmt 21 layout (va_slices={}, scale_fmt={})",
                    hdr.va_slices, hdr.scale_fmt
                ));
            }
            for g in 0..4usize {
                let g_pair = g >> 1;
                let sub = g & 1;
                for half in 0..2usize {
                    for r in 0..16usize {
                        let e_top = sc_raw[r];
                        let lane = (half << 4) | r;
                        let base_j = g * 16 + half * 8;
                        let o0 = g * 256 + lane * 8;
                        let noff = 1024 + g_pair * 256 + lane * 8 + sub * 4;
                        let nw = u32::from_le_bytes(va[noff..noff + 4].try_into().unwrap());
                        for jb in 0..8usize {
                            let sm = va[o0 + jb];
                            let sh_nib = ((nw >> (jb * 4)) & 0xF) as u8;
                            let raw16 = subfmt21_decode_raw(e_top, sm, sh_nib).ok_or_else(|| {
                                format!(
                                    "invalid subfmt 21 lane (e_top={}, sm=0x{:02x}, sh_nib={})",
                                    e_top, sm, sh_nib
                                )
                            })?;
                            out[r][base_j + jb] = raw_elem_to_f64(DtypeCode::BF16, raw16 as u64);
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_PRELIM1_BF16_11B => {
            if hdr.va_slices != 5 || aux.len() < 128 || hdr.scale_fmt != TILE_SCALE_EXP8_16 {
                return Err(format!(
                    "invalid subfmt 22 layout (va_slices={}, aux_len={})",
                    hdr.va_slices,
                    aux.len()
                ));
            }
            for g in 0..4usize {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let e_top = sc_raw[r];
                        let lane = (half << 4) | r;
                        let base_j = g * 16 + half * 8;
                        let o0 = g * 256 + lane * 8;
                        let crumb_off = 1024 + lane * 8 + (g >> 1) * 4;
                        let cw = u32::from_le_bytes(va[crumb_off..crumb_off + 4].try_into().unwrap());
                        let hi1w = u32::from_le_bytes(aux[lane * 4..lane * 4 + 4].try_into().unwrap());
                        for jb in 0..8usize {
                            let sm = va[o0 + jb];
                            let sign = ((sm >> 7) & 1) as u32;
                            let mant = (sm & 0x7F) as u32;
                            let de_lo2 = (cw >> ((g & 1) * 16 + jb * 2)) & 0x3;
                            let de_hi1 = (hi1w >> (g * 8 + jb)) & 1;
                            let de3 = (de_hi1 << 2) | de_lo2;
                            let raw16 = prelim1_de3_decode_raw(DtypeCode::BF16, e_top, sign, mant, de3)
                                .ok_or_else(|| "invalid subfmt 22 lane".to_string())?;
                            out[r][base_j + jb] = raw_elem_to_f64(DtypeCode::BF16, raw16);
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_PRELIM1_FP16_14B => {
            if hdr.va_slices != 7 || hdr.scale_fmt != TILE_SCALE_EXP8_16 {
                return Err(format!(
                    "invalid subfmt 23 layout (va_slices={})",
                    hdr.va_slices
                ));
            }
            for g in 0..4usize {
                let g_pair = g >> 1;
                let sub = g & 1;
                for half in 0..2usize {
                    for r in 0..16usize {
                        let e_top = sc_raw[r];
                        let lane = (half << 4) | r;
                        let base_j = g * 16 + half * 8;
                        let o0 = g * 256 + lane * 8;
                        let noff = 1024 + g_pair * 256 + lane * 8 + sub * 4;
                        let nw = u32::from_le_bytes(va[noff..noff + 4].try_into().unwrap());
                        let coff = 1536 + lane * 8 + g_pair * 4;
                        let cw = u32::from_le_bytes(va[coff..coff + 4].try_into().unwrap());
                        for jb in 0..8usize {
                            let sm_hi = va[o0 + jb];
                            let nib4 = (nw >> (jb * 4)) & 0xF;
                            let de_hi2 = (cw >> (sub * 16 + jb * 2)) & 0x3;
                            let sign = ((sm_hi >> 7) & 1) as u32;
                            let mant10 = (((sm_hi & 0x7F) as u32) << 3) | (nib4 & 0x7);
                            let de3 = (de_hi2 << 1) | ((nib4 >> 3) & 1);
                            let raw16 = prelim1_de3_decode_raw(DtypeCode::F16, e_top, sign, mant10, de3)
                                .ok_or_else(|| "invalid subfmt 23 lane".to_string())?;
                            out[r][base_j + jb] = raw_elem_to_f64(DtypeCode::F16, raw16);
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_PRELIM1_FP32_27B => {
            if hdr.va_slices != 13 || aux.len() < 128 || hdr.scale_fmt != TILE_SCALE_EXP8_16 {
                return Err(format!(
                    "invalid subfmt 24 layout (va_slices={}, aux_len={})",
                    hdr.va_slices,
                    aux.len()
                ));
            }
            for g in 0..4usize {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let e_top = sc_raw[r];
                        let lane = (half << 4) | r;
                        let base_j = g * 16 + half * 8;
                        let o0 = g * 256 + lane * 8;
                        let crumb_off = 3072 + lane * 8 + (g >> 1) * 4;
                        let cw = u32::from_le_bytes(va[crumb_off..crumb_off + 4].try_into().unwrap());
                        let hi1w = u32::from_le_bytes(aux[lane * 4..lane * 4 + 4].try_into().unwrap());
                        for jb in 0..8usize {
                            let sm_hi = va[o0 + jb];
                            let mid = va[1024 + o0 + jb] as u32;
                            let lo = va[2048 + o0 + jb] as u32;
                            let sign = ((sm_hi >> 7) & 1) as u32;
                            let mant23 = (((sm_hi & 0x7F) as u32) << 16) | (mid << 8) | lo;
                            let de_lo2 = (cw >> ((g & 1) * 16 + jb * 2)) & 0x3;
                            let de_hi1 = (hi1w >> (g * 8 + jb)) & 1;
                            let de3 = (de_hi1 << 2) | de_lo2;
                            let raw32 = prelim1_de3_decode_raw(DtypeCode::F32, e_top, sign, mant23, de3)
                                .ok_or_else(|| "invalid subfmt 24 lane".to_string())?;
                            out[r][base_j + jb] = raw_elem_to_f64(DtypeCode::F32, raw32);
                        }
                    }
                }
            }
        }
        TILE_SUBFMT_PRELIM1_FP8_7B => {
            if hdr.va_slices != 3 || aux.len() < 128 || hdr.scale_fmt != TILE_SCALE_EXP8_16 {
                return Err(format!(
                    "invalid subfmt 25 layout (va_slices={}, aux_len={})",
                    hdr.va_slices,
                    aux.len()
                ));
            }
            for g in 0..4usize {
                let g_pair = g >> 1;
                let sub = g & 1;
                for half in 0..2usize {
                    for r in 0..16usize {
                        let e_top = sc_raw[r];
                        let lane = (half << 4) | r;
                        let base_j = g * 16 + half * 8;
                        let noff = g_pair * 256 + lane * 8 + sub * 4;
                        let nw = u32::from_le_bytes(va[noff..noff + 4].try_into().unwrap());
                        let crumb_off = 512 + lane * 8 + g_pair * 4;
                        let cw = u32::from_le_bytes(va[crumb_off..crumb_off + 4].try_into().unwrap());
                        let hi1w = u32::from_le_bytes(aux[lane * 4..lane * 4 + 4].try_into().unwrap());
                        for jb in 0..8usize {
                            let sm4 = (nw >> (jb * 4)) & 0xF;
                            let sign = (sm4 >> 3) & 1;
                            let mant3 = sm4 & 0x7;
                            let de_lo2 = (cw >> (sub * 16 + jb * 2)) & 0x3;
                            let de_hi1 = (hi1w >> (g * 8 + jb)) & 1;
                            let de3 = (de_hi1 << 2) | de_lo2;
                            let raw8 = prelim1_de3_decode_raw(DtypeCode::F8E4M3, e_top, sign, mant3, de3)
                                .ok_or_else(|| "invalid subfmt 25 lane".to_string())?;
                            out[r][base_j + jb] = raw_elem_to_f64(DtypeCode::F8E4M3, raw8);
                        }
                    }
                }
            }
        }
        _ => return Err(format!("unsupported V3 swizzled tile subfmt {}", hdr.subfmt)),
    }
    Ok(out)
}

/// Decode every `[16 x 64]` tile in a `PLANE_FLAG_SWIZZLED_EV_OD` plane and accumulate its 16 rows
/// into `h64_buf` (`is_h64 == true`) or `nat_f64` (`is_h64 == false`), returning `blks_per_row`.
///
/// Used by: `crate::codec::cascade_selector::decode_tcas_v3_inner`.
/// Calls: `parse_swizzled_tile_plane_header`, `decode_swizzled_tile_rows_f64`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_swizzled_tile_plane_blocks(
    pslice: &[u8],
    e: &V3PlaneEntry,
    native_dtype: DtypeCode,
    elem_dtype: DtypeCode,
    is_h64: bool,
    num_blocks: usize,
    h64_buf: &mut [[f64; 64]],
    h64_used: &mut [bool],
    nat_f64: &mut [f64],
    nat_f64_written: &mut [bool],
    _out_bytes: &mut [u8],
) -> Result<usize, String> {
    let hdr = parse_swizzled_tile_plane_header(pslice)?;
    let tcount = hdr.tile_count as usize;
    let bpr = (hdr.blks_per_row as usize).max(1);
    let indexed = (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0 && hdr.idx_offset > 0;
    if indexed && (hdr.idx_offset as usize) + tcount * 4 > pslice.len() {
        return Err("V3 swizzled tile idx_offset out of bounds".to_string());
    }

    for t_idx in 0..tcount {
        let tile_id = if indexed {
            let io = (hdr.idx_offset as usize) + t_idx * 4;
            u32::from_le_bytes(pslice[io..io + 4].try_into().unwrap()) as usize
        } else {
            t_idx
        };
        let tile_m = tile_id / bpr;
        let col_blk = tile_id % bpr;
        let rows_f64 =
            decode_swizzled_tile_rows_f64(pslice, &hdr, t_idx, native_dtype, elem_dtype)?;
        for r in 0..16 {
            let blk_id = (tile_m * 16 + r) * bpr + col_blk;
            if blk_id >= num_blocks {
                return Err("V3 swizzled tile blk_id out of bounds".to_string());
            }
            if is_h64 {
                for j in 0..64 {
                    h64_buf[blk_id][j] += rows_f64[r][j];
                }
                h64_used[blk_id] = true;
            } else {
                let base = blk_id * 64;
                if !nat_f64_written[blk_id] {
                    nat_f64[base..base + 64].copy_from_slice(&rows_f64[r]);
                    nat_f64_written[blk_id] = true;
                } else {
                    for j in 0..64 {
                        nat_f64[base + j] += rows_f64[r][j];
                    }
                }
            }
        }
    }
    Ok(bpr)
}

// ============================================================================
// Canonical `0..K` Offline Matrix-Core Pre-Swizzlers for `GPTQ`/`AWQ`,
// `NVFP4`, `FP8`, and `INT8` (`stored_bytes <= native_bytes`)
// ============================================================================

/// Pre-evaluate and pre-swizzle `4`-bit group-quantized `GPTQ` or `AWQ` weights (`normalized_qweight_u8`
/// in `[m_rows, k_cols / 2]` nibble order) alongside `.scales`, optional `.qzeros` (`+1` unpacked offline
/// when `is_gptq_plus1 == true`), and optional `.g_idx` (`desc_act` column-to-group mapping) into canonical
/// `0..K` `[16 x 64]` Matrix-Core tiles (`subfmt 14` compact affine `INT4` when `64`-column groups are
/// uniform, or exact `BF16`/`FP16`-aligned `subfmt 20`/`12`/`21` when `g_idx` varies within `64` columns)
/// plus `256`-byte-aligned `PLANE_ID_GPU_EXEC_META`, enforcing `stored_bytes <= native_bytes` (`0` runtime
/// `6x-8x` `subfmt 13/17` expansion, `0` runtime `g_idx` sorting, `0` runtime `qzeros + 1` unpacking).
///
/// Used by: `crate::packaging::safetensors_io` (`GPTQ`/`AWQ` offline checkpoint quantizer) and integration tests.
/// Calls: `unpack_int4_qzeros_with_offset`, `pack_va_wmma_iu4_dense_tile`, `pack_f32_affine_16_scales`,
/// `try_attach_gpu_exec_meta_to_payload`, `encode_v3_swizzled_wave32_grid`.
#[allow(clippy::too_many_arguments)]
pub fn encode_canonical_gptq_awq_matrix_core(
    normalized_qweight_u8: &[u8],
    scales_bytes: &[u8],
    scale_dtype: DtypeCode,
    qzeros_bytes: Option<&[u8]>,
    is_gptq_plus1: bool,
    g_idx_i32: Option<&[u32]>,
    group_size: usize,
    m_rows: usize,
    k_cols: usize,
    scales_k_major: bool,
    disabled_dtypes: DisabledDtypesMask,
    downstream_alpha: f32,
) -> Result<TcasV3Encoded, String> {
    let gs = group_size.max(1);
    let row_nib_bytes = k_cols.div_ceil(2);
    if normalized_qweight_u8.len() < m_rows * row_nib_bytes {
        return Err(format!(
            "GPTQ/AWQ normalized_qweight_u8 too short: {} < {}",
            normalized_qweight_u8.len(),
            m_rows * row_nib_bytes
        ));
    }
    if let Some(gi) = g_idx_i32 {
        if gi.len() < k_cols {
            return Err(format!(
                "GPTQ g_idx length {} < k_cols {}",
                gi.len(),
                k_cols
            ));
        }
    }
    let num_groups = k_cols.div_ceil(gs).max(1);
    let sc_ew = scale_dtype.elem_byte_width().max(1);
    if scales_bytes.len() < m_rows * num_groups * sc_ew {
        return Err(format!(
            "GPTQ/AWQ scales_bytes too short: {} < {}",
            scales_bytes.len(),
            m_rows * num_groups * sc_ew
        ));
    }
    let unpacked_qz: Option<Vec<u8>> =
        qzeros_bytes.map(|qz| unpack_int4_qzeros_with_offset(qz, is_gptq_plus1));
    let read_group_scale = |row: usize, grp: usize| -> f32 {
        let idx = if scales_k_major {
            grp * m_rows + row
        } else {
            row * num_groups + grp
        };
        let raw = read_raw_elem_u64(scale_dtype, scales_bytes, idx);
        raw_elem_to_f64(scale_dtype, raw) as f32
    };
    let read_group_zp = |row: usize, grp: usize| -> i32 {
        if let Some(ref uqz) = unpacked_qz {
            let idx = if scales_k_major {
                let m_aligned = m_rows.div_ceil(8) * 8;
                grp * m_aligned + row
            } else {
                let g_aligned = num_groups.div_ceil(8) * 8;
                row * g_aligned + grp
            };
            uqz.get(idx).copied().unwrap_or(8) as i32
        } else {
            8
        }
    };
    let group_of_col = |col: usize| -> usize {
        if let Some(gi) = g_idx_i32 {
            (gi[col].max(0) as usize).min(num_groups - 1)
        } else {
            (col / gs).min(num_groups - 1)
        }
    };

    let tiles_m = m_rows.max(1).div_ceil(16);
    let tiles_k = k_cols.max(1).div_ceil(64);
    let total_tiles = tiles_m * tiles_k;
    let uniform_64_groups = (0..tiles_k).all(|cb| {
        let k0 = cb * 64;
        let k1 = (k0 + 64).min(k_cols);
        if k0 >= k1 {
            return true;
        }
        let g0 = group_of_col(k0);
        (k0 + 1..k1).all(|c| group_of_col(c) == g0)
    });

    let raw_bundle_bytes = normalized_qweight_u8.len()
        + scales_bytes.len()
        + qzeros_bytes.map_or(0, |z| z.len())
        + g_idx_i32.map_or(0, |g| g.len() * 4);
    let aligned_16b_bytes = m_rows * k_cols * 2;
    let max_allowed_bytes = raw_bundle_bytes.max(aligned_16b_bytes);

    // Path A: Uniform 64-column groups -> emit uniform `T1` `2:4 Sparse INT4` (`subfmt 1`, `448 B/tile`,
    // `1,531.0 TOPS`, `MC_CALL_FAM_SPARSE`) ONLY when ALL nonzero tiles fit symmetric (`zp == 8`) `2:4`
    // sparsity (`1` single launch, `0` cross-family split / `MC_CALL_ACCUMULATE`); otherwise emit uniform
    // `subfmt 14` (`TILE_SUBFMT_T2_ASYM_AFFINE_IU4`, `640 B/tile`, `MC_CALL_FAM_DIRECT`) across all nonzero tiles.
    if uniform_64_groups
        && (disabled_dtypes.allows_sparse_int4() || disabled_dtypes.allows_dense_int4())
    {
        let mut can_all_sparse = disabled_dtypes.allows_sparse_int4();
        let mut nonzero_tids: Vec<u32> = Vec::with_capacity(total_tiles);
        let mut sparse_tiles: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::new();
        let mut dense_tiles: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        let mut stats = TopsTierV3Stats::default();
        stats.native_bytes = max_allowed_bytes as u64;
        let mut tier_mask = 0u8;
        let mut path_a_ok = true;

        for tid in 0..total_tiles {
            let tm = tid / tiles_k;
            let cb = tid % tiles_k;
            let k0 = cb * 64;
            let grp = if k0 < k_cols { group_of_col(k0) } else { 0 };
            let mut nibs_64 = [[0u8; 64]; 16];
            let mut signed_64 = [[0i8; 64]; 16];
            let mut sc16 = [1.0f32; 16];
            let mut zp_eff16 = [0.0f32; 16];
            let mut all_zero = true;
            let mut sym_zp8 = true;

            for r in 0..16 {
                let rg = tm * 16 + r;
                if rg >= m_rows {
                    sc16[r] = 0.0;
                    zp_eff16[r] = 0.0;
                    continue;
                }
                let sc = read_group_scale(rg, grp);
                let zp = read_group_zp(rg, grp);
                if zp != 8 && sc != 0.0 {
                    sym_zp8 = false;
                }
                sc16[r] = sc;
                zp_eff16[r] = ((8 - zp) as f64 * (sc as f64)) as f32;
                for j in 0..64 {
                    let col = k0 + j;
                    if col >= k_cols {
                        let pad_q = (zp - 8).clamp(-8, 7) as i8;
                        nibs_64[r][j] = (pad_q as u8) & 0xF;
                    } else {
                        let byte = normalized_qweight_u8[rg * row_nib_bytes + (col >> 1)];
                        let u4 = if (col & 1) == 0 { byte & 0xF } else { byte >> 4 } as i32;
                        if u4 != zp && sc != 0.0 {
                            all_zero = false;
                        }
                        let q_i4 = (u4 - 8) as i8;
                        signed_64[r][j] = if sc == 0.0 { 0 } else { q_i4 };
                        nibs_64[r][j] = (q_i4 as u8) & 0xF;
                    }
                }
            }
            if all_zero {
                tier_mask |= 1 << (TopsTierV3::T0Zero as u8);
                for _ in 0..16 {
                    stats.record_block(TopsTierV3::T0Zero, 64, 0, false);
                }
                continue;
            }

            if can_all_sparse {
                let mut sp_opt: Option<(Vec<u8>, Vec<u8>, Vec<u8>)> = None;
                if sym_zp8 {
                    let mut is_sp = true;
                    let mut nibs_32 = [[0u8; 32]; 16];
                    let mut sels_16 = [[0u8; 16]; 16];
                    for r in 0..16 {
                        for q in 0..16 {
                            let qb = q * 4;
                            let active = [
                                signed_64[r][qb] != 0,
                                signed_64[r][qb + 1] != 0,
                                signed_64[r][qb + 2] != 0,
                                signed_64[r][qb + 3] != 0,
                            ];
                            let Some((sel, l0, l1)) = select_exact_2of4_pair_quad(active) else {
                                is_sp = false;
                                break;
                            };
                            sels_16[r][q] = sel;
                            nibs_32[r][q * 2] = (signed_64[r][qb + l0] as u8) & 0xF;
                            nibs_32[r][q * 2 + 1] = (signed_64[r][qb + l1] as u8) & 0xF;
                        }
                        if !is_sp {
                            break;
                        }
                    }
                    if is_sp {
                        let (va_sp, aux_sp) = pack_va_swmmac_iu4_2of4_tile(&nibs_32, &sels_16);
                        sp_opt = Some((va_sp, aux_sp, pack_f32_16_scales(&sc16)));
                    }
                }
                if let Some(sp_tuple) = sp_opt {
                    sparse_tiles.push(sp_tuple);
                } else {
                    can_all_sparse = false;
                    sparse_tiles.clear();
                }
            }

            if !can_all_sparse && !disabled_dtypes.allows_dense_int4() {
                path_a_ok = false;
                break;
            }
            if disabled_dtypes.allows_dense_int4() {
                dense_tiles.push((
                    pack_va_wmma_iu4_dense_tile(&nibs_64),
                    pack_f32_affine_16_scales(&sc16, &zp_eff16),
                ));
            }
            nonzero_tids.push(tid as u32);
        }

        if path_a_ok {
            let use_uniform_sp1 = can_all_sparse && !sparse_tiles.is_empty();
            let mut planes: Vec<PlaneBuild> = Vec::new();
            if use_uniform_sp1 {
                let scount = sparse_tiles.len();
                tier_mask |= 1 << (TopsTierV3::T1Sparse2of4 as u8);
                for _ in 0..(scount * 16) {
                    stats.record_block(TopsTierV3::T1Sparse2of4, 64, 28, false);
                }
                let indexed = scount < total_tiles;
                let va_offset = 256usize;
                let va_len = scount * 256;
                let aux_offset = va_offset + va_len;
                let aux_len = scount * 128;
                let scale_offset = aux_offset + aux_len;
                let scale_len = scount * 64;
                let idx_offset = if indexed { scale_offset + scale_len } else { 0 };
                let shdr = SwizzledTilePlaneHeader {
                    magic: V3_TILE_PLANE_MAGIC,
                    subfmt: TILE_SUBFMT_T1_SWMMAC_IU4_2OF4,
                    scale_fmt: TILE_SCALE_F32_16,
                    va_slices: 1,
                    aux_stride_64: 2,
                    tile_count: scount as u32,
                    blks_per_row: tiles_k as u32,
                    va_offset: va_offset as u32,
                    scale_offset: scale_offset as u32,
                    aux_offset: aux_offset as u32,
                    idx_offset: idx_offset as u32,
                };
                let mut pdata = Vec::with_capacity(
                    scale_offset + scale_len + if indexed { scount * 4 } else { 0 },
                );
                pdata.extend_from_slice(bytemuck::bytes_of(&shdr));
                pdata.resize(va_offset, 0u8);
                write_swizzled_plane_logical_dims(&mut pdata, m_rows as u32, k_cols as u32);
                for (va, _, _) in &sparse_tiles {
                    pdata.extend_from_slice(va);
                }
                for (_, aux, _) in &sparse_tiles {
                    pdata.extend_from_slice(aux);
                }
                for (_, _, sc) in &sparse_tiles {
                    pdata.extend_from_slice(sc);
                }
                if indexed {
                    for &tid in &nonzero_tids {
                        pdata.extend_from_slice(&tid.to_le_bytes());
                    }
                }
                planes.push(PlaneBuild {
                    tier_id: TopsTierV3::T1Sparse2of4 as u8,
                    plane_flags: PLANE_FLAG_SWIZZLED_EV_OD
                        | if indexed { PLANE_FLAG_INDEXED_BLOCKS } else { 0 },
                    elem_dtype: DtypeCode::I4 as u8,
                    encoding: ENC_SPARSE_2OF4,
                    elem_count: (scount * 1024) as u32,
                    data: pdata,
                });
            } else if !dense_tiles.is_empty() {
                let tcount = dense_tiles.len();
                tier_mask |= 1 << (TopsTierV3::T2H64Slice1OrFp4 as u8);
                for _ in 0..(tcount * 16) {
                    stats.record_block(TopsTierV3::T2H64Slice1OrFp4, 64, 40, false);
                }
                let indexed = tcount < total_tiles;
                let va_offset = 256usize;
                let va_len = tcount * 512;
                let scale_offset = va_offset + va_len;
                let scale_len = tcount * 128;
                let idx_offset = if indexed { scale_offset + scale_len } else { 0 };
                let shdr = SwizzledTilePlaneHeader {
                    magic: V3_TILE_PLANE_MAGIC,
                    subfmt: TILE_SUBFMT_T2_ASYM_AFFINE_IU4,
                    scale_fmt: TILE_SCALE_F32_AFFINE_16,
                    va_slices: 2,
                    aux_stride_64: 0,
                    tile_count: tcount as u32,
                    blks_per_row: tiles_k as u32,
                    va_offset: va_offset as u32,
                    scale_offset: scale_offset as u32,
                    aux_offset: (va_offset + va_len) as u32,
                    idx_offset: idx_offset as u32,
                };
                let mut pdata = Vec::with_capacity(
                    scale_offset + scale_len + if indexed { tcount * 4 } else { 0 },
                );
                pdata.extend_from_slice(bytemuck::bytes_of(&shdr));
                pdata.resize(va_offset, 0u8);
                write_swizzled_plane_logical_dims(&mut pdata, m_rows as u32, k_cols as u32);
                for (va, _) in &dense_tiles {
                    pdata.extend_from_slice(va);
                }
                for (_, sc) in &dense_tiles {
                    pdata.extend_from_slice(sc);
                }
                if indexed {
                    for &tid in &nonzero_tids {
                        pdata.extend_from_slice(&tid.to_le_bytes());
                    }
                }
                planes.push(PlaneBuild {
                    tier_id: TopsTierV3::T2H64Slice1OrFp4 as u8,
                    plane_flags: PLANE_FLAG_SWIZZLED_EV_OD
                        | if indexed { PLANE_FLAG_INDEXED_BLOCKS } else { 0 },
                    elem_dtype: DtypeCode::I4 as u8,
                    encoding: ENC_MULTI_SLICE_INT4,
                    elem_count: (tcount * 1024) as u32,
                    data: pdata,
                });
            }
            let tag_fmt = if planes.is_empty() {
                0
            } else if use_uniform_sp1 && sparse_tiles.len() == total_tiles {
                (TopsTierV3::T1Sparse2of4 as u16) << 4
            } else if !use_uniform_sp1 && dense_tiles.len() == total_tiles {
                (TopsTierV3::T2H64Slice1OrFp4 as u16) << 4
            } else {
                0x0002
            };
            let mut payload = assemble_v3_payload(64, tag_fmt, planes);
            let target_dt = if scale_dtype == DtypeCode::F16 {
                DtypeCode::F16
            } else {
                DtypeCode::BF16
            };
            let mut desc = TensorRuntimeDesc {
                magic_ver: LSI4_DESC_MAGIC_V3,
                role: crate::codec::descriptor_types::TensorRole::LinearWeight2D as u8,
                native_dtype: target_dt as u8,
                transform_kind: TransformKind::None as u8,
                encoding_variant: EncodingVariant::AsymAffineInt4 as u8,
                accuracy_mode: AccuracyMode::OutputReferredBH7 as u8,
                residency_hint: ResidencyHint::Auto as u8,
                flags: DESC_FLAG_EV_OD_SINGLEBUF,
                tier_mask,
                basis_flags: BasisFlags::Natural as u8,
                dispersion_mod_b: 0,
                m_rows: m_rows.max(1) as u32,
                k_cols: k_cols as u32,
                num_experts: 1,
                disabled_dtypes_mask: disabled_dtypes.0,
                sign_seed_u64: 0,
                tensor_scale_s2: 1.0,
                post_scale_f32: 1.0,
                input_scale_f32: 1.0,
                downstream_alpha_f32: downstream_alpha,
                planes_byte_len: payload.len() as u64,
            };
            let extra = GpuExecMetaExtraInputs {
                canon_qzeros_p1: unpacked_qz.as_deref(),
                canon_group_size: gs as u32,
                ..Default::default()
            };
            if let Some(with_meta) = try_attach_gpu_exec_meta_to_payload(
                &payload,
                &desc,
                target_dt as u8,
                m_rows,
                k_cols,
                max_allowed_bytes + 1,
                false,
                &extra,
            )? {
                payload = with_meta;
            }
            if payload.len() <= max_allowed_bytes {
                stats.stored_bytes = payload.len() as u64;
                desc.planes_byte_len = payload.len() as u64;
                let legacy_stats = stats.to_legacy_stats(false);
                return Ok(TcasV3Encoded {
                    desc,
                    payload: payload.clone(),
                    tier_stats: stats,
                    legacy_tier_stats: legacy_stats,
                    passthrough_preferred: false,
                    plane_a_bytes_est: payload.len() as u64,
                });
            }
        }
    }

    // Path B: Arbitrary `g_idx` (`desc_act = true`) or `group_size < 64` -> canonical `0..K`
    // `BF16`/`FP16`-aligned `subfmt 20`/`12`/`21` Matrix-Core tiles (`stored_bytes <= 2 * M * K`).
    let target_dt = if scale_dtype == DtypeCode::F16 {
        DtypeCode::F16
    } else {
        DtypeCode::BF16
    };
    let mut aligned_bytes = Vec::with_capacity(aligned_16b_bytes);
    for r in 0..m_rows {
        for c in 0..k_cols {
            let byte = normalized_qweight_u8[r * row_nib_bytes + (c >> 1)];
            let u4 = if (c & 1) == 0 { byte & 0xF } else { byte >> 4 } as i32;
            let grp = group_of_col(c);
            let sc = read_group_scale(r, grp) as f64;
            let zp = read_group_zp(r, grp);
            let val = ((u4 - zp) as f64) * sc;
            let raw = f64_to_nearest_raw_elem(target_dt, val);
            push_raw_elem_le(target_dt, raw, &mut aligned_bytes);
        }
    }
    let spec = TcasV3EncodeSpec {
        native_dtype: target_dt,
        activation_dtype: target_dt as u8,
        role: crate::codec::descriptor_types::TensorRole::LinearWeight2D,
        m_rows: m_rows.max(1) as u32,
        k_cols: k_cols as u32,
        num_experts: 1,
        accuracy_mode: AccuracyMode::OutputReferredBH7,
        disabled_dtypes,
        bitwise_strict: false,
        transform_kind: None,
        downstream_alpha,
        optional_group_size: gs as u32,
        ..Default::default()
    };
    encode_v3_swizzled_wave32_grid(
        &spec,
        AccuracyMode::OutputReferredBH7,
        &aligned_bytes,
        &aligned_bytes,
        m_rows,
        k_cols,
    )
}

/// Pre-swizzle micro-scaled `NVFP4` (`packed_e2m1_u8` `[m_rows, k_cols / 2]` + `ue4m3_scales_u8`
/// `[m_rows, k_cols / 16]` + optional `weight_global_scale` folded as `1 / weight_global_scale` into
/// `tensor_scale_s2` and `Lsi4GpuExecMeta.tensor_post_scale`) into canonical `0..K` Matrix-Core tiles
/// (`subfmt 1` / `subfmt 8`) with `stored_bytes <= native_bytes`, strictly enforcing `disabled_dtypes.allows_fp4()`
/// (default `DISABLE_FP4` returns `passthrough_preferred = true` with zero `FP4` planes).
///
/// Used by: `crate::packaging::safetensors_io` (`NVFP4` offline checkpoint quantizer) and integration tests.
/// Calls: `encode_v3_swizzled_wave32_grid`.
pub fn encode_canonical_nvfp4_matrix_core(
    packed_e2m1_u8: &[u8],
    ue4m3_scales_u8: &[u8],
    weight_global_scale: Option<f32>,
    m_rows: usize,
    k_cols: usize,
    disabled_dtypes: DisabledDtypesMask,
    downstream_alpha: f32,
) -> Result<TcasV3Encoded, String> {
    let s2 = match weight_global_scale {
        Some(wgs) if wgs != 0.0 && wgs.is_finite() => 1.0f32 / wgs,
        _ => 1.0f32,
    };
    let companion_flags = DESC_FLAG_HAS_SCALE
        | if weight_global_scale.is_some() {
            DESC_FLAG_HAS_SCALE2
        } else {
            0
        };
    let mut bundle_ref = Vec::with_capacity(packed_e2m1_u8.len() + ue4m3_scales_u8.len());
    bundle_ref.extend_from_slice(packed_e2m1_u8);
    bundle_ref.extend_from_slice(ue4m3_scales_u8);

    let spec = TcasV3EncodeSpec {
        native_dtype: DtypeCode::Nvfp4,
        activation_dtype: DtypeCode::BF16 as u8,
        role: crate::codec::descriptor_types::TensorRole::LinearWeight2D,
        m_rows: m_rows.max(1) as u32,
        k_cols: k_cols as u32,
        num_experts: 1,
        accuracy_mode: AccuracyMode::OutputReferredBH7,
        disabled_dtypes,
        bitwise_strict: false,
        transform_kind: None,
        tensor_scale_s2: s2,
        downstream_alpha,
        companion_flags,
        optional_scales_bytes: if disabled_dtypes.allows_fp4() && !ue4m3_scales_u8.is_empty() {
            Some(ue4m3_scales_u8.to_vec())
        } else {
            None
        },
        optional_scales_dtype: Some(DtypeCode::F8E4M3),
        optional_group_size: 16,
        ..Default::default()
    };
    encode_v3_swizzled_wave32_grid(
        &spec,
        AccuracyMode::OutputReferredBH7,
        packed_e2m1_u8,
        if disabled_dtypes.allows_fp4() && !ue4m3_scales_u8.is_empty() {
            &bundle_ref
        } else {
            packed_e2m1_u8
        },
        m_rows,
        k_cols,
    )
}

/// Pre-evaluate and pre-swizzle `8`-bit floating-point (`F8E4M3` or `F8E5M2`) weights alongside optional
/// `2D` block `weight_scale_inv` (`[ceil(m_rows / block_n), ceil(k_cols / block_k)]` `F32`) or per-row
/// scales into canonical `0..K` `[16 x 64]` Matrix-Core tiles (`stored_bytes <= native_bytes`).
///
/// Used by: `crate::packaging::safetensors_io` (`FP8` offline checkpoint quantizer) and integration tests.
/// Calls: `raw_elem_to_f64`, `f64_to_nearest_raw_elem`, `push_raw_elem_le`, `encode_v3_swizzled_wave32_grid`.
#[allow(clippy::too_many_arguments)]
pub fn encode_canonical_fp8_matrix_core(
    fp8_bytes: &[u8],
    fp8_dtype: DtypeCode,
    scale_f32: Option<&[f32]>,
    block_n: usize,
    block_k: usize,
    m_rows: usize,
    k_cols: usize,
    disabled_dtypes: DisabledDtypesMask,
    downstream_alpha: f32,
) -> Result<TcasV3Encoded, String> {
    if !matches!(fp8_dtype, DtypeCode::F8E4M3 | DtypeCode::F8E5M2) {
        return Err(format!("expected FP8 dtype, got {:?}", fp8_dtype));
    }
    if fp8_bytes.len() < m_rows * k_cols {
        return Err("fp8_bytes length smaller than m_rows * k_cols".to_string());
    }
    if let Some(scales) = scale_f32 {
        let bn = block_n.max(1);
        let bk = block_k.max(1);
        let sc_cols = k_cols.div_ceil(bk).max(1);
        let mut bf16_bytes = Vec::with_capacity(m_rows * k_cols * 2);
        for r in 0..m_rows {
            let sr = r / bn;
            for c in 0..k_cols {
                let sc = scales
                    .get(sr * sc_cols + (c / bk))
                    .copied()
                    .unwrap_or(1.0) as f64;
                let vf = raw_elem_to_f64(fp8_dtype, fp8_bytes[r * k_cols + c] as u64) * sc;
                let raw = f64_to_nearest_raw_elem(DtypeCode::BF16, vf);
                push_raw_elem_le(DtypeCode::BF16, raw, &mut bf16_bytes);
            }
        }
        let spec = TcasV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: DtypeCode::BF16 as u8,
            role: crate::codec::descriptor_types::TensorRole::LinearWeight2D,
            m_rows: m_rows.max(1) as u32,
            k_cols: k_cols as u32,
            num_experts: 1,
            accuracy_mode: AccuracyMode::OutputReferredBH7,
            disabled_dtypes,
            downstream_alpha,
            ..Default::default()
        };
        return encode_v3_swizzled_wave32_grid(
            &spec,
            AccuracyMode::OutputReferredBH7,
            &bf16_bytes,
            &bf16_bytes,
            m_rows,
            k_cols,
        );
    }
    let spec = TcasV3EncodeSpec {
        native_dtype: fp8_dtype,
        activation_dtype: DtypeCode::BF16 as u8,
        role: crate::codec::descriptor_types::TensorRole::LinearWeight2D,
        m_rows: m_rows.max(1) as u32,
        k_cols: k_cols as u32,
        num_experts: 1,
        accuracy_mode: AccuracyMode::OutputReferredBH7,
        disabled_dtypes,
        downstream_alpha,
        ..Default::default()
    };
    encode_v3_swizzled_wave32_grid(
        &spec,
        AccuracyMode::OutputReferredBH7,
        fp8_bytes,
        fp8_bytes,
        m_rows,
        k_cols,
    )
}

/// Pre-swizzle `8`-bit signed integer (`INT8`) weights alongside optional per-row `F32` companion scales
/// into canonical `0..K` `[16 x 64]` Matrix-Core tiles (`subfmt 1/2/5/7` + `PLANE_ID_GPU_EXEC_META`,
/// `stored_bytes <= native_bytes`).
///
/// Used by: `crate::packaging::safetensors_io` (`INT8` offline checkpoint quantizer) and integration tests.
/// Calls: `bytemuck::cast_slice`, `encode_v3_swizzled_wave32_grid`.
pub fn encode_canonical_int8_matrix_core(
    int8_bytes: &[u8],
    row_scales_f32: Option<&[f32]>,
    m_rows: usize,
    k_cols: usize,
    disabled_dtypes: DisabledDtypesMask,
    downstream_alpha: f32,
) -> Result<TcasV3Encoded, String> {
    if int8_bytes.len() < m_rows * k_cols {
        return Err("int8_bytes length smaller than m_rows * k_cols".to_string());
    }
    let sc_bytes_opt = row_scales_f32.map(|s| bytemuck::cast_slice::<f32, u8>(s).to_vec());
    let mut bundle_ref = Vec::with_capacity(int8_bytes.len() + sc_bytes_opt.as_ref().map_or(0, |b| b.len()));
    bundle_ref.extend_from_slice(&int8_bytes[..m_rows * k_cols]);
    if let Some(ref sb) = sc_bytes_opt {
        bundle_ref.extend_from_slice(sb);
    }
    let spec = TcasV3EncodeSpec {
        native_dtype: DtypeCode::I8,
        activation_dtype: DtypeCode::I8 as u8,
        role: crate::codec::descriptor_types::TensorRole::LinearWeight2D,
        m_rows: m_rows.max(1) as u32,
        k_cols: k_cols as u32,
        num_experts: 1,
        accuracy_mode: AccuracyMode::OutputReferredBH7,
        disabled_dtypes,
        downstream_alpha,
        companion_flags: if sc_bytes_opt.is_some() {
            DESC_FLAG_HAS_SCALE
        } else {
            0
        },
        optional_scales_bytes: sc_bytes_opt.clone(),
        optional_scales_dtype: sc_bytes_opt.as_ref().map(|_| DtypeCode::F32),
        ..Default::default()
    };
    encode_v3_swizzled_wave32_grid(
        &spec,
        AccuracyMode::OutputReferredBH7,
        &int8_bytes[..m_rows * k_cols],
        &bundle_ref,
        m_rows,
        k_cols,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::cascade_selector::decode_tcas_v3;
    use crate::codec::descriptor_types::TensorRole;
    use std::time::{Duration, Instant};

    #[test]
    fn test_swizzled_wave32_grid_batch_demotion_and_passthrough_non_quadratic() {
        let m_rows = 4096usize;
        let k_cols = 1024usize;
        let total_elems = m_rows * k_cols;
        let total_tiles = (m_rows / 16) * (k_cols / 64);
        assert_eq!(total_tiles, 4096);

        let spec = TcasV3EncodeSpec {
            native_dtype: DtypeCode::F16,
            activation_dtype: DtypeCode::F16 as u8,
            role: TensorRole::LinearWeight2D,
            m_rows: m_rows as u32,
            k_cols: k_cols as u32,
            num_experts: 1,
            accuracy_mode: AccuracyMode::StrictBitwise,
            disabled_dtypes: DisabledDtypesMask::NONE,
            bitwise_strict: true,
            transform_kind: None,
            ..Default::default()
        };

        // Case 1: 4,096 FP16 tiles with an 8-octave normal dynamic range per row (`exp = 8..=15`)
        // so every tile demotes from promoted 3-limb INT8 to `Preliminary #1` `subfmt 23`
        // (`1,808` bytes < `2,048` native bytes), triggering O(total_tiles) batch demotion.
        let mut demote_raw = Vec::with_capacity(total_elems * 2);
        for r in 0..m_rows {
            for c in 0..k_cols {
                let j = c & 63;
                let exp: u16 = 8 + ((j as u16) % 8);
                let mant: u16 = (((r * 131 + c * 17) as u16) & 0x03FE) | 1;
                let sign: u16 = (((r ^ c) & 1) as u16) << 15;
                let bits: u16 = sign | (exp << 10) | mant;
                demote_raw.extend_from_slice(&bits.to_le_bytes());
            }
        }

        let max_allowed = if cfg!(debug_assertions) {
            Duration::from_millis(5000)
        } else {
            Duration::from_millis(500)
        };

        let t0 = Instant::now();
        let enc = encode_v3_swizzled_wave32_grid(
            &spec,
            AccuracyMode::StrictBitwise,
            &demote_raw,
            &demote_raw,
            m_rows,
            k_cols,
        )
        .expect("batch demotion encode failed");
        let elapsed_demote = t0.elapsed();
        assert!(
            elapsed_demote < max_allowed,
            "4,096-tile batch demotion took {:?} (limit {:?})",
            elapsed_demote,
            max_allowed
        );
        assert!(
            !enc.passthrough_preferred && enc.payload.len() < demote_raw.len(),
            "expected quantized payload < native_bytes ({} vs {})",
            enc.payload.len(),
            demote_raw.len()
        );

        let mut decoded = Vec::new();
        decode_tcas_v3(&enc.desc, &enc.payload, &mut decoded)
            .expect("batch demotion decode failed");
        assert_eq!(decoded, demote_raw);

        // Case 2: 4,096 FP16 tiles with 12-octave row dynamic range (`exp = 3..=15`) exceeding the
        // 11-octave `1,984`-byte dyadic window so `max_possible_savings == 0` triggers immediate
        // zero-rebuild passthrough bailout with exact lossless roundtrip.
        let mut passthrough_raw = Vec::with_capacity(total_elems * 2);
        for r in 0..m_rows {
            for c in 0..k_cols {
                let j = c & 63;
                let exp: u16 = if j == 0 {
                    15
                } else if j == 1 {
                    3
                } else {
                    7 + ((j as u16) % 9)
                };
                let mant: u16 = (((r * 73 + c * 29) as u16) & 0x03FE) | 1;
                let sign: u16 = (((r + c) & 1) as u16) << 15;
                let bits: u16 = sign | (exp << 10) | mant;
                passthrough_raw.extend_from_slice(&bits.to_le_bytes());
            }
        }

        let t1 = Instant::now();
        let pt_enc = encode_v3_swizzled_wave32_grid(
            &spec,
            AccuracyMode::StrictBitwise,
            &passthrough_raw,
            &passthrough_raw,
            m_rows,
            k_cols,
        )
        .expect("early passthrough bailout encode failed");
        let elapsed_pt = t1.elapsed();
        assert!(
            elapsed_pt < max_allowed,
            "4,096-tile passthrough bailout took {:?} (limit {:?})",
            elapsed_pt,
            max_allowed
        );
        assert!(pt_enc.passthrough_preferred);

        let mut pt_decoded = Vec::new();
        decode_tcas_v3(&pt_enc.desc, &pt_enc.payload, &mut pt_decoded)
            .expect("passthrough decode failed");
        assert_eq!(pt_decoded, passthrough_raw);
    }

    #[test]
    fn test_tops_first_cascade_priority_order_all_tiers() {
        use crate::codec::descriptor_types::{
            parse_v3_payload_directory, LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS,
        };
        use crate::codec::gpu_execution_metadata::parse_gpu_exec_meta_from_payload;
        use crate::common::gpu_abi_layout::v3_plane_slice;

        // 1. Verify NVFP4 routes to `subfmt 8` (`T2H64Slice1OrFp4`) on dense non-sparse E2M1 quads
        //    (4 all-zero tiles give headroom over the plane header so strict `< native_bytes` holds).
        let nvfp4_m = 64usize;
        let nvfp4_k = 256usize;
        let mut nvfp4_raw = vec![0x21u8; nvfp4_m * (nvfp4_k / 2)];
        // First tile-row (`r < 16`, 4 tiles) zero (`T0Zero`), remaining 12 tiles dense E2M1 (`0x1`/`0x2`).
        for r in 0..16 {
            let row_off = r * (nvfp4_k / 2);
            for b in &mut nvfp4_raw[row_off..row_off + (nvfp4_k / 2)] {
                *b = 0x00;
            }
        }
        let nvfp4_enc = encode_v3_swizzled_wave32_grid(
            &TcasV3EncodeSpec {
                native_dtype: DtypeCode::Nvfp4,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::LinearWeight2D,
                m_rows: nvfp4_m as u32,
                k_cols: nvfp4_k as u32,
                bitwise_strict: true,
                ..Default::default()
            },
            AccuracyMode::StrictBitwise,
            &nvfp4_raw,
            &nvfp4_raw,
            nvfp4_m,
            nvfp4_k,
        )
        .expect("NVFP4 encode failed");
        assert!(
            !nvfp4_enc.passthrough_preferred && nvfp4_enc.payload.len() < nvfp4_raw.len(),
            "expected NVFP4 strict shrink: {} vs {}",
            nvfp4_enc.payload.len(),
            nvfp4_raw.len()
        );
        assert_eq!(
            nvfp4_enc.tier_stats.tier_elements[TopsTierV3::T0Zero as usize],
            4 * 1024
        );
        assert_eq!(
            nvfp4_enc.tier_stats.tier_elements[TopsTierV3::T2H64Slice1OrFp4 as usize],
            12 * 1024
        );
        let (_, nv_ents) = parse_v3_payload_directory(&nvfp4_enc.payload).unwrap();
        let nv_subfmts: Vec<u8> = nv_ents
            .iter()
            .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0)
            .map(|e| {
                parse_swizzled_tile_plane_header(v3_plane_slice(&nvfp4_enc.payload, e).unwrap())
                    .unwrap()
                    .subfmt
            })
            .collect();
        assert_eq!(nv_subfmts, vec![TILE_SUBFMT_T2_NVFP4_WMMA_IU8]);
        let mut nv_dec = Vec::new();
        decode_tcas_v3(&nvfp4_enc.desc, &nvfp4_enc.payload, &mut nv_dec)
            .expect("NVFP4 decode failed");
        assert_eq!(nv_dec, nvfp4_raw);

        // 2. Build a `64`-tile (`[128 x 512]`) BF16 tensor exercising every TOPS-first cascade tier:
        //    tile 0 -> T0Zero; tile 1 -> T1Sparse2of4 (subfmt 1); tile 2 -> INT4 (subfmt 2);
        //    tile 3 -> INT8 (subfmt 7); tile 4 -> subfmt 22 with exact `24` `-0.0` lanes;
        //    tile 5 -> subfmt 22 with `24` out-of-window normal outliers;
        //    tiles 6..63 -> subfmt 21 (`1,552 B`, `25 <= 32` outliers across 10 octaves).
        let m_rows = 128usize;
        let k_cols = 512usize;
        let blks_per_row = k_cols / 64;
        let mut bf16_raw = vec![0u8; m_rows * k_cols * 2];
        let set_bf16 = |buf: &mut [u8], r: usize, c: usize, bits: u16| {
            let off = (r * k_cols + c) * 2;
            buf[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        };
        let f_bf16 = |v: f32| -> u16 { f32_to_bf16_bits_rne_nan_safe(v) };

        for r in 0..m_rows {
            let tm = r / 16;
            let row_m = r % 16;
            for c in 0..k_cols {
                let cb = c / 64;
                let j = c % 64;
                let tile_id = tm * blks_per_row + cb;
                let bits = match tile_id {
                    0 => 0x0000u16,
                    1 => match j & 3 {
                        0 => f_bf16(3.0),
                        1 => f_bf16(-5.0),
                        _ => 0x0000u16,
                    },
                    2 => {
                        let iv = ((j as i32) & 7) - 4;
                        f_bf16(if iv == 0 { 1.0 } else { iv as f32 })
                    }
                    3 => {
                        let iv = 100 + (((row_m * 7 + j) % 25) as i32);
                        f_bf16(iv as f32)
                    }
                    4 => {
                        // Exact boundary: 24 negative-zero lanes (`tile_neg_zeros.len() == 24`)
                        // across an 8-octave normal window (`exp = 120..=127`) must still select `subfmt 22`.
                        if row_m == 0 && j < 24 {
                            0x8000u16
                        } else {
                            let exp: u16 = 120 + ((j as u16) % 8);
                            let mant: u16 = (((row_m * 11 + j * 3) as u16) & 0x7E) | 1;
                            (((row_m ^ j) as u16 & 1) << 15) | (exp << 7) | mant
                        }
                    }
                    5 => {
                        // Exact boundary: 24 out-of-8-octave outliers + 0 negative zeros -> `subfmt 22`.
                        if row_m == 0 && j < 24 {
                            ((j as u16 & 1) << 15) | (105u16 << 7) | (((j * 5 + 3) as u16) & 0x7F)
                        } else {
                            let exp: u16 = 120 + ((j as u16) % 8);
                            let mant: u16 = (((row_m * 13 + j * 5) as u16) & 0x7E) | 1;
                            (((row_m + j) as u16 & 1) << 15) | (exp << 7) | mant
                        }
                    }
                    _ => {
                        // 25 outliers outside 8 octaves (> 24 cap) but inside 15 octaves -> `subfmt 21`.
                        let flat_in_tile = row_m * 64 + j;
                        if flat_in_tile < 25 {
                            ((j as u16 & 1) << 15) | (115u16 << 7) | (((j * 7 + 1) as u16) & 0x7F)
                        } else {
                            let exp: u16 = 120 + ((j as u16) % 8);
                            let mant: u16 = (((row_m * 17 + j * 9) as u16) & 0x7E) | 1;
                            (((row_m ^ j) as u16 & 1) << 15) | (exp << 7) | mant
                        }
                    }
                };
                set_bf16(&mut bf16_raw, r, c, bits);
            }
        }

        let enc = encode_v3_swizzled_wave32_grid(
            &TcasV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::LinearWeight2D,
                m_rows: m_rows as u32,
                k_cols: k_cols as u32,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                ..Default::default()
            },
            AccuracyMode::StrictBitwise,
            &bf16_raw,
            &bf16_raw,
            m_rows,
            k_cols,
        )
        .expect("cascade priority BF16 encode failed");

        assert!(
            !enc.passthrough_preferred && enc.payload.len() < bf16_raw.len(),
            "expected strict shrink: {} vs {}",
            enc.payload.len(),
            bf16_raw.len()
        );
        assert_eq!(
            enc.tier_stats.tier_elements[TopsTierV3::T0Zero as usize],
            1024,
            "tile 0 must select T0Zero"
        );
        assert_eq!(
            enc.tier_stats.tier_elements[TopsTierV3::T1Sparse2of4 as usize],
            1024,
            "tile 1 must select T1Sparse2of4"
        );
        assert_eq!(
            enc.tier_stats.tier_elements[TopsTierV3::T2H64Slice1OrFp4 as usize],
            1024,
            "tile 2 must select natural INT4"
        );
        assert_eq!(
            enc.tier_stats.tier_elements[TopsTierV3::T4H64DualInt4Or8Bit as usize],
            1024,
            "tile 3 must select natural INT8"
        );
        assert_eq!(
            enc.tier_stats.tier_elements[TopsTierV3::T5Bf16OrFp16 as usize],
            60 * 1024,
            "tiles 4..63 must select BF16 dyadic tier T5"
        );

        let (_, ents) = parse_v3_payload_directory(&enc.payload).unwrap();
        let subfmts: Vec<u8> = ents
            .iter()
            .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0)
            .map(|e| {
                parse_swizzled_tile_plane_header(v3_plane_slice(&enc.payload, e).unwrap())
                    .unwrap()
                    .subfmt
            })
            .collect();
        for expected in [
            TILE_SUBFMT_T1_SWMMAC_IU4_2OF4,
            TILE_SUBFMT_T2_WMMA_IU4_DENSE,
            TILE_SUBFMT_T4_WMMA_IU8_DENSE,
            TILE_SUBFMT_PRELIM1_BF16_11B,
            TILE_SUBFMT_T5_MEMSAVER_SM8_SH4,
        ] {
            assert!(
                subfmts.contains(&expected),
                "missing expected cascade subformat {} in {:?}",
                expected,
                subfmts
            );
        }
        let (_, meta_hdr, _) = parse_gpu_exec_meta_from_payload(&enc.payload)
            .unwrap()
            .expect("missing GPU exec metadata");
        assert_ne!(
            meta_hdr.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS,
            0
        );

        let mut decoded = Vec::new();
        decode_tcas_v3(&enc.desc, &enc.payload, &mut decoded).expect("cascade decode failed");
        assert_eq!(
            decoded, bf16_raw,
            "cascade priority roundtrip not 100% bit-exact"
        );
    }

    #[test]
    fn test_mixed_fp16_subfmt23_and_subfmt19_adaptive_cascade_bit_exact() {
        use crate::codec::descriptor_types::{
            parse_v3_payload_directory, LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS,
        };
        use crate::codec::gpu_execution_metadata::parse_gpu_exec_meta_from_payload;
        use crate::common::gpu_abi_layout::v3_plane_slice;

        // `[256 x 512]` (`128` tiles >= 64) FP16 LinearWeight2D mixing:
        // - `subfmt 23` tiles (`<= 26` outliers/tile, including FP16 subnormals and `-0.0`),
        // - `subfmt 19` (`subfmt 16, va_slices = 7`) tiles (`28` out-of-8-octave elements fitting in 12 octaves
        //   + subnormal-only rows `e_top <= 12` + `-0.0` + normal outliers within <= 15 elements).
        let m_rows = 256usize;
        let k_cols = 512usize;
        let blks_per_row = k_cols / 64;
        let mut fp16_raw = Vec::with_capacity(m_rows * k_cols * 2);

        for r in 0..m_rows {
            let tm = r / 16;
            let row_m = r % 16;
            for c in 0..k_cols {
                let cb = c / 64;
                let j = c % 64;
                let tile_id = tm * blks_per_row + cb;
                let bits: u16 = if tile_id % 4 != 3 {
                    // 8-octave normal window (`exp = 8..=15`) + sparse outliers & `-0.0` (`<= 14/tile`).
                    if row_m == 0 && j < 2 {
                        0x8000u16
                    } else if row_m == 1 && j < 4 {
                        // Normal out-of-window (`exp = 2`) and IEEE FP16 subnormal (`exp = 0`).
                        if j == 0 {
                            0x0015u16
                        } else {
                            ((j as u16 & 1) << 15) | (2u16 << 10) | ((j as u16 * 19 + 5) & 0x3FF)
                        }
                    } else {
                        let exp: u16 = 8 + ((j as u16) % 8);
                        let mant: u16 = (((r * 29 + c * 13) as u16) & 0x3FE) | 1;
                        (((r ^ c) as u16 & 1) << 15) | (exp << 10) | mant
                    }
                } else {
                    // Exceeds `subfmt 23`'s 26-outlier budget in 8 octaves: 28 elements in octaves `-8..-11`
                    // from `e_top = 15`, plus `row_m == 15` pure FP16 subnormals, plus 2 `-0.0` and 3 extreme outliers.
                    let flat_in_tile = row_m * 64 + j;
                    if row_m == 0 && j < 2 {
                        0x8000u16
                    } else if row_m == 1 && j < 3 {
                        ((j as u16 & 1) << 15) | (1u16 << 10) | ((j as u16 * 37 + 11) & 0x3FF)
                    } else if row_m == 15 && j < 32 {
                        (((j as u16) & 1) << 15) | (((j as u16) * 23 + 3) & 0x3FF)
                    } else if row_m < 14 && flat_in_tile % 29 == 0 {
                        // Placed cleanly inside `12` octaves (`exp = 4..=7`) while outside `8` octaves (`exp >= 8`).
                        let exp: u16 = 4 + ((j as u16) % 4);
                        let mant: u16 = (((r * 17 + j * 7) as u16) & 0x3FE) | 1;
                        (((r + j) as u16 & 1) << 15) | (exp << 10) | mant
                    } else if row_m < 14 {
                        let exp: u16 = 8 + ((j as u16) % 8);
                        let mant: u16 = (((r * 41 + c * 7) as u16) & 0x3FE) | 1;
                        (((r ^ j) as u16 & 1) << 15) | (exp << 10) | mant
                    } else {
                        0x0000u16
                    }
                };
                fp16_raw.extend_from_slice(&bits.to_le_bytes());
            }
        }

        let enc = encode_v3_swizzled_wave32_grid(
            &TcasV3EncodeSpec {
                native_dtype: DtypeCode::F16,
                activation_dtype: DtypeCode::F16 as u8,
                role: TensorRole::LinearWeight2D,
                m_rows: m_rows as u32,
                k_cols: k_cols as u32,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                ..Default::default()
            },
            AccuracyMode::StrictBitwise,
            &fp16_raw,
            &fp16_raw,
            m_rows,
            k_cols,
        )
        .expect("mixed FP16 23+19 encode failed");

        assert!(
            !enc.passthrough_preferred && enc.payload.len() < fp16_raw.len(),
            "expected strict shrink: {} vs {}",
            enc.payload.len(),
            fp16_raw.len()
        );
        let (_, ents) = parse_v3_payload_directory(&enc.payload).unwrap();
        let headers: Vec<(u8, u8)> = ents
            .iter()
            .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0)
            .map(|e| {
                let h = parse_swizzled_tile_plane_header(v3_plane_slice(&enc.payload, e).unwrap())
                    .unwrap();
                (h.subfmt, h.va_slices)
            })
            .collect();
        assert!(
            headers.contains(&(TILE_SUBFMT_PRELIM1_FP16_14B, 7))
                && headers.contains(&(TILE_SUBFMT_T5_DYADIC_EXPDELTA_IU8, 7)),
            "expected mixed subfmt 23 + subfmt 19 (16, va_slices=7), got {:?}",
            headers
        );
        let (_, meta_hdr, _) = parse_gpu_exec_meta_from_payload(&enc.payload)
            .unwrap()
            .expect("missing GPU exec metadata");
        assert_ne!(
            meta_hdr.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS,
            0
        );

        let mut decoded = Vec::new();
        decode_tcas_v3(&enc.desc, &enc.payload, &mut decoded).expect("mixed FP16 decode failed");
        assert_eq!(
            decoded, fp16_raw,
            "mixed FP16 subfmt 23+19 roundtrip not 100% bit-exact"
        );
    }

    #[test]
    fn test_mixed_fp32_subfmt24_and_subfmt16_adaptive_cascade_bit_exact() {
        use crate::codec::descriptor_types::{
            parse_v3_payload_directory, LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS,
        };
        use crate::codec::gpu_execution_metadata::parse_gpu_exec_meta_from_payload;
        use crate::common::gpu_abi_layout::v3_plane_slice;

        // `[128 x 1024]` (`128` tiles >= 64) FP32 LinearWeight2D mixing:
        // - `subfmt 24` tiles (`<= 28` flat outlier words, covering 1-word and 2-word FP32 outliers + `-0.0`),
        // - `subfmt 16` (`va_slices = 14`) tiles (`> 28` out-of-8-octave elements fitting in 15 octaves +
        //   1-word/2-word outliers + `-0.0`).
        let m_rows = 128usize;
        let k_cols = 1024usize;
        let blks_per_row = k_cols / 64;
        let mut fp32_raw = Vec::with_capacity(m_rows * k_cols * 4);

        for r in 0..m_rows {
            let tm = r / 16;
            let row_m = r % 16;
            for c in 0..k_cols {
                let cb = c / 64;
                let j = c % 64;
                let tile_id = tm * blks_per_row + cb;
                let bits: u32 = if tile_id % 4 != 3 {
                    if row_m == 0 && j < 2 {
                        0x8000_0000u32
                    } else if row_m == 1 && j == 0 {
                        // 1-word FP32 outlier (`lo12 == 0`).
                        (105u32 << 23) | (0x2A00u32 << 8)
                    } else if row_m == 1 && j == 1 {
                        // 2-word FP32 outlier (`lo12 != 0`, `ef >= 12`).
                        (105u32 << 23) | 0x0013_579Bu32
                    } else {
                        let exp: u32 = 120 + ((j as u32) % 8);
                        let mant: u32 = (((r * 131 + c * 97) as u32) & 0x7F_FFFE) | 1;
                        (((r ^ c) as u32 & 1) << 31) | (exp << 23) | mant
                    }
                } else {
                    // Exceeds `subfmt 24` outlier cap in 8 octaves via `36` elements in octaves `-8..-14`
                    // from `e_top = 127` (fits inside `15`-octave `subfmt 16` `va_slices=14`), plus `-0.0`
                    // and both 1-word / 2-word outliers.
                    let flat_in_tile = row_m * 64 + j;
                    if row_m == 0 && j < 2 {
                        0x8000_0000u32
                    } else if row_m == 1 && j < 2 {
                        (95u32 << 23) | if j == 0 { 0x18_0000u32 } else { 0x0024_68ACu32 }
                    } else if row_m >= 2 && flat_in_tile % 23 == 0 {
                        let exp: u32 = 113 + ((j as u32) % 7);
                        let mant: u32 = (((r * 73 + j * 43) as u32) & 0x7F_FFFE) | 1;
                        (((r + j) as u32 & 1) << 31) | (exp << 23) | mant
                    } else {
                        let exp: u32 = 120 + ((j as u32) % 8);
                        let mant: u32 = (((r * 101 + c * 37) as u32) & 0x7F_FFFE) | 1;
                        (((r ^ j) as u32 & 1) << 31) | (exp << 23) | mant
                    }
                };
                fp32_raw.extend_from_slice(&bits.to_le_bytes());
            }
        }

        let enc = encode_v3_swizzled_wave32_grid(
            &TcasV3EncodeSpec {
                native_dtype: DtypeCode::F32,
                activation_dtype: DtypeCode::F32 as u8,
                role: TensorRole::LinearWeight2D,
                m_rows: m_rows as u32,
                k_cols: k_cols as u32,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                ..Default::default()
            },
            AccuracyMode::StrictBitwise,
            &fp32_raw,
            &fp32_raw,
            m_rows,
            k_cols,
        )
        .expect("mixed FP32 24+16 encode failed");

        assert!(
            !enc.passthrough_preferred && enc.payload.len() < fp32_raw.len(),
            "expected strict shrink: {} vs {}",
            enc.payload.len(),
            fp32_raw.len()
        );
        let (_, ents) = parse_v3_payload_directory(&enc.payload).unwrap();
        let headers: Vec<(u8, u8)> = ents
            .iter()
            .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0)
            .map(|e| {
                let h = parse_swizzled_tile_plane_header(v3_plane_slice(&enc.payload, e).unwrap())
                    .unwrap();
                (h.subfmt, h.va_slices)
            })
            .collect();
        assert!(
            headers.contains(&(TILE_SUBFMT_PRELIM1_FP32_27B, 13))
                && headers.contains(&(TILE_SUBFMT_T5_DYADIC_EXPDELTA_IU8, 14)),
            "expected mixed subfmt 24 + subfmt 16 (va_slices=14), got {:?}",
            headers
        );
        let (_, meta_hdr, _) = parse_gpu_exec_meta_from_payload(&enc.payload)
            .unwrap()
            .expect("missing GPU exec metadata");
        assert_ne!(
            meta_hdr.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS,
            0
        );

        let mut decoded = Vec::new();
        decode_tcas_v3(&enc.desc, &enc.payload, &mut decoded).expect("mixed FP32 decode failed");
        assert_eq!(
            decoded, fp32_raw,
            "mixed FP32 subfmt 24+16 roundtrip not 100% bit-exact"
        );
    }

    #[test]
    fn test_fp8_e4m3_subfmt25_and_outlier_heavy_passthrough_rawmc_fallback() {
        use crate::codec::descriptor_types::{
            parse_v3_payload_directory, LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS,
        };
        use crate::codec::gpu_execution_metadata::parse_gpu_exec_meta_from_payload;
        use crate::common::gpu_abi_layout::v3_plane_slice;

        // `[128 x 1024]` (`128` tiles >= 64) FP8 E4M3 LinearWeight2D:
        // Case A: tiles within 8 octaves + up to `24` outliers/tile (including `-0.0 = 0x80` and
        // subnormal `0x05`) -> encodes cleanly in `subfmt 25` (`912 B` base < `1,024 B`) bit-exactly.
        let m_rows = 128usize;
        let k_cols = 1024usize;
        let blks_per_row = k_cols / 64;
        let mut fp8_fit_raw = Vec::with_capacity(m_rows * k_cols);

        for r in 0..m_rows {
            let tm = r / 16;
            let row_m = r % 16;
            for c in 0..k_cols {
                let cb = c / 64;
                let j = c % 64;
                let tile_id = tm * blks_per_row + cb;
                let byte: u8 = if tile_id < 4 && row_m == 0 && j < 24 {
                    // First 4 tiles hit the exact 24-outlier cap (`2` `-0.0` + `22` small-exponent outliers).
                    if j < 2 {
                        0x80u8
                    } else if j == 2 {
                        0x05u8
                    } else {
                        ((j as u8 & 1) << 7) | (3u8 << 3) | ((j as u8 * 3 + 1) & 0x7)
                    }
                } else {
                    let exp: u8 = 8 + ((j as u8) % 8);
                    // Avoid E4M3 NaN (exp == 15, mant == 7 -> max finite mant is 6 when exp == 15).
                    let raw_m: u8 = ((r * 5 + c * 3) as u8) & 0x7;
                    let mant: u8 = if exp == 15 && raw_m == 7 { 5 } else { raw_m.max(1) };
                    (((r ^ c) as u8 & 1) << 7) | (exp << 3) | mant
                };
                fp8_fit_raw.push(byte);
            }
        }

        let spec = TcasV3EncodeSpec {
            native_dtype: DtypeCode::F8E4M3,
            activation_dtype: DtypeCode::BF16 as u8,
            role: TensorRole::LinearWeight2D,
            m_rows: m_rows as u32,
            k_cols: k_cols as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        };
        let enc_fit = encode_v3_swizzled_wave32_grid(
            &spec,
            AccuracyMode::StrictBitwise,
            &fp8_fit_raw,
            &fp8_fit_raw,
            m_rows,
            k_cols,
        )
        .expect("FP8 subfmt 25 encode failed");

        assert!(
            !enc_fit.passthrough_preferred && enc_fit.payload.len() < fp8_fit_raw.len(),
            "expected strict FP8 shrink: {} vs {}",
            enc_fit.payload.len(),
            fp8_fit_raw.len()
        );
        let (_, ents) = parse_v3_payload_directory(&enc_fit.payload).unwrap();
        let subfmts: Vec<u8> = ents
            .iter()
            .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0)
            .map(|e| {
                parse_swizzled_tile_plane_header(v3_plane_slice(&enc_fit.payload, e).unwrap())
                    .unwrap()
                    .subfmt
            })
            .collect();
        assert_eq!(subfmts, vec![TILE_SUBFMT_PRELIM1_FP8_7B]);
        let (_, meta_hdr, _) = parse_gpu_exec_meta_from_payload(&enc_fit.payload)
            .unwrap()
            .expect("missing GPU exec metadata");
        assert_ne!(
            meta_hdr.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS,
            0
        );
        let mut dec_fit = Vec::new();
        decode_tcas_v3(&enc_fit.desc, &enc_fit.payload, &mut dec_fit)
            .expect("FP8 subfmt 25 decode failed");
        assert_eq!(dec_fit, fp8_fit_raw, "FP8 subfmt 25 roundtrip not bit-exact");

        // Case B: Adding a 25th outlier to tile 0 (`row_m = 1, c = 0`, offset `k_cols = 1024`)
        // exceeds `subfmt 25`'s 24-outlier cap cleanly and falls back to `1.0x` Passthrough
        // (`RawMc` pre-swizzled runtime path on `q_proj`/`k_proj`).
        let mut fp8_heavy_raw = fp8_fit_raw;
        fp8_heavy_raw[k_cols] = (3u8 << 3) | 5;
        let enc_heavy = encode_v3_swizzled_wave32_grid(
            &spec,
            AccuracyMode::StrictBitwise,
            &fp8_heavy_raw,
            &fp8_heavy_raw,
            m_rows,
            k_cols,
        )
        .expect("FP8 passthrough fallback encode failed");
        assert!(
            enc_heavy.passthrough_preferred,
            "expected outlier-heavy FP8 (> 24 outliers) to select Passthrough / 1.0x RawMc fallback"
        );
        assert_eq!(enc_heavy.tier_stats.stored_bytes, fp8_heavy_raw.len() as u64);
        let mut dec_heavy = Vec::new();
        decode_tcas_v3(&enc_heavy.desc, &enc_heavy.payload, &mut dec_heavy)
            .expect("FP8 passthrough decode failed");
        assert_eq!(dec_heavy, fp8_heavy_raw);
    }

    #[test]
    fn test_wave1a_subfmt4_subfmt9_direct_load_h64_and_adaptive_outliers() {
        use crate::codec::descriptor_types::{
            parse_v3_payload_directory, ENC_H64_SLICE1_INT4, LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS,
        };
        use crate::codec::dyadic_bijections::{
            f64_to_nearest_raw_elem, peel_signed_coarse_plus_s4,
        };
        use crate::codec::gpu_execution_metadata::parse_gpu_exec_meta_from_payload;
        use crate::codec::orthogonal_transforms::inverse_h64_block_exact;
        use crate::common::gpu_abi_layout::v3_plane_slice;

        // 0. Exhaustive `peel_signed_coarse_plus_s4` bijection & uniqueness across `subfmt 4`
        // `[-136, 119]` (`HiMin = -8, HiMax = 7`) and `subfmt 9` `[-2056, 2039]` (`HiMin = -128, HiMax = 127`).
        for v in -2056..=2039 {
            let (hi, lo) = peel_signed_coarse_plus_s4(v);
            assert!((-128..=127).contains(&hi));
            assert!((-8..=7).contains(&lo));
            assert_eq!(16 * hi + (lo as i32), v);
            assert_eq!(lo == 0, v.rem_euclid(16) == 0);
            if (-136..=119).contains(&v) {
                assert!((-8..=7).contains(&hi));
            }
        }
        assert_eq!(peel_signed_coarse_plus_s4(-136), (-8, -8));
        assert_eq!(peel_signed_coarse_plus_s4(-129), (-8, -1));
        assert_eq!(peel_signed_coarse_plus_s4(119), (7, 7));
        assert_eq!(peel_signed_coarse_plus_s4(-2056), (-128, -8));
        assert_eq!(peel_signed_coarse_plus_s4(2039), (127, 7));

        // 1. Peeled `subfmt 4` (`960 B`, `TILE_SCALE_BF16_PAIR_16`) on `[16 x 64]` `BF16`,
        // explicitly exercising negative peeled endpoints `-136..=-129` and `119`!
        let mut raw_sub4 = vec![0u8; 16 * 64 * 2];
        for r in 0..16usize {
            for c in 0..64usize {
                let q: i32 = if r == 0 && c == 0 {
                    -136
                } else if r == 0 && c == 1 {
                    -129
                } else if r == 1 && c == 0 {
                    119
                } else {
                    let hi: i32 = (((r * 5 + c * 3) % 13) as i32) - 6;
                    let lo: i32 = if (c & 3) < 2 {
                        (((r + c) % 5) as i32) - 2
                    } else {
                        0
                    };
                    hi * 16 + lo
                };
                let v = (q as f32) * 0.03125f32;
                let bits = crate::codec::dyadic_bijections::f32_to_bf16_bits_rne_nan_safe(v);
                let idx = r * 64 + c;
                raw_sub4[idx * 2..idx * 2 + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let spec_sub4 = TcasV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: DtypeCode::BF16 as u8,
            role: TensorRole::LinearWeight2D,
            m_rows: 16,
            k_cols: 64,
            accuracy_mode: AccuracyMode::OutputReferredBH7,
            bitwise_strict: false,
            ..Default::default()
        };
        let enc_sub4 = encode_v3_swizzled_wave32_grid(
            &spec_sub4,
            AccuracyMode::OutputReferredBH7,
            &raw_sub4,
            &raw_sub4,
            16,
            64,
        )
        .unwrap();
        assert!(!enc_sub4.passthrough_preferred);
        let (_, ents4) = parse_v3_payload_directory(&enc_sub4.payload).unwrap();
        let sh4 = parse_swizzled_tile_plane_header(
            v3_plane_slice(
                &enc_sub4.payload,
                ents4
                    .iter()
                    .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0)
                    .unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(sh4.subfmt, TILE_SUBFMT_T3_SPARSE_FINE_IU4);
        assert_eq!(sh4.scale_fmt, TILE_SCALE_BF16_PAIR_16);
        let mut dec_sub4 = Vec::new();
        decode_tcas_v3(&enc_sub4.desc, &enc_sub4.payload, &mut dec_sub4).unwrap();
        assert_eq!(dec_sub4, raw_sub4);

        // 2. Peeled `subfmt 9` (`1,424 B` `EXP8_16`, `INT8 + 2:4 Sparse signed INT4`) on `[128 x 512]`
        // (`64` tiles >= 64 -> verifies `!large_nat_float` removal!) `FP16` and `subfmt 10` (`INT8+UINT4`):
        let (m_lg, k_lg) = (128usize, 512usize);
        let mut raw_sub9 = vec![0u8; m_lg * k_lg * 2];
        let mut raw_sub10 = vec![0u8; m_lg * k_lg * 2];
        for r in 0..m_lg {
            for c in 0..k_lg {
                let q9 = if r == 0 && c == 0 {
                    -2056
                } else if r == 0 && c == 1 {
                    -2049
                } else if r == 1 && c == 0 {
                    2039
                } else {
                    let hi8: i32 = (((r * 7 + c * 5) % 211) as i32) - 105;
                    let lo_sp: i32 = if (c & 3) < 2 {
                        (((r * 3 + c) % 13) as i32) - 6
                    } else {
                        0
                    };
                    hi8 * 16 + lo_sp
                };
                let hi8_d: i32 = (((r * 7 + c * 5) % 211) as i32) - 105;
                let lo_dense: i32 = ((r * 3 + c * 11) % 15) as i32 - 7;
                let q10 = hi8_d * 16 + lo_dense;
                let b9 =
                    f64_to_nearest_raw_elem(DtypeCode::F16, (q9 as f64) * 2.0f64.powi(-11)) as u16;
                let b10 =
                    f64_to_nearest_raw_elem(DtypeCode::F16, (q10 as f64) * 2.0f64.powi(-11)) as u16;
                let idx = r * k_lg + c;
                raw_sub9[idx * 2..idx * 2 + 2].copy_from_slice(&b9.to_le_bytes());
                raw_sub10[idx * 2..idx * 2 + 2].copy_from_slice(&b10.to_le_bytes());
            }
        }
        for (expected_subfmt, raw_buf) in [
            (TILE_SUBFMT_T5_HYBRID_12B_IU8_SP4, &raw_sub9),
            (TILE_SUBFMT_T5_HYBRID_12B_IU8_DN4, &raw_sub10),
        ] {
            let spec_lg = TcasV3EncodeSpec {
                native_dtype: DtypeCode::F16,
                activation_dtype: DtypeCode::F16 as u8,
                role: TensorRole::LinearWeight2D,
                m_rows: m_lg as u32,
                k_cols: k_lg as u32,
                accuracy_mode: AccuracyMode::OutputReferredBH7,
                bitwise_strict: false,
                ..Default::default()
            };
            let enc_lg = encode_v3_swizzled_wave32_grid(
                &spec_lg,
                AccuracyMode::OutputReferredBH7,
                raw_buf,
                raw_buf,
                m_lg,
                k_lg,
            )
            .unwrap();
            assert!(!enc_lg.passthrough_preferred && enc_lg.payload.len() < raw_buf.len());
            let (_, ents_lg) = parse_v3_payload_directory(&enc_lg.payload).unwrap();
            let sh_lg = parse_swizzled_tile_plane_header(
                v3_plane_slice(
                    &enc_lg.payload,
                    ents_lg
                        .iter()
                        .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0)
                        .unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
            assert_eq!(sh_lg.subfmt, expected_subfmt);
            let mut dec_lg = Vec::new();
            decode_tcas_v3(&enc_lg.desc, &enc_lg.payload, &mut dec_lg).unwrap();
            assert_eq!(&dec_lg, raw_buf);
        }

        // 2b. `BF16` `[128 x 512]` (`64` tiles >= 64): verify `subfmt 9` (`1,424 B`, `306.2 TOPS`)
        // wins the `1,424 B == 1,424 B` tie over `subfmt 22` (`191.4 TFLOPS` + SWAR) AND stays in
        // single-plane `subfmt 9` (`rB == 0` Step A) on `LinearWeight2D` `--compact`.
        let mut raw_bf16_sub9 = vec![0u8; m_lg * k_lg * 2];
        for r in 0..m_lg {
            for c in 0..k_lg {
                let sign_bit = (((r * 5 + c * 7) & 1) as u16) << 15;
                let bf_bits: u16 = if (c & 3) < 2 {
                    let mant7 = ((((r + c * 3) % 63) as u16) * 2 + 1) & 0x7F;
                    sign_bit | (127u16 << 7) | mant7
                } else {
                    let mant7_even = (((r * 3 + c) % 63) as u16) << 1;
                    sign_bit | (130u16 << 7) | (mant7_even & 0x7E)
                };
                let idx = r * k_lg + c;
                raw_bf16_sub9[idx * 2..idx * 2 + 2].copy_from_slice(&bf_bits.to_le_bytes());
            }
        }
        let spec_bf16_s9 = TcasV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: DtypeCode::BF16 as u8,
            role: TensorRole::LinearWeight2D,
            m_rows: m_lg as u32,
            k_cols: k_lg as u32,
            accuracy_mode: AccuracyMode::OutputReferredBH7,
            bitwise_strict: false,
            ..Default::default()
        };
        let enc_bf16_s9 = encode_v3_swizzled_wave32_grid(
            &spec_bf16_s9,
            AccuracyMode::OutputReferredBH7,
            &raw_bf16_sub9,
            &raw_bf16_sub9,
            m_lg,
            k_lg,
        )
        .unwrap();
        assert!(
            !enc_bf16_s9.passthrough_preferred && enc_bf16_s9.payload.len() < raw_bf16_sub9.len()
        );
        let (_, ents_b9) = parse_v3_payload_directory(&enc_bf16_s9.payload).unwrap();
        let sh_b9 = parse_swizzled_tile_plane_header(
            v3_plane_slice(
                &enc_bf16_s9.payload,
                ents_b9
                    .iter()
                    .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0)
                    .unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(sh_b9.subfmt, TILE_SUBFMT_T5_HYBRID_12B_IU8_SP4);
        let mut dec_bf16_s9 = Vec::new();
        decode_tcas_v3(&enc_bf16_s9.desc, &enc_bf16_s9.payload, &mut dec_bf16_s9).unwrap();
        assert_eq!(dec_bf16_s9, raw_bf16_sub9);

        // 3. Zero-CSR fast `BF16`: `> 8`-octave `BF16` matrix (`[64 x 256]`, `16` tiles) on `!bitwise_strict`
        // promotes to `subfmt 21` (`0` `NAT_CSR`, `0` `HAS_FLAT_OUTLIERS`) instead of stranding outliers on `subfmt 22`.
        let (m_w, k_w) = (64usize, 256usize);
        let mut raw_bf16_wide = vec![0u8; m_w * k_w * 2];
        for r in 0..m_w {
            for c in 0..k_w {
                let oct: u16 = if (c & 63) == 0 { 114 } else { 126 };
                let bits: u16 =
                    (((r ^ c) as u16 & 1) << 15) | (oct << 7) | ((c as u16 * 3 + 1) & 0x7F);
                let idx = r * k_w + c;
                raw_bf16_wide[idx * 2..idx * 2 + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let spec_bf16_wide = TcasV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: DtypeCode::BF16 as u8,
            role: TensorRole::LinearWeight2D,
            m_rows: m_w as u32,
            k_cols: k_w as u32,
            accuracy_mode: AccuracyMode::OutputReferredBH7,
            bitwise_strict: false,
            ..Default::default()
        };
        let enc_bf16_wide = encode_v3_swizzled_wave32_grid(
            &spec_bf16_wide,
            AccuracyMode::OutputReferredBH7,
            &raw_bf16_wide,
            &raw_bf16_wide,
            m_w,
            k_w,
        )
        .unwrap();
        assert!(!enc_bf16_wide.passthrough_preferred);
        let (_, meta_bf16, _) = parse_gpu_exec_meta_from_payload(&enc_bf16_wide.payload)
            .unwrap()
            .unwrap();
        assert_eq!(
            meta_bf16.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS,
            0
        );
        let (_, ents_bf16_wide) = parse_v3_payload_directory(&enc_bf16_wide.payload).unwrap();
        assert!(ents_bf16_wide
            .iter()
            .all(|e| (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0));
        let mut dec_bf16_wide = Vec::new();
        decode_tcas_v3(&enc_bf16_wide.desc, &enc_bf16_wide.payload, &mut dec_bf16_wide).unwrap();
        assert_eq!(dec_bf16_wide, raw_bf16_wide);

        // 4. Adaptive `FP8` `subfmt 25` `HAS_FLAT_OUTLIERS <= 32` on `!bitwise_strict` (`30` outliers > `24`).
        let mut fp8_30_raw = Vec::with_capacity(m_lg * 1024);
        for r in 0..m_lg {
            let tm = r / 16;
            let row_m = r % 16;
            for c in 0..1024usize {
                let cb = c / 64;
                let j = c % 64;
                let tile_id = tm * 16 + cb;
                let b = if tile_id < 2 && row_m == 0 && j < 30 {
                    ((j as u8 & 1) << 7) | (2u8 << 3) | ((j as u8 + 1) & 7)
                } else {
                    let exp = 8u8 + ((j as u8) & 7);
                    let m = (((r * 5 + c * 3) as u8) & 5).max(1);
                    (((r ^ c) as u8 & 1) << 7) | (exp << 3) | m
                };
                fp8_30_raw.push(b);
            }
        }
        let spec_fp8_fast = TcasV3EncodeSpec {
            native_dtype: DtypeCode::F8E4M3,
            activation_dtype: DtypeCode::BF16 as u8,
            role: TensorRole::LinearWeight2D,
            m_rows: m_lg as u32,
            k_cols: 1024,
            accuracy_mode: AccuracyMode::OutputReferredBH7,
            bitwise_strict: false,
            ..Default::default()
        };
        let enc_fp8_30 = encode_v3_swizzled_wave32_grid(
            &spec_fp8_fast,
            AccuracyMode::OutputReferredBH7,
            &fp8_30_raw,
            &fp8_30_raw,
            m_lg,
            1024,
        )
        .unwrap();
        assert!(!enc_fp8_30.passthrough_preferred && enc_fp8_30.payload.len() < fp8_30_raw.len());
        let mut dec_fp8_30 = Vec::new();
        decode_tcas_v3(&enc_fp8_30.desc, &enc_fp8_30.payload, &mut dec_fp8_30).unwrap();
        assert_eq!(dec_fp8_30, fp8_30_raw);

        // 5. Exact `H_64` transformed-domain row-`0` screening (`0` false rejections):
        // (a) `F64` `[2^131, 0, ..., 0]` (`w_h64 = [+-2 * 2^127; 64]`, `min_lsb_exp = 131 > 130`),
        //     `F64` `[9 * 2^131, 0, ..., 0]` (`w_h64 = [+-18 * 2^127; 64]`, `min_lsb_exp = 131 > 130`) -> `H_64` `subfmt 6`,
        //     and `F64` `[-2^145, 0, ..., 0]` (`w_h64 = [-+32768 * 2^127; 64]`, `min_lsb_exp = 145 > 130`) -> `H_64` `subfmt 12`.
        let mut raw_f64_2p131 = vec![0u8; 16 * 64 * 8];
        let mut raw_f64_9x2p131 = vec![0u8; 16 * 64 * 8];
        let mut raw_f64_2p145 = vec![0u8; 16 * 64 * 8];
        for r in 0..16usize {
            let v131 = 2.0f64.powi(131);
            let v9_131 = 9.0 * 2.0f64.powi(131);
            let v145 = -(2.0f64.powi(145));
            let base = r * 64 * 8;
            raw_f64_2p131[base..base + 8].copy_from_slice(&v131.to_bits().to_le_bytes());
            raw_f64_9x2p131[base..base + 8].copy_from_slice(&v9_131.to_bits().to_le_bytes());
            raw_f64_2p145[base..base + 8].copy_from_slice(&v145.to_bits().to_le_bytes());
        }
        // Verify `[2^131, 0, ..., 0]` in `try_tile_h64_cascade` (`subfmt 3`), `encode_v3_swizzled_wave32_grid`,
        // and `[9 * 2^131, 0, ..., 0]` in `block64` `encode_v3_h64_grid` (`allow_swizzled = false`).
        let mut raw16_131 = [[0u64; 64]; 16];
        let mut vals16_131 = [[0.0f64; 64]; 16];
        let mut w_h64_131 = [[0.0f64; 64]; 16];
        let mut l2_131 = [0.0f64; 16];
        for r in 0..16 {
            raw16_131[r][0] = 2.0f64.powi(131).to_bits();
            vals16_131[r][0] = 2.0f64.powi(131);
            l2_131[r] = 2.0f64.powi(131);
            w_h64_131[r] = forward_h64_block_exact(DtypeCode::F64, &raw16_131[r], &vals16_131[r], 0);
        }
        let t_131 = try_tile_h64_cascade(
            DtypeCode::F64,
            &raw16_131,
            &w_h64_131,
            &l2_131,
            0,
            DisabledDtypesMask::default(),
            8192,
            1,
            7,
        )
        .unwrap();
        assert!(t_131.h64 && t_131.subfmt == TILE_SUBFMT_T2_SWMMAC_EVOD_DENSE);

        let spec_f64_b64_h64 = TcasV3EncodeSpec {
            native_dtype: DtypeCode::F64,
            activation_dtype: DtypeCode::F32 as u8,
            role: TensorRole::GenericNd,
            m_rows: 4,
            k_cols: 64,
            accuracy_mode: AccuracyMode::OutputReferredBH7,
            bitwise_strict: false,
            transform_kind: Some(TransformKind::Wht64Dyadic),
            sign_seed_u64: 0,
            ..Default::default()
        };
        let slice_9x131_4r = &raw_f64_9x2p131[..4 * 64 * 8];
        let enc_131_blk = crate::codec::cascade_selector::encode_v3_h64_grid(
            &spec_f64_b64_h64,
            AccuracyMode::OutputReferredBH7,
            slice_9x131_4r,
            slice_9x131_4r,
            4,
            64,
            false,
        )
        .unwrap();
        assert!(!enc_131_blk.passthrough_preferred && enc_131_blk.payload.len() < slice_9x131_4r.len());
        let (_, ents_131_blk) = parse_v3_payload_directory(&enc_131_blk.payload).unwrap();
        assert!(ents_131_blk.iter().any(|e| (e.plane_flags & PLANE_FLAG_H64) != 0));
        let mut dec_131_blk = Vec::new();
        decode_tcas_v3(&enc_131_blk.desc, &enc_131_blk.payload, &mut dec_131_blk).unwrap();
        assert_eq!(dec_131_blk, slice_9x131_4r);

        let spec_f64_h64 = TcasV3EncodeSpec {
            native_dtype: DtypeCode::F64,
            activation_dtype: DtypeCode::F32 as u8,
            role: TensorRole::LinearWeight2D,
            m_rows: 16,
            k_cols: 64,
            accuracy_mode: AccuracyMode::OutputReferredBH7,
            bitwise_strict: false,
            transform_kind: Some(TransformKind::Wht64Dyadic),
            sign_seed_u64: 0,
            ..Default::default()
        };
        let enc_2p131_swiz = encode_v3_swizzled_wave32_grid(
            &spec_f64_h64,
            AccuracyMode::OutputReferredBH7,
            &raw_f64_2p131,
            &raw_f64_2p131,
            16,
            64,
        )
        .unwrap();
        assert!(!enc_2p131_swiz.passthrough_preferred && enc_2p131_swiz.payload.len() < raw_f64_2p131.len());
        let mut dec_2p131_swiz = Vec::new();
        decode_tcas_v3(&enc_2p131_swiz.desc, &enc_2p131_swiz.payload, &mut dec_2p131_swiz).unwrap();
        assert_eq!(dec_2p131_swiz, raw_f64_2p131);

        let mut rot_f64_hi = [6.0 * 2.0f64.powi(127); 64];
        rot_f64_hi[63] = 4.0 * 2.0f64.powi(127);
        let nat_f64_hi = inverse_h64_block_exact(&rot_f64_hi, 0);
        let mut raw_f64_hi = Vec::with_capacity(16 * 64 * 8);
        for _r in 0..16usize {
            for &x in &nat_f64_hi {
                raw_f64_hi.extend_from_slice(&x.to_bits().to_le_bytes());
            }
        }
        let enc_hi = encode_v3_swizzled_wave32_grid(
            &spec_f64_h64,
            AccuracyMode::OutputReferredBH7,
            &raw_f64_hi,
            &raw_f64_hi,
            16,
            64,
        )
        .unwrap();
        assert!(!enc_hi.passthrough_preferred && enc_hi.payload.len() < raw_f64_hi.len());
        let (_, ents_hi) = parse_v3_payload_directory(&enc_hi.payload).unwrap();
        let pa_hi = ents_hi
            .iter()
            .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0)
            .unwrap();
        assert_ne!(pa_hi.plane_flags & PLANE_FLAG_H64, 0);
        let sh_hi =
            parse_swizzled_tile_plane_header(v3_plane_slice(&enc_hi.payload, pa_hi).unwrap())
                .unwrap();
        assert_eq!(sh_hi.subfmt, TILE_SUBFMT_T2_SWMMAC_EVOD_DENSE);
        let mut dec_hi = Vec::new();
        decode_tcas_v3(&enc_hi.desc, &enc_hi.payload, &mut dec_hi).unwrap();
        assert_eq!(dec_hi, raw_f64_hi);

        let mut raw16_145 = [[0u64; 64]; 16];
        let mut vals16_145 = [[0.0f64; 64]; 16];
        let mut w_h64_145 = [[0.0f64; 64]; 16];
        let mut l2_145 = [0.0f64; 16];
        for r in 0..16 {
            let v145 = -(2.0f64.powi(145));
            raw16_145[r][0] = v145.to_bits();
            vals16_145[r][0] = v145;
            l2_145[r] = v145.abs();
            w_h64_145[r] = forward_h64_block_exact(DtypeCode::F64, &raw16_145[r], &vals16_145[r], 0);
        }
        let t_145 = try_tile_h64_cascade(
            DtypeCode::F64,
            &raw16_145,
            &w_h64_145,
            &l2_145,
            0,
            DisabledDtypesMask::default(),
            8192,
            4,
            5,
        )
        .unwrap();
        assert!(t_145.h64 && t_145.subfmt == TILE_SUBFMT_T5_DUAL_16B_IU8);

        let enc_2p145_swiz = encode_v3_swizzled_wave32_grid(
            &spec_f64_h64,
            AccuracyMode::OutputReferredBH7,
            &raw_f64_2p145,
            &raw_f64_2p145,
            16,
            64,
        )
        .unwrap();
        assert!(!enc_2p145_swiz.passthrough_preferred && enc_2p145_swiz.payload.len() < raw_f64_2p145.len());
        let mut dec_2p145_swiz = Vec::new();
        decode_tcas_v3(&enc_2p145_swiz.desc, &enc_2p145_swiz.payload, &mut dec_2p145_swiz).unwrap();
        assert_eq!(dec_2p145_swiz, raw_f64_2p145);

        // (b) `T2` `BF16`-scaled `0x0081` (`scale_hw = 129 * 2^-133`, `q = [7, ..., 7, 6]`,
        //     `x_1 = 129 * 2^-136`, `min_lsb_exp = -136 < -129`) on `F32` swizzled `subfmt 3` & `block64` `H_64`!
        let sc_0081 = f32::from_bits(0x0081_0000) as f64;
        let mut rot_0081 = [7.0f64 * sc_0081; 64];
        rot_0081[63] = 6.0f64 * sc_0081;
        let nat_0081 = inverse_h64_block_exact(&rot_0081, 0);
        let mut raw_f32_0081 = Vec::with_capacity(16 * 64 * 4);
        for _r in 0..16usize {
            for &x in &nat_0081 {
                let xf = x as f32;
                assert_eq!(xf as f64, x, "x_j must be exact in F32 subnormal/normal");
                raw_f32_0081.extend_from_slice(&xf.to_bits().to_le_bytes());
            }
        }
        let spec_0081_swiz = TcasV3EncodeSpec {
            native_dtype: DtypeCode::F32,
            activation_dtype: DtypeCode::F32 as u8,
            role: TensorRole::LinearWeight2D,
            m_rows: 16,
            k_cols: 64,
            accuracy_mode: AccuracyMode::OutputReferredBH7,
            bitwise_strict: false,
            transform_kind: Some(TransformKind::Wht64Dyadic),
            sign_seed_u64: 0,
            ..Default::default()
        };
        let enc_0081_swiz = encode_v3_swizzled_wave32_grid(
            &spec_0081_swiz,
            AccuracyMode::OutputReferredBH7,
            &raw_f32_0081,
            &raw_f32_0081,
            16,
            64,
        )
        .unwrap();
        assert!(!enc_0081_swiz.passthrough_preferred);
        let (_, ents_0081) = parse_v3_payload_directory(&enc_0081_swiz.payload).unwrap();
        let pa_0081 = ents_0081
            .iter()
            .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0)
            .unwrap();
        assert_ne!(pa_0081.plane_flags & PLANE_FLAG_H64, 0);
        let sh_0081 =
            parse_swizzled_tile_plane_header(v3_plane_slice(&enc_0081_swiz.payload, pa_0081).unwrap())
                .unwrap();
        assert_eq!(sh_0081.subfmt, TILE_SUBFMT_T2_SWMMAC_EVOD_DENSE);
        let mut dec_0081_swiz = Vec::new();
        decode_tcas_v3(&enc_0081_swiz.desc, &enc_0081_swiz.payload, &mut dec_0081_swiz).unwrap();
        assert_eq!(dec_0081_swiz, raw_f32_0081);

        let spec_0081_b64 = TcasV3EncodeSpec {
            native_dtype: DtypeCode::F32,
            activation_dtype: DtypeCode::F32 as u8,
            role: TensorRole::GenericNd,
            m_rows: 4,
            k_cols: 64,
            accuracy_mode: AccuracyMode::OutputReferredBH7,
            bitwise_strict: false,
            transform_kind: Some(TransformKind::Wht64Dyadic),
            sign_seed_u64: 0,
            ..Default::default()
        };
        let slice_0081_4r = &raw_f32_0081[..4 * 64 * 4];
        let enc_0081_b64 = crate::codec::cascade_selector::encode_v3_h64_grid(
            &spec_0081_b64,
            AccuracyMode::OutputReferredBH7,
            slice_0081_4r,
            slice_0081_4r,
            4,
            64,
            false,
        )
        .unwrap();
        assert!(!enc_0081_b64.passthrough_preferred);
        let (_, ents_b64_0081) = parse_v3_payload_directory(&enc_0081_b64.payload).unwrap();
        assert!(ents_b64_0081
            .iter()
            .any(|e| e.encoding == ENC_H64_SLICE1_INT4 && (e.plane_flags & PLANE_FLAG_H64) != 0));
        let mut dec_0081_b64 = Vec::new();
        decode_tcas_v3(&enc_0081_b64.desc, &enc_0081_b64.payload, &mut dec_0081_b64).unwrap();
        assert_eq!(dec_0081_b64, slice_0081_4r);

        // 6. Uniform `GPTQ`/`AWQ` (`encode_canonical_gptq_awq_matrix_core`):
        // - All nonzero tiles `2:4` sparse (`zp == 8`) -> single `subfmt 1` (`SPARSE`) plane;
        // - Mixed (tile 0 `2:4` sparse + tile 1 dense) -> single uniform `subfmt 14` (`DIRECT`) plane (`0` cross-family split).
        let (gm, gk, ggs) = (32usize, 64usize, 64usize); // 2 `[16 x 64]` tiles
        let mut qw_all_sp = vec![0x88u8; gm * (gk / 2)];
        for r in 0..gm {
            for q in 0..16usize {
                let c0 = q * 4;
                let b_idx = r * (gk / 2) + (c0 / 2);
                // Put nonzero `u4 != 8` only in lanes `0` and `1` (`<= 2` active lanes per quad):
                qw_all_sp[b_idx] = 10u8 | (6u8 << 4);
            }
        }
        let mut qw_mixed = qw_all_sp.clone();
        // Make tile 1 (`r = 16`, quad `0`) have `3` active lanes (`u4 != 8` at lanes `0, 1, 2`):
        qw_mixed[16 * (gk / 2) + 1] = 11u8 | (8u8 << 4);

        let mut sc_bf16 = Vec::with_capacity(gm * 2);
        for _ in 0..gm {
            sc_bf16.extend_from_slice(&0x3E80u16.to_le_bytes()); // 0.25 in BF16
        }
        let qz_sym8 = vec![0x88u8; gm * 4]; // unpacked `zp == 8` (`g_aligned = 8`, `is_gptq_plus1 == false`)

        for (expected_sf, qw_buf) in [
            (TILE_SUBFMT_T1_SWMMAC_IU4_2OF4, &qw_all_sp),
            (TILE_SUBFMT_T2_ASYM_AFFINE_IU4, &qw_mixed),
        ] {
            let gptq_enc = encode_canonical_gptq_awq_matrix_core(
                qw_buf,
                &sc_bf16,
                DtypeCode::BF16,
                Some(&qz_sym8),
                false,
                None,
                ggs,
                gm,
                gk,
                false,
                DisabledDtypesMask(0),
                1.0,
            )
            .unwrap();
            let (_, g_ents) = parse_v3_payload_directory(&gptq_enc.payload).unwrap();
            let swiz_planes: Vec<_> = g_ents
                .iter()
                .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0)
                .collect();
            assert_eq!(
                swiz_planes.len(),
                1,
                "GPTQ Path A must emit a single uniform swizzled plane (0 cross-family split)"
            );
            let g_sh = parse_swizzled_tile_plane_header(
                v3_plane_slice(&gptq_enc.payload, swiz_planes[0]).unwrap(),
            )
            .unwrap();
            assert_eq!(g_sh.subfmt, expected_sf);
            assert_eq!(g_sh.tile_count, 2);

            let mut dec_gptq = Vec::new();
            decode_tcas_v3(&gptq_enc.desc, &gptq_enc.payload, &mut dec_gptq).unwrap();
            for r in 0..gm {
                for c in 0..gk {
                    let b = qw_buf[r * (gk / 2) + (c / 2)];
                    let u4 = if (c & 1) == 0 { b & 0xF } else { b >> 4 } as i32;
                    let exp_bits = crate::codec::dyadic_bijections::f32_to_bf16_bits_rne_nan_safe(
                        ((u4 - 8) as f32) * 0.25f32,
                    );
                    let idx = (r * gk + c) * 2;
                    let got_bits = u16::from_le_bytes([dec_gptq[idx], dec_gptq[idx + 1]]);
                    assert_eq!(got_bits, exp_bits);
                }
            }
        }
    }

    #[test]
    fn test_bf16_tapered9_and_tapered10_bijection_and_exact_bf16_bits() {
        // Verify Lean Primary Theorem 6 bijections & pure-integer BF16 bit construction across all codes.
        for c8 in 0u8..=255u8 {
            let q = decode_tapered9_mag(c8);
            assert!(q <= 512);
            assert_eq!(encode_tapered9_mag(q), c8);
            for et in [2u8, 3u8, 127u8, 253u8] {
                let b16 = tapered_q_to_bf16_u16(q, 0, et, 135);
                let got = raw_elem_to_f64(DtypeCode::BF16, b16 as u64);
                let exp = (q as f64) * 2.0_f64.powi((et as i32) - 135);
                assert_eq!(got, exp, "subfmt 29 exact BF16 mismatch c8={c8} et={et}");
            }
        }
        for c9 in 0u16..512u16 {
            let q = decode_tapered10_mag(c9);
            assert!(q <= 1020);
            assert_eq!(encode_tapered10_mag(q), c9);
            for et in [3u8, 4u8, 127u8, 254u8] {
                let b16 = tapered_q_to_bf16_u16(q, 1, et, 136);
                let got = raw_elem_to_f64(DtypeCode::BF16, b16 as u64);
                let exp = if q == 0 {
                    0.0
                } else {
                    -(q as f64) * 2.0_f64.powi((et as i32) - 136)
                };
                assert_eq!(got, exp, "subfmt 28 exact BF16 mismatch c9={c9} et={et}");
            }
        }
    }

    #[test]
    fn test_bf16_subfmt30_sh2_split_all_u16_bijection_and_grid_roundtrip() {
        use crate::stream::{parse_v3_payload_directory, v3_plane_slice};
        // 1. Exhaustive round-trip over all finite BF16 u16 patterns (0x0000..=0xFF7F) packed into
        //    [16 x 64] tiles + mixed-octave Gaussian-like tiles via full TCAS v3 encode/decode.
        let m = 256usize;
        let k = 256usize; // 64 tiles >= 16 -> activates subfmt 30 in compact mode
        let mut raw_bytes = vec![0u8; m * k * 2];
        for r in 0..m {
            for c in 0..k {
                let idx = r * k + c;
                let u: u16 = if r < 64 {
                    // Exhaustive sweep of all 16,384 finite patterns across normal, subnormal, +0.0, -0.0
                    let pat = (idx as u16) & 0x7FFF;
                    let exp = (pat >> 7) & 0xFF;
                    let safe_pat = if exp == 255 { 0x3F80 } else { pat };
                    if (idx & 1) != 0 { safe_pat | 0x8000 } else { safe_pat }
                } else {
                    // Realistic LLM BF16 distribution: e_top = 123, de in 0..11
                    let de = match (idx * 37 + r * 13) % 100 {
                        0..=7 => 0u16,
                        8..=32 => 1,
                        33..=60 => 2,
                        61..=79 => 3,
                        80..=89 => 4,
                        90..=93 => 5,
                        94..=95 => 6,
                        _ => 20,
                    };
                    let sign = ((idx ^ r) & 1) as u16;
                    let mant = ((idx * 53 + c * 7) & 0x7F) as u16;
                    let exp = 123u16 - de;
                    (sign << 15) | (exp << 7) | mant
                };
                raw_bytes[idx * 2..idx * 2 + 2].copy_from_slice(&u.to_le_bytes());
            }
        }

        // Compact mode: must select uniform subfmt 30, strictly shrink, and decode 0-outcome-mismatch
        let spec_compact = TcasV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: DtypeCode::BF16 as u8,
            role: TensorRole::LinearWeight2D,
            accuracy_mode: AccuracyMode::OutputReferredBH7,
            bitwise_strict: false,
            m_rows: m as u32,
            k_cols: k as u32,
            ..Default::default()
        };
        let enc_c = encode_v3_swizzled_wave32_grid(
            &spec_compact,
            AccuracyMode::OutputReferredBH7,
            &raw_bytes,
            &raw_bytes,
            m,
            k,
        )
        .unwrap();
        assert!(!enc_c.passthrough_preferred);
        assert!(enc_c.payload.len() < raw_bytes.len());
        let (_, ents_c) = parse_v3_payload_directory(&enc_c.payload).unwrap();
        let swiz_c: Vec<_> = ents_c
            .iter()
            .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0)
            .collect();
        assert_eq!(swiz_c.len(), 1);
        let sh_c =
            parse_swizzled_tile_plane_header(v3_plane_slice(&enc_c.payload, swiz_c[0]).unwrap())
                .unwrap();
        assert_eq!(sh_c.subfmt, TILE_SUBFMT_BF16_INT_PEEL);
        let mut dec_c = Vec::new();
        decode_tcas_v3(&enc_c.desc, &enc_c.payload, &mut dec_c).unwrap();
        assert_eq!(dec_c.len(), raw_bytes.len());
        for idx in 0..(m * k) {
            let orig_u = u16::from_le_bytes([raw_bytes[idx * 2], raw_bytes[idx * 2 + 1]]);
            let got_u = u16::from_le_bytes([dec_c[idx * 2], dec_c[idx * 2 + 1]]);
            let exp_u = if orig_u == 0x8000 { 0x0000 } else { orig_u };
            assert!(
                got_u == orig_u || got_u == exp_u,
                "subfmt 31 compact mismatch at idx={idx}: got=0x{got_u:04x} orig=0x{orig_u:04x}"
            );
        }

        // Strict mode: must NOT emit subfmt 30 or 31 and must preserve -0.0 bit-for-bit
        let spec_strict = TcasV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: DtypeCode::BF16 as u8,
            role: TensorRole::LinearWeight2D,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            m_rows: m as u32,
            k_cols: k as u32,
            ..Default::default()
        };
        let enc_s = encode_v3_swizzled_wave32_grid(
            &spec_strict,
            AccuracyMode::StrictBitwise,
            &raw_bytes,
            &raw_bytes,
            m,
            k,
        )
        .unwrap();
        let (_, ents_s) = parse_v3_payload_directory(&enc_s.payload).unwrap();
        for e in ents_s {
            if (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0 {
                let sh = parse_swizzled_tile_plane_header(v3_plane_slice(&enc_s.payload, &e).unwrap())
                    .unwrap();
                assert_ne!(sh.subfmt, TILE_SUBFMT_BF16_SH2_SPLIT);
                assert_ne!(sh.subfmt, TILE_SUBFMT_BF16_INT_PEEL);
            }
        }
        let mut dec_s = Vec::new();
        decode_tcas_v3(&enc_s.desc, &enc_s.payload, &mut dec_s).unwrap();
        assert_eq!(dec_s, raw_bytes, "strict mode must remain 100% bit-exact");
    }

    #[test]
    fn test_subfmt31_bf16_int_peel_full_65280_and_cascade_roundtrip() {
        use crate::codec::gpu_execution_metadata::parse_gpu_exec_meta_from_payload;
        use crate::stream::{parse_v3_payload_directory, v3_plane_slice};

        // 1. Exhaustive 65,536-pattern BF16 CPU round-trip:
        //    - Rows 0..1020 (`65,280` elements) hold EVERY finite BF16 pattern (`0x0000..=0x7F7F`
        //      and `0x8000..=0xFF7F`, including `+0.0`, `-0.0`, all 254 subnormals, and all normals).
        //    - Rows 1020..1040 (`1,280` elements, making `65` tiles = odd `tcount == 65` so Section B1
        //      exercises `((tcount + 2) & !1)` `0u32` alignment padding!) exercise:
        //      * Row 1020: all `+0.0` (`e_top == 0`, `0` halfwords, `0` patches).
        //      * Row 1021: all `-0.0` `0x8000` (`e_top == 8`, `cnt == 32` patches/lane).
        //      * Row 1022: all subnormals (`0x0001..0x0020`, `0x8001..0x8020`, `cnt == 32` patches/lane).
        //      * Row 1023: optimal anchor drop (`cand_e = 127 < max_exp = 128`) with high escape
        //        (`exp8 = 128 > et = 127` -> `|qA| == 127, u == 3`), in-window `a == 127` with
        //        `u in {0, 1, 2}` (`mant7 in {125, 126, 127}`), negative `mag == 128` (`qA == -1`),
        //        and `cnt in {1, 2, 3}` patches across lanes.
        //      * Rows 1024..1040: mixed deep-octave + negative high-escape + subnormal stress rows.
        let m = 1040usize; // 65 tiles (odd tcount >= 64)
        let k = 64usize;
        let mut raw_bytes = vec![0u8; m * k * 2];
        let mut idx = 0usize;
        for raw16 in 0u32..65536u32 {
            let exp8 = (raw16 >> 7) & 0xFF;
            if exp8 < 255 {
                let u = raw16 as u16;
                raw_bytes[idx * 2..idx * 2 + 2].copy_from_slice(&u.to_le_bytes());
                idx += 1;
            }
        }
        assert_eq!(idx, 65280);

        let mut set_elem = |r: usize, c: usize, u: u16| {
            let o = (r * k + c) * 2;
            raw_bytes[o..o + 2].copy_from_slice(&u.to_le_bytes());
        };
        // Row 1020: all +0.0 (already 0x0000).
        // Row 1021: all -0.0 (0x8000 -> 32 patches in lane0 and 32 patches in lane1).
        for c in 0..64usize {
            set_elem(1021, c, 0x8000u16);
        }
        // Row 1022: all non-zero subnormals.
        for c in 0..64usize {
            let sign = ((c as u16) & 1) << 15;
            let mant = (((c as u16) * 3 + 1) & 0x7F).max(1);
            set_elem(1022, c, sign | mant);
        }
        // Row 1023: 61 weights at exp8=126 mant7=64 (0.75), 1 high-escape at exp8=128 mant7=0 (2.0),
        // plus mant7 in {125, 126, 127} at exp8=127 (`a == 127, u in {0,1,2}`), and negative mag=128 (`qA == -1`).
        for c in 0..64usize {
            let u: u16 = match c {
                0 => 128u16 << 7,                    // +2.0 -> high escape when best_e == 127 (`qA = +127, u = 3`)
                1 => 0x8000u16 | (127u16 << 7) | 125, // a = 127, u = 0 (`qA = -127`)
                2 => (127u16 << 7) | 126,            // a = 127, u = 1 (`qA = +127`)
                3 => 0x8000u16 | (127u16 << 7) | 127, // a = 127, u = 2 (`qA = -127`)
                4 => 0x8000u16 | (120u16 << 7),      // de = 7 at et = 127, mag = 128 -> `qA = -1` (never 0!)
                8 => (105u16 << 7) | 17,             // lane1 patch 0 (`cnt = 3` in lane1: c = 8, 9, 10)
                9 => 0x8000u16,                      // lane1 patch 1 (`-0.0`)
                10 => 0x0042u16,                     // lane1 patch 2 (subnormal)
                _ => (126u16 << 7) | 64,             // +0.75 (`de = 1` at et = 127 -> `a = 48, bw = 2`)
            };
            set_elem(1023, c, u);
        }
        for r in 1024..1040usize {
            for c in 0..64usize {
                let u: u16 = if c == 0 {
                    0x8000u16 | (132u16 << 7) | 3 // negative high escape
                } else if c == 1 && (r & 1) == 0 {
                    (90u16 << 7) | 55 // deep octave escape (`cnt = 2` in lane0)
                } else {
                    let sign = (((r + c) & 1) as u16) << 15;
                    let de = ((c * 5 + r) % 6) as u16;
                    let mant = ((r * 17 + c * 11) & 0x7F) as u16;
                    sign | ((131u16 - de) << 7) | mant
                };
                set_elem(r, c, u);
            }
        }

        // Verify Row 1023 selects optimal `e_top = 127 < max_exp = 128` and preserves `qA = -1` at `c = 4`!
        let mut tile63_raw = [[0u64; 64]; 16];
        for rr in 0..16usize {
            for cc in 0..64usize {
                let o = ((1008 + rr) * k + cc) * 2;
                tile63_raw[rr][cc] = u16::from_le_bytes([raw_bytes[o], raw_bytes[o + 1]]) as u64;
            }
        }
        let t63 = encode_tile_bf16_int_peel(&tile63_raw);
        assert_eq!(t63.va_slices, 4);
        assert_eq!(t63.scale_bytes[15], 127, "row 1023 must drop anchor from 128 to 127");
        let r15_qa = unpack_va_wmma_iu8_dense_row_i8(&t63.va_bytes, 15);
        assert_eq!(r15_qa[0], 127, "high escape +2.0 must saturate Plane-A qA to +127");
        assert_eq!(r15_qa[4], -1, "negative mag=128 must encode centered qA = -1, never 0");

        let spec_c = TcasV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: DtypeCode::BF16 as u8,
            role: TensorRole::LinearWeight2D,
            accuracy_mode: AccuracyMode::OutputReferredBH7,
            bitwise_strict: false,
            m_rows: m as u32,
            k_cols: k as u32,
            ..Default::default()
        };
        let enc_c = encode_v3_swizzled_wave32_grid(
            &spec_c,
            AccuracyMode::OutputReferredBH7,
            &raw_bytes,
            &raw_bytes,
            m,
            k,
        )
        .unwrap();
        assert!(!enc_c.passthrough_preferred);
        assert!(enc_c.payload.len() < raw_bytes.len());
        let (_, meta_c, _) = parse_gpu_exec_meta_from_payload(&enc_c.payload)
            .unwrap()
            .expect("PLANE_ID_GPU_EXEC_META must be present");
        assert_eq!(meta_c.emax_exp8_off_u32, 0, "duplicate emax_exp8_bytes must be 0");
        assert_eq!(meta_c.emax_exp8_bytes_u32, 0, "duplicate emax_exp8_bytes must be 0");

        let (_, ents_c) = parse_v3_payload_directory(&enc_c.payload).unwrap();
        let swiz_c = ents_c
            .iter()
            .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0)
            .unwrap();
        let sh_c =
            parse_swizzled_tile_plane_header(v3_plane_slice(&enc_c.payload, swiz_c).unwrap())
                .unwrap();
        assert_eq!(sh_c.subfmt, TILE_SUBFMT_BF16_INT_PEEL);
        assert_eq!(sh_c.va_slices, 4);
        assert_eq!(sh_c.scale_fmt, TILE_SCALE_EXP8_16);
        assert_eq!(sh_c.aux_stride_64, 0);
        assert_eq!(sh_c.tile_count, 65);

        let mut dec_c = Vec::new();
        decode_tcas_v3(&enc_c.desc, &enc_c.payload, &mut dec_c).unwrap();
        assert_eq!(dec_c.len(), raw_bytes.len());
        for i in 0..(m * k) {
            let orig_u = u16::from_le_bytes([raw_bytes[i * 2], raw_bytes[i * 2 + 1]]);
            let got_u = u16::from_le_bytes([dec_c[i * 2], dec_c[i * 2 + 1]]);
            assert_eq!(
                got_u, orig_u,
                "subfmt 31 0-bit mismatch failure at i={i} (row={}, col={}): got=0x{got_u:04x} orig=0x{orig_u:04x}",
                i / k,
                i % k
            );
        }

        // Verify the remaining 256 non-finite u16 patterns (exp8 == 255: Inf/NaN) round-trip
        // bit-for-bit via passthrough, completing all 65,536 u16 patterns (`0x0000..=0xFFFF`).
        let mut nf_bytes = vec![0u8; 16 * 64 * 2];
        let mut nf_cnt = 0usize;
        for raw16 in 0u32..65536u32 {
            if ((raw16 >> 7) & 0xFF) == 255 {
                nf_bytes[nf_cnt * 2..nf_cnt * 2 + 2].copy_from_slice(&(raw16 as u16).to_le_bytes());
                nf_cnt += 1;
            }
        }
        assert_eq!(nf_cnt, 256);
        let spec_nf = TcasV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: DtypeCode::BF16 as u8,
            role: TensorRole::LinearWeight2D,
            accuracy_mode: AccuracyMode::OutputReferredBH7,
            bitwise_strict: false,
            m_rows: 16,
            k_cols: 64,
            ..Default::default()
        };
        let enc_nf = encode_v3_swizzled_wave32_grid(
            &spec_nf,
            AccuracyMode::OutputReferredBH7,
            &nf_bytes,
            &nf_bytes,
            16,
            64,
        )
        .unwrap();
        let mut dec_nf = Vec::new();
        decode_tcas_v3(&enc_nf.desc, &enc_nf.payload, &mut dec_nf).unwrap();
        assert_eq!(dec_nf, nf_bytes);

        // 2. Step A pure-integer cascade dominance:
        //    (a) Single-bucket 2:4 sparse INT4-valued BF16 (`448 B/tile < 1,040 B`) stays in subfmt 1.
        //    (b) Multi-bucket pure-integer cascade (`T0` + `subfmt 1` + `subfmt 2` + `subfmt 7`, `0` CSR,
        //        `cur_eff < eff31`) ALSO wins Step A directly without inflating to subfmt 31!
        let ms = 64usize;
        let ks = 256usize;
        let mut sp_bytes = vec![0u8; ms * ks * 2];
        for r in 0..ms {
            for c in 0..ks {
                let u: u16 = if (c & 3) < 2 {
                    let v = (((r + c) % 7) as i32) + 1;
                    // Exact BF16 integer in [1..=7] via integer bit table (`0` float ops)
                    match v {
                        1 => 0x3F80,
                        2 => 0x4000,
                        3 => 0x4040,
                        4 => 0x4080,
                        5 => 0x40A0,
                        6 => 0x40C0,
                        _ => 0x40E0,
                    }
                } else {
                    0u16
                };
                let i = r * ks + c;
                sp_bytes[i * 2..i * 2 + 2].copy_from_slice(&u.to_le_bytes());
            }
        }
        let spec_sp = TcasV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: DtypeCode::BF16 as u8,
            role: TensorRole::LinearWeight2D,
            accuracy_mode: AccuracyMode::OutputReferredBH7,
            bitwise_strict: false,
            m_rows: ms as u32,
            k_cols: ks as u32,
            ..Default::default()
        };
        let enc_sp = encode_v3_swizzled_wave32_grid(
            &spec_sp,
            AccuracyMode::OutputReferredBH7,
            &sp_bytes,
            &sp_bytes,
            ms,
            ks,
        )
        .unwrap();
        assert!(!enc_sp.passthrough_preferred);
        assert!(
            enc_sp.payload.len() < (ms / 16) * (ks / 64) * 1040,
            "sparse INT4 cascade matrix should stay strictly smaller than subfmt 31 Plane-A"
        );
        let mut dec_sp = Vec::new();
        decode_tcas_v3(&enc_sp.desc, &enc_sp.payload, &mut dec_sp).unwrap();
        assert_eq!(dec_sp, sp_bytes);

        // Multi-bucket Step A test: tiles 0..4 are T0 (`0 B`), tiles 4..12 are `subfmt 1` (`448 B`),
        // tiles 12..16 are dense INT4 `subfmt 2` (`576 B`) -> 2 swizzled buckets + T0 (`cur_info.2 == 2`),
        // `cur_eff` (~8 KB) << `eff31` (~17 KB).
        let mut mb_bytes = vec![0u8; ms * ks * 2];
        for r in 16..ms {
            let dense_i4 = r >= 48;
            for c in 0..ks {
                let u: u16 = if dense_i4 || (c & 3) < 2 {
                    match ((r + c) % 7) + 1 {
                        1 => 0x3F80,
                        2 => 0x4000,
                        3 => 0x4040,
                        4 => 0x4080,
                        5 => 0x40A0,
                        6 => 0x40C0,
                        _ => 0x40E0,
                    }
                } else {
                    0u16
                };
                let i = r * ks + c;
                mb_bytes[i * 2..i * 2 + 2].copy_from_slice(&u.to_le_bytes());
            }
        }
        let enc_mb = encode_v3_swizzled_wave32_grid(
            &spec_sp,
            AccuracyMode::OutputReferredBH7,
            &mb_bytes,
            &mb_bytes,
            ms,
            ks,
        )
        .unwrap();
        assert!(!enc_mb.passthrough_preferred);
        let (_, ents_mb) = parse_v3_payload_directory(&enc_mb.payload).unwrap();
        let swiz_mb: Vec<_> = ents_mb
            .iter()
            .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0)
            .collect();
        assert_eq!(swiz_mb.len(), 2, "multi-bucket Step A pure-int cascade must win directly");
        for e in &swiz_mb {
            let sh = parse_swizzled_tile_plane_header(v3_plane_slice(&enc_mb.payload, e).unwrap())
                .unwrap();
            assert_ne!(sh.subfmt, TILE_SUBFMT_BF16_INT_PEEL);
        }
        let mut dec_mb = Vec::new();
        decode_tcas_v3(&enc_mb.desc, &enc_mb.payload, &mut dec_mb).unwrap();
        assert_eq!(dec_mb, mb_bytes);
    }
}
