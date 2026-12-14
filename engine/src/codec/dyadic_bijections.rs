// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact dyadic floating-point decompositions, integer-nibble bijections, and 2-of-4 lane selectors.
//!
//! Re-exports canonical floating-point and micro-format bit conversions from `crate::common::float_formats`
//! and provides the codec-level bijections ordered chronologically from raw element byte readers through
//! normal/escape bit classification, count-leading-zeros (`clz`) bit recovery, multi-slice signed/unsigned
//! 4-bit nibble splitting, AMD Compute DNA (`CDNA`) carry-rippled signed-byte coalescing, 2-of-4 lane-pair
//! selector mappings, 4-bit NormalFloat (`NF4`) and dual-4-bit (`Dual-INT4`) splittings, exact dyadic
//! power-of-two factorizations, and single-plane exponent-delta (`ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ`) bitstreams.
//!
//! Used by: `crate::codec::{orthogonal_transforms, swizzled_matrix_tiles, exact_funnel_planes,
//! gpu_execution_metadata, cascade_selector}` and `engine/tests/`.
//! Calls: `crate::common::{binary_io, dtypes, float_formats, gpu_abi_layout}` and `crate::codec::descriptor_types`.

use crate::codec::descriptor_types::{
    DtypeCode, FloatFormat, FloatSpec, QuantTierV3, CANONICAL_2OF4_LUT,
};
use crate::common::binary_io::extract_le_bits_u64;
pub(crate) use crate::common::binary_io::{push_raw_elem_le, read_raw_elem_u64, write_raw_elem_u64};
pub(crate) use crate::common::float_formats::{neg_zero_dtype_pattern, neg_zero_float_mask};
use crate::common::gpu_abi_layout::{ENC_BALANCED_DUAL_S4, ENC_MIXED_S4_U4};

pub use crate::common::float_formats::{
    canonical_neg_zero_flush, e2m1_nib_to_f32, e2m1_pair_split, e8m0_ceil_from_f32, e8m0_to_f32,
    f16_bits_to_f32, f32_to_bf16_bits_rne_nan_safe, f32_to_e2m1_nib_fast,
    f32_to_e4m3fn_signed_byte_rne, f32_to_e5m2_signed_byte_rne, f32_to_f16_bits_rne_safe,
    f32_to_ue4m3_byte_exact, f8e4m3_to_f32, fp8_e4m3fn_to_i32_exact, next_down_f32,
    next_up_f32_pos, sign_extend_i4, ue4m3_to_bf16_bits, ue4m3_to_f32,
    unpack_nvfp4_nibble_to_dual_i4, unpack_nvfp4_u32_to_dual_i4,
};

/// Three-way lossless bit classification of a raw floating-point word (`<= 32` bits) for octave slicing.
///
/// Separates `+0.0` (`PlusZero`), finite normal numbers (`Normal` with implicit leading `1` restored),
/// and non-normal bit patterns (`Escape`, covering `-0.0`, subnormals, infinities, and not-a-numbers).
///
/// Used by: `classify_raw_bits`, `decompose_block_16`, `crate::codec::gpu_execution_metadata`,
/// and `crate::codec::cascade_selector`.
/// Calls: None.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightClass {
    /// Positive zero (`raw == 0`), requiring zero storage bits inside active octave slices.
    PlusZero,
    /// Finite IEEE-754 or Open Compute Project FP8 normal number with restored implicit `1` bit.
    Normal {
        /// Sign bit (`0` for positive, `1` for negative).
        sign: u32,
        /// Biased normal exponent (`1..=spec.max_normal_exp`).
        exp: u8,
        /// Signed integer significand `(-1)^sign * ((1 << spec.p_bits) | mant)`.
        signed_mant: i32,
    },
    /// Non-normal bit pattern (`-0.0`, subnormal, `+-Infinity`, or `NaN`) preserved verbatim in the escape stream.
    Escape(u32),
}

/// Classify a raw unsigned bit pattern `raw` (`<= 32` bits) under `spec` into `PlusZero`, `Normal`, or `Escape`.
///
/// Mathematical exactness: Every finite normal value has `1 <= exp <= spec.max_normal_exp` (excluding
/// `F8E4M3` `(exp=15, mant=7)` = `0x7F`/`0xFF` `NaN`), so restoring `(1 << p_bits) | mant` is a strict
/// bijection with `clz_recover_raw_bits` at `delta = 0..=3`, while all remaining bit patterns route to
/// `Escape(raw)` with `0`-bit loss.
///
/// Used by: `decompose_block_16`, `crate::codec::gpu_execution_metadata::pack_full_bf16_for_gpu_gemm`,
/// and `crate::codec::cascade_selector::try_pack_octave_2of4_clz_block_into`.
/// Calls: None (pure bitwise field extraction).
#[inline]
pub fn classify_raw_bits(spec: &FloatSpec, raw: u32) -> WeightClass {
    if raw == 0 {
        return WeightClass::PlusZero;
    }
    let e_mask = (1u32 << spec.e_bits) - 1;
    let m_mask = (1u32 << spec.p_bits) - 1;
    let sign = (raw >> (spec.e_bits + spec.p_bits)) & 1;
    let exp = (raw >> spec.p_bits) & e_mask;
    let mant = raw & m_mask;

    let is_escape = match spec.format {
        FloatFormat::F8E4M3 => exp == 0 || (exp == 15 && mant == 7),
        _ => exp == 0 || exp > spec.max_normal_exp,
    };

    if is_escape {
        WeightClass::Escape(raw)
    } else {
        let mag = ((1u32 << spec.p_bits) | mant) as i32;
        let signed_mant = if sign != 0 { -mag } else { mag };
        WeightClass::Normal {
            sign,
            exp: exp as u8,
            signed_mant,
        }
    }
}

/// Recover the exact IEEE-754 / FP8 bit pattern from pass maximum exponent `e_max` and octave-shifted
/// signed integer `q = (-1)^sign * ((1 << p_bits) | mant) << (3 - (e_max - exp))` using 32-bit
/// count-leading-zeros (`u32::leading_zeros`).
///
/// Mathematical exactness: Because `((1 << p_bits) | mant)` has its most-significant `1` bit at bit
/// `p_bits`, shifting left by `k = 3 - (e_max - exp) in 0..=3` places the leading `1` bit uniquely at
/// `p_bits + k = 31 - clz(|q|)`, recovering both `k` (hence `exp = e_max - (3 - k)`) and `mant`
/// (`(|q| >> k) - (1 << p_bits)`) with zero exponent bits stored per weight.
///
/// Used by: `crate::codec::cascade_selector::{decode_float_chunk, unpack_octave_2of4_clz_block}` and `crate::runtime`.
/// Calls: `i32::unsigned_abs`, `u32::leading_zeros`.
#[inline]
pub fn clz_recover_raw_bits(spec: &FloatSpec, e_max: u8, q: i32) -> u32 {
    if q == 0 {
        return 0;
    }
    let sign = if q < 0 { 1u32 } else { 0u32 };
    let abs_q = q.unsigned_abs();
    let clz = abs_q.leading_zeros();
    let k = (31 - clz) - spec.p_bits;
    debug_assert!(k <= 3, "octave shift k={} out of 0..=3 for q={}", k, q);
    let e = (e_max as u32) - (3 - k);
    let m = (abs_q >> k) - (1u32 << spec.p_bits);
    (sign << (spec.e_bits + spec.p_bits)) | (e << spec.p_bits) | m
}

/// Recover the exact 64-bit IEEE-754 `F64` bit pattern from 11-bit `e_max` and 56-bit octave-shifted
/// signed integer `q` via 64-bit count-leading-zeros (`u64::leading_zeros`).
///
/// Mathematical exactness: Identical bijection to `clz_recover_raw_bits` instantiated for `p_bits = 52`
/// (`k = (63 - clz(|q|)) - 52 in 0..=3`).
///
/// Used by: `crate::codec::cascade_selector::{decode_float_chunk_f64, unpack_octave_2of4_clz_block}` and
/// `crate::runtime::linear_executor::stream_legacy_cascade_v2_compat_blocks`.
/// Calls: `i64::unsigned_abs`, `u64::leading_zeros`, `u64::saturating_sub`.
#[inline]
pub fn clz_recover_raw_bits_f64(e_max: u16, q: i64) -> u64 {
    if q == 0 {
        return 0;
    }
    let sign = if q < 0 { 1u64 } else { 0u64 };
    let abs_q = q.unsigned_abs();
    let clz = abs_q.leading_zeros();
    let k = (63 - clz) - 52;
    debug_assert!(k <= 3, "F64 octave shift k={} out of 0..=3", k);
    let e = (e_max as u64).saturating_sub((3 - k) as u64);
    let m = (abs_q >> k) - (1u64 << 52);
    (sign << 63) | (e << 52) | m
}

/// One 4-octave pass over a 16-element block produced by `decompose_block_16`.
///
/// Holds the maximum biased exponent `e_max` among remaining active normal weights and the 16 aligned
/// signed integers `q[j] = signed_mant[j] << (3 - (e_max - exp[j]))` for weights within `e_max - 3..=e_max`.
///
/// Used by: `decompose_block_16`, `crate::codec::gpu_execution_metadata`, and `crate::codec::cascade_selector`.
/// Calls: None (plain data structure).
#[derive(Debug, Clone)]
pub struct OctavePass {
    /// Maximum biased normal exponent (`1..=254`) of this 4-octave window.
    pub e_max: u8,
    /// Octave-shifted signed integer mantissas (`0` for inactive or already-peeled lanes).
    pub q: [i32; 16],
}

/// Iteratively peel a 16-element raw bit block (`<= 32`-bit float format `spec`) into non-overlapping
/// 4-octave `OctavePass` windows plus verbatim `(lane_idx, raw_bits)` `escapes_out`.
///
/// Mathematical exactness: Each iteration selects `e_max = max_{j in active} exp[j]` and extracts every
/// active element with `e_max - exp[j] <= 3`, strictly shrinking `active_mask` on every iteration (`<= 16`
/// passes worst-case) while preserving every normal and escape bit pattern losslessly.
///
/// Used by: `crate::codec::gpu_execution_metadata::{pack_bf16_for_gpu_dequant, pack_f32_for_gpu_dequant,
/// pack_matrix_for_gpu_gemm}` and `crate::codec::cascade_selector::encode_float_chunk`.
/// Calls: `classify_raw_bits`.
pub fn decompose_block_16(
    spec: &FloatSpec,
    raw_block: &[u32; 16],
    escapes_out: &mut Vec<(usize, u32)>,
) -> Vec<OctavePass> {
    let mut active_mask: u16 = 0;
    let mut exps = [0u8; 16];
    let mut mants = [0i32; 16];

    for j in 0..16 {
        match classify_raw_bits(spec, raw_block[j]) {
            WeightClass::PlusZero => {}
            WeightClass::Escape(raw) => {
                escapes_out.push((j, raw));
            }
            WeightClass::Normal {
                exp, signed_mant, ..
            } => {
                active_mask |= 1u16 << j;
                exps[j] = exp;
                mants[j] = signed_mant;
            }
        }
    }

    let mut passes = Vec::new();
    while active_mask != 0 {
        let mut e_max = 0u8;
        for j in 0..16 {
            if (active_mask & (1u16 << j)) != 0 && exps[j] > e_max {
                e_max = exps[j];
            }
        }
        let mut q = [0i32; 16];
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
        passes.push(OctavePass { e_max, q });
    }
    passes
}

/// Split signed integer `q` (`<= 28` bits) into `n_slices` 4-bit nibbles: `out[0..n_slices-1]` are
/// unsigned nibbles in `0..=15` and `out[n_slices - 1]` is two's-complement signed `i4` in `[-8, +7]`.
///
/// Mathematical exactness: Under two's-complement arithmetic shift `>>`, `q == (q >> (4*(S-1))) * 16^(S-1)
/// + sum_{r=0..S-2} ((q >> (4*r)) & 0xF) * 16^r`, and `q == 0` maps to all-zero nibbles (`0` everywhere).
///
/// Used by: `crate::codec::gpu_execution_metadata::pack_pass_words_for_gpu` and
/// `crate::codec::cascade_selector::{encode_float_chunk, try_pack_octave_2of4_clz_block_into}`.
/// Calls: None (pure arithmetic shift and mask).
#[inline]
pub fn split_q_to_nibbles(q: i32, n_slices: usize, out: &mut [u8; 7]) {
    for r in 0..(n_slices - 1) {
        out[r] = ((q >> (4 * r)) & 0xF) as u8;
    }
    let top_shift = 4 * (n_slices - 1);
    let top_signed = q >> top_shift;
    debug_assert!(
        (-8..=7).contains(&top_signed),
        "top slice {} out of [-8, 7] for q={} (S={})",
        top_signed,
        q,
        n_slices
    );
    out[n_slices - 1] = (top_signed & 0xF) as u8;
}

/// Reconstruct signed integer `q` from `n_slices` nibbles produced by `split_q_to_nibbles`.
///
/// Mathematical exactness: Exact left-to-right Horner evaluation `sign_extend_i4(nibs[S-1]) * 16^(S-1) + ... + nibs[0]`.
///
/// Used by: `crate::codec::cascade_selector::{decode_float_chunk, unpack_octave_2of4_clz_block}`.
/// Calls: `sign_extend_i4`.
#[inline]
pub fn combine_nibbles_to_q(nibs: &[u8], n_slices: usize) -> i32 {
    let mut q = sign_extend_i4(nibs[n_slices - 1]);
    for r in (0..(n_slices - 1)).rev() {
        q = (q << 4) | ((nibs[r] & 0xF) as i32);
    }
    q
}

/// Split 64-bit signed integer `q` (`F64` 15-slice octave mantissa) into `S` 4-bit nibbles (`0..S-1`
/// unsigned `u4`, `S - 1` signed `i4` in `[-8, +7]`).
///
/// Used by: `crate::codec::cascade_selector::{encode_float_chunk_f64, try_pack_octave_2of4_clz_block_into}`.
/// Calls: None.
#[inline]
pub(crate) fn split_q_i64_to_nibbles<const S: usize>(q: i64, out: &mut [u8; S]) {
    for r in 0..(S - 1) {
        out[r] = ((q >> (4 * r)) & 0xF) as u8;
    }
    let top_shift = 4 * (S - 1);
    let top_signed = q >> top_shift;
    debug_assert!((-8..=7).contains(&top_signed));
    out[S - 1] = (top_signed & 0xF) as u8;
}

/// Reconstruct 64-bit signed integer `q` from `n_slices` nibbles produced by `split_q_i64_to_nibbles`.
///
/// Used by: `crate::codec::cascade_selector::{decode_float_chunk_f64, unpack_octave_2of4_clz_block}`.
/// Calls: `sign_extend_i4`.
#[inline]
pub(crate) fn combine_nibbles_to_q_i64(nibs: &[u8], n_slices: usize) -> i64 {
    let mut q = sign_extend_i4(nibs[n_slices - 1]) as i64;
    for r in (0..(n_slices - 1)).rev() {
        q = (q << 4) | ((nibs[r] & 0xF) as i64);
    }
    q
}

/// Coalesce signed integer `q` in `[-2^(4S-1)+8, +2^(4S-1)-8]` into `B = ceil(S / 2)` signed `i8`
/// bytes `c_0..c_{B-1}` via carry-ripple so AMD Instinct (`CDNA` 3/4) signed `INT8` Matrix Cores
/// evaluate `sum_{r=0}^{B-1} c_r * 256^r == q` directly without unsigned byte instructions.
///
/// Mathematical exactness: At each step, `c = (rem & 0xFF) as i8` lies in `[-128, +127]` and
/// `carry = (rem >> 7) & 1` satisfies `rem == 256 * ((rem >> 8) + carry) + c`; when `q == 0`, every
/// emitted byte `c_r == 0`, preserving 2-of-4 sparsity identically across all `B` byte planes.
///
/// Used by: `reconstruct_q_from_signed_bytes` parity tests (`engine/tests/exhaustive_parity.rs`).
/// Calls: None (exact integer carry-ripple).
pub fn coalesce_q_to_signed_bytes(q: i32, n_nibble_slices: usize) -> Vec<i8> {
    let b_len = n_nibble_slices.div_ceil(2);
    let mut out = Vec::with_capacity(b_len);
    let mut rem = q;
    for _ in 0..b_len {
        let c = (rem & 0xFF) as u8 as i8;
        let carry = (rem >> 7) & 1;
        rem = (rem >> 8) + carry;
        out.push(c);
    }
    debug_assert_eq!(
        rem, 0,
        "non-zero residual {} after carry-ripple for q={} (S={})",
        rem, q, n_nibble_slices
    );
    out
}

/// Reconstruct signed 32-bit integer `q = sum_{idx} (bytes[idx] as i64) * 256^idx` from carry-rippled
/// signed bytes emitted by `coalesce_q_to_signed_bytes`.
///
/// Used by: `engine/tests/exhaustive_parity.rs`.
/// Calls: None.
pub fn reconstruct_q_from_signed_bytes(bytes: &[i8]) -> i32 {
    let mut acc: i64 = 0;
    for (idx, &b) in bytes.iter().enumerate() {
        acc += (b as i64) << (8 * idx);
    }
    acc as i32
}

/// Map an ordered lane pair `(l0, l1)` with `0 <= l0 < l1 < 4` onto its canonical 4-bit AMD `v_swmmac`
/// 2-of-4 selector nibble (`l0 | (l1 << 2)` from `CANONICAL_2OF4_LUT = 0x00ED_9C84`).
///
/// Mathematical exactness: The 6 ordered pairs `{(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)}` map bijectively
/// to `{0x4, 0x8, 0xC, 0x9, 0xD, 0xE}` where `sel & 3 == l0` and `(sel >> 2) & 3 == l1`.
///
/// Used by: `encode_quad_3mode`, `encode_quad_3mode_i64`, `select_2of4_quad_top2`, and
/// `crate::codec::{swizzled_matrix_tiles, cascade_selector}`.
/// Calls: None (constant table shift).
#[inline]
pub fn canonical_selector_for_pair(l0: usize, l1: usize) -> u8 {
    let rank = match (l0, l1) {
        (0, 1) => 0,
        (0, 2) => 1,
        (0, 3) => 2,
        (1, 2) => 3,
        (1, 3) => 4,
        (2, 3) => 5,
        _ => unreachable!("invalid canonical 2:4 pair ({}, {})", l0, l1),
    };
    ((CANONICAL_2OF4_LUT >> (4 * rank)) & 0xF) as u8
}

/// Map combinadic pair rank `0..=5` directly to its canonical 4-bit 2-of-4 selector nibble via the
/// packed 64-bit register table `0x04040E0D_090C0804` matching GPU `v_perm_b32`.
///
/// Used by: `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: None.
#[inline]
pub fn sparse_2of4_rank_to_selector(rank: u8) -> u8 {
    const HI: u32 = 0x0404_0E0D;
    const LO: u32 = 0x090C_0804;
    let r = (rank.min(5)) as u32;
    let word = if r < 4 { LO } else { HI };
    ((word >> (8 * (r & 3))) & 0xF) as u8
}

/// Extract ordered lane indices `(l0, l1) = (sel & 3, (sel >> 2) & 3)` from a 4-bit 2-of-4 selector nibble.
///
/// Used by: `engine/tests/` and sparse quad decoders.
/// Calls: None.
#[inline]
pub fn sparse_2of4_selector_to_lanes(sel: u8) -> (usize, usize) {
    let s = sel & 0xF;
    ((s & 3) as usize, ((s >> 2) & 3) as usize)
}

/// Return the 4-bit 2-of-4 selector nibble of the complementary lane pair `{0,1,2,3} \ {l0, l1}`
/// for combinadic rank `0..=5` (`0x0E0E0408_0C090D0E`).
///
/// Mathematical exactness: Partitioning `{0,1,2,3}` into a primary 2-of-4 pair and its disjoint
/// complement pair decomposes any dense 4-lane quad into two exact 2-of-4 sparse operations.
///
/// Used by: `engine/tests/`.
/// Calls: None.
#[inline]
pub fn sparse_2of4_selector_complement(rank: u8) -> u8 {
    const HI: u32 = 0x0E0E_0408;
    const LO: u32 = 0x0C09_0D0E;
    let r = (rank.min(5)) as u32;
    let word = if r < 4 { LO } else { HI };
    ((word >> (8 * (r & 3))) & 0xF) as u8
}

/// Select the two lanes `(l0 < l1)` of largest magnitude `|vals[i]|` in a 4-element quad (breaking
/// ties deterministically toward lower lane indices), returning `(selector_nibble, l0, l1)`.
///
/// Mathematical exactness: Maximizing `|vals[l0]|^2 + |vals[l1]|^2` minimizes the dropped L2 residual
/// energy among all `6` possible 2-of-4 support pairs.
///
/// Used by: `crate::codec::{swizzled_matrix_tiles, cascade_selector}` and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `canonical_selector_for_pair`.
#[inline]
pub fn select_2of4_quad_top2(vals: &[f64; 4]) -> (u8, usize, usize) {
    let a = [vals[0].abs(), vals[1].abs(), vals[2].abs(), vals[3].abs()];
    let mut best0 = 0usize;
    for i in 1..4 {
        if a[i] > a[best0] {
            best0 = i;
        }
    }
    let mut best1 = if best0 == 0 { 1 } else { 0 };
    for i in 0..4 {
        if i != best0 && a[i] > a[best1] {
            best1 = i;
        }
    }
    let (l0, l1) = if best0 < best1 {
        (best0, best1)
    } else {
        (best1, best0)
    };
    (canonical_selector_for_pair(l0, l1), l0, l1)
}

/// Extract the canonical 4-bit `2:4` structured sparse selector `(selector_nibble, l0, l1)` (`0 <= l0 < l1 < 4`)
/// for a 4-lane boolean active mask `active` when at most 2 lanes are nonzero (`None` if `3` or `4` lanes are active).
///
/// Mathematical exactness: Maps `0` active lanes to `(0x4, 0, 1)`, `1` active lane `s` to `(0x4, 0, 1)` for
/// `s < 2` or `(0xE, 2, 3)` for `s >= 2` (pairing with a `0` partner lane), and `2` active lanes `(l0 < l1)` to
/// `canonical_selector_for_pair(l0, l1)`, matching `Sparse2of4AndCoalescing.lean::quad_3mode_2of4_decomposition_exact`.
///
/// Used by: `crate::codec::{swizzled_matrix_tiles, cascade_selector}` across all `2:4` sparse encoders (`Core Rule 2`).
/// Calls: `canonical_selector_for_pair`.
#[inline]
pub fn select_exact_2of4_pair_quad(active: [bool; 4]) -> Option<(u8, usize, usize)> {
    let mut nz = [0usize; 4];
    let mut nnz = 0usize;
    for (idx, &is_nz) in active.iter().enumerate() {
        if is_nz {
            nz[nnz] = idx;
            nnz += 1;
        }
    }
    let (l0, l1) = match nnz {
        0 => (0, 1),
        1 => {
            if nz[0] < 2 {
                (0, 1)
            } else {
                (2, 3)
            }
        }
        2 => (nz[0], nz[1]),
        _ => return None,
    };
    Some((canonical_selector_for_pair(l0, l1), l0, l1))
}

/// Result of classifying a 4-lane integer quad into 3-mode `BAOST-4` (`0` = all-zero `0`-op,
/// `1` = `<= 2` nonzeros `1`-op 2-of-4 sparse, `2` = `3..=4` nonzeros `2`-op `{0,1} + {2,3}` dense).
///
/// Used by: `encode_quad_3mode`, `crate::codec::gpu_execution_metadata::pack_pass_words_for_gpu`,
/// and `crate::codec::cascade_selector`.
/// Calls: None.
#[derive(Debug, Clone, Copy)]
pub struct QuadEncoding {
    /// Two-bit quad execution mode (`0`, `1`, or `2`).
    pub mode: u8,
    /// Canonical 4-bit 2-of-4 selector nibble present iff `mode == 1`.
    pub selector: Option<u8>,
    /// Active values (`0`, `2`, or `4` valid entries in `active_vals[..active_len]`).
    pub active_vals: [i32; 4],
    /// Count of active entries (`0`, `2`, or `4`).
    pub active_len: usize,
}

/// Classify a 4-lane `i32` quad into `QuadEncoding` (`mode 0` zero, `mode 1` 2-of-4 sparse, `mode 2` dense).
///
/// Mathematical exactness: Single-nonzero quads pair lane `0|1` as `(0, 1)` and lane `2|3` as `(2, 3)`
/// (with the partner lane carrying `0`), ensuring `l0 < l1` always holds without losing zero values.
///
/// Used by: `crate::codec::gpu_execution_metadata::pack_pass_words_for_gpu` and
/// `crate::codec::cascade_selector::{encode_float_chunk, encode_nvfp4_chunk, try_pack_octave_2of4_clz_block_into}`.
/// Calls: `canonical_selector_for_pair`.
#[inline]
pub fn encode_quad_3mode(quad: &[i32; 4]) -> QuadEncoding {
    let mut nz_lanes = [0usize; 4];
    let mut nnz = 0usize;
    for (idx, &v) in quad.iter().enumerate() {
        if v != 0 {
            nz_lanes[nnz] = idx;
            nnz += 1;
        }
    }
    match nnz {
        0 => QuadEncoding {
            mode: 0,
            selector: None,
            active_vals: [0; 4],
            active_len: 0,
        },
        1 => {
            let s = nz_lanes[0];
            let (l0, l1) = match s {
                0 | 1 => (0, 1),
                _ => (2, 3),
            };
            QuadEncoding {
                mode: 1,
                selector: Some(canonical_selector_for_pair(l0, l1)),
                active_vals: [quad[l0], quad[l1], 0, 0],
                active_len: 2,
            }
        }
        2 => {
            let (l0, l1) = (nz_lanes[0], nz_lanes[1]);
            QuadEncoding {
                mode: 1,
                selector: Some(canonical_selector_for_pair(l0, l1)),
                active_vals: [quad[l0], quad[l1], 0, 0],
                active_len: 2,
            }
        }
        _ => QuadEncoding {
            mode: 2,
            selector: None,
            active_vals: *quad,
            active_len: 4,
        },
    }
}

/// 64-bit integer counterpart of `encode_quad_3mode` used for 15-slice `F64` octave passes.
///
/// Used by: `crate::codec::cascade_selector::{encode_float_chunk_f64, try_pack_octave_2of4_clz_block_into}`.
/// Calls: `canonical_selector_for_pair`.
#[inline]
pub(crate) fn encode_quad_3mode_i64(quad: &[i64; 4]) -> (u8, Option<u8>, [i64; 4], usize) {
    let mut nz_lanes = [0usize; 4];
    let mut nnz = 0usize;
    for (idx, &v) in quad.iter().enumerate() {
        if v != 0 {
            nz_lanes[nnz] = idx;
            nnz += 1;
        }
    }
    match nnz {
        0 => (0, None, [0; 4], 0),
        1 => {
            let s = nz_lanes[0];
            let (l0, l1) = match s {
                0 | 1 => (0, 1),
                _ => (2, 3),
            };
            (
                1,
                Some(canonical_selector_for_pair(l0, l1)),
                [quad[l0], quad[l1], 0, 0],
                2,
            )
        }
        2 => {
            let (l0, l1) = (nz_lanes[0], nz_lanes[1]);
            (
                1,
                Some(canonical_selector_for_pair(l0, l1)),
                [quad[l0], quad[l1], 0, 0],
                2,
            )
        }
        _ => (2, None, *quad, 4),
    }
}

/// Lift a 4-bit `NVFP4` `E2M1` nibble (`0x0..=0xF`, excluding `-0.0 = 0x8`) to exact integer
/// `q = 2 * E2M1(nib)` in `{-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12}`, returning
/// `None` for `0x8` (`-0.0`) so bitwise-strict codecs route `-0.0` to the escape stream.
///
/// Mathematical exactness: Every finite `E2M1` value lies in `(1/2) * Z`, so multiplying by `2`
/// maps all 15 distinct numerical values bijectively into `[-12, +12]` (`q_to_e2m1_nibble` inverse).
///
/// Used by: `crate::codec::cascade_selector::encode_nvfp4_chunk`.
/// Calls: None.
#[inline]
pub fn e2m1_nibble_to_q(nib: u8) -> Option<i32> {
    match nib & 0xF {
        0x0 => Some(0),
        0x1 => Some(1),
        0x2 => Some(2),
        0x3 => Some(3),
        0x4 => Some(4),
        0x5 => Some(6),
        0x6 => Some(8),
        0x7 => Some(12),
        0x8 => None,
        0x9 => Some(-1),
        0xA => Some(-2),
        0xB => Some(-3),
        0xC => Some(-4),
        0xD => Some(-6),
        0xE => Some(-8),
        0xF => Some(-12),
        _ => unreachable!(),
    }
}

/// Invert `e2m1_nibble_to_q`, mapping `q = 2 * v` back to its canonical 4-bit `E2M1` nibble (`0x0..=0xF` \ `{0x8}`).
///
/// Used by: `crate::codec::cascade_selector::decode_nvfp4_chunk`.
/// Calls: None.
#[inline]
pub fn q_to_e2m1_nibble(q: i32) -> Result<u8, String> {
    match q {
        0 => Ok(0x0),
        1 => Ok(0x1),
        2 => Ok(0x2),
        3 => Ok(0x3),
        4 => Ok(0x4),
        6 => Ok(0x5),
        8 => Ok(0x6),
        12 => Ok(0x7),
        -1 => Ok(0x9),
        -2 => Ok(0xA),
        -3 => Ok(0xB),
        -4 => Ok(0xC),
        -6 => Ok(0xD),
        -8 => Ok(0xE),
        -12 => Ok(0xF),
        other => Err(format!("invalid NVFP4 lifted 2*v integer {}", other)),
    }
}

/// Split lifted `NVFP4` integer `q in [-12, +12]` into two balanced signed 4-bit nibbles `(nib_hi, nib_lo)`
/// each in `[-6, +6] subset [-8, +7]` such that `sign_extend_i4(nib_hi) + sign_extend_i4(nib_lo) == q`.
///
/// Used by: `crate::codec::cascade_selector::encode_nvfp4_chunk`.
/// Calls: None.
#[inline]
pub fn split_nvfp4_dual_i4(q: i32) -> (u8, u8) {
    let q_hi = q / 2;
    let q_lo = q - q_hi;
    debug_assert!((-6..=6).contains(&q_hi) && (-6..=6).contains(&q_lo));
    ((q_hi & 0xF) as u8, (q_lo & 0xF) as u8)
}

/// Recombine a balanced `NVFP4` dual-nibble pair `(nib_hi, nib_lo)` via `sign_extend_i4(nib_hi) + sign_extend_i4(nib_lo)`.
///
/// Used by: `crate::codec::cascade_selector::decode_nvfp4_chunk`.
/// Calls: `sign_extend_i4`.
#[inline]
pub fn combine_nvfp4_dual_i4(nib_hi: u8, nib_lo: u8) -> i32 {
    sign_extend_i4(nib_hi) + sign_extend_i4(nib_lo)
}

/// Compute the exact 16-weight `E2M1` sum `2 * sum_{j=0..15} E2M1(w_j)` over two packed 32-bit words
/// (`8` nibbles per `u32`) using SIMD-within-a-register (`SWAR`) byte accumulation (`* 0x0101_0101 >> 24`).
///
/// Mathematical exactness: Each group of 4 magnitudes sums to at most `4 * 12 = 48 <= 255`, preventing
/// byte-lane carry spillover during multiplication by `0x0101_0101`; subtracting `2 * neg` from `pos`
/// (`pos` includes all 16 magnitudes) yields the exact signed sum `sum_pos - sum_neg`.
///
/// Used by: `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `u32::wrapping_mul`.
#[inline]
pub fn sum16_paired_e2m1_packed(w_lo_u32: u32, w_hi_u32: u32) -> i32 {
    let sum8 = |w: u32| -> i32 {
        let mut pos = 0u32;
        let mut neg = 0u32;
        for s in [0u32, 4u32] {
            let wn = (w >> s) & 0x0707_0707;
            let sgn = ((w >> (s + 3)) & 0x0101_0101) * 0xFF;
            let mut mags = 0u32;
            for b in 0..4 {
                let m = (wn >> (8 * b)) & 7;
                let lut = if m < 4 { 0x0302_0100u32 } else { 0x0C08_0604u32 };
                let val = (lut >> (8 * (m & 3))) & 0xFF;
                mags |= val << (8 * b);
            }
            let p = ((mags.wrapping_mul(0x0101_0101)) >> 24) & 0xFF;
            let n = (((mags & sgn).wrapping_mul(0x0101_0101)) >> 24) & 0xFF;
            pos += p;
            neg += n;
        }
        (pos as i32) - 2 * (neg as i32)
    };
    sum8(w_lo_u32) + sum8(w_hi_u32)
}

/// Sixteen integer codebook levels `Q_16 in [-119, +119]` approximating `119 * NF4_QLORA_LEVELS`
/// for two-slice `Dual-INT4` (`16 * q_hi + q_lo`) Matrix-Core execution.
///
/// Used by: `quantize_f64_to_nf4_q16`, `nf4_q16_to_dual_i4`, and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: None (constant array).
pub const NF4_Q16_LEVELS: [i8; 16] = [
    -119, -90, -70, -55, -41, -29, -17, -6, 6, 17, 29, 41, 55, 70, 90, 119,
];

/// Exact 16-entry `QLoRA` (`bitsandbytes`) 4-bit NormalFloat (`NF4`) floating-point codebook in `[-1.0, +1.0]`.
///
/// Used by: `raw_elem_to_f64`, `f64_to_nearest_raw_elem`, `crate::codec::swizzled_matrix_tiles`,
/// `crate::codec::cascade_selector`, and `engine/tests/`.
/// Calls: None (constant array).
pub const NF4_QLORA_LEVELS: [f64; 16] = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
];

/// Decode a 4-bit `NF4` index `code` (`0..=15`) into two signed `i4` values `(q_hi, q_lo)` in `[-8, +7]`
/// satisfying `16 * q_hi + q_lo == NF4_Q16_LEVELS[code & 0xF]` via 4 register lookup words.
///
/// Used by: `crate::codec::cascade_selector` and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `sign_extend_i4`.
#[inline]
pub fn nf4_q16_to_dual_i4(code: u8) -> (i8, i8) {
    const LUT0_HI: u32 = 0xA0FF_3E7D;
    const LUT0_LO: u32 = 0x9DAC_6A99;
    const LUT1_HI: u32 = 0x77A6_6473;
    const LUT1_LO: u32 = 0x93D2_1160;
    let c = (code & 0xF) as u32;
    let word = match c >> 2 {
        0 => LUT0_LO,
        1 => LUT0_HI,
        2 => LUT1_LO,
        _ => LUT1_HI,
    };
    let byte = ((word >> (8 * (c & 3))) & 0xFF) as u8;
    (sign_extend_i4(byte & 0xF) as i8, sign_extend_i4(byte >> 4) as i8)
}

/// Quantize `val / scale_hw` to the nearest entry index (`0..=15`) in `NF4_Q16_LEVELS`.
///
/// Used by: `crate::codec::cascade_selector` and `NF4` tests.
/// Calls: None.
#[inline]
pub fn quantize_f64_to_nf4_q16(val: f64, scale_hw: f64) -> u8 {
    if scale_hw <= 0.0 || !val.is_finite() {
        return 7;
    }
    let norm = val / scale_hw;
    let mut best_idx = 0u8;
    let mut best_err = f64::INFINITY;
    for (idx, &lvl) in NF4_Q16_LEVELS.iter().enumerate() {
        let err = (norm - (lvl as f64)).abs();
        if err < best_err {
            best_err = err;
            best_idx = idx as u8;
        }
    }
    best_idx
}

/// Split signed 8-bit integer `q in [-128, +127]` into `(hi_s4 in [-8, +7], lo_u4 in [0, 15])`
/// satisfying `16 * hi_s4 + lo_u4 == q` (`ENC_MIXED_S4_U4`).
///
/// Mathematical exactness: Arithmetic right shift `q >> 4` lies in `[-8, +7]` for all `i8` values
/// and `(q & 0xF)` supplies the exact non-negative remainder in `[0, 15]`.
///
/// Used by: `crate::codec::{swizzled_matrix_tiles, cascade_selector}` and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: None.
#[inline]
pub fn mixed_s4u4_split(q: i8) -> (i8, u8) {
    let qi = q as i32;
    let hi = (qi >> 4) as i8;
    let lo = (qi & 0xF) as u8;
    (hi, lo)
}

/// Recombine `(hi_s4, lo_u4)` via `16 * hi_s4 + (lo_u4 & 0xF)` (`mixed_s4u4_split` inverse).
///
/// Used by: `crate::codec::cascade_selector` and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: None.
#[inline]
pub fn mixed_s4u4_combine(hi: i8, lo: u8) -> i8 {
    (((hi as i32) << 4) + ((lo & 0xF) as i32)) as i8
}

/// Peel any signed 32-bit integer `v` (`-2^31 <= v + 8 <= 2^31 - 1`) into `(hi, lo_s4)` where
/// `hi = (v + 8) >> 4` (`Int.ediv (v + 8) 16`) and `lo_s4 = (v - 16 * hi) as i8` in `[-8, +7]`,
/// satisfying `16 * hi + (lo_s4 as i32) == v` and `lo_s4 == 0 <-> v % 16 == 0`.
///
/// Mathematical exactness: Certified by `Hadamard64AndResidualPeeling.lean::signed_coarse_s4_2of4_peel_bijection_exact`
/// (`L1163-1329`) and `Hadamard64AndResidualPeeling.lean::fine_slice_2of4_16x_distortion_cut` (`L901`):
/// bijective and unique across `[16 * HiMin - 8, 16 * HiMax + 7]` covering both `subfmt 4`
/// (`HiMin = -8, HiMax = 7, v in [-136, +119]`) and `subfmt 9` (`HiMin = -128, HiMax = 127, v in [-2056, +2039]`),
/// composable with `Sparse2of4AndCoalescing.lean::quad_3mode_2of4_decomposition_exact` (`L187`).
///
/// Used by: `balanced_dual_s4_split`, `unsigned_mid_riser_split`,
/// `crate::codec::swizzled_matrix_tiles::{pack_subfmt4_fine_iu4_from_q8, pack_subfmt9_iu8_sp4_from_q12}`,
/// `crate::codec::exact_funnel_planes::encode_v3_multidtype_lpb7_funnel_grid`, and unit tests.
/// Calls: None.
#[inline]
pub fn peel_signed_coarse_plus_s4(v: i32) -> (i32, i8) {
    let hi = (v + 8) >> 4;
    let lo = (v - 16 * hi) as i8;
    debug_assert!((-8..=7).contains(&lo) && 16 * hi + (lo as i32) == v);
    (hi, lo)
}

/// Split clamped signed integer `q in [-128, +119]` into two signed 4-bit nibbles `(hi_s4, lo_s4)`
/// both in `[-8, +7]` satisfying `16 * hi_s4 + lo_s4 == clamp(q, -128, 119)` (`ENC_BALANCED_DUAL_S4`).
///
/// Mathematical exactness: Delegates to `peel_signed_coarse_plus_s4` (`Hadamard64AndResidualPeeling.lean::t4_three_dual_int4_codecs_exact`
/// `L1024` and `signed_coarse_s4_2of4_peel_bijection_exact` `L1163`) after clamping `q` into `[-128, 119]`.
///
/// Used by: `pack_dual_int4_block64_body`, `crate::codec::cascade_selector`, and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `i32::clamp`, `peel_signed_coarse_plus_s4`.
#[inline]
pub fn balanced_dual_s4_split(q: i8) -> (i8, i8) {
    let qc = (q as i32).clamp(-128, 119);
    let (hi, lo) = peel_signed_coarse_plus_s4(qc);
    (hi as i8, lo)
}

/// Recombine two signed 4-bit values `(hi_s4, lo_s4)` via `16 * hi_s4 + lo_s4` (`balanced_dual_s4_split` inverse).
///
/// Used by: `crate::codec::cascade_selector` and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: None.
#[inline]
pub fn balanced_dual_s4_combine(hi: i8, lo: i8) -> i8 {
    (((hi as i32) << 4) + (lo as i32)) as i8
}

/// Pack 64 signed 8-bit integers `qs_i8` (`[-128, +127]`) and `scale_f32` into a `68`-byte
/// `block_size == 64` `Dual-INT4` (`T4`) payload, selecting symmetric `ENC_BALANCED_DUAL_S4`
/// (`16 * s4_hi + s4_lo`) whenever every entry satisfies `q <= 119` (`min(q, 119) == q`) and
/// `ENC_MIXED_S4_U4` (`16 * s4_hi + u4_lo`) when any entry lies in `120..=127`.
///
/// Mathematical exactness: Certified by `Hadamard64AndResidualPeeling.lean::t4_three_dual_int4_codecs_exact`
/// (`L1024`), avoiding signed/unsigned nibble mode switching whenever `max_j qs_i8[j] <= 119` while
/// covering all 256 `i8` values losslessly (`Contract 3`: `block_size == 64` `Dual-INT4` only; swizzled
/// `subfmt 6` remains strictly `ENC_MIXED_S4_U4`).
///
/// Used by: `crate::codec::cascade_selector` (`try_encode_t4_natural_dual_or_int8_block64` and `H_64` `T4`).
/// Calls: `balanced_dual_s4_split`, `mixed_s4u4_split`.
#[inline]
pub fn pack_dual_int4_block64_body(qs_i8: &[i8; 64], scale_f32: f32) -> (u8, Vec<u8>) {
    let use_balanced = qs_i8.iter().all(|&q| q <= 119);
    let mut hi_bytes = [0u8; 32];
    let mut lo_bytes = [0u8; 32];
    if use_balanced {
        for p in 0..32 {
            let (h0, l0) = balanced_dual_s4_split(qs_i8[p * 2]);
            let (h1, l1) = balanced_dual_s4_split(qs_i8[p * 2 + 1]);
            hi_bytes[p] = ((h0 as u8) & 0xF) | (((h1 as u8) & 0xF) << 4);
            lo_bytes[p] = ((l0 as u8) & 0xF) | (((l1 as u8) & 0xF) << 4);
        }
    } else {
        for p in 0..32 {
            let (h0, l0) = mixed_s4u4_split(qs_i8[p * 2]);
            let (h1, l1) = mixed_s4u4_split(qs_i8[p * 2 + 1]);
            hi_bytes[p] = ((h0 as u8) & 0xF) | (((h1 as u8) & 0xF) << 4);
            lo_bytes[p] = (l0 & 0xF) | ((l1 & 0xF) << 4);
        }
    }
    let mut payload = Vec::with_capacity(68);
    payload.extend_from_slice(&scale_f32.to_bits().to_le_bytes());
    payload.extend_from_slice(&hi_bytes);
    payload.extend_from_slice(&lo_bytes);
    let enc = if use_balanced {
        ENC_BALANCED_DUAL_S4
    } else {
        ENC_MIXED_S4_U4
    };
    (enc, payload)
}

/// Bijectively split any unsigned byte `u in [0, 255]` into two signed 4-bit values `(s_hi, s_lo)`
/// in `[-8, +7]` via mid-riser centering `d = u - 136 in [-136, +119]` (`ENC_UNSIGNED_MID_RISER`).
///
/// Mathematical exactness: Delegates to `peel_signed_coarse_plus_s4((u as i32) - 136)`
/// (`Hadamard64AndResidualPeeling.lean::signed_coarse_s4_2of4_peel_bijection_exact`, `L1163`),
/// spanning all 256 integers `[-136, +119]` without gaps or collisions so `16 * s_hi + s_lo + 136 == u`.
///
/// Used by: `crate::codec::cascade_selector` and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `peel_signed_coarse_plus_s4`.
#[inline]
pub fn unsigned_mid_riser_split(u: u8) -> (i8, i8) {
    let (s_hi, s_lo) = peel_signed_coarse_plus_s4((u as i32) - 136);
    (s_hi as i8, s_lo)
}

/// Recombine `(s_hi, s_lo)` via `16 * s_hi + s_lo + 136` into the original unsigned byte `u in [0, 255]`.
///
/// Used by: `crate::codec::cascade_selector` and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: None.
#[inline]
pub fn unsigned_mid_riser_combine(s_hi: i8, s_lo: i8) -> u8 {
    (16 * (s_hi as i32) + (s_lo as i32) + 136) as u8
}

/// Convert a raw unsigned bit pattern `raw` of `dtype` into its exact `f64` numerical value
/// (preserving IEEE `+-Infinity` and `NaN` for floating-point formats).
///
/// Used by: `crate::codec::{swizzled_matrix_tiles, exact_funnel_planes, cascade_selector}`.
/// Calls: `FloatFormat::raw_bits_to_f64`, `sign_extend_i4`, `e2m1_nib_to_f32`.
#[inline]
pub(crate) fn raw_elem_to_f64(dtype: DtypeCode, raw: u64) -> f64 {
    match dtype {
        DtypeCode::F8E5M2 => FloatFormat::F8E5M2.raw_bits_to_f64(raw as u32),
        DtypeCode::F8E4M3 => FloatFormat::F8E4M3.raw_bits_to_f64(raw as u32),
        DtypeCode::BF16 => FloatFormat::BF16.raw_bits_to_f64(raw as u32),
        DtypeCode::F16 => FloatFormat::F16.raw_bits_to_f64(raw as u32),
        DtypeCode::F32 => FloatFormat::F32.raw_bits_to_f64(raw as u32),
        DtypeCode::F64 => f64::from_bits(raw),
        DtypeCode::I8 => (raw as u8 as i8) as f64,
        DtypeCode::U8 => (raw as u8) as f64,
        DtypeCode::I4 => sign_extend_i4(raw as u8) as f64,
        DtypeCode::U4 => (raw & 0xF) as f64,
        DtypeCode::Nvfp4 => e2m1_nib_to_f32(raw as u8) as f64,
        DtypeCode::Nf4 => NF4_QLORA_LEVELS[(raw & 0xF) as usize],
        DtypeCode::I16 => (raw as u16 as i16) as f64,
        DtypeCode::U16 => (raw as u16) as f64,
        DtypeCode::I32 => (raw as u32 as i32) as f64,
        DtypeCode::U32 => (raw as u32) as f64,
        DtypeCode::I64 => (raw as i64) as f64,
        DtypeCode::U64 => raw as f64,
        DtypeCode::Bool => f64::from(raw != 0),
        DtypeCode::Other => (raw & 0xFF) as f64,
    }
}

/// Round an `f64` value `val` to the nearest raw bit pattern of `dtype` under IEEE round-to-nearest-even
/// (`round_ties_even` for integer types, NaN-safe round-to-nearest-even for `BF16`/`F16`/`FP8`/`E2M1`).
///
/// Used by: `crate::codec::{swizzled_matrix_tiles, cascade_selector}` for `0`-ULP round-trip verification.
/// Calls: `f32_to_bf16_bits_rne_nan_safe`, `f32_to_f16_bits_rne_safe`, `f32_to_e4m3fn_signed_byte_rne`,
/// `f32_to_e5m2_signed_byte_rne`, `f32_to_e2m1_nib_fast`.
#[inline]
pub(crate) fn f64_to_nearest_raw_elem(dtype: DtypeCode, val: f64) -> u64 {
    match dtype {
        DtypeCode::F64 => val.to_bits(),
        DtypeCode::F32 => (val as f32).to_bits() as u64,
        DtypeCode::BF16 => f32_to_bf16_bits_rne_nan_safe(val as f32) as u64,
        DtypeCode::F16 => f32_to_f16_bits_rne_safe(val as f32) as u64,
        DtypeCode::F8E4M3 => f32_to_e4m3fn_signed_byte_rne(val as f32) as u64,
        DtypeCode::F8E5M2 => f32_to_e5m2_signed_byte_rne(val as f32) as u64,
        DtypeCode::I8 => (val.round_ties_even().clamp(-128.0, 127.0) as i8 as u8) as u64,
        DtypeCode::U8 => (val.round_ties_even().clamp(0.0, 255.0) as u8) as u64,
        DtypeCode::I4 => ((val.round_ties_even().clamp(-8.0, 7.0) as i32) & 0xF) as u64,
        DtypeCode::U4 => (val.round_ties_even().clamp(0.0, 15.0) as u8 & 0xF) as u64,
        DtypeCode::Nvfp4 => f32_to_e2m1_nib_fast(val as f32) as u64,
        DtypeCode::Nf4 => {
            let mut best = 0u8;
            let mut best_d = f64::INFINITY;
            for (idx, &lvl) in NF4_QLORA_LEVELS.iter().enumerate() {
                let d = (val - lvl).abs();
                if d < best_d {
                    best_d = d;
                    best = idx as u8;
                }
            }
            best as u64
        }
        DtypeCode::I16 => {
            (val.round_ties_even().clamp(i16::MIN as f64, i16::MAX as f64) as i16 as u16) as u64
        }
        DtypeCode::U16 => (val.round_ties_even().clamp(0.0, u16::MAX as f64) as u16) as u64,
        DtypeCode::I32 => {
            (val.round_ties_even().clamp(i32::MIN as f64, i32::MAX as f64) as i32 as u32) as u64
        }
        DtypeCode::U32 => (val.round_ties_even().clamp(0.0, u32::MAX as f64) as u32) as u64,
        DtypeCode::I64 => val.round_ties_even() as i64 as u64,
        DtypeCode::U64 => val.round_ties_even().max(0.0) as u64,
        DtypeCode::Bool => u64::from(val != 0.0),
        DtypeCode::Other => (val.round_ties_even().clamp(0.0, 255.0) as u8) as u64,
    }
}

/// Return the certified runtime Voronoi half-ULP relative residual absorption bound (`0.0` outside `BF16`,
/// `2^-6 = 0.015625` when `0.0 < downstream_alpha <= 2^-3 = 0.125`, and `2^-9 = 0.001953125` otherwise).
///
/// Mathematical exactness: Certified by `ZeroDivergenceExpDeltaAndFunnel.lean`
/// `Dynamic_ExponentSkip_HalfULP_BF16_Absorption_Exact` (`L965-1043`):
/// - Unconditional `< 2^-9` (`yPeak < 512 * H` and `512 * |delta| <= yPeak`): guarantees `|delta| < H`
///   strictly inside half-ULP Voronoi slack;
/// - `alpha <= 2^-3` (`8 * |a| <= d`) attenuation gate: attenuates strictly `< 2^-6` (`< 8 * H`, whereas
///   `= 8 * H` shifts `rneGridIndex` by `+4 ULP`, `L981-985`) pre-attenuation residual strictly inside
///   `< 2^-9` (`< H`) post-attenuation half-ULP Voronoi cell.
/// Note (`Rule #1`): Used strictly for runtime residual-skip eligibility; `100%` of exact residual bits
/// always remain persisted inside `Plane-B`/`LPB7` so `bitlock verify` is `100%` bit-exact.
///
/// Used by: `row_voronoi_plane_b_runtime_skippable`, `crate::codec::{exact_funnel_planes, cascade_selector}`.
/// Calls: None.
#[inline]
pub fn voronoi_bf16_runtime_skip_rel_bound(dtype: DtypeCode, downstream_alpha: f32) -> f64 {
    if dtype != DtypeCode::BF16 {
        return 0.0;
    }
    if downstream_alpha.is_finite() && downstream_alpha > 0.0 && downstream_alpha <= 0.125 {
        0.015_625_f64
    } else {
        0.001_953_125_f64
    }
}

/// Determine whether a row's `Plane-B` residual L2 norm (`row_diff_l2`) against row L2 norm (`row_l2`)
/// lies strictly below the certified runtime Voronoi half-ULP absorption bound (`voronoi_bf16_runtime_skip_rel_bound`).
///
/// Mathematical exactness: Certified by `ZeroDivergenceExpDeltaAndFunnel.lean::Dynamic_ExponentSkip_HalfULP_BF16_Absorption_Exact`
/// (`L981-985`), requiring `row_l2 > 0.0` and strict inequality `row_diff_l2 < rel_cap * row_l2`
/// (returning `false` whenever `bitwise_strict` is set, `dtype != BF16`, `row_l2 <= 0.0`, or at the
/// boundary `row_diff_l2 == rel_cap * row_l2`); `Plane-B`/`LPB7` always retains `100%` of exact weight bits on disk.
///
/// Used by: `crate::codec::exact_funnel_planes` and unit tests.
/// Calls: `voronoi_bf16_runtime_skip_rel_bound`.
#[inline]
pub fn row_voronoi_plane_b_runtime_skippable(
    dtype: DtypeCode,
    bitwise_strict: bool,
    downstream_alpha: f32,
    row_diff_l2: f64,
    row_l2: f64,
) -> bool {
    if bitwise_strict
        || row_diff_l2 < 0.0
        || row_l2 <= 0.0
        || !row_diff_l2.is_finite()
        || !row_l2.is_finite()
    {
        return false;
    }
    let rel_cap = voronoi_bf16_runtime_skip_rel_bound(dtype, downstream_alpha);
    rel_cap > 0.0 && row_diff_l2 < rel_cap * row_l2
}

/// Construct the exact normal IEEE-754 `f32` power of two `2^exp_unbiased` when `-126 <= exp_unbiased <= 127`.
///
/// Used by: `crate::codec::swizzled_matrix_tiles::try_tile_exact_natural_bitstrip`.
/// Calls: `f32::from_bits`.
#[inline]
pub(crate) fn exact_pow2_f32(exp_unbiased: i32) -> Option<f32> {
    if (-126..=127).contains(&exp_unbiased) {
        Some(f32::from_bits(((exp_unbiased + 127) as u32) << 23))
    } else {
        None
    }
}

/// Factor any finite non-zero `f64` value uniquely into `(exp_odd, sig_odd)` where `sig_odd` is an
/// odd signed integer (`|sig_odd| < 2^53`, `sig_odd & 1 == 1`) and `val == (sig_odd as f64) * 2^exp_odd`.
///
/// Mathematical exactness: Stripping all trailing zero bits (`trailing_zeros()`) from the 53-bit
/// normal or 52-bit subnormal significand yields the unique odd-significand dyadic factorization in `Z * 2^Z`.
///
/// Used by: `try_fit_exact_scaled_int16` and `try_fit_exact_pow2_f32_scale_slice`.
/// Calls: `f64::to_bits`, `u64::trailing_zeros`.
#[inline]
pub(crate) fn f64_exact_pow2_decomp(val: f64) -> Option<(i32, i64)> {
    if !val.is_finite() || val == 0.0 {
        return None;
    }
    let bits = val.to_bits();
    let sign = ((bits >> 63) & 1) != 0;
    let exp_bits = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (exp_unbiased, sig) = if exp_bits == 0 {
        let tz = frac.trailing_zeros();
        (-1074 + (tz as i32), (frac >> tz) as i64)
    } else {
        let full = (1u64 << 52) | frac;
        let tz = full.trailing_zeros();
        (exp_bits - 1023 - 52 + (tz as i32), (full >> tz) as i64)
    };
    Some((exp_unbiased, if sign { -sig } else { sig }))
}

/// Encode finite non-negative-zero `f64` value `val` into its raw unsigned bit pattern in `fmt`
/// iff `val` is representable with `0`-ULP exactness (rejecting `-0.0`, `+-Infinity`, `NaN`, and any
/// value whose conversion back to `f64` differs by even `1` bit).
///
/// Used by: `scaled_int_to_raw_bits`, `try_fit_exact_pow2_f32_scale_slice`, and
/// `crate::codec::cascade_selector::try_cast_block_lossless_into`.
/// Calls: `f32_to_f16_bits_rne_safe`, `f32_to_e5m2_signed_byte_rne`, `f32_to_e4m3fn_signed_byte_rne`,
/// `FloatFormat::raw_bits_to_f64`.
#[inline]
pub(crate) fn f64_to_raw_u64_exact(fmt: FloatFormat, val: f64) -> Option<u64> {
    if !val.is_finite() {
        return None;
    }
    if val == 0.0 {
        return if val.is_sign_negative() { None } else { Some(0) };
    }
    match fmt {
        FloatFormat::F64 => Some(val.to_bits()),
        FloatFormat::F32 => {
            let f = val as f32;
            if (f as f64) == val {
                Some(f.to_bits() as u64)
            } else {
                None
            }
        }
        FloatFormat::BF16 => {
            let f = val as f32;
            let bits = f.to_bits();
            if (bits & 0xFFFF) == 0 && (f as f64) == val {
                Some((bits >> 16) as u64)
            } else {
                None
            }
        }
        FloatFormat::F16 => {
            let b16 = f32_to_f16_bits_rne_safe(val as f32);
            if FloatFormat::F16.raw_bits_to_f64(b16 as u32).to_bits() == val.to_bits() {
                Some(b16 as u64)
            } else {
                None
            }
        }
        FloatFormat::F8E5M2 => {
            let b8 = f32_to_e5m2_signed_byte_rne(val as f32);
            if FloatFormat::F8E5M2.raw_bits_to_f64(b8 as u32).to_bits() == val.to_bits() {
                Some(b8 as u64)
            } else {
                None
            }
        }
        FloatFormat::F8E4M3 => {
            let b8 = f32_to_e4m3fn_signed_byte_rne(val as f32);
            if b8 != 0x7F
                && FloatFormat::F8E4M3.raw_bits_to_f64(b8 as u32).to_bits() == val.to_bits()
            {
                Some(b8 as u64)
            } else {
                None
            }
        }
    }
}

/// Convert exact dyadic scaled integer `q * 2^shift` into its lossless raw bit pattern in `fmt`.
///
/// Used by: `try_fit_exact_scaled_int16` and `crate::codec::cascade_selector` block-16 decoders.
/// Calls: `f64_to_raw_u64_exact`.
#[inline]
pub(crate) fn scaled_int_to_raw_bits(fmt: FloatFormat, q: i64, shift: i32) -> Option<u64> {
    if q == 0 {
        return Some(0);
    }
    let val = (q as f64) * 2.0_f64.powi(shift);
    f64_to_raw_u64_exact(fmt, val)
}

/// Test whether `raw_u64[..valid]` of floating-point format `fmt` fits losslessly (`0`-ULP bitwise
/// match) as `qs[j] * 2^shift` with `qs[j] in [q_min, q_max]` (`[-8, 7]` for `INT4` or `[-128, 127]` for `INT8`).
///
/// Mathematical exactness: Every candidate `shift` is verified directly via
/// `scaled_int_to_raw_bits(fmt, qv, shift) == Some(raw_u64[j])`, rejecting `-0.0` (`raw != 0` with `val == 0`)
/// and non-finite inputs automatically.
///
/// Used by: `crate::codec::cascade_selector::{encode_cascade_v2_float_chunk, encode_v3_float_block16_filtered}`.
/// Calls: `FloatFormat::raw_bits_u64_to_f64`, `f64_exact_pow2_decomp`, `scaled_int_to_raw_bits`.
pub(crate) fn try_fit_exact_scaled_int16(
    fmt: FloatFormat,
    raw_u64: &[u64; 16],
    valid: usize,
    q_min: i64,
    q_max: i64,
) -> Option<(i16, [i16; 16])> {
    let mut min_p = i32::MAX;
    let mut max_hi = i32::MIN;
    let mut odd_sigs = [0i64; 16];
    let mut odd_exps = [0i32; 16];
    let mut has_nz = false;
    for j in 0..valid {
        let raw = raw_u64[j];
        if raw == 0 {
            continue;
        }
        let val = fmt.raw_bits_u64_to_f64(raw);
        let (p_odd, s_odd) = f64_exact_pow2_decomp(val)?;
        let msb = 63 - s_odd.unsigned_abs().leading_zeros() as i32;
        max_hi = max_hi.max(p_odd + msb);
        min_p = min_p.min(p_odd);
        odd_exps[j] = p_odd;
        odd_sigs[j] = s_odd;
        has_nz = true;
    }
    if !has_nz {
        return Some((0, [0; 16]));
    }
    let s_max = min_p;
    let s_min = (max_hi - 8).min(s_max);
    for shift in (s_min..=s_max).rev() {
        if shift < (i16::MIN as i32) || shift > (i16::MAX as i32) {
            continue;
        }
        let mut qs = [0i16; 16];
        let mut ok = true;
        for j in 0..valid {
            if raw_u64[j] == 0 {
                continue;
            }
            let diff = odd_exps[j] - shift;
            if !(0..60).contains(&diff) {
                ok = false;
                break;
            }
            let Some(qv) = odd_sigs[j].checked_shl(diff as u32) else {
                ok = false;
                break;
            };
            if qv < q_min
                || qv > q_max
                || scaled_int_to_raw_bits(fmt, qv, shift) != Some(raw_u64[j])
            {
                ok = false;
                break;
            }
            qs[j] = qv as i16;
        }
        if ok {
            return Some((shift as i16, qs));
        }
    }
    None
}

/// Test whether an arbitrary-length slice `(raw_slice, vals_slice)` of `native_dtype` fits losslessly
/// as `qs[j] * scale_f32` where `scale_f32 = 2^shift` is an exact normal `f32` power of two and
/// `qs[j] in [q_min, q_max]`.
///
/// Used by: `crate::codec::{swizzled_matrix_tiles, cascade_selector}` for `0`-bit exact natural
/// `T1`/`T2`/`T4` block-64 and Wave32 tile promotion.
/// Calls: `DtypeCode::to_float_format`, `f64_exact_pow2_decomp`, `f64_to_raw_u64_exact`.
#[inline]
pub(crate) fn try_fit_exact_pow2_f32_scale_slice(
    native_dtype: DtypeCode,
    raw_slice: &[u64],
    vals_slice: &[f64],
    q_min: i64,
    q_max: i64,
) -> Option<(f32, Vec<i16>)> {
    let n = vals_slice.len();
    if let Some(ff) = native_dtype.to_float_format() {
        let mut min_p = i32::MAX;
        let mut max_hi = i32::MIN;
        let mut odd_sigs = vec![0i64; n];
        let mut odd_exps = vec![0i32; n];
        let mut has_nz = false;
        for j in 0..n {
            if raw_slice[j] == 0 {
                continue;
            }
            let val = vals_slice[j];
            let (p_odd, s_odd) = f64_exact_pow2_decomp(val)?;
            let msb = 63 - s_odd.unsigned_abs().leading_zeros() as i32;
            max_hi = max_hi.max(p_odd + msb);
            min_p = min_p.min(p_odd);
            odd_exps[j] = p_odd;
            odd_sigs[j] = s_odd;
            has_nz = true;
        }
        if !has_nz {
            return Some((1.0f32, vec![0i16; n]));
        }
        let s_max = min_p.min(127);
        let s_min = (max_hi - 8).min(s_max).max(-126);
        for shift in (s_min..=s_max).rev() {
            let scale_f32 = f32::from_bits(((shift + 127) as u32) << 23);
            let scale_f64 = scale_f32 as f64;
            let mut qs = vec![0i16; n];
            let mut ok = true;
            for j in 0..n {
                if raw_slice[j] == 0 {
                    continue;
                }
                let diff = odd_exps[j] - shift;
                if !(0..60).contains(&diff) {
                    ok = false;
                    break;
                }
                let Some(qv) = odd_sigs[j].checked_shl(diff as u32) else {
                    ok = false;
                    break;
                };
                if qv < q_min
                    || qv > q_max
                    || f64_to_raw_u64_exact(ff, (qv as f64) * scale_f64) != Some(raw_slice[j])
                {
                    ok = false;
                    break;
                }
                qs[j] = qv as i16;
            }
            if ok {
                return Some((scale_f32, qs));
            }
        }
        None
    } else {
        for shift in 0..=4u32 {
            let scale_f32 = (1u32 << shift) as f32;
            let scale_f64 = scale_f32 as f64;
            let inv_s = 1.0 / scale_f64;
            let mut qs = vec![0i16; n];
            let mut ok = true;
            for j in 0..n {
                let q = (vals_slice[j] * inv_s).round_ties_even();
                if q < (q_min as f64)
                    || q > (q_max as f64)
                    || (q * scale_f64 - vals_slice[j]).abs() != 0.0
                {
                    ok = false;
                    break;
                }
                qs[j] = q as i16;
            }
            if ok {
                return Some((scale_f32, qs));
            }
        }
        None
    }
}

/// Return `(e_bits, p_bits, byte_width, max_normal_exp, float_tier_id)` for IEEE floating-point
/// `DtypeCode`s (`BF16`, `F16`, `F32`, `F64`) eligible for exponent-delta (`ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ` / `ENC_SPLIT3_BF16`) coding.
///
/// Used by: `encode_exp_delta_single_with_de_bits`, `decode_exp_delta_single_block64`,
/// `crate::codec::exact_funnel_planes`, and `crate::codec::cascade_selector`.
/// Calls: None.
#[inline]
pub(crate) const fn float_exp_delta_params(dtype: DtypeCode) -> Option<(u32, u32, usize, u32, u8)> {
    match dtype {
        DtypeCode::BF16 => Some((8, 7, 2, 254, QuantTierV3::T5Bf16OrFp16 as u8)),
        DtypeCode::F16 => Some((5, 10, 2, 30, QuantTierV3::T5Bf16OrFp16 as u8)),
        DtypeCode::F32 => Some((8, 23, 4, 254, QuantTierV3::T6Fp32OrCsr as u8)),
        DtypeCode::F64 => Some((11, 52, 8, 2046, QuantTierV3::T7Fp64OrPassthrough as u8)),
        _ => None,
    }
}

/// Pack `codes.len()` fixed-width (`bits`-bit, `1 <= bits <= 64`) unsigned integers tightly in
/// little-endian bit order into `ceil(codes.len() * bits / 8)` bytes.
///
/// Mathematical exactness: Using a 128-bit shift register `(c as u128 & mask) << bit_off` avoids
/// shift overflow even when `bits <= 64` and `bit_off <= 7` (`bits + bit_off <= 71 < 128`).
///
/// Used by: `encode_exp_delta_single_with_de_bits` and `crate::codec::exact_funnel_planes::encode_exp_delta_two_plane_with_de_bits`.
/// Calls: None.
#[inline]
pub(crate) fn pack_bitstream_le(codes: &[u64], bits: usize) -> Vec<u8> {
    if codes.is_empty() || bits == 0 {
        return Vec::new();
    }
    let byte_len = (codes.len() * bits).div_ceil(8);
    let mut out = vec![0u8; byte_len];
    let mask: u128 = (1u128 << bits) - 1;
    for (idx, &c) in codes.iter().enumerate() {
        let bit_pos = idx * bits;
        let byte_idx = bit_pos >> 3;
        let bit_off = bit_pos & 7;
        let mut w: u128 = ((c as u128) & mask) << bit_off;
        let n_bytes = (bit_off + bits).div_ceil(8);
        for b in 0..n_bytes {
            out[byte_idx + b] |= (w & 0xFF) as u8;
            w >>= 8;
        }
    }
    out
}

/// Unpack `count` fixed-width (`bits`-bit) unsigned integers from little-endian bitstream `buf`
/// (`pack_bitstream_le` inverse).
///
/// Used by: `decode_exp_delta_single_block64` and `crate::codec::exact_funnel_planes`.
/// Calls: `extract_le_bits_u64`.
#[inline]
pub(crate) fn unpack_bitstream_le(buf: &[u8], count: usize, bits: usize) -> Result<Vec<u64>, String> {
    let expected_bytes = (count * bits).div_ceil(8);
    if buf.len() != expected_bytes {
        return Err(format!(
            "bitstream length mismatch: got {} B, expected {} B (count={}, bits={})",
            buf.len(),
            expected_bytes,
            count,
            bits
        ));
    }
    if count == 0 || bits == 0 {
        return Ok(vec![0u64; count]);
    }
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        out.push(extract_le_bits_u64(buf, idx * bits, bits));
    }
    Ok(out)
}

/// Encode a 64-element IEEE floating-point block (`BF16`, `F16`, `F32`, or `F64`) losslessly into
/// a single-plane exponent-delta bitstream (`ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ = 9`) using `de_bits in {3, 4}`
/// bits of exponent delta `e_max - exp`, returning `None` if not strictly smaller than native bytes.
///
/// Mathematical exactness: Normal weights within `e_max - (2^de_bits - 1) ..= e_max` store `(sign, de, mant)`
/// verbatim (`1 + de_bits + p_bits` bits), `+0.0` lanes use `zero_mask_u64` (or escape when cheaper),
/// and subnormals/outliers/non-finites store verbatim raw bytes in `esc_bytes` (`0`-ULP exact).
///
/// Used by: `crate::codec::cascade_selector::{try_encode_exp_delta_single_block64, encode_v3_h64_grid}`.
/// Calls: `float_exp_delta_params`, `push_raw_elem_le`, `pack_bitstream_le`.
pub(crate) fn encode_exp_delta_single_with_de_bits(
    dtype: DtypeCode,
    raw_u64: &[u64; 64],
    de_bits: u32,
    force_no_masks: bool,
) -> Option<Vec<u8>> {
    let (e_bits, p_bits, w_bytes, max_normal_exp, _) = float_exp_delta_params(dtype)?;
    let p_mask = (1u64 << p_bits) - 1;
    let e_mask = (1u64 << e_bits) - 1;
    let max_de = (1u32 << de_bits) - 1;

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
    let l_bits = (1 + de_bits + p_bits) as usize;
    let total_len = 4
        + if use_zero_mask { 8 } else { 0 }
        + if esc_count > 0 { 8 } else { 0 }
        + (n_coded * l_bits).div_ceil(8)
        + esc_count * w_bytes;
    if total_len >= 64 * w_bytes {
        return None;
    }

    let mut codes = Vec::with_capacity(n_coded);
    let mut esc_bytes = Vec::with_capacity(esc_count * w_bytes);
    for j in 0..64 {
        if ((zero_mask >> j) & 1) != 0 {
            continue;
        }
        let raw = raw_u64[j];
        if ((esc_mask >> j) & 1) != 0 {
            push_raw_elem_le(dtype, raw, &mut esc_bytes);
            continue;
        }
        let sign = (raw >> (e_bits + p_bits)) & 1;
        let exp = ((raw >> p_bits) & e_mask) as u32;
        let mant = raw & p_mask;
        let de = (e_max - exp) as u64;
        let code = (sign << (p_bits + de_bits)) | (de << p_bits) | mant;
        codes.push(code);
    }

    let packed = pack_bitstream_le(&codes, l_bits);
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&(e_max as u16).to_le_bytes());
    let hdr_flags = (de_bits as u8) | if use_zero_mask { 0x80 } else { 0 };
    out.push(hdr_flags);
    out.push(esc_count as u8);
    if use_zero_mask {
        out.extend_from_slice(&zero_mask.to_le_bytes());
    }
    if esc_count > 0 {
        out.extend_from_slice(&esc_mask.to_le_bytes());
    }
    out.extend_from_slice(&packed);
    out.extend_from_slice(&esc_bytes);
    debug_assert_eq!(out.len(), total_len);
    Some(out)
}

/// Decode a single-plane `ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ` (`9`) exponent-delta 64-element float block back into
/// its exact 64 raw unsigned IEEE bit patterns (`encode_exp_delta_single_with_de_bits` inverse).
///
/// Used by: `crate::codec::cascade_selector::decode_bitlock_v3_inner`.
/// Calls: `float_exp_delta_params`, `unpack_bitstream_le`, `read_raw_elem_u64`.
pub(crate) fn decode_exp_delta_single_block64(
    dtype: DtypeCode,
    body: &[u8],
) -> Result<[u64; 64], String> {
    if body.len() < 4 {
        return Err("truncated ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ block64 header".to_string());
    }
    let (e_bits, p_bits, w_bytes, max_normal_exp, _) = float_exp_delta_params(dtype)
        .ok_or_else(|| format!("unsupported ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ dtype {:?}", dtype))?;
    let e_max = u16::from_le_bytes([body[0], body[1]]) as u64;
    let hdr_flags = body[2];
    let de_bits = (hdr_flags & 0x0F) as u32;
    if (de_bits != 3 && de_bits != 4) || e_max == 0 || e_max > (max_normal_exp as u64) {
        return Err(format!(
            "invalid ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ block64 header (e_max={}, de_bits={})",
            e_max, de_bits
        ));
    }
    let has_zero = (hdr_flags & 0x80) != 0;
    let esc_count = body[3] as usize;
    if esc_count > 64 {
        return Err("ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ esc_count > 64".to_string());
    }
    let mut pos = 4usize;
    let zero_mask = if has_zero {
        if pos + 8 > body.len() {
            return Err("truncated ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ zero_mask".to_string());
        }
        let m = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap());
        pos += 8;
        m
    } else {
        0u64
    };
    let esc_mask = if esc_count > 0 {
        if pos + 8 > body.len() {
            return Err("truncated ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ esc_mask".to_string());
        }
        let m = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap());
        pos += 8;
        m
    } else {
        0u64
    };
    if (esc_mask.count_ones() as usize) != esc_count || (zero_mask & esc_mask) != 0 {
        return Err("corrupt ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ zero/esc masks".to_string());
    }
    let n_coded = 64 - (zero_mask.count_ones() as usize) - esc_count;
    let l_bits = (1 + de_bits + p_bits) as usize;
    let packed_len = (n_coded * l_bits).div_ceil(8);
    let esc_bytes_len = esc_count * w_bytes;
    if body.len() != pos + packed_len + esc_bytes_len {
        return Err(format!(
            "ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ length mismatch: got {}, expected {}",
            body.len(),
            pos + packed_len + esc_bytes_len
        ));
    }
    let codes = unpack_bitstream_le(&body[pos..pos + packed_len], n_coded, l_bits)?;
    pos += packed_len;
    let esc_slice = &body[pos..pos + esc_bytes_len];

    let p_mask = (1u64 << p_bits) - 1;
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
            let code = codes[c_idx];
            c_idx += 1;
            let mant = code & p_mask;
            let de = (code >> p_bits) & de_mask;
            let sign = (code >> (p_bits + de_bits)) & 1;
            if de >= e_max {
                return Err("ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ exponent delta underflow".to_string());
            }
            let exp = e_max - de;
            out[j] = (sign << (e_bits + p_bits)) | (exp << p_bits) | mant;
        }
    }
    Ok(out)
}
