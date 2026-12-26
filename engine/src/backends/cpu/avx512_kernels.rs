// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-integer AMD Zen 4 `AVX-512 VNNI`/`VBMI` microkernels, dtype-matched sticky-LSB accumulators,
//! barrel-shift `BFP16`/`BFP24` activation slicers, pure-integer `H_64` / `K_16` orthogonal transforms,
//! and multi-threaded arbitrary-`(M, N, K)` CPU matrix multiplication, epilogue, and embedding engines.
//!
//! Ordered top-to-bottom in chronological execution sequence:
//! 1. Compile-time micro-format lookup tables and `128`-byte sign-ignoring `VPERMT2B` + `0xF8` tables.
//! 2. Pure-integer IEEE-754 bit-bijections, dtype-matched `64`-bit (`StickyAccI64`) and `128`-bit
//!    (`StickySuperAccU128`, `2 x u64` exclusively for `FP32`, zero `256`-bit math) sticky-LSB
//!    accumulators, and Policy (A) barrel-shift `BFP16`/`BFP24` + `eo128` activation slicers.
//! 3. Pure-integer online orthogonal transforms (`fwht64_i32_unscaled` `H_64` and `kronecker16_c4xc4_i32_unscaled`
//!    `K_16`, zero floating-point butterfly runtime calls).
//! 4. Register-resident x86-64 `AVX-512 VNNI`/`VBMI` microkernels (`+12` `NVFP4`, `+8` `INT4`, `+128` `INT8`
//!    unsigned bias hoisting with pre-hoisted `x_sum`, `eo128` `128`-bit `[even, odd]` lane unpacking,
//!    `VPERMT2B` + `0xF8` sign-grafting LUTs, and register-only reductions with zero stack spills).
//! 5. Multi-threaded `Rayon` general matrix multiplications, Compressed Sparse Row outlier patches,
//!    round-to-nearest-even output epilogues, and involutive pure-integer embedding gathers.
//!
//! Used by: `crate::backends::cpu`, `crate::backends::cpu::swizzled_tile_cpu`,
//! `crate::backends::cpu::rational_oracle`, `crate::backends::cpu::cpuid_caps`, `crate::runtime`,
//! `engine/tests/common/tensor_generators.rs`, and `engine/tests/runtime_parity/*`.
//! Calls: `crate::backends::cpu::cpuid_caps::CpuCaps`, `crate::common::binary_io`,
//! `crate::common::dtypes`, `crate::common::float_formats`, `crate::codec::descriptor_types`,
//! `crate::codec::gpu_execution_metadata`, `crate::codec::orthogonal_transforms`, and `rayon`.

use crate::backends::cpu::cpuid_caps::CpuCaps;
use crate::codec::descriptor_types::{
    BitLockIntPostScale, BITLOCK_POST_SCALE_FLAG_NEGATIVE, BITLOCK_POST_SCALE_FLAG_POW2,
    BITLOCK_POST_SCALE_FLAG_ZERO,
};
use crate::codec::gpu_execution_metadata::{
    combine_scales_to_int_post_scale, decompose_f32_to_int_post_scale,
    decompose_f64_to_int_post_scale,
};
use crate::codec::orthogonal_transforms::{
    block64_rademacher_signs, fwht64_i32_unscaled, kronecker16_c4xc4_i32_unscaled,
};
use crate::common::binary_io::{read_f32_le, read_f64_le, read_i32_le, read_u16_le, read_u32_le};
use crate::common::dtypes::{
    BITLOCK_DTYPE_AUTO, BITLOCK_DTYPE_BF16, BITLOCK_DTYPE_E8M0, BITLOCK_DTYPE_F16, BITLOCK_DTYPE_F32,
    BITLOCK_DTYPE_F64, BITLOCK_DTYPE_F8_E4M3, BITLOCK_DTYPE_F8_E5M2, BITLOCK_DTYPE_I32, BITLOCK_DTYPE_I4_PACKED,
    BITLOCK_DTYPE_I64, BITLOCK_DTYPE_I8, BITLOCK_DTYPE_NF4, BITLOCK_DTYPE_NVFP4, BITLOCK_DTYPE_U32,
    BITLOCK_DTYPE_U4_PACKED, BITLOCK_DTYPE_U64, BITLOCK_DTYPE_U8, BITLOCK_DTYPE_UE4M3,
};
use crate::common::float_formats::{
    bf16_to_f32, f16_bits_to_f32, f32_to_bf16_bits_rne_nan_safe, f32_to_e4m3fn_signed_byte_rne,
    f32_to_e5m2_signed_byte_rne, f32_to_f16_bits_rne_safe, sign_extend_i4, write_elem_from_f64,
};
use rayon::prelude::*;

// ============================================================================
// Stage 1: Compile-Time Lookup Tables & Sign-Ignoring VPERMT2B + 0xF8 Tables
// ============================================================================

/// Construct at compile time the 256-entry lookup table mapping every 8-bit `FP8` `E4M3` byte
/// (`0..=255`) to its exact IEEE-754 `FP32` value, preserving `-0.0` (`0x80`) and quiet `NaN` (`0x7F`, `0xFF`).
///
/// Used by: `LUT_F8E4M3_F32`.
/// Calls: `f32::from_bits`.
const fn build_f8e4m3_lut() -> [f32; 256] {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let sign = ((i as u32) & 0x80) << 24;
        let exp = ((i as u32) >> 3) & 0xF;
        let mant = (i as u32) & 7;
        t[i] = if exp == 0 {
            if mant == 0 {
                f32::from_bits(sign)
            } else {
                let lz = mant.leading_zeros() - 29;
                let e32 = 127u32 - 7u32 - lz;
                let m23 = (mant << (21 + lz)) & 0x007F_FFFF;
                f32::from_bits(sign | (e32 << 23) | m23)
            }
        } else if exp == 15 && mant == 7 {
            f32::from_bits(sign | 0x7FC0_0000)
        } else {
            f32::from_bits(sign | ((exp + 120) << 23) | (mant << 20))
        };
        i += 1;
    }
    t
}

/// Construct at compile time the 256-entry lookup table mapping every 8-bit `FP8` `E5M2` byte
/// (`0..=255`) to its exact IEEE-754 `FP32` value, preserving `-0.0`, infinities, and quiet `NaN`.
///
/// Used by: `LUT_F8E5M2_F32`.
/// Calls: `f32::from_bits`.
const fn build_f8e5m2_lut() -> [f32; 256] {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let sign = ((i as u32) & 0x80) << 24;
        let exp = ((i as u32) >> 2) & 0x1F;
        let mant = (i as u32) & 3;
        t[i] = if exp == 31 {
            if mant == 0 {
                f32::from_bits(sign | 0x7F80_0000)
            } else {
                f32::from_bits(sign | 0x7FC0_0000 | (mant << 21))
            }
        } else if exp == 0 {
            if mant == 0 {
                f32::from_bits(sign)
            } else {
                let lz = mant.leading_zeros() - 30;
                let e32 = 127u32 - 15u32 - lz;
                let m23 = (mant << (22 + lz)) & 0x007F_FFFF;
                f32::from_bits(sign | (e32 << 23) | m23)
            }
        } else {
            f32::from_bits(sign | ((exp + 112) << 23) | (mant << 21))
        };
        i += 1;
    }
    t
}

/// Construct at compile time the 256-entry lookup table mapping unsigned 8-bit `UE4M3` micro-scale
/// bytes (`0..=255`) to exact `FP32` scalars.
///
/// Used by: `LUT_UE4M3_F32`.
/// Calls: `f32::from_bits`.
const fn build_ue4m3_lut() -> [f32; 256] {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u32;
        if b == 0x7F {
            t[i] = f32::from_bits(0x7FC0_0000);
        } else if b >= 8 {
            let exp = (b >> 3) & 0xF;
            let mant = b & 7;
            t[i] = f32::from_bits(((exp + 120) << 23) | (mant << 20));
        } else if b == 0 {
            t[i] = 0.0;
        } else {
            let lz = b.leading_zeros() - 29;
            let e32 = 127u32 - 7u32 - lz;
            let m23 = (b << (21 + lz)) & 0x007F_FFFF;
            t[i] = f32::from_bits((e32 << 23) | m23);
        }
        i += 1;
    }
    t
}

/// Construct at compile time the 256-entry lookup table mapping 8-bit `E8M0` shared-exponent bytes
/// (`0..=255`) to exact power-of-two `FP32` values (`2^(i - 127)` for `0..=254`, `NaN` for `255`).
///
/// Used by: `LUT_E8M0_F32`.
/// Calls: `f32::from_bits`.
const fn build_e8m0_lut() -> [f32; 256] {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = if i == 255 {
            f32::from_bits(0x7FC0_0000)
        } else if i == 0 {
            f32::from_bits(0x0040_0000)
        } else {
            f32::from_bits((i as u32) << 23)
        };
        i += 1;
    }
    t
}

/// Construct at compile time the sign-ignoring `128`-byte `VPERMT2B` `(lo_bytes, hi_bytes)` tables
/// mapping `u = b & 0x7F` (`0..=127`) to exact `16`-bit `BF16` bit patterns (`0x7F -> 0x7FC0` quiet `NaN`).
///
/// Mathematical exactness: Hardware `VPERMT2B` (`_mm512_permutex2var_epi8`) ignores bit 7 of every
/// index byte, and `_mm512_ternarylogic_epi32(hi_mag, b, 0x8080_8080, 0xF8)` evaluates `hi_mag | (b & 0x80)`
/// to graft the original IEEE-754 sign bit across `-0.0`, `+-qNaN`, subnormals, and normals in 1 instruction.
///
/// Used by: `VPERMT2B_E4M3_BF16_PAIR` (`VPERMT2B_E4M3_BF16_LO`, `VPERMT2B_E4M3_BF16_HI`).
/// Calls: None (compile-time integer bit table generation).
const fn build_vpermt2b_e4m3_bf16_tables() -> ([u8; 128], [u8; 128]) {
    let mut lo = [0u8; 128];
    let mut hi = [0u8; 128];
    let sub_bf16: [u16; 8] = [
        0x0000, 0x3B00, 0x3B80, 0x3BC0, 0x3C00, 0x3C20, 0x3C40, 0x3C60,
    ];
    let mut u = 0usize;
    while u < 128 {
        let bf16: u16 = if u == 0x7F {
            0x7FC0
        } else if u < 8 {
            sub_bf16[u]
        } else {
            ((u as u16) << 4) + 0x3C00
        };
        lo[u] = (bf16 & 0xFF) as u8;
        hi[u] = (bf16 >> 8) as u8;
        u += 1;
    }
    (lo, hi)
}

const VPERMT2B_E4M3_BF16_PAIR: ([u8; 128], [u8; 128]) = build_vpermt2b_e4m3_bf16_tables();

/// Sign-ignoring `128`-byte `VPERMT2B` low-byte table for `FP8` `E4M3` / `UE4M3` -> `BF16`.
pub const VPERMT2B_E4M3_BF16_LO: [u8; 128] = VPERMT2B_E4M3_BF16_PAIR.0;

/// Sign-ignoring `128`-byte `VPERMT2B` high-byte table for `FP8` `E4M3` / `UE4M3` -> `BF16`.
pub const VPERMT2B_E4M3_BF16_HI: [u8; 128] = VPERMT2B_E4M3_BF16_PAIR.1;

/// Level-1-cache-resident 256-entry lookup table decoding `FP8` `E4M3` bytes into `FP32`.
pub const LUT_F8E4M3_F32: [f32; 256] = build_f8e4m3_lut();

/// Level-1-cache-resident 256-entry lookup table decoding `FP8` `E5M2` bytes into `FP32`.
pub const LUT_F8E5M2_F32: [f32; 256] = build_f8e5m2_lut();

/// Level-1-cache-resident 256-entry lookup table decoding unsigned `UE4M3` micro-scale bytes into `FP32`.
pub const LUT_UE4M3_F32: [f32; 256] = build_ue4m3_lut();

/// Level-1-cache-resident 256-entry lookup table decoding `E8M0` shared-exponent bytes into `FP32`.
pub const LUT_E8M0_F32: [f32; 256] = build_e8m0_lut();

/// Exact signed 8-bit integer lookup table storing `2 * E2M1(nib)` in `[-12, +12]` for all 16 `NVFP4` nibbles.
pub const LUT_E2M1_2X_I8: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Unsigned `+12`-biased `2 * E2M1(nib) + 12` lookup table in `[0, 24]` for `AVX-512 VNNI` `_mm512_dpbusd_epi32`.
///
/// Mathematical exactness: Shifting signed `2 * E2M1` (`[-12, +12]`) by `+12` maps every `NVFP4` code
/// (`+0.0` `0x0` and `-0.0` `0x8` both mapping to `12`) into unsigned `u8` `[0, 24]`, so `VPDPBUSD`
/// minus `12 * x_sum` recovers the exact signed integer dot product with zero overflow.
pub const LUT_E2M1_2X_PLUS12_U8: [u8; 16] = [
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
];

/// Exact `FP32` lookup table for all 16 4-bit `E2M1` (`NVFP4`) nibble codes (`0x8` preserving `-0.0`).
pub const LUT_E2M1_F32: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Canonical 16-entry `FP32` codebook for 4-bit NormalFloat (`NF4`) weights.
pub const LUT_NF4_QLORA_F32: [f32; 16] = [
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
    0.24611230182647705,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
];

/// Low-lane `2-of-4` selector offset LUT (`0x40` zero-table sentinel when `l0 == l1`, else `l0` in `0..3`).
pub(crate) const LUT_SWMMAC_SEL_LO_OFF: [u8; 16] = [
    0x40, 1, 2, 3, 0, 0x40, 2, 3, 0, 1, 0x40, 3, 0, 1, 2, 0x40,
];

/// High-lane `2-of-4` selector offset LUT (`0x40` zero-table sentinel when `l0 == l1`, else `l1` in `0..3`).
pub(crate) const LUT_SWMMAC_SEL_HI_OFF: [u8; 16] = [
    0x40, 0, 0, 0, 1, 0x40, 1, 1, 2, 2, 0x40, 2, 3, 3, 3, 0x40,
];

// ============================================================================
// Stage 2: Pure-Integer IEEE-754 Bijections, Sticky Accumulators & Policy (A) Slicer
// ============================================================================

/// Unsigned 64-bit right shift jamming any non-zero shifted-out bits into bit 0 (`sticky` LSB).
///
/// Used by: `sticky_shr_i64`, `ieee_f32_add_bits_int`, `StickyAccI64::from_i64`, and
/// `StickyAccI64::apply_post_scale`.
/// Calls: None (pure `64`-bit integer bit shifts).
#[inline]
pub(crate) const fn sticky_shr_u64(val: u64, shift: u32) -> u64 {
    if shift == 0 {
        return val;
    }
    if shift >= 64 {
        return if val != 0 { 1 } else { 0 };
    }
    let mask = (1u64 << shift) - 1;
    (val >> shift) | if (val & mask) != 0 { 1 } else { 0 }
}

/// Signed 64-bit sticky right shift satisfying odd symmetry `sticky_shr_i64(-y, s) == -sticky_shr_i64(y, s)`.
///
/// Used by: `StickyAccI64::merge`.
/// Calls: `sticky_shr_u64`.
#[inline]
pub(crate) const fn sticky_shr_i64(val: i64, shift: u32) -> i64 {
    if shift == 0 || val == 0 {
        return val;
    }
    let sm = sticky_shr_u64(val.unsigned_abs(), shift);
    if val < 0 {
        0u64.wrapping_sub(sm) as i64
    } else {
        sm as i64
    }
}

/// Unsigned `128`-bit (`2 x u64`) sticky right shift matching `DirectMatrixCoreAndSuperacc.lean::u128StickyShrPair`
/// with zero `128`-bit or `256`-bit primitive integer types.
///
/// Used by: `StickyAccI64::apply_post_scale`, `StickySuperAccU128::from_i64_scaled_post`,
/// `StickySuperAccU128::merge`, `StickySuperAccU128::to_sticky_i64`, and
/// `StickySuperAccU128::apply_post_scale_u128`.
/// Calls: None (pure `2 x u64` integer shifts).
#[inline]
pub(crate) const fn u128_sticky_shr_pair(s: u32, hi64: u64, lo64: u64) -> (u64, u64) {
    if s == 0 {
        return (hi64, lo64);
    }
    if s <= 63 {
        let mask = (1u64 << s) - 1;
        let dropped = lo64 & mask;
        let carry = (hi64 & mask) << (64 - s);
        let out_hi = hi64 >> s;
        let out_lo = (lo64 >> s) | carry | if dropped != 0 { 1 } else { 0 };
        return (out_hi, out_lo);
    }
    if s <= 127 {
        let k = s - 64;
        let rem_hi = if k == 0 { 0 } else { hi64 & ((1u64 << k) - 1) };
        let out_lo = (hi64 >> k) | if lo64 != 0 || rem_hi != 0 { 1 } else { 0 };
        return (0, out_lo);
    }
    (0, if (hi64 | lo64) != 0 { 1 } else { 0 })
}

/// Multiply unsigned `64`-bit `a` by unsigned `32`-bit `b` into exact `(hi64, lo64)` using pure `64`-bit limbs.
///
/// Used by: `StickyAccI64::apply_post_scale`, `StickySuperAccU128::from_i64_scaled_post`,
/// `StickySuperAccU128::apply_post_scale_u128`, and `cpu_any_t1_sparse_int4_gemm_f32`.
/// Calls: None (pure `64`-bit limb arithmetic).
#[inline]
pub(crate) const fn mul_u64_u32_to_u128_pair(a: u64, b: u32) -> (u64, u64) {
    let b64 = b as u64;
    let a_lo = a & 0xFFFF_FFFF;
    let a_hi = a >> 32;
    let p0 = a_lo * b64;
    let p1 = a_hi * b64 + (p0 >> 32);
    let lo = (p0 & 0xFFFF_FFFF) | (p1 << 32);
    let hi = p1 >> 32;
    (hi, lo)
}

/// Multiply two unsigned `64`-bit integers into exact `(hi64, lo64)` using pure `64`-bit limbs (`0` `128`/`256`-bit types).
///
/// Used by: `crate::backends::cpu::swizzled_tile_cpu`, `cpu_any_float_gemm_f32`,
/// `cpu_any_int_fp4_gemm_f32`, `cpu_any_dual_int4_gemm_f32`, `cpu_csr_patch_gemm_f32`, and
/// `cpu_embed_gather_exact`.
/// Calls: None (pure `64`-bit limb arithmetic).
#[inline]
pub(crate) const fn mul_u64_u64_to_u128_pair(a: u64, b: u64) -> (u64, u64) {
    let a_lo = a & 0xFFFF_FFFF;
    let a_hi = a >> 32;
    let b_lo = b & 0xFFFF_FFFF;
    let b_hi = b >> 32;
    let p0 = a_lo * b_lo;
    let p1 = a_hi * b_lo + (p0 >> 32);
    let p2 = a_lo * b_hi + (p1 & 0xFFFF_FFFF);
    let lo = (p0 & 0xFFFF_FFFF) | (p2 << 32);
    let hi = a_hi * b_hi + (p1 >> 32) + (p2 >> 32);
    (hi, lo)
}

/// Add two unsigned `128`-bit (`(hi, lo)` `u64` pair) integers with carry propagation.
///
/// Used by: `StickySuperAccU128::merge`.
/// Calls: `u64::overflowing_add`.
#[inline]
const fn add_u128_pair(ah: u64, al: u64, bh: u64, bl: u64) -> (u64, u64) {
    let (lo, carry) = al.overflowing_add(bl);
    let hi = ah.wrapping_add(bh).wrapping_add(if carry { 1 } else { 0 });
    (hi, lo)
}

/// Subtract unsigned `128`-bit `(bh, bl)` from `(ah, al)` (`(ah, al) >= (bh, bl)`) with borrow propagation.
///
/// Used by: `StickySuperAccU128::merge`.
/// Calls: `u64::overflowing_sub`.
#[inline]
const fn sub_u128_pair(ah: u64, al: u64, bh: u64, bl: u64) -> (u64, u64) {
    let (lo, borrow) = al.overflowing_sub(bl);
    let hi = ah.wrapping_sub(bh).wrapping_sub(if borrow { 1 } else { 0 });
    (hi, lo)
}

/// Round non-negative integer `mag * 2^exp2` (`sign_bit` positioned at `e_bits + p_bits`) to an IEEE-754
/// bit pattern (`BF16`, `FP16`, or `FP32`) in a single integer ties-to-even step (`0` double rounding).
///
/// Used by: `rne_i64_exp2_to_f32_bits_int`, `ieee_f32_mul_bits_int`, `ieee_f32_add_bits_int`,
/// `StickyAccI64::to_bf16_bits`, `StickyAccI64::to_f16_bits`, `StickyAccI64::to_f32_bits`, and
/// `decode_float_elem_f32`.
/// Calls: None (pure integer bit manipulation).
#[inline]
pub(crate) const fn rne_u64_exp2_to_ieee_bits(
    sign_bit: u32,
    mag: u64,
    exp2: i32,
    e_bits: u32,
    p_bits: u32,
    bias: i32,
    max_norm_exp: i32,
) -> u32 {
    if mag == 0 {
        return sign_bit;
    }
    let msb = 63 - mag.leading_zeros();
    let e_unbiased = exp2 + (msb as i32);
    let mut e_biased = e_unbiased + bias;
    if e_biased >= 1 {
        let shr = (msb as i32) - (p_bits as i32);
        let mut q_rne = if shr <= 0 {
            let lsh = (-shr) as u32;
            if lsh >= 64 { 0 } else { mag << lsh }
        } else {
            let s = shr as u32;
            let half = 1u64 << (s - 1);
            let rem = mag & ((1u64 << s) - 1);
            let q = mag >> s;
            q + if rem > half || (rem == half && (q & 1) != 0) {
                1
            } else {
                0
            }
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
        let lsh = (-shr_sub) as u32;
        let frac = if lsh >= 32 { 0 } else { (mag << lsh) as u32 };
        return sign_bit | (frac & ((1u32 << p_bits) - 1));
    }
    if shr_sub >= 64 {
        if shr_sub == 64 {
            let rne_up = mag > (1u64 << 63);
            return sign_bit | if rne_up { 1 } else { 0 };
        }
        return sign_bit;
    }
    let s = shr_sub as u32;
    let half = 1u64 << (s - 1);
    let rem = mag & ((1u64 << s) - 1);
    let q = mag >> s;
    let q_rne = q + if rem > half || (rem == half && (q & 1) != 0) {
        1
    } else {
        0
    };
    if q_rne == (1u64 << p_bits) {
        return sign_bit | (1u32 << p_bits);
    }
    sign_bit | ((q_rne as u32) & ((1u32 << p_bits) - 1))
}

/// Round non-negative integer `mag * 2^exp2` (`sign_bit64` at bit 63) to exact IEEE-754 `FP64` bits (`u64`)
/// in a single integer ties-to-even step (`0` float arithmetic).
///
/// Used by: `StickyAccI64::to_f64_bits`.
/// Calls: None (pure integer bit manipulation).
#[inline]
pub(crate) const fn rne_u64_exp2_to_f64_bits(sign_bit64: u64, mag: u64, exp2: i32) -> u64 {
    if mag == 0 {
        return sign_bit64;
    }
    let msb = 63 - mag.leading_zeros();
    let e_unbiased = exp2 + (msb as i32);
    let mut e_biased = e_unbiased + 1023;
    if e_biased >= 1 {
        let shr = (msb as i32) - 52;
        let mut q_rne = if shr <= 0 {
            mag << ((-shr) as u32)
        } else {
            let s = shr as u32;
            let half = 1u64 << (s - 1);
            let rem = mag & ((1u64 << s) - 1);
            let q = mag >> s;
            q + if rem > half || (rem == half && (q & 1) != 0) {
                1
            } else {
                0
            }
        };
        if q_rne == (1u64 << 53) {
            q_rne >>= 1;
            e_biased += 1;
        }
        if e_biased > 2046 {
            return sign_bit64 | (0x7FFu64 << 52);
        }
        return sign_bit64 | ((e_biased as u64) << 52) | (q_rne & ((1u64 << 52) - 1));
    }

    let shr_sub = -1074 - exp2;
    if shr_sub <= 0 {
        let lsh = (-shr_sub) as u32;
        let frac = if lsh >= 64 { 0 } else { mag << lsh };
        return sign_bit64 | (frac & ((1u64 << 52) - 1));
    }
    if shr_sub >= 64 {
        if shr_sub == 64 {
            return sign_bit64 | if mag > (1u64 << 63) { 1 } else { 0 };
        }
        return sign_bit64;
    }
    let s = shr_sub as u32;
    let half = 1u64 << (s - 1);
    let rem = mag & ((1u64 << s) - 1);
    let q = mag >> s;
    let q_rne = q + if rem > half || (rem == half && (q & 1) != 0) {
        1
    } else {
        0
    };
    if q_rne == (1u64 << 52) {
        return sign_bit64 | (1u64 << 52);
    }
    sign_bit64 | (q_rne & ((1u64 << 52) - 1))
}

/// Convert signed integer `val * 2^exp2` directly into IEEE-754 `FP32` bits (`+0.0` on `val == 0`)
/// using pure integer bit manipulation (`0` `ldexp_f32` or floating-point instructions).
///
/// Used by: `decode_int_fp4_elem_f32` and `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: `rne_u64_exp2_to_ieee_bits`.
#[inline]
pub(crate) const fn rne_i64_exp2_to_f32_bits_int(val: i64, exp2: i32) -> u32 {
    if val == 0 {
        return 0;
    }
    let sign32 = if val < 0 { 0x8000_0000u32 } else { 0 };
    rne_u64_exp2_to_ieee_bits(sign32, val.unsigned_abs(), exp2, 8, 23, 127, 254)
}

/// Pure-integer bit-exact IEEE-754 `FP32` multiplication (`a * b` under ties-to-even, preserving
/// signed zeros, subnormals, infinities, and quiet `NaN` payloads with `0` floating-point instructions).
///
/// Used by: `subblock16_dot_f32`, `cpu_any_float_gemm_f32`, `cpu_any_int_fp4_gemm_f32`,
/// `cpu_csr_patch_gemm_f32`, `cpu_epilogue_apply_f32`, and `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: `rne_u64_exp2_to_ieee_bits`.
#[inline]
pub(crate) const fn ieee_f32_mul_bits_int(a_bits: u32, b_bits: u32) -> u32 {
    let sign = (a_bits ^ b_bits) & 0x8000_0000;
    let ea = (a_bits >> 23) & 0xFF;
    let eb = (b_bits >> 23) & 0xFF;
    let ma = a_bits & 0x007F_FFFF;
    let mb = b_bits & 0x007F_FFFF;

    if ea == 0xFF && ma != 0 {
        return a_bits | 0x0040_0000;
    }
    if eb == 0xFF && mb != 0 {
        return b_bits | 0x0040_0000;
    }
    let a_zero = ea == 0 && ma == 0;
    let b_zero = eb == 0 && mb == 0;
    if ea == 0xFF || eb == 0xFF {
        if a_zero || b_zero {
            return 0x7FC0_0000;
        }
        return sign | 0x7F80_0000;
    }
    if a_zero || b_zero {
        return sign;
    }

    let (sa, exa) = if ea == 0 {
        let sh = ma.leading_zeros() - 8;
        ((ma << sh) as u64, -149 - (sh as i32))
    } else {
        (((1u32 << 23) | ma) as u64, (ea as i32) - 150)
    };
    let (sb, exb) = if eb == 0 {
        let sh = mb.leading_zeros() - 8;
        ((mb << sh) as u64, -149 - (sh as i32))
    } else {
        (((1u32 << 23) | mb) as u64, (eb as i32) - 150)
    };

    rne_u64_exp2_to_ieee_bits(sign, sa * sb, exa + exb, 8, 23, 127, 254)
}

/// Pure-integer bit-exact IEEE-754 `FP32` addition (`a + b` under ties-to-even, preserving signed-zero
/// cancellation rules, subnormals, infinities, and quiet `NaN` payloads with `0` floating-point instructions).
///
/// Used by: `subblock16_dot_f32`, `cpu_any_float_gemm_f32`, `cpu_any_int_fp4_gemm_f32`,
/// `cpu_any_dual_int4_gemm_f32`, `cpu_any_t1_sparse_int4_gemm_f32`, `cpu_csr_patch_gemm_f32`,
/// `cpu_epilogue_apply_f32`, and `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: `sticky_shr_u64` and `rne_u64_exp2_to_ieee_bits`.
#[inline]
pub(crate) const fn ieee_f32_add_bits_int(a_bits: u32, b_bits: u32) -> u32 {
    let ea = (a_bits >> 23) & 0xFF;
    let eb = (b_bits >> 23) & 0xFF;
    let ma = a_bits & 0x007F_FFFF;
    let mb = b_bits & 0x007F_FFFF;
    let sgn_a = a_bits & 0x8000_0000;
    let sgn_b = b_bits & 0x8000_0000;

    if ea == 0xFF && ma != 0 {
        return a_bits | 0x0040_0000;
    }
    if eb == 0xFF && mb != 0 {
        return b_bits | 0x0040_0000;
    }
    if ea == 0xFF && eb == 0xFF {
        return if sgn_a == sgn_b { a_bits } else { 0x7FC0_0000 };
    }
    if ea == 0xFF {
        return a_bits;
    }
    if eb == 0xFF {
        return b_bits;
    }

    let a_mag = a_bits & 0x7FFF_FFFF;
    let b_mag = b_bits & 0x7FFF_FFFF;
    if a_mag == 0 && b_mag == 0 {
        return sgn_a & sgn_b;
    }
    if a_mag == 0 {
        return b_bits;
    }
    if b_mag == 0 {
        return a_bits;
    }

    let (hi_bits, lo_bits) = if a_mag >= b_mag {
        (a_bits, b_bits)
    } else {
        (b_bits, a_bits)
    };
    let s_hi = hi_bits & 0x8000_0000;
    let s_lo = lo_bits & 0x8000_0000;
    let e_hi = (hi_bits >> 23) & 0xFF;
    let e_lo = (lo_bits >> 23) & 0xFF;
    let m_hi = hi_bits & 0x007F_FFFF;
    let m_lo = lo_bits & 0x007F_FFFF;

    let (sig_hi, exp_hi) = if e_hi == 0 {
        ((m_hi as u64) << 3, -152i32)
    } else {
        ((((1u32 << 23) | m_hi) as u64) << 3, (e_hi as i32) - 153)
    };
    let (sig_lo_raw, exp_lo) = if e_lo == 0 {
        ((m_lo as u64) << 3, -152i32)
    } else {
        ((((1u32 << 23) | m_lo) as u64) << 3, (e_lo as i32) - 153)
    };

    let diff = (exp_hi - exp_lo) as u32;
    let sig_lo = sticky_shr_u64(sig_lo_raw, diff);
    let mag_out = if s_hi == s_lo {
        sig_hi + sig_lo
    } else {
        sig_hi - sig_lo
    };
    if mag_out == 0 {
        return 0;
    }
    rne_u64_exp2_to_ieee_bits(s_hi, mag_out, exp_hi, 8, 23, 127, 254)
}

/// Dynamic `64`-bit signed sticky-LSB integer accumulator (`|acc| < 2^62`, bit 0 sticky) representing
/// `acc * 2^exp2` with `51–54` guard bits above `BF16` / `FP16` (`0` `128`-bit or `256`-bit arithmetic).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StickyAccI64 {
    /// Signed `62`-bit dynamic significand (`0` when zero).
    pub acc: i64,
    /// Base-2 exponent of bit 0 of `acc`.
    pub exp2: i32,
}

impl StickyAccI64 {
    /// Return the exact zero `StickyAccI64`.
    ///
    /// Used by: `StickyAccI64` constructors/mergers, `StickySuperAccU128::to_sticky_i64`,
    /// `crate::backends::cpu::swizzled_tile_cpu`, and CPU GEMM/gather kernels.
    /// Calls: None (constant struct literal).
    #[inline]
    pub const fn zero() -> Self {
        Self { acc: 0, exp2: 0 }
    }

    /// Canonicalize any exact even value (`bit 0 == 0`) to its unique odd significand for associative merging.
    ///
    /// Used by: `StickyAccI64::from_i64`, `StickyAccI64::merge`, and `StickyAccI64::apply_post_scale`.
    /// Calls: `StickyAccI64::zero`.
    #[inline]
    pub const fn canonicalize(self) -> Self {
        if self.acc == 0 {
            return Self::zero();
        }
        if (self.acc as u64 & 1) != 0 {
            return self;
        }
        let mag = self.acc.unsigned_abs();
        let tz = mag.trailing_zeros();
        let m_odd = mag >> tz;
        let signed = if self.acc < 0 {
            0u64.wrapping_sub(m_odd) as i64
        } else {
            m_odd as i64
        };
        Self {
            acc: signed,
            exp2: self.exp2 + (tz as i32),
        }
    }

    /// Construct a normalized `StickyAccI64` (`|acc| < 2^62`) from `c * 2^exp2`.
    ///
    /// Used by: `StickyAccI64::from_i64_scaled_post`, `StickyAccI64::from_f32_bits`,
    /// `crate::backends::cpu::swizzled_tile_cpu`, `crate::runtime::moe_executor`, and CPU GEMM kernels.
    /// Calls: `StickyAccI64::zero`, `sticky_shr_u64`, and `StickyAccI64::canonicalize`.
    #[inline]
    pub const fn from_i64(c: i64, exp2: i32) -> Self {
        if c == 0 {
            return Self::zero();
        }
        let mag = c.unsigned_abs();
        if mag >= (1u64 << 62) {
            let shr = if mag >= (1u64 << 63) { 2 } else { 1 };
            let sm = sticky_shr_u64(mag, shr);
            let signed = if c < 0 {
                0u64.wrapping_sub(sm) as i64
            } else {
                sm as i64
            };
            return (Self {
                acc: signed,
                exp2: exp2 + (shr as i32),
            })
            .canonicalize();
        }
        (Self { acc: c, exp2 }).canonicalize()
    }

    /// Construct a `StickyAccI64` from `c * 2^exp2` multiplied by an `BitLockIntPostScale` (`sig24 * 2^(exp2_sc - 24)`).
    ///
    /// Used by: `crate::backends::cpu::swizzled_tile_cpu`, `cpu_any_int_fp4_gemm_f32`, and
    /// `cpu_vnni_i8_i4_e2m1_gemm_f32`.
    /// Calls: `StickyAccI64::zero`, `StickyAccI64::from_i64`, and `StickyAccI64::apply_post_scale`.
    #[inline]
    pub const fn from_i64_scaled_post(c: i64, exp2: i32, sc: BitLockIntPostScale) -> Self {
        if c == 0 || (sc.flags_u16 & BITLOCK_POST_SCALE_FLAG_ZERO) != 0 || sc.sig24_u32 == 0 {
            return Self::zero();
        }
        let neg = (c < 0) ^ ((sc.flags_u16 & BITLOCK_POST_SCALE_FLAG_NEGATIVE) != 0);
        if (sc.flags_u16 & BITLOCK_POST_SCALE_FLAG_POW2) != 0 {
            let signed_c = if neg {
                0u64.wrapping_sub(c.unsigned_abs()) as i64
            } else {
                let m = c.unsigned_abs();
                if m >= (1u64 << 63) {
                    return Self::from_i64(c, exp2).apply_post_scale(sc);
                }
                m as i64
            };
            return Self::from_i64(signed_c, exp2 + (sc.exp2_i16 as i32) - 1);
        }
        Self::from_i64(c, exp2).apply_post_scale(sc)
    }

    /// Unpack a finite `FP32` bit pattern into `StickyAccI64` (`0` on `+-0.0` or non-finite).
    ///
    /// Used by: `crate::backends::cpu::swizzled_tile_cpu` and `crate::runtime::moe_executor`.
    /// Calls: `StickyAccI64::zero` and `StickyAccI64::from_i64`.
    #[inline]
    pub const fn from_f32_bits(bits: u32) -> Self {
        let mag31 = bits & 0x7FFF_FFFF;
        if mag31 == 0 || mag31 >= 0x7F80_0000 {
            return Self::zero();
        }
        let exp_raw = (mag31 >> 23) & 0xFF;
        let frac = mag31 & 0x007F_FFFF;
        let (sig, exp2) = if exp_raw == 0 {
            (frac as i64, -149)
        } else {
            (((1u32 << 23) | frac) as i64, (exp_raw as i32) - 150)
        };
        Self::from_i64(if (bits >> 31) != 0 { -sig } else { sig }, exp2)
    }

    /// Associatively merge `self + other` inside the `62`-bit sticky window (`0` `64`-bit overflow).
    ///
    /// Used by: `crate::backends::cpu::swizzled_tile_cpu`, `crate::runtime::moe_executor`, and CPU GEMM kernels.
    /// Calls: `sticky_shr_i64`, `StickyAccI64::zero`, and `StickyAccI64::canonicalize`.
    #[inline]
    pub const fn merge(self, other: Self) -> Self {
        if self.acc == 0 {
            return other;
        }
        if other.acc == 0 {
            return self;
        }
        let (hi, lo) = if other.exp2 > self.exp2 {
            (other, self)
        } else {
            (self, other)
        };
        let mag_hi = hi.acc.unsigned_abs();
        let msb_hi = 63 - mag_hi.leading_zeros();
        let headroom = if msb_hi < 60 { 60 - msb_hi } else { 0 };
        let d = (hi.exp2 - lo.exp2) as u32;
        let fits = d <= headroom;
        let sh_hi = if fits { d } else { headroom + 1 };
        let e_out = if fits {
            lo.exp2
        } else {
            hi.exp2 - (headroom as i32) - 1
        };
        let lo_aligned = if fits {
            lo.acc
        } else {
            sticky_shr_i64(lo.acc, d - headroom - 1)
        };
        let hi_shifted = if sh_hi == 0 {
            hi.acc
        } else {
            ((hi.acc as u64) << sh_hi) as i64
        };
        let sum = hi_shifted.wrapping_add(lo_aligned);
        if sum == 0 {
            return Self::zero();
        }
        let ovf = sum.unsigned_abs() >= (1u64 << 62);
        let norm_sum = if ovf { sticky_shr_i64(sum, 1) } else { sum };
        let norm_exp = if ovf { e_out + 1 } else { e_out };
        (Self {
            acc: norm_sum,
            exp2: norm_exp,
        })
        .canonicalize()
    }

    /// Apply an `BitLockIntPostScale` (`sig24 * 2^(exp2 - 24)`) using pure `64`-bit limb multiplication (`0` `128`-bit types).
    ///
    /// Used by: `StickyAccI64::from_i64_scaled_post`, `crate::backends::cpu::swizzled_tile_cpu`,
    /// `crate::runtime::moe_executor`, and CPU GEMM/gather kernels.
    /// Calls: `StickyAccI64::zero`, `sticky_shr_u64`, `mul_u64_u32_to_u128_pair`,
    /// `u128_sticky_shr_pair`, and `StickyAccI64::canonicalize`.
    #[inline]
    pub const fn apply_post_scale(self, post: BitLockIntPostScale) -> Self {
        if self.acc == 0 || (post.flags_u16 & BITLOCK_POST_SCALE_FLAG_ZERO) != 0 || post.sig24_u32 == 0
        {
            return Self::zero();
        }
        let sign_neg = (self.acc < 0) ^ ((post.flags_u16 & BITLOCK_POST_SCALE_FLAG_NEGATIVE) != 0);
        let mut mag = self.acc.unsigned_abs();
        let msb = 63 - mag.leading_zeros();
        let mut norm_exp = self.exp2;
        if msb > 61 {
            let shr = msb - 61;
            mag = sticky_shr_u64(mag, shr);
            norm_exp += shr as i32;
        } else if msb < 60 {
            let shl = 60 - msb;
            mag <<= shl;
            norm_exp -= shl as i32;
        }
        let (p_hi, p_lo) = mul_u64_u32_to_u128_pair(mag, post.sig24_u32);
        let (_out_hi, out_lo) = u128_sticky_shr_pair(24, p_hi, p_lo);
        let signed_out = if sign_neg {
            0u64.wrapping_sub(out_lo) as i64
        } else {
            out_lo as i64
        };
        (Self {
            acc: signed_out,
            exp2: norm_exp + (post.exp2_i16 as i32),
        })
        .canonicalize()
    }

    /// Single-step integer RNE conversion to `16`-bit `BF16` bits (`+0.0` on zero).
    ///
    /// Used by: `StickyAccI64::write_to_dtype_bytes`.
    /// Calls: `rne_u64_exp2_to_ieee_bits`.
    #[inline]
    pub const fn to_bf16_bits(self) -> u16 {
        if self.acc == 0 {
            return 0;
        }
        let sign16 = if self.acc < 0 { 0x8000u32 } else { 0 };
        rne_u64_exp2_to_ieee_bits(sign16, self.acc.unsigned_abs(), self.exp2, 8, 7, 127, 254) as u16
    }

    /// Single-step integer RNE conversion to `16`-bit IEEE-754 `FP16` bits (`+0.0` on zero).
    ///
    /// Used by: `StickyAccI64::write_to_dtype_bytes`.
    /// Calls: `rne_u64_exp2_to_ieee_bits`.
    #[inline]
    pub const fn to_f16_bits(self) -> u16 {
        if self.acc == 0 {
            return 0;
        }
        let sign16 = if self.acc < 0 { 0x8000u32 } else { 0 };
        rne_u64_exp2_to_ieee_bits(sign16, self.acc.unsigned_abs(), self.exp2, 5, 10, 15, 30) as u16
    }

    /// Single-step integer RNE conversion to `32`-bit IEEE-754 `FP32` bits (`+0.0` on zero).
    ///
    /// Used by: `StickyAccI64::write_to_dtype_bytes`, `StickySuperAccU128::to_f32_bits`,
    /// `crate::backends::cpu::swizzled_tile_cpu`, and CPU GEMM/transform kernels.
    /// Calls: `rne_u64_exp2_to_ieee_bits`.
    #[inline]
    pub const fn to_f32_bits(self) -> u32 {
        if self.acc == 0 {
            return 0;
        }
        let sign32 = if self.acc < 0 { 0x8000_0000u32 } else { 0 };
        rne_u64_exp2_to_ieee_bits(sign32, self.acc.unsigned_abs(), self.exp2, 8, 23, 127, 254)
    }

    /// Single-step integer RNE conversion to `64`-bit IEEE-754 `FP64` bits (`+0.0` on zero).
    ///
    /// Used by: `StickyAccI64::write_to_dtype_bytes`, `StickySuperAccU128::to_f64_bits`,
    /// `cpu_h64_act_transform_f64`, and `cpu_embed_gather_exact`.
    /// Calls: `rne_u64_exp2_to_f64_bits`.
    #[inline]
    pub const fn to_f64_bits(self) -> u64 {
        if self.acc == 0 {
            return 0;
        }
        let sign64 = if self.acc < 0 { 1u64 << 63 } else { 0 };
        rne_u64_exp2_to_f64_bits(sign64, self.acc.unsigned_abs(), self.exp2)
    }

    /// Write rounded value into `out_bytes` at element `dst_idx` according to `out_dtype`.
    ///
    /// Used by: `StickySuperAccU128::write_to_dtype_bytes`, `cpu_embed_gather_exact`,
    /// `crate::backends::cpu::swizzled_tile_cpu`, and `crate::runtime::moe_executor`.
    /// Calls: `StickyAccI64::to_f32_bits`, `StickyAccI64::to_f64_bits`, `StickyAccI64::to_f16_bits`,
    /// `StickyAccI64::to_bf16_bits`, `f32_to_e4m3fn_signed_byte_rne`, and `f32_to_e5m2_signed_byte_rne`.
    #[inline]
    pub fn write_to_dtype_bytes(self, out_dtype: u8, out_bytes: &mut [u8], dst_idx: usize) {
        match out_dtype {
            BITLOCK_DTYPE_F8_E4M3 => {
                out_bytes[dst_idx] =
                    f32_to_e4m3fn_signed_byte_rne(f32::from_bits(self.to_f32_bits()));
            }
            BITLOCK_DTYPE_F8_E5M2 => {
                out_bytes[dst_idx] =
                    f32_to_e5m2_signed_byte_rne(f32::from_bits(self.to_f32_bits()));
            }
            BITLOCK_DTYPE_F32 => {
                let o = dst_idx * 4;
                out_bytes[o..o + 4].copy_from_slice(&self.to_f32_bits().to_le_bytes());
            }
            BITLOCK_DTYPE_F64 => {
                let o = dst_idx * 8;
                out_bytes[o..o + 8].copy_from_slice(&self.to_f64_bits().to_le_bytes());
            }
            BITLOCK_DTYPE_F16 => {
                let o = dst_idx * 2;
                out_bytes[o..o + 2].copy_from_slice(&self.to_f16_bits().to_le_bytes());
            }
            _ => {
                let o = dst_idx * 2;
                out_bytes[o..o + 2].copy_from_slice(&self.to_bf16_bits().to_le_bytes());
            }
        }
    }
}

/// Dynamic `128`-bit (`2 x u64`, sign-magnitude, `hi < 2^62`, bit 0 of `lo` sticky) superaccumulator
/// used **exclusively** for `FP32` accumulation (`102` guard bits above `FP32`, `0` `256`-bit arithmetic).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StickySuperAccU128 {
    /// Sign flag (`1` if negative, `0` if non-negative).
    pub sign: u32,
    /// Upper `64` bits (`hi < 2^62`).
    pub hi: u64,
    /// Lower `64` bits (bit 0 sticky).
    pub lo: u64,
    /// Base-2 exponent of bit 0 of `lo`.
    pub exp2: i32,
}

impl StickySuperAccU128 {
    /// Return the exact zero `StickySuperAccU128`.
    ///
    /// Used by: `StickySuperAccU128` constructors/mergers, `crate::backends::cpu::swizzled_tile_cpu`,
    /// `transform_block64_int_h64_u128`, `transform_block16_int_k16_u128`, and CPU `FP32` GEMM/gather kernels.
    /// Calls: None (constant struct literal).
    #[inline]
    pub const fn zero() -> Self {
        Self {
            sign: 0,
            hi: 0,
            lo: 0,
            exp2: 0,
        }
    }

    /// Canonicalize any exact even value (`lo & 1 == 0`) to its unique odd significand.
    ///
    /// Used by: `StickySuperAccU128::from_i64`, `StickySuperAccU128::from_i64_scaled_post`,
    /// `StickySuperAccU128::merge`, `StickySuperAccU128::apply_post_scale_u128`, and
    /// `crate::backends::cpu::swizzled_tile_cpu`.
    /// Calls: `StickySuperAccU128::zero`.
    #[inline]
    pub const fn canonicalize(self) -> Self {
        if (self.hi | self.lo) == 0 {
            return Self::zero();
        }
        if (self.lo & 1) != 0 {
            return self;
        }
        if self.lo == 0 {
            let tz = self.hi.trailing_zeros();
            return Self {
                sign: self.sign,
                hi: 0,
                lo: self.hi >> tz,
                exp2: self.exp2 + 64 + (tz as i32),
            };
        }
        let tz = self.lo.trailing_zeros();
        let nlo = (self.lo >> tz) | (self.hi << (64 - tz));
        let nhi = self.hi >> tz;
        Self {
            sign: self.sign,
            hi: nhi,
            lo: nlo,
            exp2: self.exp2 + (tz as i32),
        }
    }

    /// Construct a canonical `StickySuperAccU128` from signed `64`-bit integer `c * 2^exp2`.
    ///
    /// Used by: `transform_block64_int_h64_u128`, `transform_block16_int_k16_u128`,
    /// `crate::backends::cpu::swizzled_tile_cpu`, `crate::runtime::moe_executor`, and CPU GEMM kernels.
    /// Calls: `StickySuperAccU128::zero` and `StickySuperAccU128::canonicalize`.
    #[inline]
    pub const fn from_i64(c: i64, exp2: i32) -> Self {
        if c == 0 {
            return Self::zero();
        }
        (Self {
            sign: if c < 0 { 1 } else { 0 },
            hi: 0,
            lo: c.unsigned_abs(),
            exp2,
        })
        .canonicalize()
    }

    /// Construct an exact `StickySuperAccU128` from `(c * 2^exp2) * sc` without intermediate `64`-bit truncation.
    ///
    /// Used by: `crate::backends::cpu::swizzled_tile_cpu`, `cpu_any_int_fp4_gemm_f32`, and
    /// `cpu_vnni_i8_i4_e2m1_gemm_f32`.
    /// Calls: `StickySuperAccU128::zero`, `mul_u64_u32_to_u128_pair`, `u128_sticky_shr_pair`, and
    /// `StickySuperAccU128::canonicalize`.
    #[inline]
    pub const fn from_i64_scaled_post(c: i64, exp2: i32, sc: BitLockIntPostScale) -> Self {
        if c == 0 || (sc.flags_u16 & BITLOCK_POST_SCALE_FLAG_ZERO) != 0 || sc.sig24_u32 == 0 {
            return Self::zero();
        }
        let sign = if (c < 0) ^ ((sc.flags_u16 & BITLOCK_POST_SCALE_FLAG_NEGATIVE) != 0) {
            1
        } else {
            0
        };
        if (sc.flags_u16 & BITLOCK_POST_SCALE_FLAG_POW2) != 0 {
            return (Self {
                sign,
                hi: 0,
                lo: c.unsigned_abs(),
                exp2: exp2 + (sc.exp2_i16 as i32) - 1,
            })
            .canonicalize();
        }
        let (hi, lo) = mul_u64_u32_to_u128_pair(c.unsigned_abs(), sc.sig24_u32);
        let (nhi, nlo, nexp) = if hi >= (1u64 << 62) {
            let (sh, sl) = u128_sticky_shr_pair(2, hi, lo);
            (sh, sl, exp2 + (sc.exp2_i16 as i32) - 22)
        } else {
            (hi, lo, exp2 + (sc.exp2_i16 as i32) - 24)
        };
        (Self {
            sign,
            hi: nhi,
            lo: nlo,
            exp2: nexp,
        })
        .canonicalize()
    }

    /// Associatively merge `self + other` using `2 x u64` sticky shifting (`hi < 2^62`, `0` `256`-bit math).
    ///
    /// Used by: `transform_block64_int_h64_u128`, `transform_block16_int_k16_u128`,
    /// `crate::backends::cpu::swizzled_tile_cpu`, `crate::runtime::moe_executor`, and CPU GEMM/CSR kernels.
    /// Calls: `u128_sticky_shr_pair`, `add_u128_pair`, `sub_u128_pair`, `StickySuperAccU128::zero`, and
    /// `StickySuperAccU128::canonicalize`.
    #[inline]
    pub const fn merge(self, other: Self) -> Self {
        if (self.hi | self.lo) == 0 {
            return other;
        }
        if (other.hi | other.lo) == 0 {
            return self;
        }
        let (a, b) = if other.exp2 > self.exp2 {
            (other, self)
        } else {
            (self, other)
        };
        let msb_a = if a.hi != 0 {
            127 - a.hi.leading_zeros()
        } else {
            63 - a.lo.leading_zeros()
        };
        let headroom = if msb_a < 124 { 124 - msb_a } else { 0 };
        let d = (a.exp2 - b.exp2) as u32;
        let sh_left = if d <= headroom { d } else { headroom + 1 };
        let mut e_out = if d <= headroom {
            b.exp2
        } else {
            a.exp2 - (headroom as i32) - 1
        };

        let (ah, al) = if sh_left >= 64 {
            (a.lo << (sh_left - 64), 0)
        } else if sh_left > 0 {
            ((a.hi << sh_left) | (a.lo >> (64 - sh_left)), a.lo << sh_left)
        } else {
            (a.hi, a.lo)
        };

        let (bh, bl) = if d > headroom {
            u128_sticky_shr_pair(d - headroom - 1, b.hi, b.lo)
        } else {
            (b.hi, b.lo)
        };

        let (out_sign, mut rh, mut rl) = if a.sign == b.sign {
            let (sh, sl) = add_u128_pair(ah, al, bh, bl);
            (a.sign, sh, sl)
        } else if ah > bh || (ah == bh && al >= bl) {
            let (dh, dl) = sub_u128_pair(ah, al, bh, bl);
            (a.sign, dh, dl)
        } else {
            let (dh, dl) = sub_u128_pair(bh, bl, ah, al);
            (b.sign, dh, dl)
        };
        if (rh | rl) == 0 {
            return Self::zero();
        }
        if rh >= (1u64 << 62) {
            let (sh, sl) = u128_sticky_shr_pair(1, rh, rl);
            rh = sh;
            rl = sl;
            e_out += 1;
        }
        (Self {
            sign: out_sign,
            hi: rh,
            lo: rl,
            exp2: e_out,
        })
        .canonicalize()
    }

    /// Compact `StickySuperAccU128` into `StickyAccI64` (`62`-bit window + sticky LSB).
    ///
    /// Used by: `StickySuperAccU128::to_f32_bits`, `StickySuperAccU128::to_f64_bits`,
    /// `StickySuperAccU128::write_to_dtype_bytes`, `transform_block64_int_h64`,
    /// `transform_block16_int_k16`, and `crate::backends::cpu::swizzled_tile_cpu`.
    /// Calls: `StickyAccI64::zero` and `u128_sticky_shr_pair`.
    #[inline]
    pub const fn to_sticky_i64(self) -> StickyAccI64 {
        if (self.hi | self.lo) == 0 {
            return StickyAccI64::zero();
        }
        if self.hi == 0 && self.lo < (1u64 << 62) {
            let v = if self.sign != 0 {
                0u64.wrapping_sub(self.lo) as i64
            } else {
                self.lo as i64
            };
            return StickyAccI64 {
                acc: v,
                exp2: self.exp2,
            };
        }
        let msb = if self.hi != 0 {
            127 - self.hi.leading_zeros()
        } else {
            63 - self.lo.leading_zeros()
        };
        let shr = msb - 61;
        let (_ch, cl) = u128_sticky_shr_pair(shr, self.hi, self.lo);
        let v = if self.sign != 0 {
            0u64.wrapping_sub(cl) as i64
        } else {
            cl as i64
        };
        StickyAccI64 {
            acc: v,
            exp2: self.exp2 + (shr as i32),
        }
    }

    /// Apply `BitLockIntPostScale` (`sig24 * 2^(exp2 - 24)`) in `2 x u64` (`0` `256`-bit math).
    ///
    /// Used by: `crate::backends::cpu::swizzled_tile_cpu`, `crate::runtime::moe_executor`, and CPU
    /// `FP32` GEMM/gather kernels.
    /// Calls: `StickySuperAccU128::zero`, `u128_sticky_shr_pair`, `mul_u64_u32_to_u128_pair`, and
    /// `StickySuperAccU128::canonicalize`.
    #[inline]
    pub const fn apply_post_scale_u128(self, post: BitLockIntPostScale) -> Self {
        if (self.hi | self.lo) == 0
            || (post.flags_u16 & BITLOCK_POST_SCALE_FLAG_ZERO) != 0
            || post.sig24_u32 == 0
        {
            return Self::zero();
        }
        let out_sign = self.sign
            ^ if (post.flags_u16 & BITLOCK_POST_SCALE_FLAG_NEGATIVE) != 0 {
                1
            } else {
                0
            };
        if (post.flags_u16 & BITLOCK_POST_SCALE_FLAG_POW2) != 0 {
            return Self {
                sign: out_sign,
                hi: self.hi,
                lo: self.lo,
                exp2: self.exp2 + (post.exp2_i16 as i32) - 1,
            };
        }
        let mut sh = self.hi;
        let mut sl = self.lo;
        let mut se = self.exp2;
        // Bound `(sh:sl)` to `< 2^102` so multiplying by `sig24_u32 < 2^24` stays strictly `< 2^126`.
        if sh >= (1u64 << 38) {
            let msb_h = 63 - sh.leading_zeros();
            let shr = msb_h - 37;
            let (nh, nl) = u128_sticky_shr_pair(shr, sh, sl);
            sh = nh;
            sl = nl;
            se += shr as i32;
        }
        let (p0_hi, out_lo) = mul_u64_u32_to_u128_pair(sl, post.sig24_u32);
        let out_hi = sh * (post.sig24_u32 as u64) + p0_hi;
        let (fh, fl, fe) = if out_hi >= (1u64 << 62) {
            let (nh, nl) = u128_sticky_shr_pair(1, out_hi, out_lo);
            (nh, nl, se + (post.exp2_i16 as i32) - 23)
        } else {
            (out_hi, out_lo, se + (post.exp2_i16 as i32) - 24)
        };
        (Self {
            sign: out_sign,
            hi: fh,
            lo: fl,
            exp2: fe,
        })
        .canonicalize()
    }

    /// Single-step integer RNE conversion to `32`-bit IEEE-754 `FP32` bits.
    ///
    /// Used by: `crate::backends::cpu::swizzled_tile_cpu`, `cpu_h64_act_transform_f32`, and CPU `FP32`
    /// GEMM/CSR kernels.
    /// Calls: `StickySuperAccU128::to_sticky_i64` and `StickyAccI64::to_f32_bits`.
    #[inline]
    pub const fn to_f32_bits(self) -> u32 {
        self.to_sticky_i64().to_f32_bits()
    }

    /// Single-step integer RNE conversion to `64`-bit IEEE-754 `FP64` bits.
    ///
    /// Used by: `cpu_h64_act_transform_f64` and `cpu_embed_gather_exact`.
    /// Calls: `StickySuperAccU128::to_sticky_i64` and `StickyAccI64::to_f64_bits`.
    #[inline]
    pub const fn to_f64_bits(self) -> u64 {
        self.to_sticky_i64().to_f64_bits()
    }

    /// Write rounded value into `out_bytes` at element `dst_idx` according to `out_dtype`.
    ///
    /// Used by: `crate::backends::cpu::swizzled_tile_cpu` and `cpu_embed_gather_exact`.
    /// Calls: `StickySuperAccU128::to_sticky_i64` and `StickyAccI64::write_to_dtype_bytes`.
    #[inline]
    pub fn write_to_dtype_bytes(self, out_dtype: u8, out_bytes: &mut [u8], dst_idx: usize) {
        self.to_sticky_i64()
            .write_to_dtype_bytes(out_dtype, out_bytes, dst_idx);
    }
}

/// Exact unpacked integer representation `(-1)^sign * sig * 2^exp2` (`sig < 2^53`) of any scalar element.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnpackedIntElem {
    /// Sign bit (`1` if negative, `0` if non-negative).
    pub sign: u32,
    /// Exact integer significand (`0` for `+-0.0` or non-finite).
    pub sig: u64,
    /// Unbiased base-2 exponent of bit 0 of `sig`.
    pub exp2: i32,
    /// Non-finite tag (`0 = finite`, `1 = +-Infinity`, `2 = NaN`).
    pub nonfin: u8,
}

/// Unpack element `idx` from little-endian `bytes` according to `BITLOCK_DTYPE_*` `dtype` into exact integer
/// `(sign, sig, exp2, nonfin)` fields (`0` floating-point instructions, canonicalizing `-0.0 -> +0.0` on `sig == 0`).
///
/// Used by: `decode_float_elem_f32`, `crate::backends::cpu::swizzled_tile_cpu`, and CPU GEMM/transform/gather kernels.
/// Calls: `read_i32_le`, `read_u32_le`, `read_u16_le`, `sign_extend_i4`, and `UnpackedIntElem::default`.
#[inline]
pub(crate) fn unpack_elem_to_int(bytes: &[u8], idx: usize, dtype: u8) -> UnpackedIntElem {
    match dtype {
        BITLOCK_DTYPE_I8 => {
            let v = bytes.get(idx).copied().unwrap_or(0) as i8 as i32;
            UnpackedIntElem {
                sign: u32::from(v < 0),
                sig: v.unsigned_abs() as u64,
                exp2: 0,
                nonfin: 0,
            }
        }
        BITLOCK_DTYPE_U8 => {
            let v = bytes.get(idx).copied().unwrap_or(0) as u64;
            UnpackedIntElem {
                sign: 0,
                sig: v,
                exp2: 0,
                nonfin: 0,
            }
        }
        BITLOCK_DTYPE_I32 => {
            let v = read_i32_le(bytes, idx);
            UnpackedIntElem {
                sign: u32::from(v < 0),
                sig: v.unsigned_abs() as u64,
                exp2: 0,
                nonfin: 0,
            }
        }
        BITLOCK_DTYPE_U32 => {
            let v = read_u32_le(bytes, idx);
            UnpackedIntElem {
                sign: 0,
                sig: v as u64,
                exp2: 0,
                nonfin: 0,
            }
        }
        BITLOCK_DTYPE_NF4 => {
            let b = bytes.get(idx >> 1).copied().unwrap_or(0);
            let nib = (b >> ((idx & 1) * 4)) & 0xF;
            let bits = LUT_NF4_QLORA_F32[nib as usize].to_bits();
            if (bits & 0x7FFF_FFFF) == 0 {
                UnpackedIntElem::default()
            } else {
                let sign = (bits >> 31) & 1;
                let e = ((bits >> 23) & 0xFF) as i32;
                let m = (bits & 0x7F_FFFF) as u64;
                UnpackedIntElem {
                    sign,
                    sig: (1u64 << 23) | m,
                    exp2: e - 150,
                    nonfin: 0,
                }
            }
        }
        BITLOCK_DTYPE_I4_PACKED => {
            let b = bytes.get(idx >> 1).copied().unwrap_or(0);
            let nib = (b >> ((idx & 1) * 4)) & 0xF;
            let v = sign_extend_i4(nib);
            UnpackedIntElem {
                sign: u32::from(v < 0),
                sig: v.unsigned_abs() as u64,
                exp2: 0,
                nonfin: 0,
            }
        }
        BITLOCK_DTYPE_U4_PACKED => {
            let b = bytes.get(idx >> 1).copied().unwrap_or(0);
            let nib = (b >> ((idx & 1) * 4)) & 0xF;
            UnpackedIntElem {
                sign: 0,
                sig: nib as u64,
                exp2: 0,
                nonfin: 0,
            }
        }
        BITLOCK_DTYPE_NVFP4 => {
            let b = bytes.get(idx >> 1).copied().unwrap_or(0);
            let nib = (b >> ((idx & 1) * 4)) & 0xF;
            let v2 = LUT_E2M1_2X_I8[nib as usize] as i32;
            UnpackedIntElem {
                sign: u32::from(v2 < 0),
                sig: v2.unsigned_abs() as u64,
                exp2: -1,
                nonfin: 0,
            }
        }
        BITLOCK_DTYPE_F8_E4M3 | BITLOCK_DTYPE_AUTO => {
            let b = bytes.get(idx).copied().unwrap_or(0);
            let sign = ((b >> 7) & 1) as u32;
            let u = b & 0x7F;
            if u == 0x7F {
                return UnpackedIntElem {
                    sign,
                    sig: 0,
                    exp2: 0,
                    nonfin: 2,
                };
            }
            if u == 0 {
                return UnpackedIntElem::default();
            }
            let e = (u >> 3) as i32;
            let m = (u & 7) as u64;
            if e == 0 {
                UnpackedIntElem {
                    sign,
                    sig: m,
                    exp2: -9,
                    nonfin: 0,
                }
            } else {
                UnpackedIntElem {
                    sign,
                    sig: 8 | m,
                    exp2: e - 10,
                    nonfin: 0,
                }
            }
        }
        BITLOCK_DTYPE_UE4M3 => {
            let b = bytes.get(idx).copied().unwrap_or(0);
            if b == 0x7F {
                return UnpackedIntElem {
                    sign: 0,
                    sig: 0,
                    exp2: 0,
                    nonfin: 2,
                };
            }
            if b == 0 {
                return UnpackedIntElem::default();
            }
            if b < 8 {
                UnpackedIntElem {
                    sign: 0,
                    sig: b as u64,
                    exp2: -9,
                    nonfin: 0,
                }
            } else {
                let e = ((b >> 3) & 0xF) as i32;
                let m = (b & 7) as u64;
                UnpackedIntElem {
                    sign: 0,
                    sig: 8 | m,
                    exp2: e - 10,
                    nonfin: 0,
                }
            }
        }
        BITLOCK_DTYPE_E8M0 => {
            let b = bytes.get(idx).copied().unwrap_or(0);
            if b == 0xFF {
                return UnpackedIntElem {
                    sign: 0,
                    sig: 0,
                    exp2: 0,
                    nonfin: 2,
                };
            }
            UnpackedIntElem {
                sign: 0,
                sig: 1,
                exp2: (b as i32) - 127,
                nonfin: 0,
            }
        }
        BITLOCK_DTYPE_F8_E5M2 => {
            let b = bytes.get(idx).copied().unwrap_or(0);
            let sign = ((b >> 7) & 1) as u32;
            let e = ((b >> 2) & 0x1F) as i32;
            let m = (b & 3) as u64;
            if e == 31 {
                return UnpackedIntElem {
                    sign,
                    sig: 0,
                    exp2: 0,
                    nonfin: if m == 0 { 1 } else { 2 },
                };
            }
            if e == 0 && m == 0 {
                return UnpackedIntElem::default();
            }
            if e == 0 {
                UnpackedIntElem {
                    sign,
                    sig: m,
                    exp2: -16,
                    nonfin: 0,
                }
            } else {
                UnpackedIntElem {
                    sign,
                    sig: 4 | m,
                    exp2: e - 17,
                    nonfin: 0,
                }
            }
        }
        BITLOCK_DTYPE_BF16 => {
            let raw = read_u16_le(bytes, idx) as u32;
            let sign = (raw >> 15) & 1;
            let e = ((raw >> 7) & 0xFF) as i32;
            let m = (raw & 0x7F) as u64;
            if e == 255 {
                return UnpackedIntElem {
                    sign,
                    sig: 0,
                    exp2: 0,
                    nonfin: if m == 0 { 1 } else { 2 },
                };
            }
            if e == 0 && m == 0 {
                return UnpackedIntElem::default();
            }
            if e == 0 {
                UnpackedIntElem {
                    sign,
                    sig: m,
                    exp2: -133,
                    nonfin: 0,
                }
            } else {
                UnpackedIntElem {
                    sign,
                    sig: 128 | m,
                    exp2: e - 134,
                    nonfin: 0,
                }
            }
        }
        BITLOCK_DTYPE_F16 => {
            let raw = read_u16_le(bytes, idx) as u32;
            let sign = (raw >> 15) & 1;
            let e = ((raw >> 10) & 0x1F) as i32;
            let m = (raw & 0x3FF) as u64;
            if e == 31 {
                return UnpackedIntElem {
                    sign,
                    sig: 0,
                    exp2: 0,
                    nonfin: if m == 0 { 1 } else { 2 },
                };
            }
            if e == 0 && m == 0 {
                return UnpackedIntElem::default();
            }
            if e == 0 {
                UnpackedIntElem {
                    sign,
                    sig: m,
                    exp2: -24,
                    nonfin: 0,
                }
            } else {
                UnpackedIntElem {
                    sign,
                    sig: 1024 | m,
                    exp2: e - 25,
                    nonfin: 0,
                }
            }
        }
        BITLOCK_DTYPE_F64 => {
            let o = idx * 8;
            let bits = if o + 8 <= bytes.len() {
                u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap())
            } else {
                0
            };
            let sign = ((bits >> 63) & 1) as u32;
            let e = ((bits >> 52) & 0x7FF) as i32;
            let m = bits & 0x000F_FFFF_FFFF_FFFF;
            if e == 0x7FF {
                return UnpackedIntElem {
                    sign,
                    sig: 0,
                    exp2: 0,
                    nonfin: if m == 0 { 1 } else { 2 },
                };
            }
            if e == 0 && m == 0 {
                return UnpackedIntElem::default();
            }
            if e == 0 {
                UnpackedIntElem {
                    sign,
                    sig: m,
                    exp2: -1074,
                    nonfin: 0,
                }
            } else {
                UnpackedIntElem {
                    sign,
                    sig: (1u64 << 52) | m,
                    exp2: e - 1075,
                    nonfin: 0,
                }
            }
        }
        _ => {
            let o = idx * 4;
            let bits = if o + 4 <= bytes.len() {
                u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap())
            } else {
                0
            };
            let sign = (bits >> 31) & 1;
            let e = ((bits >> 23) & 0xFF) as i32;
            let m = (bits & 0x7F_FFFF) as u64;
            if e == 255 {
                return UnpackedIntElem {
                    sign,
                    sig: 0,
                    exp2: 0,
                    nonfin: if m == 0 { 1 } else { 2 },
                };
            }
            if e == 0 && m == 0 {
                return UnpackedIntElem::default();
            }
            if e == 0 {
                UnpackedIntElem {
                    sign,
                    sig: m,
                    exp2: -149,
                    nonfin: 0,
                }
            } else {
                UnpackedIntElem {
                    sign,
                    sig: (1u64 << 23) | m,
                    exp2: e - 150,
                    nonfin: 0,
                }
            }
        }
    }
}

/// Canonical runtime integer precision tier under Policy (A):
/// - `W8A8I8StickyI64`: `1`-limb `INT8` + `64`-bit `StickyAccI64` for discrete unit-scale unrotated `W8A8`.
/// - `Bfp16StickyI64`: `2`-limb `BFP16` (`m_bits = 14`) + `64`-bit `StickyAccI64` (`0` `128`-bit math) for
///   `BF16 -> BF16` (`Compact`, including `W4A16 NVFP4 + BF16` and `GPTQ + BF16` with `qz == 0`).
/// - `Bfp24StickyI64`: `3`-limb `BFP24` (`m_bits = 22`, dynamically skipping limb `b0` when `b0 == 0`) +
///   `64`-bit `StickyAccI64` (`0` `128`-bit math) for `FP16`, `StrictBitwise`, or asymmetric `qz != 0` on non-`FP32`.
/// - `Bfp24StickyU128`: `3`-limb `BFP24` (with dynamic `b0 == 0` skip) + `128`-bit `2 x u64`
///   `StickySuperAccU128` (`0` `256`-bit math) **exclusively** when `w_dtype`, `act_dtype`, or `out_dtype` is `FP32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuPolicyAPrecision {
    /// `1`-limb `INT8` + `StickyAccI64`.
    W8A8I8StickyI64,
    /// `2`-limb `BFP16` + `StickyAccI64`.
    Bfp16StickyI64,
    /// `3`-limb `BFP24` (dynamic `b0 == 0` skip) + `StickyAccI64`.
    Bfp24StickyI64,
    /// `3`-limb `BFP24` (dynamic `b0 == 0` skip) + `2 x u64` `StickySuperAccU128` (`FP32` only).
    Bfp24StickyU128,
}

impl CpuPolicyAPrecision {
    /// Select the Policy (A) activation slicing and sticky accumulator tier.
    ///
    /// Used by: `crate::backends::cpu::swizzled_tile_cpu`, `cpu_any_float_gemm_f32`, and
    /// `cpu_any_int_fp4_gemm_f32`.
    /// Calls: None (compile-time/constant dtype classification).
    #[inline]
    pub const fn select(
        w_dtype: u8,
        act_dtype: u8,
        out_dtype: u8,
        strict_or_xlo: bool,
        has_asym_qz: bool,
        is_rotated: bool,
        unit_scale: bool,
    ) -> Self {
        let any_fp32 = w_dtype == BITLOCK_DTYPE_F32
            || act_dtype == BITLOCK_DTYPE_F32
            || out_dtype == BITLOCK_DTYPE_F32
            || w_dtype == BITLOCK_DTYPE_F64
            || act_dtype == BITLOCK_DTYPE_F64
            || out_dtype == BITLOCK_DTYPE_F64;
        if any_fp32 {
            return Self::Bfp24StickyU128;
        }
        let discrete_w8a8 = !is_rotated
            && unit_scale
            && !has_asym_qz
            && matches!(
                act_dtype,
                BITLOCK_DTYPE_I8 | BITLOCK_DTYPE_I4_PACKED | BITLOCK_DTYPE_U4_PACKED | BITLOCK_DTYPE_NVFP4
            );
        if discrete_w8a8 {
            return Self::W8A8I8StickyI64;
        }
        if act_dtype == BITLOCK_DTYPE_F16
            || out_dtype == BITLOCK_DTYPE_F16
            || strict_or_xlo
            || has_asym_qz
        {
            return Self::Bfp24StickyI64;
        }
        Self::Bfp16StickyI64
    }

    /// Return `true` iff this tier uses the `128`-bit (`2 x u64`) `StickySuperAccU128` (`FP32` path).
    ///
    /// Used by: `crate::backends::cpu::swizzled_tile_cpu` and `crate::runtime::moe_executor`.
    /// Calls: None (enum variant match).
    #[inline]
    pub const fn uses_u128(self) -> bool {
        matches!(self, Self::Bfp24StickyU128)
    }
}

/// `64`-byte-aligned pre-sliced and `eo128`-permuted `64`-element activation block with pre-hoisted
/// `x_sum` scalars (`sum_q_x`, `sum_b2_s8`, `sum_b1_u8`, `sum_b0_u8`, and `16`-element subblock sums).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct CpuSlicedActBlock64 {
    /// Chronological signed top byte limb `b2_s8` in `[-128, +127]`.
    pub b2_s8: [i8; 64],
    /// Chronological unsigned middle byte limb `b1_u8` in `[0, 255]`.
    pub b1_u8: [u8; 64],
    /// Chronological unsigned low byte limb `b0_u8` in `[0, 255]`.
    pub b0_u8: [u8; 64],
    /// `eo128` `128`-bit lane `[even16_0, odd16_0, even16_1, odd16_1]` top byte limb `b2_s8`.
    pub eo128_b2_s8: [i8; 64],
    /// `eo128` `128`-bit lane `[even16_0, odd16_0, even16_1, odd16_1]` middle byte limb `b1_u8`.
    pub eo128_b1_u8: [u8; 64],
    /// `eo128` `128`-bit lane `[even16_0, odd16_0, even16_1, odd16_1]` low byte limb `b0_u8`.
    pub eo128_b0_u8: [u8; 64],
    /// Exact `64`-element integer sum `sum_{j=0..63} q_x[j]` at scale `2^exp_x`.
    pub sum_q_x: i64,
    /// Sum of `b2_s8[0..64]`.
    pub sum_b2_s8: i32,
    /// Sum of `b1_u8[0..64]`.
    pub sum_b1_u8: i32,
    /// Sum of `b0_u8[0..64]`.
    pub sum_b0_u8: i32,
    /// Per-`16`-element subblock sums of `q_x` (`g = 0..4`).
    pub sum_sub16_q_x: [i64; 4],
    /// Per-`16`-element subblock sums of `b2_s8` (`g = 0..4`).
    pub sum_sub16_b2: [i32; 4],
    /// Per-`16`-element subblock sums of `b1_u8` (`g = 0..4`).
    pub sum_sub16_b1: [i32; 4],
    /// Per-`16`-element subblock sums of `b0_u8` (`g = 0..4`).
    pub sum_sub16_b0: [i32; 4],
    /// Base-2 exponent of the lowest active limb (`q_x * 2^exp_x`).
    pub exp_x: i32,
    /// Active byte limbs (`0 = zero block`, `1 = i8`, `2 = BFP16 / BFP24 with b0==0`, `3 = BFP24`).
    pub num_limbs: u8,
}

impl Default for CpuSlicedActBlock64 {
    /// Construct an all-zero `CpuSlicedActBlock64` (`num_limbs == 0`).
    ///
    /// Used by: `cpu_slice_act_elems_block64`.
    /// Calls: None (constant struct literal).
    #[inline]
    fn default() -> Self {
        Self {
            b2_s8: [0; 64],
            b1_u8: [0; 64],
            b0_u8: [0; 64],
            eo128_b2_s8: [0; 64],
            eo128_b1_u8: [0; 64],
            eo128_b0_u8: [0; 64],
            sum_q_x: 0,
            sum_b2_s8: 0,
            sum_b1_u8: 0,
            sum_b0_u8: 0,
            sum_sub16_q_x: [0; 4],
            sum_sub16_b2: [0; 4],
            sum_sub16_b1: [0; 4],
            sum_sub16_b0: [0; 4],
            exp_x: 0,
            num_limbs: 0,
        }
    }
}

/// Permute chronological `64`-byte signed limb `src` into `eo128` `[even16_0, odd16_0, even16_1, odd16_1]` order.
///
/// Used by: `cpu_slice_act_elems_block64`.
/// Calls: None (pure byte lane permutation).
#[inline]
fn populate_eo128_from_chrono_s8(src: &[i8; 64], dst: &mut [i8; 64]) {
    for half32 in 0..2usize {
        let base = half32 * 32;
        for i in 0..16usize {
            dst[base + i] = src[base + 2 * i];
            dst[base + 16 + i] = src[base + 2 * i + 1];
        }
    }
}

/// Permute chronological `64`-byte unsigned limb `src` into `eo128` `[even16_0, odd16_0, even16_1, odd16_1]` order.
///
/// Used by: `cpu_slice_act_elems_block64`.
/// Calls: None (pure byte lane permutation).
#[inline]
fn populate_eo128_from_chrono_u8(src: &[u8; 64], dst: &mut [u8; 64]) {
    for half32 in 0..2usize {
        let base = half32 * 32;
        for i in 0..16usize {
            dst[base + i] = src[base + 2 * i];
            dst[base + 16 + i] = src[base + 2 * i + 1];
        }
    }
}

/// Slice a `64`-element unpacked integer activation block `elems` into Policy (A) barrel-shifted
/// `CpuSlicedActBlock64` record(s) (`1` record in normal `Compact` execution; additional non-overlapping
/// exact residual records only when `strict_multi_window == true` and elements span `> m_bits` octaves).
///
/// Used by: `crate::backends::cpu::swizzled_tile_cpu`, `cpu_any_float_gemm_f32`,
/// `cpu_any_int_fp4_gemm_f32`, and `cpu_any_dual_int4_gemm_f32`.
/// Calls: `CpuSlicedActBlock64::default`, `populate_eo128_from_chrono_s8`, and
/// `populate_eo128_from_chrono_u8`.
pub fn cpu_slice_act_elems_block64(
    elems: &[UnpackedIntElem; 64],
    prec: CpuPolicyAPrecision,
    strict_multi_window: bool,
    out_slices: &mut Vec<CpuSlicedActBlock64>,
) {
    out_slices.clear();
    if prec == CpuPolicyAPrecision::W8A8I8StickyI64 && !strict_multi_window {
        let mut blk = CpuSlicedActBlock64::default();
        let mut any_nz = false;
        let mut min_exp = 0i32;
        for e in elems {
            if e.sig != 0 && e.exp2 < min_exp {
                min_exp = e.exp2;
            }
        }
        blk.exp_x = min_exp;
        for j in 0..64 {
            let e = elems[j];
            if e.sig == 0 {
                continue;
            }
            let sh = (e.exp2 - min_exp).clamp(0, 7) as u32;
            let mag = ((e.sig << sh) as i32).min(127);
            let q = if e.sign != 0 { -mag } else { mag };
            if q != 0 {
                any_nz = true;
            }
            let qi8 = q as i8;
            blk.b2_s8[j] = qi8;
            blk.sum_q_x += q as i64;
            blk.sum_b2_s8 += q;
            blk.sum_sub16_q_x[j >> 4] += q as i64;
            blk.sum_sub16_b2[j >> 4] += q;
        }
        if any_nz {
            blk.num_limbs = 1;
            populate_eo128_from_chrono_s8(&blk.b2_s8, &mut blk.eo128_b2_s8);
            out_slices.push(blk);
        }
        return;
    }

    let (m_bits, max_mag): (i32, i32) = match prec {
        CpuPolicyAPrecision::W8A8I8StickyI64 => (6, 127),
        CpuPolicyAPrecision::Bfp16StickyI64 => (14, 32_767),
        CpuPolicyAPrecision::Bfp24StickyI64 | CpuPolicyAPrecision::Bfp24StickyU128 => {
            (22, 8_388_607)
        }
    };

    let mut rem = *elems;
    loop {
        let mut has_any = false;
        let mut max_top = i32::MIN;
        for j in 0..64 {
            let e = rem[j];
            if e.sig == 0 || e.nonfin != 0 {
                continue;
            }
            has_any = true;
            let msb = (63 - e.sig.leading_zeros()) as i32;
            let top = e.exp2 + msb;
            // Check all-ones mantissa RNE bump when rounding in single-pass mode.
            let bump = if !strict_multi_window && msb > m_bits {
                let s0 = (msb - m_bits) as u32;
                let qf = e.sig >> s0;
                let r = e.sig & ((1u64 << s0) - 1);
                let half = 1u64 << (s0 - 1);
                let q0 = qf + u64::from(r > half || (r == half && (qf & 1) != 0));
                i32::from(q0 >= (2u64 << (m_bits as u32)))
            } else {
                0
            };
            if top + bump > max_top {
                max_top = top + bump;
            }
        }
        if !has_any {
            break;
        }

        let exp_x_raw = max_top - m_bits;
        let mut q_arr = [0i32; 64];
        let mut any_q = false;

        for j in 0..64 {
            let e = rem[j];
            if e.sig == 0 || e.nonfin != 0 {
                continue;
            }
            let sh = e.exp2 - exp_x_raw;
            if strict_multi_window {
                // Exact bit-peeling window: extract top bits >= `exp_x_raw` with zero rounding error.
                if sh >= 0 {
                    let mag = if sh >= 24 { 0 } else { (e.sig << (sh as u32)) as i32 };
                    q_arr[j] = if e.sign != 0 { -mag } else { mag };
                    rem[j].sig = 0;
                } else {
                    let rsh = (-sh) as u32;
                    if rsh < 64 {
                        let top_mag = (e.sig >> rsh) as i32;
                        q_arr[j] = if e.sign != 0 { -top_mag } else { top_mag };
                        rem[j].sig &= (1u64 << rsh) - 1;
                    }
                    // If `rsh >= 64`, `rem[j]` stays untouched for the next window!
                }
            } else {
                // Single barrel-shift + ties-to-even RNE matching GPU `barrel_slice_sig26_rne_int`.
                let mag_i32 = if sh >= 0 {
                    if sh >= 24 {
                        max_mag
                    } else {
                        ((e.sig << (sh as u32)).min(max_mag as u64)) as i32
                    }
                } else {
                    let rsh = (-sh) as u32;
                    if rsh >= 64 {
                        0
                    } else {
                        let qf = e.sig >> rsh;
                        let r = e.sig & ((1u64 << rsh) - 1);
                        let half = 1u64 << (rsh - 1);
                        let qr = qf + u64::from(r > half || (r == half && (qf & 1) != 0));
                        qr.min(max_mag as u64) as i32
                    }
                };
                q_arr[j] = if e.sign != 0 { -mag_i32 } else { mag_i32 };
                rem[j].sig = 0;
            }
            if q_arr[j] != 0 {
                any_q = true;
            }
        }

        if any_q {
            let mut blk = CpuSlicedActBlock64::default();
            if m_bits == 6 {
                blk.exp_x = exp_x_raw;
                blk.num_limbs = 1;
                for j in 0..64 {
                    let q = q_arr[j].clamp(-127, 127);
                    blk.b2_s8[j] = q as i8;
                    blk.sum_q_x += q as i64;
                    blk.sum_b2_s8 += q;
                    blk.sum_sub16_q_x[j >> 4] += q as i64;
                    blk.sum_sub16_b2[j >> 4] += q;
                }
                populate_eo128_from_chrono_s8(&blk.b2_s8, &mut blk.eo128_b2_s8);
            } else if m_bits == 14 {
                blk.exp_x = exp_x_raw;
                blk.num_limbs = 2;
                for j in 0..64 {
                    let q = q_arr[j];
                    let b2 = (q >> 8) as i8;
                    let b1 = (q & 0xFF) as u8;
                    blk.b2_s8[j] = b2;
                    blk.b1_u8[j] = b1;
                    blk.sum_q_x += q as i64;
                    blk.sum_b2_s8 += b2 as i32;
                    blk.sum_b1_u8 += b1 as i32;
                    blk.sum_sub16_q_x[j >> 4] += q as i64;
                    blk.sum_sub16_b2[j >> 4] += b2 as i32;
                    blk.sum_sub16_b1[j >> 4] += b1 as i32;
                }
                populate_eo128_from_chrono_s8(&blk.b2_s8, &mut blk.eo128_b2_s8);
                populate_eo128_from_chrono_u8(&blk.b1_u8, &mut blk.eo128_b1_u8);
            } else {
                // `3`-limb `BFP24` with Policy (A) dynamic `b0 == 0` limb skip!
                let mut any_b0 = false;
                for j in 0..64 {
                    if (q_arr[j] & 0xFF) != 0 {
                        any_b0 = true;
                        break;
                    }
                }
                if !any_b0 {
                    // Dynamically skip the 3rd limb by shifting `q >>= 8` and `exp_x += 8` (`2` limbs!).
                    blk.exp_x = exp_x_raw + 8;
                    blk.num_limbs = 2;
                    for j in 0..64 {
                        let q16 = q_arr[j] >> 8;
                        let b2 = (q16 >> 8) as i8;
                        let b1 = (q16 & 0xFF) as u8;
                        blk.b2_s8[j] = b2;
                        blk.b1_u8[j] = b1;
                        blk.sum_q_x += q16 as i64;
                        blk.sum_b2_s8 += b2 as i32;
                        blk.sum_b1_u8 += b1 as i32;
                        blk.sum_sub16_q_x[j >> 4] += q16 as i64;
                        blk.sum_sub16_b2[j >> 4] += b2 as i32;
                        blk.sum_sub16_b1[j >> 4] += b1 as i32;
                    }
                    populate_eo128_from_chrono_s8(&blk.b2_s8, &mut blk.eo128_b2_s8);
                    populate_eo128_from_chrono_u8(&blk.b1_u8, &mut blk.eo128_b1_u8);
                } else {
                    blk.exp_x = exp_x_raw;
                    blk.num_limbs = 3;
                    for j in 0..64 {
                        let q = q_arr[j];
                        let b2 = (q >> 16) as i8;
                        let b1 = ((q >> 8) & 0xFF) as u8;
                        let b0 = (q & 0xFF) as u8;
                        blk.b2_s8[j] = b2;
                        blk.b1_u8[j] = b1;
                        blk.b0_u8[j] = b0;
                        blk.sum_q_x += q as i64;
                        blk.sum_b2_s8 += b2 as i32;
                        blk.sum_b1_u8 += b1 as i32;
                        blk.sum_b0_u8 += b0 as i32;
                        blk.sum_sub16_q_x[j >> 4] += q as i64;
                        blk.sum_sub16_b2[j >> 4] += b2 as i32;
                        blk.sum_sub16_b1[j >> 4] += b1 as i32;
                        blk.sum_sub16_b0[j >> 4] += b0 as i32;
                    }
                    populate_eo128_from_chrono_s8(&blk.b2_s8, &mut blk.eo128_b2_s8);
                    populate_eo128_from_chrono_u8(&blk.b1_u8, &mut blk.eo128_b1_u8);
                    populate_eo128_from_chrono_u8(&blk.b0_u8, &mut blk.eo128_b0_u8);
                }
            }
            out_slices.push(blk);
        }

        if !strict_multi_window {
            break;
        }
    }
}

/// Decode floating-point element `idx` from packed little-endian `bytes` according to `BITLOCK_DTYPE_*` into `FP32`.
///
/// Used by: `decode_float_elem_f64`, `decode_scale_f32`, `cpu_h64_act_transform_f32`,
/// `cpu_any_float_gemm_f32`, `cpu_any_int_fp4_gemm_f32`, `cpu_csr_patch_gemm_f32`,
/// `cpu_epilogue_apply_f32`, `crate::runtime::linear_executor`, and `crate::runtime::moe_executor`.
/// Calls: `bf16_to_f32`, `f16_bits_to_f32`, `read_u16_le`, `read_f32_le`, `unpack_elem_to_int`, and
/// `rne_u64_exp2_to_ieee_bits`.
#[inline]
pub fn decode_float_elem_f32(bytes: &[u8], idx: usize, dtype: u8) -> f32 {
    match dtype {
        BITLOCK_DTYPE_AUTO | BITLOCK_DTYPE_F8_E4M3 => {
            LUT_F8E4M3_F32[bytes.get(idx).copied().unwrap_or(0) as usize]
        }
        BITLOCK_DTYPE_F8_E5M2 => LUT_F8E5M2_F32[bytes.get(idx).copied().unwrap_or(0) as usize],
        BITLOCK_DTYPE_BF16 => bf16_to_f32(read_u16_le(bytes, idx)),
        BITLOCK_DTYPE_F16 => f16_bits_to_f32(read_u16_le(bytes, idx)),
        BITLOCK_DTYPE_F32 => read_f32_le(bytes, idx),
        BITLOCK_DTYPE_F64 => {
            let u = unpack_elem_to_int(bytes, idx, BITLOCK_DTYPE_F64);
            if u.nonfin == 2 {
                f32::from_bits(0x7FC0_0000)
            } else if u.nonfin == 1 {
                f32::from_bits((u.sign << 31) | 0x7F80_0000)
            } else {
                f32::from_bits(rne_u64_exp2_to_ieee_bits(
                    u.sign << 31,
                    u.sig,
                    u.exp2,
                    8,
                    23,
                    127,
                    254,
                ))
            }
        }
        BITLOCK_DTYPE_UE4M3 => LUT_UE4M3_F32[bytes.get(idx).copied().unwrap_or(0) as usize],
        BITLOCK_DTYPE_E8M0 => LUT_E8M0_F32[bytes.get(idx).copied().unwrap_or(0) as usize],
        _ => read_f32_le(bytes, idx),
    }
}

/// Decode floating-point element `idx` from `bytes` into an exact IEEE-754 `FP64` value (`0` mantissa truncation).
///
/// Used by: `cpu_h64_act_transform_f64`, `cpu_any_float_gemm_f64`, `cpu_epilogue_apply_f64`,
/// `cpu_embed_gather_exact`, `crate::backends::cpu::rational_oracle`,
/// `crate::backends::cpu::swizzled_tile_cpu`, and `crate::runtime`.
/// Calls: `read_f64_le` and `decode_float_elem_f32`.
#[inline]
pub fn decode_float_elem_f64(bytes: &[u8], idx: usize, dtype: u8) -> f64 {
    match dtype {
        BITLOCK_DTYPE_F64 => read_f64_le(bytes, idx),
        _ => decode_float_elem_f32(bytes, idx, dtype) as f64,
    }
}

/// Decode integer or 4-bit micro-format element `idx` (`INT8`, `U8`, `INT4`, `NVFP4`, `U4`, `NF4`, `I32`) into `FP32`.
///
/// Used by: `cpu_any_int_fp4_gemm_f32`, `cpu_embed_gather_exact`,
/// `crate::backends::cpu::rational_oracle`, and `crate::runtime`.
/// Calls: `rne_i64_exp2_to_f32_bits_int`, `sign_extend_i4`, and `read_u32_le`.
#[inline]
pub fn decode_int_fp4_elem_f32(bytes: &[u8], idx: usize, dtype: u8) -> f32 {
    match dtype {
        BITLOCK_DTYPE_I8 => {
            let v = bytes.get(idx).copied().unwrap_or(0) as i8 as i64;
            f32::from_bits(rne_i64_exp2_to_f32_bits_int(v, 0))
        }
        BITLOCK_DTYPE_U8 => {
            let v = bytes.get(idx).copied().unwrap_or(0) as i64;
            f32::from_bits(rne_i64_exp2_to_f32_bits_int(v, 0))
        }
        BITLOCK_DTYPE_I4_PACKED => {
            let b = bytes.get(idx >> 1).copied().unwrap_or(0);
            let nib = (b >> ((idx & 1) * 4)) & 0xF;
            f32::from_bits(rne_i64_exp2_to_f32_bits_int(sign_extend_i4(nib) as i64, 0))
        }
        BITLOCK_DTYPE_NVFP4 => {
            let b = bytes.get(idx >> 1).copied().unwrap_or(0);
            let nib = ((b >> ((idx & 1) * 4)) & 0xF) as usize;
            LUT_E2M1_F32[nib]
        }
        BITLOCK_DTYPE_U4_PACKED => {
            let b = bytes.get(idx >> 1).copied().unwrap_or(0);
            let nib = (b >> ((idx & 1) * 4)) & 0xF;
            f32::from_bits(rne_i64_exp2_to_f32_bits_int(nib as i64, 0))
        }
        BITLOCK_DTYPE_NF4 => {
            let b = bytes.get(idx >> 1).copied().unwrap_or(0);
            let nib = ((b >> ((idx & 1) * 4)) & 0xF) as usize;
            LUT_NF4_QLORA_F32[nib]
        }
        BITLOCK_DTYPE_I32 => {
            let v = (read_u32_le(bytes, idx) as i32) as i64;
            f32::from_bits(rne_i64_exp2_to_f32_bits_int(v, 0))
        }
        _ => 0.0,
    }
}

/// Decode companion scale element `idx` from `bytes` according to `sdtype` into `FP32`.
///
/// Used by: `decode_scale_f64`, `cpu_any_float_gemm_f32`, `cpu_any_int_fp4_gemm_f32`,
/// `cpu_any_t1_sparse_int4_gemm_f32`, and `crate::runtime::model_handle`.
/// Calls: `read_f32_le`, `read_u16_le`, `bf16_to_f32`, `f16_bits_to_f32`, and `decode_float_elem_f32`.
#[inline]
pub fn decode_scale_f32(bytes: &[u8], idx: usize, sdtype: u8) -> f32 {
    match sdtype {
        BITLOCK_DTYPE_F32 => read_f32_le(bytes, idx),
        BITLOCK_DTYPE_BF16 => bf16_to_f32(read_u16_le(bytes, idx)),
        BITLOCK_DTYPE_F16 => f16_bits_to_f32(read_u16_le(bytes, idx)),
        BITLOCK_DTYPE_UE4M3 => LUT_UE4M3_F32[bytes.get(idx).copied().unwrap_or(0) as usize],
        BITLOCK_DTYPE_E8M0 => LUT_E8M0_F32[bytes.get(idx).copied().unwrap_or(0) as usize],
        BITLOCK_DTYPE_F8_E5M2 => LUT_F8E5M2_F32[bytes.get(idx).copied().unwrap_or(0) as usize],
        BITLOCK_DTYPE_AUTO | BITLOCK_DTYPE_F8_E4M3 => {
            LUT_F8E4M3_F32[bytes.get(idx).copied().unwrap_or(0) as usize]
        }
        BITLOCK_DTYPE_F64 => decode_float_elem_f32(bytes, idx, BITLOCK_DTYPE_F64),
        _ => read_f32_le(bytes, idx),
    }
}

/// Decode companion scale element `idx` from `bytes` into exact IEEE-754 `FP64` (`0` truncation on `F64`).
///
/// Used by: `cpu_any_float_gemm_f64`, `crate::backends::cpu::rational_oracle`, and `crate::runtime`.
/// Calls: `read_f64_le` and `decode_scale_f32`.
#[inline]
pub fn decode_scale_f64(bytes: &[u8], idx: usize, sdtype: u8) -> f64 {
    if sdtype == BITLOCK_DTYPE_F64 {
        read_f64_le(bytes, idx)
    } else {
        decode_scale_f32(bytes, idx, sdtype) as f64
    }
}

/// Extract an adjacent pair of 4-bit nibbles `(n0, n1)` at even nibble offset `even_nib_off` (`0, 2, ..., 14`).
///
/// Used by: `cpu_any_t1_sparse_int4_gemm_f32` and `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: None (pure bit shifts).
#[inline]
pub(super) fn decode_3mode_quad_nibble_pair(w0: u32, w1: u32, even_nib_off: u32) -> (u8, u8) {
    let word = if even_nib_off < 8 { w0 } else { w1 };
    let shift = (even_nib_off & 6) * 4;
    let byte = ((word >> shift) & 0xFF) as u8;
    (byte & 0xF, byte >> 4)
}

/// Determine whether column `k_idx` carries a negative Rademacher sign (`-1`) from `sign_mask` or `sign_seed_u64`.
///
/// Used by: `cpu_h64_act_transform_f32`, `cpu_h64_act_transform_f64`, `cpu_embed_gather_exact`,
/// `crate::backends::cpu::swizzled_tile_cpu`, and `crate::codec::orthogonal_transforms`.
/// Calls: `block64_rademacher_signs`.
#[inline]
pub(crate) fn cpu_sign_flip(sign_mask: Option<&[u8]>, sign_seed_u64: u64, k_idx: usize) -> bool {
    if let Some(mask) = sign_mask {
        let byte_idx = k_idx >> 3;
        if byte_idx < mask.len() {
            return ((mask[byte_idx] >> (k_idx & 7)) & 1) != 0;
        }
    }
    if sign_seed_u64 != 0 {
        let blk = (k_idx >> 6) as u64;
        let sb = block64_rademacher_signs(sign_seed_u64, blk);
        return ((sb >> (k_idx & 63)) & 1) != 0;
    }
    false
}

/// Check whether 16-element reduction block `blk_idx` belongs to `active_tier`.
///
/// Used by: `cpu_any_float_gemm_f32`, `cpu_any_float_gemm_f64`, `cpu_any_int_fp4_gemm_f32`,
/// `cpu_any_dual_int4_gemm_f32`, and `cpu_any_t1_sparse_int4_gemm_f32`.
/// Calls: None (optional slice equality check).
#[inline]
fn cpu_block_matches_tier(
    block_tiers: Option<&[u8]>,
    active_tier: Option<u8>,
    blk_idx: usize,
) -> bool {
    match (block_tiers, active_tier) {
        (Some(t), Some(target)) => t[blk_idx] == target,
        _ => true,
    }
}

// ============================================================================
// Stage 3: Pure-Integer Online Activation & Embedding Transforms (0 Float H_64)
// ============================================================================

/// Execute the unscaled integer 16-point transpose-inverse Kronecker transform `4 * K_16^T = C_4^T x C_4^T`
/// in-place on `[i32; 16]`, satisfying `kronecker16_c4xc4_inverse_i32_unscaled(kronecker16_c4xc4_i32_unscaled(v)) == 16 * v`.
///
/// Used by: `transform_block16_int_k16_u128` and `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: None (pure `i32` wrapping addition/subtraction butterflies).
#[inline]
pub fn kronecker16_c4xc4_inverse_i32_unscaled(buf: &mut [i32; 16]) {
    let c4t = |v: [i32; 4]| -> [i32; 4] {
        [
            v[0].wrapping_sub(v[1]).wrapping_add(v[2]).wrapping_add(v[3]),
            v[0].wrapping_add(v[1]).wrapping_sub(v[2]).wrapping_add(v[3]),
            v[0].wrapping_add(v[1]).wrapping_add(v[2]).wrapping_sub(v[3]),
            v[1].wrapping_add(v[2]).wrapping_add(v[3]).wrapping_sub(v[0]),
        ]
    };
    let mut tmp = [0i32; 16];
    for c in 0..4 {
        let out = c4t([buf[c], buf[4 + c], buf[8 + c], buf[12 + c]]);
        for r in 0..4 {
            tmp[r * 4 + c] = out[r];
        }
    }
    for r in 0..4 {
        let out = c4t([tmp[r * 4], tmp[r * 4 + 1], tmp[r * 4 + 2], tmp[r * 4 + 3]]);
        for c in 0..4 {
            buf[r * 4 + c] = out[c];
        }
    }
}

/// Apply pure-integer multi-window `fwht64_i32_unscaled` (`exp2 -= 3`) to a `64`-element block of
/// `UnpackedIntElem` after applying 64-bit Rademacher `sign_bits` (`0` floating-point instructions).
///
/// Mathematical exactness: Peels exact `<= 23`-bit integer windows (`|z_j| < 2^23`, so after 6 butterfly
/// stages `|y_i| <= 64 * (2^23 - 1) < 2^29 < i32::MAX`), executes `fwht64_i32_unscaled` in `i32`, and
/// accumulates exact windows into `StickySuperAccU128` (`126`-bit dynamic significand + sticky LSB).
///
/// Used by: `transform_block64_int_h64`, `cpu_h64_act_transform_f32`, `cpu_h64_act_transform_f64`, and
/// `cpu_embed_gather_exact`.
/// Calls: `StickySuperAccU128::zero`, `fwht64_i32_unscaled`, `StickySuperAccU128::from_i64`, and
/// `StickySuperAccU128::merge`.
pub(crate) fn transform_block64_int_h64_u128(
    elems: &[UnpackedIntElem; 64],
    sign_bits: u64,
) -> ([StickySuperAccU128; 64], bool) {
    let mut rem = *elems;
    for j in 0..64 {
        if rem[j].nonfin != 0 {
            return ([StickySuperAccU128::zero(); 64], true);
        }
        if ((sign_bits >> j) & 1) != 0 && rem[j].sig != 0 {
            rem[j].sign ^= 1;
        }
    }

    let mut accs = [StickySuperAccU128::zero(); 64];
    loop {
        let mut max_top = i32::MIN;
        let mut has_any = false;
        for j in 0..64 {
            if rem[j].sig != 0 {
                has_any = true;
                let top = rem[j].exp2 + (63 - rem[j].sig.leading_zeros()) as i32;
                if top > max_top {
                    max_top = top;
                }
            }
        }
        if !has_any {
            break;
        }

        let win_exp = max_top - 22;
        let mut zi = [0i32; 64];
        for j in 0..64 {
            let e = rem[j];
            if e.sig == 0 {
                continue;
            }
            let sh = e.exp2 - win_exp;
            if sh >= 0 {
                let mag = (e.sig << (sh as u32)) as i32;
                zi[j] = if e.sign != 0 { -mag } else { mag };
                rem[j].sig = 0;
            } else {
                let rsh = (-sh) as u32;
                if rsh < 64 {
                    let mag = (e.sig >> rsh) as i32;
                    zi[j] = if e.sign != 0 { -mag } else { mag };
                    rem[j].sig &= (1u64 << rsh) - 1;
                }
            }
        }
        fwht64_i32_unscaled(&mut zi);
        let out_exp = win_exp - 3;
        for j in 0..64 {
            if zi[j] != 0 {
                accs[j] = accs[j].merge(StickySuperAccU128::from_i64(zi[j] as i64, out_exp));
            }
        }
    }
    (accs, false)
}

/// Convert a `64`-element block of `UnpackedIntElem` through pure-integer `fwht64_i32_unscaled` back into
/// `UnpackedIntElem` records (`<= 53`-bit rounded significands) for downstream `BFP16`/`BFP24` slicing.
///
/// Used by: `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: `transform_block64_int_h64_u128`, `UnpackedIntElem::default`, and
/// `StickySuperAccU128::to_sticky_i64`.
pub(crate) fn transform_block64_int_h64(
    elems: &[UnpackedIntElem; 64],
    sign_bits: u64,
) -> [UnpackedIntElem; 64] {
    let (accs, has_nonfin) = transform_block64_int_h64_u128(elems, sign_bits);
    let mut out = [UnpackedIntElem::default(); 64];
    if has_nonfin {
        for j in 0..64 {
            out[j].nonfin = 2;
        }
        return out;
    }
    for j in 0..64 {
        let s = accs[j].to_sticky_i64();
        if s.acc != 0 {
            out[j] = UnpackedIntElem {
                sign: u32::from(s.acc < 0),
                sig: s.acc.unsigned_abs(),
                exp2: s.exp2,
                nonfin: 0,
            };
        }
    }
    out
}

/// Apply pure-integer multi-window `16`-point Kronecker `K_16` (`inverse == false`) or `K_16^T`
/// (`inverse == true`) with `exp2 -= 2` (`1/4 = 2^-2`) and `0` floating-point butterfly ops.
///
/// Used by: `transform_block16_int_k16`, `cpu_h64_act_transform_f32`, `cpu_h64_act_transform_f64`, and
/// `cpu_embed_gather_exact`.
/// Calls: `StickySuperAccU128::zero`, `kronecker16_c4xc4_inverse_i32_unscaled`,
/// `kronecker16_c4xc4_i32_unscaled`, `StickySuperAccU128::from_i64`, and `StickySuperAccU128::merge`.
pub(crate) fn transform_block16_int_k16_u128(
    elems: &[UnpackedIntElem; 16],
    sign_bits_16: u16,
    inverse: bool,
) -> ([StickySuperAccU128; 16], bool) {
    let mut rem = *elems;
    for j in 0..16 {
        if rem[j].nonfin != 0 {
            return ([StickySuperAccU128::zero(); 16], true);
        }
        if !inverse && ((sign_bits_16 >> j) & 1) != 0 && rem[j].sig != 0 {
            rem[j].sign ^= 1;
        }
    }

    let mut accs = [StickySuperAccU128::zero(); 16];
    loop {
        let mut max_top = i32::MIN;
        let mut has_any = false;
        for j in 0..16 {
            if rem[j].sig != 0 {
                has_any = true;
                let top = rem[j].exp2 + (63 - rem[j].sig.leading_zeros()) as i32;
                if top > max_top {
                    max_top = top;
                }
            }
        }
        if !has_any {
            break;
        }

        let win_exp = max_top - 24;
        let mut zi = [0i32; 16];
        for j in 0..16 {
            let e = rem[j];
            if e.sig == 0 {
                continue;
            }
            let sh = e.exp2 - win_exp;
            if sh >= 0 {
                let mag = (e.sig << (sh as u32)) as i32;
                zi[j] = if e.sign != 0 { -mag } else { mag };
                rem[j].sig = 0;
            } else {
                let rsh = (-sh) as u32;
                if rsh < 64 {
                    let mag = (e.sig >> rsh) as i32;
                    zi[j] = if e.sign != 0 { -mag } else { mag };
                    rem[j].sig &= (1u64 << rsh) - 1;
                }
            }
        }
        if inverse {
            kronecker16_c4xc4_inverse_i32_unscaled(&mut zi);
        } else {
            kronecker16_c4xc4_i32_unscaled(&mut zi);
        }
        let out_exp = win_exp - 2;
        for j in 0..16 {
            let mut v = zi[j];
            if inverse && ((sign_bits_16 >> j) & 1) != 0 {
                v = -v;
            }
            if v != 0 {
                accs[j] = accs[j].merge(StickySuperAccU128::from_i64(v as i64, out_exp));
            }
        }
    }
    (accs, false)
}

/// Convert a `16`-element block through pure-integer `K_16` / `K_16^T` back into `UnpackedIntElem` records.
///
/// Used by: `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: `transform_block16_int_k16_u128`, `UnpackedIntElem::default`, and
/// `StickySuperAccU128::to_sticky_i64`.
pub(crate) fn transform_block16_int_k16(
    elems: &[UnpackedIntElem; 16],
    sign_bits_16: u16,
    inverse: bool,
) -> [UnpackedIntElem; 16] {
    let (accs, has_nonfin) = transform_block16_int_k16_u128(elems, sign_bits_16, inverse);
    let mut out = [UnpackedIntElem::default(); 16];
    if has_nonfin {
        for j in 0..16 {
            out[j].nonfin = 2;
        }
        return out;
    }
    for j in 0..16 {
        let s = accs[j].to_sticky_i64();
        if s.acc != 0 {
            out[j] = UnpackedIntElem {
                sign: u32::from(s.acc < 0),
                sig: s.acc.unsigned_abs(),
                exp2: s.exp2,
                nonfin: 0,
            };
        }
    }
    out
}

/// Apply the online orthogonal activation preconditioning transform (`0 = identity`, `2 = K_16`,
/// otherwise `H_64`) using pure-integer `fwht64_i32_unscaled` / `kronecker16_c4xc4_i32_unscaled`
/// butterflies (`exp2 -= 3` / `exp2 -= 2`, `0` float butterfly ops) and single-step integer RNE to `FP32`.
///
/// Used by: `crate::runtime::linear_executor` and `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `decode_float_elem_f32`, `unpack_elem_to_int`, `cpu_sign_flip`,
/// `transform_block16_int_k16_u128`, `transform_block64_int_h64_u128`, and
/// `StickySuperAccU128::to_f32_bits`.
pub fn cpu_h64_act_transform_f32(
    x_bytes: &[u8],
    sign_mask: Option<&[u8]>,
    sign_seed_u64: u64,
    n_tokens: usize,
    k_in: usize,
    k_out_stride: usize,
    act_dtype: u8,
    transform_kind: u8,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_tokens * k_out_stride];
    out.par_chunks_mut(k_out_stride)
        .enumerate()
        .for_each(|(tok, out_row)| {
            let x_base = tok * k_in;
            if transform_kind == 0 {
                let copy_k = k_in.min(k_out_stride);
                for k in 0..copy_k {
                    out_row[k] = decode_float_elem_f32(x_bytes, x_base + k, act_dtype);
                }
                return;
            }
            if transform_kind == 2 {
                let num_b16 = k_in.div_ceil(16);
                for b in 0..num_b16 {
                    let mut elems = [UnpackedIntElem::default(); 16];
                    let mut sbits = 0u16;
                    for j in 0..16 {
                        let kg = b * 16 + j;
                        if kg < k_in {
                            elems[j] = unpack_elem_to_int(x_bytes, x_base + kg, act_dtype);
                            if cpu_sign_flip(sign_mask, sign_seed_u64, kg) {
                                sbits |= 1u16 << j;
                            }
                        }
                    }
                    let (accs, nonfin) = transform_block16_int_k16_u128(&elems, sbits, false);
                    for j in 0..16 {
                        let kg = b * 16 + j;
                        if kg < k_out_stride {
                            out_row[kg] = if nonfin {
                                f32::from_bits(0x7FC0_0000)
                            } else {
                                f32::from_bits(accs[j].to_f32_bits())
                            };
                        }
                    }
                }
                return;
            }
            let num_b64 = k_in.div_ceil(64);
            for b in 0..num_b64 {
                let mut elems = [UnpackedIntElem::default(); 64];
                let mut sbits = 0u64;
                for j in 0..64 {
                    let kg = b * 64 + j;
                    if kg < k_in {
                        elems[j] = unpack_elem_to_int(x_bytes, x_base + kg, act_dtype);
                        if cpu_sign_flip(sign_mask, sign_seed_u64, kg) {
                            sbits |= 1u64 << j;
                        }
                    }
                }
                let (accs, nonfin) = transform_block64_int_h64_u128(&elems, sbits);
                for j in 0..64 {
                    let kg = b * 64 + j;
                    if kg < k_out_stride {
                        out_row[kg] = if nonfin {
                            f32::from_bits(0x7FC0_0000)
                        } else {
                            f32::from_bits(accs[j].to_f32_bits())
                        };
                    }
                }
            }
        });
    out
}

/// Apply the online orthogonal activation preconditioning transform (`0 = identity`, `2 = K_16`,
/// otherwise `H_64`) using pure-integer `fwht64_i32_unscaled` / `kronecker16_c4xc4_i32_unscaled`
/// butterflies (`0` float butterfly ops) and single-step integer RNE to `FP64`.
///
/// Used by: `crate::runtime::linear_executor`, `crate::runtime::moe_executor`, and
/// `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `decode_float_elem_f64`, `unpack_elem_to_int`, `cpu_sign_flip`,
/// `transform_block16_int_k16_u128`, `transform_block64_int_h64_u128`, and
/// `StickySuperAccU128::to_f64_bits`.
pub fn cpu_h64_act_transform_f64(
    x_bytes: &[u8],
    sign_mask: Option<&[u8]>,
    sign_seed_u64: u64,
    n_tokens: usize,
    k_in: usize,
    k_out_stride: usize,
    act_dtype: u8,
    transform_kind: u8,
) -> Vec<f64> {
    let mut out = vec![0.0f64; n_tokens * k_out_stride];
    out.par_chunks_mut(k_out_stride)
        .enumerate()
        .for_each(|(tok, out_row)| {
            let x_base = tok * k_in;
            if transform_kind == 0 {
                let copy_k = k_in.min(k_out_stride);
                for k in 0..copy_k {
                    out_row[k] = decode_float_elem_f64(x_bytes, x_base + k, act_dtype);
                }
                return;
            }
            if transform_kind == 2 {
                let num_b16 = k_in.div_ceil(16);
                for b in 0..num_b16 {
                    let mut elems = [UnpackedIntElem::default(); 16];
                    let mut sbits = 0u16;
                    for j in 0..16 {
                        let kg = b * 16 + j;
                        if kg < k_in {
                            elems[j] = unpack_elem_to_int(x_bytes, x_base + kg, act_dtype);
                            if cpu_sign_flip(sign_mask, sign_seed_u64, kg) {
                                sbits |= 1u16 << j;
                            }
                        }
                    }
                    let (accs, nonfin) = transform_block16_int_k16_u128(&elems, sbits, false);
                    for j in 0..16 {
                        let kg = b * 16 + j;
                        if kg < k_out_stride {
                            out_row[kg] = if nonfin {
                                f64::from_bits(0x7FF8_0000_0000_0000)
                            } else {
                                f64::from_bits(accs[j].to_f64_bits())
                            };
                        }
                    }
                }
                return;
            }
            let num_b64 = k_in.div_ceil(64);
            for b in 0..num_b64 {
                let mut elems = [UnpackedIntElem::default(); 64];
                let mut sbits = 0u64;
                for j in 0..64 {
                    let kg = b * 64 + j;
                    if kg < k_in {
                        elems[j] = unpack_elem_to_int(x_bytes, x_base + kg, act_dtype);
                        if cpu_sign_flip(sign_mask, sign_seed_u64, kg) {
                            sbits |= 1u64 << j;
                        }
                    }
                }
                let (accs, nonfin) = transform_block64_int_h64_u128(&elems, sbits);
                for j in 0..64 {
                    let kg = b * 64 + j;
                    if kg < k_out_stride {
                        out_row[kg] = if nonfin {
                            f64::from_bits(0x7FF8_0000_0000_0000)
                        } else {
                            f64::from_bits(accs[j].to_f64_bits())
                        };
                    }
                }
            }
        });
    out
}

/// Compute an exact unscaled 64-point signed 32-bit integer Walsh-Hadamard butterfly after applying a
/// 64-bit Rademacher sign mask (`sign_bits`) for 18-octave integer barrel-shift activation verification.
///
/// Used by: `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `fwht64_i32_unscaled`.
pub fn cpu_h64_act_transform_i32_18oct(vals_i32: &[i32; 64], sign_bits: u64) -> [i32; 64] {
    let mut buf = *vals_i32;
    if sign_bits != 0 {
        for j in 0..64 {
            if ((sign_bits >> j) & 1) != 0 {
                buf[j] = -buf[j];
            }
        }
    }
    fwht64_i32_unscaled(&mut buf);
    buf
}

/// Compute an exact unscaled 16-point signed 32-bit integer `C_4 x C_4` Kronecker butterfly after
/// applying a 16-bit Rademacher sign mask (`sign_bits_16`).
///
/// Used by: `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `kronecker16_c4xc4_i32_unscaled`.
pub fn cpu_k16_act_transform_i32_18oct(vals_i32: &[i32; 16], sign_bits_16: u16) -> [i32; 16] {
    let mut buf = *vals_i32;
    if sign_bits_16 != 0 {
        for j in 0..16 {
            if ((sign_bits_16 >> j) & 1) != 0 {
                buf[j] = -buf[j];
            }
        }
    }
    kronecker16_c4xc4_i32_unscaled(&mut buf);
    buf
}

// ============================================================================
// Stage 4: Register-Resident Zen 4 AVX-512 VNNI / VBMI Microkernels (0 Spills)
// ============================================================================

/// Compute a deterministic 16-element pairwise binary-tree `FP32` dot product across slices `a` and `b`
/// using pure-integer IEEE-754 bit operations (`ieee_f32_mul_bits_int` and `ieee_f32_add_bits_int`).
///
/// Used by: Public CPU reference math API (`crate::backends::cpu`).
/// Calls: `ieee_f32_mul_bits_int` and `ieee_f32_add_bits_int`.
#[inline]
pub fn subblock16_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let mut acc_b = 0u32;
    let mut base = 0usize;
    while base + 16 <= len {
        let mut p = [0u32; 8];
        for j in 0..8 {
            let i0 = base + 2 * j;
            let m0 = ieee_f32_mul_bits_int(a[i0].to_bits(), b[i0].to_bits());
            let m1 = ieee_f32_mul_bits_int(a[i0 + 1].to_bits(), b[i0 + 1].to_bits());
            p[j] = ieee_f32_add_bits_int(m0, m1);
        }
        let q0 = ieee_f32_add_bits_int(p[0], p[1]);
        let q1 = ieee_f32_add_bits_int(p[2], p[3]);
        let q2 = ieee_f32_add_bits_int(p[4], p[5]);
        let q3 = ieee_f32_add_bits_int(p[6], p[7]);
        let r0 = ieee_f32_add_bits_int(q0, q1);
        let r1 = ieee_f32_add_bits_int(q2, q3);
        acc_b = ieee_f32_add_bits_int(acc_b, ieee_f32_add_bits_int(r0, r1));
        base += 16;
    }
    if base < len {
        let mut p = [0u32; 8];
        let mut i = 0usize;
        while base + i < len {
            let v0 = ieee_f32_mul_bits_int(a[base + i].to_bits(), b[base + i].to_bits());
            let v1 = if base + i + 1 < len {
                ieee_f32_mul_bits_int(a[base + i + 1].to_bits(), b[base + i + 1].to_bits())
            } else {
                0
            };
            p[i >> 1] = ieee_f32_add_bits_int(v0, v1);
            i += 2;
        }
        let q0 = ieee_f32_add_bits_int(p[0], p[1]);
        let q1 = ieee_f32_add_bits_int(p[2], p[3]);
        let q2 = ieee_f32_add_bits_int(p[4], p[5]);
        let q3 = ieee_f32_add_bits_int(p[6], p[7]);
        let r0 = ieee_f32_add_bits_int(q0, q1);
        let r1 = ieee_f32_add_bits_int(q2, q3);
        acc_b = ieee_f32_add_bits_int(acc_b, ieee_f32_add_bits_int(r0, r1));
    }
    f32::from_bits(acc_b)
}

/// Reduce a `512`-bit `16 x i32` vector horizontally in registers (`0` stack stores).
///
/// Used by: `avx512_vnni_bias_hoist_row_dot_i64`, `avx512_vnni_zmm_byte_limb_dot_i64`,
/// `avx512_vnni_swizzled_wmma_iu4_dot_i64`, `avx512_vnni_swizzled_evod_iu4_dot_i64`, and
/// `avx512_vnni_swizzled_2of4_iu8_dot_i64`.
/// Calls: `std::arch::x86_64` `AVX-512`/`AVX2`/`SSE2` horizontal `i32` intrinsics.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
#[inline]
pub(crate) unsafe fn avx512_reduce_add_epi32_reg(v: std::arch::x86_64::__m512i) -> i32 {
    use std::arch::x86_64::*;
    let lo256 = _mm512_castsi512_si256(v);
    let hi256 = _mm512_extracti32x8_epi32(v, 1);
    let s256 = _mm256_add_epi32(lo256, hi256);
    let lo128 = _mm256_castsi256_si128(s256);
    let hi128 = _mm256_extracti128_si256(s256, 1);
    let s128 = _mm_add_epi32(lo128, hi128);
    let s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    _mm_cvtsi128_si32(s32)
}

/// Reduce each of the four `128`-bit (`4 x i32`) lanes of `v` into `[i32; 4]` in registers (`0` stack stores).
///
/// Used by: `avx512_vnni_swizzled_nvfp4_sub16_dots_i64` and `avx512_vnni_u8_biased_sub16_act_block64`.
/// Calls: `std::arch::x86_64` `AVX-512`/`SSE2` lane extraction and `i32` reduction intrinsics.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
#[inline]
pub(crate) unsafe fn avx512_reduce_4x128_epi32_reg(v: std::arch::x86_64::__m512i) -> [i32; 4] {
    use std::arch::x86_64::*;
    let h128 = |x: __m128i| -> i32 {
        let s64 = _mm_add_epi32(x, _mm_srli_si128(x, 8));
        let s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
        _mm_cvtsi128_si32(s32)
    };
    [
        h128(_mm512_castsi512_si128(v)),
        h128(_mm512_extracti32x4_epi32(v, 1)),
        h128(_mm512_extracti32x4_epi32(v, 2)),
        h128(_mm512_extracti32x4_epi32(v, 3)),
    ]
}

/// Decode `64`-byte blocks of `FP8` `E4M3` (or unsigned `UE4M3`) directly into `16`-bit `BF16` bit patterns
/// using Zen 4 `AVX-512 VBMI` `VPERMT2B` (`128`-byte sign-ignoring LUT) and `VPTERNLOGD(0xF8)` (`a | (b & c)`)
/// sign grafting (`0` stack spills).
///
/// Used by: `cpu_vpermt2b_0xf8_e4m3_to_bf16_with_isa`.
/// Calls: `std::arch::x86_64` `_mm512_permutex2var_epi8`, `_mm512_ternarylogic_epi32`, and
/// `_mm512_permutex2var_epi64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi")]
unsafe fn avx512_vpermt2b_0xf8_e4m3_to_bf16_chunks(fp8_ptr: *const u8, out_ptr: *mut u16, n64: usize) {
    use std::arch::x86_64::*;
    let tbl_lo_0 = _mm512_loadu_si512(VPERMT2B_E4M3_BF16_LO.as_ptr() as *const __m512i);
    let tbl_lo_1 = _mm512_loadu_si512(VPERMT2B_E4M3_BF16_LO.as_ptr().add(64) as *const __m512i);
    let tbl_hi_0 = _mm512_loadu_si512(VPERMT2B_E4M3_BF16_HI.as_ptr() as *const __m512i);
    let tbl_hi_1 = _mm512_loadu_si512(VPERMT2B_E4M3_BF16_HI.as_ptr().add(64) as *const __m512i);
    let sign_mask = _mm512_set1_epi32(0x8080_8080u32 as i32);
    // Unpacklo (`ilo` qwords `0..7`) holds `[0..7, 16..23, 32..39, 48..55]` and unpackhi (`ihi` qwords `8..15`)
    // holds `[8..15, 24..31, 40..47, 56..63]`; permute qwords so `out0` = `0..31` and `out1` = `32..63`.
    let qperm_lo = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    let qperm_hi = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);

    for blk in 0..n64 {
        let b = _mm512_loadu_si512(fp8_ptr.add(blk * 64) as *const __m512i);
        let lo = _mm512_permutex2var_epi8(tbl_lo_0, b, tbl_lo_1);
        let hi_mag = _mm512_permutex2var_epi8(tbl_hi_0, b, tbl_hi_1);
        let hi = _mm512_ternarylogic_epi32(hi_mag, b, sign_mask, 0xF8);

        let ilo = _mm512_unpacklo_epi8(lo, hi);
        let ihi = _mm512_unpackhi_epi8(lo, hi);
        let out0 = _mm512_permutex2var_epi64(ilo, qperm_lo, ihi);
        let out1 = _mm512_permutex2var_epi64(ilo, qperm_hi, ihi);
        _mm512_storeu_si512(out_ptr.add(blk * 64) as *mut __m512i, out0);
        _mm512_storeu_si512(out_ptr.add(blk * 64 + 32) as *mut __m512i, out1);
    }
}

/// Scalar fallback matching `VPERMT2B` + `0xF8` sign grafting for a single `FP8` `E4M3` / `UE4M3` byte.
///
/// Used by: `cpu_vpermt2b_0xf8_e4m3_to_bf16_with_isa`.
/// Calls: None (table lookup + bitwise sign grafting).
#[inline]
fn scalar_vpermt2b_0xf8_e4m3_byte_to_bf16(b: u8) -> u16 {
    let idx = (b & 0x7F) as usize;
    let lo = VPERMT2B_E4M3_BF16_LO[idx] as u16;
    let hi = (VPERMT2B_E4M3_BF16_HI[idx] | (b & 0x80)) as u16;
    (hi << 8) | lo
}

/// Decode `FP8` `E4M3` (or `UE4M3`) bytes into exact `16`-bit `BF16` bit patterns using Zen 4
/// `VPERMT2B` + `0xF8` ternary sign grafting (or bit-identical scalar integer fallback when `force_scalar`).
///
/// Used by: `cpu_vpermt2b_0xf8_e4m3_to_bf16` and `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `CpuCaps::detect`, `avx512_vpermt2b_0xf8_e4m3_to_bf16_chunks`, and
/// `scalar_vpermt2b_0xf8_e4m3_byte_to_bf16`.
pub fn cpu_vpermt2b_0xf8_e4m3_to_bf16_with_isa(
    fp8_bytes: &[u8],
    out_bf16_u16: &mut [u16],
    force_scalar: bool,
) {
    let n = fp8_bytes.len().min(out_bf16_u16.len());
    let mut done = 0usize;
    #[cfg(target_arch = "x86_64")]
    if !force_scalar && CpuCaps::detect().has_avx512_vnni() {
        let n64 = n / 64;
        if n64 > 0 {
            unsafe {
                avx512_vpermt2b_0xf8_e4m3_to_bf16_chunks(
                    fp8_bytes.as_ptr(),
                    out_bf16_u16.as_mut_ptr(),
                    n64,
                );
            }
            done = n64 * 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = force_scalar;
    for i in done..n {
        out_bf16_u16[i] = scalar_vpermt2b_0xf8_e4m3_byte_to_bf16(fp8_bytes[i]);
    }
}

/// Decode `FP8` `E4M3` (or `UE4M3`) bytes into exact `BF16` `u16` bit patterns via runtime `CPUID` dispatch.
///
/// Used by: `cpu_any_float_gemm_f32`.
/// Calls: `cpu_vpermt2b_0xf8_e4m3_to_bf16_with_isa`.
#[inline]
pub fn cpu_vpermt2b_0xf8_e4m3_to_bf16(fp8_bytes: &[u8], out_bf16_u16: &mut [u16]) {
    cpu_vpermt2b_0xf8_e4m3_to_bf16_with_isa(fp8_bytes, out_bf16_u16, false);
}

/// Pack a `64`-element signed `i8` activation block into `eo128` `128`-bit `[even16, odd16]` lane order
/// (`[x[0,2..30], x[1,3..31], x[32,34..62], x[33,35..63]]`) and return `(x_eo128, x_sum)`.
///
/// Used by: `cpu_vnni_bias_hoist_gemm_i64_with_isa`, `cpu_vnni_i8_i4_e2m1_gemm_f32`, and
/// `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: None (pure `i8`/`i32` lane permutation and summation).
pub fn cpu_pack_act_eo128_i8_block64(x_i8_64: &[i8; 64], clamp_neg128: bool) -> ([i8; 64], i32) {
    let mut out = [0i8; 64];
    let mut x_sum = 0i32;
    for half32 in 0..2usize {
        let base = half32 * 32;
        for i in 0..16usize {
            let mut e = x_i8_64[base + 2 * i];
            let mut o = x_i8_64[base + 2 * i + 1];
            if clamp_neg128 {
                if e == -128 {
                    e = -127;
                }
                if o == -128 {
                    o = -127;
                }
            }
            out[base + i] = e;
            out[base + 16 + i] = o;
            x_sum += (e as i32) + (o as i32);
        }
    }
    (out, x_sum)
}

/// Register-resident Zen 4 `AVX-512 VNNI`/`VBMI` row dot product over `K` (`K % 64 == 0`) columns
/// with unsigned weight bias hoisting (`+12` `NVFP4`, `+8` `INT4`, `+128` `INT8`), `eo128` `128`-bit
/// `[even, odd]` `5`-op ZMM nibble unpacking across `128`-weight pairs, and pre-hoisted `x_sum_total`
/// (`0` stack spills inside the K-loop!).
///
/// Used by: `cpu_vnni_bias_hoist_gemm_i64_with_isa` and `cpu_vnni_i8_i4_e2m1_gemm_f32`.
/// Calls: `avx512_reduce_add_epi32_reg` and `std::arch::x86_64::_mm512_dpbusd_epi32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi")]
unsafe fn avx512_vnni_bias_hoist_row_dot_i64(
    w_row_ptr: *const u8,
    x_chrono_ptr: *const i8,
    x_eo128_ptr: *const i8,
    x_sum_total: i64,
    num_b64: usize,
    w_dtype: u8,
) -> i64 {
    use std::arch::x86_64::*;
    if w_dtype == BITLOCK_DTYPE_I8 || w_dtype == BITLOCK_DTYPE_U8 {
        let xor_mask = if w_dtype == BITLOCK_DTYPE_I8 {
            _mm512_set1_epi8(-128i8)
        } else {
            _mm512_setzero_si512()
        };
        let bias: i64 = if w_dtype == BITLOCK_DTYPE_I8 { 128 } else { 0 };
        // Accumulate up to 8192 blocks (`K = 524,288`) per i32 ZMM flush (`8192 * 4 * 255 * 128 < 2^31`).
        let mut total_raw: i64 = 0;
        let mut b = 0usize;
        while b < num_b64 {
            let chunk_end = (b + 4096).min(num_b64);
            let mut acc = _mm512_setzero_si512();
            while b < chunk_end {
                let w_raw = _mm512_loadu_si512(w_row_ptr.add(b * 64) as *const __m512i);
                let x_vec = _mm512_loadu_si512(x_chrono_ptr.add(b * 64) as *const __m512i);
                let w_u8 = _mm512_xor_si512(w_raw, xor_mask);
                acc = _mm512_dpbusd_epi32(acc, w_u8, x_vec);
                b += 1;
            }
            total_raw += avx512_reduce_add_epi32_reg(acc) as i64;
        }
        return total_raw - bias * x_sum_total;
    }

    let mask_0f = _mm512_set1_epi8(0x0F);
    let xor_8 = _mm512_set1_epi8(8);
    let lut_e2m1 = _mm512_broadcast_i32x4(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    ));
    let is_e2m1 = w_dtype == BITLOCK_DTYPE_NVFP4;
    let is_u4 = w_dtype == BITLOCK_DTYPE_U4_PACKED;
    let bias: i64 = if is_e2m1 {
        12
    } else if is_u4 {
        0
    } else {
        8
    };

    // Shuffle indices gathering the 4 even-16 lanes (`0,1, 4,5, 8,9, 12,13`) and 4 odd-16 lanes
    // (`2,3, 6,7, 10,11, 14,15`) from two adjacent `eo128` 64-byte activation blocks (`128` weights).
    let q_ev = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
    let q_od = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
    let dup_eo64 = _mm512_setr_epi64(0, 1, 0, 1, 2, 3, 2, 3);

    let mut total_raw: i64 = 0;
    let mut b = 0usize;
    while b + 2 <= num_b64 {
        let chunk_pairs_end = (b + 4096).min(num_b64 & !1);
        let mut acc = _mm512_setzero_si512();
        while b < chunk_pairs_end {
            // Load 64 bytes = 128 packed 4-bit weights across 4 128-bit lanes:
            // `5` ZMM unpack ops (`and`, `srli`, `and`, `lut/xor`, `lut/xor`) + `2` `VPDPBUSD` ops!
            let w_pk = _mm512_loadu_si512(w_row_ptr.add(b * 32) as *const __m512i);
            let n_ev = _mm512_and_si512(w_pk, mask_0f);
            let n_od = _mm512_and_si512(_mm512_srli_epi16(w_pk, 4), mask_0f);
            let (u_ev, u_od) = if is_e2m1 {
                (
                    _mm512_shuffle_epi8(lut_e2m1, n_ev),
                    _mm512_shuffle_epi8(lut_e2m1, n_od),
                )
            } else if is_u4 {
                (n_ev, n_od)
            } else {
                (_mm512_xor_si512(n_ev, xor_8), _mm512_xor_si512(n_od, xor_8))
            };
            let x0 = _mm512_loadu_si512(x_eo128_ptr.add(b * 64) as *const __m512i);
            let x1 = _mm512_loadu_si512(x_eo128_ptr.add((b + 1) * 64) as *const __m512i);
            let x_ev = _mm512_permutex2var_epi64(x0, q_ev, x1);
            let x_od = _mm512_permutex2var_epi64(x0, q_od, x1);
            acc = _mm512_dpbusd_epi32(acc, u_ev, x_ev);
            acc = _mm512_dpbusd_epi32(acc, u_od, x_od);
            b += 2;
        }
        total_raw += avx512_reduce_add_epi32_reg(acc) as i64;
    }

    if b < num_b64 {
        let w256 = _mm256_loadu_si256(w_row_ptr.add(b * 32) as *const __m256i);
        let w_dup = _mm512_permutexvar_epi64(dup_eo64, _mm512_castsi256_si512(w256));
        let w_shifted = _mm512_mask_srli_epi16(w_dup, 0xFF00_FF00u32, w_dup, 4);
        let nibs = _mm512_and_si512(w_shifted, mask_0f);
        let w_u8 = if is_e2m1 {
            _mm512_shuffle_epi8(lut_e2m1, nibs)
        } else if is_u4 {
            nibs
        } else {
            _mm512_xor_si512(nibs, xor_8)
        };
        let x_eo = _mm512_loadu_si512(x_eo128_ptr.add(b * 64) as *const __m512i);
        let acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u8, x_eo);
        total_raw += avx512_reduce_add_epi32_reg(acc) as i64;
    }

    total_raw - bias * x_sum_total
}

/// Pure-integer Zen 4 `AVX-512 VNNI`/`VBMI` matrix multiplication with unsigned weight bias hoisting
/// (`+12` `NVFP4`, `+8` `INT4`, `+128` `INT8`, `0` `U4`/`U8`), `eo128` `128`-bit `[even, odd]` lane
/// packing, and hoisted `x_sum` subtraction, returning exact `[N, M]` column-major `i64` dot products
/// (`2 * E2M1` integer units when `w_dtype == BITLOCK_DTYPE_NVFP4`).
///
/// Used by: `cpu_vnni_bias_hoist_gemm_i64` and `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `cpu_pack_act_eo128_i8_block64`, `CpuCaps::detect`, `avx512_vnni_bias_hoist_row_dot_i64`,
/// and `sign_extend_i4`.
pub fn cpu_vnni_bias_hoist_gemm_i64_with_isa(
    w_bytes: &[u8],
    x_i8_colmajor: &[i8],
    m: usize,
    n: usize,
    k: usize,
    w_dtype: u8,
    clamp_neg128: bool,
    force_scalar: bool,
) -> Vec<i64> {
    assert_eq!(k % 64, 0, "cpu_vnni_bias_hoist_gemm_i64 requires K % 64 == 0");
    assert!(x_i8_colmajor.len() >= n * k);
    let num_b64 = k / 64;
    let is_byte_w = matches!(w_dtype, BITLOCK_DTYPE_I8 | BITLOCK_DTYPE_U8);
    let row_stride = if is_byte_w { k } else { k / 2 };
    assert!(w_bytes.len() >= m * row_stride);

    let mut x_chrono = vec![0i8; n * k];
    let mut x_eo128 = vec![0i8; n * k];
    let mut col_x_sums = vec![0i64; n];

    for col in 0..n {
        let mut s_tot = 0i64;
        for b in 0..num_b64 {
            let off = col * k + b * 64;
            let mut blk = [0i8; 64];
            blk.copy_from_slice(&x_i8_colmajor[off..off + 64]);
            if clamp_neg128 {
                for v in &mut blk {
                    if *v == -128 {
                        *v = -127;
                    }
                }
            }
            x_chrono[off..off + 64].copy_from_slice(&blk);
            let (eo, s64) = cpu_pack_act_eo128_i8_block64(&blk, false);
            x_eo128[off..off + 64].copy_from_slice(&eo);
            s_tot += s64 as i64;
        }
        col_x_sums[col] = s_tot;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = !force_scalar && CpuCaps::detect().has_avx512_vnni();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = {
        let _ = force_scalar;
        false
    };

    let row_results: Vec<Vec<i64>> = (0..m)
        .into_par_iter()
        .map(|rg| {
            let mut r_out = vec![0i64; n];
            let w_row = &w_bytes[rg * row_stride..(rg + 1) * row_stride];
            for col in 0..n {
                #[cfg(target_arch = "x86_64")]
                if use_avx512 {
                    r_out[col] = unsafe {
                        avx512_vnni_bias_hoist_row_dot_i64(
                            w_row.as_ptr(),
                            x_chrono.as_ptr().add(col * k),
                            x_eo128.as_ptr().add(col * k),
                            col_x_sums[col],
                            num_b64,
                            w_dtype,
                        )
                    };
                    continue;
                }
                #[cfg(not(target_arch = "x86_64"))]
                let _ = use_avx512;

                let x_col = &x_chrono[col * k..(col + 1) * k];
                let mut dot = 0i64;
                for kk in 0..k {
                    let wq: i64 = match w_dtype {
                        BITLOCK_DTYPE_I8 => (w_row[kk] as i8) as i64,
                        BITLOCK_DTYPE_U8 => w_row[kk] as i64,
                        BITLOCK_DTYPE_NVFP4 => {
                            let nib = (w_row[kk >> 1] >> ((kk & 1) * 4)) & 0xF;
                            LUT_E2M1_2X_I8[nib as usize] as i64
                        }
                        BITLOCK_DTYPE_U4_PACKED => ((w_row[kk >> 1] >> ((kk & 1) * 4)) & 0xF) as i64,
                        _ => {
                            let nib = (w_row[kk >> 1] >> ((kk & 1) * 4)) & 0xF;
                            sign_extend_i4(nib) as i64
                        }
                    };
                    dot += wq * (x_col[kk] as i64);
                }
                r_out[col] = dot;
            }
            r_out
        })
        .collect();

    let mut c_out = vec![0i64; m * n];
    for rg in 0..m {
        for col in 0..n {
            c_out[col * m + rg] = row_results[rg][col];
        }
    }
    c_out
}

/// Dispatch `cpu_vnni_bias_hoist_gemm_i64_with_isa` using runtime `CPUID` detection.
///
/// Used by: Public CPU VNNI execution API (`crate::backends::cpu`).
/// Calls: `cpu_vnni_bias_hoist_gemm_i64_with_isa`.
#[inline]
pub fn cpu_vnni_bias_hoist_gemm_i64(
    w_bytes: &[u8],
    x_i8_colmajor: &[i8],
    m: usize,
    n: usize,
    k: usize,
    w_dtype: u8,
    clamp_neg128: bool,
) -> Vec<i64> {
    cpu_vnni_bias_hoist_gemm_i64_with_isa(
        w_bytes,
        x_i8_colmajor,
        m,
        n,
        k,
        w_dtype,
        clamp_neg128,
        false,
    )
}

/// Register-resident `AVX-512 VNNI` 64-element dot product between a Wave32-swizzled `8`-bit weight row
/// (`va_base + g * 256 + ((half << 4) | row_r) * 8`) and a Policy (A) `CpuSlicedActBlock64` (`1..=3` limbs),
/// returning the exact `i64` Horner-shifted inner product (`0` stack spills!).
///
/// Used by: `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: `avx512_vnni_zmm_byte_limb_dot_i64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi")]
pub(crate) unsafe fn avx512_vnni_swizzled_byte_limb_dot_i64(
    va_slice_1024: *const u8,
    row_r: usize,
    w_is_signed: bool,
    act: &CpuSlicedActBlock64,
) -> i64 {
    use std::arch::x86_64::*;
    if act.num_limbs == 0 {
        return 0;
    }
    let r8 = row_r * 8;
    let q0 = std::ptr::read_unaligned(va_slice_1024.add(r8) as *const i64);
    let q1 = std::ptr::read_unaligned(va_slice_1024.add(128 + r8) as *const i64);
    let q2 = std::ptr::read_unaligned(va_slice_1024.add(256 + r8) as *const i64);
    let q3 = std::ptr::read_unaligned(va_slice_1024.add(384 + r8) as *const i64);
    let q4 = std::ptr::read_unaligned(va_slice_1024.add(512 + r8) as *const i64);
    let q5 = std::ptr::read_unaligned(va_slice_1024.add(640 + r8) as *const i64);
    let q6 = std::ptr::read_unaligned(va_slice_1024.add(768 + r8) as *const i64);
    let q7 = std::ptr::read_unaligned(va_slice_1024.add(896 + r8) as *const i64);
    let w_raw = _mm512_setr_epi64(q0, q1, q2, q3, q4, q5, q6, q7);
    avx512_vnni_zmm_byte_limb_dot_i64(w_raw, w_is_signed, act)
}

/// Register-resident `AVX-512 VNNI` dot product between an already-loaded `64`-byte ZMM weight limb
/// `w_raw` (`signed i8` via `+128` bias hoist or `unsigned u8`) and `act` (`1..=3` limbs, `0` spills).
///
/// Used by: `avx512_vnni_swizzled_byte_limb_dot_i64`, `avx512_vnni_swizzled_subfmt21_dot_i64`, and
/// `dot_1byte_weight_act_block64`.
/// Calls: `avx512_reduce_add_epi32_reg` and `std::arch::x86_64::_mm512_dpbusd_epi32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi")]
#[inline]
pub(crate) unsafe fn avx512_vnni_zmm_byte_limb_dot_i64(
    w_raw: std::arch::x86_64::__m512i,
    w_is_signed: bool,
    act: &CpuSlicedActBlock64,
) -> i64 {
    use std::arch::x86_64::*;
    if act.num_limbs == 0 {
        return 0;
    }
    let zero = _mm512_setzero_si512();
    let xor80 = _mm512_set1_epi8(-128i8);
    let xb2 = _mm512_load_si512(act.b2_s8.as_ptr() as *const __m512i);

    let dot_b2: i64 = if w_is_signed {
        let w_u8 = _mm512_xor_si512(w_raw, xor80);
        let raw = avx512_reduce_add_epi32_reg(_mm512_dpbusd_epi32(zero, w_u8, xb2)) as i64;
        raw - 128i64 * (act.sum_b2_s8 as i64)
    } else {
        avx512_reduce_add_epi32_reg(_mm512_dpbusd_epi32(zero, w_raw, xb2)) as i64
    };
    if act.num_limbs == 1 {
        return dot_b2;
    }

    let xb1 = _mm512_load_si512(act.b1_u8.as_ptr() as *const __m512i);
    let dot_b1: i64 = if w_is_signed {
        avx512_reduce_add_epi32_reg(_mm512_dpbusd_epi32(zero, xb1, w_raw)) as i64
    } else {
        let w_s8 = _mm512_xor_si512(w_raw, xor80);
        let raw = avx512_reduce_add_epi32_reg(_mm512_dpbusd_epi32(zero, xb1, w_s8)) as i64;
        raw + 128i64 * (act.sum_b1_u8 as i64)
    };
    let comb2 = (dot_b2 << 8) + dot_b1;
    if act.num_limbs == 2 {
        return comb2;
    }

    let xb0 = _mm512_load_si512(act.b0_u8.as_ptr() as *const __m512i);
    let dot_b0: i64 = if w_is_signed {
        avx512_reduce_add_epi32_reg(_mm512_dpbusd_epi32(zero, xb0, w_raw)) as i64
    } else {
        let w_s8 = _mm512_xor_si512(w_raw, xor80);
        let raw = avx512_reduce_add_epi32_reg(_mm512_dpbusd_epi32(zero, xb0, w_s8)) as i64;
        raw + 128i64 * (act.sum_b0_u8 as i64)
    };
    (comb2 << 8) + dot_b0
}

/// Register-resident `AVX-512 VNNI` dot product for a Wave32 dense `4`-bit `wmma_iu4` slice (`512` bytes)
/// using `eo128` `128`-bit `[even16, odd16]` pre-permuted activation limbs and `+8`/`+12`/`0` bias hoisting (`0` spills).
///
/// Used by: `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: `avx512_reduce_add_epi32_reg` and `std::arch::x86_64::_mm512_dpbusd_epi32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi")]
pub(crate) unsafe fn avx512_vnni_swizzled_wmma_iu4_dot_i64(
    va_slice_512: *const u8,
    row_r: usize,
    kind: u8,
    act: &CpuSlicedActBlock64,
) -> i64 {
    use std::arch::x86_64::*;
    if act.num_limbs == 0 {
        return 0;
    }
    let r8 = row_r * 8;
    let qw0 = std::ptr::read_unaligned(va_slice_512.add(r8) as *const i64);
    let qw1 = std::ptr::read_unaligned(va_slice_512.add(128 + r8) as *const i64);
    let qw2 = std::ptr::read_unaligned(va_slice_512.add(256 + r8) as *const i64);
    let qw3 = std::ptr::read_unaligned(va_slice_512.add(384 + r8) as *const i64);
    let w_dup = _mm512_setr_epi64(qw0, qw1, qw0, qw1, qw2, qw3, qw2, qw3);
    let w_sh = _mm512_mask_srli_epi16(w_dup, 0xFF00_FF00u32, w_dup, 4);
    let nibs = _mm512_and_si512(w_sh, _mm512_set1_epi8(0x0F));

    // `kind`: `0 = signed INT4 (+8 bias)`, `1 = unsigned UINT4 (0 bias)`, `2 = NVFP4 2*E2M1 (+12 bias)`.
    let (w_u8, bias): (__m512i, i64) = match kind {
        1 => (nibs, 0),
        2 => {
            let lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
                12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
            ));
            (_mm512_shuffle_epi8(lut, nibs), 12)
        }
        _ => (_mm512_xor_si512(nibs, _mm512_set1_epi8(8)), 8),
    };

    // Because `0 <= w_u8 <= 24 <= 127`, `w_u8` has identical numerical value as `u8` (in operand A
    // against `eo128_b2_s8`) and as `i8` (in operand B against `eo128_b1_u8` / `eo128_b0_u8`), so all
    // limbs fold into a SINGLE `- bias * act.sum_q_x` correction!
    let zero = _mm512_setzero_si512();
    let eb2 = _mm512_load_si512(act.eo128_b2_s8.as_ptr() as *const __m512i);
    let mut raw = avx512_reduce_add_epi32_reg(_mm512_dpbusd_epi32(zero, w_u8, eb2)) as i64;
    if act.num_limbs >= 2 {
        let eb1 = _mm512_load_si512(act.eo128_b1_u8.as_ptr() as *const __m512i);
        let r1 = avx512_reduce_add_epi32_reg(_mm512_dpbusd_epi32(zero, eb1, w_u8)) as i64;
        raw = (raw << 8) + r1;
    }
    if act.num_limbs >= 3 {
        let eb0 = _mm512_load_si512(act.eo128_b0_u8.as_ptr() as *const __m512i);
        let r0 = avx512_reduce_add_epi32_reg(_mm512_dpbusd_epi32(zero, eb0, w_u8)) as i64;
        raw = (raw << 8) + r0;
    }
    raw - bias * act.sum_q_x
}

/// Register-resident `AVX-512 VNNI` dot product for Wave32 `ev`/`od` dense `4`-bit slice (`512` bytes, `subfmt 3, 4, 6`).
///
/// Used by: `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: `avx512_reduce_add_epi32_reg`, `eb1_or`, and `std::arch::x86_64::_mm512_dpbusd_epi32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi")]
pub(crate) unsafe fn avx512_vnni_swizzled_evod_iu4_dot_i64(
    va_slice_512: *const u8,
    row_r: usize,
    is_unsigned: bool,
    act: &CpuSlicedActBlock64,
) -> i64 {
    use std::arch::x86_64::*;
    if act.num_limbs == 0 {
        return 0;
    }
    let r8 = row_r * 8;
    let ev0 = std::ptr::read_unaligned(va_slice_512.add(r8) as *const i64);
    let ev1 = std::ptr::read_unaligned(va_slice_512.add(128 + r8) as *const i64);
    let od0 = std::ptr::read_unaligned(va_slice_512.add(256 + r8) as *const i64);
    let od1 = std::ptr::read_unaligned(va_slice_512.add(384 + r8) as *const i64);

    // Byte `q` (`0..15`) of `(ev0, ev1)` holds `(col[4q], col[4q+1])`; `(od0, od1)` holds `(col[4q+2], col[4q+3])`.
    // Interleaving `(ev_lo, ev_hi, od_lo, od_hi)` produces chronological columns `0..63`!
    let ev_128 = _mm_set_epi64x(ev1, ev0);
    let od_128 = _mm_set_epi64x(od1, od0);
    let mask0f = _mm_set1_epi8(0x0F);
    let ev_lo = _mm_and_si128(ev_128, mask0f);
    let ev_hi = _mm_and_si128(_mm_srli_epi16(ev_128, 4), mask0f);
    let od_lo = _mm_and_si128(od_128, mask0f);
    let od_hi = _mm_and_si128(_mm_srli_epi16(od_128, 4), mask0f);

    let p_ev0 = _mm_unpacklo_epi8(ev_lo, ev_hi);
    let p_ev1 = _mm_unpackhi_epi8(ev_lo, ev_hi);
    let p_od0 = _mm_unpacklo_epi8(od_lo, od_hi);
    let p_od1 = _mm_unpackhi_epi8(od_lo, od_hi);

    let c0 = _mm_unpacklo_epi16(p_ev0, p_od0);
    let c1 = _mm_unpackhi_epi16(p_ev0, p_od0);
    let c2 = _mm_unpacklo_epi16(p_ev1, p_od1);
    let c3 = _mm_unpackhi_epi16(p_ev1, p_od1);

    let mut nibs = _mm512_castsi128_si512(c0);
    nibs = _mm512_inserti32x4(nibs, c1, 1);
    nibs = _mm512_inserti32x4(nibs, c2, 2);
    nibs = _mm512_inserti32x4(nibs, c3, 3);

    let (w_u8, bias): (__m512i, i64) = if is_unsigned {
        (nibs, 0)
    } else {
        (_mm512_xor_si512(nibs, _mm512_set1_epi8(8)), 8)
    };

    let zero = _mm512_setzero_si512();
    let xb2 = _mm512_load_si512(act.b2_s8.as_ptr() as *const __m512i);
    let mut raw = avx512_reduce_add_epi32_reg(_mm512_dpbusd_epi32(zero, w_u8, xb2)) as i64;
    if act.num_limbs >= 2 {
        let xb1 = _mm512_load_si512(act.b1_u8.as_ptr() as *const __m512i);
        let r1 = avx512_reduce_add_epi32_reg(_mm512_dpbusd_epi32(zero, eb1_or(xb1), w_u8)) as i64;
        raw = (raw << 8) + r1;
    }
    if act.num_limbs >= 3 {
        let xb0 = _mm512_load_si512(act.b0_u8.as_ptr() as *const __m512i);
        let r0 = avx512_reduce_add_epi32_reg(_mm512_dpbusd_epi32(zero, xb0, w_u8)) as i64;
        raw = (raw << 8) + r0;
    }
    raw - bias * act.sum_q_x
}

/// Identity pass-through helper keeping `b1_u8` ZMM operand typing clear in `avx512_vnni_swizzled_evod_iu4_dot_i64`.
///
/// Used by: `avx512_vnni_swizzled_evod_iu4_dot_i64`.
/// Calls: None (identity function).
#[cfg(target_arch = "x86_64")]
#[inline]
const fn eb1_or(v: std::arch::x86_64::__m512i) -> std::arch::x86_64::__m512i {
    v
}

/// Register-resident `AVX-512 VNNI`/`VBMI` `subfmt 8` `NVFP4` dot product (`512`-byte `va`), returning
/// the exact `4` per-`16`-column subblock `2 * E2M1` integer dot products (`0` stack spills!).
///
/// Used by: `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: `avx512_reduce_4x128_epi32_reg` and `std::arch::x86_64::_mm512_dpbusd_epi32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi")]
pub(crate) unsafe fn avx512_vnni_swizzled_nvfp4_sub16_dots_i64(
    va_slice_512: *const u8,
    row_r: usize,
    act: &CpuSlicedActBlock64,
) -> [i64; 4] {
    use std::arch::x86_64::*;
    if act.num_limbs == 0 {
        return [0; 4];
    }
    let unpack_half8 = |dw: u32| -> i64 {
        let lo = (dw & 0x0F0F_0F0F) as u64;
        let hi = ((dw >> 4) & 0x0F0F_0F0F) as u64;
        (lo | (hi << 32)) as i64
    };
    let r4 = row_r * 4;
    let q0 = unpack_half8(std::ptr::read_unaligned(va_slice_512.add(r4) as *const u32));
    let q1 = unpack_half8(std::ptr::read_unaligned(va_slice_512.add(64 + r4) as *const u32));
    let q2 = unpack_half8(std::ptr::read_unaligned(va_slice_512.add(128 + r4) as *const u32));
    let q3 = unpack_half8(std::ptr::read_unaligned(va_slice_512.add(192 + r4) as *const u32));
    let q4 = unpack_half8(std::ptr::read_unaligned(va_slice_512.add(256 + r4) as *const u32));
    let q5 = unpack_half8(std::ptr::read_unaligned(va_slice_512.add(320 + r4) as *const u32));
    let q6 = unpack_half8(std::ptr::read_unaligned(va_slice_512.add(384 + r4) as *const u32));
    let q7 = unpack_half8(std::ptr::read_unaligned(va_slice_512.add(448 + r4) as *const u32));
    let nibs = _mm512_setr_epi64(q0, q1, q2, q3, q4, q5, q6, q7);
    let lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    ));
    let w_u8 = _mm512_shuffle_epi8(lut, nibs);

    let zero = _mm512_setzero_si512();
    let xb2 = _mm512_load_si512(act.b2_s8.as_ptr() as *const __m512i);
    let r_b2 = avx512_reduce_4x128_epi32_reg(_mm512_dpbusd_epi32(zero, w_u8, xb2));
    let mut raw = [
        r_b2[0] as i64,
        r_b2[1] as i64,
        r_b2[2] as i64,
        r_b2[3] as i64,
    ];
    if act.num_limbs >= 2 {
        let xb1 = _mm512_load_si512(act.b1_u8.as_ptr() as *const __m512i);
        let r_b1 = avx512_reduce_4x128_epi32_reg(_mm512_dpbusd_epi32(zero, xb1, w_u8));
        for g in 0..4 {
            raw[g] = (raw[g] << 8) + (r_b1[g] as i64);
        }
    }
    if act.num_limbs >= 3 {
        let xb0 = _mm512_load_si512(act.b0_u8.as_ptr() as *const __m512i);
        let r_b0 = avx512_reduce_4x128_epi32_reg(_mm512_dpbusd_epi32(zero, xb0, w_u8));
        for g in 0..4 {
            raw[g] = (raw[g] << 8) + (r_b0[g] as i64);
        }
    }
    for g in 0..4 {
        raw[g] -= 12 * act.sum_sub16_q_x[g];
    }
    raw
}

/// Build the `64`-byte `VPERMT2B` selector index vector (`lanes 0..31` = active quad column indices or
/// `0x40` zero-table sentinel when `l0 == l1`; `lanes 32..63` = `0x40` zero-table sentinel) in registers!
///
/// Used by: `avx512_vnni_swizzled_2of4_iu4_sub16_dots_i64` and `avx512_vnni_swizzled_2of4_iu8_dot_i64`.
/// Calls: `std::arch::x86_64` `_mm_multishift_epi64_epi8` and `_mm_shuffle_epi8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi")]
#[inline]
unsafe fn avx512_build_swmmac_2of4_vpermt2b_idx(vidx_h0: u32, vidx_h1: u32) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let vidx64 = ((vidx_h1 as u64) << 32) | (vidx_h0 as u64);
    let data = _mm_set1_epi64x(vidx64 as i64);
    let ctrl = _mm_set_epi64x(0x3C38_3430_2C28_2420u64 as i64, 0x1C18_1410_0C08_0400u64 as i64);
    let sels_16 = _mm_and_si128(_mm_multishift_epi64_epi8(ctrl, data), _mm_set1_epi8(0x0F));
    let lut_lo = _mm_loadu_si128(LUT_SWMMAC_SEL_LO_OFF.as_ptr() as *const __m128i);
    let lut_hi = _mm_loadu_si128(LUT_SWMMAC_SEL_HI_OFF.as_ptr() as *const __m128i);
    let off_lo = _mm_shuffle_epi8(lut_lo, sels_16);
    let off_hi = _mm_shuffle_epi8(lut_hi, sels_16);
    let pairs_0_7 = _mm_unpacklo_epi8(off_lo, off_hi);
    let pairs_8_15 = _mm_unpackhi_epi8(off_lo, off_hi);
    let base_0_7 = _mm_setr_epi8(0, 0, 4, 4, 8, 8, 12, 12, 16, 16, 20, 20, 24, 24, 28, 28);
    let base_8_15 = _mm_setr_epi8(
        32, 32, 36, 36, 40, 40, 44, 44, 48, 48, 52, 52, 56, 56, 60, 60,
    );
    let idx_lo128 = _mm_add_epi8(pairs_0_7, base_0_7);
    let idx_hi128 = _mm_add_epi8(pairs_8_15, base_8_15);
    let sentinel128 = _mm_set1_epi8(0x40);
    let mut idx512 = _mm512_castsi128_si512(idx_lo128);
    idx512 = _mm512_inserti32x4(idx512, idx_hi128, 1);
    idx512 = _mm512_inserti32x4(idx512, sentinel128, 2);
    idx512 = _mm512_inserti32x4(idx512, sentinel128, 3);
    idx512
}

/// Register-resident `AVX-512 VNNI`/`VBMI` `2-of-4` sparse `4`-bit (`subfmt 1, 4, 9, 20`) dot product
/// using `VPERMT2B` active-lane gathering (`0` stack spills!), returning `[i64; 4]` per-`16`-column
/// subblock dot products (summing to the full 64-column dot product).
///
/// Used by: `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: `avx512_build_swmmac_2of4_vpermt2b_idx`, `std::arch::x86_64::_mm512_permutex2var_epi8`, and
/// `std::arch::x86_64::_mm512_dpbusd_epi32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi")]
pub(crate) unsafe fn avx512_vnni_swizzled_2of4_iu4_sub16_dots_i64(
    va_slice_256: *const u8,
    aux_128: *const u8,
    row_r: usize,
    kind: u8,
    act: &CpuSlicedActBlock64,
) -> [i64; 4] {
    use std::arch::x86_64::*;
    if act.num_limbs == 0 {
        return [0; 4];
    }
    let w_h0 = std::ptr::read_unaligned(va_slice_256.add(row_r * 8) as *const u64);
    let w_h1 = std::ptr::read_unaligned(va_slice_256.add(128 + row_r * 8) as *const u64);
    if kind == 1 && (w_h0 | w_h1) == 0 {
        // Fine-zero skip (`subfmt 20` when all `u_lo4 == 0`!).
        return [0; 4];
    }
    let vidx_h0 = std::ptr::read_unaligned(aux_128.add(row_r * 4) as *const u32);
    let vidx_h1 = std::ptr::read_unaligned(aux_128.add(64 + row_r * 4) as *const u32);
    let idx_zmm = avx512_build_swmmac_2of4_vpermt2b_idx(vidx_h0, vidx_h1);

    // Unpack 16 packed bytes `(w_h0, w_h1)` (`32` nibbles) into low 32 bytes of `w_u8` (`lanes 32..63 = 0`).
    let pk128 = _mm_set_epi64x(w_h1 as i64, w_h0 as i64);
    let mask0f = _mm_set1_epi8(0x0F);
    let lo16 = _mm_and_si128(pk128, mask0f);
    let hi16 = _mm_and_si128(_mm_srli_epi16(pk128, 4), mask0f);
    let n0_15 = _mm_unpacklo_epi8(lo16, hi16);
    let n16_31 = _mm_unpackhi_epi8(lo16, hi16);
    let zero = _mm512_setzero_si512();
    let mut nibs = _mm512_castsi128_si512(n0_15);
    nibs = _mm512_inserti32x4(nibs, n16_31, 1);

    let (w_u8, bias_b): (__m512i, i8) = match kind {
        1 => (nibs, 0),
        2 => {
            let lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
                12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
            ));
            let m32 = 0xFFFF_FFFFu64;
            (_mm512_maskz_shuffle_epi8(m32, lut, nibs), 12)
        }
        _ => (
            _mm512_maskz_xor_epi32(0x00FF, nibs, _mm512_set1_epi8(8)),
            8,
        ),
    };
    let bias_vec = _mm512_maskz_set1_epi8(0xFFFF_FFFFu64, bias_b);

    // Note: in `idx_zmm`, lanes `0..7` (`8` bytes = `2` dwords) correspond to quads `0..3` (`cols 0..15`),
    // lanes `8..15` (`dwords 2..3`) to quads `4..7` (`cols 16..31`), lanes `16..23` (`dwords 4..5`) to
    // quads `8..11` (`cols 32..47`), and lanes `24..31` (`dwords 6..7`) to quads `12..15` (`cols 48..63`)!
    let eval_limb_sub16 = |x_zmm: __m512i, x_is_signed: bool| -> [i32; 4] {
        let x_sel = _mm512_permutex2var_epi8(x_zmm, idx_zmm, zero);
        let prod = if x_is_signed {
            let raw = _mm512_dpbusd_epi32(zero, w_u8, x_sel);
            if bias_b != 0 {
                let bsum = _mm512_dpbusd_epi32(zero, bias_vec, x_sel);
                _mm512_sub_epi32(raw, bsum)
            } else {
                raw
            }
        } else {
            let raw = _mm512_dpbusd_epi32(zero, x_sel, w_u8);
            if bias_b != 0 {
                let bsum = _mm512_dpbusd_epi32(zero, x_sel, bias_vec);
                _mm512_sub_epi32(raw, bsum)
            } else {
                raw
            }
        };
        let lo128 = _mm512_castsi512_si128(prod);
        let hi128 = _mm512_extracti32x4_epi32(prod, 1);
        let s_lo = _mm_hadd_epi32(lo128, hi128);
        [
            _mm_extract_epi32(s_lo, 0),
            _mm_extract_epi32(s_lo, 1),
            _mm_extract_epi32(s_lo, 2),
            _mm_extract_epi32(s_lo, 3),
        ]
    };

    let xb2 = _mm512_load_si512(act.b2_s8.as_ptr() as *const __m512i);
    let r2 = eval_limb_sub16(xb2, true);
    let mut out = [r2[0] as i64, r2[1] as i64, r2[2] as i64, r2[3] as i64];
    if act.num_limbs >= 2 {
        let xb1 = _mm512_load_si512(act.b1_u8.as_ptr() as *const __m512i);
        let r1 = eval_limb_sub16(xb1, false);
        for g in 0..4 {
            out[g] = (out[g] << 8) + (r1[g] as i64);
        }
    }
    if act.num_limbs >= 3 {
        let xb0 = _mm512_load_si512(act.b0_u8.as_ptr() as *const __m512i);
        let r0 = eval_limb_sub16(xb0, false);
        for g in 0..4 {
            out[g] = (out[g] << 8) + (r0[g] as i64);
        }
    }
    out
}

/// Register-resident `AVX-512 VNNI`/`VBMI` `2-of-4` sparse `8`-bit (`subfmt 5, 11`) dot product (`0` spills).
///
/// Used by: `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: `avx512_build_swmmac_2of4_vpermt2b_idx`, `avx512_reduce_add_epi32_reg`,
/// `std::arch::x86_64::_mm512_permutex2var_epi8`, and `std::arch::x86_64::_mm512_dpbusd_epi32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi")]
pub(crate) unsafe fn avx512_vnni_swizzled_2of4_iu8_dot_i64(
    va_slice_512: *const u8,
    aux_128: *const u8,
    row_r: usize,
    act: &CpuSlicedActBlock64,
) -> i64 {
    use std::arch::x86_64::*;
    if act.num_limbs == 0 {
        return 0;
    }
    let s0_h0 = std::ptr::read_unaligned(aux_128.add(row_r * 2) as *const u16) as u32;
    let s0_h1 = std::ptr::read_unaligned(aux_128.add(32 + row_r * 2) as *const u16) as u32;
    let s1_h0 = std::ptr::read_unaligned(aux_128.add(64 + row_r * 2) as *const u16) as u32;
    let s1_h1 = std::ptr::read_unaligned(aux_128.add(96 + row_r * 2) as *const u16) as u32;
    let vidx_h0 = s0_h0 | (s0_h1 << 16);
    let vidx_h1 = s1_h0 | (s1_h1 << 16);
    let idx_zmm = avx512_build_swmmac_2of4_vpermt2b_idx(vidx_h0, vidx_h1);

    let r8 = row_r * 8;
    let w0 = std::ptr::read_unaligned(va_slice_512.add(r8) as *const i64);
    let w1 = std::ptr::read_unaligned(va_slice_512.add(128 + r8) as *const i64);
    let w2 = std::ptr::read_unaligned(va_slice_512.add(256 + r8) as *const i64);
    let w3 = std::ptr::read_unaligned(va_slice_512.add(384 + r8) as *const i64);
    let w_s8 = _mm512_setr_epi64(w0, w1, w2, w3, 0, 0, 0, 0);
    let w_u8_p128 = _mm512_maskz_xor_epi32(0x00FF, w_s8, _mm512_set1_epi8(-128i8));
    let bias128 = _mm512_maskz_set1_epi8(0xFFFF_FFFFu64, -128i8);
    let zero = _mm512_setzero_si512();

    let xb2 = _mm512_load_si512(act.b2_s8.as_ptr() as *const __m512i);
    let x_sel2 = _mm512_permutex2var_epi8(xb2, idx_zmm, zero);
    let raw2 = _mm512_dpbusd_epi32(zero, w_u8_p128, x_sel2);
    let bsum2 = _mm512_dpbusd_epi32(zero, bias128, x_sel2);
    let mut acc = avx512_reduce_add_epi32_reg(_mm512_sub_epi32(raw2, bsum2)) as i64;

    if act.num_limbs >= 2 {
        let xb1 = _mm512_load_si512(act.b1_u8.as_ptr() as *const __m512i);
        let x_sel1 = _mm512_permutex2var_epi8(xb1, idx_zmm, zero);
        let d1 = avx512_reduce_add_epi32_reg(_mm512_dpbusd_epi32(zero, x_sel1, w_s8)) as i64;
        acc = (acc << 8) + d1;
    }
    if act.num_limbs >= 3 {
        let xb0 = _mm512_load_si512(act.b0_u8.as_ptr() as *const __m512i);
        let x_sel0 = _mm512_permutex2var_epi8(xb0, idx_zmm, zero);
        let d0 = avx512_reduce_add_epi32_reg(_mm512_dpbusd_epi32(zero, x_sel0, w_s8)) as i64;
        acc = (acc << 8) + d0;
    }
    acc
}

/// Register-resident `AVX-512 VNNI`/`VBMI` `subfmt 21` (`sm_byte + sh_nib`, `1,552` B) row dot product
/// explicitly guarding `e_top == 0`, `+0.0`/`-0.0` (`sh_nib == 0`), `BF16` subnormals (`sh_nib == e_top + 1`),
/// and `15`-octave normals (`1 <= sh_nib <= e_top`) in pure ZMM registers (`0` stack spills!).
///
/// Used by: `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: `avx512_vnni_zmm_byte_limb_dot_i64` and `std::arch::x86_64::_mm_multishift_epi64_epi8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi")]
pub(crate) unsafe fn avx512_vnni_swizzled_subfmt21_dot_i64(
    va_slice_1536: *const u8,
    row_r: usize,
    e_top: u8,
    act: &CpuSlicedActBlock64,
) -> i64 {
    use std::arch::x86_64::*;
    if e_top == 0 || act.num_limbs == 0 {
        return 0;
    }
    let zero = _mm512_setzero_si512();
    let e_top_v = _mm512_set1_epi32(e_top as i32);
    let c7f = _mm512_set1_epi32(0x7F);
    let c80 = _mm512_set1_epi32(0x80);
    let c15 = _mm512_set1_epi32(15);
    let c16 = _mm512_set1_epi32(16);
    let nib_ctrl = _mm_set_epi64x(0x3C38_3430_2C28_2420u64 as i64, 0x1C18_1410_0C08_0400u64 as i64);

    let mut zb2 = zero;
    let mut zb1 = zero;
    let mut zb0 = zero;
    let r8 = row_r * 8;

    macro_rules! unpack_g16 {
        ($g:expr) => {{
            let sm_lo = std::ptr::read_unaligned(va_slice_1536.add($g * 256 + r8) as *const i64);
            let sm_hi =
                std::ptr::read_unaligned(va_slice_1536.add($g * 256 + 128 + r8) as *const i64);
            let sm_128 = _mm_set_epi64x(sm_hi, sm_lo);
            let sm_32 = _mm512_cvtepu8_epi32(sm_128);

            let g_pair = $g >> 1;
            let sub = $g & 1;
            let nw_lo = std::ptr::read_unaligned(
                va_slice_1536.add(1024 + g_pair * 256 + r8 + sub * 4) as *const u32,
            ) as u64;
            let nw_hi = std::ptr::read_unaligned(
                va_slice_1536.add(1024 + g_pair * 256 + 128 + r8 + sub * 4) as *const u32,
            ) as u64;
            let nw64 = _mm_set1_epi64x(((nw_hi << 32) | nw_lo) as i64);
            let sh_128 = _mm_and_si128(_mm_multishift_epi64_epi8(nib_ctrl, nw64), _mm_set1_epi8(0x0F));
            let sh_32 = _mm512_cvtepu8_epi32(sh_128);

            let active_m = _mm512_cmpneq_epi32_mask(sh_32, zero);
            let norm_m = _mm512_cmple_epu32_mask(sh_32, e_top_v);
            let mant = _mm512_and_si512(sm_32, c7f);
            let sig_norm = _mm512_or_si512(mant, c80);
            let sig = _mm512_mask_mov_epi32(mant, norm_m, sig_norm);
            let lsh_norm = _mm512_sub_epi32(c15, sh_32);
            let lsh_sub = _mm512_sub_epi32(c16, sh_32);
            let lsh = _mm512_mask_mov_epi32(lsh_sub, norm_m, lsh_norm);
            let mag = _mm512_maskz_sllv_epi32(active_m, sig, lsh);
            let neg_m = _mm512_test_epi32_mask(sm_32, c80);
            let z = _mm512_mask_sub_epi32(mag, neg_m, zero, mag);

            let b0_128 = _mm512_cvtepi32_epi8(z);
            let b1_128 = _mm512_cvtepi32_epi8(_mm512_srli_epi32(z, 8));
            let b2_128 = _mm512_cvtepi32_epi8(_mm512_srai_epi32(z, 16));
            zb0 = _mm512_inserti32x4(zb0, b0_128, $g);
            zb1 = _mm512_inserti32x4(zb1, b1_128, $g);
            zb2 = _mm512_inserti32x4(zb2, b2_128, $g);
        }};
    }
    unpack_g16!(0);
    unpack_g16!(1);
    unpack_g16!(2);
    unpack_g16!(3);

    let d2 = avx512_vnni_zmm_byte_limb_dot_i64(zb2, true, act);
    let d1 = avx512_vnni_zmm_byte_limb_dot_i64(zb1, false, act);
    let d0 = avx512_vnni_zmm_byte_limb_dot_i64(zb0, false, act);
    (((d2 << 8) + d1) << 8) + d0
}

// ============================================================================
// Stage 5: Multi-Threaded Arbitrary-(M, N, K) GEMMs, Patches, Epilogues & Gather
// ============================================================================

/// Execute multi-threaded arbitrary-`(M, N, K)` floating-point general matrix multiplication across
/// `FP8` (`E4M3`, `E5M2`), `BF16`, IEEE-754 `FP16`, `FP32`, and `FP64`, writing `[N, M]` output `c_out`.
///
/// Mathematical exactness: Evaluates finite rows and activation columns via pure-integer Policy (A)
/// `BFP16`/`BFP24` barrel-shift slicing, `VPERMT2B` + `0xF8` `FP8` unpacking, `_mm512_dpbusd_epi32`
/// integer inner products, `StickyAccI64` / `StickySuperAccU128` accumulation, and single-step integer
/// RNE (`0` float inner loops, `0` `ldexp_f32`), falling back to integer IEEE-754 bit operations on `NaN`/`+-Inf`.
///
/// Used by: `crate::runtime::linear_executor` and `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `CpuCaps::detect`, `decompose_f32_to_int_post_scale`, `CpuPolicyAPrecision::select`,
/// `unpack_elem_to_int`, `cpu_slice_act_elems_block64`, `cpu_vpermt2b_0xf8_e4m3_to_bf16`,
/// `dot_3byte_weight_act_block64`, `StickySuperAccU128::merge`, and `ieee_f32_add_bits_int`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_any_float_gemm_f32(
    w_bytes: &[u8],
    scale_bytes: Option<&[u8]>,
    block_tiers: Option<&[u8]>,
    x_bytes: &[u8],
    c_out: &mut [f32],
    tensor_scale_s2: f32,
    m: usize,
    n: usize,
    k: usize,
    w_dtype: u8,
    x_dtype: u8,
    scale_dtype: u8,
    scale_mode: u32,
    group_size: usize,
    scale_cols: usize,
    active_tier: Option<u8>,
    acc_mode: bool,
) {
    assert!(c_out.len() >= m * n);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        if !acc_mode {
            for v in &mut c_out[..m * n] {
                *v = 0.0;
            }
        }
        return;
    }

    let caps = CpuCaps::detect();
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = caps.has_avx512_vnni();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = {
        let _ = caps;
        false
    };

    let num_blks16 = k.div_ceil(16);
    let num_b64 = k.div_ceil(64);
    let gs = group_size.max(1);
    let s2_ps = decompose_f32_to_int_post_scale(tensor_scale_s2);
    let s2_nonfin = !tensor_scale_s2.is_finite();

    // Pre-unpack and Policy-(A) slice all `N` activation columns (`O(N * K)` once!).
    let prec = CpuPolicyAPrecision::select(
        w_dtype,
        x_dtype,
        BITLOCK_DTYPE_F32,
        true,
        false,
        false,
        scale_mode == 0 && tensor_scale_s2 == 1.0,
    );
    let mut x_col_nonfin = vec![false; n];
    let mut x_sliced: Vec<Vec<Vec<CpuSlicedActBlock64>>> = Vec::with_capacity(n);
    for col in 0..n {
        let mut col_blocks = Vec::with_capacity(num_b64);
        let mut any_nf = false;
        for b64 in 0..num_b64 {
            let mut elems = [UnpackedIntElem::default(); 64];
            for j in 0..64 {
                let kg = b64 * 64 + j;
                if kg < k {
                    let u = unpack_elem_to_int(x_bytes, col * k + kg, x_dtype);
                    if u.nonfin != 0 {
                        any_nf = true;
                    }
                    elems[j] = u;
                }
            }
            let mut slices = Vec::new();
            if !any_nf {
                cpu_slice_act_elems_block64(&elems, prec, true, &mut slices);
            }
            col_blocks.push(slices);
        }
        x_col_nonfin[col] = any_nf;
        x_sliced.push(col_blocks);
    }

    let row_bits: Vec<Vec<u32>> = (0..m)
        .into_par_iter()
        .map(|rg| {
            let mut res_bits = vec![0u32; n];
            let mut w_elems = vec![UnpackedIntElem::default(); k];
            let mut row_active = false;
            let mut row_nonfin = s2_nonfin;

            // Fast `VPERMT2B` + `0xF8` bulk decode when `w_dtype == F8_E4M3` and unscaled!
            if w_dtype == BITLOCK_DTYPE_F8_E4M3 && scale_mode == 0 && block_tiers.is_none() {
                let mut bf16_row = vec![0u16; k];
                cpu_vpermt2b_0xf8_e4m3_to_bf16(
                    &w_bytes[rg * k..(rg + 1) * k],
                    &mut bf16_row,
                );
                let bf_bytes: &[u8] = bytemuck::cast_slice(&bf16_row);
                for kg in 0..k {
                    let u = unpack_elem_to_int(bf_bytes, kg, BITLOCK_DTYPE_BF16);
                    if u.nonfin != 0 {
                        row_nonfin = true;
                    }
                    if u.sig != 0 {
                        row_active = true;
                    }
                    w_elems[kg] = u;
                }
            } else {
                for kg in 0..k {
                    let blk_idx = rg * num_blks16 + (kg >> 4);
                    if !cpu_block_matches_tier(block_tiers, active_tier, blk_idx) {
                        continue;
                    }
                    let mut u = unpack_elem_to_int(w_bytes, rg * k + kg, w_dtype);
                    if let Some(sbytes) = scale_bytes {
                        if scale_mode != 0 {
                            let s_idx = match scale_mode {
                                2 => rg,
                                3 | 4 | 5 => blk_idx,
                                8 => {
                                    let bn = if (gs >> 16) != 0 { gs >> 16 } else { gs & 0xFFFF };
                                    let bk = (gs & 0xFFFF).max(1);
                                    (rg / bn.max(1)) * scale_cols + (kg / bk)
                                }
                                9 => rg * scale_cols + (kg / (gs & 0xFFFF).max(1)),
                                10 => (kg / (gs & 0xFFFF).max(1)) * m + rg,
                                _ => 0,
                            };
                            let su = unpack_elem_to_int(sbytes, s_idx, scale_dtype);
                            if su.nonfin != 0 || u.nonfin != 0 {
                                row_nonfin = true;
                            } else if u.sig != 0 && su.sig != 0 {
                                let (ph, pl) = mul_u64_u64_to_u128_pair(u.sig, su.sig);
                                let acc128 = StickySuperAccU128 {
                                    sign: u.sign ^ su.sign,
                                    hi: ph,
                                    lo: pl,
                                    exp2: u.exp2 + su.exp2,
                                }
                                .to_sticky_i64();
                                u = UnpackedIntElem {
                                    sign: u32::from(acc128.acc < 0),
                                    sig: acc128.acc.unsigned_abs(),
                                    exp2: acc128.exp2,
                                    nonfin: 0,
                                };
                            } else {
                                u = UnpackedIntElem::default();
                            }
                        }
                    }
                    if u.nonfin != 0 {
                        row_nonfin = true;
                    }
                    if u.sig != 0 {
                        row_active = true;
                    }
                    w_elems[kg] = u;
                }
            }

            if !row_active && !row_nonfin {
                return res_bits;
            }

            // Peel each 64-weight block of `w_elems` into exact `<= 22`-bit `3`-byte `(b2_s8, b1_u8, b0_u8)`
            // windows once per row so `AVX-512 VNNI` evaluates across all `N` token columns!
            let mut w_windows_per_b64: Vec<Vec<([i8; 64], [u8; 64], [u8; 64], i32)>> =
                Vec::with_capacity(num_b64);
            if !row_nonfin {
                let mut tmp_slices = Vec::new();
                for b64 in 0..num_b64 {
                    let mut blk_e = [UnpackedIntElem::default(); 64];
                    for j in 0..64 {
                        if b64 * 64 + j < k {
                            blk_e[j] = w_elems[b64 * 64 + j];
                        }
                    }
                    cpu_slice_act_elems_block64(
                        &blk_e,
                        CpuPolicyAPrecision::Bfp24StickyU128,
                        true,
                        &mut tmp_slices,
                    );
                    let mut wins = Vec::with_capacity(tmp_slices.len());
                    for s in &tmp_slices {
                        if s.num_limbs == 2 {
                            wins.push((s.b2_s8, s.b1_u8, [0u8; 64], s.exp_x - 8));
                        } else if s.num_limbs == 3 {
                            wins.push((s.b2_s8, s.b1_u8, s.b0_u8, s.exp_x));
                        }
                    }
                    w_windows_per_b64.push(wins);
                }
            }

            for col_n in 0..n {
                if row_nonfin || x_col_nonfin[col_n] {
                    // Integer IEEE-754 bit-exact fallback for `NaN`/`+-Inf` inputs (`0` float ops).
                    let mut acc_b = 0u32;
                    let s2_b = tensor_scale_s2.to_bits();
                    for kg in 0..k {
                        let blk_idx = rg * num_blks16 + (kg >> 4);
                        if !cpu_block_matches_tier(block_tiers, active_tier, blk_idx) {
                            continue;
                        }
                        let mut wb = decode_float_elem_f32(w_bytes, rg * k + kg, w_dtype).to_bits();
                        wb = ieee_f32_mul_bits_int(wb, s2_b);
                        if let Some(sbytes) = scale_bytes {
                            if scale_mode != 0 {
                                let s_idx = match scale_mode {
                                    2 => rg,
                                    3 | 4 | 5 => blk_idx,
                                    8 => {
                                        let bn =
                                            if (gs >> 16) != 0 { gs >> 16 } else { gs & 0xFFFF };
                                        let bk = (gs & 0xFFFF).max(1);
                                        (rg / bn.max(1)) * scale_cols + (kg / bk)
                                    }
                                    9 => rg * scale_cols + (kg / (gs & 0xFFFF).max(1)),
                                    10 => (kg / (gs & 0xFFFF).max(1)) * m + rg,
                                    _ => 0,
                                };
                                let sb = decode_scale_f32(sbytes, s_idx, scale_dtype).to_bits();
                                wb = ieee_f32_mul_bits_int(wb, sb);
                            }
                        }
                        let xb =
                            decode_float_elem_f32(x_bytes, col_n * k + kg, x_dtype).to_bits();
                        acc_b = ieee_f32_add_bits_int(acc_b, ieee_f32_mul_bits_int(wb, xb));
                    }
                    res_bits[col_n] = acc_b;
                    continue;
                }

                let mut super_acc = StickySuperAccU128::zero();
                for b64 in 0..num_b64 {
                    let x_slices = &x_sliced[col_n][b64];
                    if x_slices.is_empty() {
                        continue;
                    }
                    for &(ref wb2, ref wb1, ref wb0, w_exp) in &w_windows_per_b64[b64] {
                        for xs in x_slices {
                            let dot24 = dot_3byte_weight_act_block64(wb2, wb1, wb0, xs, use_avx512);
                            if dot24 != 0 {
                                super_acc = super_acc
                                    .merge(StickySuperAccU128::from_i64(dot24, w_exp + xs.exp_x));
                            }
                        }
                    }
                }
                res_bits[col_n] = super_acc.apply_post_scale_u128(s2_ps).to_f32_bits();
            }
            res_bits
        })
        .collect();

    for rg in 0..m {
        for col_n in 0..n {
            let vb = row_bits[rg][col_n];
            let dst = &mut c_out[col_n * m + rg];
            if acc_mode {
                *dst = f32::from_bits(ieee_f32_add_bits_int((*dst).to_bits(), vb));
            } else {
                *dst = f32::from_bits(vb);
            }
        }
    }
}

/// Compute the `64`-element integer dot product between one `8`-bit weight limb `wb` (`signed i8` or
/// `unsigned u8`) and `act` (`1..=3` limbs) using `AVX-512 VNNI` or bit-identical scalar integer math.
///
/// Used by: `dot_3byte_weight_act_block64`, `cpu_any_int_fp4_gemm_f32`, and
/// `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: `avx512_vnni_zmm_byte_limb_dot_i64`.
#[inline]
pub(crate) fn dot_1byte_weight_act_block64(
    wb: &[u8; 64],
    w_is_signed: bool,
    act: &CpuSlicedActBlock64,
    use_avx512: bool,
) -> i64 {
    if act.num_limbs == 0 {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
        return unsafe {
            let w_raw = std::arch::x86_64::_mm512_loadu_si512(
                wb.as_ptr() as *const std::arch::x86_64::__m512i
            );
            avx512_vnni_zmm_byte_limb_dot_i64(w_raw, w_is_signed, act)
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx512;

    let mut d2 = 0i64;
    for j in 0..64 {
        let wv = if w_is_signed {
            (wb[j] as i8) as i64
        } else {
            wb[j] as i64
        };
        d2 += wv * (act.b2_s8[j] as i64);
    }
    if act.num_limbs == 1 {
        return d2;
    }
    let mut d1 = 0i64;
    for j in 0..64 {
        let wv = if w_is_signed {
            (wb[j] as i8) as i64
        } else {
            wb[j] as i64
        };
        d1 += wv * (act.b1_u8[j] as i64);
    }
    let comb2 = (d2 << 8) + d1;
    if act.num_limbs == 2 {
        return comb2;
    }
    let mut d0 = 0i64;
    for j in 0..64 {
        let wv = if w_is_signed {
            (wb[j] as i8) as i64
        } else {
            wb[j] as i64
        };
        d0 += wv * (act.b0_u8[j] as i64);
    }
    (comb2 << 8) + d0
}

/// Compute the `64`-element Horner-combined integer dot product between `3`-limb `24`-bit weight bytes
/// `(wb2_s8, wb1_u8, wb0_u8)` and `act` (`1..=3` limbs).
///
/// Used by: `cpu_any_float_gemm_f32`, `cpu_any_int_fp4_gemm_f32`, `cpu_any_dual_int4_gemm_f32`, and
/// `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: `dot_1byte_weight_act_block64`.
#[inline]
pub(crate) fn dot_3byte_weight_act_block64(
    wb2_s8: &[i8; 64],
    wb1_u8: &[u8; 64],
    wb0_u8: &[u8; 64],
    act: &CpuSlicedActBlock64,
    use_avx512: bool,
) -> i64 {
    if act.num_limbs == 0 {
        return 0;
    }
    let wb2_u8: &[u8; 64] = unsafe { &*(wb2_s8 as *const [i8; 64] as *const [u8; 64]) };
    let d2 = dot_1byte_weight_act_block64(wb2_u8, true, act, use_avx512);
    let d1 = dot_1byte_weight_act_block64(wb1_u8, false, act, use_avx512);
    let d0 = dot_1byte_weight_act_block64(wb0_u8, false, act, use_avx512);
    (((d2 << 8) + d1) << 8) + d0
}

/// Execute multi-threaded pure IEEE-754 `FP64` arbitrary-`(M, N, K)` matrix multiplication without `FP32`
/// mantissa truncation, writing `[N, M]` row-major output `c_out[col_n * m + row_m]`.
///
/// Used by: `crate::runtime::linear_executor`.
/// Calls: `cpu_block_matches_tier`, `decode_float_elem_f64`, and `decode_scale_f64`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_any_float_gemm_f64(
    w_bytes: &[u8],
    scale_bytes: Option<&[u8]>,
    block_tiers: Option<&[u8]>,
    x_bytes: &[u8],
    c_out: &mut [f64],
    tensor_scale_s2: f64,
    m: usize,
    n: usize,
    k: usize,
    w_dtype: u8,
    x_dtype: u8,
    scale_dtype: u8,
    scale_mode: u32,
    group_size: usize,
    scale_cols: usize,
    active_tier: Option<u8>,
    acc_mode: bool,
) {
    assert!(c_out.len() >= m * n);
    let num_blks16 = k.div_ceil(16);
    let gs = group_size.max(1);
    let row_outputs: Vec<Vec<f64>> = (0..m)
        .into_par_iter()
        .map(|rg| {
            let mut row_res = vec![0.0f64; n];
            let mut w_row = vec![0.0f64; k];
            let mut active = false;
            for kg in 0..k {
                let blk_idx = rg * num_blks16 + (kg >> 4);
                if !cpu_block_matches_tier(block_tiers, active_tier, blk_idx) {
                    continue;
                }
                active = true;
                let wv = decode_float_elem_f64(w_bytes, rg * k + kg, w_dtype);
                let mut sc = tensor_scale_s2;
                if let Some(sbytes) = scale_bytes {
                    if scale_mode != 0 {
                        let s_idx = match scale_mode {
                            2 => rg,
                            3 | 4 | 5 => blk_idx,
                            8 => {
                                let bn = if (gs >> 16) != 0 { gs >> 16 } else { gs & 0xFFFF };
                                let bk = (gs & 0xFFFF).max(1);
                                (rg / bn.max(1)) * scale_cols + (kg / bk)
                            }
                            9 => rg * scale_cols + (kg / (gs & 0xFFFF).max(1)),
                            10 => (kg / (gs & 0xFFFF).max(1)) * m + rg,
                            _ => 0,
                        };
                        sc *= decode_scale_f64(sbytes, s_idx, scale_dtype);
                    }
                }
                w_row[kg] = wv * sc;
            }
            if !active {
                return row_res;
            }
            for col_n in 0..n {
                let mut acc = 0.0f64;
                for kg in 0..k {
                    acc += w_row[kg] * decode_float_elem_f64(x_bytes, col_n * k + kg, x_dtype);
                }
                row_res[col_n] = acc;
            }
            row_res
        })
        .collect();

    for rg in 0..m {
        for col_n in 0..n {
            let dst = &mut c_out[col_n * m + rg];
            if acc_mode {
                *dst += row_outputs[rg][col_n];
            } else {
                *dst = row_outputs[rg][col_n];
            }
        }
    }
}

/// Execute multi-threaded arbitrary-`(M, N, K)` general matrix multiplication over quantized integer and
/// 4-bit micro-scaled weights (`INT8`, `U8`, `INT4`, `U4`, `NVFP4` `E2M1`, `NF4`), including `GPTQ`/`AWQ`
/// asymmetric `qzeros` and `g_idx` column permutations, using pure-integer Zen 4 `AVX-512 VNNI`/`VBMI`
/// (`+12` `NVFP4`, `+8` `INT4`, `+128` `INT8` unsigned bias hoisting + `eo128` `128`-bit lanes +
/// Policy (A) `BFP16`/`BFP24` slicing + `StickyAccI64`/`StickySuperAccU128` `(sig24, exp2)` single-step RNE).
///
/// Used by: `crate::runtime::linear_executor` and `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `CpuCaps::detect`, `decompose_f32_to_int_post_scale`, `CpuPolicyAPrecision::select`,
/// `unpack_elem_to_int`, `cpu_slice_act_elems_block64`, `dot_1byte_weight_act_block64`,
/// `dot_u8_biased_sub16_act_block64`, `dot_3byte_weight_act_block64`, and
/// `StickySuperAccU128::from_i64_scaled_post`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_any_int_fp4_gemm_f32(
    w_bytes: &[u8],
    scale_bytes: Option<&[u8]>,
    qzeros_bytes: Option<&[u8]>,
    g_idx_u32: Option<&[u32]>,
    block_tiers: Option<&[u8]>,
    x_bytes: &[u8],
    c_out: &mut [f32],
    tensor_scale_s2: f32,
    m: usize,
    n: usize,
    k: usize,
    w_dtype: u8,
    x_dtype: u8,
    scale_dtype: u8,
    zero_dtype: u8,
    scale_mode: u32,
    group_size: usize,
    scale_cols: usize,
    active_tier: Option<u8>,
    acc_mode: bool,
    gptq_v1_plus_one: bool,
    qweight_k_major_gptq: bool,
) {
    assert!(c_out.len() >= m * n);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        if !acc_mode {
            for v in &mut c_out[..m * n] {
                *v = 0.0;
            }
        }
        return;
    }

    let caps = CpuCaps::detect();
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = caps.has_avx512_vnni();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = {
        let _ = caps;
        false
    };

    let num_blks16 = k.div_ceil(16);
    let num_b64 = k.div_ceil(64);
    let gs = group_size.max(1);
    let s2_ps = decompose_f32_to_int_post_scale(tensor_scale_s2);
    let s2_nonfin = !tensor_scale_s2.is_finite();

    let keep_i8_act_prec = matches!(w_dtype, BITLOCK_DTYPE_I8 | BITLOCK_DTYPE_U8)
        && !matches!(x_dtype, BITLOCK_DTYPE_F32 | BITLOCK_DTYPE_F64);
    let prec = CpuPolicyAPrecision::select(
        w_dtype,
        x_dtype,
        if keep_i8_act_prec {
            x_dtype
        } else {
            BITLOCK_DTYPE_F32
        },
        if keep_i8_act_prec {
            qzeros_bytes.is_some()
        } else {
            true
        },
        qzeros_bytes.is_some(),
        false,
        scale_mode == 0 && tensor_scale_s2 == 1.0,
    );
    let slice_strict_multi = !(keep_i8_act_prec
        && matches!(x_dtype, BITLOCK_DTYPE_BF16 | BITLOCK_DTYPE_F16)
        && qzeros_bytes.is_none());
    let mut x_col_nonfin = vec![false; n];
    let mut x_sliced: Vec<Vec<Vec<CpuSlicedActBlock64>>> = Vec::with_capacity(n);
    for col in 0..n {
        let mut col_blocks = Vec::with_capacity(num_b64);
        let mut any_nf = false;
        for b64 in 0..num_b64 {
            let mut elems = [UnpackedIntElem::default(); 64];
            for j in 0..64 {
                let kg = b64 * 64 + j;
                if kg < k {
                    let u = unpack_elem_to_int(x_bytes, col * k + kg, x_dtype);
                    if u.nonfin != 0 {
                        any_nf = true;
                    }
                    elems[j] = u;
                }
            }
            let mut slices = Vec::new();
            if !any_nf {
                cpu_slice_act_elems_block64(&elems, prec, slice_strict_multi, &mut slices);
            }
            col_blocks.push(slices);
        }
        x_col_nonfin[col] = any_nf;
        x_sliced.push(col_blocks);
    }

    let can_direct_vnni_4b_or_8b = !qweight_k_major_gptq
        && qzeros_bytes.is_none()
        && g_idx_u32.is_none()
        && block_tiers.is_none()
        && matches!(
            w_dtype,
            BITLOCK_DTYPE_I8
                | BITLOCK_DTYPE_U8
                | BITLOCK_DTYPE_I4_PACKED
                | BITLOCK_DTYPE_U4_PACKED
                | BITLOCK_DTYPE_NVFP4
        )
        && matches!(scale_mode, 0 | 2 | 3 | 4 | 5);

    let row_bits: Vec<Vec<u32>> = (0..m)
        .into_par_iter()
        .map(|rg| {
            let mut res_bits = vec![0u32; n];

            // Fast pure-integer `AVX-512 VNNI` `+12`/`+8`/`+128` bias-hoist path!
            if can_direct_vnni_4b_or_8b && !s2_nonfin {
                let mut scale_nonfin = false;
                let mut blk16_ps = vec![
                    BitLockIntPostScale {
                        sig24_u32: 1 << 23,
                        exp2_i16: 1,
                        flags_u16: BITLOCK_POST_SCALE_FLAG_POW2,
                    };
                    num_blks16
                ];
                if let Some(sbytes) = scale_bytes {
                    if scale_mode != 0 {
                        for b16 in 0..num_blks16 {
                            let s_idx = if scale_mode == 2 {
                                rg
                            } else {
                                rg * num_blks16 + b16
                            };
                            let sf = decode_scale_f32(sbytes, s_idx, scale_dtype);
                            if !sf.is_finite() {
                                scale_nonfin = true;
                                break;
                            }
                            blk16_ps[b16] = decompose_f32_to_int_post_scale(sf);
                        }
                    }
                }

                if !scale_nonfin {
                    let e2m1_exp_adj = if w_dtype == BITLOCK_DTYPE_NVFP4 { -1 } else { 0 };
                    for col_n in 0..n {
                        if x_col_nonfin[col_n] {
                            break;
                        }
                        let mut super_acc = StickySuperAccU128::zero();
                        for b64 in 0..num_b64 {
                            let x_slices = &x_sliced[col_n][b64];
                            if x_slices.is_empty() {
                                continue;
                            }
                            if scale_mode == 0 || scale_mode == 2 {
                                let row_ps = blk16_ps[0];
                                let mut w_byte_64 = [0u8; 64];
                                let w_signed = match w_dtype {
                                    BITLOCK_DTYPE_I8 => {
                                        for j in 0..64 {
                                            if b64 * 64 + j < k {
                                                w_byte_64[j] = w_bytes[rg * k + b64 * 64 + j];
                                            }
                                        }
                                        true
                                    }
                                    BITLOCK_DTYPE_U8 => {
                                        for j in 0..64 {
                                            if b64 * 64 + j < k {
                                                w_byte_64[j] = w_bytes[rg * k + b64 * 64 + j];
                                            }
                                        }
                                        false
                                    }
                                    BITLOCK_DTYPE_NVFP4 => {
                                        for j in 0..64 {
                                            let kg = b64 * 64 + j;
                                            if kg < k {
                                                let elem = rg * k + kg;
                                                let nib =
                                                    (w_bytes[elem >> 1] >> ((elem & 1) * 4)) & 0xF;
                                                w_byte_64[j] = LUT_E2M1_2X_I8[nib as usize] as u8;
                                            }
                                        }
                                        true
                                    }
                                    BITLOCK_DTYPE_U4_PACKED => {
                                        for j in 0..64 {
                                            let kg = b64 * 64 + j;
                                            if kg < k {
                                                let elem = rg * k + kg;
                                                w_byte_64[j] =
                                                    (w_bytes[elem >> 1] >> ((elem & 1) * 4)) & 0xF;
                                            }
                                        }
                                        false
                                    }
                                    _ => {
                                        for j in 0..64 {
                                            let kg = b64 * 64 + j;
                                            if kg < k {
                                                let elem = rg * k + kg;
                                                let nib =
                                                    (w_bytes[elem >> 1] >> ((elem & 1) * 4)) & 0xF;
                                                w_byte_64[j] = sign_extend_i4(nib) as i8 as u8;
                                            }
                                        }
                                        true
                                    }
                                };
                                for xs in x_slices {
                                    let d = dot_1byte_weight_act_block64(
                                        &w_byte_64, w_signed, xs, use_avx512,
                                    );
                                    if d != 0 {
                                        super_acc = super_acc.merge(
                                            StickySuperAccU128::from_i64_scaled_post(
                                                d,
                                                xs.exp_x + e2m1_exp_adj,
                                                row_ps,
                                            ),
                                        );
                                    }
                                }
                            } else {
                                // Per-16-element subblock scales (`scale_mode in 3..=5`):
                                // evaluate all 4 subblocks per `VPDPBUSD` via 4x128 lane reduction!
                                let mut w_u8_64 = [0u8; 64];
                                let bias: i64 = match w_dtype {
                                    BITLOCK_DTYPE_I8 => {
                                        for j in 0..64 {
                                            if b64 * 64 + j < k {
                                                w_u8_64[j] = w_bytes[rg * k + b64 * 64 + j] ^ 0x80;
                                            } else {
                                                w_u8_64[j] = 0x80;
                                            }
                                        }
                                        128
                                    }
                                    BITLOCK_DTYPE_U8 => {
                                        for j in 0..64 {
                                            if b64 * 64 + j < k {
                                                w_u8_64[j] = w_bytes[rg * k + b64 * 64 + j];
                                            }
                                        }
                                        0
                                    }
                                    BITLOCK_DTYPE_NVFP4 => {
                                        for j in 0..64 {
                                            let kg = b64 * 64 + j;
                                            if kg < k {
                                                let elem = rg * k + kg;
                                                let nib =
                                                    (w_bytes[elem >> 1] >> ((elem & 1) * 4)) & 0xF;
                                                w_u8_64[j] = LUT_E2M1_2X_PLUS12_U8[nib as usize];
                                            } else {
                                                w_u8_64[j] = 12;
                                            }
                                        }
                                        12
                                    }
                                    BITLOCK_DTYPE_U4_PACKED => {
                                        for j in 0..64 {
                                            let kg = b64 * 64 + j;
                                            if kg < k {
                                                let elem = rg * k + kg;
                                                w_u8_64[j] =
                                                    (w_bytes[elem >> 1] >> ((elem & 1) * 4)) & 0xF;
                                            }
                                        }
                                        0
                                    }
                                    _ => {
                                        for j in 0..64 {
                                            let kg = b64 * 64 + j;
                                            if kg < k {
                                                let elem = rg * k + kg;
                                                let nib =
                                                    (w_bytes[elem >> 1] >> ((elem & 1) * 4)) & 0xF;
                                                w_u8_64[j] = nib ^ 8;
                                            } else {
                                                w_u8_64[j] = 8;
                                            }
                                        }
                                        8
                                    }
                                };
                                for xs in x_slices {
                                    let sub_dots = dot_u8_biased_sub16_act_block64(
                                        &w_u8_64, bias, xs, use_avx512,
                                    );
                                    for sb in 0..4 {
                                        let b16 = b64 * 4 + sb;
                                        if b16 < num_blks16 && sub_dots[sb] != 0 {
                                            super_acc = super_acc.merge(
                                                StickySuperAccU128::from_i64_scaled_post(
                                                    sub_dots[sb],
                                                    xs.exp_x + e2m1_exp_adj,
                                                    blk16_ps[b16],
                                                ),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        res_bits[col_n] = super_acc.apply_post_scale_u128(s2_ps).to_f32_bits();
                    }
                    if x_col_nonfin.iter().all(|&nf| !nf) {
                        return res_bits;
                    }
                }
            }

            // General `GPTQ`/`AWQ` (`qzeros`, `g_idx`, `k_major`) or `NF4` integer-window path:
            let mut w_elems = vec![UnpackedIntElem::default(); k];
            let mut row_active = false;
            let mut row_nonfin = s2_nonfin;

            for kg in 0..k {
                let blk_idx = rg * num_blks16 + (kg >> 4);
                if !cpu_block_matches_tier(block_tiers, active_tier, blk_idx) {
                    continue;
                }
                let g_col = match g_idx_u32 {
                    Some(g) => g[kg] as usize,
                    None => kg / gs,
                };
                let mut zp_i = 0i32;
                if let Some(zb) = qzeros_bytes {
                    if zero_dtype != BITLOCK_DTYPE_AUTO {
                        zp_i = if scale_mode == 10 || gptq_v1_plus_one {
                            let m8 = m.div_ceil(8);
                            let word = read_u32_le(zb, g_col * m8 + (rg >> 3));
                            ((word >> ((rg & 7) * 4)) & 0xF) as i32
                        } else {
                            let z_idx = if scale_mode == 2 {
                                rg
                            } else {
                                rg * scale_cols + g_col
                            };
                            decode_int_fp4_elem_f32(zb, z_idx, zero_dtype) as i32
                        };
                        if gptq_v1_plus_one {
                            zp_i += 1;
                        }
                    }
                }

                let mut u = if qweight_k_major_gptq {
                    let w = read_u32_le(w_bytes, (kg >> 3) * m + rg);
                    let nib = ((w >> ((kg & 7) * 4)) & 0xF) as u8;
                    let q_raw = if w_dtype == BITLOCK_DTYPE_I4_PACKED {
                        sign_extend_i4(nib)
                    } else {
                        nib as i32
                    };
                    let q = q_raw - zp_i;
                    UnpackedIntElem {
                        sign: u32::from(q < 0),
                        sig: q.unsigned_abs() as u64,
                        exp2: 0,
                        nonfin: 0,
                    }
                } else if w_dtype == BITLOCK_DTYPE_NF4 {
                    let b = w_bytes.get((rg * k + kg) >> 1).copied().unwrap_or(0);
                    let nib = ((b >> (((rg * k + kg) & 1) * 4)) & 0xF) as usize;
                    let vf = LUT_NF4_QLORA_F32[nib] - (zp_i as f32);
                    unpack_elem_to_int(&vf.to_le_bytes(), 0, BITLOCK_DTYPE_F32)
                } else if w_dtype == BITLOCK_DTYPE_NVFP4 {
                    let elem = rg * k + kg;
                    let nib = (w_bytes.get(elem >> 1).copied().unwrap_or(0) >> ((elem & 1) * 4)) & 0xF;
                    let v2 = (LUT_E2M1_2X_I8[nib as usize] as i32) - 2 * zp_i;
                    UnpackedIntElem {
                        sign: u32::from(v2 < 0),
                        sig: v2.unsigned_abs() as u64,
                        exp2: -1,
                        nonfin: 0,
                    }
                } else {
                    let q_raw = match w_dtype {
                        BITLOCK_DTYPE_I8 => (w_bytes[rg * k + kg] as i8) as i32,
                        BITLOCK_DTYPE_U8 => w_bytes[rg * k + kg] as i32,
                        BITLOCK_DTYPE_I4_PACKED => {
                            let elem = rg * k + kg;
                            sign_extend_i4((w_bytes[elem >> 1] >> ((elem & 1) * 4)) & 0xF)
                        }
                        BITLOCK_DTYPE_U4_PACKED => {
                            let elem = rg * k + kg;
                            ((w_bytes[elem >> 1] >> ((elem & 1) * 4)) & 0xF) as i32
                        }
                        BITLOCK_DTYPE_I32 => read_u32_le(w_bytes, rg * k + kg) as i32,
                        _ => 0,
                    };
                    let q = q_raw - zp_i;
                    UnpackedIntElem {
                        sign: u32::from(q < 0),
                        sig: q.unsigned_abs() as u64,
                        exp2: 0,
                        nonfin: 0,
                    }
                };

                if let Some(sbytes) = scale_bytes {
                    if scale_mode != 0 {
                        let s_idx = match scale_mode {
                            2 => rg,
                            3 | 4 | 5 => blk_idx,
                            8 => (rg / gs) * scale_cols + g_col,
                            9 => rg * scale_cols + g_col,
                            10 => g_col * m + rg,
                            _ => 0,
                        };
                        let su = unpack_elem_to_int(sbytes, s_idx, scale_dtype);
                        if su.nonfin != 0 || u.nonfin != 0 {
                            row_nonfin = true;
                        } else if u.sig != 0 && su.sig != 0 {
                            let (ph, pl) = mul_u64_u64_to_u128_pair(u.sig, su.sig);
                            let acc128 = StickySuperAccU128 {
                                sign: u.sign ^ su.sign,
                                hi: ph,
                                lo: pl,
                                exp2: u.exp2 + su.exp2,
                            }
                            .to_sticky_i64();
                            u = UnpackedIntElem {
                                sign: u32::from(acc128.acc < 0),
                                sig: acc128.acc.unsigned_abs(),
                                exp2: acc128.exp2,
                                nonfin: 0,
                            };
                        } else {
                            u = UnpackedIntElem::default();
                        }
                    }
                }
                if u.nonfin != 0 {
                    row_nonfin = true;
                }
                if u.sig != 0 {
                    row_active = true;
                }
                w_elems[kg] = u;
            }

            if !row_active && !row_nonfin {
                return res_bits;
            }

            let mut w_windows_per_b64: Vec<Vec<([i8; 64], [u8; 64], [u8; 64], i32)>> =
                Vec::with_capacity(num_b64);
            if !row_nonfin {
                let mut tmp_slices = Vec::new();
                for b64 in 0..num_b64 {
                    let mut blk_e = [UnpackedIntElem::default(); 64];
                    for j in 0..64 {
                        if b64 * 64 + j < k {
                            blk_e[j] = w_elems[b64 * 64 + j];
                        }
                    }
                    cpu_slice_act_elems_block64(
                        &blk_e,
                        CpuPolicyAPrecision::Bfp24StickyU128,
                        true,
                        &mut tmp_slices,
                    );
                    let mut wins = Vec::with_capacity(tmp_slices.len());
                    for s in &tmp_slices {
                        if s.num_limbs == 2 {
                            wins.push((s.b2_s8, s.b1_u8, [0u8; 64], s.exp_x - 8));
                        } else if s.num_limbs == 3 {
                            wins.push((s.b2_s8, s.b1_u8, s.b0_u8, s.exp_x));
                        }
                    }
                    w_windows_per_b64.push(wins);
                }
            }

            for col_n in 0..n {
                if row_nonfin || x_col_nonfin[col_n] {
                    let mut acc_b = 0u32;
                    for kg in 0..k {
                        let blk_idx = rg * num_blks16 + (kg >> 4);
                        if !cpu_block_matches_tier(block_tiers, active_tier, blk_idx) {
                            continue;
                        }
                        let wb = decode_int_fp4_elem_f32(w_bytes, rg * k + kg, w_dtype).to_bits();
                        let sb = tensor_scale_s2.to_bits();
                        let wsb = ieee_f32_mul_bits_int(wb, sb);
                        let xb =
                            decode_float_elem_f32(x_bytes, col_n * k + kg, x_dtype).to_bits();
                        acc_b = ieee_f32_add_bits_int(acc_b, ieee_f32_mul_bits_int(wsb, xb));
                    }
                    res_bits[col_n] = acc_b;
                    continue;
                }

                let mut super_acc = StickySuperAccU128::zero();
                for b64 in 0..num_b64 {
                    let x_slices = &x_sliced[col_n][b64];
                    if x_slices.is_empty() {
                        continue;
                    }
                    for &(ref wb2, ref wb1, ref wb0, w_exp) in &w_windows_per_b64[b64] {
                        for xs in x_slices {
                            let dot24 = dot_3byte_weight_act_block64(wb2, wb1, wb0, xs, use_avx512);
                            if dot24 != 0 {
                                super_acc = super_acc
                                    .merge(StickySuperAccU128::from_i64(dot24, w_exp + xs.exp_x));
                            }
                        }
                    }
                }
                res_bits[col_n] = super_acc.apply_post_scale_u128(s2_ps).to_f32_bits();
            }
            res_bits
        })
        .collect();

    for rg in 0..m {
        for col_n in 0..n {
            let vb = row_bits[rg][col_n];
            let dst = &mut c_out[col_n * m + rg];
            if acc_mode {
                *dst = f32::from_bits(ieee_f32_add_bits_int((*dst).to_bits(), vb));
            } else {
                *dst = f32::from_bits(vb);
            }
        }
    }
}

/// Compute four `16`-element sub-block integer dot products between unsigned `+bias`-shifted `w_u8_64`
/// and `act` (`1..=3` limbs), subtracting `bias * act.sum_sub16_q_x[sb]`.
///
/// Used by: `cpu_any_int_fp4_gemm_f32`.
/// Calls: `avx512_vnni_u8_biased_sub16_act_block64`.
#[inline]
fn dot_u8_biased_sub16_act_block64(
    w_u8_64: &[u8; 64],
    bias: i64,
    act: &CpuSlicedActBlock64,
    use_avx512: bool,
) -> [i64; 4] {
    if act.num_limbs == 0 {
        return [0; 4];
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
        return unsafe { avx512_vnni_u8_biased_sub16_act_block64(w_u8_64, bias, act) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx512;

    let mut out = [0i64; 4];
    for sb in 0..4 {
        let mut raw = 0i64;
        for j in 0..16 {
            let idx = sb * 16 + j;
            let u = w_u8_64[idx] as i64;
            let q = match act.num_limbs {
                1 => act.b2_s8[idx] as i64,
                2 => ((act.b2_s8[idx] as i64) << 8) | (act.b1_u8[idx] as i64),
                _ => {
                    ((act.b2_s8[idx] as i64) << 16)
                        | ((act.b1_u8[idx] as i64) << 8)
                        | (act.b0_u8[idx] as i64)
                }
            };
            raw += u * q;
        }
        out[sb] = raw - bias * act.sum_sub16_q_x[sb];
    }
    out
}

/// Register-resident `AVX-512 VNNI` microkernel computing four `16`-element sub-block integer dot
/// products between unsigned `+bias`-shifted `w_u8_64` and `act` (`1..=3` limbs, `0` stack spills).
///
/// Used by: `dot_u8_biased_sub16_act_block64`.
/// Calls: `avx512_reduce_4x128_epi32_reg` and `std::arch::x86_64::_mm512_dpbusd_epi32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi")]
unsafe fn avx512_vnni_u8_biased_sub16_act_block64(
    w_u8_64: &[u8; 64],
    bias: i64,
    act: &CpuSlicedActBlock64,
) -> [i64; 4] {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let w_u8 = _mm512_loadu_si512(w_u8_64.as_ptr() as *const __m512i);
    let xb2 = _mm512_load_si512(act.b2_s8.as_ptr() as *const __m512i);
    let r2 = avx512_reduce_4x128_epi32_reg(_mm512_dpbusd_epi32(zero, w_u8, xb2));
    if bias == 128 {
        // `w_u8 = w_s8 ^ 0x80`: use signed `w_s8 = w_u8 ^ 0x80` directly against `b1_u8` / `b0_u8`!
        let w_s8 = _mm512_xor_si512(w_u8, _mm512_set1_epi8(-128i8));
        let mut out = [
            (r2[0] as i64) - 128 * (act.sum_sub16_b2[0] as i64),
            (r2[1] as i64) - 128 * (act.sum_sub16_b2[1] as i64),
            (r2[2] as i64) - 128 * (act.sum_sub16_b2[2] as i64),
            (r2[3] as i64) - 128 * (act.sum_sub16_b2[3] as i64),
        ];
        if act.num_limbs >= 2 {
            let xb1 = _mm512_load_si512(act.b1_u8.as_ptr() as *const __m512i);
            let r1 = avx512_reduce_4x128_epi32_reg(_mm512_dpbusd_epi32(zero, xb1, w_s8));
            for sb in 0..4 {
                out[sb] = (out[sb] << 8) + (r1[sb] as i64);
            }
        }
        if act.num_limbs >= 3 {
            let xb0 = _mm512_load_si512(act.b0_u8.as_ptr() as *const __m512i);
            let r0 = avx512_reduce_4x128_epi32_reg(_mm512_dpbusd_epi32(zero, xb0, w_s8));
            for sb in 0..4 {
                out[sb] = (out[sb] << 8) + (r0[sb] as i64);
            }
        }
        return out;
    }
    let mut raw = [r2[0] as i64, r2[1] as i64, r2[2] as i64, r2[3] as i64];
    if act.num_limbs >= 2 {
        let xb1 = _mm512_load_si512(act.b1_u8.as_ptr() as *const __m512i);
        let r1 = avx512_reduce_4x128_epi32_reg(_mm512_dpbusd_epi32(zero, xb1, w_u8));
        for sb in 0..4 {
            raw[sb] = (raw[sb] << 8) + (r1[sb] as i64);
        }
    }
    if act.num_limbs >= 3 {
        let xb0 = _mm512_load_si512(act.b0_u8.as_ptr() as *const __m512i);
        let r0 = avx512_reduce_4x128_epi32_reg(_mm512_dpbusd_epi32(zero, xb0, w_u8));
        for sb in 0..4 {
            raw[sb] = (raw[sb] << 8) + (r0[sb] as i64);
        }
    }
    for sb in 0..4 {
        raw[sb] -= bias * act.sum_sub16_q_x[sb];
    }
    raw
}

/// Execute dedicated `AVX-512 VNNI` `_mm512_dpbusd_epi32` general matrix multiplication over packed
/// 64-element blocks of 4-bit signed `INT4` (`+8` bias) or `E2M1` (`NVFP4`, `+12` bias) weights and
/// signed `8`-bit activations (`[-127, +127]` clamped) using pre-permuted `eo128` `128`-bit lanes,
/// pre-hoisted `x_sum`, `StickySuperAccU128`, and single-step integer RNE (`0` stack spills!).
///
/// Used by: `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `CpuCaps::detect`, `cpu_pack_act_eo128_i8_block64`, `avx512_vnni_bias_hoist_row_dot_i64`,
/// `combine_scales_to_int_post_scale`, `StickySuperAccU128::from_i64_scaled_post`,
/// `StickySuperAccU128::merge`, and `StickySuperAccU128::to_f32_bits`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_vnni_i8_i4_e2m1_gemm_f32(
    w_packed_4b: &[u8],
    scale_f32: &[f32],
    x_i8_colmajor: &[i8],
    act_scale_f32: &[f32],
    tensor_scale_s2: f32,
    m: usize,
    n: usize,
    k: usize,
    is_e2m1: bool,
) -> Vec<f32> {
    assert_eq!(k % 64, 0);
    let caps = CpuCaps::detect();
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = caps.has_avx512_vnni();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = {
        let _ = caps;
        false
    };

    let num_b64 = k / 64;
    let num_b16 = k / 16;
    let exp_adj = if is_e2m1 { -1 } else { 0 };

    // Pre-pack all `(col_n, b64)` activation blocks into `eo128` + hoisted `x_sum` once!
    let mut x_eo128 = vec![0i8; n * k];
    let mut x_chrono = vec![0i8; n * k];
    let mut x_sum64 = vec![0i32; n * num_b64];
    let mut x_sum16 = vec![0i32; n * num_b16];
    for col in 0..n {
        for b64 in 0..num_b64 {
            let off = col * k + b64 * 64;
            let mut blk = [0i8; 64];
            for j in 0..64 {
                let v = x_i8_colmajor[off + j];
                blk[j] = if v == -128 { -127 } else { v };
                x_sum16[col * num_b16 + b64 * 4 + (j >> 4)] += blk[j] as i32;
            }
            x_chrono[off..off + 64].copy_from_slice(&blk);
            let (eo, s64) = cpu_pack_act_eo128_i8_block64(&blk, false);
            x_eo128[off..off + 64].copy_from_slice(&eo);
            x_sum64[col * num_b64 + b64] = s64;
        }
    }

    let mut c_out = vec![0.0f32; m * n];
    let row_results: Vec<Vec<u32>> = (0..m)
        .into_par_iter()
        .map(|rg| {
            let mut res = vec![0u32; n];
            let w_row = &w_packed_4b[(rg * k) / 2..((rg + 1) * k) / 2];
            for col_n in 0..n {
                let a_sc = act_scale_f32[col_n];
                let mut super_acc = StickySuperAccU128::zero();
                if scale_f32.len() == m * num_b64 {
                    for b64 in 0..num_b64 {
                        let dot_i: i64 = {
                            #[cfg(target_arch = "x86_64")]
                            {
                                if use_avx512 {
                                    unsafe {
                                        avx512_vnni_bias_hoist_row_dot_i64(
                                            w_row.as_ptr().add(b64 * 32),
                                            x_chrono.as_ptr().add(col_n * k + b64 * 64),
                                            x_eo128.as_ptr().add(col_n * k + b64 * 64),
                                            x_sum64[col_n * num_b64 + b64] as i64,
                                            1,
                                            if is_e2m1 {
                                                BITLOCK_DTYPE_NVFP4
                                            } else {
                                                BITLOCK_DTYPE_I4_PACKED
                                            },
                                        )
                                    }
                                } else {
                                    let mut sd = 0i64;
                                    for j in 0..64 {
                                        let kk = b64 * 64 + j;
                                        let nib = (w_row[kk >> 1] >> ((kk & 1) * 4)) & 0xF;
                                        let wq = if is_e2m1 {
                                            LUT_E2M1_2X_I8[nib as usize] as i64
                                        } else {
                                            sign_extend_i4(nib) as i64
                                        };
                                        sd += wq * (x_chrono[col_n * k + kk] as i64);
                                    }
                                    sd
                                }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                let _ = use_avx512;
                                let mut sd = 0i64;
                                for j in 0..64 {
                                    let kk = b64 * 64 + j;
                                    let nib = (w_row[kk >> 1] >> ((kk & 1) * 4)) & 0xF;
                                    let wq = if is_e2m1 {
                                        LUT_E2M1_2X_I8[nib as usize] as i64
                                    } else {
                                        sign_extend_i4(nib) as i64
                                    };
                                    sd += wq * (x_chrono[col_n * k + kk] as i64);
                                }
                                sd
                            }
                        };
                        let ps = combine_scales_to_int_post_scale(
                            scale_f32[rg * num_b64 + b64],
                            tensor_scale_s2 * a_sc,
                            1.0,
                        );
                        super_acc = super_acc
                            .merge(StickySuperAccU128::from_i64_scaled_post(dot_i, exp_adj, ps));
                    }
                } else {
                    for blk16 in 0..num_b16 {
                        let mut sub_dot = 0i64;
                        for j in 0..16 {
                            let kk = blk16 * 16 + j;
                            let nib = (w_row[kk >> 1] >> ((kk & 1) * 4)) & 0xF;
                            let wq = if is_e2m1 {
                                LUT_E2M1_2X_I8[nib as usize] as i64
                            } else {
                                sign_extend_i4(nib) as i64
                            };
                            sub_dot += wq * (x_chrono[col_n * k + kk] as i64);
                        }
                        let _ = x_sum16[col_n * num_b16 + blk16];
                        let ps = combine_scales_to_int_post_scale(
                            scale_f32[rg * num_b16 + blk16],
                            tensor_scale_s2 * a_sc,
                            1.0,
                        );
                        super_acc = super_acc.merge(StickySuperAccU128::from_i64_scaled_post(
                            sub_dot, exp_adj, ps,
                        ));
                    }
                }
                res[col_n] = super_acc.to_f32_bits();
            }
            res
        })
        .collect();
    for rg in 0..m {
        for col_n in 0..n {
            c_out[col_n * m + rg] = f32::from_bits(row_results[rg][col_n]);
        }
    }
    c_out
}

/// Execute multi-threaded arbitrary-`(M, N, K)` Dual-`INT4` general matrix multiplication across all six
/// two-slice / single-slice integer decompositions (`0` `ldexp_f32`, pure-integer `AVX-512 VNNI` +
/// `StickySuperAccU128` `(sig24, exp2)` single-step RNE).
///
/// Used by: `crate::runtime::linear_executor` and public CPU reference API (`crate::backends::cpu`).
/// Calls: `CpuCaps::detect`, `decompose_f32_to_int_post_scale`, `unpack_elem_to_int`,
/// `cpu_slice_act_elems_block64`, `cpu_block_matches_tier`, `mul_u64_u64_to_u128_pair`,
/// `dot_3byte_weight_act_block64`, and `ieee_f32_add_bits_int`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_any_dual_int4_gemm_f32(
    w_hi_bytes: &[u8],
    w_lo_bytes: Option<&[u8]>,
    scale_bytes: Option<&[u8]>,
    block_tiers: Option<&[u8]>,
    x_bytes: &[u8],
    c_out: &mut [f32],
    tensor_scale_s2: f32,
    m: usize,
    n: usize,
    k: usize,
    x_dtype: u8,
    scale_dtype: u8,
    variant: u32,
    active_tier: Option<u8>,
    acc_mode: bool,
) {
    assert!(c_out.len() >= m * n);
    if m == 0 || n == 0 {
        return;
    }
    let caps = CpuCaps::detect();
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = caps.has_avx512_vnni();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = {
        let _ = caps;
        false
    };

    let num_blks16 = k.div_ceil(16);
    let num_b64 = k.div_ceil(64);
    let s2_ps = decompose_f32_to_int_post_scale(tensor_scale_s2);

    let mut x_sliced: Vec<Vec<Vec<CpuSlicedActBlock64>>> = Vec::with_capacity(n);
    for col in 0..n {
        let mut col_blocks = Vec::with_capacity(num_b64);
        for b64 in 0..num_b64 {
            let mut elems = [UnpackedIntElem::default(); 64];
            for j in 0..64 {
                if b64 * 64 + j < k {
                    elems[j] = unpack_elem_to_int(x_bytes, col * k + b64 * 64 + j, x_dtype);
                }
            }
            let mut slices = Vec::new();
            cpu_slice_act_elems_block64(
                &elems,
                CpuPolicyAPrecision::Bfp24StickyU128,
                true,
                &mut slices,
            );
            col_blocks.push(slices);
        }
        x_sliced.push(col_blocks);
    }

    let row_bits: Vec<Vec<u32>> = (0..m)
        .into_par_iter()
        .map(|rg| {
            let mut res_bits = vec![0u32; n];
            let mut w_elems = vec![UnpackedIntElem::default(); k];
            let mut active = false;
            for kg in 0..k {
                let elem_idx = rg * k + kg;
                let blk_idx = rg * num_blks16 + (kg >> 4);
                if !cpu_block_matches_tier(block_tiers, active_tier, blk_idx) {
                    continue;
                }
                if variant == 5 {
                    let q8 = (w_hi_bytes[elem_idx] as i8) as i32;
                    let em = scale_bytes.map(|s| s[blk_idx]).unwrap_or(0);
                    if em != 0 && q8 != 0 {
                        active = true;
                        w_elems[kg] = UnpackedIntElem {
                            sign: u32::from(q8 < 0),
                            sig: q8.unsigned_abs() as u64,
                            exp2: (em as i32) - 133,
                            nonfin: 0,
                        };
                    }
                } else {
                    let hi_nib = (w_hi_bytes[elem_idx >> 1] >> ((elem_idx & 1) * 4)) & 0xF;
                    let s_hi = sign_extend_i4(hi_nib);
                    let (q2, exp_off): (i32, i32) = if variant == 4 {
                        (s_hi, 0)
                    } else {
                        let lo_nib = w_lo_bytes
                            .map(|lo| (lo[elem_idx >> 1] >> ((elem_idx & 1) * 4)) & 0xF)
                            .unwrap_or(0);
                        match variant {
                            1 => ((s_hi << 4) + (lo_nib as i32), 0),
                            2 => (((s_hi << 4) + sign_extend_i4(lo_nib)).clamp(-128, 119), 0),
                            3 => (2 * ((s_hi << 4) + sign_extend_i4(lo_nib)) + 17, -1),
                            6 => ((s_hi << 4) + sign_extend_i4(lo_nib) + 136, 0),
                            _ => (2 * ((s_hi << 4) + sign_extend_i4(lo_nib)) + 17, -1),
                        }
                    };
                    if q2 != 0 {
                        let su = scale_bytes
                            .map(|sb| unpack_elem_to_int(sb, blk_idx, scale_dtype))
                            .unwrap_or(UnpackedIntElem {
                                sign: 0,
                                sig: 1,
                                exp2: 0,
                                nonfin: 0,
                            });
                        if su.sig != 0 {
                            active = true;
                            let (ph, pl) =
                                mul_u64_u64_to_u128_pair(q2.unsigned_abs() as u64, su.sig);
                            let acc = StickySuperAccU128 {
                                sign: u32::from(q2 < 0) ^ su.sign,
                                hi: ph,
                                lo: pl,
                                exp2: exp_off + su.exp2,
                            }
                            .to_sticky_i64();
                            w_elems[kg] = UnpackedIntElem {
                                sign: u32::from(acc.acc < 0),
                                sig: acc.acc.unsigned_abs(),
                                exp2: acc.exp2,
                                nonfin: 0,
                            };
                        }
                    }
                }
            }
            if !active {
                return res_bits;
            }

            let mut w_windows_per_b64 = Vec::with_capacity(num_b64);
            let mut tmp_slices = Vec::new();
            for b64 in 0..num_b64 {
                let mut blk_e = [UnpackedIntElem::default(); 64];
                for j in 0..64 {
                    if b64 * 64 + j < k {
                        blk_e[j] = w_elems[b64 * 64 + j];
                    }
                }
                cpu_slice_act_elems_block64(
                    &blk_e,
                    CpuPolicyAPrecision::Bfp24StickyU128,
                    true,
                    &mut tmp_slices,
                );
                let mut wins = Vec::with_capacity(tmp_slices.len());
                for s in &tmp_slices {
                    if s.num_limbs == 2 {
                        wins.push((s.b2_s8, s.b1_u8, [0u8; 64], s.exp_x - 8));
                    } else if s.num_limbs == 3 {
                        wins.push((s.b2_s8, s.b1_u8, s.b0_u8, s.exp_x));
                    }
                }
                w_windows_per_b64.push(wins);
            }

            for col_n in 0..n {
                let mut super_acc = StickySuperAccU128::zero();
                for b64 in 0..num_b64 {
                    for &(ref wb2, ref wb1, ref wb0, w_exp) in &w_windows_per_b64[b64] {
                        for xs in &x_sliced[col_n][b64] {
                            let d = dot_3byte_weight_act_block64(wb2, wb1, wb0, xs, use_avx512);
                            if d != 0 {
                                super_acc = super_acc
                                    .merge(StickySuperAccU128::from_i64(d, w_exp + xs.exp_x));
                            }
                        }
                    }
                }
                res_bits[col_n] = super_acc.apply_post_scale_u128(s2_ps).to_f32_bits();
            }
            res_bits
        })
        .collect();

    for rg in 0..m {
        for col_n in 0..n {
            let vb = row_bits[rg][col_n];
            let dst = &mut c_out[col_n * m + rg];
            if acc_mode {
                *dst = f32::from_bits(ieee_f32_add_bits_int((*dst).to_bits(), vb));
            } else {
                *dst = f32::from_bits(vb);
            }
        }
    }
}

/// Execute multi-threaded arbitrary-`(M, N, K)` 3-mode `2-of-4` Sparse-`INT4` (`T1`) general matrix
/// multiplication using pure-integer `(sig, exp2)` sticky accumulation and single-step RNE (`0` float inner loops).
///
/// Used by: `crate::runtime::linear_executor` and public CPU reference API (`crate::backends::cpu`).
/// Calls: `decompose_f32_to_int_post_scale`, `unpack_elem_to_int`, `cpu_block_matches_tier`,
/// `decode_3mode_quad_nibble_pair`, `sign_extend_i4`, `mul_u64_u32_to_u128_pair`, `decode_scale_f32`,
/// `StickySuperAccU128::apply_post_scale_u128`, and `ieee_f32_add_bits_int`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_any_t1_sparse_int4_gemm_f32(
    w_modes_sels: &[u32],
    w_nibbles_u32: &[u32],
    scale_bytes: Option<&[u8]>,
    block_tiers: Option<&[u8]>,
    x_bytes: &[u8],
    c_out: &mut [f32],
    tensor_scale_s2: f32,
    m: usize,
    n: usize,
    k: usize,
    x_dtype: u8,
    scale_dtype: u8,
    active_tier: Option<u8>,
    acc_mode: bool,
) {
    assert!(c_out.len() >= m * n);
    let num_blks16 = k.div_ceil(16);
    let s2_ps = decompose_f32_to_int_post_scale(tensor_scale_s2);
    let x_unpacked: Vec<UnpackedIntElem> = (0..(n * k))
        .map(|i| unpack_elem_to_int(x_bytes, i, x_dtype))
        .collect();

    let row_bits: Vec<Vec<u32>> = (0..m)
        .into_par_iter()
        .map(|row_m| {
            let mut res = vec![0u32; n];
            for col_n in 0..n {
                let xr = &x_unpacked[col_n * k..(col_n + 1) * k];
                let mut super_acc = StickySuperAccU128::zero();
                for blk in 0..num_blks16 {
                    let blk_idx = row_m * num_blks16 + blk;
                    if !cpu_block_matches_tier(block_tiers, active_tier, blk_idx) {
                        continue;
                    }
                    let ms = w_modes_sels[blk_idx];
                    if ms == 0 {
                        continue;
                    }
                    let w0 = w_nibbles_u32[blk_idx * 2];
                    let w1 = w_nibbles_u32[blk_idx * 2 + 1];
                    let k_base = blk * 16;
                    let mut nib_off = 0u32;
                    let mut blk_acc = StickySuperAccU128::zero();
                    let mut add_term = |wq: i32, k_idx: usize| {
                        if wq != 0 && k_idx < k {
                            let xe = xr[k_idx];
                            if xe.sig != 0 {
                                let (ph, pl) =
                                    mul_u64_u32_to_u128_pair(xe.sig, wq.unsigned_abs());
                                blk_acc = blk_acc.merge(
                                    StickySuperAccU128 {
                                        sign: u32::from(wq < 0) ^ xe.sign,
                                        hi: ph,
                                        lo: pl,
                                        exp2: xe.exp2,
                                    }
                                    .canonicalize(),
                                );
                            }
                        }
                    };
                    for q in 0..4 {
                        let mq = (ms >> (2 * q)) & 3;
                        if mq == 1 {
                            let (n0, n1) = decode_3mode_quad_nibble_pair(w0, w1, nib_off);
                            nib_off += 2;
                            let sel = (ms >> (8 + 4 * q)) & 0xF;
                            let l0 = (sel & 3) as usize;
                            let l1 = ((sel >> 2) & 3) as usize;
                            add_term(sign_extend_i4(n0), k_base + q * 4 + l0);
                            add_term(sign_extend_i4(n1), k_base + q * 4 + l1);
                        } else if mq == 2 {
                            let (n0, n1) = decode_3mode_quad_nibble_pair(w0, w1, nib_off);
                            let (n2, n3) = decode_3mode_quad_nibble_pair(w0, w1, nib_off + 2);
                            nib_off += 4;
                            let kb = k_base + q * 4;
                            add_term(sign_extend_i4(n0), kb);
                            add_term(sign_extend_i4(n1), kb + 1);
                            add_term(sign_extend_i4(n2), kb + 2);
                            add_term(sign_extend_i4(n3), kb + 3);
                        }
                    }
                    let sc_ps = scale_bytes
                        .map(|sb| {
                            decompose_f32_to_int_post_scale(decode_scale_f32(
                                sb,
                                blk_idx,
                                scale_dtype,
                            ))
                        })
                        .unwrap_or(BitLockIntPostScale {
                            sig24_u32: 1 << 23,
                            exp2_i16: 1,
                            flags_u16: BITLOCK_POST_SCALE_FLAG_POW2,
                        });
                    super_acc = super_acc.merge(blk_acc.apply_post_scale_u128(sc_ps));
                }
                res[col_n] = super_acc.apply_post_scale_u128(s2_ps).to_f32_bits();
            }
            res
        })
        .collect();

    for rg in 0..m {
        for col_n in 0..n {
            let vb = row_bits[rg][col_n];
            let dst = &mut c_out[col_n * m + rg];
            if acc_mode {
                *dst = f32::from_bits(ieee_f32_add_bits_int((*dst).to_bits(), vb));
            } else {
                *dst = f32::from_bits(vb);
            }
        }
    }
}

/// Accumulate sparse Compressed Sparse Row (`CSR`) outlier residual patches into `[N, M]` `c_out`
/// using pure-integer `(sig, exp2)` sticky accumulation and integer IEEE-754 `FP32` addition.
///
/// Used by: `crate::runtime::linear_executor`.
/// Calls: `unpack_elem_to_int`, `mul_u64_u64_to_u128_pair`, `StickySuperAccU128::merge`,
/// `StickySuperAccU128::to_f32_bits`, `decode_float_elem_f32`, `ieee_f32_mul_bits_int`, and
/// `ieee_f32_add_bits_int`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_csr_patch_gemm_f32(
    row_offsets: &[u32],
    col_k_indices: &[u32],
    vals_f32: &[f32],
    x_bytes: &[u8],
    c_out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    x_dtype: u8,
) {
    assert!(row_offsets.len() >= m + 1);
    assert!(c_out.len() >= m * n);
    let x_unpacked: Vec<UnpackedIntElem> = (0..(n * k))
        .map(|i| unpack_elem_to_int(x_bytes, i, x_dtype))
        .collect();
    let row_patches: Vec<Vec<u32>> = (0..m)
        .into_par_iter()
        .map(|row_m| {
            let beg = row_offsets[row_m] as usize;
            let end = row_offsets[row_m + 1] as usize;
            let mut res = vec![0u32; n];
            if beg >= end {
                return res;
            }
            for col_n in 0..n {
                let xr = &x_unpacked[col_n * k..(col_n + 1) * k];
                let mut acc = StickySuperAccU128::zero();
                let mut any_nf = false;
                for idx in beg..end {
                    let kk = col_k_indices[idx] as usize;
                    if kk < k {
                        let wu = unpack_elem_to_int(
                            &vals_f32[idx].to_le_bytes(),
                            0,
                            BITLOCK_DTYPE_F32,
                        );
                        let xu = xr[kk];
                        if wu.nonfin != 0 || xu.nonfin != 0 {
                            any_nf = true;
                            break;
                        }
                        if wu.sig != 0 && xu.sig != 0 {
                            let (ph, pl) = mul_u64_u64_to_u128_pair(wu.sig, xu.sig);
                            acc = acc.merge(
                                StickySuperAccU128 {
                                    sign: wu.sign ^ xu.sign,
                                    hi: ph,
                                    lo: pl,
                                    exp2: wu.exp2 + xu.exp2,
                                }
                                .canonicalize(),
                            );
                        }
                    }
                }
                res[col_n] = if any_nf {
                    let mut fb = 0u32;
                    for idx in beg..end {
                        let kk = col_k_indices[idx] as usize;
                        if kk < k {
                            let xb =
                                decode_float_elem_f32(x_bytes, col_n * k + kk, x_dtype).to_bits();
                            fb = ieee_f32_add_bits_int(
                                fb,
                                ieee_f32_mul_bits_int(vals_f32[idx].to_bits(), xb),
                            );
                        }
                    }
                    fb
                } else {
                    acc.to_f32_bits()
                };
            }
            res
        })
        .collect();

    for rg in 0..m {
        for col_n in 0..n {
            let patch_b = row_patches[rg][col_n];
            if patch_b != 0 {
                let dst = &mut c_out[col_n * m + rg];
                *dst = f32::from_bits(ieee_f32_add_bits_int((*dst).to_bits(), patch_b));
            }
        }
    }
}

/// Apply the post-dot-product output epilogue (`c_acc * post_scale_f32 + bias[row_m]`) via pure-integer
/// IEEE-754 bit operations and round each scalar via round-to-nearest-even into `out_bytes` (`out_dtype`).
///
/// Used by: `crate::backends::cpu::swizzled_tile_cpu` and `crate::runtime::linear_executor`.
/// Calls: `ieee_f32_mul_bits_int`, `decode_float_elem_f32`, `ieee_f32_add_bits_int`,
/// `f32_to_e4m3fn_signed_byte_rne`, `f32_to_e5m2_signed_byte_rne`, `f32_to_f16_bits_rne_safe`, and
/// `f32_to_bf16_bits_rne_nan_safe`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_epilogue_apply_f32(
    c_acc: &[f32],
    bias_bytes: Option<&[u8]>,
    out_bytes: &mut [u8],
    post_scale_f32: f32,
    m: usize,
    n: usize,
    bias_dtype: u8,
    out_dtype: u8,
    c_is_n_major: bool,
) {
    let ps_bits = post_scale_f32.to_bits();
    for col_n in 0..n {
        for row_m in 0..m {
            let src_idx = if c_is_n_major {
                col_n * m + row_m
            } else {
                row_m * n + col_n
            };
            let mut vb = ieee_f32_mul_bits_int(c_acc[src_idx].to_bits(), ps_bits);
            if let Some(bb) = bias_bytes {
                let bias_b = decode_float_elem_f32(bb, row_m, bias_dtype).to_bits();
                vb = ieee_f32_add_bits_int(vb, bias_b);
            }
            let v = f32::from_bits(vb);
            let dst_idx = col_n * m + row_m;
            match out_dtype {
                BITLOCK_DTYPE_F8_E5M2 | BITLOCK_DTYPE_F8_E4M3 => {
                    out_bytes[dst_idx] = if out_dtype == BITLOCK_DTYPE_F8_E4M3 {
                        f32_to_e4m3fn_signed_byte_rne(v)
                    } else {
                        f32_to_e5m2_signed_byte_rne(v)
                    };
                }
                BITLOCK_DTYPE_F32 => {
                    let o = dst_idx * 4;
                    out_bytes[o..o + 4].copy_from_slice(&vb.to_le_bytes());
                }
                BITLOCK_DTYPE_F64 => {
                    let o = dst_idx * 8;
                    out_bytes[o..o + 8].copy_from_slice(&(v as f64).to_le_bytes());
                }
                BITLOCK_DTYPE_F16 => {
                    let o = dst_idx * 2;
                    let h = f32_to_f16_bits_rne_safe(v);
                    out_bytes[o..o + 2].copy_from_slice(&h.to_le_bytes());
                }
                _ => {
                    let o = dst_idx * 2;
                    let h = f32_to_bf16_bits_rne_nan_safe(v);
                    out_bytes[o..o + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
    }
}

/// Apply the IEEE-754 `FP64` post-dot-product output epilogue (`c_acc * post_scale_f64 + bias[row_m]`)
/// preserving full 64-bit precision when `out_dtype == BITLOCK_DTYPE_F64`.
///
/// Used by: `crate::runtime::funnel_executor` and `crate::runtime::linear_executor`.
/// Calls: `decode_float_elem_f64` and `write_elem_from_f64`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_epilogue_apply_f64(
    c_acc: &[f64],
    bias_bytes: Option<&[u8]>,
    out_bytes: &mut [u8],
    post_scale_f64: f64,
    m: usize,
    n: usize,
    bias_dtype: u8,
    out_dtype: u8,
    c_is_n_major: bool,
) {
    for col_n in 0..n {
        for row_m in 0..m {
            let src_idx = if c_is_n_major {
                col_n * m + row_m
            } else {
                row_m * n + col_n
            };
            let mut v = c_acc[src_idx] * post_scale_f64;
            if let Some(bb) = bias_bytes {
                v += decode_float_elem_f64(bb, row_m, bias_dtype);
            }
            let dst_idx = col_n * m + row_m;
            write_elem_from_f64(out_dtype, out_bytes, dst_idx, v);
        }
    }
}

/// Gather vocabulary embedding rows for `n_tokens` token identifiers (`I32`, `I64`, `U32`, or `U64`),
/// verify in-bounds indices `[0, v_rows)`, invert any `H_64` Walsh-Hadamard or `K_16` Kronecker
/// transform via pure-integer `fwht64_i32_unscaled` / `kronecker16_c4xc4_inverse_i32_unscaled`
/// (`0` floating-point `H_64` / `K_16` runtime calls), apply `post_scale_f64`, and round to `out_dtype`.
///
/// Used by: `crate::runtime::embedding_executor` and `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `decompose_f64_to_int_post_scale`, `read_i32_le`, `read_u32_le`, `unpack_elem_to_int`,
/// `mul_u64_u64_to_u128_pair`, `cpu_sign_flip`, `transform_block16_int_k16_u128`,
/// `transform_block64_int_h64_u128`, `StickySuperAccU128::apply_post_scale_u128`,
/// `StickySuperAccU128::write_to_dtype_bytes`, and `write_elem_from_f64`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_embed_gather_exact(
    w_bytes: &[u8],
    scale_bytes: Option<&[u8]>,
    token_ids_bytes: &[u8],
    sign_mask: Option<&[u8]>,
    sign_seed_u64: u64,
    out_bytes: &mut [u8],
    post_scale_f64: f64,
    v_rows: usize,
    k: usize,
    n_tokens: usize,
    w_dtype: u8,
    id_dtype: u8,
    scale_dtype: u8,
    scale_mode: u32,
    transform_kind: u8,
    out_dtype: u8,
) -> Result<(), String> {
    let num_blks16 = k.div_ceil(16);
    let ps_int = decompose_f64_to_int_post_scale(post_scale_f64);
    let ps_unit = post_scale_f64 == 1.0;

    for tok in 0..n_tokens {
        let row_id_i64: i64 = match id_dtype {
            BITLOCK_DTYPE_I32 => read_i32_le(token_ids_bytes, tok) as i64,
            BITLOCK_DTYPE_I64 => {
                let o = tok * 8;
                i64::from_le_bytes(token_ids_bytes[o..o + 8].try_into().unwrap())
            }
            BITLOCK_DTYPE_U32 => read_u32_le(token_ids_bytes, tok) as i64,
            BITLOCK_DTYPE_U64 => {
                let o = tok * 8;
                u64::from_le_bytes(token_ids_bytes[o..o + 8].try_into().unwrap()) as i64
            }
            _ => read_u32_le(token_ids_bytes, tok) as i64,
        };
        if row_id_i64 < 0 || (row_id_i64 as usize) >= v_rows {
            return Err(format!(
                "bitlock_embed_gather token_id {} out of range [0, {})",
                row_id_i64, v_rows
            ));
        }
        let row_id = row_id_i64 as usize;

        // Fast bit-exact integer path whenever `w_dtype != NF4` and `out_dtype != F64` (or `ps_unit`):
        let use_pure_int = w_dtype != BITLOCK_DTYPE_NF4 && post_scale_f64.is_finite();
        if use_pure_int {
            let mut row_elems = vec![UnpackedIntElem::default(); k];
            let mut any_nf = false;
            for kk in 0..k {
                let mut u = if w_dtype == BITLOCK_DTYPE_I32 {
                    let v = read_u32_le(w_bytes, row_id * k + kk) as i32;
                    UnpackedIntElem {
                        sign: u32::from(v < 0),
                        sig: v.unsigned_abs() as u64,
                        exp2: 0,
                        nonfin: 0,
                    }
                } else {
                    unpack_elem_to_int(w_bytes, row_id * k + kk, w_dtype)
                };
                if let Some(sb) = scale_bytes {
                    if scale_mode != 0 {
                        let si = if scale_mode == 2 {
                            row_id
                        } else {
                            row_id * num_blks16 + (kk >> 4)
                        };
                        let su = unpack_elem_to_int(sb, si, scale_dtype);
                        if su.nonfin != 0 || u.nonfin != 0 {
                            any_nf = true;
                        } else if u.sig != 0 && su.sig != 0 {
                            let (ph, pl) = mul_u64_u64_to_u128_pair(u.sig, su.sig);
                            let s64 = StickySuperAccU128 {
                                sign: u.sign ^ su.sign,
                                hi: ph,
                                lo: pl,
                                exp2: u.exp2 + su.exp2,
                            }
                            .to_sticky_i64();
                            u = UnpackedIntElem {
                                sign: u32::from(s64.acc < 0),
                                sig: s64.acc.unsigned_abs(),
                                exp2: s64.exp2,
                                nonfin: 0,
                            };
                        } else {
                            u = UnpackedIntElem::default();
                        }
                    }
                }
                if u.nonfin != 0 {
                    any_nf = true;
                }
                row_elems[kk] = u;
            }

            if !any_nf {
                let mut row_accs = vec![StickySuperAccU128::zero(); k];
                if transform_kind == 2 {
                    let nb16 = k.div_ceil(16);
                    for b in 0..nb16 {
                        let mut blk = [UnpackedIntElem::default(); 16];
                        let mut sbits = 0u16;
                        for j in 0..16 {
                            let kg = b * 16 + j;
                            if kg < k {
                                blk[j] = row_elems[kg];
                                if cpu_sign_flip(sign_mask, sign_seed_u64, kg) {
                                    sbits |= 1u16 << j;
                                }
                            }
                        }
                        let (accs, _) = transform_block16_int_k16_u128(&blk, sbits, true);
                        for j in 0..16 {
                            if b * 16 + j < k {
                                row_accs[b * 16 + j] = accs[j];
                            }
                        }
                    }
                } else if transform_kind != 0 {
                    // Since `H_64^{-1} = H_64` and `(D * H_64)^{-1} = H_64 * D`? Wait: forward encoded
                    // `w_rot = H_64 * (D * w)`, so `w = D * (H_64 * w_rot)`: apply `H_64` first (`sign_bits = 0`),
                    // then flip signs by `D`!
                    let nb64 = k.div_ceil(64);
                    for b in 0..nb64 {
                        let mut blk = [UnpackedIntElem::default(); 64];
                        for j in 0..64 {
                            if b * 64 + j < k {
                                blk[j] = row_elems[b * 64 + j];
                            }
                        }
                        let (mut accs, _) = transform_block64_int_h64_u128(&blk, 0);
                        for j in 0..64 {
                            let kg = b * 64 + j;
                            if kg < k {
                                if cpu_sign_flip(sign_mask, sign_seed_u64, kg)
                                    && (accs[j].hi | accs[j].lo) != 0
                                {
                                    accs[j].sign ^= 1;
                                }
                                row_accs[kg] = accs[j];
                            }
                        }
                    }
                } else {
                    for kk in 0..k {
                        let u = row_elems[kk];
                        if u.sig != 0 {
                            row_accs[kk] = (StickySuperAccU128 {
                                sign: u.sign,
                                hi: 0,
                                lo: u.sig,
                                exp2: u.exp2,
                            })
                            .canonicalize();
                        }
                    }
                }

                for kk in 0..k {
                    let dst_idx = tok * k + kk;
                    if out_dtype == BITLOCK_DTYPE_F64 && !ps_unit {
                        let v = f64::from_bits(row_accs[kk].to_f64_bits()) * post_scale_f64;
                        let o = dst_idx * 8;
                        out_bytes[o..o + 8].copy_from_slice(&v.to_le_bytes());
                    } else {
                        let scaled = if ps_unit {
                            row_accs[kk]
                        } else {
                            row_accs[kk].apply_post_scale_u128(ps_int)
                        };
                        scaled.write_to_dtype_bytes(out_dtype, out_bytes, dst_idx);
                    }
                }
                continue;
            }
        }

        // Fallback for `NF4` or `NaN`/`+-Inf` weights (still `0` float `H_64` runtime calls!):
        for kk in 0..k {
            let v = if matches!(
                w_dtype,
                BITLOCK_DTYPE_AUTO
                    | BITLOCK_DTYPE_F8_E5M2
                    | BITLOCK_DTYPE_F8_E4M3
                    | BITLOCK_DTYPE_BF16
                    | BITLOCK_DTYPE_F16
                    | BITLOCK_DTYPE_F32
                    | BITLOCK_DTYPE_F64
            ) {
                decode_float_elem_f64(w_bytes, row_id * k + kk, w_dtype)
            } else {
                decode_int_fp4_elem_f32(w_bytes, row_id * k + kk, w_dtype) as f64
            } * post_scale_f64;
            let dst_idx = tok * k + kk;
            write_elem_from_f64(out_dtype, out_bytes, dst_idx, v);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::float_formats::{e2m1_nib_to_f32, e8m0_to_f32, f8e5m2_to_f32, ue4m3_to_f32};

    #[test]
    fn test_compile_time_luts_and_vpermt2b_0xf8_match_common_float_bijections() {
        let all_bytes: Vec<u8> = (0u16..=255u16).map(|x| x as u8).collect();
        let mut bf16_avx = vec![0u16; 256];
        let mut bf16_sca = vec![0u16; 256];
        cpu_vpermt2b_0xf8_e4m3_to_bf16_with_isa(&all_bytes, &mut bf16_avx, false);
        cpu_vpermt2b_0xf8_e4m3_to_bf16_with_isa(&all_bytes, &mut bf16_sca, true);
        assert_eq!(bf16_avx, bf16_sca);

        for b in 0u16..=255u16 {
            let u = b as u8;
            let expected_e4m3_bits = LUT_F8E4M3_F32[u as usize].to_bits();
            assert_eq!((bf16_avx[u as usize] as u32) << 16, expected_e4m3_bits);

            let f_e5 = f8e5m2_to_f32(u);
            let l_e5 = LUT_F8E5M2_F32[u as usize];
            if f_e5.is_nan() {
                assert!(l_e5.is_nan());
            } else {
                assert_eq!(l_e5.to_bits(), f_e5.to_bits());
            }

            if u <= 0x7F {
                let f_ue = ue4m3_to_f32(u);
                let l_ue = LUT_UE4M3_F32[u as usize];
                if f_ue.is_nan() {
                    assert!(l_ue.is_nan());
                } else {
                    assert_eq!(l_ue.to_bits(), f_ue.to_bits());
                }
            }

            let f_e8 = e8m0_to_f32(u);
            let l_e8 = LUT_E8M0_F32[u as usize];
            if f_e8.is_nan() {
                assert!(l_e8.is_nan());
            } else {
                assert_eq!(l_e8.to_bits(), f_e8.to_bits());
            }
        }
        for nib in 0u8..16u8 {
            assert_eq!(LUT_E2M1_F32[nib as usize].to_bits(), e2m1_nib_to_f32(nib).to_bits());
            assert_eq!(LUT_E2M1_2X_I8[nib as usize] as f32 * 0.5, e2m1_nib_to_f32(nib));
            assert_eq!(
                LUT_E2M1_2X_PLUS12_U8[nib as usize] as i32 - 12,
                LUT_E2M1_2X_I8[nib as usize] as i32
            );
        }
    }
}
