// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact integer and dyadic arithmetic primitives for pure-Rust NVFP4 CPU expert kernels.
//!
//! Zero float tables and zero float accumulators (`Core Rule 14`):
//! - `E2M1` nibble LUTs stored as doubled signed integers (`[-12, 12]`) and bias-12 unsigned bytes
//!   (`[0, 24]`) for `VPDPBUSD` / `_mm256_maddubs_epi16`.
//! - `F8_E4M3FN` and `UE4M3` exact dyadic `(sign, mant_u8, exp2_i16)` decoders (`0x7F` NaN -> `0`).
//! - Reuses `crate::next_gen_runtime::oracle_tests::{bf16_to_exact_dyadic, exact_dyadic_to_bf16_rne}`
//!   and serves as the single canonical owner of `FP16`/`FP32` exact dyadic unpack + single-step
//!   IEEE-754 `RNE` encoders, `StickyAccI64`, and isolated `StickySuperAccI128` (`Core Rule 2`).
//! - Standalone `StickyAccI64` (62-bit signed sticky window matching `sticky_int64_accumulator.glsl`,
//!   proved in `DirectMatrixCoreAndSuperacc.lean::sticky_i64_dtype_matched_rne_exact`) and isolated
//!   `StickySuperAccI128` (126-bit sign-magnitude sticky window matching
//!   `sticky_lsb_superacc_rne_exact` for `FP32`-output paths).
//! - Isolated `silu_bf16_transcendental`: the sole site invoking hardware `f32::exp` (true
//!   transcendental backbone op per `AGENTS.md`), converting in/out via exact integer bit helpers.
//!
//! Used by: `nvfp4_cpu_quant`, `nvfp4_cpu_kernels`, and hybrid CPU/GPU parity tests.
//! Calls: `crate::next_gen_runtime::oracle_tests::{bf16_to_exact_dyadic, exact_dyadic_to_bf16_rne}`.

pub use crate::next_gen_runtime::oracle_tests::{
    bf16_to_exact_dyadic, exact_dyadic_to_bf16_rne,
};

/// Signed doubled `E2M1` values (`2 * val`) indexed by 4-bit nibble (`0..=15`).
///
/// Exact values represented by nibble `n`: `E2M1_DOUBLED_SIGNED[n] * 2^(-1)`.
pub const E2M1_DOUBLED_SIGNED: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
];

/// Bias-12 unsigned doubled `E2M1` bytes (`2 * val + 12`) in `[0, 24]` for `u8 x i8` SIMD dot ops.
///
/// Algebraic identity: for any 4-element group,
/// `sum(E2M1_BIASED_U8[n_i] * q_i) + (-12 * sum(q_i)) == sum(E2M1_DOUBLED_SIGNED[n_i] * q_i)`.
pub const E2M1_BIASED_U8: [u8; 16] = [
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
];

/// Bias subtracted from `E2M1_BIASED_U8` to recover signed doubled `E2M1` values.
pub const E2M1_BIAS: i32 = 12;

/// Exact dyadic decode of signed `F8_E4M3FN` (`ModelOpt` scale byte).
///
/// Returns `(is_neg, mant_u8, exp2_i16)` such that the exact real value is
/// `(-1)^is_neg * mant_u8 * 2^exp2_i16`.
/// - `0x7F` / `0xFF` (NaN in E4M3FN) return `(false, 0, 0)`, matching `nvfp4_modelopt` & FlyDSL.
/// - Subnormals (`exp == 0`): `mant_u8 = byte & 0x7`, `exp2_i16 = -9`.
/// - Normals (`exp in 1..=15`): `mant_u8 = 8 + (byte & 0x7)`, `exp2_i16 = exp - 10`.
#[inline]
pub const fn decode_e4m3fn_dyadic(byte: u8) -> (bool, u8, i16) {
    let abs7 = byte & 0x7F;
    if abs7 == 0x7F || abs7 == 0 {
        return (false, 0, 0);
    }
    let is_neg = (byte & 0x80) != 0;
    let exp = (abs7 >> 3) & 0x0F;
    let man = abs7 & 0x07;
    if exp == 0 {
        (is_neg, man, -9)
    } else {
        (is_neg, 8 + man, (exp as i16) - 10)
    }
}

/// Exact dyadic decode of unsigned `UE4M3` (bit 7 ignored; `0x7F` -> `0`).
///
/// Returns `(mant_u8, exp2_i16)` such that the exact real value is `mant_u8 * 2^exp2_i16`.
#[inline]
pub const fn decode_ue4m3_dyadic(byte: u8) -> (u8, i16) {
    let (_neg, mant, exp2) = decode_e4m3fn_dyadic(byte & 0x7F);
    (mant, exp2)
}

/// Unpack raw `IEEE-754 FP32` bits into exact `(is_neg, exp2, sig_u32)` such that
/// the finite real value equals `(-1)^is_neg * sig_u32 * 2^exp2`.
/// Returns `None` for `±Inf` and `NaN` (`exp_bits == 0xFF`).
#[inline]
pub const fn f32_bits_to_exact_dyadic(bits: u32) -> Option<(bool, i32, u32)> {
    let is_neg = (bits >> 31) != 0;
    let exp_bits = ((bits >> 23) & 0xFF) as i32;
    let mant_bits = bits & 0x007F_FFFF;
    if exp_bits == 0xFF {
        return None;
    }
    if exp_bits == 0 {
        if mant_bits == 0 {
            return Some((is_neg, 0, 0));
        }
        // Subnormal FP32: value = (-1)^sign * mant_bits * 2^(-149).
        return Some((is_neg, -149, mant_bits));
    }
    // Normal FP32: value = (-1)^sign * (2^23 + mant_bits) * 2^(exp_bits - 150).
    Some((is_neg, exp_bits - 150, (1u32 << 23) | mant_bits))
}

/// Round an exact signed dyadic integer `sig * 2^exp2` to `IEEE-754 FP32` bits via ONE single
/// `RNE` (round-to-nearest-even) cast (`0` double-rounding, `0` flush-to-zero).
pub fn exact_dyadic_to_f32_bits_rne(sig: i128, exp2: i32) -> u32 {
    if sig == 0 {
        return 0;
    }
    let sign_bit = if sig < 0 { 0x8000_0000u32 } else { 0u32 };
    exact_sign_mag_to_f32_bits_rne(sign_bit, sig.unsigned_abs(), exp2)
}

/// Unpack raw `IEEE-754 FP16` bits into exact `(is_neg, exp2, sig_u32)` such that
/// the finite real value equals `(-1)^is_neg * sig_u32 * 2^exp2`.
/// Returns `None` for `±Inf` and `NaN` (`exp_bits == 0x1F`).
#[inline]
pub const fn fp16_bits_to_exact_dyadic(bits: u16) -> Option<(bool, i32, u32)> {
    let is_neg = (bits >> 15) != 0;
    let exp_bits = ((bits >> 10) & 0x1F) as i32;
    let mant_bits = (bits & 0x03FF) as u32;
    if exp_bits == 0x1F {
        return None;
    }
    if exp_bits == 0 {
        if mant_bits == 0 {
            return Some((is_neg, 0, 0));
        }
        // Subnormal FP16: value = (-1)^sign * mant_bits * 2^(-24).
        return Some((is_neg, -24, mant_bits));
    }
    // Normal FP16: value = (-1)^sign * (1024 + mant_bits) * 2^(exp_bits - 25).
    Some((is_neg, exp_bits - 25, (1u32 << 10) | mant_bits))
}

/// Round an exact signed dyadic integer `sig * 2^exp2` to `IEEE-754 FP16` bits via ONE single
/// `RNE` (round-to-nearest-even) cast (`0` double-rounding, `0` flush-to-zero).
pub fn exact_dyadic_to_fp16_rne(sig: i128, exp2: i32) -> u16 {
    if sig == 0 {
        return 0;
    }
    let sign_bit = if sig < 0 { 0x8000u16 } else { 0u16 };
    exact_sign_mag_to_fp16_rne(sign_bit, sig.unsigned_abs(), exp2)
}

/// Shared sign-magnitude single-step `RNE` encoder to `IEEE-754 FP16` bits.
pub fn exact_sign_mag_to_fp16_rne(sign_bit: u16, mag: u128, exp2: i32) -> u16 {
    if mag == 0 {
        return 0;
    }
    let msb = 127 - (mag.leading_zeros() as i32);
    let unbiased_exp = exp2.saturating_add(msb);
    if unbiased_exp > 15 {
        return sign_bit | 0x7C00;
    }
    let target_lsb_exp = if unbiased_exp >= -14 {
        unbiased_exp - 10
    } else {
        -24
    };
    let shift = target_lsb_exp - exp2;
    let mut rounded_sig: u128 = if shift <= 0 {
        let lsh = (-shift) as u32;
        if lsh >= 128 {
            return sign_bit | 0x7C00;
        }
        mag << lsh
    } else if shift >= 128 {
        0
    } else {
        let s = shift as u32;
        let q = mag >> s;
        let rem = mag & ((1u128 << s) - 1);
        let half = 1u128 << (s - 1);
        let round_up = rem > half || (rem == half && (q & 1) == 1);
        q + u128::from(round_up)
    };
    if rounded_sig == 0 {
        return sign_bit;
    }
    if unbiased_exp < -14 {
        if rounded_sig >= (1u128 << 10) {
            return sign_bit | 0x0400;
        }
        return sign_bit | (rounded_sig as u16);
    }
    let mut biased_exp = (unbiased_exp + 15) as u16;
    if rounded_sig >= (1u128 << 11) {
        rounded_sig >>= 1;
        biased_exp += 1;
        if biased_exp >= 31 {
            return sign_bit | 0x7C00;
        }
    }
    sign_bit | (biased_exp << 10) | ((rounded_sig as u16) & 0x03FF)
}

/// Shared sign-magnitude single-step `RNE` encoder to `IEEE-754 FP32` bits.
pub fn exact_sign_mag_to_f32_bits_rne(sign_bit: u32, mag: u128, exp2: i32) -> u32 {
    if mag == 0 {
        return 0;
    }
    let msb = 127 - (mag.leading_zeros() as i32);
    let unbiased_exp = exp2.saturating_add(msb);
    if unbiased_exp > 127 {
        return sign_bit | 0x7F80_0000;
    }
    let target_lsb_exp = if unbiased_exp >= -126 {
        unbiased_exp - 23
    } else {
        -149
    };
    let shift = target_lsb_exp - exp2;
    let mut rounded_sig: u128 = if shift <= 0 {
        let lsh = (-shift) as u32;
        if lsh >= 128 {
            return sign_bit | 0x7F80_0000;
        }
        mag << lsh
    } else if shift >= 128 {
        0
    } else {
        let s = shift as u32;
        let q = mag >> s;
        let rem = mag & ((1u128 << s) - 1);
        let half = 1u128 << (s - 1);
        let round_up = rem > half || (rem == half && (q & 1) == 1);
        q + u128::from(round_up)
    };
    if rounded_sig == 0 {
        return sign_bit;
    }
    if unbiased_exp < -126 {
        if rounded_sig >= (1u128 << 23) {
            return sign_bit | 0x0080_0000;
        }
        return sign_bit | (rounded_sig as u32);
    }
    let mut biased_exp = (unbiased_exp + 127) as u32;
    if rounded_sig >= (1u128 << 24) {
        rounded_sig >>= 1;
        biased_exp += 1;
        if biased_exp >= 255 {
            return sign_bit | 0x7F80_0000;
        }
    }
    sign_bit | (biased_exp << 23) | ((rounded_sig as u32) & 0x007F_FFFF)
}

/// Shift `val` right by `shift` bits, OR-ing any dropped nonzero bit into bit `0` (sticky LSB).
#[inline]
pub const fn sticky_shr_u64(val: u64, shift: u32) -> u64 {
    if shift == 0 || val == 0 {
        return val;
    }
    if shift >= 64 {
        return 1;
    }
    let q = val >> shift;
    let dropped = val.trailing_zeros() < shift;
    if dropped {
        q | 1
    } else {
        q
    }
}

/// Shift `val` right by `shift` bits, OR-ing any dropped nonzero bit into bit `0` (sticky LSB).
#[inline]
pub const fn sticky_shr_u128(val: u128, shift: u32) -> u128 {
    if shift == 0 || val == 0 {
        return val;
    }
    if shift >= 128 {
        return 1;
    }
    let q = val >> shift;
    let dropped = val.trailing_zeros() < shift;
    if dropped {
        q | 1
    } else {
        q
    }
}

/// Construct signed `i64` from `(is_neg, mag)` where `mag < 2^63`.
#[inline]
const fn signed_from_mag_i64(is_neg: bool, mag: u64) -> i64 {
    if mag == 0 {
        0
    } else if is_neg {
        -(mag as i64)
    } else {
        mag as i64
    }
}

/// Standalone 62-bit dynamic signed sticky-LSB accumulator (`|acc| < 2^62`).
///
/// Bit-exact Rust counterpart to `gpu_vulkan/include/sticky_int64_accumulator.glsl::StickyAccI64`
/// (`54` guard bits above `BF16`, `51` above `FP16`, `38` above `FP32`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StickyAccI64 {
    pub acc: i64,
    pub exp2: i32,
}

impl StickyAccI64 {
    pub const ZERO: Self = Self { acc: 0, exp2: 0 };

    /// Strip trailing zero bits from `acc` so equal dyadic values share one canonical form.
    #[inline]
    pub const fn canonicalize(self) -> Self {
        if self.acc == 0 {
            return Self::ZERO;
        }
        let tz = self.acc.unsigned_abs().trailing_zeros();
        Self {
            acc: self.acc >> tz,
            exp2: self.exp2 + (tz as i32),
        }
    }

    /// Construct a canonical `StickyAccI64` from a signed `i64` significand at `2^exp2`.
    #[inline]
    pub const fn from_i64(val: i64, exp2: i32) -> Self {
        if val == 0 {
            return Self::ZERO;
        }
        let is_neg = val < 0;
        let mag = val.unsigned_abs();
        let norm = if mag >= (1u64 << 61) {
            let shr = if mag >= (1u64 << 63) {
                3u32
            } else if mag >= (1u64 << 62) {
                2u32
            } else {
                1u32
            };
            Self {
                acc: signed_from_mag_i64(is_neg, sticky_shr_u64(mag, shr)),
                exp2: exp2 + (shr as i32),
            }
        } else {
            Self { acc: val, exp2 }
        };
        norm.canonicalize()
    }

    /// Overflow-free sign-magnitude sticky merge matching `sticky_acc_i64_merge` in GLSL.
    pub const fn merge(self, other: Self) -> Self {
        let a_zero = self.acc == 0;
        let b_zero = other.acc == 0;
        let swap = a_zero || (!b_zero && other.exp2 > self.exp2);
        let (hi, lo) = if swap { (other, self) } else { (self, other) };
        if lo.acc == 0 {
            return hi.canonicalize();
        }
        let mag_hi = hi.acc.unsigned_abs();
        let mag_lo = lo.acc.unsigned_abs();
        let msb_hi = 63 - mag_hi.leading_zeros();
        let headroom = if msb_hi < 60 { 60 - msb_hi } else { 0 };
        let diff_i64 = (hi.exp2 as i64) - (lo.exp2 as i64);
        let diff = if diff_i64 > (u32::MAX as i64) {
            u32::MAX
        } else {
            diff_i64 as u32
        };

        let fits = diff <= headroom;
        let sh_hi = if fits { diff } else { headroom + 1 };
        let e_out = if fits {
            lo.exp2
        } else {
            hi.exp2 - (headroom as i32) - 1
        };
        let hi_mag_al = mag_hi << sh_hi;
        let lo_mag_al = if fits {
            mag_lo
        } else {
            sticky_shr_u64(mag_lo, diff - headroom - 1)
        };

        let hi_neg = hi.acc < 0;
        let lo_neg = lo.acc < 0;
        let (out_neg, abs_sum) = if hi_neg == lo_neg {
            (hi_neg, hi_mag_al + lo_mag_al)
        } else if hi_mag_al >= lo_mag_al {
            (hi_neg, hi_mag_al - lo_mag_al)
        } else {
            (lo_neg, lo_mag_al - hi_mag_al)
        };
        if abs_sum == 0 {
            return Self::ZERO;
        }
        let shr_ovf = if abs_sum >= (1u64 << 63) {
            2u32
        } else if abs_sum >= (1u64 << 62) {
            1u32
        } else {
            0u32
        };
        let norm_mag = if shr_ovf != 0 {
            sticky_shr_u64(abs_sum, shr_ovf)
        } else {
            abs_sum
        };
        Self {
            acc: signed_from_mag_i64(out_neg, norm_mag),
            exp2: e_out + (shr_ovf as i32),
        }
        .canonicalize()
    }

    /// Merge a signed `i64` term at `2^term_exp2` into `self`.
    #[inline]
    pub fn merge_term(&mut self, term: i64, term_exp2: i32) {
        if term != 0 {
            *self = self.merge(Self::from_i64(term, term_exp2));
        }
    }

    /// Multiply by exact dyadic scale `(-1)^scale_neg * scale_sig * 2^scale_exp2` using `u128`
    /// intermediate math, preserving sticky LSB back into the `62`-bit window (`0` float drift).
    #[inline]
    pub const fn apply_dyadic_scale(
        self,
        scale_neg: bool,
        scale_sig: u32,
        scale_exp2: i32,
    ) -> Self {
        if self.acc == 0 || scale_sig == 0 {
            return Self::ZERO;
        }
        let out_neg = (self.acc < 0) ^ scale_neg;
        let prod: u128 = (self.acc.unsigned_abs() as u128) * (scale_sig as u128);
        let msb = 127 - prod.leading_zeros();
        let shr = if msb >= 61 { msb - 60 } else { 0 };
        let mag64 = sticky_shr_u128(prod, shr) as u64;
        Self {
            acc: signed_from_mag_i64(out_neg, mag64),
            exp2: self.exp2 + scale_exp2 + (shr as i32),
        }
        .canonicalize()
    }

    /// Return `true` when this accumulator holds exact zero.
    #[inline]
    pub const fn is_zero(self) -> bool {
        self.acc == 0
    }

    /// Construct a canonical `StickyAccI64` from a signed `i32` significand at `2^exp2`.
    #[inline]
    pub const fn from_i32(val: i32, exp2: i32) -> Self {
        Self::from_i64(val as i64, exp2)
    }

    /// Single final IEEE-754 `RNE` cast to `BF16` bits (`0` double-rounding).
    #[inline]
    pub fn to_bf16_rne(self) -> u16 {
        exact_dyadic_to_bf16_rne(self.acc as i128, self.exp2)
    }

    /// Single final IEEE-754 `RNE` cast to `FP16` bits (`0` double-rounding).
    #[inline]
    pub fn to_fp16_rne(self) -> u16 {
        exact_dyadic_to_fp16_rne(self.acc as i128, self.exp2)
    }

    /// Single final IEEE-754 `RNE` cast to `FP32` bits (`0` double-rounding).
    #[inline]
    pub fn to_f32_bits_rne(self) -> u32 {
        exact_dyadic_to_f32_bits_rne(self.acc as i128, self.exp2)
    }
}

/// Isolated 126-bit sign-magnitude sticky-LSB superaccumulator for `FP32`-scale / `FP32`-I/O paths.
///
/// Maintains invariant `mag < 2^126` (`102` guard bits above `FP32`), matching
/// `DirectMatrixCoreAndSuperacc.lean::sticky_lsb_superacc_rne_exact`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StickySuperAccI128 {
    pub is_neg: bool,
    pub mag: u128,
    pub exp2: i32,
}

impl StickySuperAccI128 {
    pub const ZERO: Self = Self {
        is_neg: false,
        mag: 0,
        exp2: 0,
    };

    #[inline]
    pub const fn canonicalize(self) -> Self {
        if self.mag == 0 {
            return Self::ZERO;
        }
        let tz = self.mag.trailing_zeros();
        Self {
            is_neg: self.is_neg,
            mag: self.mag >> tz,
            exp2: self.exp2 + (tz as i32),
        }
    }

    #[inline]
    pub const fn from_sign_mag(is_neg: bool, mag: u128, exp2: i32) -> Self {
        if mag == 0 {
            return Self::ZERO;
        }
        let msb = 127 - mag.leading_zeros();
        let shr = if msb >= 125 { msb - 124 } else { 0 };
        Self {
            is_neg,
            mag: sticky_shr_u128(mag, shr),
            exp2: exp2 + (shr as i32),
        }
        .canonicalize()
    }

    pub const fn merge(self, other: Self) -> Self {
        let a_zero = self.mag == 0;
        let b_zero = other.mag == 0;
        let swap = a_zero || (!b_zero && other.exp2 > self.exp2);
        let (hi, lo) = if swap { (other, self) } else { (self, other) };
        if lo.mag == 0 {
            return hi.canonicalize();
        }
        let msb_hi = 127 - hi.mag.leading_zeros();
        let headroom = if msb_hi < 124 { 124 - msb_hi } else { 0 };
        let diff_i64 = (hi.exp2 as i64) - (lo.exp2 as i64);
        let diff = if diff_i64 > (u32::MAX as i64) {
            u32::MAX
        } else {
            diff_i64 as u32
        };

        let fits = diff <= headroom;
        let sh_hi = if fits { diff } else { headroom + 1 };
        let e_out = if fits {
            lo.exp2
        } else {
            hi.exp2 - (headroom as i32) - 1
        };
        let hi_mag_al = hi.mag << sh_hi;
        let lo_mag_al = if fits {
            lo.mag
        } else {
            sticky_shr_u128(lo.mag, diff - headroom - 1)
        };

        let (out_neg, abs_sum) = if hi.is_neg == lo.is_neg {
            (hi.is_neg, hi_mag_al + lo_mag_al)
        } else if hi_mag_al >= lo_mag_al {
            (hi.is_neg, hi_mag_al - lo_mag_al)
        } else {
            (lo.is_neg, lo_mag_al - hi_mag_al)
        };
        if abs_sum == 0 {
            return Self::ZERO;
        }
        let shr_ovf = if abs_sum >= (1u128 << 127) {
            2u32
        } else if abs_sum >= (1u128 << 126) {
            1u32
        } else {
            0u32
        };
        Self {
            is_neg: out_neg,
            mag: sticky_shr_u128(abs_sum, shr_ovf),
            exp2: e_out + (shr_ovf as i32),
        }
        .canonicalize()
    }

    #[inline]
    pub fn merge_term(&mut self, is_neg: bool, mag: u128, exp2: i32) {
        if mag != 0 {
            *self = self.merge(Self::from_sign_mag(is_neg, mag, exp2));
        }
    }

    /// Return `true` when this accumulator holds exact zero.
    #[inline]
    pub const fn is_zero(self) -> bool {
        self.mag == 0
    }

    /// Multiply by exact dyadic scale `(-1)^scale_neg * scale_sig * 2^scale_exp2`, preserving
    /// sticky LSB inside the 126-bit window (safe for full 126-bit x 24-bit products via split hi/lo).
    pub const fn apply_dyadic_scale(
        self,
        scale_neg: bool,
        scale_sig: u32,
        scale_exp2: i32,
    ) -> Self {
        if self.mag == 0 || scale_sig == 0 {
            return Self::ZERO;
        }
        let out_neg = self.is_neg ^ scale_neg;
        let lo = self.mag & ((1u128 << 64) - 1);
        let hi = self.mag >> 64;
        let p_lo = lo * (scale_sig as u128);
        let p_hi = hi * (scale_sig as u128) + (p_lo >> 64);
        let low64 = p_lo & ((1u128 << 64) - 1);
        if p_hi < (1u128 << 62) {
            return Self {
                is_neg: out_neg,
                mag: (p_hi << 64) | low64,
                exp2: self.exp2 + scale_exp2,
            }
            .canonicalize();
        }
        let msb_hi = 127 - p_hi.leading_zeros();
        let shr = msb_hi - 61;
        let upper = p_hi << (64 - shr);
        let middle = low64 >> shr;
        let dropped = low64.trailing_zeros() < shr;
        let mag = (upper | middle) | (dropped as u128);
        let exp2 = self.exp2 + scale_exp2 + (shr as i32);
        Self {
            is_neg: out_neg,
            mag,
            exp2,
        }
        .canonicalize()
    }

    /// Single final IEEE-754 `RNE` cast to `FP32` bits.
    #[inline]
    pub fn to_f32_bits_rne(self) -> u32 {
        let sign_bit = if self.is_neg { 0x8000_0000u32 } else { 0u32 };
        exact_sign_mag_to_f32_bits_rne(sign_bit, self.mag, self.exp2)
    }

    /// Single final IEEE-754 `RNE` cast to `FP16` bits.
    #[inline]
    pub fn to_fp16_rne(self) -> u16 {
        let sign_bit = if self.is_neg { 0x8000u16 } else { 0u16 };
        exact_sign_mag_to_fp16_rne(sign_bit, self.mag, self.exp2)
    }

    /// Single final IEEE-754 `RNE` cast to `BF16` bits.
    #[inline]
    pub fn to_bf16_rne(self) -> u16 {
        let shrunk = if self.mag == 0 {
            return 0;
        } else {
            let msb = 127 - self.mag.leading_zeros();
            let shr = if msb >= 126 { msb - 125 } else { 0 };
            let m = sticky_shr_u128(self.mag, shr) as i128;
            let sig = if self.is_neg { -m } else { m };
            (sig, self.exp2 + (shr as i32))
        };
        exact_dyadic_to_bf16_rne(shrunk.0, shrunk.1)
    }
}

/// True transcendental `SiLU(x) = x / (1 + exp(-x))` for one `BF16` element.
///
/// Per `AGENTS.md`, hardware floats are permitted strictly for transcendental backbone ops (`exp`).
/// Exact `BF16` bit unpack and single final `RNE` pack surround the `exp(-x)` evaluation.
#[inline]
pub fn silu_bf16_transcendental(x_bf16: u16) -> u16 {
    let Some((is_neg, exp2, sig)) = bf16_to_exact_dyadic(x_bf16) else {
        // Preserve NaN/Inf bit pattern cleanly.
        return x_bf16;
    };
    if sig == 0 {
        return 0;
    }
    let sign_bit = if is_neg { 0x8000_0000u32 } else { 0u32 };
    let x_bits = exact_sign_mag_to_f32_bits_rne(sign_bit, sig as u128, exp2);
    let x_f32 = f32::from_bits(x_bits);
    let denom = 1.0f32 + (-x_f32).exp();
    let y_f32 = x_f32 / denom;
    match f32_bits_to_exact_dyadic(y_f32.to_bits()) {
        Some((neg, e, m)) => {
            let signed = if neg { -(m as i128) } else { m as i128 };
            exact_dyadic_to_bf16_rne(signed, e)
        }
        None => (y_f32.to_bits() >> 16) as u16,
    }
}

/// Multiply two exact `BF16` values (`silu(gate) * up`) in exact integer arithmetic with a single
/// final `RNE` cast to `BF16` (`0` float intermediates).
#[inline]
pub fn mul_bf16_exact_rne(a_bf16: u16, b_bf16: u16) -> u16 {
    let (Some((neg_a, exp_a, sig_a)), Some((neg_b, exp_b, sig_b))) =
        (bf16_to_exact_dyadic(a_bf16), bf16_to_exact_dyadic(b_bf16))
    else {
        return 0x7FC0;
    };
    if sig_a == 0 || sig_b == 0 {
        return 0;
    }
    let prod = (sig_a as i128) * (sig_b as i128);
    let signed = if neg_a ^ neg_b { -prod } else { prod };
    exact_dyadic_to_bf16_rne(signed, exp_a + exp_b)
}
