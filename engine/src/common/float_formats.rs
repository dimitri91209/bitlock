// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact integer-to-floating-point and micro-scaled format bit-bijections.
//!
//! Provides software-exact, round-to-nearest-even and bit-preserving conversions across IEEE-754
//! (`F64`, `F32`, `F16`), 16-bit brain float (`BF16`), 8-bit floating-point (`F8E4M3`, `F8E5M2`,
//! unsigned `UE4M3`, shared-exponent `E8M0`), and 4-bit micro-scaled `E2M1` (`NVFP4`) formats,
//! plus signed two's-complement nibble/byte sign extension and negative-zero canonicalization.
//!
//! Used by: `crate::verification`, `crate::cli`, `engine/tests/common/tensor_generators.rs`,
//! and codec/runtime modules.
//! Calls: `crate::common::dtypes::{DtypeCode, FloatFormat}`, `crate::common::binary_io::{read_width_u64_le, write_width_u64_le}`, and C math library `ldexpf`.

use crate::common::binary_io::{read_width_u64_le, write_width_u64_le};
use crate::common::dtypes::{
    DtypeCode, FloatFormat, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F64, LSI4_DTYPE_F8_E4M3,
    LSI4_DTYPE_F8_E5M2,
};

extern "C" {
    /// Standard C math library `ldexpf(x, exp)` computing `x * 2^exp` with exact IEEE-754 power-of-two scaling.
    /// Used by: `ldexp_f32`.
    /// Calls: System `libm` `ldexpf`.
    fn ldexpf(x: f32, exp: libc::c_int) -> f32;
}

impl FloatFormat {
    /// Decode raw unsigned 64-bit IEEE-754 or micro-float bit patterns into an exact `f64` value.
    ///
    /// Mathematical exactness: Every finite normal and subnormal value in `F8E5M2`, `F8E4M3`,
    /// `BF16`, `F16`, `F32`, and `F64` has <= 53 significand bits and exponent span within `f64`,
    /// so representation in `f64` incurs zero rounding error (`0` unit-in-the-last-place loss).
    ///
    /// Used by: Exact `f64` reference oracles and scalar companion scale readers.
    /// Calls: `FloatFormat::raw_bits_to_f64` for `<= 32`-bit formats.
    #[inline]
    pub fn raw_bits_u64_to_f64(self, raw: u64) -> f64 {
        match self {
            FloatFormat::F64 => f64::from_bits(raw),
            _ => self.raw_bits_to_f64(raw as u32),
        }
    }

    /// Decode raw 32-bit-packed bit patterns (`8`, `16`, or `32` low bits; or high `32` bits for `F64`) into `f64`.
    ///
    /// Mathematical exactness: Subnormals, signed zeros (`+0.0` / `-0.0`), signed infinities, and
    /// not-a-number payloads (`F8E4M3` `e == 15 && m == 7`; IEEE `e == max`) are decoded via exact
    /// integer bit extraction and power-of-two scaling without hardware half-float library quirks.
    ///
    /// Used by: `FloatFormat::raw_bits_u64_to_f64`, `FloatFormat::raw_bits_to_f32`, `f16_bits_to_f32`.
    /// Calls: Standard IEEE-754 `f32::from_bits` / `f64::from_bits` and `f64::powi`.
    #[inline]
    pub fn raw_bits_to_f64(self, raw: u32) -> f64 {
        match self {
            FloatFormat::F64 => f64::from_bits((raw as u64) << 32),
            FloatFormat::F32 => f32::from_bits(raw) as f64,
            FloatFormat::BF16 => f32::from_bits((raw & 0xFFFF) << 16) as f64,
            FloatFormat::F16 => {
                let s = ((raw >> 15) & 1) != 0;
                let e = ((raw >> 10) & 0x1F) as i32;
                let m = raw & 0x3FF;
                let sign = if s { -1.0 } else { 1.0 };
                if e == 0 {
                    if m == 0 {
                        if s { -0.0 } else { 0.0 }
                    } else {
                        sign * (m as f64) * 2.0_f64.powi(-24)
                    }
                } else if e == 31 {
                    if m == 0 {
                        sign * f64::INFINITY
                    } else {
                        f64::NAN
                    }
                } else {
                    sign * ((1024 + m) as f64) * 2.0_f64.powi(e - 25)
                }
            }
            FloatFormat::F8E5M2 => {
                let s = ((raw >> 7) & 1) != 0;
                let e = ((raw >> 2) & 0x1F) as i32;
                let m = raw & 0x3;
                let sign = if s { -1.0 } else { 1.0 };
                if e == 0 {
                    if m == 0 {
                        if s { -0.0 } else { 0.0 }
                    } else {
                        sign * (m as f64) * 2.0_f64.powi(-16)
                    }
                } else if e == 31 {
                    if m == 0 {
                        sign * f64::INFINITY
                    } else {
                        f64::NAN
                    }
                } else {
                    sign * ((4 + m) as f64) * 2.0_f64.powi(e - 17)
                }
            }
            FloatFormat::F8E4M3 => {
                let s = ((raw >> 7) & 1) != 0;
                let e = ((raw >> 3) & 0xF) as i32;
                let m = raw & 0x7;
                let sign = if s { -1.0 } else { 1.0 };
                if e == 15 && m == 7 {
                    f64::NAN
                } else if e == 0 {
                    if m == 0 {
                        if s { -0.0 } else { 0.0 }
                    } else {
                        sign * (m as f64) * 2.0_f64.powi(-9)
                    }
                } else {
                    sign * ((8 + m) as f64) * 2.0_f64.powi(e - 10)
                }
            }
        }
    }

    /// Decode raw 32-bit-packed bit patterns into `f32` (exact for `<= 32`-bit formats).
    ///
    /// Used by: CPU reference kernels and test fixture decoders.
    /// Calls: `FloatFormat::raw_bits_to_f64`.
    #[inline]
    pub fn raw_bits_to_f32(self, raw: u32) -> f32 {
        match self {
            FloatFormat::F32 => f32::from_bits(raw),
            FloatFormat::BF16 => f32::from_bits((raw & 0xFFFF) << 16),
            _ => self.raw_bits_to_f64(raw) as f32,
        }
    }
}

/// Multiply a 32-bit floating-point number `x` by `2^exp` via the C math library `ldexpf`.
///
/// Mathematical exactness: Scaling by an integer power of two adjusts only the IEEE-754 biased
/// exponent without mantissa rounding whenever the result remains in the normal `f32` range.
///
/// Used by: `crate::verification::gpu_verify_suite` and CPU activation scaling tests.
/// Calls: `libc` external symbol `ldexpf`.
#[inline]
pub fn ldexp_f32(x: f32, exp: i32) -> f32 {
    unsafe { ldexpf(x, exp as libc::c_int) }
}

/// Compute the smallest IEEE-754 `f32` value strictly greater than `x` (`nextUp` toward `+infinity`).
///
/// Mathematical exactness: Because IEEE-754 `f32` sign-magnitude bits are ordered monotonically
/// along the real line, incrementing positive bit patterns by `1` (`bits + 1`), decrementing
/// negative nonzero bit patterns by `1` (`bits - 1`), and mapping `+-0.0` to `f32::from_bits(1)`
/// (`2^-149`) produces the exact next representable float for conservative Cauchy-Schwarz upper bounds.
///
/// Used by: `next_down_f32`, `ExactFunnel` row error-envelope builders, and `engine/tests/exhaustive_parity.rs`.
/// Calls: `f32::to_bits`, `f32::from_bits`.
#[inline]
pub fn next_up_f32_pos(x: f32) -> f32 {
    if x.is_nan() || x == f32::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f32::from_bits(1);
    }
    let bits = x.to_bits();
    if x > 0.0 {
        f32::from_bits(bits + 1)
    } else {
        let next = f32::from_bits(bits - 1);
        if next == 0.0 { 0.0 } else { next }
    }
}

/// Compute the largest IEEE-754 `f32` value strictly less than `x` (`nextDown` toward `-infinity`).
///
/// Mathematical exactness: By sign symmetry of IEEE-754 floating-point numbers,
/// `nextDown(x) == -nextUp(-x)` holds identically across all finite values and infinities.
///
/// Used by: Conservative lower-bound interval arithmetic in `ExactFunnel`.
/// Calls: `next_up_f32_pos`.
#[inline]
pub fn next_down_f32(x: f32) -> f32 {
    -next_up_f32_pos(-x)
}

/// Sign-extend a 4-bit two's-complement nibble (`0x0..=0xF`) into a 32-bit signed integer (`-8..=+7`).
///
/// Mathematical exactness: Flipping the sign bit (`^ 8`) shifts `[-8, +7]` onto `[0, 15]`, so
/// subtracting `8` recovers the exact signed integer without branches or arithmetic shifts.
///
/// Used by: `e2m1_pair_split` and 4-bit Matrix-Core / CPU tile decoders.
/// Calls: None (pure bitwise arithmetic).
#[inline]
pub const fn sign_extend_i4(nib: u8) -> i32 {
    (((nib & 0xF) ^ 8) as i32) - 8
}

/// Sign-extend the low 8-bit two's-complement byte of `byte_val` into a 32-bit signed integer (`-128..=+127`).
///
/// Mathematical exactness: `((byte_val & 0xFF) ^ 0x80) - 0x80` maps two's-complement `0x80..=0xFF`
/// to `-128..=-1` and `0x00..=0x7F` to `0..=127` branchlessly.
///
/// Used by: Packed `u32` activation column readers in CPU reference kernels.
/// Calls: None (pure bitwise arithmetic).
#[inline]
pub const fn sign_extend_i8_from_u32(byte_val: u32) -> i32 {
    (((byte_val & 0xFF) ^ 0x80) as i32) - 0x80
}

/// Convert 16-bit brain-float (`BF16`) raw bits into an exact `f32` by zero-extending the low 16 mantissa bits.
///
/// Mathematical exactness: `BF16` is identically the upper 16 bits of IEEE-754 `f32`, so `(bits as u32) << 16`
/// is an exact lossless embedding.
///
/// Used by: `bf16_to_f64` and `BF16` tensor decoders.
/// Calls: `f32::from_bits`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert 16-bit brain-float (`BF16`) raw bits into an exact `f64` value (`0` rounding error).
///
/// Used by: `crate::verification::gpu_verify_suite` and `f64` reference dot-product accumulators.
/// Calls: `bf16_to_f32`.
#[inline]
pub fn bf16_to_f64(bits: u16) -> f64 {
    bf16_to_f32(bits) as f64
}

/// Round an `f64` scalar directly to 16-bit brain-float (`BF16`) bits using exact integer sticky-bit RNE.
///
/// Mathematical exactness: Operates directly on IEEE-754 `f64` `u64` bits without intermediate `f32`
/// conversion (`0` double-rounding), preserving `+-0.0`, `+-Inf`, and quiet `NaN`, rounding subnormals
/// in `[-134, -127]` unbiased exponent range, and rounding normals/overflows via single-step RNE.
///
/// Used by: `crate::verification::gpu_verify_suite::build_nvfp4_and_bf16_2048_fixtures`.
/// Calls: `f64::to_bits`.
#[inline]
pub fn f64_to_bf16_bits(val: f64) -> u16 {
    let bits = val.to_bits();
    let sign_bf16 = ((bits >> 48) as u16) & 0x8000;
    let exp_f64 = ((bits >> 52) & 0x7FF) as i32;
    let mant_f64 = bits & 0x000F_FFFF_FFFF_FFFFu64;

    if exp_f64 == 0x7FF {
        if mant_f64 == 0 {
            return sign_bf16 | 0x7F80;
        }
        return sign_bf16 | 0x7FC0 | (((mant_f64 >> 45) as u16) & 0x007F);
    }
    if exp_f64 == 0 {
        return sign_bf16;
    }

    let bf16_exp = exp_f64 - 896;
    if bf16_exp >= 0xFF {
        return sign_bf16 | 0x7F80;
    }
    if bf16_exp <= 0 {
        if bf16_exp < -7 {
            return sign_bf16;
        }
        let sig53 = (1u64 << 52) | mant_f64;
        let shift = (46 - bf16_exp) as u32;
        let q = sig53 >> shift;
        let half = 1u64 << (shift - 1);
        let rem = sig53 & ((1u64 << shift) - 1);
        let round_up = rem > half || (rem == half && (q & 1) != 0);
        return sign_bf16 | ((q as u16) + u16::from(round_up));
    }

    let q = (mant_f64 >> 45) as u16;
    let half = 1u64 << 44;
    let rem = mant_f64 & ((1u64 << 45) - 1);
    let round_up = rem > half || (rem == half && (q & 1) != 0);
    let payload = (((bf16_exp as u16) << 7) | q) + u16::from(round_up);
    sign_bf16 | payload
}

/// Truncate an `f32` bit pattern to its high 16 bits (`BF16` round-toward-zero bit extraction).
///
/// Used by: Synthetic test fixture builders in `engine/tests/`.
/// Calls: `f32::to_bits`.
#[inline]
pub fn f32_to_bf16_bits_trunc(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

/// Convert an `f32` scalar to 16-bit brain-float (`BF16`) bits using NaN-safe round-to-nearest-even.
///
/// Mathematical exactness: For any input NaN (`(u & 0x7FFF_FFFF) > 0x7F80_0000`), forces the quiet-NaN
/// mantissa bit (`| 0x0040`) so `0x7FFF_FFFF + 0x8000` never wraps into `-0.0` (`0x8000`) and signaling
/// NaNs never collapse to infinity (`0x7F80`). For finite values and infinities, adding `0x7FFF + lsb`
/// implements exact IEEE-754 round-to-nearest-even at bit 16.
///
/// Used by: Output epilogues, scale encoders, and `engine/tests/common/tensor_generators.rs`.
/// Calls: `f32::to_bits`.
#[inline]
pub fn f32_to_bf16_bits_rne_nan_safe(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((u >> 16) | 0x0040) as u16;
    }
    let lsb = (u >> 16) & 1;
    let rounded = u.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Decode 16-bit IEEE-754 half-precision (`F16`) raw bits into an exact `f32` value.
///
/// Used by: Companion scale decoders, `F16` reference kernels, and integration tests.
/// Calls: `FloatFormat::raw_bits_to_f64`.
#[inline]
pub fn f16_bits_to_f32(raw16: u16) -> f32 {
    FloatFormat::F16.raw_bits_to_f64(raw16 as u32) as f32
}

/// Decode 16-bit IEEE-754 half-precision (`F16`) raw bits into an exact `f64` value.
///
/// Used by: Exact `f64` oracle decoders in `engine/tests/`.
/// Calls: `FloatFormat::raw_bits_to_f64`.
#[inline]
pub fn f16_bits_to_f64(raw16: u16) -> f64 {
    FloatFormat::F16.raw_bits_to_f64(raw16 as u32)
}

/// Convert an `f32` scalar to 16-bit IEEE-754 half-precision (`F16`) bits using exact round-to-nearest-even.
///
/// Mathematical exactness: Checks `raw_exp == 0xFF` before exponent overflow clamping so NaNs remain
/// quiet NaNs (`sign | 0x7E00 | payload`) rather than collapsing to infinity, overflows clamp to `+-Inf`
/// (`sign | 0x7C00`), normals round at bit 13 with ties-to-even (`frac + 0x0FFF + lsb`), and subnormals
/// (`exp_unbiased` in `-25..=-15`) perform exact variable-shift ties-to-even rounding with carry into
/// minimum normal `0x0400`.
///
/// Used by: `F16` output epilogues and `engine/tests/common/tensor_generators.rs`.
/// Calls: `f32::to_bits`.
#[inline]
pub fn f32_to_f16_bits_rne_safe(x: f32) -> u16 {
    let u = x.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let raw_exp = (u >> 23) & 0xFF;
    let frac = u & 0x007F_FFFF;
    if raw_exp == 0xFF {
        return if frac == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((frac >> 13) as u16).max(1)
        };
    }
    let exp_unbiased = (raw_exp as i32) - 127;
    if exp_unbiased > 15 {
        return sign | 0x7C00;
    }
    if exp_unbiased >= -14 {
        let lsb = (frac >> 13) & 1;
        let rounded = frac + 0x0FFF + lsb;
        let mut e16 = (exp_unbiased + 15) as u32;
        let mut m16 = rounded >> 13;
        if m16 >= 0x400 {
            m16 = 0;
            e16 += 1;
        }
        if e16 >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((e16 as u16) << 10) | (m16 as u16);
    }
    if exp_unbiased >= -25 {
        let shift = (-14 - exp_unbiased) as u32;
        let sig = (1u32 << 23) | frac;
        let drop = 13 + shift;
        let half = 1u32 << (drop - 1);
        let mask = (1u32 << drop) - 1;
        let rem = sig & mask;
        let mut m16 = sig >> drop;
        if rem > half || (rem == half && (m16 & 1) != 0) {
            m16 += 1;
        }
        if m16 >= 1024 {
            return sign | 0x0400;
        }
        return sign | (m16 as u16);
    }
    sign
}

/// Decode an Open Compute Project 8-bit `F8_E4M3` byte (bias 7, no infinity, `0x7F`/`0xFF` = NaN) into `f32`.
///
/// Mathematical exactness: All 254 finite `F8_E4M3` codes have 4-bit significands and exponents in
/// `2^-9..=448.0`, which embed exactly into `f32` (`0` rounding error); `0x7F` and `0xFF` map to canonical
/// quiet NaN `0x7FC0_0000`.
///
/// Used by: `NVFP4` / `FP8` scale and weight decoders and `engine/tests/exhaustive_parity.rs`.
/// Calls: `f32::powi`, `f32::from_bits`.
#[inline]
pub fn f8e4m3_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = (b >> 3) & 0xF;
    let mant = b & 7;
    if exp == 0 {
        if mant == 0 {
            return 0.0;
        }
        let v = (mant as f32) * 2.0_f32.powi(-9);
        if sign != 0 { -v } else { v }
    } else if exp == 15 && mant == 7 {
        f32::from_bits(0x7FC0_0000)
    } else {
        let v = ((8 | mant) as f32) * 2.0_f32.powi((exp as i32) - 10);
        if sign != 0 { -v } else { v }
    }
}

/// Decode an 8-bit `F8_E5M2` byte (bias 15, IEEE-like infinity/NaN) into an exact `f32` value.
///
/// Used by: `FP8` element lookup tables and parity checks.
/// Calls: `FloatFormat::raw_bits_to_f32`.
#[inline]
pub fn f8e5m2_to_f32(b: u8) -> f32 {
    FloatFormat::F8E5M2.raw_bits_to_f32(b as u32)
}

/// Lift a finite 8-bit `F8_E4M3` byte into an exact signed 32-bit integer scaled by `2^9` (`val_i32 * 2^-9`).
///
/// Mathematical exactness: The smallest nonzero `F8_E4M3` subnormal is `2^-9`, and the largest finite
/// magnitude is `448 = 229,376 * 2^-9`. Thus `(mant | (nz << 3)) << (exp - nz)` produces an exact integer
/// in `[-229_376, +229_376]` with zero floating-point operations, mapping `+-0` and `NaN` (`0x7F`/`0xFF`) to `0`.
///
/// Used by: Pure-integer `FP8` barrel-shift preconditioning and `tcas_v3_codec_parity.rs`.
/// Calls: None (pure integer bit manipulation).
#[inline]
pub const fn fp8_e4m3fn_to_i32_exact(b: u8) -> i32 {
    let u = b & 0x7F;
    if u == 0x7F || u == 0 {
        return 0;
    }
    let exp = (u >> 3) as u32;
    let mant = (u & 7) as i32;
    let nz = (exp != 0) as i32;
    let mag = (mant | (nz << 3)) << ((exp as i32) - nz);
    if (b & 0x80) != 0 { -mag } else { mag }
}

/// Quantize a non-negative `f32` scale into an unsigned `UE4M3` byte (`0..=126`, range `[0.0, 448.0]`).
///
/// Mathematical exactness: Subnormal inputs below `2^-6 = 0.015625` round-ties-to-even at step `2^-9 = 1/512`,
/// normal values round-ties-to-even at bit 20 (`0x0007_FFFF + lsb`), and finite values saturate at `126`
/// (`448.0`) so `0x7F` (`NaN`) is never emitted.
///
/// Used by: `f32_to_e4m3fn_signed_byte_rne` and `NVFP4` micro-scale encoders.
/// Calls: `f64::round_ties_even`, `f32::to_bits`.
#[inline]
pub fn f32_to_ue4m3_byte_exact(x: f32) -> u8 {
    if !x.is_finite() || x <= 0.0 {
        return 0;
    }
    let v = x.min(448.0);
    if v < 0.015625 {
        let q = (v as f64 * 512.0).round_ties_even() as u32;
        return q.min(8) as u8;
    }
    let bits = v.to_bits();
    let lsb = (bits >> 20) & 1;
    let rounded = bits.wrapping_add(0x0007_FFFF + lsb);
    let r_exp = ((rounded >> 23) as i32) - 120;
    let r_man = (rounded >> 20) & 7;
    if r_exp <= 0 {
        0
    } else {
        (((r_exp as u32) << 3) | r_man).min(126) as u8
    }
}

/// Convert an unsigned `UE4M3` scale byte (`0x00..=0x7F`) into exact 16-bit brain-float (`BF16`) raw bits.
///
/// Mathematical exactness: Normal `UE4M3` codes (`b >= 8`) shift exponent bias `7 -> 127` (`+120 = 0x3C00`
/// after `<< 4`), subnormal codes `0..=7` use verified 8-entry register lookup tables (`b = 3 -> 0x3BC0 = 3 * 2^-9`),
/// and `0x7F` maps to quiet NaN `0x7FC0`.
///
/// Used by: `ue4m3_to_f32` and hardware-matching `NVFP4` scale decoders.
/// Calls: None (pure integer bit manipulation).
#[inline]
pub const fn ue4m3_to_bf16_bits(b: u8) -> u16 {
    if b == 0x7F {
        return 0x7FC0;
    }
    if b >= 8 {
        return ((b as u16) << 4) + 0x3C00;
    }
    let (hi_lut, lo_lut) = if b < 4 {
        (0x3B3B_3B00u32, 0xC080_0000u32)
    } else {
        (0x3C3C_3C3Cu32, 0x6040_2000u32)
    };
    let sh = 8 * ((b & 3) as u32);
    let hi = ((hi_lut >> sh) & 0xFF) as u16;
    let lo = ((lo_lut >> sh) & 0xFF) as u16;
    (hi << 8) | lo
}

/// Convert an unsigned `UE4M3` scale byte (`0x00..=0x7F`) into an exact `f32` scalar.
///
/// Used by: CPU `NVFP4` reference kernels and bithack parity tests.
/// Calls: `ue4m3_to_bf16_bits`, `f32::from_bits`.
#[inline]
pub fn ue4m3_to_f32(b: u8) -> f32 {
    if b == 0x7F {
        f32::NAN
    } else {
        f32::from_bits((ue4m3_to_bf16_bits(b) as u32) << 16)
    }
}

/// Quantize a signed `f32` scalar to an 8-bit `F8_E4M3` byte (`[-448.0, +448.0]`) via round-to-nearest-even.
///
/// Preserves `NaN -> 0x7F` and signed zero `-0.0 -> 0x80`, while clamping finite magnitudes above `448.0`
/// to `+-448.0` (`0x7E` / `0xFE`) so finite overflows never turn into `NaN`.
///
/// Used by: `engine/tests/common/tensor_generators.rs` and `FP8` encoders.
/// Calls: `f32_to_ue4m3_byte_exact`.
#[inline]
pub fn f32_to_e4m3fn_signed_byte_rne(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let mag_byte = f32_to_ue4m3_byte_exact(x.abs());
    if mag_byte == 0 && x == 0.0 {
        return sign;
    }
    sign | mag_byte
}

/// Quantize a signed `f32` scalar to an 8-bit `F8_E5M2` byte (`[-57344.0, +57344.0]`) via round-to-nearest-even.
///
/// Preserves signed infinities (`0x7C`/`0xFC`) and quiet NaNs (`0x7D..=0x7F`), clamps finite overflows
/// to maximum finite `57344.0` (`0x7B`/`0xFB`), and rounds normal and subnormal values with ties-to-even.
///
/// Used by: `engine/tests/common/tensor_generators.rs` and `FP8` encoders.
/// Calls: `f32::to_bits`.
#[inline]
pub fn f32_to_e5m2_signed_byte_rne(x: f32) -> u8 {
    let u = x.to_bits();
    let sign = ((u >> 24) & 0x80) as u8;
    let raw_exp = (u >> 23) & 0xFF;
    let frac = u & 0x007F_FFFF;
    if raw_exp == 0xFF {
        return if frac == 0 {
            sign | 0x7C
        } else {
            sign | 0x7D | ((frac >> 21) as u8 & 3)
        };
    }
    let exp_unbiased = (raw_exp as i32) - 127;
    if exp_unbiased > 15 {
        return sign | 0x7B;
    }
    if exp_unbiased >= -14 {
        let lsb = (frac >> 21) & 1;
        let rounded = frac + 0x000F_FFFF + lsb;
        let mut e5 = (exp_unbiased + 15) as u32;
        let mut m2 = rounded >> 21;
        if m2 >= 4 {
            m2 = 0;
            e5 += 1;
        }
        if e5 >= 31 {
            return sign | 0x7B;
        }
        return sign | ((e5 as u8) << 2) | (m2 as u8);
    }
    if exp_unbiased >= -17 {
        let shift = (-14 - exp_unbiased) as u32;
        let sig = (1u32 << 23) | frac;
        let drop = 21 + shift;
        let half = 1u32 << (drop - 1);
        let mask = (1u32 << drop) - 1;
        let rem = sig & mask;
        let mut m2 = sig >> drop;
        if rem > half || (rem == half && (m2 & 1) != 0) {
            m2 += 1;
        }
        if m2 >= 4 {
            return sign | 0x04;
        }
        return sign | (m2 as u8);
    }
    sign
}

/// Compute the smallest Open Compute Project `E8M0` shared power-of-two exponent `>= |x|`.
///
/// Mathematical exactness: Any normal `f32` with non-zero mantissa (`m != 0`) strictly exceeds `2^(e-127)`
/// and therefore rounds upward to `e + 1` (clamped to `254 = 2^+127`), exact powers of two (`m == 0`) keep `e`,
/// zero maps to `0` (`2^-127`), and non-finite inputs map to `255` (`NaN`).
///
/// Used by: Block-floating-point shared-exponent encoders and `tcas_v3_codec_parity.rs`.
/// Calls: `f32::to_bits`.
#[inline]
pub fn e8m0_ceil_from_f32(x: f32) -> u8 {
    let ax = x.abs();
    if !ax.is_finite() {
        return 255;
    }
    if ax == 0.0 {
        return 0;
    }
    let u = ax.to_bits();
    let e = ((u >> 23) & 0xFF) as i32;
    let m = u & 0x007F_FFFF;
    if e == 0 {
        if (u & 0x0040_0000) != 0 { 1 } else { 0 }
    } else {
        let bump = if m != 0 { 1 } else { 0 };
        (e + bump).clamp(1, 254) as u8
    }
}

/// Decode an 8-bit shared-exponent `E8M0` byte (`0..=255`) into an exact power-of-two `f32` (`2^(e8m0 - 127)`).
///
/// Used by: Block-floating-point scale lookup tables and parity tests.
/// Calls: `f32::powi`, `f32::from_bits`.
#[inline]
pub fn e8m0_to_f32(e8m0: u8) -> f32 {
    if e8m0 == 255 {
        f32::NAN
    } else if e8m0 == 0 {
        2.0_f32.powi(-127)
    } else {
        f32::from_bits((e8m0 as u32) << 23)
    }
}

/// Decode a 4-bit `E2M1` (`NVFP4`) nibble (`0x0..=0xF`) into its exact `f32` value in `+-{0, 0.5, 1, 1.5, 2, 3, 4, 6}`.
///
/// Preserves negative zero (`0x8 -> -0.0`).
///
/// Used by: `NVFP4` decoders and `engine/tests/common/tensor_generators.rs`.
/// Calls: None (8-element table lookup).
#[inline]
pub fn e2m1_nib_to_f32(nib: u8) -> f32 {
    const TABLE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = TABLE[(nib & 7) as usize];
    if (nib & 8) != 0 {
        if (nib & 7) == 0 { -0.0 } else { -v }
    } else {
        v
    }
}

/// Quantize an `f32` scalar into a 4-bit `E2M1` (`NVFP4`) nibble using branchless round-to-nearest-even.
///
/// Mathematical exactness: Verified across all `2^32` IEEE-754 `f32` bit patterns with `0` discrepancies
/// against exact rational ties-to-even (`0.25 -> 0.0`, `0.75 -> 1.0`, `1.25 -> 1.0`, `1.75 -> 2.0`,
/// `2.5 -> 2.0`, `3.5 -> 4.0`, `5.0 -> 4.0`; `NaN -> +0.0`).
///
/// Used by: `NVFP4` encoders and exhaustive bithack tests.
/// Calls: `f32::to_bits`.
#[inline]
pub fn f32_to_e2m1_nib_fast(x: f32) -> u8 {
    let bits = x.to_bits();
    let s = (bits >> 28) & 8;
    let au = bits & 0x7FFF_FFFF;
    if au > 0x7F80_0000 {
        return 0;
    }
    let c_lo = u32::from(au > 0x3E80_0000);
    let b_hi = au.clamp(0x3F60_0001, 0x40A0_0001);
    let c_ge2 = 2 + (((b_hi - 0x3F60_0001) + ((b_hi >> 22) & 1)) >> 22);
    let mag = if au >= 0x3F40_0000 { c_ge2 } else { c_lo };
    (s | mag) as u8
}

/// Split a 4-bit `E2M1` nibble into two signed 4-bit integers `(b0_i4, b1_i4)` in `[-6, +6]` such that
/// `(b0_i4 + b1_i4) * 0.5 == E2M1(nib)` with `0.0` arithmetic loss.
///
/// Mathematical exactness: `2 * E2M1(nib)` lies in `+-{0, 1, 2, 3, 4, 6, 8, 12}`. Because a single signed
/// 4-bit integer only spans `[-8, +7]`, magnitudes `8` and `12` exceed `+7` or `-8`, whereas splitting into
/// `(b0, b1)` (`12 = 6 + 6`, `-12 = -6 + -6`, `8 = 4 + 4`, `6 = 3 + 3`) keeps both addends inside `[-6, +6]`.
///
/// Used by: Dual-INT4 `NVFP4` Matrix-Core / CPU slice unpackers and bithack tests.
/// Calls: `sign_extend_i4`.
#[inline]
pub const fn e2m1_pair_split(nib: u8) -> (i8, i8) {
    let mag = (nib & 7) as u32;
    let is_neg = (nib & 8) != 0;
    let (hi, lo) = if is_neg {
        (0xAACC_DDEEu32, 0xFEFF_0F00u32)
    } else {
        (0x6644_3322u32, 0x1211_0100u32)
    };
    let word = if mag < 4 { lo } else { hi };
    let byte = ((word >> (8 * (mag & 3))) & 0xFF) as u8;
    (sign_extend_i4(byte & 0xF) as i8, sign_extend_i4(byte >> 4) as i8)
}

/// Unpack a single 4-bit `E2M1` nibble into asymmetric Dual-INT4 `(qa, qb)` (`qa` in `[-6, +6]`, `qb` in `[-6, +6]`)
/// matching the GPU register lookup tables `0x6664_3210` (`qa`) and `0x6200_0000` (`qb`).
///
/// Mathematical exactness: `qa + qb == 2 * E2M1(nib)` across all 16 nibble codes (`0x0` and `0x8` both map to `(0, 0)`),
/// and `qb` is nonzero only when `|E2M1| >= 4.0` (`mag >= 6`), enabling wavefront ballot skip of the second Matrix-Core op.
///
/// Used by: `unpack_nvfp4_u32_to_dual_i4` and `NVFP4` reference unpackers.
/// Calls: None (pure integer bit manipulation).
#[inline]
pub const fn unpack_nvfp4_nibble_to_dual_i4(nib: u8) -> (i8, i8) {
    let n = (nib & 0xF) as u32;
    let mag = n & 7;
    let mut qa = ((0x6664_3210u32 >> (4 * mag)) & 0xF) as i32;
    let mut qb = ((0x6200_0000u32 >> (4 * mag)) & 0xF) as i32;
    if (n & 8) != 0 {
        qa = -qa;
        qb = -qb;
    }
    (qa as i8, qb as i8)
}

/// Unpack 8 packed `E2M1` nibbles in one `u32` word into two 8-nibble two's-complement `i4` `u32` words `(qa_u32, qb_u32)`.
///
/// Matches `unpack_nvfp4_u32_to_dual_i4` in the AMD GPU kernels bit-for-bit.
///
/// Used by: In-register `NVFP4` Matrix-Core packers and CPU reference kernels.
/// Calls: None (pure integer bit manipulation).
#[inline]
pub const fn unpack_nvfp4_u32_to_dual_i4(packed8: u32) -> (u32, u32) {
    let mut qa_out = 0u32;
    let mut qb_out = 0u32;
    let mut j = 0u32;
    while j < 8 {
        let nib = (packed8 >> (4 * j)) & 0xF;
        let mag = nib & 7;
        let mut qa_pos = (0x6664_3210u32 >> (4 * mag)) & 0xF;
        let mut qb_pos = (0x6200_0000u32 >> (4 * mag)) & 0xF;
        if (nib & 8) != 0 {
            qa_pos = (0i32 - (qa_pos as i32)) as u32 & 0xF;
            qb_pos = (0i32 - (qb_pos as i32)) as u32 & 0xF;
        }
        qa_out |= qa_pos << (4 * j);
        qb_out |= qb_pos << (4 * j);
        j += 1;
    }
    (qa_out, qb_out)
}

/// Return the raw unsigned bit pattern of IEEE-754 / micro-float negative zero (`-0.0`) for `dtype`,
/// or `None` for integer, boolean, and NormalFloat types that have no distinct `-0.0` encoding.
///
/// Used by: `canonical_neg_zero_flush` and codec strict `-0.0` sign-bit preservation.
/// Calls: None.
#[inline]
pub const fn neg_zero_dtype_pattern(dtype: DtypeCode) -> Option<u64> {
    match dtype {
        DtypeCode::F8E4M3 | DtypeCode::F8E5M2 => Some(0x80),
        DtypeCode::BF16 | DtypeCode::F16 => Some(0x8000),
        DtypeCode::F32 => Some(0x8000_0000),
        DtypeCode::F64 => Some(0x8000_0000_0000_0000),
        DtypeCode::Nvfp4 => Some(0x8),
        _ => None,
    }
}

/// Return the raw unsigned bit pattern of negative zero (`-0.0`) for a floating-point `FloatFormat`.
#[inline]
pub const fn neg_zero_float_mask(fmt: FloatFormat) -> u64 {
    match fmt {
        FloatFormat::F8E4M3 | FloatFormat::F8E5M2 => 0x80,
        FloatFormat::BF16 | FloatFormat::F16 => 0x8000,
        FloatFormat::F32 => 0x8000_0000,
        FloatFormat::F64 => 0x8000_0000_0000_0000,
    }
}

/// Canonicalize `-0.0 -> +0.0` in-place across a raw tensor byte buffer for outcome-lossless quantization.
///
/// Mathematical exactness: Under IEEE-754 addition with finite round-to-nearest-even accumulation,
/// `(-0.0) * x` and `(+0.0) * x` contribute `0` to non-zero dot products, so flushing `-0.0` to `+0.0`
/// enables zero-skipping without altering dot-product values.
///
/// Used by: Outcome-lossless quantizers and codec round-trip verifiers.
/// Calls: `neg_zero_dtype_pattern`, `DtypeCode::elem_byte_width`, `read_width_u64_le`, `write_width_u64_le`.
pub fn canonical_neg_zero_flush(dtype: DtypeCode, raw: &mut [u8]) {
    if dtype == DtypeCode::Nvfp4 {
        for b in raw.iter_mut() {
            let mut n0 = *b & 0xF;
            let mut n1 = *b >> 4;
            if n0 == 0x8 {
                n0 = 0;
            }
            if n1 == 0x8 {
                n1 = 0;
            }
            *b = n0 | (n1 << 4);
        }
        return;
    }
    let Some(nz) = neg_zero_dtype_pattern(dtype) else {
        return;
    };
    let w = dtype.elem_byte_width();
    let n = raw.len() / w;
    for i in 0..n {
        if read_width_u64_le(raw, w, i) == nz {
            write_width_u64_le(raw, w, i, 0);
        }
    }
}

/// Convert a double-precision scalar `v` into output format `out_d` via IEEE-754 round-to-nearest-even
/// and write its little-endian bytes at element index `idx` of `out_bytes`.
///
/// Mathematical exactness: Writes `FP64` and `FP32` IEEE-754 bit patterns directly and rounds `FP16`,
/// `FP8` (`E4M3` / `E5M2`), and `BF16` via NaN-preserving round-to-nearest-even helpers (`0` behavior divergence
/// across CPU reference epilogues, embedding gathers, and runtime host executors).
///
/// Used by: `crate::backends::cpu::avx512_kernels::{cpu_epilogue_apply_f64, cpu_embed_gather_exact}` and
/// `crate::runtime::{linear_executor, embedding_executor, moe_executor}` (via `pointer_and_aux`).
/// Calls: `f32_to_f16_bits_rne_safe`, `f32_to_e4m3fn_signed_byte_rne`, `f32_to_e5m2_signed_byte_rne`,
/// and `f32_to_bf16_bits_rne_nan_safe`.
#[inline]
pub fn write_elem_from_f64(out_d: u8, out_bytes: &mut [u8], idx: usize, v: f64) {
    match out_d {
        LSI4_DTYPE_F64 => {
            let o = idx * 8;
            out_bytes[o..o + 8].copy_from_slice(&v.to_le_bytes());
        }
        LSI4_DTYPE_F32 => {
            let o = idx * 4;
            out_bytes[o..o + 4].copy_from_slice(&(v as f32).to_le_bytes());
        }
        LSI4_DTYPE_F16 => {
            let o = idx * 2;
            out_bytes[o..o + 2]
                .copy_from_slice(&f32_to_f16_bits_rne_safe(v as f32).to_le_bytes());
        }
        LSI4_DTYPE_F8_E4M3 | LSI4_DTYPE_F8_E5M2 => {
            out_bytes[idx] = if out_d == LSI4_DTYPE_F8_E4M3 {
                f32_to_e4m3fn_signed_byte_rne(v as f32)
            } else {
                f32_to_e5m2_signed_byte_rne(v as f32)
            };
        }
        _ => {
            let o = idx * 2;
            out_bytes[o..o + 2]
                .copy_from_slice(&f32_to_bf16_bits_rne_nan_safe(v as f32).to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_float_bijections_and_nvfp4_dual_split_exact() {
        for nib in 0u8..16u8 {
            let f = e2m1_nib_to_f32(nib);
            let (b0, b1) = e2m1_pair_split(nib);
            let (qa, qb) = unpack_nvfp4_nibble_to_dual_i4(nib);
            assert_eq!((b0 as f32 + b1 as f32) * 0.5, if f == 0.0 { 0.0 } else { f });
            assert_eq!((qa as f32 + qb as f32) * 0.5, if f == 0.0 { 0.0 } else { f });
        }
        assert_eq!(f32_to_bf16_bits_rne_nan_safe(f32::from_bits(0x7FFF_FFFF)), 0x7FFF);
        assert_eq!(ue4m3_to_bf16_bits(3), 0x3BC0);
        assert_eq!(f8e4m3_to_f32(0x38), 1.0);
        assert!(f8e4m3_to_f32(0x7F).is_nan());
    }

    #[test]
    fn test_f64_to_bf16_bits_exact_no_double_rounding() {
        // Double-rounding witness 1: slightly below midpoint between 0x3F81 (odd) and 0x3F82 (even).
        // f64 -> f32 rounds UP to 0x3F81_8000, and f32 -> bf16 would round UP again to 0x3F82.
        let w1 = 1.0_f64 + 2.0_f64.powi(-7) + 2.0_f64.powi(-8) - 2.0_f64.powi(-25);
        assert_eq!(f64_to_bf16_bits(w1), 0x3F81);
        assert_eq!(f64_to_bf16_bits(-w1), 0xBF81);

        // Double-rounding witness 2: slightly above midpoint between 0x3F80 (even) and 0x3F81 (odd).
        // f64 -> f32 rounds DOWN to 0x3F80_8000, and f32 -> bf16 would round DOWN again to 0x3F80.
        let w2 = 1.0_f64 + 2.0_f64.powi(-8) + 2.0_f64.powi(-25);
        assert_eq!(f64_to_bf16_bits(w2), 0x3F81);
        assert_eq!(f64_to_bf16_bits(-w2), 0xBF81);

        // Double-rounding witness 3: near max finite BF16 threshold (f64 -> f32 overflows to +Inf).
        let w3 = (2.0_f64 - 2.0_f64.powi(-8) - 2.0_f64.powi(-25)) * 2.0_f64.powi(127);
        assert_eq!(f64_to_bf16_bits(w3), 0x7F7F);
        let w3_tie = (2.0_f64 - 2.0_f64.powi(-8)) * 2.0_f64.powi(127);
        assert_eq!(f64_to_bf16_bits(w3_tie), 0x7F80);

        // Exact zeros, subnormals, tie-to-even, normal boundary carry, Inf, and NaN.
        assert_eq!(f64_to_bf16_bits(0.0_f64), 0x0000);
        assert_eq!(f64_to_bf16_bits(-0.0_f64), 0x8000);
        assert_eq!(f64_to_bf16_bits(2.0_f64.powi(-134)), 0x0000);
        assert_eq!(f64_to_bf16_bits(2.0_f64.powi(-134) + 2.0_f64.powi(-186)), 0x0001);
        assert_eq!(f64_to_bf16_bits(2.0_f64.powi(-126) - 2.0_f64.powi(-134)), 0x0080);
        assert_eq!(f64_to_bf16_bits(f64::INFINITY), 0x7F80);
        assert_eq!(f64_to_bf16_bits(f64::NEG_INFINITY), 0xFF80);
        let snan_bits = f64_to_bf16_bits(f64::from_bits(0x7FF0_0000_0000_0001));
        assert_eq!(snan_bits & 0x7FFF, 0x7FC0);
        assert_eq!(f64_to_bf16_bits(f64::from_bits(0x7FFF_FFFF_FFFF_FFFF)), 0x7FFF);
    }
}
