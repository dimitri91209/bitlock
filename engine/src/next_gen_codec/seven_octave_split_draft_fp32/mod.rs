// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Lossless `FP32` Seven-Octave Split-Draft offline encoder and bit-exact decoder
//! (`FormatId::Fp32SevenOctaveSplitDraft = 12`).
//!
//! Container contract (`100%` exact integer arithmetic, `0` hardware float math):
//! - Biased `u16` anchor: `anchor_u16 = (anchor_exp + 64) as u16` (`0xFFFF` = empty row).
//!   Covers 100% of IEEE-754 `FP32` normal (`1..=254`) and subnormal (`-22..=0`) exponents
//!   with `64` octaves of negative headroom and `65,216` octaves of positive headroom.
//! - `Buffer 1` (`weight_buf1_u32`, Draft plane — `1 byte/weight` -> `4.0x` bandwidth reduction):
//!   - `SevenOctaveSplitDraftFp32Buffer1Header` (`64 B`), `tile_off1[total_tiles + 1]`,
//!     `tiles_data1[]` (per `[16 x 64]` tile: `u16` row anchors on group start, optional `1`-bit
//!     `band_selector_plane` for `DualDense`, and dense `8`-bit `draft_byte` =
//!     `(sign:1 << 7) | (delta3:3 << 4) | (mant_top4:4)` where `delta3 in 0..=6` is in-band,
//!     `delta3 == 7, mant_top4 == 0` is exact `±0.0`, and `delta3 == 7, mant_top4 == 1` is
//!     escaped to `deep_bands` / `nonfinite_exception_table`), `+2` `0u` sentinels, optional
//!     `2`-bit `superblock_mode` directory, optional `nonfinite_exception_table`, trailing `0u`.
//! - `Buffer 2` (`weight_buf2_u32`, Verify residual plane):
//!   - `SevenOctaveSplitDraftFp32Buffer2Header` (`24 B`), `tile_off2[total_tiles + 1]`,
//!     `tiles_data2[]` (per `[16 x 64]` tile: tightly packed `19`-bit `mant_lo19`, `608 u32`
//!     per full tile, O(1) parallel random access), `+2` `0u` sentinels, optional per-superblock
//!     `deep_bands` directory & `2 x u32` exact `(row_local, col_in_group, raw_fp32_u32)` entries,
//!     and trailing `0u`.
//!
//! Backed formally by `BitLock.NextGenFp32SevenOctaveSplitDraftSpec` (`Core Rule 13`).
//!
//! Used by: `quantize_model.rs`, `verify_lossless.rs`, `next_gen_runtime`.
//! Calls: `binary_format.rs`, `deep_bands.rs`, `encoder.rs`, `decoder.rs`.

pub mod decoder;
pub mod deep_bands;
pub mod encoder;

pub use decoder::decode_fp32_seven_octave_split_draft_tensor;
pub use encoder::encode_fp32_seven_octave_split_draft_tensor;

/// Biased `u16` anchor offset (`anchor_u16 = (anchor_exp + 64) as u16`).
pub const FP32_ANCHOR_EXP_BIAS: i32 = 64;

/// Sentinel `u16` anchor indicating an all-zero / empty row inside a super-block.
pub const FP32_EMPTY_ROW_ANCHOR_U16: u16 = 0xFFFF;

/// Minimum supported `effective_exp` stored in `anchor_u16` (`0u16` -> `-64`).
pub const FP32_ANCHOR_EXP_MIN: i32 = -FP32_ANCHOR_EXP_BIAS;

/// Maximum supported `effective_exp` stored in `anchor_u16` (`65534u16` -> `65470`).
pub const FP32_ANCHOR_EXP_MAX: i32 = 65534 - FP32_ANCHOR_EXP_BIAS;

/// Default `group_k_blocks` (`G = 2`, `128` columns per super-block) when `num_blk64 >= 2`.
pub const FP32_DEFAULT_SUPERBLOCK_K_BLOCKS: usize = 2;

/// Escape `delta3` code inside `draft_byte`.
pub const FP32_DRAFT_DELTA_ESCAPE: u8 = 7;

/// Per-`[16 x 128]` super-block encoding mode (`2` bits in `superblock_mode` directory).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Fp32SuperblockMode {
    /// Mode `0`: single dense `7`-octave primary band (`27.125 bpw`, `-15.2%`) + `deep_bands`.
    PrimaryDense = 0,
    /// Mode `1`: `2` anchor vectors (`14` octaves) + `1`-bit `band_selector_plane` (`28.25 bpw`, `-11.7%`) + `deep_bands`.
    DualDense = 1,
    /// Mode `3`: `0 B` dense body; all non-zero elements routed through `deep_bands`.
    SparseOnly = 3,
}

impl Fp32SuperblockMode {
    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 3 {
            0 => Self::PrimaryDense,
            1 => Self::DualDense,
            _ => Self::SparseOnly,
        }
    }

    #[inline]
    pub const fn anchor_band_count(self) -> usize {
        match self {
            Self::PrimaryDense => 1,
            Self::DualDense => 2,
            Self::SparseOnly => 0,
        }
    }

    #[inline]
    pub const fn has_band_selector(self) -> bool {
        matches!(self, Self::DualDense)
    }
}

/// Encode signed `anchor_exp` in `[-64..=65470]` into `anchor_u16 in [0..=65534]`.
#[inline]
pub fn encode_fp32_anchor_u16(anchor_exp: i32) -> u16 {
    (anchor_exp.clamp(FP32_ANCHOR_EXP_MIN, FP32_ANCHOR_EXP_MAX) + FP32_ANCHOR_EXP_BIAS) as u16
}

/// Decode non-empty `anchor_u16 in [0..=65534]` back to signed `anchor_exp`.
#[inline]
pub fn decode_fp32_anchor_u16(anchor_u16: u16) -> i32 {
    debug_assert_ne!(anchor_u16, FP32_EMPTY_ROW_ANCHOR_U16);
    (anchor_u16 as i32) - FP32_ANCHOR_EXP_BIAS
}

/// Bijective normalized classification of any `32`-bit IEEE-754 `FP32` bit pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalizedFp32 {
    Zero {
        sign_bit: u32,
    },
    FiniteNonZero {
        sign_bit: u32,
        effective_exp: i32,
        normalized_mantissa23: u32,
    },
    NonFinite {
        raw_bits: u32,
    },
}

/// Bijectively normalize any `32`-bit `FP32` pattern (normals, all `2^23 - 1` subnormals, `±0.0`, `±Inf`/`NaN`).
#[inline]
pub fn normalize_fp32_bits(raw_bits: u32) -> NormalizedFp32 {
    let sign_bit = (raw_bits >> 31) & 1;
    let raw_exp = (raw_bits >> 23) & 0xFF;
    let raw_mant = raw_bits & 0x7F_FFFF;
    if raw_exp == 0xFF {
        return NormalizedFp32::NonFinite { raw_bits };
    }
    if raw_exp == 0 {
        if raw_mant == 0 {
            return NormalizedFp32::Zero { sign_bit };
        }
        let msb_idx = (31 - raw_mant.leading_zeros()) as i32; // 0..=22
        let effective_exp = msb_idx - 22; // -22..=0
        let normalized_mantissa23 = (raw_mant << (23 - msb_idx as u32)) & 0x7F_FFFF;
        return NormalizedFp32::FiniteNonZero {
            sign_bit,
            effective_exp,
            normalized_mantissa23,
        };
    }
    NormalizedFp32::FiniteNonZero {
        sign_bit,
        effective_exp: raw_exp as i32,
        normalized_mantissa23: raw_mant,
    }
}

/// Exact inverse of `normalize_fp32_bits` for any finite non-zero `(sign_bit, effective_exp, normalized_mantissa23)`.
#[inline]
pub fn denormalize_finite_nonzero_fp32(
    sign_bit: u32,
    effective_exp: i32,
    normalized_mantissa23: u32,
) -> u32 {
    if effective_exp >= 1 {
        ((sign_bit & 1) << 31) | ((effective_exp as u32) << 23) | (normalized_mantissa23 & 0x7F_FFFF)
    } else {
        let right_shift = (1 - effective_exp) as u32;
        let raw_mant = (0x0080_0000u32 | (normalized_mantissa23 & 0x7F_FFFF)) >> right_shift;
        ((sign_bit & 1) << 31) | (raw_mant & 0x7F_FFFF)
    }
}

/// Encode `(sign_bit, delta in 0..=6, normalized_mantissa23 < 2^23)` into `(draft_byte, mant_lo19)`.
#[inline]
pub fn encode_draft_byte_and_mant_lo19(
    sign_bit: u32,
    delta: u32,
    normalized_mantissa23: u32,
) -> (u8, u32) {
    debug_assert!(delta <= 6);
    let mant_top4 = (normalized_mantissa23 >> 19) & 0xF;
    let mant_lo19 = normalized_mantissa23 & 0x7_FFFF;
    let draft_byte = (((sign_bit & 1) << 7) | ((delta & 7) << 4) | mant_top4) as u8;
    (draft_byte, mant_lo19)
}

/// Encode exact `±0.0` into `draft_byte` (`delta3 == 7, mant_top4 == 0`).
#[inline]
pub const fn encode_zero_draft_byte(sign_bit: u32) -> u8 {
    (((sign_bit & 1) << 7) | ((FP32_DRAFT_DELTA_ESCAPE as u32) << 4)) as u8
}

/// Encode deep-band / non-finite escape sentinel into `draft_byte` (`delta3 == 7, mant_top4 == 1`).
#[inline]
pub const fn encode_escape_draft_byte() -> u8 {
    (FP32_DRAFT_DELTA_ESCAPE << 4) | 1
}

/// Decode `draft_byte` and `mant_lo19` back to `(sign_bit, delta3, mantissa23)`.
#[inline]
pub const fn decode_draft_byte_and_mant_lo19(draft_byte: u8, mant_lo19: u32) -> (u32, u32, u32) {
    let sign_bit = ((draft_byte >> 7) & 1) as u32;
    let delta3 = ((draft_byte >> 4) & 7) as u32;
    let mant_top4 = (draft_byte & 0xF) as u32;
    let mant23 = (mant_top4 << 19) | (mant_lo19 & 0x7_FFFF);
    (sign_bit, delta3, mant23)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp32_seven_octave_split_draft_roundtrip_all_edge_cases_and_ragged() {
        let rows = 19usize;
        let cols = 135usize; // non-multiple of 16 and 64 -> exercises ragged tiles + G=2
        let mut weights = Vec::with_capacity(rows * cols);
        let specials: [u32; 12] = [
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // smallest +subnormal
            0x807F_FFFF, // largest -subnormal
            0x0080_0000, // smallest +normal
            0x3F80_0000, // +1.0
            0xBF80_0000, // -1.0
            0x3D00_1234, // -6 octaves below 1.0
            0x3900_ABCD, // -14 octaves below 1.0 (DualDense / deep_bands)
            0x7F80_0000, // +Inf
            0xFF80_0000, // -Inf
            0x7FC0_1234, // custom qNaN payload
        ];
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let bits = if idx < specials.len() {
                    specials[idx]
                } else {
                    // Pseudo-random normal FP32 spanning 12 octaves around exp=120
                    let h = ((idx as u32).wrapping_mul(2654435761)) ^ ((r as u32) << 17);
                    let sgn = (h >> 31) & 1;
                    let exp = 114 + ((h >> 23) % 12);
                    let mant = h & 0x7F_FFFF;
                    (sgn << 31) | (exp << 23) | mant
                };
                weights.push(bits);
            }
        }

        let enc = encode_fp32_seven_octave_split_draft_tensor(&weights, rows, cols)
            .expect("encode should succeed");
        let b2 = enc.buf2_u32.as_ref().expect("FormatId 12 must emit buf2");
        let (dec_r, dec_c, decoded) =
            decode_fp32_seven_octave_split_draft_tensor(&enc.buf1_u32, b2)
                .expect("decode should succeed");
        assert_eq!((dec_r, dec_c), (rows, cols));
        assert_eq!(decoded, weights, "100% bit-exact FP32 round-trip required");
    }

    #[test]
    fn fp32_seven_octave_split_draft_strictly_shrinks_realistic_matrix() {
        let rows = 64usize;
        let cols = 256usize;
        let mut weights = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let idx = (r * cols + c) as u32;
                let h = idx.wrapping_mul(2246822519).wrapping_add(3266489917);
                let sgn = (h >> 31) & 1;
                let exp = 116 + ((h >> 24) % 7); // 7-octave realistic LLM distribution
                let mant = h & 0x7F_FFFF;
                weights.push((sgn << 31) | (exp << 23) | mant);
            }
        }
        let native_bytes = rows * cols * 4;
        let enc = encode_fp32_seven_octave_split_draft_tensor(&weights, rows, cols)
            .expect("encode should succeed");
        let encoded_bytes = enc.buf1_u32.len() * 4 + enc.buf2_u32.as_ref().unwrap().len() * 4;
        assert!(
            encoded_bytes < native_bytes,
            "expected strict shrink: {} < {}",
            encoded_bytes,
            native_bytes
        );
        let (_, _, decoded) = decode_fp32_seven_octave_split_draft_tensor(
            &enc.buf1_u32,
            enc.buf2_u32.as_ref().unwrap(),
        )
        .expect("decode should succeed");
        assert_eq!(decoded, weights);
    }
}
