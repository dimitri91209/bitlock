// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Universal strict `3`-pass Same-Sign Subtractive Radix-`128` (`4`-octave + `2`-adic trailing-zero)
//! `FP16` offline encoder and bit-exact lossless decoder (`FormatId::Fp16SubtractiveFourOctave = 11`).
//!
//! Container contract (`100%` exact integer arithmetic, `0` hardware float math, `0` finite scalar
//! `Row-CSR`, `0` `Tail-CSR`):
//! - `anchor_u8 = (anchor_exp + 64) as u8` (`anchor_exp in [-64..=190]`, `255 = empty`).
//!   Exact dyadic value: `(-1)^sign_bit * magnitude * 2^(int(anchor_u8) - 92)`.
//! - `4`-octave window (`delta in 0..=3`: `magnitude = (1024 + mantissa10) << (3 - delta)` in
//!   `1024..=16376`) + full `ctz` (`delta in 4..=13` with `ctz(1024 + mantissa10) >= delta - 3`:
//!   `magnitude = (1024 + mantissa10) >> (delta - 3)` in `1..=1023`).
//! - `Buffer 1` (`weight_buf1_u32`): `SubtractiveFourOctaveFp16Buffer1Header` (`64 B`),
//!   `tile_off1[total_tiles + 1]`, `tiles_data1[]` (identical layout to `FormatId 10`:
//!   `anchor_u8` group header, optional `band_selector_plane`, `4`-bit `rounded_quotient`,
//!   `1`-bit `sign_plane`, `5`-bit `escape_tail_5bit`), `+2` `0u` sentinels, optional
//!   `superblock_mode` dir, optional `expert_desc`, optional `nonfinite_exception_table`, trailing `0u`.
//! - `Buffer 2` (`weight_buf2_u32`): `SubtractiveFourOctaveFp16Buffer2Header` (`24 B`),
//!   `tile_off2[total_tiles + 1]`, `tiles_data2[]` (per tile: `1 u32` `micro_header = bit1_words | (bit0_words << 8)`,
//!   dense `4`-bit `residual_low_nibble` (`bits 8..5`), dense `2`-bit `residual_pair43` (`bits 4..3`),
//!   dense `1`-bit `residual_bit2` (`bit 2`), and `2` escape-free sparse `1`-bit streams:
//!   `residual_bit1_stream` (`eff_q < 16`) and `residual_bit0_stream` (`eff_q < 8`)), `+2` `0u` sentinels,
//!   optional `deep_bands` (`u32` entries), and trailing `0u`.
//!
//! Backed formally by `BitLock.NextGenFp16SubtractiveFourOctaveSpec` (`Core Rule 13`).
//!
//! Used by: `anchor_and_pack.rs`, `quantize_model.rs`, `verify_lossless.rs`.
//! Calls: `binary_format.rs`, `deep_bands.rs`, `encoder.rs`, `decoder.rs`.

mod decoder;
mod deep_bands;
mod encoder;

pub use decoder::decode_fp16_subtractive_four_octave_tensor;
pub use encoder::encode_fp16_subtractive_four_octave_tensor;

use crate::next_gen_codec::binary_format::{fp16_pack, fp16_unpack};
use crate::next_gen_codec::subtractive_seven_octave::EMPTY_ROW_ANCHOR_EXP_U8;

/// Biased-anchor offset (`anchor_u8 = (anchor_exp + 64) as u8`) providing `55` octaves of negative
/// headroom below the smallest `FP16` subnormal (`effective_exp = -9`) for `column_shift`.
pub const FP16_ANCHOR_EXP_BIAS: i32 = 64;

/// Minimum supported `shifted_effective_exp` stored in `anchor_u8` (`0u8` -> `-64`).
pub const FP16_ANCHOR_EXP_MIN: i32 = -FP16_ANCHOR_EXP_BIAS;

/// Maximum supported `shifted_effective_exp` stored in `anchor_u8` (`254u8` -> `+190`; `255u8` = empty).
pub const FP16_ANCHOR_EXP_MAX: i32 = 254 - FP16_ANCHOR_EXP_BIAS;

/// Default `group_k_blocks` (`G = 2`, `128` columns per super-block) when `num_blk64 >= 2`.
pub(super) const DEFAULT_SUPERBLOCK_K_BLOCKS: usize = 2;

/// Encode a signed `anchor_exp` in `[-64..=190]` into `anchor_u8 in [0..=254]`.
#[inline]
pub(super) fn encode_fp16_anchor_u8(anchor_exp: i32) -> u8 {
    anchor_exp.clamp(FP16_ANCHOR_EXP_MIN, FP16_ANCHOR_EXP_MAX).wrapping_add(FP16_ANCHOR_EXP_BIAS) as u8
}

/// Decode a non-empty `anchor_u8 in [0..=254]` back to signed `anchor_exp in [-64..=190]`.
#[inline]
pub(super) fn decode_fp16_anchor_u8(anchor_u8: u8) -> i32 {
    debug_assert_ne!(anchor_u8, EMPTY_ROW_ANCHOR_EXP_U8);
    (anchor_u8 as i32) - FP16_ANCHOR_EXP_BIAS
}

/// Normalized representation of a single `FP16` element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NormalizedFp16 {
    Zero {
        sign_bit: u16,
    },
    FiniteNonZero {
        sign_bit: u16,
        effective_exp: i32,
        normalized_mantissa10: u32,
    },
    NonFinite {
        raw_bits: u16,
    },
}

/// Bijectively normalize any `16`-bit `FP16` pattern (all `63,488` finite patterns including all
/// `2,046` subnormals and `±0.0`, plus `2,048` `±Inf`/`NaN` non-finite patterns).
#[inline]
pub(super) fn normalize_fp16_bits(raw_bits: u16) -> NormalizedFp16 {
    let (sign_bit, raw_exp, raw_mantissa) = fp16_unpack(raw_bits);
    if raw_exp == 0x1F {
        return NormalizedFp16::NonFinite { raw_bits };
    }
    if raw_exp == 0 {
        if raw_mantissa == 0 {
            return NormalizedFp16::Zero { sign_bit };
        }
        let msb_index = (15 - raw_mantissa.leading_zeros()) as i32; // 0..=9
        let effective_exp = msb_index - 9; // -9..=0
        let normalized_mantissa10 = ((raw_mantissa as u32) << (10 - msb_index as u32)) & 0x3FF;
        return NormalizedFp16::FiniteNonZero {
            sign_bit,
            effective_exp,
            normalized_mantissa10,
        };
    }
    NormalizedFp16::FiniteNonZero {
        sign_bit,
        effective_exp: raw_exp as i32,
        normalized_mantissa10: raw_mantissa as u32,
    }
}

/// Exact inverse of `normalize_fp16_bits` for any finite non-zero
/// `(sign_bit, effective_exp, normalized_mantissa10)`.
#[inline]
pub(super) fn denormalize_finite_nonzero_fp16(
    sign_bit: u16,
    effective_exp: i32,
    normalized_mantissa10: u32,
) -> u16 {
    if effective_exp >= 1 {
        fp16_pack(sign_bit, effective_exp as u16, normalized_mantissa10 as u16)
    } else {
        let right_shift = (1 - effective_exp) as u32;
        let raw_mantissa = (1024u32 + normalized_mantissa10) >> right_shift;
        fp16_pack(sign_bit, 0, raw_mantissa as u16)
    }
}

/// Check if `(shifted_effective_exp, normalized_mantissa10)` fits in a `4`-octave + full `ctz`
/// band anchored at `anchor_exp`, returning `Some(magnitude)` (`1..=16376`) on match.
#[inline]
pub(super) fn try_encode_four_octave_magnitude(
    anchor_exp: i32,
    shifted_effective_exp: i32,
    normalized_mantissa10: u32,
) -> Option<u32> {
    let delta = anchor_exp - shifted_effective_exp;
    let full_significand = 1024u32 + normalized_mantissa10;
    if (0..=3).contains(&delta) {
        Some(full_significand << (3 - delta) as u32)
    } else if (4..=13).contains(&delta)
        && (full_significand.trailing_zeros() as i32) >= (delta - 3)
    {
        Some(full_significand >> (delta - 3) as u32)
    } else {
        None
    }
}

/// Exact inverse of `try_encode_four_octave_magnitude` for `magnitude in 1..=16376`.
#[inline]
pub(super) fn decode_four_octave_magnitude(
    magnitude: u32,
    anchor_exp: i32,
    col_shift: i32,
) -> (i32, u32) {
    let bit_length = 32 - magnitude.leading_zeros();
    let (delta, normalized_mantissa10) = if bit_length >= 11 {
        let shift_amount = bit_length - 11;
        (3 - shift_amount as i32, (magnitude >> shift_amount) - 1024)
    } else {
        let shift_amount = 11 - bit_length;
        (3 + shift_amount as i32, (magnitude << shift_amount) - 1024)
    };
    let effective_exp = (anchor_exp - delta) + col_shift;
    (effective_exp, normalized_mantissa10)
}

/// Pre-extracted finite element grid for one `[row_limit x group_col_limit]` super-block.
#[derive(Debug, Clone, Copy)]
pub(super) struct SuperblockCellFp16 {
    pub(super) sign_bit: u16,
    pub(super) shifted_effective_exp: i32,
    pub(super) normalized_mantissa10: u32,
    pub(super) is_finite_nonzero: bool,
}

impl SuperblockCellFp16 {
    pub(super) const ZERO_POS: Self = Self {
        sign_bit: 0,
        shifted_effective_exp: i32::MIN,
        normalized_mantissa10: 0,
        is_finite_nonzero: false,
    };
}

/// Re-export `SuperblockMode` and `EMPTY_ROW_ANCHOR_EXP_U8` for internal submodules.
pub(super) use crate::next_gen_codec::subtractive_seven_octave::{
    SuperblockMode as Fp16SuperblockMode, EMPTY_ROW_ANCHOR_EXP_U8 as FP16_EMPTY_ROW_ANCHOR_EXP_U8,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_codec::anchor_and_pack::{Bf16EncodeOptions, EncodedBf16Buffers};
    use crate::next_gen_codec::binary_format::{
        FormatId, SubtractiveFourOctaveFp16Buffer1Header, ABSENT_WORD_OFF,
        BUF1_FLAG_HAS_NONFINITE,
    };

    fn default_fp16_subtractive_options(has_column_shift: bool) -> Bf16EncodeOptions {
        Bf16EncodeOptions {
            format_id: FormatId::Fp16SubtractiveFourOctave,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift,
        }
    }

    fn exact_milli_bpw(enc: &EncodedBf16Buffers, element_count: usize) -> u64 {
        let total_words =
            enc.buf1_u32.len() + enc.buf2_u32.as_ref().map_or(0, Vec::len);
        let total_bits = (total_words as u64) * 32;
        (total_bits * 1000) / (element_count as u64)
    }

    #[test]
    fn exhaustive_all_65536_fp16_patterns_lossless_roundtrip() {
        let weights: Vec<u16> = (0u32..65_536u32).map(|v| v as u16).collect();
        let enc = encode_fp16_subtractive_four_octave_tensor(
            &weights,
            1,
            256,
            256,
            &[],
            default_fp16_subtractive_options(false),
        )
        .expect("encode all 65,536 FP16 patterns");
        assert_eq!(enc.n_csr_entries, 0);
        assert_eq!(
            enc.header1.flags & BUF1_FLAG_HAS_NONFINITE,
            BUF1_FLAG_HAS_NONFINITE
        );
        let dec = decode_fp16_subtractive_four_octave_tensor(
            &enc.buf1_u32,
            enc.buf2_u32.as_deref().unwrap(),
            &[],
        )
        .expect("decode all 65,536 FP16 patterns");
        assert_eq!(dec, weights, "Bit mismatch in exhaustive 65,536 FP16 round-trip");

        // All 63,488 finite FP16 patterns (normals + 2,046 subnormals + ±0.0) with ragged shape + column_shift.
        let finite_only: Vec<u16> = (0u32..65_536u32)
            .filter(|&v| ((v >> 10) & 0x1F) != 0x1F)
            .map(|v| v as u16)
            .collect();
        assert_eq!(finite_only.len(), 63_488);
        // 248 x 256 = 63,488; also test ragged 247 x 255 slice with shifts in [-2..=6].
        let ragged_m = 247usize;
        let ragged_k = 255usize;
        let ragged_finite = &finite_only[..ragged_m * ragged_k];
        let shifts: Vec<i8> = (0..ragged_k).map(|c| ((c % 9) as i8) - 2).collect();
        let enc_fin = encode_fp16_subtractive_four_octave_tensor(
            ragged_finite,
            1,
            ragged_m,
            ragged_k,
            &shifts,
            default_fp16_subtractive_options(true),
        )
        .expect("encode ragged finite FP16 patterns with column_shift");
        assert_eq!(enc_fin.header1.flags & BUF1_FLAG_HAS_NONFINITE, 0);
        let hdr1 = SubtractiveFourOctaveFp16Buffer1Header::from_words(&enc_fin.buf1_u32)
            .expect("parse SubtractiveFourOctaveFp16Buffer1Header");
        assert_eq!(hdr1.nonfinite_table_word_off, ABSENT_WORD_OFF);
        assert_eq!(hdr1.nonfinite_entry_count, 0);
        let dec_fin = decode_fp16_subtractive_four_octave_tensor(
            &enc_fin.buf1_u32,
            enc_fin.buf2_u32.as_deref().unwrap(),
            &shifts,
        )
        .expect("decode ragged finite FP16 patterns");
        assert_eq!(dec_fin, ragged_finite);
    }

    #[test]
    fn realistic_fp16_neural_weights_shrink_below_16_bpw() {
        let mut rng_state = 0xD1B5_4A32_D192_ED03u64;
        let (rows, cols) = (64usize, 256usize);
        let mut weights = Vec::with_capacity(rows * cols);
        for idx in 0..(rows * cols) {
            rng_state ^= rng_state >> 12;
            rng_state ^= rng_state << 25;
            rng_state ^= rng_state >> 27;
            let r = rng_state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let val = match idx {
                0 => 0x0000, // +0.0
                1 => 0x8000, // -0.0
                2 => 0x0001, // smallest +subnormal
                3 => 0x83FF, // largest -subnormal
                _ => {
                    let sign = ((r >> 63) & 1) as u16;
                    let exp = 8 + ((r >> 8) % 6) as u16; // 6-octave span around 2^-7..2^-2
                    let mant = (r & 0x3FF) as u16;
                    fp16_pack(sign, exp, mant)
                }
            };
            weights.push(val);
        }
        let enc = encode_fp16_subtractive_four_octave_tensor(
            &weights,
            1,
            rows,
            cols,
            &[],
            default_fp16_subtractive_options(false),
        )
        .expect("encode realistic FP16 neural weights");
        let milli_bpw = exact_milli_bpw(&enc, rows * cols);
        assert!(
            milli_bpw < 16_000,
            "Realistic FP16 matrix must shrink < 16.0 bpw, got {}.{:03} bpw",
            milli_bpw / 1000,
            milli_bpw % 1000
        );
        let dec = decode_fp16_subtractive_four_octave_tensor(
            &enc.buf1_u32,
            enc.buf2_u32.as_deref().unwrap(),
            &[],
        )
        .expect("decode realistic FP16 neural weights");
        assert_eq!(dec, weights);
    }

    #[test]
    fn escape_minimizing_anchor_plus_one_reduces_bytes_and_stays_bit_exact() {
        // Construct a 16x128 FP16 tile where every element has exponent in {10, 9, 8}
        // (3 octaves, so raising anchor from 10 to 11 keeps 0 deep_bands entries while
        // eliminating all 5-bit escapes on exponent 10!).
        let (rows, cols) = (16usize, 128usize);
        let mut weights = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let exp = 10u16 - ((r + c) % 3) as u16;
                let mant = (((r * 131 + c * 97) + 512) & 0x3FF) as u16;
                weights.push(fp16_pack(((r ^ c) & 1) as u16, exp, mant));
            }
        }
        let enc = encode_fp16_subtractive_four_octave_tensor(
            &weights,
            1,
            rows,
            cols,
            &[],
            default_fp16_subtractive_options(false),
        )
        .expect("encode anchor+1 FP16 tile");
        // Verify anchor_u8 was promoted from 10+64=74 to 11+64=75 on every row!
        let hdr = SubtractiveFourOctaveFp16Buffer1Header::from_words(&enc.buf1_u32).unwrap();
        let tile0_off = hdr.tiles_data_word_off as usize
            + enc.buf1_u32[hdr.tile_off_word_off as usize] as usize;
        for word_idx in 0..4 {
            assert_eq!(
                enc.buf1_u32[tile0_off + word_idx],
                0x4B4B_4B4Bu32, // 75 = (10 + 1) + 64
                "row anchor word {word_idx} should use escape-minimizing anchor_exp = 11"
            );
        }
        let dec = decode_fp16_subtractive_four_octave_tensor(
            &enc.buf1_u32,
            enc.buf2_u32.as_deref().unwrap(),
            &[],
        )
        .expect("decode anchor+1 FP16 tile");
        assert_eq!(dec, weights);
    }
}
