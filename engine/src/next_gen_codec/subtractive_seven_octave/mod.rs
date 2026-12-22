// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Universal strict `3`-pass Same-Sign Subtractive Radix-`128` (`7`-octave + `2`-adic trailing-zero)
//! `BF16` offline encoder and bit-exact lossless decoder (`FormatId::Bf16SubtractiveSevenOctave = 10`).
//!
//! Container contract (`100%` exact integer arithmetic, `0` hardware float math, `0` finite scalar
//! `Row-CSR`, `0` `Tail-CSR`, `0` `Passthrough` on `2D`/`3D` `BF16` matrices):
//! - `Buffer 1` (`weight_buf1_u32`): `SubtractiveSevenOctaveBuffer1Header` (`64 B`),
//!   `tile_off1[total_tiles + 1]`, `tiles_data1[]` (per `[16 x 64]` tile: optional unbiased
//!   `row_anchor_exp_u8` group header on `blk64_idx % group_k_blocks == 0`, optional
//!   `band_selector_plane` for `DualDense`/`QuadDense`, canonical
//!   `[k_half * 64 + row_local * 4 + quad_group]` `4`-bit `rounded_quotient` nibbles, flat `1`-bit
//!   `sign_plane`, and LSB-first `5`-bit `escape_tail_5bit`), `+2` `0u` sentinels, optional
//!   `2`-bit packed `superblock_mode` directory (at
//!   `SubtractiveSevenOctaveBuffer1Header.superblock_mode_dir_word_off`), optional `expert_desc`
//!   (`2 u32/expert`), optional `nonfinite_exception_table` (at
//!   `SubtractiveSevenOctaveBuffer1Header.nonfinite_table_word_off`, `0 B` on all finite tensors),
//!   and trailing `0u`.
//! - `Buffer 2` (`weight_buf2_u32`): `SubtractiveSevenOctaveBuffer2Header` (`24 B`, words `4..5`
//!   store `deep_bands_dir_word_off` and `deep_bands_groups_word_off`),
//!   `tile_off2[total_tiles + 1]`, `tiles_data2[]` (per `[16 x 64]` tile: `1 u32` micro-header
//!   packing stream word counts, canonical `4`-bit `residual_low_nibble` plane, and `4`
//!   zero-straddle sparse streams `residual_bit4_stream`, `residual_bit3_stream`,
//!   `residual_bit2_stream`, `residual_low_pair_stream`), `+2` `0u` sentinels, optional per-`G2`
//!   arbitrary-depth `deep_bands` (`deep_band_index in [0..=38]` with `128`-bit
//!   `active_column_bitmap` vs `u8` column list and `is_last_in_column` `u16` entries), and
//!   trailing `0u`.
//!
//! Backed formally by `LosslessSparseInt4.NextGenSubtractiveSevenOctaveSpec` (`Core Rule 13`).
//!
//! Used by: `anchor_and_pack.rs`, `quantize_model.rs`, `verify_lossless.rs`, `column_shift.rs`.
//! Calls: `binary_format.rs`, `column_shift.rs`, `deep_bands.rs`, `encoder.rs`, `decoder.rs`.

mod decoder;
mod deep_bands;
mod encoder;

pub use decoder::decode_bf16_subtractive_seven_octave_tensor;
pub use encoder::encode_bf16_subtractive_seven_octave_tensor;

use crate::next_gen_codec::binary_format::{bf16_pack, bf16_unpack};

/// Unbiased anchor sentinel for an all-zero row inside a `[16 x 128]` super-block.
pub const EMPTY_ROW_ANCHOR_EXP_U8: u8 = 255;

/// Default `group_k_blocks` (`G = 2`, `128` columns per super-block) when `num_blk64 >= 2`.
pub(super) const DEFAULT_SUPERBLOCK_K_BLOCKS: usize = 2;

/// Per-`[16 x 128]` super-block encoding mode (`2` bits in `superblock_mode` directory).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SuperblockMode {
    /// Mode `0`: single dense `7`-octave + `ctz` primary band + arbitrary-depth `deep_bands`.
    PrimaryDense = 0,
    /// Mode `1`: `2` anchor vectors + `1`-bit `band_selector_plane` + single dense payload + `deep_bands`.
    DualDense = 1,
    /// Mode `2`: `4` anchor vectors + `2`-bit `band_selector_plane` + single dense payload + `deep_bands`.
    QuadDense = 2,
    /// Mode `3`: `0 B` dense body; all non-zero (and `-0.0`) elements routed through self-contained
    /// `deep_bands` (`deep_band_index == 0`).
    SparseOnly = 3,
}

impl SuperblockMode {
    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 3 {
            0 => Self::PrimaryDense,
            1 => Self::DualDense,
            2 => Self::QuadDense,
            _ => Self::SparseOnly,
        }
    }

    #[inline]
    pub const fn anchor_band_count(self) -> usize {
        match self {
            Self::PrimaryDense => 1,
            Self::DualDense => 2,
            Self::QuadDense => 4,
            Self::SparseOnly => 0,
        }
    }

    #[inline]
    pub const fn selector_bits_per_element(self) -> usize {
        match self {
            Self::PrimaryDense | Self::SparseOnly => 0,
            Self::DualDense => 1,
            Self::QuadDense => 2,
        }
    }
}

/// Normalized representation of a single `BF16` element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NormalizedBf16 {
    Zero {
        sign_bit: u16,
    },
    FiniteNonZero {
        sign_bit: u16,
        effective_exp: i32,
        normalized_mantissa7: u32,
    },
    NonFinite {
        raw_bits: u16,
    },
}

/// Bijectively normalize any `16`-bit `BF16` pattern (all `65,024` finite patterns including all
/// `254` subnormals and `±0.0`, plus `512` `±Inf`/`NaN` non-finite patterns).
#[inline]
pub(super) fn normalize_bf16_bits(raw_bits: u16) -> NormalizedBf16 {
    let (sign_bit, raw_exp, raw_mantissa) = bf16_unpack(raw_bits);
    if raw_exp == 0xFF {
        return NormalizedBf16::NonFinite { raw_bits };
    }
    if raw_exp == 0 {
        if raw_mantissa == 0 {
            return NormalizedBf16::Zero { sign_bit };
        }
        let msb_index = (15 - raw_mantissa.leading_zeros()) as i32; // 0..=6
        let effective_exp = msb_index - 6; // -6..=0
        let normalized_mantissa7 = ((raw_mantissa as u32) << (7 - msb_index as u32)) & 0x7F;
        return NormalizedBf16::FiniteNonZero {
            sign_bit,
            effective_exp,
            normalized_mantissa7,
        };
    }
    NormalizedBf16::FiniteNonZero {
        sign_bit,
        effective_exp: raw_exp as i32,
        normalized_mantissa7: raw_mantissa as u32,
    }
}

/// Exact inverse of `normalize_bf16_bits` for any finite non-zero `(sign_bit, effective_exp, normalized_mantissa7)`.
#[inline]
pub(super) fn denormalize_finite_nonzero_bf16(
    sign_bit: u16,
    effective_exp: i32,
    normalized_mantissa7: u32,
) -> u16 {
    if effective_exp >= 1 {
        bf16_pack(sign_bit, effective_exp as u16, normalized_mantissa7 as u16)
    } else {
        let right_shift = (1 - effective_exp) as u32;
        let raw_mantissa = (128u32 + normalized_mantissa7) >> right_shift;
        bf16_pack(sign_bit, 0, raw_mantissa as u16)
    }
}

/// Check if `(effective_exp_shifted, normalized_mantissa7)` fits in a `7`-octave + `ctz` band
/// anchored at `anchor_exp`, returning `Some(magnitude)` (`1..=16320`) on match.
#[inline]
pub(super) fn try_encode_seven_octave_magnitude(
    anchor_exp: i32,
    shifted_effective_exp: i32,
    normalized_mantissa7: u32,
) -> Option<u32> {
    let delta = anchor_exp - shifted_effective_exp;
    let full_significand = 128u32 + normalized_mantissa7;
    if (0..=6).contains(&delta) {
        Some(full_significand << (6 - delta) as u32)
    } else if (7..=13).contains(&delta)
        && (full_significand.trailing_zeros() as i32) >= (delta - 6)
    {
        Some(full_significand >> (delta - 6) as u32)
    } else {
        None
    }
}

/// Exact inverse of `try_encode_seven_octave_magnitude` for `magnitude in 1..=16320`.
#[inline]
pub(super) fn decode_seven_octave_magnitude(
    magnitude: u32,
    anchor_exp: i32,
    col_shift: i32,
) -> (i32, u32) {
    let bit_length = 32 - magnitude.leading_zeros();
    let (delta, normalized_mantissa7) = if bit_length >= 8 {
        let shift_amount = bit_length - 8;
        (6 - shift_amount as i32, (magnitude >> shift_amount) - 128)
    } else {
        let shift_amount = 8 - bit_length;
        (6 + shift_amount as i32, (magnitude << shift_amount) - 128)
    };
    let effective_exp = (anchor_exp - delta) + col_shift;
    (effective_exp, normalized_mantissa7)
}

/// Pre-extracted finite element grid for one `[row_limit x group_col_limit]` super-block.
#[derive(Debug, Clone, Copy)]
pub(super) struct SuperblockCell {
    pub(super) sign_bit: u16,
    pub(super) shifted_effective_exp: i32,
    pub(super) normalized_mantissa7: u32,
    pub(super) is_finite_nonzero: bool,
}

impl SuperblockCell {
    pub(super) const ZERO_POS: Self = Self {
        sign_bit: 0,
        shifted_effective_exp: i32::MIN,
        normalized_mantissa7: 0,
        is_finite_nonzero: false,
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_codec::anchor_and_pack::{Bf16EncodeOptions, EncodedBf16Buffers};
    use crate::next_gen_codec::binary_format::{
        FormatId, SubtractiveSevenOctaveBuffer1Header, ABSENT_WORD_OFF,
        BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS, BUF1_FLAG_HAS_NONFINITE,
    };
    use crate::next_gen_codec::column_shift::clamp_column_shifts_for_unbiased_anchor;

    fn default_subtractive_options(has_column_shift: bool) -> Bf16EncodeOptions {
        Bf16EncodeOptions {
            format_id: FormatId::Bf16SubtractiveSevenOctave,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift,
        }
    }

    /// Exact integer bits-per-weight scaled by `1000` (`16000` == `16.000 bpw`, `0` floats).
    fn exact_milli_bpw(enc: &EncodedBf16Buffers, element_count: usize) -> u64 {
        let total_words =
            enc.buf1_u32.len() + enc.buf2_u32.as_ref().map_or(0, Vec::len);
        let total_bits = (total_words as u64) * 32;
        (total_bits * 1000) / (element_count as u64)
    }

    /// Deterministic integer PRNG (xorshift64*) for reproducible synthetic stress matrices.
    fn next_rand_u64(state: &mut u64) -> u64 {
        *state ^= *state >> 12;
        *state ^= *state << 25;
        *state ^= *state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[test]
    fn exhaustive_all_65536_bf16_patterns_lossless_roundtrip() {
        // Matrix shape 256 x 256 = 65,536 covering EVERY 16-bit BF16 pattern (all normals,
        // all 254 subnormals, +0.0, -0.0, +Inf, -Inf, and all 510 NaN payloads).
        let weights: Vec<u16> = (0u32..65_536u32).map(|v| v as u16).collect();
        let enc = encode_bf16_subtractive_seven_octave_tensor(
            &weights,
            1,
            256,
            256,
            &[],
            default_subtractive_options(false),
        )
        .expect("encode all 65,536 BF16 patterns");
        assert_eq!(enc.n_csr_entries, 0);
        assert_eq!(enc.header1.flags & BUF1_FLAG_HAS_NONFINITE, BUF1_FLAG_HAS_NONFINITE);
        let dec = decode_bf16_subtractive_seven_octave_tensor(
            &enc.buf1_u32,
            enc.buf2_u32.as_deref().unwrap(),
            &[],
        )
        .expect("decode all 65,536 BF16 patterns");
        assert_eq!(dec, weights, "Bit mismatch in exhaustive 65,536 BF16 round-trip");

        // Also verify all 65,280 finite patterns (255 * 256 = all normals + all 254 subnormals + ±0.0)
        // have a 0-byte nonfinite_exception_table!
        let finite_only: Vec<u16> = (0u32..65_536u32)
            .filter(|&v| ((v >> 7) & 0xFF) != 0xFF)
            .map(|v| v as u16)
            .collect();
        assert_eq!(finite_only.len(), 65_280);
        // Reshape as 255 x 256 = 65,280 (also tests ragged M % 16 != 0!)
        let shifts: Vec<i8> = (0..256).map(|c| ((c % 11) as i8) - 2).collect();
        let mut clamped_shifts = shifts.clone();
        clamp_column_shifts_for_unbiased_anchor(&[(&finite_only, 255)], 256, &mut clamped_shifts);
        let enc_fin = encode_bf16_subtractive_seven_octave_tensor(
            &finite_only,
            1,
            255,
            256,
            &clamped_shifts,
            default_subtractive_options(true),
        )
        .expect("encode all 65,280 finite BF16 patterns with clamped shifts");
        assert_eq!(enc_fin.header1.flags & BUF1_FLAG_HAS_NONFINITE, 0);
        let fin_sub_hdr1 = SubtractiveSevenOctaveBuffer1Header::from_words(&enc_fin.buf1_u32)
            .expect("parse SubtractiveSevenOctaveBuffer1Header");
        assert_eq!(fin_sub_hdr1.nonfinite_table_word_off, ABSENT_WORD_OFF);
        assert_eq!(fin_sub_hdr1.nonfinite_entry_count, 0);
        assert_eq!(fin_sub_hdr1.zero_finite_csr_sentinel, 0);
        let dec_fin = decode_bf16_subtractive_seven_octave_tensor(
            &enc_fin.buf1_u32,
            enc_fin.buf2_u32.as_deref().unwrap(),
            &clamped_shifts,
        )
        .expect("decode all 65,280 finite BF16 patterns");
        assert_eq!(dec_fin, finite_only);
    }

    #[test]
    fn stress_suite_ragged_bimodal_heavytail_spikes_subnormals_strict_shrink_and_zero_csr() {
        let mut rng_state = 0x5EED_CAFE_1234_5678u64;

        // 1. Ragged 19 x 73 with subnormals + -0.0 + normal bulk
        let (ragged_rows, ragged_cols) = (19usize, 73usize);
        let mut weights_ragged = Vec::with_capacity(ragged_rows * ragged_cols);
        for idx in 0..(ragged_rows * ragged_cols) {
            let rand_bits = next_rand_u64(&mut rng_state);
            let val = match idx {
                0 => 0x0000, // +0.0
                1 => 0x8000, // -0.0
                2 => 0x0001, // smallest +subnormal
                3 => 0x807F, // largest -subnormal
                _ => bf16_pack(
                    ((rand_bits >> 63) & 1) as u16,
                    122 + ((rand_bits >> 8) % 5) as u16,
                    (rand_bits & 0x7F) as u16,
                ),
            };
            weights_ragged.push(val);
        }
        let encoded_ragged = encode_bf16_subtractive_seven_octave_tensor(
            &weights_ragged,
            1,
            ragged_rows,
            ragged_cols,
            &[],
            default_subtractive_options(false),
        )
        .unwrap();
        assert_eq!(encoded_ragged.n_csr_entries, 0);
        let milli_bpw_ragged = exact_milli_bpw(&encoded_ragged, ragged_rows * ragged_cols);
        assert!(
            milli_bpw_ragged < 16_000,
            "Ragged 19x73 must shrink < 16.0 bpw, got {}.{:03} bpw",
            milli_bpw_ragged / 1000,
            milli_bpw_ragged % 1000
        );
        assert_eq!(
            decode_bf16_subtractive_seven_octave_tensor(
                &encoded_ragged.buf1_u32,
                encoded_ragged.buf2_u32.as_deref().unwrap(),
                &[],
            )
            .unwrap(),
            weights_ragged
        );

        // 2. 50/50 20-octave bimodal (triggers Mode 1 DualDense)
        let (bimodal_rows, bimodal_cols) = (64usize, 256usize);
        let mut weights_bimodal = Vec::with_capacity(bimodal_rows * bimodal_cols);
        for idx in 0..(bimodal_rows * bimodal_cols) {
            let rand_bits = next_rand_u64(&mut rng_state);
            let exp = if (idx & 1) == 0 {
                130 + ((rand_bits >> 8) % 3) as u16
            } else {
                110 + ((rand_bits >> 8) % 3) as u16
            };
            weights_bimodal.push(bf16_pack(
                ((rand_bits >> 63) & 1) as u16,
                exp,
                (rand_bits & 0x7F) as u16,
            ));
        }
        let encoded_bimodal = encode_bf16_subtractive_seven_octave_tensor(
            &weights_bimodal,
            1,
            bimodal_rows,
            bimodal_cols,
            &[],
            default_subtractive_options(false),
        )
        .unwrap();
        assert_eq!(encoded_bimodal.n_csr_entries, 0);
        assert_ne!(
            encoded_bimodal.header1.flags & BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS,
            0
        );
        let milli_bpw_bimodal = exact_milli_bpw(&encoded_bimodal, bimodal_rows * bimodal_cols);
        assert!(
            milli_bpw_bimodal < 16_000,
            "50/50 20-oct bimodal must shrink < 16.0 bpw, got {}.{:03} bpw",
            milli_bpw_bimodal / 1000,
            milli_bpw_bimodal % 1000
        );
        assert_eq!(
            decode_bf16_subtractive_seven_octave_tensor(
                &encoded_bimodal.buf1_u32,
                encoded_bimodal.buf2_u32.as_deref().unwrap(),
                &[],
            )
            .unwrap(),
            weights_bimodal
        );

        // 3. 20-octave heavy-tail (3-4 bands, triggers Mode 2 QuadDense)
        let (heavy_rows, heavy_cols) = (64usize, 256usize);
        let mut weights_heavy = Vec::with_capacity(heavy_rows * heavy_cols);
        for idx in 0..(heavy_rows * heavy_cols) {
            let rand_bits = next_rand_u64(&mut rng_state);
            let band_sel = (idx % 4) as u16;
            let exp = 132 - band_sel * 7 - ((rand_bits >> 8) % 3) as u16;
            weights_heavy.push(bf16_pack(
                ((rand_bits >> 63) & 1) as u16,
                exp,
                (rand_bits & 0x7F) as u16,
            ));
        }
        let encoded_heavy = encode_bf16_subtractive_seven_octave_tensor(
            &weights_heavy,
            1,
            heavy_rows,
            heavy_cols,
            &[],
            default_subtractive_options(false),
        )
        .unwrap();
        assert_eq!(encoded_heavy.n_csr_entries, 0);
        let milli_bpw_heavy = exact_milli_bpw(&encoded_heavy, heavy_rows * heavy_cols);
        assert!(
            milli_bpw_heavy < 16_000,
            "20-oct heavy-tail must shrink < 16.0 bpw, got {}.{:03} bpw",
            milli_bpw_heavy / 1000,
            milli_bpw_heavy % 1000
        );
        assert_eq!(
            decode_bf16_subtractive_seven_octave_tensor(
                &encoded_heavy.buf1_u32,
                encoded_heavy.buf2_u32.as_deref().unwrap(),
                &[],
            )
            .unwrap(),
            weights_heavy
        );

        // 4. Extreme e=250 spikes + normal bulk + subnormals + -0.0 (triggers Modal Band-1 + deep_band_index==0)
        let (spike_rows, spike_cols) = (64usize, 256usize);
        let mut weights_spikes = Vec::with_capacity(spike_rows * spike_cols);
        for idx in 0..(spike_rows * spike_cols) {
            let rand_bits = next_rand_u64(&mut rng_state);
            let val = if idx % 100 == 0 {
                bf16_pack(
                    ((rand_bits >> 63) & 1) as u16,
                    250,
                    (rand_bits & 0x7F) as u16,
                )
            } else if idx % 97 == 1 {
                bf16_pack(
                    ((rand_bits >> 63) & 1) as u16,
                    0,
                    1 + ((rand_bits & 0x7F) % 127) as u16,
                )
            } else if idx % 97 == 2 {
                0x8000 // -0.0
            } else {
                bf16_pack(
                    ((rand_bits >> 63) & 1) as u16,
                    123 + ((rand_bits >> 8) % 4) as u16,
                    (rand_bits & 0x7F) as u16,
                )
            };
            weights_spikes.push(val);
        }
        let encoded_spikes = encode_bf16_subtractive_seven_octave_tensor(
            &weights_spikes,
            1,
            spike_rows,
            spike_cols,
            &[],
            default_subtractive_options(false),
        )
        .unwrap();
        assert_eq!(encoded_spikes.n_csr_entries, 0);
        let milli_bpw_spikes = exact_milli_bpw(&encoded_spikes, spike_rows * spike_cols);
        assert!(
            milli_bpw_spikes < 16_000,
            "Extreme e=250 spikes + subnormals must shrink < 16.0 bpw, got {}.{:03} bpw",
            milli_bpw_spikes / 1000,
            milli_bpw_spikes % 1000
        );
        assert_eq!(
            decode_bf16_subtractive_seven_octave_tensor(
                &encoded_spikes.buf1_u32,
                encoded_spikes.buf2_u32.as_deref().unwrap(),
                &[],
            )
            .unwrap(),
            weights_spikes
        );

        // 5. Ultra-sparse + max normal + min subnormal + -0.0 (triggers Mode 3 SparseOnly)
        let (sparse_rows, sparse_cols) = (64usize, 256usize);
        let mut weights_sparse = vec![0x0000u16; sparse_rows * sparse_cols];
        weights_sparse[0] = 0x7F7F; // +max normal
        weights_sparse[17] = 0x8001; // -min subnormal
        weights_sparse[129] = 0x8000; // -0.0
        weights_sparse[4096 + 63] = 0x3F80; // +1.0
        let encoded_sparse = encode_bf16_subtractive_seven_octave_tensor(
            &weights_sparse,
            1,
            sparse_rows,
            sparse_cols,
            &[],
            default_subtractive_options(false),
        )
        .unwrap();
        assert_eq!(encoded_sparse.n_csr_entries, 0);
        assert_ne!(
            encoded_sparse.header1.flags & BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS,
            0
        );
        let milli_bpw_sparse = exact_milli_bpw(&encoded_sparse, sparse_rows * sparse_cols);
        assert!(
            milli_bpw_sparse < 2_000,
            "Ultra-sparse matrix must compress < 2.0 bpw, got {}.{:03} bpw",
            milli_bpw_sparse / 1000,
            milli_bpw_sparse % 1000
        );
        assert_eq!(
            decode_bf16_subtractive_seven_octave_tensor(
                &encoded_sparse.buf1_u32,
                encoded_sparse.buf2_u32.as_deref().unwrap(),
                &[],
            )
            .unwrap(),
            weights_sparse
        );
    }

    #[test]
    fn full_model_quantize_subtractive_seven_octave_zero_passthrough_2d_3d_lossless() {
        use crate::next_gen_codec::binary_format::u16_slice_to_le_bytes;
        use crate::next_gen_codec::quantize_model::{
            quantize_loaded_safetensors, ModelArchHints, QuantizeConfig, SpeculativeMode,
        };
        use crate::next_gen_codec::safetensors_io::{
            encode_aligned_safetensors_bytes, LoadedSafetensors, OutputTensor,
        };
        use crate::next_gen_codec::verify_lossless::verify_loaded_pair;
        use std::collections::BTreeMap;

        let mut rng = 0x1357_9BDF_2468_ACE0u64;
        let mut make_bf16 = |count: usize| -> Vec<u16> {
            (0..count)
                .map(|idx| {
                    let r = next_rand_u64(&mut rng);
                    if idx == 0 {
                        0x8000 // -0.0
                    } else if idx == 1 {
                        0x0001 // min subnormal
                    } else {
                        bf16_pack(
                            ((r >> 63) & 1) as u16,
                            122 + ((r >> 8) % 5) as u16,
                            (r & 0x7F) as u16,
                        )
                    }
                })
                .collect()
        };

        let hidden = 128usize;
        let inter = 192usize;
        let tensors = vec![
            OutputTensor {
                name: "model.embed_tokens.weight".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![256, hidden],
                data: u16_slice_to_le_bytes(&make_bf16(256 * hidden)),
            },
            OutputTensor {
                name: "model.layers.0.mlp.gate_proj.weight".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![inter, hidden],
                data: u16_slice_to_le_bytes(&make_bf16(inter * hidden)),
            },
            OutputTensor {
                name: "model.layers.0.mlp.up_proj.weight".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![inter, hidden],
                data: u16_slice_to_le_bytes(&make_bf16(inter * hidden)),
            },
            OutputTensor {
                name: "model.layers.0.mlp.down_proj.weight".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![hidden, inter],
                data: u16_slice_to_le_bytes(&make_bf16(hidden * inter)),
            },
            OutputTensor {
                name: "model.layers.0.mlp.experts.gate_up_proj".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![4, inter, hidden],
                data: u16_slice_to_le_bytes(&make_bf16(4 * inter * hidden)),
            },
            OutputTensor {
                name: "model.layers.0.input_layernorm.weight".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![hidden],
                data: u16_slice_to_le_bytes(&make_bf16(hidden)),
            },
        ];

        let orig = LoadedSafetensors::from_bytes(
            encode_aligned_safetensors_bytes(&BTreeMap::new(), &tensors).unwrap(),
        )
        .unwrap();
        let cfg = QuantizeConfig {
            speculative_mode: SpeculativeMode::SubtractiveSevenOctave,
            enable_paired_copermute: true,
            enable_column_shift: true,
            enable_moe_3d_fusion: true,
            arch_hints: ModelArchHints::default(),
            roofline: Default::default(),
        };
        let (quant_bytes, summary) = quantize_loaded_safetensors(&orig, &cfg).unwrap();
        let quant = LoadedSafetensors::from_bytes(quant_bytes).unwrap();
        let report = verify_loaded_pair(&orig, &quant).unwrap();

        assert!(
            report.outcome_lossless_match,
            "Lossless verification failed: {:?}",
            report.mismatches
        );
        // Only the 1D input_layernorm.weight stays Passthrough; 0 2D/3D BF16 Passthrough!
        assert_eq!(summary.passthrough_count, 1);
        assert_eq!(summary.encoded_count, 5);
        assert!(
            report.quantized_bytes < report.original_bytes,
            "Expected strict shrink: quant {} >= orig {}",
            report.quantized_bytes,
            report.original_bytes
        );
    }

    #[test]
    fn isolated_outlier_superblock_stays_primary_mode_when_mode_dir_exceeds_savings() {
        // Large matrix (1024 x 512 = 64 x 4 = 256 superblocks -> mode_dir = 16 u32) where ONLY
        // superblock (0, 0) is bimodal (would save ~4-8 u32 in Mode 1, strictly less than 16 u32).
        // The net-shrink gate must keep `BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS == 0` while remaining
        // 100% bit-exact lossless.
        let row_count = 1024usize;
        let col_count = 512usize;
        let mut weights = vec![0u16; row_count * col_count];
        for r in 0..row_count {
            for c in 0..col_count {
                let is_outlier_sb = r < 16 && c < 128;
                let exp = if is_outlier_sb && ((r + c) & 1) == 0 {
                    118u16
                } else {
                    126u16 - ((r * 3 + c * 5) % 4) as u16
                };
                weights[r * col_count + c] =
                    bf16_pack(((r ^ c) & 1) as u16, exp, ((r * 7 + c * 11) & 0x7F) as u16);
            }
        }
        let opts = Bf16EncodeOptions {
            format_id: FormatId::Bf16SubtractiveSevenOctave,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: false,
        };
        let enc =
            encode_bf16_subtractive_seven_octave_tensor(&weights, 1, row_count, col_count, &[], opts)
                .expect("encode isolated outlier");
        assert_eq!(
            enc.header1.flags & BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS,
            0,
            "isolated outlier superblock must not trigger tensor-wide multimode directory overhead"
        );
        let dec = decode_bf16_subtractive_seven_octave_tensor(
            &enc.buf1_u32,
            enc.buf2_u32.as_ref().unwrap(),
            &[],
        )
        .expect("decode isolated outlier");
        assert_eq!(dec, weights);
    }
}
