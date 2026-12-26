// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Adversarial `L2` pure-integer GPU & codec oracle tests for `FormatId::Bf16SubtractiveSevenOctave = 10`
//! (`engine/src/next_gen_runtime/oracle_tests/subtractive_seven_octave_adversarial.rs`).
//!
//! 100% exact integer / dyadic arithmetic (`0` `f32`/`f64` sums, norms, casts, or float accumulators).
//! Grouped into 9 slice-targeted `#[test]` harnesses covering Slices `1A`, `1B`, `2`, `3`, `4`, `5A`, `5B`, and `5C`.
//!
//! Used by: `cargo test --offline --lib next_gen_runtime::oracle_tests::subtractive_seven_octave_adversarial -- --skip backends::cpu`.

use crate::backends::vulkan::device_caps::{
    VulkanExecProfile, VulkanProfileOverrides, VulkanStorageProfile, VulkanTier,
};
use crate::backends::vulkan::loader::{VK_COMPONENT_TYPE_SINT32_KHR, VK_COMPONENT_TYPE_SINT8_KHR};
use crate::next_gen_codec::anchor_and_pack::Bf16EncodeOptions;
use crate::next_gen_codec::binary_format::{
    bf16_pack, ceil_div, decode_group_k_blocks_flag, le_bytes_to_u16_vec, le_bytes_to_u32_vec,
    pack_column_shifts_i8, read_bits_u32, u16_slice_to_le_bytes, u32_slice_to_le_bytes,
    FormatId as CodecFormatId, SourceLayout, TensorDescriptorMap, BUF1_FLAG_HAS_DEEP_BANDS,
    BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS, BUF1_FLAG_HAS_NONFINITE, BUF1_FLAG_IS_MOE_3D,
    BUF1_FLAG_RAGGED_ZERO_PAD, HALF_ROW_COLS, TILE_COLS, TILE_ROWS,
};
use crate::next_gen_codec::column_shift::clamp_column_shifts_for_unbiased_anchor;
use crate::next_gen_codec::quantize_model::{
    quantize_bf16_safetensors_file, ModelArchHints, QuantizeConfig, SpeculativeMode,
};
use crate::next_gen_codec::safetensors_io::{
    write_aligned_safetensors, LoadedSafetensors, OutputTensor,
};
use crate::next_gen_codec::subtractive_seven_octave::{
    encode_bf16_subtractive_seven_octave_tensor, SuperblockMode, EMPTY_ROW_ANCHOR_EXP_U8,
};
use crate::next_gen_codec::verify_lossless::verify_quantized_safetensors;
use crate::next_gen_runtime::abi::{
    nextgen_spec_constants_from_profile, Buffer1Header, Buffer2Header, FormatId, NextGenDtype,
    BUF1_FLAG_HAS_NON_PRIMARY_MODES, NEXTGEN_STORAGE_FLAG_COOP_MAT, NEXTGEN_STORAGE_FLAG_INT_DOT,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    record_linear_bf16, record_moe_3d_bf16, MatrixDispatchScratch,
};
use crate::next_gen_runtime::embed_and_lm_head::record_embed_gather_bf16;
use crate::next_gen_runtime::oracle_tests::{
    bf16_to_exact_dyadic, exact_bf16_dot_rne, exact_dyadic_to_bf16_rne,
};
use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Process-wide lock serializing tests that inspect or toggle environment variables.
static ENV_VAR_TEST_MUTEX: Mutex<()> = Mutex::new(());

/// RAII guard that unconditionally removes an ephemeral `/dev/shm/bitlock_ephemeral_*` directory
/// on scope exit (including when a test fails via `panic!`).
struct EphemeralShmDirGuard {
    dir_path: PathBuf,
}

impl EphemeralShmDirGuard {
    fn create_fresh(dir_name: &str) -> Self {
        assert!(
            dir_name.starts_with("bitlock_ephemeral_"),
            "ephemeral scratch directory must start with bitlock_ephemeral_"
        );
        let dir_path = PathBuf::from("/dev/shm").join(dir_name);
        let _ = std::fs::remove_dir_all(&dir_path);
        std::fs::create_dir_all(&dir_path).expect("create /dev/shm ephemeral test dir");
        Self { dir_path }
    }

    fn path(&self) -> &Path {
        &self.dir_path
    }
}

impl Drop for EphemeralShmDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir_path);
    }
}

/// RAII guard restoring an environment variable to its exact pre-test state on drop.
struct EnvVarRestoreGuard {
    key: &'static str,
    previous_value: Option<String>,
}

impl EnvVarRestoreGuard {
    fn unset(key: &'static str) -> Self {
        let previous_value = std::env::var(key).ok();
        std::env::remove_var(key);
        Self {
            key,
            previous_value,
        }
    }
}

impl Drop for EnvVarRestoreGuard {
    fn drop(&mut self) {
        match &self.previous_value {
            Some(val) => std::env::set_var(self.key, val),
            None => std::env::remove_var(self.key),
        }
    }
}

/// Deterministic integer `SplitMix64` step (`0` floats).
#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut mixed = *state;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^ (mixed >> 31)
}

/// Pure-integer IEEE-754 `BF16` `NaN` predicate (`exp == 0xFF && mant != 0`).
#[inline]
fn bf16_is_nan(bits: u16) -> bool {
    ((bits >> 7) & 0xFF) == 0xFF && (bits & 0x7F) != 0
}

/// Write a `256 B`-aligned `.safetensors` test fixture onto disk with empty initial metadata.
fn write_test_safetensors(path: &Path, tensors: &[OutputTensor]) {
    write_aligned_safetensors(path, &BTreeMap::new(), tensors)
        .expect("write_test_safetensors failed");
}

/// Add `(value << bit_shift)` into a `10`-limb (`640`-bit) unsigned Kulisch integer accumulator.
#[inline]
fn kulisch_add_shifted_u64(limbs: &mut [u64; 10], value: u64, bit_shift: usize) {
    if value == 0 {
        return;
    }
    let word_idx = bit_shift >> 6;
    let rem_shift = (bit_shift & 63) as u32;
    let shifted_wide = (value as u128) << rem_shift;
    let low_part = shifted_wide as u64;
    let high_part = (shifted_wide >> 64) as u64;

    let mut carry: u128 = low_part as u128;
    let mut cur_idx = word_idx;
    while carry != 0 && cur_idx < limbs.len() {
        let sum = (limbs[cur_idx] as u128) + carry;
        limbs[cur_idx] = sum as u64;
        carry = sum >> 64;
        cur_idx += 1;
    }
    if high_part != 0 && word_idx + 1 < limbs.len() {
        let mut hi_carry: u128 = high_part as u128;
        let mut hi_idx = word_idx + 1;
        while hi_carry != 0 && hi_idx < limbs.len() {
            let sum = (limbs[hi_idx] as u128) + hi_carry;
            limbs[hi_idx] = sum as u64;
            hi_carry = sum >> 64;
            hi_idx += 1;
        }
    }
}

/// Pure-integer IEEE-754 `FP32` `RNE` dot-product oracle `sum_k w_bf16[k] * x_bf16[k] -> u32`
/// using an exact `640`-bit (`10 x u64`) Kulisch superaccumulator anchored at `2^-266`
/// (`0` intermediate truncation across the entire `[-266 .. +270]` `BF16 x BF16` exponent span,
/// rounded in ONE single IEEE-754 `FP32` `RNE` step; `0` floats).
pub fn exact_bf16_dot_fp32_rne(w_bf16: &[u16], x_bf16: &[u16]) -> u32 {
    const MIN_PRODUCT_EXP2: i32 = -266;
    assert_eq!(w_bf16.len(), x_bf16.len());

    let mut pos_limbs = [0u64; 10];
    let mut neg_limbs = [0u64; 10];

    for (&wb, &xb) in w_bf16.iter().zip(x_bf16.iter()) {
        let Some((sw, ew, mw)) = bf16_to_exact_dyadic(wb) else {
            return 0x7FC0_0000;
        };
        let Some((sx, ex, mx)) = bf16_to_exact_dyadic(xb) else {
            return 0x7FC0_0000;
        };
        if mw == 0 || mx == 0 {
            continue;
        }
        let prod = (mw as u64) * (mx as u64);
        let bit_shift = (ew + ex - MIN_PRODUCT_EXP2) as usize;
        if sw ^ sx {
            kulisch_add_shifted_u64(&mut neg_limbs, prod, bit_shift);
        } else {
            kulisch_add_shifted_u64(&mut pos_limbs, prod, bit_shift);
        }
    }

    let mut ordering = core::cmp::Ordering::Equal;
    for idx in (0..10).rev() {
        if pos_limbs[idx] != neg_limbs[idx] {
            ordering = pos_limbs[idx].cmp(&neg_limbs[idx]);
            break;
        }
    }
    if ordering == core::cmp::Ordering::Equal {
        return 0x0000_0000;
    }

    let (sign_bit, larger, smaller) = if ordering == core::cmp::Ordering::Greater {
        (0x0000_0000u32, &pos_limbs, &neg_limbs)
    } else {
        (0x8000_0000u32, &neg_limbs, &pos_limbs)
    };

    let mut mag_limbs = [0u64; 10];
    let mut borrow: u64 = 0;
    for idx in 0..10 {
        let (diff1, b1) = larger[idx].overflowing_sub(smaller[idx]);
        let (diff2, b2) = diff1.overflowing_sub(borrow);
        mag_limbs[idx] = diff2;
        borrow = u64::from(b1 || b2);
    }
    debug_assert_eq!(borrow, 0);

    let top_limb_idx = (0..10)
        .rev()
        .find(|&idx| mag_limbs[idx] != 0)
        .expect("non-zero Kulisch magnitude");
    let msb_in_limb = 63 - (mag_limbs[top_limb_idx].leading_zeros() as i32);
    let msb_bit_index = (top_limb_idx as i32) * 64 + msb_in_limb;
    let unbiased_exp = MIN_PRODUCT_EXP2 + msb_bit_index;

    if unbiased_exp > 127 {
        return sign_bit | 0x7F80_0000;
    }

    let target_lsb_exp = if unbiased_exp >= -126 {
        unbiased_exp - 23
    } else {
        -149
    };
    let right_shift = (target_lsb_exp - MIN_PRODUCT_EXP2) as usize;
    debug_assert!(right_shift >= 117);

    let get_bit = |bit_pos: usize| -> bool {
        let limb = bit_pos >> 6;
        if limb >= 10 {
            false
        } else {
            ((mag_limbs[limb] >> (bit_pos & 63)) & 1) != 0
        }
    };

    // Extract up to 25 bits at `mag_limbs >> right_shift` (fits in u32 because msb - right_shift <= 23).
    let q_limb = right_shift >> 6;
    let q_rem = right_shift & 63;
    let q_wide: u128 = if q_limb >= 10 {
        0
    } else {
        let lo = mag_limbs[q_limb] as u128;
        let hi = if q_limb + 1 < 10 {
            mag_limbs[q_limb + 1] as u128
        } else {
            0
        };
        (lo | (hi << 64)) >> q_rem
    };
    let quotient = q_wide as u32;
    let guard_bit = get_bit(right_shift - 1);
    let sticky_top = right_shift - 1;
    let sticky_full_limbs = sticky_top >> 6;
    let sticky_rem_bits = sticky_top & 63;
    let mut sticky_bit = mag_limbs[..sticky_full_limbs].iter().any(|&w| w != 0);
    if !sticky_bit && sticky_rem_bits > 0 && sticky_full_limbs < 10 {
        let mask = (1u64 << sticky_rem_bits) - 1;
        sticky_bit = (mag_limbs[sticky_full_limbs] & mask) != 0;
    }

    let round_up = guard_bit && (sticky_bit || ((quotient & 1) != 0));
    let mut rounded_sig = quotient + u32::from(round_up);
    if rounded_sig == 0 {
        return sign_bit;
    }

    if unbiased_exp < -126 {
        if rounded_sig >= (1u32 << 23) {
            return sign_bit | 0x0080_0000;
        }
        return sign_bit | rounded_sig;
    }

    let mut biased_exp = (unbiased_exp + 127) as u32;
    if rounded_sig >= (1u32 << 24) {
        rounded_sig >>= 1;
        biased_exp += 1;
        if biased_exp >= 255 {
            return sign_bit | 0x7F80_0000;
        }
    }
    sign_bit | (biased_exp << 23) | (rounded_sig & 0x007F_FFFF)
}

/// Pure-integer signal & error energy (`u128`) for Draft SQNR checks (`0` floats).
fn pure_integer_bf16_signal_and_noise_energy(
    reference_bf16: &[u16],
    candidate_bf16: &[u16],
) -> (u128, u128) {
    assert_eq!(reference_bf16.len(), candidate_bf16.len());
    let mut max_exp = -200i32;
    for (&r_bits, &c_bits) in reference_bf16.iter().zip(candidate_bf16.iter()) {
        if let Some((_, re, rm)) = bf16_to_exact_dyadic(r_bits) {
            if rm != 0 {
                max_exp = max_exp.max(re);
            }
        }
        if let Some((_, ce, cm)) = bf16_to_exact_dyadic(c_bits) {
            if cm != 0 {
                max_exp = max_exp.max(ce);
            }
        }
    }
    if max_exp == -200 {
        return (0, 0);
    }
    let common_exp = max_exp - 24;
    let mut sig_energy = 0u128;
    let mut err_energy = 0u128;
    for (&r_bits, &c_bits) in reference_bf16.iter().zip(candidate_bf16.iter()) {
        let r_scaled = match bf16_to_exact_dyadic(r_bits) {
            Some((rs, re, rm)) if rm != 0 && re >= common_exp => {
                let mag = (rm as i128) << ((re - common_exp) as u32);
                if rs { -mag } else { mag }
            }
            _ => 0i128,
        };
        let c_scaled = match bf16_to_exact_dyadic(c_bits) {
            Some((cs, ce, cm)) if cm != 0 && ce >= common_exp => {
                let mag = (cm as i128) << ((ce - common_exp) as u32);
                if cs { -mag } else { mag }
            }
            _ => 0i128,
        };
        let diff = c_scaled - r_scaled;
        sig_energy = sig_energy.saturating_add(r_scaled.unsigned_abs().pow(2));
        err_energy = err_energy.saturating_add(diff.unsigned_abs().pow(2));
    }
    (sig_energy, err_energy)
}

/// Pure-integer `Buffer 1`-only Draft weight reconstructor (`rounded_quotient << 9`, `0` `Buffer 2` reads).
/// Decodes the exact quantized Draft weight matrix `[orig_m, orig_k]` represented by `Buffer 1`
/// using `exact_dyadic_to_bf16_rne` (`0` floats).
fn decode_buffer1_draft_weights_bf16(buf1_u32: &[u32], column_shifts_i8: &[i8]) -> Vec<u16> {
    assert!(
        buf1_u32.len() >= 16,
        "Buffer 1 must contain at least 16 header words"
    );
    let flags = buf1_u32[2];
    let row_count = buf1_u32[3] as usize;
    let col_count = buf1_u32[4] as usize;
    let tile_off1_base = buf1_u32[6] as usize;
    let tiles_data1_base = buf1_u32[7] as usize;
    let total_tiles = buf1_u32[14] as usize;
    let has_multimode = (flags & BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS) != 0;
    let is_ragged_tensor = (flags & BUF1_FLAG_RAGGED_ZERO_PAD) != 0;
    let group_k_blocks = decode_group_k_blocks_flag(flags) as usize;
    let row_tiles = ceil_div(row_count, TILE_ROWS);
    let num_blk64 = ceil_div(col_count, TILE_COLS);
    let num_groups = ceil_div(num_blk64, group_k_blocks);
    let after_tiles1 = tiles_data1_base + (buf1_u32[tile_off1_base + total_tiles] as usize) + 2;
    let mode_dir_base = if has_multimode {
        (8..16)
            .filter(|&idx| idx != 10 && idx != 14)
            .map(|idx| buf1_u32[idx] as usize)
            .filter(|&off| (after_tiles1..buf1_u32.len()).contains(&off))
            .min()
            .unwrap_or(after_tiles1)
    } else {
        0usize
    };

    let mut out_draft_bf16 = vec![0u16; row_count * col_count];
    for row_tile_idx in 0..row_tiles {
        let row_base = row_tile_idx * TILE_ROWS;
        let row_limit = (row_count - row_base).min(TILE_ROWS);
        for group_idx in 0..num_groups {
            let superblock_flat_idx = row_tile_idx * num_groups + group_idx;
            let mode = if has_multimode {
                let word = buf1_u32[mode_dir_base + (superblock_flat_idx >> 4)];
                SuperblockMode::from_bits(word >> ((superblock_flat_idx & 15) * 2))
            } else {
                SuperblockMode::PrimaryDense
            };
            if mode == SuperblockMode::SparseOnly {
                continue;
            }
            let first_blk64 = group_idx * group_k_blocks;
            let tiles_in_group = (num_blk64 - first_blk64).min(group_k_blocks);
            let num_bands = mode.anchor_band_count();
            let selector_bits = mode.selector_bits_per_element();
            let mut anchor_bands = vec![[EMPTY_ROW_ANCHOR_EXP_U8; TILE_ROWS]; num_bands];

            for local_tile in 0..tiles_in_group {
                let blk64_idx = first_blk64 + local_tile;
                let tile_col_base = blk64_idx * TILE_COLS;
                let col_limit_tile = (col_count - tile_col_base).min(TILE_COLS);
                let is_ragged_tile =
                    is_ragged_tensor && (row_limit < TILE_ROWS || col_limit_tile < TILE_COLS);
                let eff_rows = if is_ragged_tile { row_limit } else { TILE_ROWS };
                let eff_cols = if is_ragged_tile {
                    col_limit_tile
                } else {
                    TILE_COLS
                };
                let valid_count = eff_rows * eff_cols;

                let tile_idx = row_tile_idx * num_blk64 + blk64_idx;
                let tile_off_now = buf1_u32[tile_off1_base + tile_idx] as usize;
                let tile_off_next = buf1_u32[tile_off1_base + tile_idx + 1] as usize;
                if tile_off_now == tile_off_next {
                    continue;
                }
                let mut b1_cursor = tiles_data1_base + tile_off_now;
                if local_tile == 0 {
                    let anchor_words_per_band = if is_ragged_tile {
                        ceil_div(eff_rows, 4)
                    } else {
                        4
                    };
                    for anchor_band in anchor_bands.iter_mut().take(num_bands) {
                        for word_idx in 0..anchor_words_per_band {
                            let packed = buf1_u32[b1_cursor + word_idx];
                            for byte_idx in 0..4 {
                                let row_local = word_idx * 4 + byte_idx;
                                if row_local < eff_rows {
                                    anchor_band[row_local] =
                                        ((packed >> (byte_idx * 8)) & 0xFF) as u8;
                                }
                            }
                        }
                        b1_cursor += anchor_words_per_band;
                    }
                }

                let selector_word_count = if selector_bits == 0 {
                    0
                } else {
                    ceil_div(valid_count * selector_bits, 32)
                };
                let nibble_word_count = ceil_div(valid_count, 8);
                let sign_word_count = ceil_div(valid_count, 32);

                let selector_base = b1_cursor;
                let quotient_base = selector_base + selector_word_count;
                let sign_base = quotient_base + nibble_word_count;
                let escape_base = sign_base + sign_word_count;
                let mut escape_bit_cursor = 0usize;
                let mut elem_idx = 0usize;

                for k_half in 0..2usize {
                    let half_col_start = k_half * HALF_ROW_COLS;
                    let col_limit_half = if k_half == 0 {
                        eff_cols.min(HALF_ROW_COLS)
                    } else {
                        eff_cols.saturating_sub(HALF_ROW_COLS)
                    };
                    for row_local in 0..eff_rows {
                        for col_in_half in 0..col_limit_half {
                            let nibble_word_idx = elem_idx >> 3;
                            let nibble_shift = ((elem_idx & 7) << 2) as u32;
                            let mut rounded_quotient =
                                (buf1_u32[quotient_base + nibble_word_idx] >> nibble_shift) & 0xF;
                            if rounded_quotient == 15 {
                                let escape_val =
                                    read_bits_u32(&buf1_u32[escape_base..], escape_bit_cursor, 5);
                                escape_bit_cursor += 5;
                                rounded_quotient = 15 + escape_val;
                            }
                            let sign_bit = ((buf1_u32[sign_base + (elem_idx >> 5)]
                                >> (elem_idx & 31))
                                & 1) as u16;
                            let band_id = if selector_bits == 1 {
                                ((buf1_u32[selector_base + (elem_idx >> 5)] >> (elem_idx & 31))
                                    & 1) as usize
                            } else if selector_bits == 2 {
                                ((buf1_u32[selector_base + (elem_idx >> 4)]
                                    >> ((elem_idx & 15) * 2))
                                    & 3) as usize
                            } else {
                                0usize
                            };

                            let col_in_tile = half_col_start + col_in_half;
                            if row_local < row_limit && col_in_tile < col_limit_tile {
                                let global_row = row_base + row_local;
                                let global_col = tile_col_base + col_in_tile;
                                let anchor_u8 = anchor_bands[band_id][row_local];
                                let draft_bf16 = if rounded_quotient == 0
                                    || anchor_u8 == EMPTY_ROW_ANCHOR_EXP_U8
                                {
                                    sign_bit << 15
                                } else {
                                    let col_shift = if column_shifts_i8.is_empty() {
                                        0i32
                                    } else {
                                        column_shifts_i8[global_col] as i32
                                    };
                                    // Draft magnitude is `rounded_quotient << 9` at scale `2^(anchor - 127 - 13 + col_shift)`
                                    // = `rounded_quotient * 2^(anchor + col_shift - 131)`.
                                    let signed_q = if sign_bit != 0 {
                                        -(rounded_quotient as i128)
                                    } else {
                                        rounded_quotient as i128
                                    };
                                    let exp2 = (anchor_u8 as i32) + col_shift - 131;
                                    exact_dyadic_to_bf16_rne(signed_q, exp2)
                                };
                                out_draft_bf16[global_row * col_count + global_col] = draft_bf16;
                            }
                            elem_idx += 1;
                        }
                    }
                }
            }
        }
    }
    out_draft_bf16
}

/// Upload an encoded FormatId 10 `2D` matrix onto `NextGenVulkanContext`.
fn upload_subtractive_2d_weight(
    ctx: &NextGenVulkanContext,
    name: &str,
    weights_bf16: &[u16],
    rows: usize,
    cols: usize,
    shifts_i8: &[i8],
) -> (LoadedNextGenWeight, Vec<u32>) {
    let has_shift = !shifts_i8.is_empty();
    let mut clamped_shifts = shifts_i8.to_vec();
    if has_shift {
        clamp_column_shifts_for_unbiased_anchor(&[(weights_bf16, rows)], cols, &mut clamped_shifts);
    }
    let opts = Bf16EncodeOptions {
        format_id: CodecFormatId::Bf16SubtractiveSevenOctave,
        has_o1_row_offsets: false,
        plane_a_is_8bit: false,
        emit_funnel_norms: false,
        has_column_shift: has_shift,
    };
    let encoded = encode_bf16_subtractive_seven_octave_tensor(
        weights_bf16,
        1,
        rows,
        cols,
        &clamped_shifts,
        opts,
    )
    .expect("encode_bf16_subtractive_seven_octave_tensor failed");
    let b1_bytes: &[u8] = bytemuck::cast_slice(&encoded.buf1_u32);
    let b2_u32 = encoded
        .buf2_u32
        .as_ref()
        .expect("SubtractiveSevenOctave Buffer 2 required");
    let b2_bytes: &[u8] = bytemuck::cast_slice(b2_u32);
    let hdr1 = Buffer1Header::parse_bytes(b1_bytes).expect("parse Buffer1Header");
    let hdr2 = Buffer2Header::parse_bytes(b2_bytes).expect("parse Buffer2Header");
    let shift_buf = if has_shift {
        let k_pad = cols.div_ceil(64) * 64;
        let packed = pack_column_shifts_i8(&clamped_shifts, k_pad);
        Some(Arc::new(
            ctx.alloc_and_upload_device(bytemuck::cast_slice(&packed))
                .expect("upload shifts"),
        ))
    } else {
        None
    };
    let loaded = LoadedNextGenWeight {
        logical_name: name.to_string(),
        format_id: FormatId::Bf16SubtractiveSevenOctave,
        orig_dtype: "BF16".to_string(),
        orig_shape: vec![rows, cols],
        buf1_header: Some(hdr1),
        buf2_header: Some(hdr2),
        weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_bytes).expect("upload buf1")),
        weight_buf2: Some(Arc::new(
            ctx.alloc_and_upload_device(b2_bytes).expect("upload buf2"),
        )),
        column_shift_buf: shift_buf,
        paired_perm_group: None,
    };
    (loaded, encoded.buf1_u32)
}

/// Execute `record_linear_bf16` (`BF16` output) and return unpacked `[token_count, rows]` `BF16` words.
fn run_gpu_linear_bf16_out(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
    rows: usize,
    cols: usize,
    activations_unpadded: &[u16],
    token_count: usize,
    is_draft: bool,
) -> Result<Vec<u16>, String> {
    assert_eq!(activations_unpadded.len(), token_count * cols);
    let in_stride_u16 = cols.div_ceil(2) * 2;
    let out_stride_u16 = rows.div_ceil(2) * 2;
    let mut padded_in = vec![0u16; token_count * in_stride_u16];
    for tok in 0..token_count {
        padded_in[tok * in_stride_u16..tok * in_stride_u16 + cols]
            .copy_from_slice(&activations_unpadded[tok * cols..(tok + 1) * cols]);
    }
    let in_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&padded_in))?;
    let out_bytes = token_count * out_stride_u16 * 2;
    let out_dev = ctx.allocator.alloc_device_buffer(out_bytes.max(256))?;
    let mut scratch =
        MatrixDispatchScratch::allocate(ctx, token_count as u32, cols as u32, rows as u32)?;
    let mut rec = ctx.begin_recording(true)?;
    record_linear_bf16(
        ctx,
        &mut rec,
        &mut scratch,
        weight,
        BufferBinding::whole(&in_dev),
        None,
        BufferBinding::whole(&out_dev),
        token_count as u32,
        is_draft,
        NextGenDtype::Bf16,
    )?;
    let cmd = rec.finish()?;
    ctx.submit_and_wait(&cmd)?;
    let raw = ctx.download_from_device(&out_dev, 0, out_bytes)?;
    let raw_u16: &[u16] = bytemuck::cast_slice(&raw);
    let mut unpacked = Vec::with_capacity(token_count * rows);
    for tok in 0..token_count {
        unpacked.extend_from_slice(&raw_u16[tok * out_stride_u16..tok * out_stride_u16 + rows]);
    }
    Ok(unpacked)
}

/// Execute `record_linear_bf16` (`FP32` output) and return `[token_count, rows]` IEEE-754 `u32` words.
fn run_gpu_linear_fp32_out(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
    rows: usize,
    cols: usize,
    activations_unpadded: &[u16],
    token_count: usize,
) -> Result<Vec<u32>, String> {
    assert_eq!(activations_unpadded.len(), token_count * cols);
    let in_stride_u16 = cols.div_ceil(2) * 2;
    let mut padded_in = vec![0u16; token_count * in_stride_u16];
    for tok in 0..token_count {
        padded_in[tok * in_stride_u16..tok * in_stride_u16 + cols]
            .copy_from_slice(&activations_unpadded[tok * cols..(tok + 1) * cols]);
    }
    let in_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&padded_in))?;
    let out_bytes = token_count * rows * 4;
    let out_dev = ctx.allocator.alloc_device_buffer(out_bytes.max(256))?;
    let mut scratch =
        MatrixDispatchScratch::allocate(ctx, token_count as u32, cols as u32, rows as u32)?;
    let mut rec = ctx.begin_recording(true)?;
    record_linear_bf16(
        ctx,
        &mut rec,
        &mut scratch,
        weight,
        BufferBinding::whole(&in_dev),
        None,
        BufferBinding::whole(&out_dev),
        token_count as u32,
        false,
        NextGenDtype::Fp32,
    )?;
    let cmd = rec.finish()?;
    ctx.submit_and_wait(&cmd)?;
    let raw = ctx.download_from_device(&out_dev, 0, out_bytes)?;
    Ok(bytemuck::cast_slice::<u8, u32>(&raw).to_vec())
}

// ============================================================================
// 1. Slice 1A — 3D Conv1d Not Hijacked as 3D MoE
// ============================================================================
#[test]
fn test_adv_slice1a_conv1d_3d_not_hijacked_as_moe() {
    let shm_guard = EphemeralShmDirGuard::create_fresh("bitlock_ephemeral_adv_conv1d");
    let orig_path = shm_guard.path().join("orig_conv1d.safetensors");
    let quant_path = shm_guard.path().join("quant_conv1d.safetensors");

    let c_out = 32usize;
    let c_in = 16usize;
    let k_t = 3usize;
    let elem_count = c_out * c_in * k_t;
    let mut rng = 0xC041_1D00_1234_5678u64;
    let weights_bf16: Vec<u16> = (0..elem_count)
        .map(|idx| {
            let h = splitmix64_next(&mut rng);
            if idx == 0 {
                0x8000 // -0.0
            } else if idx == 1 {
                0x0003 // subnormal
            } else {
                bf16_pack(
                    ((h >> 63) & 1) as u16,
                    122 + ((h >> 8) % 5) as u16,
                    (h & 0x7F) as u16,
                )
            }
        })
        .collect();

    let tensors = vec![OutputTensor {
        name: "model.conv1.weight".to_string(),
        dtype: "BF16".to_string(),
        shape: vec![c_out, c_in, k_t],
        data: u16_slice_to_le_bytes(&weights_bf16),
    }];
    write_test_safetensors(&orig_path, &tensors);

    let cfg = QuantizeConfig {
        speculative_mode: SpeculativeMode::SubtractiveSevenOctave,
        ..Default::default()
    };
    let summary = quantize_bf16_safetensors_file(&orig_path, &quant_path, &cfg)
        .expect("quantize_bf16_safetensors_file conv1d");

    assert_eq!(
        summary.conv_lowered_count, 1,
        "3D Conv1d tensor `model.conv1.weight` [32, 16, 3] was NOT lowered via Conv1d (conv_lowered_count={}, fused_moe_slabs={})",
        summary.conv_lowered_count, summary.fused_moe_slabs
    );
    assert_eq!(
        summary.fused_moe_slabs, 0,
        "3D Conv1d tensor `model.conv1.weight` [32, 16, 3] was hijacked as a 3D MoE slab!"
    );

    let quant_loaded = LoadedSafetensors::open(&quant_path).expect("open quantized conv1d");
    let b1_bytes = quant_loaded
        .tensor_bytes("model.conv1.weight.weight_buf1_u32")
        .expect("conv1.weight_buf1_u32 present");
    let hdr1 = Buffer1Header::parse_bytes(b1_bytes).expect("parse conv1 Buffer1Header");
    assert_eq!(
        hdr1.flags & BUF1_FLAG_IS_MOE_3D,
        0,
        "Conv1d Buffer1Header must have BUF1_FLAG_IS_MOE_3D == 0, got flags=0x{:08X}",
        hdr1.flags
    );
    assert_eq!(hdr1.num_experts, 1);
    assert_eq!(hdr1.orig_m, c_out as u32);
    assert_eq!(hdr1.orig_k, (c_in * k_t) as u32);

    let descs: TensorDescriptorMap = serde_json::from_str(
        quant_loaded
            .metadata
            .get("tensor_descriptors_json")
            .expect("tensor_descriptors_json"),
    )
    .expect("parse tensor_descriptors_json");
    assert_eq!(
        descs["model.conv1.weight"].source_layout,
        SourceLayout::Conv1dLowered
    );

    let report = verify_quantized_safetensors(&orig_path, &quant_path)
        .expect("verify_quantized_safetensors conv1d");
    assert!(
        report.outcome_lossless_match,
        "Conv1d lossless round-trip failed: {:?}",
        report.mismatches
    );
}

// ============================================================================
// 2. Slice 1A — Programmatic Co-Permutation Matches Env & Corrupt Offsets Rejected
// ============================================================================
#[test]
fn test_adv_slice1a_programmatic_copermute_matches_env_and_corrupt_offsets_rejected() {
    let _env_lock = ENV_VAR_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let _unset_sub = EnvVarRestoreGuard::unset("BITLOCK_NEXT_GEN_SUBTRACTIVE_SEVEN_OCTAVE");
    let _unset_bn = EnvVarRestoreGuard::unset("BITLOCK_NEXT_GEN_BITNEST_1R");
    let shm_guard = EphemeralShmDirGuard::create_fresh("bitlock_ephemeral_adv_coperm");

    // Part 1: Build MLP + GQA fixture where columns have provably opposite rankings under
    // `(p95, p50)` (default Format 1/2) vs `(p50, p92)` (`SubtractiveSevenOctave`):
    //   For 64 rows: p50 idx = 32, p92 idx = 58, p95 idx = 60.
    //   - Even cols: 59 rows at exp=124 (p50=124, p92=124), 5 rows at exp=136 (p95=136).
    //       `(p95, p50)` key = (136, 124); `(p50, p92)` key = (124, 124).
    //   - Odd cols:  40 rows at exp=127 (p50=127), 24 rows at exp=130 (p92=130, p95=130).
    //       `(p95, p50)` key = (130, 127) < (136, 124) -> odd cols sort BEFORE even cols!
    //       `(p50, p92)` key = (127, 130) > (124, 124) -> even cols sort BEFORE odd cols!
    let hidden = 64usize;
    let inter = 256usize;
    let num_q_heads = 2usize;
    let num_kv_heads = 1usize;
    let head_dim = 256usize; // 4 x 64-col tiles = 2 x 128-col superblocks/head -> sorting genuinely shrinks bytes!
    let q_dim = num_q_heads * head_dim; // 512
    let kv_dim = num_kv_heads * head_dim; // 256
    let mut rng = 0x51CE_1A02_9988_7766u64;

    fn make_ranking_sensitive_matrix(rng: &mut u64, rows: usize, cols: usize) -> Vec<u16> {
        assert_eq!(rows, 64);
        let mut mat = vec![0u16; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let h = splitmix64_next(rng);
                let sign = ((h >> 63) & 1) as u16;
                let mant = (h & 0x7F) as u16;
                let col_bump = ((c / 2) % 3) as u16;
                let exp = if (c & 1) == 0 {
                    if r < 59 {
                        124 + col_bump
                    } else {
                        136 + col_bump
                    }
                } else if r < 40 {
                    127 + col_bump
                } else {
                    130 + col_bump
                };
                mat[r * cols + c] = bf16_pack(sign, exp, mant);
            }
        }
        mat
    }
    fn make_standard_matrix(rng: &mut u64, rows: usize, cols: usize) -> Vec<u16> {
        (0..(rows * cols))
            .map(|_| {
                let h = splitmix64_next(rng);
                bf16_pack(
                    ((h >> 63) & 1) as u16,
                    122 + ((h >> 8) % 6) as u16,
                    (h & 0x7F) as u16,
                )
            })
            .collect()
    }

    let orig_coperm_path = shm_guard.path().join("orig_coperm.safetensors");
    let quant_no_env_path = shm_guard.path().join("quant_no_env.safetensors");
    let quant_with_env_path = shm_guard.path().join("quant_with_env.safetensors");

    let coperm_tensors = vec![
        OutputTensor {
            name: "model.layers.0.mlp.gate_proj.weight".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![inter, hidden],
            data: u16_slice_to_le_bytes(&make_standard_matrix(&mut rng, inter, hidden)),
        },
        OutputTensor {
            name: "model.layers.0.mlp.up_proj.weight".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![inter, hidden],
            data: u16_slice_to_le_bytes(&make_standard_matrix(&mut rng, inter, hidden)),
        },
        OutputTensor {
            name: "model.layers.0.mlp.down_proj.weight".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![hidden, inter],
            data: u16_slice_to_le_bytes(&make_ranking_sensitive_matrix(&mut rng, hidden, inter)),
        },
        OutputTensor {
            name: "model.layers.0.self_attn.q_proj.weight".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![q_dim, hidden],
            data: u16_slice_to_le_bytes(&make_standard_matrix(&mut rng, q_dim, hidden)),
        },
        OutputTensor {
            name: "model.layers.0.self_attn.k_proj.weight".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![kv_dim, hidden],
            data: u16_slice_to_le_bytes(&make_standard_matrix(&mut rng, kv_dim, hidden)),
        },
        OutputTensor {
            name: "model.layers.0.self_attn.v_proj.weight".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![kv_dim, hidden],
            data: u16_slice_to_le_bytes(&make_standard_matrix(&mut rng, kv_dim, hidden)),
        },
        OutputTensor {
            name: "model.layers.0.self_attn.o_proj.weight".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![hidden, q_dim],
            data: u16_slice_to_le_bytes(&make_ranking_sensitive_matrix(&mut rng, hidden, q_dim)),
        },
    ];
    write_test_safetensors(&orig_coperm_path, &coperm_tensors);

    let cfg = QuantizeConfig {
        speculative_mode: SpeculativeMode::SubtractiveSevenOctave,
        enable_paired_copermute: true,
        enable_column_shift: true,
        enable_moe_3d_fusion: true,
        arch_hints: ModelArchHints {
            tie_word_embeddings: false,
            num_attention_heads: Some(num_q_heads),
            num_key_value_heads: Some(num_kv_heads),
            head_dim: Some(head_dim),
        },
        roofline: Default::default(),
    };

    // Run A: programmatic `SpeculativeMode::SubtractiveSevenOctave` with env var UNSET.
    assert!(std::env::var("BITLOCK_NEXT_GEN_SUBTRACTIVE_SEVEN_OCTAVE").is_err());
    quantize_bf16_safetensors_file(&orig_coperm_path, &quant_no_env_path, &cfg)
        .expect("quantize programmatic without env");

    // Run B: with `BITLOCK_NEXT_GEN_SUBTRACTIVE_SEVEN_OCTAVE=1` set in std::env.
    std::env::set_var("BITLOCK_NEXT_GEN_SUBTRACTIVE_SEVEN_OCTAVE", "1");
    quantize_bf16_safetensors_file(&orig_coperm_path, &quant_with_env_path, &cfg)
        .expect("quantize with env=1");
    std::env::remove_var("BITLOCK_NEXT_GEN_SUBTRACTIVE_SEVEN_OCTAVE");

    let q_no_env = LoadedSafetensors::open(&quant_no_env_path).expect("open quant_no_env");
    let q_with_env = LoadedSafetensors::open(&quant_with_env_path).expect("open quant_with_env");

    for inv_key in [
        "model.layers.0.mlp.down_proj.weight.verify_inv_perm_u16",
        "model.layers.0.mlp.gate_proj.weight.verify_inv_perm_u16",
        "model.layers.0.mlp.up_proj.weight.verify_inv_perm_u16",
        "model.layers.0.self_attn.v_proj.weight.verify_inv_perm_u16",
        "model.layers.0.self_attn.o_proj.weight.verify_inv_perm_u16",
    ] {
        let perm_no_env =
            le_bytes_to_u16_vec(q_no_env.tensor_bytes(inv_key).expect("inv_perm no_env"))
                .expect("u16 inv_perm no_env");
        let perm_with_env =
            le_bytes_to_u16_vec(q_with_env.tensor_bytes(inv_key).expect("inv_perm with_env"))
                .expect("u16 inv_perm with_env");
        assert_eq!(
            perm_no_env, perm_with_env,
            "Programmatic SpeculativeMode::SubtractiveSevenOctave `{inv_key}` differed from BITLOCK_NEXT_GEN_SUBTRACTIVE_SEVEN_OCTAVE=1!"
        );
    }
    let bytes_no_env = std::fs::read(&quant_no_env_path).expect("read quant_no_env");
    let bytes_with_env = std::fs::read(&quant_with_env_path).expect("read quant_with_env");
    assert_eq!(
        bytes_no_env, bytes_with_env,
        "Programmatic SpeculativeMode::SubtractiveSevenOctave output differed from BITLOCK_NEXT_GEN_SUBTRACTIVE_SEVEN_OCTAVE=1 output!"
    );

    // Part 2: Mutate quantized Buffer1 offsets (`superblock_mode_dir_word_off` and
    // `nonfinite_table_word_off`) to be out-of-bounds, overlapping tile data, or truncated,
    // and assert `verify_quantized_safetensors` rejects cleanly (`Err(...)` or `!outcome_lossless_match`)
    // without panicking!
    let mut corrupt_weights = vec![0u16; 128 * 512]; // 8 x 4 = 32 superblocks -> 2 mode-dir u32 words!
    for (idx, slot) in corrupt_weights.iter_mut().enumerate() {
        let h = splitmix64_next(&mut rng);
        let exp = if (idx & 1) == 0 { 130u16 } else { 110u16 }; // Bimodal -> Mode 1!
        *slot = bf16_pack(((h >> 63) & 1) as u16, exp, (h & 0x7F) as u16);
    }
    corrupt_weights[0] = 0x7F80; // +Inf -> nonfinite_exception_table!
    corrupt_weights[19] = 0xFF80; // -Inf
    corrupt_weights[77] = 0x7FC0; // qNaN

    let orig_corrupt_base = shm_guard.path().join("orig_corrupt_base.safetensors");
    let quant_corrupt_base = shm_guard.path().join("quant_corrupt_base.safetensors");
    write_test_safetensors(
        &orig_corrupt_base,
        &[OutputTensor {
            name: "test.bimodal_nonfinite.weight".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![128, 512],
            data: u16_slice_to_le_bytes(&corrupt_weights),
        }],
    );
    quantize_bf16_safetensors_file(&orig_corrupt_base, &quant_corrupt_base, &cfg)
        .expect("quantize bimodal_nonfinite");
    let base_report = verify_quantized_safetensors(&orig_corrupt_base, &quant_corrupt_base)
        .expect("baseline verify bimodal_nonfinite");
    assert!(base_report.outcome_lossless_match);

    let quant_base_loaded =
        LoadedSafetensors::open(&quant_corrupt_base).expect("open quant_corrupt_base");
    let base_b1_u32 = le_bytes_to_u32_vec(
        quant_base_loaded
            .tensor_bytes("test.bimodal_nonfinite.weight.weight_buf1_u32")
            .expect("b1"),
    )
    .expect("b1 u32");
    assert!(
        base_b1_u32.len() >= 16,
        "Buffer 1 must contain at least 16 header words"
    );
    let base_flags = base_b1_u32[2];
    let tile_off_word_off = base_b1_u32[6] as usize;
    let tiles_data_word_off = base_b1_u32[7] as usize;
    let total_tiles = base_b1_u32[14] as usize;
    assert_ne!(base_flags & BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS, 0);
    assert_ne!(base_flags & BUF1_FLAG_HAS_NONFINITE, 0);
    assert_ne!(base_flags & BUF1_FLAG_HAS_NON_PRIMARY_MODES, 0);
    let total_b1_words_usize = base_b1_u32.len();
    let total_b1_words = total_b1_words_usize as u32;
    let tile_end_word_off =
        tiles_data_word_off + (base_b1_u32[tile_off_word_off + total_tiles] as usize);
    let after_tiles1 = tile_end_word_off + 2;

    let post_tile_hdr_slots: Vec<usize> = (8..16)
        .filter(|&idx| {
            idx != 10
                && idx != 14
                && (after_tiles1..total_b1_words_usize).contains(&(base_b1_u32[idx] as usize))
        })
        .collect();
    let mode_dir_hdr_idx = post_tile_hdr_slots
        .iter()
        .copied()
        .find(|&idx| base_b1_u32[base_b1_u32[idx] as usize] == 0x5555_5555)
        .expect("locate superblock_mode_dir_word_off slot in Buffer 1 header words[8..16]");
    let nf_hdr_idx = post_tile_hdr_slots
        .iter()
        .copied()
        .find(|&idx| idx != mode_dir_hdr_idx)
        .expect("locate nonfinite_table_word_off slot in Buffer 1 header words[8..16]");

    let write_mutated_b1_shard = |tag: &str, mutated_b1: Vec<u32>| -> PathBuf {
        let mut out_tensors = Vec::new();
        for (tname, tmeta) in &quant_base_loaded.tensors {
            let data = if tname == "test.bimodal_nonfinite.weight.weight_buf1_u32" {
                u32_slice_to_le_bytes(&mutated_b1)
            } else {
                quant_base_loaded
                    .tensor_bytes(tname)
                    .expect("tensor bytes")
                    .to_vec()
            };
            let shape = if tname == "test.bimodal_nonfinite.weight.weight_buf1_u32" {
                vec![mutated_b1.len()]
            } else {
                tmeta.shape.clone()
            };
            out_tensors.push(OutputTensor {
                name: tname.clone(),
                dtype: tmeta.dtype.clone(),
                shape,
                data,
            });
        }
        let mutated_path = shm_guard.path().join(format!("mutated_{tag}.safetensors"));
        write_aligned_safetensors(&mutated_path, &quant_base_loaded.metadata, &out_tensors)
            .expect("write mutated shard");
        mutated_path
    };

    let tiles_data_off_u32 = tiles_data_word_off as u32;
    let tile_end_off_u32 = tile_end_word_off as u32;
    let mutations: Vec<(&str, Box<dyn Fn(&mut Vec<u32>)>)> = vec![
        (
            "mode_dir_oob",
            Box::new(move |words| {
                words[mode_dir_hdr_idx] = total_b1_words + 8;
            }),
        ),
        (
            "mode_dir_truncated_1word_for_32sb",
            Box::new(move |words| {
                words[mode_dir_hdr_idx] = total_b1_words.saturating_sub(1);
            }),
        ),
        (
            "mode_dir_overlaps_tiles_data",
            Box::new(move |words| {
                words[mode_dir_hdr_idx] = tiles_data_off_u32;
            }),
        ),
        (
            "nonfinite_oob",
            Box::new(move |words| {
                words[nf_hdr_idx] = total_b1_words + 8;
            }),
        ),
        (
            "nonfinite_truncated_entries",
            Box::new(move |words| {
                words[nf_hdr_idx] = total_b1_words.saturating_sub(2);
            }),
        ),
        (
            "nonfinite_overlaps_tiles_data_zero_sentinel",
            Box::new(move |words| {
                words[nf_hdr_idx] = tile_end_off_u32;
            }),
        ),
    ];

    for (tag, mutate_fn) in mutations {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut mutated_words = base_b1_u32.clone();
            mutate_fn(&mut mutated_words);
            let mutated_path = write_mutated_b1_shard(tag, mutated_words);
            verify_quantized_safetensors(&orig_corrupt_base, &mutated_path)
        }));
        match caught {
            Err(_) => {
                panic!(
                    "verify_quantized_safetensors PANICKED instead of returning Err/mismatch on corrupt Buffer1 `{tag}`!"
                );
            }
            Ok(Ok(rep)) => {
                assert!(
                    !rep.outcome_lossless_match,
                    "verify_quantized_safetensors accepted corrupt Buffer1 `{tag}` as lossless match!"
                );
            }
            Ok(Err(_)) => {}
        }
    }
}

// ============================================================================
// 3. Slice 1B — Invalid Sub-8 Subgroup / Corrupt Capability Profile Returns Err
// ============================================================================
#[test]
fn test_adv_slice1b_unsupported_coopmat_capability_returns_err() {
    let mut ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
    let rows = 32usize;
    let cols = 128usize;
    let weights_bf16: Vec<u16> = (0..(rows * cols))
        .map(|idx| bf16_pack((idx & 1) as u16, 125, (idx & 0x7F) as u16))
        .collect();
    let (weight, _) =
        upload_subtractive_2d_weight(&ctx, "adv.slice1b_invalid_caps", &weights_bf16, rows, cols, &[]);
    let x_dev = ctx
        .alloc_and_upload_device(bytemuck::cast_slice(&vec![0x3F80u16; 8 * cols]))
        .expect("upload x");
    let out_dev = ctx
        .allocator
        .alloc_device_buffer(8 * rows * 2)
        .expect("alloc out");
    let mut scratch =
        MatrixDispatchScratch::allocate(&ctx, 8, cols as u32, rows as u32).expect("alloc scratch");

    // Mutate `base_spec` to an invalid sub-8 subgroup profile (`subgroup_size = 4 < 8`, outside
    // Vulkan 1.3 BitLock `SG in {8, 16, 32, 64}` support, with CoopMat/IntDot stripped) and verify
    // both Verify and Draft reject cleanly with `Err(...)` instead of silently falling through to
    // legacy Format 1/2 shaders.
    {
        let ctx_mut = Arc::get_mut(&mut ctx).expect("unique NextGenVulkanContext Arc");
        ctx_mut.base_spec.subgroup_size = 4;
        ctx_mut.base_spec.storage_flags &=
            !(NEXTGEN_STORAGE_FLAG_COOP_MAT | NEXTGEN_STORAGE_FLAG_INT_DOT);
    }

    for &(n_tokens, is_draft) in &[(1u32, false), (8u32, false), (1u32, true)] {
        scratch.clear_stage_a_cache();
        let mut rec = ctx.begin_recording(true).expect("begin_recording");
        let res = record_linear_bf16(
            &ctx,
            &mut rec,
            &mut scratch,
            &weight,
            BufferBinding::whole(&x_dev),
            None,
            BufferBinding::whole(&out_dev),
            n_tokens,
            is_draft,
            NextGenDtype::Bf16,
        );
        assert!(
            res.is_err(),
            "FormatId::Bf16SubtractiveSevenOctave (N={n_tokens}, is_draft={is_draft}) with invalid subgroup_size=4 must return Err(...), but silently returned Ok(())!"
        );
    }
}

// ============================================================================
// 4. Slice 2 — Pass 1A Zero-Sum Poisoned Sticky & Multimode / FP32 Torture
// ============================================================================
#[test]
fn test_adv_slice2_pass1a_zero_sum_poisoned_sticky_and_multimode_fp32_torture() {
    let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");

    // Part 1 (`sticky_i64_from_s64_lt48(0)` bug):
    // Dense Mode-0 (> 60% non-zero columns so `PrimaryDense` is active in `Pass 1A`, NOT `Mode 3`!):
    // - Rows 0..16: cols 0..80 = +1.0 (0x3F80), cols 80..128 = 0.0 (`row_anchor_u8 = 127 != 255`).
    // - Rows 16..32: cols 0..80 = +2^60 (0x5D80, `row_anchor_u8 = 187 != 255`), PLUS Pass 1B deep
    //   outlier at col 80: w[r, 80] = ±2^-20 (0x3580, > 61 octaves below Pass 1A anchor so poisoned
    //   `(mag=0, exp2=+27, NONZERO)` shifts Pass 1B into sticky dust!).
    let p1_rows = 32usize;
    let p1_cols = 128usize;
    let mut p1_weights = vec![0u16; p1_rows * p1_cols];
    for r in 0..p1_rows {
        let primary_val: u16 = if r < 16 { 0x3F80 } else { 0x5D80 };
        for c in 0..80 {
            p1_weights[r * p1_cols + c] = primary_val;
        }
        if r >= 16 {
            let sign = if (r & 1) != 0 { 0x8000u16 } else { 0u16 };
            p1_weights[r * p1_cols + 80] = sign | 0x3580 | ((r as u16) & 0x1F); // ~±2^-20 in Pass 1B!
        }
    }
    let (p1_weight, _) = upload_subtractive_2d_weight(
        &ctx,
        "adv.slice2_zero_sum_sticky",
        &p1_weights,
        p1_rows,
        p1_cols,
        &[],
    );
    assert!(!p1_weight.buf1_header.as_ref().unwrap().has_non_primary_modes());
    assert!(p1_weight.buf1_header.as_ref().unwrap().has_deep_bands());

    // Test across N = 1, N = 5 (inactive slots 5..7 in N=8 Dual-Window), N = 8,
    // N = 11 (inactive slots 11..15 in N=16), and N = 16!
    for &n_tokens in &[1usize, 5, 8, 11, 16] {
        let mut x_act = vec![0u16; n_tokens * p1_cols];
        for tok in 0..n_tokens {
            match tok % 4 {
                0 => {
                    // (d) Pass 1A exact orthogonal cancellation (40 * +1.0 + 40 * -1.0 == 0) + active Pass 1B outlier!
                    for c in 0..40 {
                        x_act[tok * p1_cols + c] = 0x3F80; // +1.0
                    }
                    for c in 40..80 {
                        x_act[tok * p1_cols + c] = 0xBF80; // -1.0
                    }
                    x_act[tok * p1_cols + 80] = 0x3F80; // +1.0 -> exact result MUST be w[r, 80] (~2^-20), NOT poisoned sticky dust!
                }
                1 => {
                    // (a) All-zero activation token!
                }
                2 => {
                    // (b) Exact orthogonal w · x == 0 across all 80 active primary columns!
                    for c in 0..40 {
                        x_act[tok * p1_cols + c] = 0x3F80;
                    }
                    for c in 40..80 {
                        x_act[tok * p1_cols + c] = 0xBF80;
                    }
                }
                _ => {
                    // Non-canceling control token in the same CoopMat tile.
                    for c in 0..80 {
                        x_act[tok * p1_cols + c] = 0x3F80;
                    }
                    x_act[tok * p1_cols + 80] = 0x3F80;
                }
            }
        }
        let got_bf16 =
            run_gpu_linear_bf16_out(&ctx, &p1_weight, p1_rows, p1_cols, &x_act, n_tokens, false)
                .expect("run Part 1 BF16");
        for tok in 0..n_tokens {
            let x_row = &x_act[tok * p1_cols..(tok + 1) * p1_cols];
            for r in 0..p1_rows {
                let w_row = &p1_weights[r * p1_cols..(r + 1) * p1_cols];
                let expected = exact_bf16_dot_rne(x_row, w_row, None);
                let got = got_bf16[tok * p1_rows + r];
                assert_eq!(
                    got, expected,
                    "Slice 2 Part 1 zero-sum poisoned sticky mismatch at N={n_tokens} tok={tok} row={r}: gpu=0x{got:04X}, expected=0x{expected:04X}"
                );
            }
        }
    }

    // Part 2: Multimode (Mode 1 DualDense, Mode 2 QuadDense, Mode 3 SparseOnly + AllZero),
    // modal `band_k == 0` (`e = 250` upper spike + zero sibling rows), `col_shift = +8` (`Band 39`
    // reaching `e = 254` down to `0x0001`), `N = 17` & `N = 33`, and `NextGenDtype::Fp32`!
    let mut rng = 0x51CE_2B02_CAFE_BEEFu64;
    let mm_rows = 64usize;
    let mm_cols = 256usize;

    // 2a. Mode 1 (DualDense): 50/50 20-octave bimodal.
    let mut mode1_w = vec![0u16; mm_rows * mm_cols];
    for (idx, slot) in mode1_w.iter_mut().enumerate() {
        let h = splitmix64_next(&mut rng);
        let exp = if (idx & 1) == 0 {
            132 + ((h >> 8) % 3) as u16
        } else {
            110 + ((h >> 8) % 3) as u16
        };
        *slot = bf16_pack(((h >> 63) & 1) as u16, exp, (h & 0x7F) as u16);
    }

    // 2b. Mode 2 (QuadDense): 4-band 25-octave heavy-tail (`134, 126, 118, 110`, <= 27-octave span so `use_modal_primary_anchor == false`).
    let mut mode2_w = vec![0u16; mm_rows * mm_cols];
    for (idx, slot) in mode2_w.iter_mut().enumerate() {
        let h = splitmix64_next(&mut rng);
        let band = (idx % 4) as u16;
        let exp = 134 - band * 8 - ((h >> 8) % 2) as u16;
        *slot = bf16_pack(((h >> 63) & 1) as u16, exp, 0x01 | ((h & 0x7E) as u16));
    }

    // 2c. Mode 3 (SparseOnly + AllZero superblocks).
    let mut mode3_w = vec![0u16; mm_rows * mm_cols];
    mode3_w[0] = 0x7F7F;
    mode3_w[17] = 0x8001;
    mode3_w[129] = 0x8000; // -0.0 inside Mode 3
    mode3_w[33 * mm_cols + 140] = 0x3F80;
    // Row tile 1 (rows 16..32) is 100% AllZero!

    // 2d. Modal `band_k == 0` (`e = 250` upper spike + bulk `e = 124` + zero sibling rows 1, 7, 15)
    //     AND `col_shift = +8` (`Band 39` reaching `e = 254` at col 0 shift=0 down to `0x0001` at col 1 shift=+8!).
    let mut modal_band39_w = vec![0u16; mm_rows * mm_cols];
    let mut modal_shifts = vec![0i8; mm_cols];
    modal_shifts[1] = 8;
    modal_shifts[3] = -2;
    for r in 0..mm_rows {
        if matches!(r % 16, 1 | 7 | 15) {
            // Zero sibling rows inside the same [16 x 128] superblock!
            continue;
        }
        if r < 16 {
            // Row tile 0: Band 39 extreme 268-octave span (`e = 254` at col 0, `0x0001` at col 1 with shift = +8)!
            modal_band39_w[r * mm_cols] = 0x7F7F; // e = 254
            modal_band39_w[r * mm_cols + 1] = 0x0001; // smallest subnormal + col_shift=+8 -> Band 39!
            for c in 2..mm_cols {
                let h = splitmix64_next(&mut rng);
                modal_band39_w[r * mm_cols + c] = bf16_pack(
                    ((h >> 63) & 1) as u16,
                    250 - ((h >> 8) % 4) as u16,
                    (h & 0x7F) as u16,
                );
            }
        } else {
            // Row tiles 1..4: 1 isolated `e = 250` spike at col 0 + dense `e = 123..126` bulk (< 80% in 28 octaves of 250 -> triggers Modal Band-1 + `deep_band_index == 0` for the e=250 spike!).
            modal_band39_w[r * mm_cols] = 0x7D00; // e = 250 upper spike!
            for c in 1..mm_cols {
                let h = splitmix64_next(&mut rng);
                modal_band39_w[r * mm_cols + c] = bf16_pack(
                    ((h >> 63) & 1) as u16,
                    123 + ((h >> 8) % 4) as u16,
                    (h & 0x7F) as u16,
                );
            }
        }
    }

    let cases: [(&str, &[u16], &[i8], bool); 4] = [
        ("mode1_dualdense", &mode1_w, &[], true),
        ("mode2_quaddense", &mode2_w, &[], true),
        ("mode3_sparse_and_allzero", &mode3_w, &[], true),
        ("modal_band0_and_band39_shift8", &modal_band39_w, &modal_shifts, false),
    ];

    for (tag, w_mat, shifts, expect_multimode) in cases {
        let (loaded_w, _) =
            upload_subtractive_2d_weight(&ctx, tag, w_mat, mm_rows, mm_cols, shifts);
        if expect_multimode {
            assert!(
                loaded_w.buf1_header.as_ref().unwrap().has_non_primary_modes(),
                "{tag} expected BUF1_FLAG_HAS_NON_PRIMARY_MODES"
            );
        }
        for &n_tokens in &[1usize, 17, 33] {
            let mut x_act = vec![0u16; n_tokens * mm_cols];
            for tok in 0..n_tokens {
                for c in 0..mm_cols {
                    let h = splitmix64_next(&mut rng);
                    // On tok 0 of modal_band0_and_band39_shift8, set col 0 = 0.0 and col 1 = 2^120 (0x7B80)
                    // so the Band-39 `0x0001` subnormal weight directly determines the output!
                    x_act[tok * mm_cols + c] =
                        if tag == "modal_band0_and_band39_shift8" && tok == 0 {
                            if c == 1 {
                                0x7B80 // 2^120 * 2^-133 = 2^-13 (unmasked Band 39 weight!)
                            } else {
                                0x0000
                            }
                        } else if tag == "modal_band0_and_band39_shift8" && tok == 1 {
                            if c == 0 {
                                0x0580 // 2^-116 * 2^123 = 2^7 (unmasked modal band_k==0 e=250 spike!)
                            } else {
                                0x0000
                            }
                        } else {
                            bf16_pack(
                                ((h >> 63) & 1) as u16,
                                124 + ((h >> 8) % 5) as u16,
                                (h & 0x7F) as u16,
                            )
                        };
                }
            }

            let got_bf16 =
                run_gpu_linear_bf16_out(&ctx, &loaded_w, mm_rows, mm_cols, &x_act, n_tokens, false)
                    .expect("run Part 2 BF16");
            let got_fp32 =
                run_gpu_linear_fp32_out(&ctx, &loaded_w, mm_rows, mm_cols, &x_act, n_tokens)
                    .expect("run Part 2 FP32");

            for tok in 0..n_tokens {
                let x_row = &x_act[tok * mm_cols..(tok + 1) * mm_cols];
                for r in 0..mm_rows {
                    let w_row = &w_mat[r * mm_cols..(r + 1) * mm_cols];
                    let exp_bf16 = exact_bf16_dot_rne(x_row, w_row, None);
                    let got_b = got_bf16[tok * mm_rows + r];
                    assert_eq!(
                        got_b, exp_bf16,
                        "Slice 2 Part 2 BF16 mismatch [{tag}] N={n_tokens} tok={tok} row={r}: gpu=0x{got_b:04X}, expected=0x{exp_bf16:04X}"
                    );

                    let exp_fp32 = exact_bf16_dot_fp32_rne(w_row, x_row);
                    let got_f = got_fp32[tok * mm_rows + r];
                    assert_eq!(
                        got_f, exp_fp32,
                        "Slice 2 Part 2 FP32 mismatch [{tag}] N={n_tokens} tok={tok} row={r}: gpu=0x{got_f:08X}, expected=0x{exp_fp32:08X}"
                    );
                }
            }
        }
    }
}

// ============================================================================
// 5. Slice 3 — Draft N=1 Ragged Shapes & Empty Half-Tile Underflow Exactness
// ============================================================================
#[test]
fn test_adv_slice3_draft_n1_ragged_and_empty_halftile_exact() {
    let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
    let mut rng = 0x51CE_3003_ABCD_EF01u64;

    // Part 1: Ragged `19x73`, `7x31`, and `145x4098` (`BUF1_FLAG_RAGGED_ZERO_PAD`) Draft N=1!
    for &(rows, cols, boundary_rows_start, boundary_cols_start) in &[
        (19usize, 73usize, 16usize, 64usize),
        (7usize, 31usize, 0usize, 0usize),
        (145usize, 4098usize, 144usize, 4096usize),
    ] {
        let weights_bf16: Vec<u16> = (0..(rows * cols))
            .map(|_| {
                let h = splitmix64_next(&mut rng);
                bf16_pack(
                    ((h >> 63) & 1) as u16,
                    124 + ((h >> 8) % 4) as u16,
                    0x20 | ((h & 0x5F) as u16),
                )
            })
            .collect();
        let (weight, buf1_u32) = upload_subtractive_2d_weight(
            &ctx,
            &format!("adv.slice3_ragged_{rows}x{cols}"),
            &weights_bf16,
            rows,
            cols,
            &[],
        );
        assert_ne!(
            weight.buf1_header.as_ref().unwrap().flags & BUF1_FLAG_RAGGED_ZERO_PAD,
            0
        );
        let draft_weights_bf16 = decode_buffer1_draft_weights_bf16(&buf1_u32, &[]);

        // 1a. Boundary-columns-only activation (`+1.0` on `boundary_cols_start..cols`, `0.0` elsewhere):
        //     Stage-A represents `+1.0` (`0x3F80`) with 0 rounding error in `B0_HI`, and only ONE
        //     `64`-col block is active, so GPU Draft MUST match `exact_bf16_dot_rne(&x_bcol, &w_draft_row)`
        //     bit-for-bit (`0` diffs) and be non-zero on boundary rows (`L248` `continue;` outputs `0x0000`!).
        let mut x_boundary_cols = vec![0u16; cols];
        for (offset, slot) in x_boundary_cols[boundary_cols_start..cols].iter_mut().enumerate() {
            // Positive +1.0 (0x3F80) or +1.5 (0x3FC0) matching row_0's sign so sum cannot cancel to 0.
            let w0_sign = weights_bf16[boundary_cols_start + offset] & 0x8000;
            *slot = w0_sign | 0x3F80;
        }
        let got_bcol_draft =
            run_gpu_linear_bf16_out(&ctx, &weight, rows, cols, &x_boundary_cols, 1, true)
                .expect("run ragged boundary-col draft");
        let mut nonzero_boundary_rows = 0usize;
        for r in 0..rows {
            let expected_draft = exact_bf16_dot_rne(
                &x_boundary_cols,
                &draft_weights_bf16[r * cols..(r + 1) * cols],
                None,
            );
            if r >= boundary_rows_start && (expected_draft & 0x7FFF) != 0 {
                nonzero_boundary_rows += 1;
            }
            assert_eq!(
                got_bcol_draft[r], expected_draft,
                "Slice 3 ragged {rows}x{cols} boundary-col Draft N=1 mismatch at row={r}: gpu=0x{:04X}, expected_draft=0x{expected_draft:04X}",
                got_bcol_draft[r]
            );
        }
        assert!(
            nonzero_boundary_rows > 0,
            "expected non-zero boundary rows on {rows}x{cols}"
        );

        // 1b. Full dense activations across all columns `0..cols`: verify boundary rows `boundary_rows_start..rows`
        //     are non-zero and high-SQNR (>= 100x / 20 dB vs exact BF16 dot).
        let x_full: Vec<u16> = (0..cols)
            .map(|c| {
                let h = splitmix64_next(&mut rng);
                let sign = weights_bf16[boundary_rows_start * cols + c] & 0x8000;
                sign | (((125 + ((h >> 8) % 3)) as u16) << 7) | (((h & 0x3F) << 1) as u16)
            })
            .collect();
        let got_full_draft =
            run_gpu_linear_bf16_out(&ctx, &weight, rows, cols, &x_full, 1, true)
                .expect("run ragged full draft");
        let exact_full: Vec<u16> = (0..rows)
            .map(|r| exact_bf16_dot_rne(&x_full, &weights_bf16[r * cols..(r + 1) * cols], None))
            .collect();
        for r in boundary_rows_start..rows {
            assert_ne!(
                got_full_draft[r] & 0x7FFF,
                0,
                "Slice 3 ragged {rows}x{cols} Draft N=1 boundary row {r} produced 0.0 (expected ~0x{:04X})!",
                exact_full[r]
            );
        }
        let (b_sig, b_err) = pure_integer_bf16_signal_and_noise_energy(
            &exact_full[boundary_rows_start..rows],
            &got_full_draft[boundary_rows_start..rows],
        );
        assert!(
            b_sig > 0 && b_sig >= b_err.saturating_mul(100),
            "Slice 3 ragged {rows}x{cols} boundary-row Draft SQNR < 100x (20 dB): sig={b_sig}, err={b_err}"
        );

        // 1c. Verify `N = 1, 8, 16, 33` (`is_mode_a_draft = false`) on `19x73` & `7x31` match `exact_bf16_dot_rne` with `0` bit diffs!
        if rows <= 32 {
            for &n_verify in &[1usize, 8, 16, 33] {
                let x_ver: Vec<u16> = (0..(n_verify * cols))
                    .map(|_| {
                        let h = splitmix64_next(&mut rng);
                        bf16_pack(
                            ((h >> 63) & 1) as u16,
                            123 + ((h >> 8) % 6) as u16,
                            (h & 0x7F) as u16,
                        )
                    })
                    .collect();
                let got_ver =
                    run_gpu_linear_bf16_out(&ctx, &weight, rows, cols, &x_ver, n_verify, false)
                        .expect("run ragged verify");
                for tok in 0..n_verify {
                    let x_row = &x_ver[tok * cols..(tok + 1) * cols];
                    for r in 0..rows {
                        let expected =
                            exact_bf16_dot_rne(x_row, &weights_bf16[r * cols..(r + 1) * cols], None);
                        let got = got_ver[tok * rows + r];
                        assert_eq!(
                            got, expected,
                            "Slice 3 ragged {rows}x{cols} Verify N={n_verify} tok={tok} row={r} mismatch: gpu=0x{got:04X}, expected=0x{expected:04X}"
                        );
                    }
                }
            }
        }
    }

    // Part 2: Aligned `96x256` Mode-0 matrix (`!has_non_primary_mode && !has_ragged_zero_pad`,
    // `24` tiles total so a single empty `16x64` tile saves `< 5%` tensor-wide under `C4-2` and stays
    // `100%` `Mode 0 PrimaryDense`) where the second `64`-col tile (`cols 64..128` of row-tile 0)
    // is `100%` zeros (`tile_off_now == tile_off_next`, catching `esc_words = 0xFFFFFF60u` underflow!).
    let aligned_rows = 96usize;
    let aligned_cols = 256usize;
    let mut aligned_w = vec![0u16; aligned_rows * aligned_cols];
    for r in 0..aligned_rows {
        for c in 0..aligned_cols {
            if r < 16 && (64..128).contains(&c) {
                aligned_w[r * aligned_cols + c] = 0x0000;
            } else {
                // High-quotient Mode-0 values (`delta = 0`, `mant = 0x7F` -> `rounded_quotient = 32`, escapes active!).
                aligned_w[r * aligned_cols + c] = bf16_pack(((r + c) & 1) as u16, 127, 0x7F);
            }
        }
    }
    let (mut aligned_weight, mut aligned_b1_u32) = upload_subtractive_2d_weight(
        &ctx,
        "adv.slice3_empty_halftile_96x256",
        &aligned_w,
        aligned_rows,
        aligned_cols,
        &[],
    );
    let hdr_aligned = aligned_weight.buf1_header.unwrap();
    assert!(!hdr_aligned.has_non_primary_modes());
    assert_eq!(hdr_aligned.flags & BUF1_FLAG_RAGGED_ZERO_PAD, 0);

    // Ensure `tile_off[1] == tile_off[2]` (`tile_off_now == tile_off_next` for the 100%-zero second 64-col tile
    // of row-tile 0) whether or not the encoder already elided the 160 zero words!
    let toff_base = hdr_aligned.tile_off_word_off as usize;
    let tdata_base = hdr_aligned.tiles_data_word_off as usize;
    let t1_start = aligned_b1_u32[toff_base + 1] as usize;
    let t1_end = aligned_b1_u32[toff_base + 2] as usize;
    if t1_end > t1_start {
        let drop_words = t1_end - t1_start;
        assert!(
            aligned_b1_u32[tdata_base + t1_start..tdata_base + t1_end]
                .iter()
                .all(|&w| w == 0),
            "100%-zero second 64-col half-tile must contain only zero words"
        );
        aligned_b1_u32.drain(tdata_base + t1_start..tdata_base + t1_end);
        for slot in &mut aligned_b1_u32[toff_base + 2..=toff_base + (hdr_aligned.total_tiles as usize)] {
            *slot -= drop_words as u32;
        }
        let b1_bytes: &[u8] = bytemuck::cast_slice(&aligned_b1_u32);
        aligned_weight.buf1_header = Some(Buffer1Header::parse_bytes(b1_bytes).unwrap());
        aligned_weight.weight_buf1 =
            Arc::new(ctx.alloc_and_upload_device(b1_bytes).expect("upload elided b1"));
    }
    assert_eq!(
        aligned_b1_u32[toff_base + 1],
        aligned_b1_u32[toff_base + 2],
        "tile_off_now must equal tile_off_next on empty second 64-col half-tile"
    );

    let draft_aligned_w = decode_buffer1_draft_weights_bf16(&aligned_b1_u32, &[]);
    // Activate ONLY cols 64..128 (`+1.0` / `-1.0`): rows 0..16 MUST output exact `0x0000` (not row-tile 1 garbage!).
    let mut x_second_half = vec![0u16; aligned_cols];
    for c in 64..128 {
        x_second_half[c] = if (c & 1) == 0 { 0x3F80 } else { 0xBF80 };
    }
    let got_empty_half = run_gpu_linear_bf16_out(
        &ctx,
        &aligned_weight,
        aligned_rows,
        aligned_cols,
        &x_second_half,
        1,
        true,
    )
    .expect("run empty half-tile draft");
    for r in 0..aligned_rows {
        let expected = exact_bf16_dot_rne(
            &x_second_half,
            &draft_aligned_w[r * aligned_cols..(r + 1) * aligned_cols],
            None,
        );
        assert_eq!(
            got_empty_half[r], expected,
            "Slice 3 empty 64-col half-tile (`tile_off_now == tile_off_next`) Draft N=1 corrupted row={r}: gpu=0x{:04X}, expected=0x{expected:04X}",
            got_empty_half[r]
        );
    }
}

// ============================================================================
// 6. Slice 4 — Deep 260-Octave Activations (All 254 Subnormals) & Large-M N=16 Partials
// ============================================================================
#[test]
fn test_adv_slice4_deep_260_octave_activations_and_large_m_n16_partials() {
    let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");

    // Part 1: Plant `pair = 2` (`2^-30 = 0x3080`), `pair = 5` (`2^-75 = 0x1A00`), and ALL `254`
    // `BF16` subnormals (`0x0001..=0x007F` and `0x8001..=0x807F`) inside `64`-col blocks whose
    // `col 0` peak is `1.0` (`0x3F80`), `2^120` (`0x7B80`), or `2^127` (`0x7F00` -> full 260 octaves!),
    // with `w[r, peak_col] = 0.0` and `w[r, deep_col] = 1.0 (0x3F80)` so `w · x == x[deep_col]`
    // with `0` masking behind `1.0` ULP!
    let mut deep_test_values: Vec<(u16, u16)> = Vec::with_capacity(264);
    deep_test_values.push((0x3F80, 0x3080)); // peak 1.0, pair = 2 (2^-30)
    deep_test_values.push((0x3F80, 0x1A00)); // peak 1.0, pair = 5 (2^-75)
    deep_test_values.push((0x7B80, 0x4E80)); // peak 2^120, pair = 6 (90 octaves below 2^120 = 2^30)
    deep_test_values.push((0x7B80, 0x6C80)); // peak 2^120, pair = 2 (30 octaves below 2^120 = 2^90)
    deep_test_values.push((0x7B80, 0x5600)); // peak 2^120, pair = 5 (75 octaves below 2^120 = 2^45)
    deep_test_values.push((0x7F00, 0x0001)); // peak 2^127, 0x0001 (2^-133) -> FULL 260-OCTAVE SPAN!
    deep_test_values.push((0x7F7F, 0x8001)); // peak max finite BF16, -2^-133 -> FULL 260-OCTAVE SPAN!
    for mant in 1u16..=0x007Fu16 {
        let peak = if (mant & 1) == 0 { 0x3F80 } else { 0x7B80 };
        deep_test_values.push((peak, mant)); // all 127 positive subnormals
        deep_test_values.push((peak, 0x8000 | mant)); // all 127 negative subnormals
    }
    assert_eq!(deep_test_values.len(), 261);

    // Pack 60 deep test values per 64-col block (col 0 = block peak, cols 1..=60 = deep values)
    // -> 5 blocks of 64 cols = 320 cols; 261 rows (rounded up to 272 rows).
    // Note: Group blocks by identical `peak`! Put `0x3F80`-peak items in blocks 0..2, `0x7B80`-peak
    // items in blocks 3..5, and `0x7F7F`-peak items in block 6 (`7 * 64 = 448` cols).
    let mut by_peak: BTreeMap<u16, Vec<u16>> = BTreeMap::new();
    for &(peak, val) in &deep_test_values {
        by_peak.entry(peak).or_default().push(val);
    }
    let mut block_specs: Vec<(u16, Vec<u16>)> = Vec::new();
    for (peak, vals) in by_peak {
        for chunk in vals.chunks(63) {
            block_specs.push((peak, chunk.to_vec()));
        }
    }
    let num_blocks = block_specs.len();
    let deep_cols = num_blocks * 64;
    let deep_rows = 272usize; // >= 261
    let mut deep_weights = vec![0u16; deep_rows * deep_cols];
    let mut base_x_one_tok = vec![0u16; deep_cols];
    let mut row_cursor = 0usize;
    for (blk_idx, (peak_bits, chunk_vals)) in block_specs.iter().enumerate() {
        let blk_col0 = blk_idx * 64;
        base_x_one_tok[blk_col0] = *peak_bits;
        for (offset, &deep_val) in chunk_vals.iter().enumerate() {
            let target_col = blk_col0 + 1 + offset;
            base_x_one_tok[target_col] = deep_val;
            deep_weights[row_cursor * deep_cols + target_col] = 0x3F80; // +1.0 at deep_col, 0.0 at peak_col!
            row_cursor += 1;
        }
    }
    assert_eq!(row_cursor, deep_test_values.len());

    let (deep_weight_loaded, _) = upload_subtractive_2d_weight(
        &ctx,
        "adv.slice4_deep_260_octave_act",
        &deep_weights,
        deep_rows,
        deep_cols,
        &[],
    );

    for &n_tokens in &[1usize, 4, 8, 16, 17] {
        let mut x_batch = vec![0u16; n_tokens * deep_cols];
        for tok in 0..n_tokens {
            for c in 0..deep_cols {
                let raw = base_x_one_tok[c];
                // Flip signs on odd tokens so every token slot exercises distinct deep values.
                x_batch[tok * deep_cols + c] = if (tok & 1) != 0 && (raw & 0x7FFF) != 0 {
                    raw ^ 0x8000
                } else {
                    raw
                };
            }
        }
        let got = run_gpu_linear_bf16_out(
            &ctx,
            &deep_weight_loaded,
            deep_rows,
            deep_cols,
            &x_batch,
            n_tokens,
            false,
        )
        .expect("run Slice 4 Part 1 deep activations");
        for tok in 0..n_tokens {
            let x_row = &x_batch[tok * deep_cols..(tok + 1) * deep_cols];
            for r in 0..row_cursor {
                let w_row = &deep_weights[r * deep_cols..(r + 1) * deep_cols];
                let expected = exact_bf16_dot_rne(x_row, w_row, None);
                let actual = got[tok * deep_rows + r];
                assert_eq!(
                    actual, expected,
                    "Slice 4 Part 1 deep 260-octave activation lost at N={n_tokens} tok={tok} row={r}: gpu=0x{actual:04X}, expected=0x{expected:04X}"
                );
            }
        }
    }

    // Part 2: Large-`M` (`M = 151,936`, `K = 128`, `N = 16`, with Pass 1B outliers so
    // `primary_slices + deep_slices >= 2` -> `77.8 MB > 64 MiB`) Verify succeeds (`Ok(())`)
    // and matches `exact_bf16_dot_rne` on sampled & boundary rows!
    let large_m = 151_936usize;
    let large_k = 128usize;
    let large_n = 16usize;
    let mut large_weights = vec![0u16; large_m * large_k];
    for r in 0..large_m {
        let row_slice = &mut large_weights[r * large_k..(r + 1) * large_k];
        let base_exp = 125u16 + ((r % 3) as u16);
        for (c, slot) in row_slice.iter_mut().enumerate() {
            let sign = (((r ^ c) & 1) as u16) << 15;
            let mant = ((r.wrapping_mul(17).wrapping_add(c.wrapping_mul(31))) & 0x7F) as u16;
            *slot = sign | (base_exp << 7) | mant;
        }
        if r == 0 || r == 1 || r == large_m - 1 {
            // Plant Pass 1B deep-band outliers (`delta = 15 >= 7`) so `has_deep_bands == true`!
            row_slice[3] = ((base_exp - 15) << 7) | 0x35;
        }
    }
    let (large_weight_loaded, _) = upload_subtractive_2d_weight(
        &ctx,
        "adv.slice4_large_m_151936_n16",
        &large_weights,
        large_m,
        large_k,
        &[],
    );
    assert!(large_weight_loaded
        .buf1_header
        .as_ref()
        .unwrap()
        .has_deep_bands());

    let mut rng = 0x51CE_4004_1519_3616u64;
    let large_x: Vec<u16> = (0..(large_n * large_k))
        .map(|_| {
            let h = splitmix64_next(&mut rng);
            bf16_pack(
                ((h >> 63) & 1) as u16,
                123 + ((h >> 8) % 5) as u16,
                (h & 0x7F) as u16,
            )
        })
        .collect();

    let got_large = run_gpu_linear_bf16_out(
        &ctx,
        &large_weight_loaded,
        large_m,
        large_k,
        &large_x,
        large_n,
        false,
    )
    .expect("Slice 4 Part 2 M=151,936 N=16 Verify must succeed without exceeding splitk_partials_buf!");

    let mut sampled_rows: Vec<usize> = (0..32).collect();
    let mut cursor = 512usize;
    while cursor < large_m - 32 {
        sampled_rows.push(cursor);
        cursor += 4093;
    }
    sampled_rows.extend((large_m - 32)..large_m);

    for tok in 0..large_n {
        let x_row = &large_x[tok * large_k..(tok + 1) * large_k];
        for &r in &sampled_rows {
            let w_row = &large_weights[r * large_k..(r + 1) * large_k];
            let expected = exact_bf16_dot_rne(x_row, w_row, None);
            let actual = got_large[tok * large_m + r];
            assert_eq!(
                actual, expected,
                "Slice 4 Part 2 Large-M (151,936) N=16 mismatch at tok={tok} row={r}: gpu=0x{actual:04X}, expected=0x{expected:04X}"
            );
        }
    }
}

// ============================================================================
// 7. Slice 5A — 3D MoE SubtractiveSevenOctave N=1 & Batched Exactness
// ============================================================================
#[test]
fn test_adv_slice5a_moe_3d_subtractive_seven_octave_n1_and_batched_exact() {
    let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
    let mut rng = 0x51CE_5A07_3D00_E835u64;

    // Test BOTH aligned `[E=8, M=64, K=128]` AND ragged `[E=8, M=35, K=193]` FormatId 10 MoE slabs
    // (including `Pass 1B` deep-band outliers and `column_shift_i8`).
    for &(num_experts, rows, cols) in &[(8usize, 64usize, 128usize), (8usize, 35usize, 193usize)] {
        let mut weights = vec![0u16; num_experts * rows * cols];
        let mut shifts: Vec<i8> = (0..cols).map(|c| ((c % 5) as i8) - 2).collect();
        for e in 0..num_experts {
            for r in 0..rows {
                for c in 0..cols {
                    let h = splitmix64_next(&mut rng);
                    let sign = ((h >> 63) & 1) as u16;
                    let exp = if (e + r + c) % 29 == 0 {
                        109u16 // Pass 1B deep-band outlier!
                    } else {
                        123u16 + (((e * 3 + (h >> 8) as usize) % 5) as u16)
                    };
                    weights[(e * rows + r) * cols + c] =
                        bf16_pack(sign, exp, (h & 0x7F) as u16);
                }
            }
        }
        clamp_column_shifts_for_unbiased_anchor(
            &[(&weights, num_experts * rows)],
            cols,
            &mut shifts,
        );
        let opts = Bf16EncodeOptions {
            format_id: CodecFormatId::Bf16SubtractiveSevenOctave,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: true,
        };
        let enc = encode_bf16_subtractive_seven_octave_tensor(
            &weights,
            num_experts,
            rows,
            cols,
            &shifts,
            opts,
        )
        .expect("encode 3D MoE FormatId 10");
        let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
        let b2_bytes: &[u8] = bytemuck::cast_slice(enc.buf2_u32.as_ref().unwrap());
        let b1_hdr = Buffer1Header::parse_bytes(b1_bytes).expect("parse MoE b1");
        let b2_hdr = Buffer2Header::parse_bytes(b2_bytes).expect("parse MoE b2");
        assert_ne!(b1_hdr.flags & BUF1_FLAG_IS_MOE_3D, 0);
        assert_ne!(b1_hdr.flags & BUF1_FLAG_HAS_DEEP_BANDS, 0);

        let k_pad = cols.div_ceil(64) * 64;
        let packed_shifts = pack_column_shifts_i8(&shifts, k_pad);
        let weight_slab = LoadedNextGenWeight {
            logical_name: format!("adv.moe3d_{num_experts}x{rows}x{cols}"),
            format_id: FormatId::Bf16SubtractiveSevenOctave,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![num_experts, rows, cols],
            buf1_header: Some(b1_hdr),
            buf2_header: Some(b2_hdr),
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_bytes).unwrap()),
            weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2_bytes).unwrap())),
            column_shift_buf: Some(Arc::new(
                ctx.alloc_and_upload_device(bytemuck::cast_slice(&packed_shifts))
                    .unwrap(),
            )),
            paired_perm_group: None,
        };

        // Case A: N = 1 (`top_k = 4 -> 4` assignments).
        let routes_n1: Vec<(u32, u32)> = vec![(0, 5), (0, 1), (0, 7), (0, 2)];
        // Case B: N = 9 (`top_k = 4 -> 36` assignments with multiple tokens routed to the same experts).
        let mut routes_n9: Vec<(u32, u32)> = Vec::with_capacity(36);
        for tok in 0..9u32 {
            routes_n9.push((tok, 2)); // 9 tokens share expert 2!
            routes_n9.push((tok, (tok + 1) % (num_experts as u32)));
            routes_n9.push((tok, 5)); // 9 tokens share expert 5 (except collision avoidance below)!
            routes_n9.push((tok, (tok * 3 + 4) % (num_experts as u32)));
        }

        let x_stride_u16 = cols.div_ceil(2) * 2;
        let out_stride_u16 = rows.div_ceil(2) * 2;

        for (n_input_tokens, assignments) in [(1usize, &routes_n1), (9usize, &routes_n9)] {
            let mut x_padded = vec![0u16; n_input_tokens * x_stride_u16];
            for t in 0..n_input_tokens {
                for c in 0..cols {
                    let h = splitmix64_next(&mut rng);
                    x_padded[t * x_stride_u16 + c] = bf16_pack(
                        ((h >> 63) & 1) as u16,
                        123 + ((h >> 8) % 6) as u16,
                        (h & 0x7F) as u16,
                    );
                }
            }
            let aux_words: Vec<u32> = assignments.iter().flat_map(|&(t, e)| [t, e]).collect();
            let x_dev = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&x_padded))
                .unwrap();
            let aux_dev = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&aux_words))
                .unwrap();
            let out_bytes = assignments.len() * out_stride_u16 * 2;
            let out_dev = ctx
                .allocator
                .alloc_device_buffer(out_bytes.max(256))
                .unwrap();
            let mut scratch = MatrixDispatchScratch::allocate(
                &ctx,
                assignments.len() as u32,
                cols as u32,
                rows as u32,
            )
            .unwrap();

            let mut rec = ctx.begin_recording(true).unwrap();
            record_moe_3d_bf16(
                &ctx,
                &mut rec,
                &mut scratch,
                &weight_slab,
                BufferBinding::whole(&x_dev),
                BufferBinding::whole(&aux_dev),
                0,
                BufferBinding::whole(&out_dev),
                n_input_tokens as u32,
                assignments.len() as u32,
                NextGenDtype::Bf16,
            )
            .expect("record_moe_3d_bf16 FormatId 10");
            let cmd = rec.finish().unwrap();
            ctx.submit_and_wait(&cmd).unwrap();

            let raw_out = ctx.download_from_device(&out_dev, 0, out_bytes).unwrap();
            let gpu_u16: &[u16] = bytemuck::cast_slice(&raw_out);

            for (assign_idx, &(tok, expert_id)) in assignments.iter().enumerate() {
                let x_row = &x_padded
                    [(tok as usize) * x_stride_u16..(tok as usize) * x_stride_u16 + cols];
                for r in 0..rows {
                    let w_off = ((expert_id as usize) * rows + r) * cols;
                    let expected = exact_bf16_dot_rne(x_row, &weights[w_off..w_off + cols], None);
                    let got = gpu_u16[assign_idx * out_stride_u16 + r];
                    assert_eq!(
                        got, expected,
                        "Slice 5A 3D MoE [{num_experts}x{rows}x{cols}] N={n_input_tokens} assign={assign_idx} (tok={tok}, exp={expert_id}) row={r}: gpu=0x{got:04X}, expected=0x{expected:04X}"
                    );
                }
            }
        }
    }
}

// ============================================================================
// 8. Slice 5B — Non-Finite (±Inf / NaN) Weights & Activations Exactness
// ============================================================================
#[test]
fn test_adv_slice5b_nonfinite_inf_nan_weights_and_activations_exact() {
    let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
    let mut rng = 0x51CE_5B08_7F80_FFC1u64;

    // Matrix A (16 x 128): non-finite weights (`+Inf`, `-Inf`, `qNaN`, `sNaN`), `-0.0`, `+0.0`,
    // subnormals, and normals, plus `column_shift_i8`.
    let rows = 16usize;
    let cols = 128usize;
    let shifts: Vec<i8> = (0..cols).map(|c| ((c % 3) as i8) - 1).collect();
    let mut nf_weights = vec![0u16; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let h = splitmix64_next(&mut rng);
            nf_weights[r * cols + c] = bf16_pack(
                ((h >> 63) & 1) as u16,
                123 + ((h >> 8) % 4) as u16,
                (h & 0x7F) as u16,
            );
        }
    }
    // Row 0: +Inf at col 3, -0.0 at col 0, +0.0 at col 1, subnormal 0x0001 at col 2, -subnormal 0x807F at col 4.
    nf_weights[0] = 0x8000; // -0.0
    nf_weights[1] = 0x0000; // +0.0
    nf_weights[2] = 0x0001; // +min subnormal
    nf_weights[3] = 0x7F80; // +Inf
    nf_weights[4] = 0x807F; // -max subnormal
    // Row 1: +Inf at col 5 AND -Inf at col 9.
    nf_weights[cols + 5] = 0x7F80; // +Inf
    nf_weights[cols + 9] = 0xFF80; // -Inf
    // Row 2: -Inf at col 7.
    nf_weights[2 * cols + 7] = 0xFF80; // -Inf
    // Row 3: quiet NaN (0x7FC0) at col 11.
    nf_weights[3 * cols + 11] = 0x7FC0;
    // Row 4: signaling NaN (0xFFC1) at col 13.
    nf_weights[4 * cols + 13] = 0xFFC1;
    // Rows 5..16 remain 100% finite (including subnormals & -0.0 on row 5).
    nf_weights[5 * cols] = 0x8000;
    nf_weights[5 * cols + 1] = 0x0015;

    let (nf_weight_loaded, _) = upload_subtractive_2d_weight(
        &ctx,
        "adv.slice5b_nonfinite_weights",
        &nf_weights,
        rows,
        cols,
        &shifts,
    );
    assert!(nf_weight_loaded
        .buf1_header
        .as_ref()
        .unwrap()
        .has_nonfinite_exceptions());

    // (a) `record_embed_gather_bf16`: gather rows `[0, 1, 2, 3, 4, 5, 15]` and verify ±Inf, NaN, -0.0,
    //     subnormals, and finite weights!
    let gather_ids: [u32; 7] = [0, 1, 2, 3, 4, 5, 15];
    let gather_ids_dev = ctx
        .alloc_and_upload_device(bytemuck::cast_slice(&gather_ids))
        .unwrap();
    let gather_out_bytes = gather_ids.len() * cols * 2;
    let gather_out_dev = ctx
        .allocator
        .alloc_device_buffer(gather_out_bytes.max(256))
        .unwrap();
    let mut gather_rec = ctx.begin_recording(true).unwrap();
    record_embed_gather_bf16(
        &ctx,
        &mut gather_rec,
        &nf_weight_loaded,
        BufferBinding::whole(&gather_ids_dev),
        0,
        BufferBinding::whole(&gather_out_dev),
        gather_ids.len() as u32,
    )
    .expect("record_embed_gather_bf16 nonfinite");
    ctx.submit_and_wait(&gather_rec.finish().unwrap()).unwrap();
    let gather_raw = ctx
        .download_from_device(&gather_out_dev, 0, gather_out_bytes)
        .unwrap();
    let gather_u16: &[u16] = bytemuck::cast_slice(&gather_raw);
    for (slot, &row_id) in gather_ids.iter().enumerate() {
        for c in 0..cols {
            let exp_bits = nf_weights[(row_id as usize) * cols + c];
            let got_bits = gather_u16[slot * cols + c];
            if bf16_is_nan(exp_bits) {
                assert!(
                    bf16_is_nan(got_bits),
                    "Slice 5B embed_gather lost NaN at row={row_id} col={c}: expected NaN (0x{exp_bits:04X}), got 0x{got_bits:04X}"
                );
            } else {
                assert_eq!(
                    got_bits, exp_bits,
                    "Slice 5B embed_gather mismatch at row={row_id} col={c}: expected 0x{exp_bits:04X}, got 0x{got_bits:04X}"
                );
            }
        }
    }

    // (b1) `record_linear_bf16` (`N = 1, 8, 16`) with non-finite weights x finite activations:
    //   - tok 0: x[3] = 0.0 -> row 0: (+Inf)*0.0 => NaN; x[5]=+1.0, x[9]=+1.0 -> row 1: (+Inf)+(-Inf) => NaN;
    //            x[7]=+1.0 -> row 2: (+1.0)*(-Inf) => -Inf (0xFF80); rows 3,4 => NaN; rows 5..16 => exact finite!
    //   - tok 1 (when N >= 8): x[3]=+2.0 -> row 0 => +Inf (0x7F80); x[5]=+1.0, x[9]=-1.0 -> row 1 => +Inf (0x7F80);
    //            x[7]=-1.0 -> row 2 => +Inf (0x7F80); rows 3,4 => NaN; rows 5..16 => exact finite!
    for &n_tokens in &[1usize, 8, 16] {
        let mut x_fin = vec![0u16; n_tokens * cols];
        for tok in 0..n_tokens {
            for c in 0..cols {
                let h = splitmix64_next(&mut rng);
                x_fin[tok * cols + c] = bf16_pack(
                    ((h >> 63) & 1) as u16,
                    124 + ((h >> 8) % 4) as u16,
                    (h & 0x7F) as u16,
                );
            }
            if tok == 0 {
                x_fin[tok * cols + 3] = 0x0000; // 0.0 * (+Inf) -> NaN
                x_fin[tok * cols + 5] = 0x3F80; // +1.0 * (+Inf)
                x_fin[tok * cols + 9] = 0x3F80; // +1.0 * (-Inf) -> (+Inf)+(-Inf) -> NaN
                x_fin[tok * cols + 7] = 0x3F80; // +1.0 * (-Inf) -> -Inf
            } else if tok == 1 {
                x_fin[tok * cols + 3] = 0x4000; // +2.0 * (+Inf) -> +Inf
                x_fin[tok * cols + 5] = 0x3F80; // +1.0 * (+Inf)
                x_fin[tok * cols + 9] = 0xBF80; // -1.0 * (-Inf) -> (+Inf)+(+Inf) -> +Inf
                x_fin[tok * cols + 7] = 0xBF80; // -1.0 * (-Inf) -> +Inf
            } else {
                x_fin[tok * cols + 3] = 0xBF80; // -1.0 * (+Inf) -> -Inf
                x_fin[tok * cols + 5] = 0xBF80; // -1.0 * (+Inf) -> -Inf
                x_fin[tok * cols + 9] = 0x3F80; // +1.0 * (-Inf) -> -Inf
                x_fin[tok * cols + 7] = 0x3F80; // +1.0 * (-Inf) -> -Inf
            }
        }
        let got = run_gpu_linear_bf16_out(
            &ctx,
            &nf_weight_loaded,
            rows,
            cols,
            &x_fin,
            n_tokens,
            false,
        )
        .expect("run Slice 5B nonfinite weights");

        for tok in 0..n_tokens {
            let out_row = &got[tok * rows..(tok + 1) * rows];
            if tok == 0 {
                assert!(
                    bf16_is_nan(out_row[0]),
                    "N={n_tokens} tok=0 row=0 (0.0 * +Inf) expected NaN, got 0x{:04X}",
                    out_row[0]
                );
                assert!(
                    bf16_is_nan(out_row[1]),
                    "N={n_tokens} tok=0 row=1 (+Inf + -Inf) expected NaN, got 0x{:04X}",
                    out_row[1]
                );
                assert_eq!(
                    out_row[2], 0xFF80,
                    "N={n_tokens} tok=0 row=2 (+1.0 * -Inf) expected -Inf (0xFF80), got 0x{:04X}",
                    out_row[2]
                );
            } else if tok == 1 {
                assert_eq!(out_row[0], 0x7F80, "N={n_tokens} tok=1 row=0 expected +Inf");
                assert_eq!(out_row[1], 0x7F80, "N={n_tokens} tok=1 row=1 expected +Inf");
                assert_eq!(out_row[2], 0x7F80, "N={n_tokens} tok=1 row=2 expected +Inf");
            } else {
                assert_eq!(out_row[0], 0xFF80, "N={n_tokens} tok={tok} row=0 expected -Inf");
                assert_eq!(out_row[1], 0xFF80, "N={n_tokens} tok={tok} row=1 expected -Inf");
                assert_eq!(out_row[2], 0xFF80, "N={n_tokens} tok={tok} row=2 expected -Inf");
            }
            assert!(
                bf16_is_nan(out_row[3]),
                "N={n_tokens} tok={tok} row=3 (qNaN weight) expected NaN, got 0x{:04X}",
                out_row[3]
            );
            assert!(
                bf16_is_nan(out_row[4]),
                "N={n_tokens} tok={tok} row=4 (sNaN weight) expected NaN, got 0x{:04X}",
                out_row[4]
            );
            // Unaffected finite rows 5..16 MUST match exact_bf16_dot_rne bit-for-bit!
            let x_row = &x_fin[tok * cols..(tok + 1) * cols];
            for r in 5..rows {
                let expected =
                    exact_bf16_dot_rne(x_row, &nf_weights[r * cols..(r + 1) * cols], None);
                assert_eq!(
                    out_row[r], expected,
                    "N={n_tokens} tok={tok} unaffected finite row={r} corrupted by sibling non-finite rows: gpu=0x{:04X}, expected=0x{expected:04X}",
                    out_row[r]
                );
            }
        }
    }

    // (b2) `record_linear_bf16` (`N = 1, 8, 16`) with 100% FINITE weights x NON-FINITE activations
    //      (`±Inf`, `NaN`), plus unaffected finite tokens in the same CoopMat tile!
    let mut fin_weights = vec![0u16; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let h = splitmix64_next(&mut rng);
            fin_weights[r * cols + c] = bf16_pack(
                ((h >> 63) & 1) as u16,
                123 + ((h >> 8) % 4) as u16,
                (h & 0x7F) as u16,
            );
        }
    }
    // Control cols 2 and 4 explicitly:
    // Row 0: w[0, 2] = +1.0 (0x3F80), w[0, 4] = -1.0 (0xBF80)
    // Row 1: w[1, 2] = +0.0 (0x0000), w[1, 4] = +1.0 (0x3F80) -> tests 0.0 * (±Inf) -> NaN!
    // Row 2: w[2, 2] = -2.0 (0xC000), w[2, 4] = -2.0 (0xC000)
    fin_weights[2] = 0x3F80;
    fin_weights[4] = 0xBF80;
    fin_weights[cols + 2] = 0x0000;
    fin_weights[cols + 4] = 0x3F80;
    fin_weights[2 * cols + 2] = 0xC000;
    fin_weights[2 * cols + 4] = 0xC000;

    let (fin_weight_loaded, _) = upload_subtractive_2d_weight(
        &ctx,
        "adv.slice5b_finite_weights_nonfinite_act",
        &fin_weights,
        rows,
        cols,
        &[],
    );
    assert!(!fin_weight_loaded
        .buf1_header
        .as_ref()
        .unwrap()
        .has_nonfinite_exceptions());

    for &n_tokens in &[1usize, 8, 16] {
        let mut x_nf = vec![0u16; n_tokens * cols];
        for tok in 0..n_tokens {
            for c in 0..cols {
                let h = splitmix64_next(&mut rng);
                x_nf[tok * cols + c] = bf16_pack(
                    ((h >> 63) & 1) as u16,
                    124 + ((h >> 8) % 4) as u16,
                    (h & 0x7F) as u16,
                );
            }
            if tok == 0 {
                // Single -Inf at col 2, finite elsewhere:
                // Row 0 (+1.0 * -Inf) -> -Inf; Row 1 (0.0 * -Inf) -> NaN; Row 2 (-2.0 * -Inf) -> +Inf!
                x_nf[tok * cols + 2] = 0xFF80;
            } else if tok == 1 {
                // Two +Inf at cols 2 and 4:
                // Row 0 (+1.0*+Inf + -1.0*+Inf) -> NaN; Row 1 (0.0*+Inf + +1.0*+Inf) -> NaN; Row 2 (-2.0*+Inf + -2.0*+Inf) -> -Inf!
                x_nf[tok * cols + 2] = 0x7F80;
                x_nf[tok * cols + 4] = 0x7F80;
            } else if tok == 2 {
                // qNaN at col 6 -> all rows NaN!
                x_nf[tok * cols + 6] = 0x7FC0;
            }
            // Tokens 3..n_tokens remain 100% finite in the same CoopMat block!
        }

        let got = run_gpu_linear_bf16_out(
            &ctx,
            &fin_weight_loaded,
            rows,
            cols,
            &x_nf,
            n_tokens,
            false,
        )
        .expect("run Slice 5B nonfinite activations");

        for tok in 0..n_tokens {
            let out_row = &got[tok * rows..(tok + 1) * rows];
            if tok == 0 {
                assert_eq!(
                    out_row[0], 0xFF80,
                    "N={n_tokens} tok=0 (-Inf act * +1.0 w) expected -Inf (0xFF80), got 0x{:04X}",
                    out_row[0]
                );
                assert!(
                    bf16_is_nan(out_row[1]),
                    "N={n_tokens} tok=0 (-Inf act * 0.0 w) expected NaN, got 0x{:04X}",
                    out_row[1]
                );
                assert_eq!(
                    out_row[2], 0x7F80,
                    "N={n_tokens} tok=0 (-Inf act * -2.0 w) expected +Inf (0x7F80), got 0x{:04X}",
                    out_row[2]
                );
            } else if tok == 1 {
                assert!(
                    bf16_is_nan(out_row[0]),
                    "N={n_tokens} tok=1 (+Inf + -Inf act) expected NaN, got 0x{:04X}",
                    out_row[0]
                );
                assert!(
                    bf16_is_nan(out_row[1]),
                    "N={n_tokens} tok=1 (0.0 * +Inf act) expected NaN, got 0x{:04X}",
                    out_row[1]
                );
                assert_eq!(
                    out_row[2], 0xFF80,
                    "N={n_tokens} tok=1 (-Inf + -Inf act) expected -Inf (0xFF80), got 0x{:04X}",
                    out_row[2]
                );
            } else if tok == 2 {
                for (r, &val) in out_row.iter().enumerate() {
                    assert!(
                        bf16_is_nan(val),
                        "N={n_tokens} tok=2 (NaN act) row={r} expected NaN, got 0x{val:04X}"
                    );
                }
            } else {
                let x_row = &x_nf[tok * cols..(tok + 1) * cols];
                for r in 0..rows {
                    let expected =
                        exact_bf16_dot_rne(x_row, &fin_weights[r * cols..(r + 1) * cols], None);
                    assert_eq!(
                        out_row[r], expected,
                        "N={n_tokens} unaffected finite tok={tok} row={r} corrupted by sibling non-finite tokens: gpu=0x{:04X}, expected=0x{expected:04X}",
                        out_row[r]
                    );
                }
            }
        }
    }
}

// ============================================================================
// 9. Slice 5C — Universal Vulkan 1.3+ Dynamic SpecId 0..5 CoopMat Shapes & Tier B/C Fallbacks
// ============================================================================
#[test]
fn test_adv_slice5c_universal_vulkan13_dynamic_tiers_and_subgroups_exact() {
    const INT8_PRIORITY: &[(u32, u32, u32)] = &[
        (16, 16, 32),
        (16, 16, 16),
        (8, 16, 32),
        (8, 8, 32),
        (8, 16, 16),
    ];

    let mut ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
    let mut rng = 0x51CE_5C16_71E8_BC64u64;

    // 1. Build two 2D FormatId 10 fixtures:
    //    (a) Aligned Mode-0 `64 x 128` with column shifts.
    //    (b) Ragged + Multimode + Deep-Bands `35 x 193` with 260+-octave subnormal activations.
    let (rows_a, cols_a) = (64usize, 128usize);
    let mut w_aligned = vec![0u16; rows_a * cols_a];
    let mut shifts_a: Vec<i8> = (0..cols_a).map(|c| ((c % 5) as i8) - 2).collect();
    for val in &mut w_aligned {
        let h = splitmix64_next(&mut rng);
        *val = bf16_pack(((h >> 63) & 1) as u16, 123 + ((h & 3) as u16), ((h >> 8) & 0x7F) as u16);
    }
    clamp_column_shifts_for_unbiased_anchor(&[(&w_aligned, rows_a)], cols_a, &mut shifts_a);
    let (weight_aligned, buf1_aligned) = upload_subtractive_2d_weight(
        &ctx,
        "adv.slice5c_aligned_64x128",
        &w_aligned,
        rows_a,
        cols_a,
        &shifts_a,
    );
    let draft_ref_w_aligned = decode_buffer1_draft_weights_bf16(&buf1_aligned, &shifts_a);

    let (rows_r, cols_r) = (35usize, 193usize);
    let mut w_ragged = vec![0u16; rows_r * cols_r];
    let mut shifts_r: Vec<i8> = (0..cols_r).map(|c| ((c % 7) as i8) - 2).collect();
    for r in 0..rows_r {
        for c in 0..cols_r {
            let h = splitmix64_next(&mut rng);
            let sign = ((h >> 63) & 1) as u16;
            // Force Mode 3 SparseOnly on row-tile 0 superblock 0 (`c < 128`), Dual/Quad bands on row-tile 1,
            // and Pass 1B deep-band outliers every 23rd element.
            w_ragged[r * cols_r + c] = if r < 16 && c < 128 {
                0x0000
            } else if (r + c) % 23 == 0 {
                bf16_pack(sign, 108, ((h >> 4) & 0x7F) as u16)
            } else if r >= 16 && r < 24 {
                bf16_pack(sign, 134, ((h >> 8) & 0x7F) as u16)
            } else {
                bf16_pack(sign, 122 + ((h & 3) as u16), ((h >> 8) & 0x7F) as u16)
            };
        }
    }
    clamp_column_shifts_for_unbiased_anchor(&[(&w_ragged, rows_r)], cols_r, &mut shifts_r);
    let (weight_ragged, buf1_ragged) = upload_subtractive_2d_weight(
        &ctx,
        "adv.slice5c_ragged_mm_35x193",
        &w_ragged,
        rows_r,
        cols_r,
        &shifts_r,
    );
    assert!(weight_ragged.buf1_header.as_ref().unwrap().has_ragged_zero_pad());
    assert!(weight_ragged.buf1_header.as_ref().unwrap().has_deep_bands());
    let draft_ref_w_ragged = decode_buffer1_draft_weights_bf16(&buf1_ragged, &shifts_r);

    // 2. Build 3D MoE ragged + deep-band fixture `[E=4, M=35, K=130]`.
    let (moe_e, moe_m, moe_k) = (4usize, 35usize, 130usize);
    let mut w_moe = vec![0u16; moe_e * moe_m * moe_k];
    let mut shifts_moe: Vec<i8> = (0..moe_k).map(|c| ((c % 5) as i8) - 2).collect();
    for e in 0..moe_e {
        for r in 0..moe_m {
            for c in 0..moe_k {
                let h = splitmix64_next(&mut rng);
                let sign = ((h >> 63) & 1) as u16;
                let exp = if (e + r + c) % 27 == 0 {
                    109u16
                } else {
                    123u16 + (((e + (h & 3) as usize) % 4) as u16)
                };
                w_moe[(e * moe_m + r) * moe_k + c] = bf16_pack(sign, exp, ((h >> 8) & 0x7F) as u16);
            }
        }
    }
    clamp_column_shifts_for_unbiased_anchor(&[(&w_moe, moe_e * moe_m)], moe_k, &mut shifts_moe);
    let moe_enc = encode_bf16_subtractive_seven_octave_tensor(
        &w_moe,
        moe_e,
        moe_m,
        moe_k,
        &shifts_moe,
        Bf16EncodeOptions {
            format_id: CodecFormatId::Bf16SubtractiveSevenOctave,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: true,
        },
    )
    .expect("encode Slice 5C 3D MoE");
    let moe_b1_bytes: &[u8] = bytemuck::cast_slice(&moe_enc.buf1_u32);
    let moe_b2_bytes: &[u8] = bytemuck::cast_slice(moe_enc.buf2_u32.as_ref().unwrap());
    let moe_k_pad = moe_k.div_ceil(64) * 64;
    let moe_packed_shifts = pack_column_shifts_i8(&shifts_moe, moe_k_pad);
    let weight_moe = LoadedNextGenWeight {
        logical_name: "adv.slice5c_moe_4x35x130".to_string(),
        format_id: FormatId::Bf16SubtractiveSevenOctave,
        orig_dtype: "BF16".to_string(),
        orig_shape: vec![moe_e, moe_m, moe_k],
        buf1_header: Some(Buffer1Header::parse_bytes(moe_b1_bytes).unwrap()),
        buf2_header: Some(Buffer2Header::parse_bytes(moe_b2_bytes).unwrap()),
        weight_buf1: Arc::new(ctx.alloc_and_upload_device(moe_b1_bytes).unwrap()),
        weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(moe_b2_bytes).unwrap())),
        column_shift_buf: Some(Arc::new(
            ctx.alloc_and_upload_device(bytemuck::cast_slice(&moe_packed_shifts))
                .unwrap(),
        )),
        paired_perm_group: None,
    };

    // Precompute deterministic activations (including 260+-octave subnormals on `x_ragged`) and CPU integer references.
    let max_n = 16usize;
    let mut x_aligned = vec![0u16; max_n * cols_a];
    for val in &mut x_aligned {
        let h = splitmix64_next(&mut rng);
        *val = bf16_pack(((h >> 63) & 1) as u16, 115 + ((h % 18) as u16), ((h >> 8) & 0x7F) as u16);
    }
    let mut x_ragged = vec![0u16; max_n * cols_r];
    for (idx, val) in x_ragged.iter_mut().enumerate() {
        let h = splitmix64_next(&mut rng);
        let sign = ((h >> 63) & 1) as u16;
        *val = match idx % 7 {
            0 => bf16_pack(sign, 240, ((h >> 8) & 0x7F) as u16), // high normal octave
            1 => bf16_pack(sign, 0, (((h >> 8) & 0x7E) as u16) | 1), // BF16 subnormal (~260+ octaves below!)
            2 => bf16_pack(sign, 96, ((h >> 8) & 0x7F) as u16),  // medium-deep octave (`pair >= 2`)
            _ => bf16_pack(sign, 120 + ((h % 12) as u16), ((h >> 8) & 0x7F) as u16),
        };
    }
    let mut x_moe = vec![0u16; 5 * moe_k];
    for (idx, val) in x_moe.iter_mut().enumerate() {
        let h = splitmix64_next(&mut rng);
        let sign = ((h >> 63) & 1) as u16;
        *val = if idx % 19 == 0 {
            bf16_pack(sign, 0, (((h >> 8) & 0x7E) as u16) | 1)
        } else {
            bf16_pack(sign, 121 + ((h % 14) as u16), ((h >> 8) & 0x7F) as u16)
        };
    }

    // Enumerate every hardware-executable `(VulkanProfileOverrides, optional CoopMatShape override, label)` profile.
    let caps_snapshot = ctx.caps.clone();
    let candidate_sgs: Vec<u32> = if caps_snapshot.subgroup_size_control
        && caps_snapshot.subgroup_required_compute_stage
    {
        [8u32, 16, 32, 64]
            .into_iter()
            .filter(|&sg| {
                sg >= caps_snapshot.min_subgroup_size && sg <= caps_snapshot.max_subgroup_size
            })
            .collect()
    } else {
        vec![caps_snapshot.default_subgroup_size]
    };

    let mut profiles_to_test: Vec<(VulkanExecProfile, String)> = Vec::new();

    // (A) Tier A CoopMat across every hardware-advertised INT8_PRIORITY shape x supported SG x {Full 256, Core13 128}.
    if caps_snapshot.cooperative_matrix && caps_snapshot.coop_mat_compute_stage {
        for &(cm_m, cm_n, cm_k) in INT8_PRIORITY {
            let Some(&hw_shape) = caps_snapshot.coop_mat_shapes.iter().find(|s| {
                s.m == cm_m
                    && s.n == cm_n
                    && s.k == cm_k
                    && s.a_type == VK_COMPONENT_TYPE_SINT8_KHR
                    && s.b_type == VK_COMPONENT_TYPE_SINT8_KHR
                    && s.c_type == VK_COMPONENT_TYPE_SINT32_KHR
                    && s.result_type == VK_COMPONENT_TYPE_SINT32_KHR
            }) else {
                continue;
            };
            for &sg in &candidate_sgs {
                if !(16..=64).contains(&sg) || cm_m * cm_n > 8 * sg {
                    continue;
                }
                for &(storage, lx) in &[
                    (VulkanStorageProfile::Full, 256u32),
                    (VulkanStorageProfile::Core13, 128u32),
                ] {
                    if let Ok(mut prof) = VulkanExecProfile::from_caps_with_overrides(
                        &caps_snapshot,
                        VulkanProfileOverrides {
                            force_tier: Some(VulkanTier::TierA),
                            force_storage: Some(storage),
                            force_subgroup_size: Some(sg),
                            force_local_size_x: Some(lx),
                        },
                    ) {
                        prof.coop_int8_shape = Some(hw_shape);
                        profiles_to_test.push((
                            prof,
                            format!("TierA_cm{cm_m}x{cm_n}x{cm_k}_sg{sg}_{storage:?}_lx{lx}"),
                        ));
                    }
                }
            }
        }
    }

    // (B) Tier B (`OpSDot`) & (C) Tier C (Core-1.3 SWAR) across supported SG x {(Full,256), (Core13,128), (Core13,64)}.
    for &tier in &[VulkanTier::TierB, VulkanTier::TierC] {
        if tier == VulkanTier::TierB
            && !(caps_snapshot.integer_dot_product
                && caps_snapshot.dot_4x8_signed_accel
                && caps_snapshot.dot_4x8_mixed_accel
                && caps_snapshot.dot_4x8_unsigned_accel)
        {
            continue;
        }
        for &sg in &candidate_sgs {
            for &(storage, lx) in &[
                (VulkanStorageProfile::Full, 256u32),
                (VulkanStorageProfile::Core13, 128u32),
                (VulkanStorageProfile::Core13, 64u32),
            ] {
                if lx < sg {
                    continue;
                }
                if let Ok(prof) = VulkanExecProfile::from_caps_with_overrides(
                    &caps_snapshot,
                    VulkanProfileOverrides {
                        force_tier: Some(tier),
                        force_storage: Some(storage),
                        force_subgroup_size: Some(sg),
                        force_local_size_x: Some(lx),
                    },
                ) {
                    profiles_to_test.push((
                        prof,
                        format!("{tier:?}_sg{sg}_{storage:?}_lx{lx}"),
                    ));
                }
            }
        }
    }

    assert!(
        profiles_to_test.len() >= 6,
        "expected >= 6 distinct universal Vulkan 1.3+ hardware profiles on test GPU, found {}",
        profiles_to_test.len()
    );

    let routes_n1: &[(u32, u32)] = &[(0, 2), (0, 0), (0, 3), (0, 1)];
    let routes_n5: &[(u32, u32)] = &[
        (0, 1), (0, 3), (0, 2),
        (1, 0), (1, 2), (1, 1),
        (2, 3), (2, 1), (2, 0),
        (3, 2), (3, 0), (3, 3),
        (4, 1), (4, 2), (4, 0),
    ];

    // B0-lossless signed shift-compensated power-of-two Draft inputs (`exp = 127 - col_shift[c]` ->
    // `shifted_exp == 127` uniformly across every column -> `0` B0_HI truncation!)
    // plus cross-profile bit-identity check on arbitrary general activations!
    let x_draft_exact_a: Vec<u16> = (0..cols_a)
        .map(|c| bf16_pack(((c * 3) & 1) as u16, (127 - (shifts_a[c] as i32)) as u16, 0))
        .collect();
    let x_draft_exact_r: Vec<u16> = (0..cols_r)
        .map(|c| bf16_pack(((c * 5) & 1) as u16, (127 - (shifts_r[c] as i32)) as u16, 0))
        .collect();
    let mut baseline_general_draft_a: Option<Vec<u16>> = None;
    let mut baseline_general_draft_r: Option<Vec<u16>> = None;

    for (prof, label) in &profiles_to_test {
        {
            let ctx_mut = Arc::get_mut(&mut ctx).expect("unique NextGenVulkanContext Arc");
            ctx_mut.profile = prof.clone();
            ctx_mut.base_spec = nextgen_spec_constants_from_profile(prof);
            if matches!(prof.prefill_int_tier, VulkanTier::TierB) {
                ctx_mut.base_spec.storage_flags &= !NEXTGEN_STORAGE_FLAG_COOP_MAT;
                ctx_mut.base_spec.storage_flags |= NEXTGEN_STORAGE_FLAG_INT_DOT;
            } else if matches!(prof.prefill_int_tier, VulkanTier::TierC) {
                ctx_mut.base_spec.storage_flags &=
                    !(NEXTGEN_STORAGE_FLAG_COOP_MAT | NEXTGEN_STORAGE_FLAG_INT_DOT);
            }
        }

        // 1a. 2D N=1 Draft (`aligned` + `ragged_mm`) 0-ULP bit-exact vs CPU Buffer-1 Draft reconstructor on B0-exact inputs!
        for (w_gpu, draft_ref_w, rows, cols, x_src, tag) in [
            (&weight_aligned, &draft_ref_w_aligned, rows_a, cols_a, x_draft_exact_a.as_slice(), "aligned_draft_b0_exact"),
            (&weight_ragged, &draft_ref_w_ragged, rows_r, cols_r, x_draft_exact_r.as_slice(), "ragged_draft_b0_exact"),
        ] {
            let gpu_draft = run_gpu_linear_bf16_out(&ctx, w_gpu, rows, cols, x_src, 1, true)
                .unwrap_or_else(|e| panic!("[{label}] {tag} N=1 Draft failed: {e}"));
            for r in 0..rows {
                let expected = exact_bf16_dot_rne(x_src, &draft_ref_w[r * cols..(r + 1) * cols], None);
                assert_eq!(
                    gpu_draft[r], expected,
                    "[{label}] {tag} row={r} mismatch: gpu=0x{:04X}, expected=0x{expected:04X}",
                    gpu_draft[r]
                );
            }
        }

        // 1b. 2D N=1 Draft cross-profile 0-ULP bit-identity across all tiers/subgroups/workgroups on general activations!
        let gen_draft_a = run_gpu_linear_bf16_out(&ctx, &weight_aligned, rows_a, cols_a, &x_aligned[..cols_a], 1, true)
            .unwrap_or_else(|e| panic!("[{label}] aligned general Draft failed: {e}"));
        if let Some(ref base) = baseline_general_draft_a {
            assert_eq!(&gen_draft_a, base, "[{label}] aligned general Draft drifted across hardware profiles!");
        } else {
            baseline_general_draft_a = Some(gen_draft_a);
        }
        let gen_draft_r = run_gpu_linear_bf16_out(&ctx, &weight_ragged, rows_r, cols_r, &x_ragged[..cols_r], 1, true)
            .unwrap_or_else(|e| panic!("[{label}] ragged general Draft failed: {e}"));
        if let Some(ref base) = baseline_general_draft_r {
            assert_eq!(&gen_draft_r, base, "[{label}] ragged general Draft drifted across hardware profiles!");
        } else {
            baseline_general_draft_r = Some(gen_draft_r);
        }

        // 2. 2D Verify (`BF16` at `N in [1, 8, 16]` + `FP32` at `N = 5`) bit-exact vs Kulisch/dyadic oracle!
        for &n_tok in &[1usize, 8, 16] {
            let gpu_a = run_gpu_linear_bf16_out(
                &ctx,
                &weight_aligned,
                rows_a,
                cols_a,
                &x_aligned[..n_tok * cols_a],
                n_tok,
                false,
            )
            .unwrap_or_else(|e| panic!("[{label}] aligned Verify BF16 N={n_tok} failed: {e}"));
            for tok in 0..n_tok {
                let x_row = &x_aligned[tok * cols_a..(tok + 1) * cols_a];
                for r in 0..rows_a {
                    let expected = exact_bf16_dot_rne(x_row, &w_aligned[r * cols_a..(r + 1) * cols_a], None);
                    assert_eq!(
                        gpu_a[tok * rows_a + r], expected,
                        "[{label}] aligned Verify BF16 N={n_tok} tok={tok} row={r}: gpu=0x{:04X}, expected=0x{expected:04X}",
                        gpu_a[tok * rows_a + r]
                    );
                }
            }

            let gpu_r = run_gpu_linear_bf16_out(
                &ctx,
                &weight_ragged,
                rows_r,
                cols_r,
                &x_ragged[..n_tok * cols_r],
                n_tok,
                false,
            )
            .unwrap_or_else(|e| panic!("[{label}] ragged_mm Verify BF16 N={n_tok} failed: {e}"));
            for tok in 0..n_tok {
                let x_row = &x_ragged[tok * cols_r..(tok + 1) * cols_r];
                for r in 0..rows_r {
                    let expected = exact_bf16_dot_rne(x_row, &w_ragged[r * cols_r..(r + 1) * cols_r], None);
                    assert_eq!(
                        gpu_r[tok * rows_r + r], expected,
                        "[{label}] ragged_mm Verify BF16 N={n_tok} tok={tok} row={r}: gpu=0x{:04X}, expected=0x{expected:04X}",
                        gpu_r[tok * rows_r + r]
                    );
                }
            }
        }

        let gpu_fp32 = run_gpu_linear_fp32_out(
            &ctx,
            &weight_ragged,
            rows_r,
            cols_r,
            &x_ragged[..5 * cols_r],
            5,
        )
        .unwrap_or_else(|e| panic!("[{label}] ragged_mm Verify FP32 N=5 failed: {e}"));
        for tok in 0..5usize {
            let x_row = &x_ragged[tok * cols_r..(tok + 1) * cols_r];
            for r in 0..rows_r {
                let expected = exact_bf16_dot_fp32_rne(&w_ragged[r * cols_r..(r + 1) * cols_r], x_row);
                assert_eq!(
                    gpu_fp32[tok * rows_r + r], expected,
                    "[{label}] ragged_mm Verify FP32 N=5 tok={tok} row={r}: gpu=0x{:08X}, expected=0x{expected:08X}",
                    gpu_fp32[tok * rows_r + r]
                );
            }
        }

        // 3. 3D MoE (`N = 1` & `N = 5` batched) bit-exact vs exact_bf16_dot_rne!
        for &(n_in, routes) in &[(1usize, routes_n1), (5usize, routes_n5)] {
            let n_assign = routes.len();
            let in_stride_u16 = moe_k.div_ceil(2) * 2;
            let out_stride_u16 = moe_m.div_ceil(2) * 2;
            let mut padded_in = vec![0u16; n_in * in_stride_u16];
            for tok in 0..n_in {
                padded_in[tok * in_stride_u16..tok * in_stride_u16 + moe_k]
                    .copy_from_slice(&x_moe[tok * moe_k..(tok + 1) * moe_k]);
            }
            let mut route_words = Vec::with_capacity(routes.len() * 2);
            for &(tok, exp_id) in routes {
                route_words.push(tok);
                route_words.push(exp_id);
            }
            let in_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&padded_in)).unwrap();
            let route_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&route_words)).unwrap();
            let out_bytes = n_assign * out_stride_u16 * 2;
            let out_dev = ctx.allocator.alloc_device_buffer(out_bytes.max(256)).unwrap();
            let mut scratch = MatrixDispatchScratch::allocate(
                &ctx,
                n_assign.max(n_in) as u32,
                moe_k as u32,
                moe_m as u32,
            )
            .unwrap();
            let mut rec = ctx.begin_recording(true).unwrap();
            record_moe_3d_bf16(
                &ctx,
                &mut rec,
                &mut scratch,
                &weight_moe,
                BufferBinding::whole(&in_dev),
                BufferBinding::whole(&route_dev),
                0,
                BufferBinding::whole(&out_dev),
                n_in as u32,
                n_assign as u32,
                NextGenDtype::Bf16,
            )
            .unwrap_or_else(|e| panic!("[{label}] 3D MoE N_in={n_in} failed: {e}"));
            let cmd = rec.finish().unwrap();
            ctx.submit_and_wait(&cmd).unwrap();
            let raw = ctx.download_from_device(&out_dev, 0, out_bytes).unwrap();
            let raw_u16: &[u16] = bytemuck::cast_slice(&raw);
            for (assign_idx, &(tok, exp_id)) in routes.iter().enumerate() {
                let x_row = &x_moe[(tok as usize) * moe_k..(tok as usize + 1) * moe_k];
                let out_row = &raw_u16[assign_idx * out_stride_u16..assign_idx * out_stride_u16 + moe_m];
                for r in 0..moe_m {
                    let w_row = &w_moe[((exp_id as usize) * moe_m + r) * moe_k..((exp_id as usize) * moe_m + r + 1) * moe_k];
                    let expected = exact_bf16_dot_rne(x_row, w_row, None);
                    assert_eq!(
                        out_row[r], expected,
                        "[{label}] 3D MoE N_in={n_in} assign={assign_idx} (tok={tok}, exp={exp_id}) row={r}: gpu=0x{:04X}, expected=0x{expected:04X}",
                        out_row[r]
                    );
                }
            }
        }
    }
}
