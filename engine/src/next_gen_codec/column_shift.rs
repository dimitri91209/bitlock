// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Sibling-group-aware `1`-byte per-column exponent shift (`column_shift_i8[K]`)
//! selector (`ZERO_TO_ONE_SPEC.md` Piece #3):
//! - `{Gate, Up}` & MoE `{experts[0..E-1].{gate, up}}`: Strict 2-candidate rule
//!   (`zero_shift` vs. ONE joint `shared_shift[K]`) guaranteeing `1` Stage-A launch.
//! - `{Q, K, V}`: Data-driven 3-way rule (`zero_shift`, ONE joint `{Q,K,V} shared_shift`,
//!   or `{Q,K} shared_shift + {V} zero_shift` only when saving `> 0.15 bpw` + `PosRat10fs`).
//! - Standalone (`o_proj`, `down_proj`, `embed_tokens`, tied `lm_head`): individual A/B test.
//!
//! 100% pure integer (`0` hardware float math).
//!
//! Used by: `quantize_model.rs`.
//! Calls: `anchor_and_pack`, `binary_format`, `roofline_gate`.

use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
use crate::next_gen_codec::binary_format::{
    align_up_256, bf16_unpack, bitnest_1r_env_enabled, ceil_div, resolve_codec_group_k_blocks,
    subtractive_seven_octave_env_enabled, FormatId, TILE_COLS,
};
use crate::next_gen_codec::roofline_gate::{PosRat10fs, RooflineProfile};
use rayon::prelude::*;
use std::cmp::Ordering;

/// Maximum per-`64`-column-block `column_shift_i8` span (`max - min`) allowed in Mode-A
/// (`FormatId::Bf16ChainedPopcount12OctSplitDraft`) when no explicit calibration activation
/// exponents are supplied (`span <= 4` empirically preserves `Qwen3-8B` `P1` `59/59` (`100%`) and
/// `P2` `42/56` Draft acceptance while rejecting destructive `span 6–7` `L1/L2 GateUp/Down` layers;
/// tightening to `2` regressed `Qwen3-8B` `P1` `59/59 -> 43/46` (`-8.32 tok/s`) and grew file size).
///
/// Backed formally by:
/// - `LosslessSparseInt4.NextGenLosslessOperational.wave111_mode_a_column_shift_gate_and_b0_headroom_exact`
/// - `LosslessSparseInt4.NextGenLosslessOperational.wave111_mode_a_b1_calibration_headroom_and_posrat_monotonicity_exact`
const MODE_A_MAX_BLK64_SHIFT_SPAN: i32 = 4;

/// Pure-integer calibration activation exponents (`num_samples * k` biased `BF16` exponents:
/// `1..=254` for normal finite activations, `0` for zero/inactive entries; `0` floats).
#[derive(Debug, Clone, Copy)]
pub struct CalibrationActExponents<'a> {
    pub biased_exps: &'a [i16],
    pub num_samples: usize,
    pub k: usize,
}

/// Count exact `(b1_firing_blocks, total_blocks)` across all `(sample, blk64)` blocks where
/// shifted activation exponents `exp_x + s_k` exceed Stage-A's `8`-octave `B0` window
/// (`max(exp_x + s_k) - min(exp_x + s_k) >= 8`, triggering `ACT_FLAG_HAS_B1`).
pub fn count_b1_firing_blocks(calib: &CalibrationActExponents<'_>, shifts: &[i8]) -> (usize, usize) {
    if calib.num_samples == 0 || calib.k == 0 || calib.biased_exps.len() < calib.num_samples * calib.k {
        return (0, 0);
    }
    let num_blk64 = ceil_div(calib.k, TILE_COLS);
    let total_blocks = calib.num_samples * num_blk64;
    let mut b1_blocks = 0usize;

    for s in 0..calib.num_samples {
        let row = &calib.biased_exps[s * calib.k..(s + 1) * calib.k];
        for blk in 0..num_blk64 {
            let c0 = blk * TILE_COLS;
            let c1 = (c0 + TILE_COLS).min(calib.k);
            let mut min_e = i32::MAX;
            let mut max_e = i32::MIN;
            for col in c0..c1 {
                let raw_e = row[col] as i32;
                if (1..=254).contains(&raw_e) {
                    let sh = if shifts.is_empty() { 0i32 } else { shifts[col] as i32 };
                    let shifted_e = raw_e + sh;
                    if shifted_e < min_e {
                        min_e = shifted_e;
                    }
                    if shifted_e > max_e {
                        max_e = shifted_e;
                    }
                }
            }
            if min_e <= max_e && (max_e - min_e) >= 8 {
                b1_blocks += 1;
            }
        }
    }
    (b1_blocks, total_blocks)
}

/// Exact `PosRat10fs` latency adjusted for extra calibration activation `B1`-window firing:
/// scales base byte-transfer latency by `(total_blocks + extra_b1_blocks) / total_blocks`
/// (`0` floats; identical to `bytes_to_latency_10fs` when `extra_b1_blocks == 0`).
///
/// Backed formally by `LosslessSparseInt4.NextGenLosslessOperational.wave111_mode_a_b1_calibration_headroom_and_posrat_monotonicity_exact`.
pub fn calib_b1_adjusted_latency_10fs(
    profile: &RooflineProfile,
    bytes: usize,
    extra_b1_blocks: usize,
    total_blocks: usize,
) -> PosRat10fs {
    let base = profile.bytes_to_latency_10fs(bytes);
    if extra_b1_blocks == 0 || total_blocks == 0 {
        return base;
    }
    let total_u = total_blocks as u128;
    let extra_u = extra_b1_blocks as u128;
    PosRat10fs::new(
        base.num.saturating_mul(total_u.saturating_add(extra_u)),
        base.den.saturating_mul(total_u),
    )
}

/// Exact rational Mode-A Draft squared-error ceiling: accept candidate `column_shift_i8` if
/// EITHER `MODE_A_DRAFT_ERR_NUM * E_draft(cand) <= MODE_A_DRAFT_ERR_DEN * E_draft(zero)` (`<= 1.05x`)
/// OR `MODE_A_DRAFT_REL_INV * E_draft(cand) <= ||W||_2^2` (`<= 1/128 ≈ 7812 ppm`, covering clean
/// spikes pulled out of `Row-CSR` into `Plane-A` where midpoint error is at most `1/256`), on
/// every matrix in the sibling group.
const MODE_A_DRAFT_ERR_NUM: u128 = 20;
const MODE_A_DRAFT_ERR_DEN: u128 = 21;
const MODE_A_DRAFT_REL_INV: u128 = 128;

/// Verify that every `64`-column block in `shifts` has `max - min <= max_span` so Stage-A's
/// `8`-octave `B0` hot window is not artificially saturated into `B1` (`RED_TEAM_PASS1_FINDINGS.md` M3).
pub fn shift_respects_blk64_b0_headroom(shifts: &[i8], max_span: i32) -> bool {
    for chunk in shifts.chunks(TILE_COLS) {
        let mut min_sh = i32::MAX;
        let mut max_sh = i32::MIN;
        for &s in chunk {
            let v = s as i32;
            if v < min_sh {
                min_sh = v;
            }
            if v > max_sh {
                max_sh = v;
            }
        }
        if max_sh - min_sh > max_span {
            return false;
        }
    }
    true
}

/// Exact base-4 carry-propagated comparison of `mul_lhs * sum_e(buckets_lhs[e] * 4^e) <=
/// mul_rhs * sum_e(buckets_rhs[e] * 4^e)` (`0` floats, `0` approximation, `0` overflow).
///
/// Backed formally by `LosslessSparseInt4.NextGenLosslessOperational.wave111_mode_a_column_shift_gate_and_b0_headroom_exact`.
pub fn exact_base4_weighted_sum_le(
    mul_lhs: u128,
    buckets_lhs: &[u128; 256],
    mul_rhs: u128,
    buckets_rhs: &[u128; 256],
) -> bool {
    let mut carry_lhs: u128 = 0;
    let mut carry_rhs: u128 = 0;
    let mut cmp_low = Ordering::Equal;

    for e in 0..256usize {
        let lhs = carry_lhs + mul_lhs * buckets_lhs[e];
        let rhs = carry_rhs + mul_rhs * buckets_rhs[e];
        let digit_lhs = lhs & 3;
        let digit_rhs = rhs & 3;
        if digit_lhs != digit_rhs {
            cmp_low = digit_lhs.cmp(&digit_rhs);
        }
        carry_lhs = lhs >> 2;
        carry_rhs = rhs >> 2;
    }

    carry_lhs.cmp(&carry_rhs).then(cmp_low) != Ordering::Greater
}

/// Compute exact per-exponent-bucket Mode-A (`Format 1`) Draft squared residual sums
/// `err_buckets[exp] = sum (|W - W_draft| * 2^(134 - exp))^2` AND weight energy
/// `weight_sq_buckets[exp] = sum ((128 + mant)^2)` for `exp in 1..=254`.
///
/// Mirrors `encode_single_bf16_tile_format1_swar` anchor selection and `gemv_bf16_draft_mode_a_6p4.comp`
/// `+0.5 ULP` midpoint Draft math (`0` floats):
/// - `0 <= delta <= 3`: residual `|(mant & 0xF) - 8|`
/// - `4 <= delta <= 10`: Tier-2 dropped in Draft -> residual `128 + mant`
/// - `delta < 0 || delta > 10`: exact `Row-CSR` merge in Draft -> residual `0`
pub fn mode_a_draft_error_buckets_bf16(
    weights: &[u16],
    m: usize,
    k: usize,
    shifts: &[i8],
) -> ([u128; 256], [u128; 256]) {
    const BIAS_OFFSET: i32 = 8;
    const MAX_DELTA: i32 = 10;
    const EXT_COST: u32 = 4; // 1 submask bit + 3 ext3 bits

    let boxed = (0..m)
        .into_par_iter()
        .fold(
            || Box::new(([0u128; 256], [0u128; 256])),
            |mut acc, row_idx| {
                let (ref mut err_buckets, ref mut weight_sq_buckets) = *acc;
                let row_slice = &weights[row_idx * k..(row_idx + 1) * k];
                let mut base_col = 0usize;
                while base_col < k {
                    let col_end = (base_col + TILE_COLS).min(k);
                    let mut e_max_adj: Option<i32> = None;
                    for col in base_col..col_end {
                        let (_, exp, _) = bf16_unpack(row_slice[col]);
                        if (1..=254).contains(&exp) {
                            let sh = if shifts.is_empty() { 0i32 } else { shifts[col] as i32 };
                            let adj = (exp as i32) - sh;
                            e_max_adj = Some(match e_max_adj {
                                Some(prev) => prev.max(adj),
                                None => adj,
                            });
                        }
                    }

                    if let Some(emax) = e_max_adj {
                        let mut best_cost: Option<u32> = None;
                        let mut best_anchor = (emax + 1).clamp(-BIAS_OFFSET, 247);
                        let mut seen = [i32::MIN; 6];
                        let mut seen_len = 0usize;

                        for raw_cand in (emax - 4)..=(emax + 1) {
                            let cand = raw_cand.clamp(-BIAS_OFFSET, 247);
                            if seen[..seen_len].contains(&cand) {
                                continue;
                            }
                            seen[seen_len] = cand;
                            seen_len += 1;

                            let mut c_base: u32 = 0;
                            let mut cnt0: u32 = 0;
                            let mut cnt4: u32 = 0;
                            for col in base_col..col_end {
                                let raw = row_slice[col];
                                if raw == 0 {
                                    c_base += EXT_COST;
                                    continue;
                                }
                                let (_, exp, _) = bf16_unpack(raw);
                                let sh = if shifts.is_empty() { 0i32 } else { shifts[col] as i32 };
                                let de = cand - ((exp as i32) - sh);
                                if (1..=254).contains(&exp) && (0..=MAX_DELTA).contains(&de) {
                                    if (1..=3).contains(&de) {
                                        // Modal inline: 0 tail bits.
                                    } else if de == 0 {
                                        cnt0 += 1;
                                    } else if de == 4 {
                                        cnt4 += 1;
                                    } else {
                                        c_base += EXT_COST;
                                    }
                                } else {
                                    c_base += EXT_COST + 32;
                                }
                            }
                            let c_tot = c_base + cnt0 + cnt4 * EXT_COST;
                            if best_cost.is_none() || c_tot < best_cost.unwrap() {
                                best_cost = Some(c_tot);
                                best_anchor = cand;
                            }
                        }

                        for col in base_col..col_end {
                            let raw = row_slice[col];
                            let (_, exp, mant) = bf16_unpack(raw);
                            if (1..=254).contains(&exp) {
                                let w_mag = (128 + (mant as u32)) as u128;
                                weight_sq_buckets[exp as usize] += w_mag * w_mag;
                                let sh = if shifts.is_empty() { 0i32 } else { shifts[col] as i32 };
                                let de = best_anchor - ((exp as i32) - sh);
                                let res_mag: u128 = if (0..=3).contains(&de) {
                                    (((mant & 0xF) as i32) - 8).unsigned_abs() as u128
                                } else if (4..=MAX_DELTA).contains(&de) {
                                    w_mag
                                } else {
                                    0
                                };
                                if res_mag > 0 {
                                    err_buckets[exp as usize] += res_mag * res_mag;
                                }
                            }
                        }
                    }

                    base_col += TILE_COLS;
                }
                acc
            },
        )
        .reduce(
            || Box::new(([0u128; 256], [0u128; 256])),
            |mut acc, part| {
                for e in 0..256usize {
                    acc.0[e] += part.0[e];
                    acc.1[e] += part.1[e];
                }
                acc
            },
        );
    *boxed
}

/// Compute exact pure-integer base-4 bucketed `BitNest-1R` `noUp_G2` Draft squared error
/// `sum (W - W_draft_q6)^2` and weight norm `||W||_2^2` for a `[row_count, col_count]` `BF16`
/// matrix under `shifts` (`0` floats, `u128` exact arithmetic).
///
/// Both `err_buckets[bucket_idx]` and `weight_sq_buckets[bucket_idx]` are scaled in exact common
/// dyadic units of `4^(bucket_idx - 139)`:
/// - Full normal weight `(128 + mantissa7) * 2^(raw_exp - 134)` equals
///   `((128 + mantissa7) << 5) * 2^(raw_exp - 139)` in bucket `raw_exp`.
/// - Inline `0 <= delta <= 5` Draft residual `|weight_signed - (draft_q6 << 8)| * 2^(raw_exp + delta - 139)`
///   lands in bucket `raw_exp + delta` (overflow `raw_exp + delta > 255` shifts left into bucket `255`).
/// - Out-of-window (`delta < 0` or `delta >= 6`, where `draft_q6 == 0`) contributes full weight squared.
fn bitnest1r_draft_error_buckets_bf16(
    weights_bf16: &[u16],
    row_count: usize,
    col_count: usize,
    shifts: &[i8],
) -> ([u128; 256], [u128; 256]) {
    if row_count == 0 || col_count == 0 {
        return ([0u128; 256], [0u128; 256]);
    }
    let num_blk64 = ceil_div(col_count, TILE_COLS);
    let group_k_blocks = resolve_codec_group_k_blocks(num_blk64 as u32) as usize;
    let group_cols = group_k_blocks * TILE_COLS;

    let boxed = (0..row_count)
        .into_par_iter()
        .fold(
            || Box::new(([0u128; 256], [0u128; 256])),
            |mut acc, row_idx| {
                let (ref mut err_buckets, ref mut weight_sq_buckets) = *acc;
                let row_slice = &weights_bf16[row_idx * col_count..(row_idx + 1) * col_count];
                let mut group_start_col = 0usize;
                while group_start_col < col_count {
                    let group_end_col = (group_start_col + group_cols).min(col_count);
                    let mut max_shifted_exp = i32::MIN;
                    for col_idx in group_start_col..group_end_col {
                        let raw_bits = row_slice[col_idx];
                        let (_, raw_exp, _) = bf16_unpack(raw_bits);
                        if (1..=254).contains(&raw_exp) {
                            let col_shift = if shifts.is_empty() {
                                0i32
                            } else {
                                shifts[col_idx] as i32
                            };
                            let shifted_exp = (raw_exp as i32) - col_shift;
                            if shifted_exp > max_shifted_exp {
                                max_shifted_exp = shifted_exp;
                            }
                        }
                    }

                    if max_shifted_exp != i32::MIN {
                        let anchor_exp = max_shifted_exp.clamp(-8, 247);
                        for col_idx in group_start_col..group_end_col {
                            let raw_bits = row_slice[col_idx];
                            let (sign_bit, raw_exp, mantissa7) = bf16_unpack(raw_bits);
                            if (1..=254).contains(&raw_exp) {
                                let weight_mag_x32 = ((128u32 + (mantissa7 as u32)) << 5) as u128;
                                let weight_sq = weight_mag_x32 * weight_mag_x32;
                                weight_sq_buckets[raw_exp as usize] += weight_sq;

                                let col_shift = if shifts.is_empty() {
                                    0i32
                                } else {
                                    shifts[col_idx] as i32
                                };
                                let delta = anchor_exp - ((raw_exp as i32) - col_shift);
                                if (0..=5).contains(&delta) {
                                    let shifted_mag =
                                        ((128u32 + (mantissa7 as u32)) << (5 - delta) as u32) as i32;
                                    let weight_signed = if sign_bit != 0 {
                                        -shifted_mag
                                    } else {
                                        shifted_mag
                                    };
                                    let draft_q6 = (weight_signed + 128) >> 8;
                                    let local_abs_res =
                                        (weight_signed - (draft_q6 << 8)).unsigned_abs() as u128;
                                    if local_abs_res > 0 {
                                        let bucket_exp = (raw_exp as usize) + (delta as usize);
                                        if bucket_exp <= 255 {
                                            err_buckets[bucket_exp] +=
                                                local_abs_res * local_abs_res;
                                        } else {
                                            let extra_shift = (bucket_exp - 255) as u32;
                                            let scaled_res = local_abs_res << extra_shift;
                                            err_buckets[255] += scaled_res * scaled_res;
                                        }
                                    }
                                } else {
                                    err_buckets[raw_exp as usize] += weight_sq;
                                }
                            }
                        }
                    }

                    group_start_col = group_end_col;
                }
                acc
            },
        )
        .reduce(
            || Box::new(([0u128; 256], [0u128; 256])),
            |mut acc, part| {
                for bucket_idx in 0..256usize {
                    acc.0[bucket_idx] += part.0[bucket_idx];
                    acc.1[bucket_idx] += part.1[bucket_idx];
                }
                acc
            },
        );
    *boxed
}

/// Compute exact pure-integer base-4 bucketed `SubtractiveSevenOctave` (`FormatId = 10`) Draft
/// squared error `sum (W - W_draft_qr)^2` and weight norm `||W||_2^2` for a `[row_count, col_count]`
/// `BF16` matrix under `shifts` (`0` floats, `u128` exact arithmetic).
///
/// Both `err_buckets[bucket_idx]` and `weight_sq_buckets[bucket_idx]` are scaled in exact common
/// dyadic units of `4^(bucket_idx - 140)`:
/// - Full normal weight `(128 + mantissa7) * 2^(raw_exp - 134)` equals
///   `((128 + mantissa7) << 6) * 2^(raw_exp - 140)` in bucket `raw_exp`.
/// - Inline Band-1 (`delta in 0..=6` or `delta in 7..=13` with trailing-zero alignment) Draft
///   residual `|magnitude - (rounded_quotient << 9)| * 2^(raw_exp + delta - 140)` lands in bucket
///   `raw_exp + delta` (overflow `> 255` shifts left into bucket `255`).
/// - Out-of-Band-1 (`Band 2+`, where Draft encodes `0`) contributes full weight squared.
fn subtractive_seven_octave_draft_error_buckets_bf16(
    weights_bf16: &[u16],
    row_count: usize,
    col_count: usize,
    shifts: &[i8],
) -> ([u128; 256], [u128; 256]) {
    if row_count == 0 || col_count == 0 {
        return ([0u128; 256], [0u128; 256]);
    }
    let num_blk64 = ceil_div(col_count, TILE_COLS);
    let group_k_blocks = if num_blk64 >= 2 { 2usize } else { 1usize };
    let group_cols = group_k_blocks * TILE_COLS;

    let boxed = (0..row_count)
        .into_par_iter()
        .fold(
            || Box::new(([0u128; 256], [0u128; 256])),
            |mut acc, row_idx| {
                let (ref mut err_buckets, ref mut weight_sq_buckets) = *acc;
                let row_slice = &weights_bf16[row_idx * col_count..(row_idx + 1) * col_count];
                let mut group_start_col = 0usize;
                while group_start_col < col_count {
                    let group_end_col = (group_start_col + group_cols).min(col_count);
                    let mut max_shifted_exp = i32::MIN;
                    for col_idx in group_start_col..group_end_col {
                        let (_, raw_exp, _) = bf16_unpack(row_slice[col_idx]);
                        if (1..=254).contains(&raw_exp) {
                            let col_shift = if shifts.is_empty() {
                                0i32
                            } else {
                                shifts[col_idx] as i32
                            };
                            let shifted_exp = (raw_exp as i32) - col_shift;
                            if shifted_exp > max_shifted_exp {
                                max_shifted_exp = shifted_exp;
                            }
                        }
                    }

                    if max_shifted_exp != i32::MIN {
                        let anchor_exp = max_shifted_exp.clamp(0, 254);
                        for col_idx in group_start_col..group_end_col {
                            let (_, raw_exp, mantissa7) = bf16_unpack(row_slice[col_idx]);
                            if (1..=254).contains(&raw_exp) {
                                let full_sig = 128u32 + (mantissa7 as u32);
                                let weight_mag_x64 = (full_sig << 6) as u128;
                                let weight_sq = weight_mag_x64 * weight_mag_x64;
                                weight_sq_buckets[raw_exp as usize] += weight_sq;

                                let col_shift = if shifts.is_empty() {
                                    0i32
                                } else {
                                    shifts[col_idx] as i32
                                };
                                let delta = anchor_exp - ((raw_exp as i32) - col_shift);
                                let band1_mag = if (0..=6).contains(&delta) {
                                    Some(full_sig << (6 - delta) as u32)
                                } else if (7..=13).contains(&delta)
                                    && (full_sig.trailing_zeros() as i32) >= (delta - 6)
                                {
                                    Some(full_sig >> (delta - 6) as u32)
                                } else {
                                    None
                                };
                                if let Some(magnitude) = band1_mag {
                                    let rounded_quotient = (magnitude + 256) >> 9;
                                    let local_abs_res = ((magnitude as i32)
                                        - ((rounded_quotient as i32) << 9))
                                        .unsigned_abs()
                                        as u128;
                                    if local_abs_res > 0 {
                                        let bucket_exp = (raw_exp as usize) + (delta as usize);
                                        if bucket_exp <= 255 {
                                            err_buckets[bucket_exp] +=
                                                local_abs_res * local_abs_res;
                                        } else {
                                            let extra_shift = (bucket_exp - 255) as u32;
                                            let scaled_res = local_abs_res << extra_shift;
                                            err_buckets[255] += scaled_res * scaled_res;
                                        }
                                    }
                                } else {
                                    err_buckets[raw_exp as usize] += weight_sq;
                                }
                            }
                        }
                    }

                    group_start_col = group_end_col;
                }
                acc
            },
        )
        .reduce(
            || Box::new(([0u128; 256], [0u128; 256])),
            |mut acc, part| {
                for bucket_idx in 0..256usize {
                    acc.0[bucket_idx] += part.0[bucket_idx];
                    acc.1[bucket_idx] += part.1[bucket_idx];
                }
                acc
            },
        );
    *boxed
}

/// Pure-integer Split-Draft (`Format 1` / `Format 10`) acceptance gate: returns `true` iff `shifts`
/// preserves `blk64` Stage-A `B0_HI` window headroom (when `require_static_b0_headroom` is true)
/// AND keeps exact Draft squared error within `21/20` (`<= +5%`) of `zero_shift` OR within `1/128`
/// of `||W||_2^2` on every matrix.
pub fn mode_a_shift_preserves_draft_fidelity_for_format(
    matrices: &[(&[u16], usize)],
    k: usize,
    shifts: &[i8],
    require_static_b0_headroom: bool,
    format_id: FormatId,
) -> bool {
    if require_static_b0_headroom
        && !shift_respects_blk64_b0_headroom(shifts, MODE_A_MAX_BLK64_SHIFT_SPAN)
    {
        return false;
    }
    let use_subtractive = format_id == FormatId::Bf16SubtractiveSevenOctave;
    let use_bitnest_1r = !use_subtractive && bitnest_1r_env_enabled();
    for &(matrix_weights, row_count) in matrices {
        let (err_zero, weight_sq) = if use_subtractive {
            subtractive_seven_octave_draft_error_buckets_bf16(matrix_weights, row_count, k, &[])
        } else if use_bitnest_1r {
            bitnest1r_draft_error_buckets_bf16(matrix_weights, row_count, k, &[])
        } else {
            mode_a_draft_error_buckets_bf16(matrix_weights, row_count, k, &[])
        };
        let (err_cand, _) = if use_subtractive {
            subtractive_seven_octave_draft_error_buckets_bf16(matrix_weights, row_count, k, shifts)
        } else if use_bitnest_1r {
            bitnest1r_draft_error_buckets_bf16(matrix_weights, row_count, k, shifts)
        } else {
            mode_a_draft_error_buckets_bf16(matrix_weights, row_count, k, shifts)
        };
        let within_ratio = exact_base4_weighted_sum_le(
            MODE_A_DRAFT_ERR_NUM,
            &err_cand,
            MODE_A_DRAFT_ERR_DEN,
            &err_zero,
        );
        let within_plane_a_budget =
            exact_base4_weighted_sum_le(MODE_A_DRAFT_REL_INV, &err_cand, 1, &weight_sq);
        if !within_ratio && !within_plane_a_budget {
            return false;
        }
    }
    true
}

/// Gate and optionally span-cap a candidate Split-Draft `column_shift` (`Format 1` / `Format 10`)
/// so Stage-A `B0_HI` Draft headroom (`span <= 4`, falling back to `span <= 2`) and Draft squared
/// error remain preserved (`c217e46` + `SubtractiveSevenOctave`).
fn gate_and_cap_split_draft_shift(
    matrices: &[(&[u16], usize)],
    k: usize,
    cand: &mut [i8],
    format_id: FormatId,
    require_static_b0_headroom: bool,
) -> bool {
    let is_split_draft = matches!(
        format_id,
        FormatId::Bf16ChainedPopcount12OctSplitDraft | FormatId::Bf16SubtractiveSevenOctave
    );
    if !is_split_draft {
        return !cand.iter().all(|&s| s == 0);
    }
    if cand.iter().all(|&s| s == 0) {
        return false;
    }
    if mode_a_shift_preserves_draft_fidelity_for_format(
        matrices,
        k,
        cand,
        require_static_b0_headroom,
        format_id,
    ) {
        return true;
    }
    if format_id == FormatId::Bf16SubtractiveSevenOctave || bitnest_1r_env_enabled() {
        cap_blk64_column_shift_span(cand, 2);
        clamp_column_shifts_for_unbiased_anchor(matrices, k, cand);
        if !cand.iter().all(|&s| s == 0)
            && mode_a_shift_preserves_draft_fidelity_for_format(
                matrices,
                k,
                cand,
                require_static_b0_headroom,
                format_id,
            )
        {
            return true;
        }
    }
    false
}

/// Compute candidate `column_shift_i8[k] = clamp(p92_col_excess[k] - 1, -2, +6)`
/// across one or more row-stacked `[m_i, k]` BF16 matrices sharing input dimension `k`.
///
/// Row mode is the pure-integer modal exponent of each row (`hist` peak over normal exponents `1..=254`).
/// Cap `column_shift_i8` per `64`-column block so `max(blk) - min(blk) <= max_span`,
/// preserving Stage-A `B0_HI` Draft headroom while still shrinking outlier columns.
fn cap_blk64_column_shift_span(shifts: &mut [i8], max_span: i32) {
    let mut base_col = 0usize;
    while base_col < shifts.len() {
        let end_col = (base_col + TILE_COLS).min(shifts.len());
        let mut min_shift = i32::MAX;
        for &shift_val in &shifts[base_col..end_col] {
            min_shift = min_shift.min(shift_val as i32);
        }
        let max_allowed = min_shift + max_span;
        for shift_slot in &mut shifts[base_col..end_col] {
            if (*shift_slot as i32) > max_allowed {
                *shift_slot = max_allowed as i8;
            }
        }
        base_col = end_col;
    }
}

/// Clamp per-column exponent shifts in place so every finite non-zero weight satisfies
/// `effective_exp - column_shift <= 254`, guaranteeing zero overflow on unbiased `row_anchor_exp_u8 in [0..=254]`.
pub fn clamp_column_shifts_for_unbiased_anchor(
    matrices: &[(&[u16], usize)],
    col_count: usize,
    shifts: &mut [i8],
) {
    let limit_cols = col_count.min(shifts.len());
    shifts[..limit_cols]
        .par_iter_mut()
        .enumerate()
        .for_each(|(col_idx, shift_slot)| {
            let mut max_effective_exp = i32::MIN;
            for &(weights, row_count) in matrices {
                for row_idx in 0..row_count {
                    let (_, raw_exp, raw_mantissa) =
                        bf16_unpack(weights[row_idx * col_count + col_idx]);
                    if (1..=254).contains(&raw_exp) {
                        let eff_exp = raw_exp as i32;
                        if eff_exp > max_effective_exp {
                            max_effective_exp = eff_exp;
                        }
                    } else if raw_exp == 0 && raw_mantissa != 0 {
                        let msb_index = (15 - raw_mantissa.leading_zeros()) as i32;
                        let eff_exp = msb_index - 6;
                        if eff_exp > max_effective_exp {
                            max_effective_exp = eff_exp;
                        }
                    }
                }
            }
            if max_effective_exp != i32::MIN {
                let min_safe_shift = max_effective_exp - 254;
                if (*shift_slot as i32) < min_safe_shift {
                    *shift_slot = min_safe_shift.clamp(i8::MIN as i32, i8::MAX as i32) as i8;
                }
            }
        });
}

fn compute_candidate_column_shift_bf16_with_max_pos(
    matrices: &[(&[u16], usize)],
    k: usize,
    max_positive_shift: i32,
) -> Vec<i8> {
    if k == 0 || matrices.is_empty() {
        return Vec::new();
    }
    let total_rows: usize = matrices.iter().map(|&(_, m)| m).sum();
    if total_rows == 0 {
        return vec![0i8; k];
    }

    // Step 1: Compute per-row modal normal exponent across all stacked matrices.
    let mut row_modes: Vec<i32> = Vec::with_capacity(total_rows);
    let mut hist = [0u32; 256];
    for &(w, m) in matrices {
        for r in 0..m {
            hist.fill(0);
            let row_slice = &w[r * k..(r + 1) * k];
            for &raw in row_slice {
                let (_, exp, _) = bf16_unpack(raw);
                if (1..=254).contains(&exp) {
                    hist[exp as usize] += 1;
                }
            }
            let mut best_e = 127i32;
            let mut best_c = 0u32;
            for (e, &c) in hist.iter().enumerate() {
                if c > best_c {
                    best_c = c;
                    best_e = e as i32;
                }
            }
            row_modes.push(best_e);
        }
    }

    // Step 2: For each column k, compute p92 of (exp[r, k] - row_mode[r]) in [-255..+255].
    let mut shifts = vec![0i8; k];
    let mut diff_hist = [0u32; 512]; // index = diff + 256
    for col in 0..k {
        diff_hist.fill(0);
        let mut count = 0u32;
        let mut r_global = 0usize;
        for &(w, m) in matrices {
            for r in 0..m {
                let (_, exp, _) = bf16_unpack(w[r * k + col]);
                if (1..=254).contains(&exp) {
                    let diff = (exp as i32) - row_modes[r_global];
                    let idx = (diff + 256).clamp(0, 511) as usize;
                    diff_hist[idx] += 1;
                    count += 1;
                }
                r_global += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let target_p92 = (count * 92) / 100;
        let mut acc = 0u32;
        let mut p92_excess = 0i32;
        for (idx, &c) in diff_hist.iter().enumerate() {
            acc += c;
            if acc > target_p92 {
                p92_excess = (idx as i32) - 256;
                break;
            }
        }
        shifts[col] = (p92_excess - 1).clamp(-2, max_positive_shift) as i8;
    }

    clamp_column_shifts_for_unbiased_anchor(matrices, k, &mut shifts);
    shifts
}

pub fn compute_candidate_column_shift_bf16(matrices: &[(&[u16], usize)], k: usize) -> Vec<i8> {
    let max_positive_shift =
        if bitnest_1r_env_enabled() || subtractive_seven_octave_env_enabled() {
            8
        } else {
            6
        };
    compute_candidate_column_shift_bf16_with_max_pos(matrices, k, max_positive_shift)
}

/// Helper: total `256 B`-aligned payload bytes of encoding `w [m, k]` with given `shift`.
fn encoded_aligned_bytes(
    w: &[u16],
    m: usize,
    k: usize,
    shift: &[i8],
    opts: Bf16EncodeOptions,
) -> Result<usize, String> {
    let mut o = opts;
    o.has_column_shift = !shift.is_empty();
    let enc = encode_bf16_tensor(w, 1, m, k, shift, o)?;
    let mut total = align_up_256(enc.buf1_u32.len() * 4);
    if let Some(ref b2) = enc.buf2_u32 {
        total += align_up_256(b2.len() * 4);
    }
    Ok(total)
}

/// Strict 2-candidate sibling rule for `{Gate, Up}` (or standalone single matrix):
/// returns `Some(shared_shift)` iff total aligned bytes (including `align_256(k_pad)`)
/// strictly shrink compared to `zero_shift` AND pass calibration activation `B1`-window firing +
/// `PosRat10fs` latency (`D-12`, `NEXT_GEN_LOSSLESS_IMPLEMENTATION_PLAN.md` §1.2).
pub fn select_two_way_shared_shift_bf16(
    matrices: &[(&[u16], usize)],
    k: usize,
    opts: Bf16EncodeOptions,
    profile: &RooflineProfile,
) -> Result<Option<Vec<i8>>, String> {
    select_two_way_shared_shift_bf16_with_calib(matrices, k, opts, profile, None)
}

/// Strict 2-candidate sibling rule with optional pure-integer calibration activation exponents
/// (`NEXT_GEN_LOSSLESS_IMPLEMENTATION_PLAN.md` §1.2, `RED_TEAM_PASS1_FINDINGS.md` M3).
pub fn select_two_way_shared_shift_bf16_with_calib(
    matrices: &[(&[u16], usize)],
    k: usize,
    opts: Bf16EncodeOptions,
    profile: &RooflineProfile,
    calib_act: Option<&CalibrationActExponents<'_>>,
) -> Result<Option<Vec<i8>>, String> {
    let max_pos = if opts.format_id == FormatId::Bf16SubtractiveSevenOctave
        || bitnest_1r_env_enabled()
        || subtractive_seven_octave_env_enabled()
    {
        8
    } else {
        6
    };
    let mut cand = compute_candidate_column_shift_bf16_with_max_pos(matrices, k, max_pos);
    if !gate_and_cap_split_draft_shift(matrices, k, &mut cand, opts.format_id, calib_act.is_none())
    {
        return Ok(None);
    }
    let k_pad = ceil_div(k, TILE_COLS) * TILE_COLS;
    let shift_bytes = align_up_256(ceil_div(k_pad, 4) * 4);

    let mut bytes_zero = 0usize;
    let mut bytes_shared = shift_bytes;
    for &(w, m) in matrices {
        bytes_zero += encoded_aligned_bytes(w, m, k, &[], opts)?;
        bytes_shared += encoded_aligned_bytes(w, m, k, &cand, opts)?;
    }
    let (extra_b1, total_blocks) = match calib_act {
        Some(c) => {
            let (b1_z, tot) = count_b1_firing_blocks(c, &[]);
            let (b1_c, _) = count_b1_firing_blocks(c, &cand);
            (b1_c.saturating_sub(b1_z), tot)
        }
        None => (0, 0),
    };
    let lat_shared = calib_b1_adjusted_latency_10fs(profile, bytes_shared, extra_b1, total_blocks);
    let lat_zero = profile.bytes_to_latency_10fs(bytes_zero);
    if bytes_shared < bytes_zero && lat_shared.lt(lat_zero) {
        Ok(Some(cand))
    } else {
        Ok(None)
    }
}

/// Strict 2-candidate sibling rule for 3D `[E, M, K]` MoE `{gate, up}` (or fused `gate_up_proj`)
/// slabs: tests `zero_shift` vs. ONE joint `shared_shift[K]` across all `E` experts and roles,
/// guaranteeing `1` Stage-A launch per MoE layer (`D-12`, `§1.2`).
pub fn select_two_way_shared_shift_bf16_3d(
    slabs: &[(&[u16], usize, usize)], // (weights_u16, num_experts, m)
    k: usize,
    opts: Bf16EncodeOptions,
    profile: &RooflineProfile,
) -> Result<Option<Vec<i8>>, String> {
    select_two_way_shared_shift_bf16_3d_with_calib(slabs, k, opts, profile, None)
}

/// 3D `[E, M, K]` MoE 2-candidate sibling shift selector with optional calibration activation `B1` gate.
pub fn select_two_way_shared_shift_bf16_3d_with_calib(
    slabs: &[(&[u16], usize, usize)], // (weights_u16, num_experts, m)
    k: usize,
    opts: Bf16EncodeOptions,
    profile: &RooflineProfile,
    calib_act: Option<&CalibrationActExponents<'_>>,
) -> Result<Option<Vec<i8>>, String> {
    let stacked: Vec<(&[u16], usize)> = slabs.iter().map(|&(w, e, m)| (w, e * m)).collect();
    let max_pos = if opts.format_id == FormatId::Bf16SubtractiveSevenOctave
        || bitnest_1r_env_enabled()
        || subtractive_seven_octave_env_enabled()
    {
        8
    } else {
        6
    };
    let mut cand = compute_candidate_column_shift_bf16_with_max_pos(&stacked, k, max_pos);
    if !gate_and_cap_split_draft_shift(&stacked, k, &mut cand, opts.format_id, calib_act.is_none())
    {
        return Ok(None);
    }
    let k_pad = ceil_div(k, TILE_COLS) * TILE_COLS;
    let shift_bytes = align_up_256(ceil_div(k_pad, 4) * 4);

    let mut bytes_zero = 0usize;
    let mut bytes_shared = shift_bytes;
    for &(w, e, m) in slabs {
        let mut o0 = opts;
        o0.has_column_shift = false;
        let enc0 = encode_bf16_tensor(w, e, m, k, &[], o0)?;
        bytes_zero += align_up_256(enc0.buf1_u32.len() * 4);
        if let Some(ref b2) = enc0.buf2_u32 {
            bytes_zero += align_up_256(b2.len() * 4);
        }

        let mut o1 = opts;
        o1.has_column_shift = true;
        let enc1 = encode_bf16_tensor(w, e, m, k, &cand, o1)?;
        bytes_shared += align_up_256(enc1.buf1_u32.len() * 4);
        if let Some(ref b2) = enc1.buf2_u32 {
            bytes_shared += align_up_256(b2.len() * 4);
        }
    }
    let (extra_b1, total_blocks) = match calib_act {
        Some(c) => {
            let (b1_z, tot) = count_b1_firing_blocks(c, &[]);
            let (b1_c, _) = count_b1_firing_blocks(c, &cand);
            (b1_c.saturating_sub(b1_z), tot)
        }
        None => (0, 0),
    };
    let lat_shared = calib_b1_adjusted_latency_10fs(profile, bytes_shared, extra_b1, total_blocks);
    let lat_zero = profile.bytes_to_latency_10fs(bytes_zero);
    if bytes_shared < bytes_zero && lat_shared.lt(lat_zero) {
        Ok(Some(cand))
    } else {
        Ok(None)
    }
}

/// Selected `{Q, K, V}` sibling shift configuration under the locked 3-way rule.
#[derive(Debug, Clone)]
pub enum QkvShiftSelection {
    ZeroShift,
    JointQkv(Vec<i8>),
    SplitQkOnly(Vec<i8>),
}

/// Data-driven 3-way rule for `{Q, K, V}`:
/// - `(a)` `zero_shift` (`1` Stage-A)
/// - `(b)` ONE joint `{Q,K,V}` `shared_shift` (`1` Stage-A)
/// - `(c)` `{Q,K}` `shared_shift` + `{V}` `zero_shift` (`2` Stage-As — never `3`), selected
///   ONLY if it saves `> 0.15 bpw` over `(b)` AND passes `PosRat10fs` against the extra Stage-A launch.
pub fn select_qkv_three_way_shift_bf16(
    q: (&[u16], usize),
    k_proj: (&[u16], usize),
    v: (&[u16], usize),
    k: usize,
    opts: Bf16EncodeOptions,
    profile: &RooflineProfile,
) -> Result<QkvShiftSelection, String> {
    select_qkv_three_way_shift_bf16_with_calib(q, k_proj, v, k, opts, profile, None)
}

/// Data-driven 3-way `{Q, K, V}` shift selector with optional calibration activation `B1` gate.
pub fn select_qkv_three_way_shift_bf16_with_calib(
    q: (&[u16], usize),
    k_proj: (&[u16], usize),
    v: (&[u16], usize),
    k: usize,
    opts: Bf16EncodeOptions,
    profile: &RooflineProfile,
    calib_act: Option<&CalibrationActExponents<'_>>,
) -> Result<QkvShiftSelection, String> {
    let max_pos = if opts.format_id == FormatId::Bf16SubtractiveSevenOctave
        || bitnest_1r_env_enabled()
        || subtractive_seven_octave_env_enabled()
    {
        8
    } else {
        6
    };
    let k_pad = ceil_div(k, TILE_COLS) * TILE_COLS;
    let shift_bytes = align_up_256(ceil_div(k_pad, 4) * 4);

    let b_q0 = encoded_aligned_bytes(q.0, q.1, k, &[], opts)?;
    let b_k0 = encoded_aligned_bytes(k_proj.0, k_proj.1, k, &[], opts)?;
    let b_v0 = encoded_aligned_bytes(v.0, v.1, k, &[], opts)?;
    let total_a = b_q0 + b_k0 + b_v0;
    let lat_a = profile.bytes_to_latency_10fs(total_a);

    let (b1_zero, total_blocks) = match calib_act {
        Some(c) => count_b1_firing_blocks(c, &[]),
        None => (0, 0),
    };

    let mut joint_qkv = compute_candidate_column_shift_bf16_with_max_pos(&[q, k_proj, v], k, max_pos);
    let joint_qkv_allowed = gate_and_cap_split_draft_shift(
        &[q, k_proj, v],
        k,
        &mut joint_qkv,
        opts.format_id,
        calib_act.is_none(),
    );
    let (total_b, lat_b, joint_qkv_beats_a) = if !joint_qkv_allowed {
        (total_a, lat_a, false)
    } else {
        let tb = shift_bytes
            + encoded_aligned_bytes(q.0, q.1, k, &joint_qkv, opts)?
            + encoded_aligned_bytes(k_proj.0, k_proj.1, k, &joint_qkv, opts)?
            + encoded_aligned_bytes(v.0, v.1, k, &joint_qkv, opts)?;
        let extra_b1_b = match calib_act {
            Some(c) => count_b1_firing_blocks(c, &joint_qkv).0.saturating_sub(b1_zero),
            None => 0,
        };
        let lb = calib_b1_adjusted_latency_10fs(profile, tb, extra_b1_b, total_blocks);
        (tb, lb, tb < total_a && lb.lt(lat_a))
    };

    let (best_1stage_bytes, lat_best1) = if joint_qkv_beats_a {
        (total_b, lat_b)
    } else {
        (total_a, lat_a)
    };

    // Candidate (c): {Q, K} shared shift + {V} zero shift.
    let mut qk_shift = compute_candidate_column_shift_bf16_with_max_pos(&[q, k_proj], k, max_pos);
    let qk_shift_allowed = gate_and_cap_split_draft_shift(
        &[q, k_proj],
        k,
        &mut qk_shift,
        opts.format_id,
        calib_act.is_none(),
    );
    if qk_shift_allowed {
        let total_c = shift_bytes
            + encoded_aligned_bytes(q.0, q.1, k, &qk_shift, opts)?
            + encoded_aligned_bytes(k_proj.0, k_proj.1, k, &qk_shift, opts)?
            + b_v0;
        let total_weights = (q.1 + k_proj.1 + v.1) * k;
        // Exact pure-integer > 0.15 bpw check:
        // (best_1stage_bytes - total_c) * 8 * 100 > 15 * total_weights
        if total_c < best_1stage_bytes
            && ((best_1stage_bytes - total_c) as u128) * 800 > (total_weights as u128) * 15
        {
            // Splitting `{Q, K, V}` into `{Q, K}` + `{V}` incurs an extra Stage-A launch, 3 extra
            // GPU barriers, and a separate low-M `V` pass (~24 us = 16x `stage_a_launch_10fs`),
            // so select `SplitQkOnly` only when its DRAM byte savings strictly beat that runtime cost.
            let extra_b1_c = match calib_act {
                Some(c) => count_b1_firing_blocks(c, &qk_shift).0.saturating_sub(b1_zero),
                None => 0,
            };
            let lat_c = calib_b1_adjusted_latency_10fs(profile, total_c, extra_b1_c, total_blocks)
                .add(PosRat10fs::new(
                    profile.stage_a_launch_10fs.saturating_mul(16),
                    1,
                ));
            if lat_c.lt(lat_best1) {
                return Ok(QkvShiftSelection::SplitQkOnly(qk_shift));
            }
        }
    }

    if joint_qkv_beats_a {
        Ok(QkvShiftSelection::JointQkv(joint_qkv))
    } else {
        Ok(QkvShiftSelection::ZeroShift)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_codec::anchor_and_pack::decode_bf16_tensor;
    use crate::next_gen_codec::binary_format::{bf16_pack, u16_slice_to_le_bytes};
    use crate::next_gen_codec::quantize_model::{quantize_loaded_safetensors, QuantizeConfig};
    use crate::next_gen_codec::safetensors_io::{
        encode_aligned_safetensors_bytes, LoadedSafetensors, OutputTensor,
    };
    use crate::next_gen_codec::verify_lossless::verify_loaded_pair;
    use std::collections::BTreeMap;

    #[test]
    fn test_exact_base4_weighted_sum_le_and_blk64_headroom() {
        let mut lhs = [0u128; 256];
        let mut rhs = [0u128; 256];
        // lhs = 21 * 4^120, rhs = 20 * 4^120 -> 20 * lhs == 21 * rhs (exact tie -> true).
        lhs[120] = 21;
        rhs[120] = 20;
        assert!(exact_base4_weighted_sum_le(20, &lhs, 21, &rhs));
        // Add +1 at lower exponent 119 -> strictly greater -> false.
        lhs[119] = 1;
        assert!(!exact_base4_weighted_sum_le(20, &lhs, 21, &rhs));
        // Cross-exponent carry: 4 * 4^119 == 1 * 4^120.
        let mut c_lhs = [0u128; 256];
        let mut c_rhs = [0u128; 256];
        c_lhs[119] = 4;
        c_rhs[120] = 1;
        assert!(exact_base4_weighted_sum_le(1, &c_lhs, 1, &c_rhs));
        assert!(exact_base4_weighted_sum_le(1, &c_rhs, 1, &c_lhs));

        // blk64 B0 headroom gate: span <= 4 passes, span == 5 fails.
        let mut sh = vec![0i8; 128];
        sh[3] = 2;
        sh[19] = -2;
        assert!(shift_respects_blk64_b0_headroom(&sh, MODE_A_MAX_BLK64_SHIFT_SPAN));
        sh[65] = 4;
        sh[90] = -1; // span = 5 in second blk64
        assert!(!shift_respects_blk64_b0_headroom(&sh, MODE_A_MAX_BLK64_SHIFT_SPAN));
    }

    #[test]
    fn test_calibration_b1_window_firing_posrat10fs_gate() {
        let m = 256usize;
        let k = 128usize;
        let mode_a_opts = Bf16EncodeOptions {
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: false,
        };
        let profile = RooflineProfile::default();

        // Shared column spikes (+4 octaves above mode 126 -> shift = +3 on spike cols, -1/0 on rest).
        let mut w_gate = vec![0u16; m * k];
        let mut w_up = vec![0u16; m * k];
        for r in 0..m {
            for c in 0..k {
                let is_spike = (c % 16) == 5;
                let exp = if is_spike {
                    130u16
                } else if (c % 4) == 0 {
                    127u16
                } else {
                    126u16
                };
                let mant = ((r * 7 + c * 13) & 0x7F) as u16;
                let sign = ((r + c) & 1) as u16;
                w_gate[r * k + c] = bf16_pack(sign, exp, mant);
                w_up[r * k + c] = bf16_pack(sign ^ 1, exp, (mant ^ 0x35) & 0x7F);
            }
        }

        // Calibration A (hostile activations): spike cols ALREADY have high activation exponent
        // (131) while non-spike cols have 125 (span = 6 < 8 -> 0 B1 blocks at zero_shift).
        // Adding s_k = +3 on spike cols & -1 on non-spike cols pushes span to (131+3)-(125-1) = 10 >= 8
        // -> 100% B1 firing -> PosRat10fs MUST REJECT!
        let mut bad_exps = vec![125i16; 4 * k];
        for s in 0..4 {
            for c in 0..k {
                if (c % 16) == 5 {
                    bad_exps[s * k + c] = 131;
                }
            }
        }
        let calib_bad = CalibrationActExponents {
            biased_exps: &bad_exps,
            num_samples: 4,
            k,
        };
        let (b1_z_bad, tot_bad) = count_b1_firing_blocks(&calib_bad, &[]);
        assert_eq!(b1_z_bad, 0);
        assert_eq!(tot_bad, 8);
        let sel_bad = select_two_way_shared_shift_bf16_with_calib(
            &[(&w_gate, m), (&w_up, m)],
            k,
            mode_a_opts,
            &profile,
            Some(&calib_bad),
        )
        .expect("calib_bad selection should succeed");
        assert!(
            sel_bad.is_none(),
            "calibration B1 firing explosion must reject shift under PosRat10fs"
        );

        // Calibration B (aligned activations): spike cols have LOWER activation exponent (122)
        // vs non-spike (127), so +3 shift pulls them UP to 125 (span 127-125 = 2 < 8 -> 0 B1 firing)
        // -> PosRat10fs MUST ACCEPT!
        let mut good_exps = vec![127i16; 4 * k];
        for s in 0..4 {
            for c in 0..k {
                if (c % 16) == 5 {
                    good_exps[s * k + c] = 122;
                }
            }
        }
        let calib_good = CalibrationActExponents {
            biased_exps: &good_exps,
            num_samples: 4,
            k,
        };
        let sel_good = select_two_way_shared_shift_bf16_with_calib(
            &[(&w_gate, m), (&w_up, m)],
            k,
            mode_a_opts,
            &profile,
            Some(&calib_good),
        )
        .expect("calib_good selection should succeed");
        assert!(
            sel_good.is_some(),
            "calibration activations with 0 extra B1 firing must accept byte-shrinking Mode-A shift"
        );
    }

    #[test]
    fn test_mode_a_column_shift_gate_accepts_clean_shared_spike_and_rejects_destructive_asymmetry() {
        let m = 256usize;
        let k = 128usize;
        let mode_a_opts = Bf16EncodeOptions {
            format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: false,
        };
        let profile = RooflineProfile::default();

        // Case 1: Clean shared column spikes (spike cols at exp=128 -> p92=+2 -> shift=+1;
        // non-spike cols 80% exp=126 + 20% exp=124 -> p92=0 -> shift=-1; blk64 span = 2 <= 2,
        // preserving 6-octave Qwen3-8B B0 headroom). Without shift, anchor=128 pushes 124 into
        // delta=4 (4 tail bits + dropped in Draft); with shift, 128-1=127, 126+1=127, 124+1=125
        // land 100% in delta in {1,3} (0 tail bits, Draft error improves, bytes shrink) -> ACCEPTED!
        let mut clean_gate = vec![0u16; m * k];
        let mut clean_up = vec![0u16; m * k];
        for r in 0..m {
            for c in 0..k {
                let is_spike = (c % 8) == 5;
                let exp = if is_spike {
                    128u16
                } else if ((r + c) % 5) == 0 {
                    124u16
                } else {
                    126u16
                };
                let mant = ((r * 7 + c * 13) & 0x7F) as u16;
                let sign = ((r + c) & 1) as u16;
                clean_gate[r * k + c] = bf16_pack(sign, exp, mant);
                clean_up[r * k + c] = bf16_pack(sign ^ 1, exp, (mant ^ 0x35) & 0x7F);
            }
        }
        let sel_clean = select_two_way_shared_shift_bf16(
            &[(&clean_gate, m), (&clean_up, m)],
            k,
            mode_a_opts,
            &profile,
        )
        .expect("clean Mode-A shift selection should succeed");
        let sh = sel_clean.expect("Mode-A must accept clean shared column spike");
        assert!(sh.iter().any(|&v| v > 0));
        assert!(shift_respects_blk64_b0_headroom(&sh, MODE_A_MAX_BLK64_SHIFT_SPAN));

        // Verify 100% bit-exact lossless round-trip of Mode-A Format 1 with selected column_shift.
        let mut enc_opts = mode_a_opts;
        enc_opts.has_column_shift = true;
        let enc = encode_bf16_tensor(&clean_gate, 1, m, k, &sh, enc_opts)
            .expect("Mode-A encode with shift");
        let dec = decode_bf16_tensor(&enc.buf1_u32, enc.buf2_u32.as_deref(), &sh)
            .expect("Mode-A decode with shift");
        assert_eq!(dec, clean_gate);

        // Case 2: Destructive asymmetric spike (gate has +7 octave spike in 4 cols, up is flat):
        // p92 across stacked rows produces shift > 0 that drops normal up_proj weights into Tier-2
        // and/or violates blk64 span > 4 -> REJECTED on Mode-A!
        let mut asym_gate = vec![0u16; m * k];
        let mut asym_up = vec![0u16; m * k];
        for r in 0..m {
            for c in 0..k {
                let is_spike = c < 8;
                let exp_g = if is_spike { 134u16 } else { 126u16 };
                let exp_u = 126u16;
                let mant = ((r * 11 + c * 5) & 0x7F) as u16;
                asym_gate[r * k + c] = bf16_pack((r & 1) as u16, exp_g, mant);
                asym_up[r * k + c] = bf16_pack(((r + c) & 1) as u16, exp_u, mant);
            }
        }
        let sel_asym = select_two_way_shared_shift_bf16(
            &[(&asym_gate, m), (&asym_up, m)],
            k,
            mode_a_opts,
            &profile,
        )
        .expect("asymmetric Mode-A shift selection should succeed");
        assert!(
            sel_asym.is_none(),
            "Mode-A must reject destructive asymmetric spike that degrades sibling Draft fidelity"
        );
    }

    #[test]
    fn test_standalone_embed_and_lm_head_column_shift_end_to_end_lossless() {
        let vocab = 256usize;
        let k = 128usize;
        let mut embed = vec![0u16; vocab * k];
        let mut head = vec![0u16; vocab * k];
        for r in 0..vocab {
            for c in 0..k {
                let is_spike = (c % 16) == 3;
                let exp = if is_spike {
                    131u16
                } else if (c & 1) == 0 {
                    126u16
                } else {
                    125u16
                };
                let mant = ((r * 3 + c * 17) & 0x7F) as u16;
                embed[r * k + c] = bf16_pack((r & 1) as u16, exp, mant);
                head[r * k + c] = bf16_pack(((r + c) & 1) as u16, exp, (mant ^ 0x2A) & 0x7F);
            }
        }
        let orig_bytes = encode_aligned_safetensors_bytes(
            &BTreeMap::new(),
            &[
                OutputTensor {
                    name: "model.embed_tokens.weight".to_string(),
                    dtype: "BF16".to_string(),
                    shape: vec![vocab, k],
                    data: u16_slice_to_le_bytes(&embed),
                },
                OutputTensor {
                    name: "lm_head.weight".to_string(),
                    dtype: "BF16".to_string(),
                    shape: vec![vocab, k],
                    data: u16_slice_to_le_bytes(&head),
                },
            ],
        )
        .expect("encode original safetensors");
        let loaded_orig = LoadedSafetensors::from_bytes(orig_bytes).expect("parse original");
        let mut cfg = QuantizeConfig::default();
        cfg.enable_column_shift = true;
        // Zero launch overhead for this tiny 64 KiB synthetic fixture so roofline accepts compression.
        cfg.roofline.stage_a_launch_10fs = 0;
        let (quant_bytes, _summary) =
            quantize_loaded_safetensors(&loaded_orig, &cfg).expect("quantize");
        let loaded_quant = LoadedSafetensors::from_bytes(quant_bytes).expect("parse quantized");
        assert!(
            loaded_quant
                .tensors
                .contains_key("model.embed_tokens.weight.column_shift_u32"),
            "untied embed_tokens must emit column_shift_u32 when column spikes shrink bytes"
        );
        assert!(
            loaded_quant
                .tensors
                .contains_key("lm_head.weight.column_shift_u32"),
            "untied lm_head must emit column_shift_u32 when column spikes shrink bytes"
        );
        let report = verify_loaded_pair(&loaded_orig, &loaded_quant).expect("verify lossless");
        assert!(report.outcome_lossless_match);
    }

    #[test]
    fn test_bitnest1r_draft_error_buckets_exact() {
        // 1 row x 128 cols: exact multiples of 256 (mantissa=0 at delta=0 -> z=4096=256*16) have
        // zero Draft error, while an out-of-window spike (delta=6) contributes full weight squared.
        let row_count = 1usize;
        let col_count = 128usize;
        let mut weights = vec![bf16_pack(0, 130, 0); col_count];
        let (err_exact, weight_sq_exact) =
            bitnest1r_draft_error_buckets_bf16(&weights, row_count, col_count, &[]);
        assert!(
            err_exact.iter().all(|&bucket| bucket == 0),
            "exact 256*k weights must have zero BitNest-1R Draft error"
        );
        assert_eq!(weight_sq_exact[130], (col_count as u128) * 4096u128 * 4096u128);

        // Add one column with exp=136 (+6 octaves above 130): without column_shift, all 127
        // remaining columns fall to delta=6 (out-of-window -> huge error); with shift=+6 on col 0,
        // shifted_exp is 130 everywhere -> zero error!
        weights[0] = bf16_pack(0, 136, 0);
        let mut shifts = vec![0i8; col_count];
        shifts[0] = 6;
        let (err_unshifted, _) =
            bitnest1r_draft_error_buckets_bf16(&weights, row_count, col_count, &[]);
        let (err_shifted, _) =
            bitnest1r_draft_error_buckets_bf16(&weights, row_count, col_count, &shifts);
        assert!(
            err_shifted.iter().all(|&bucket| bucket == 0),
            "column_shift aligning spike must zero BitNest-1R Draft error"
        );
        let group_k_blocks = resolve_codec_group_k_blocks(ceil_div(col_count, TILE_COLS) as u32) as usize;
        let expected_out_of_window_cols = (group_k_blocks * TILE_COLS).min(col_count) - 1;
        assert_eq!(
            err_unshifted[130],
            (expected_out_of_window_cols as u128) * 4096u128 * 4096u128
        );
    }

    #[test]
    fn test_subtractive_seven_octave_column_shift_caps_blk64_span_for_draft_fidelity() {
        let m = 64usize;
        let k = 128usize;
        let mut weights = vec![0u16; m * k];
        for r in 0..m {
            for c in 0..k {
                // Single +8 octave spike column inside blk64 0 (would yield sp64=8 uncapped!).
                let exp = if c == 0 {
                    135u16
                } else {
                    126u16 - ((r + c) % 3) as u16
                };
                weights[r * k + c] = bf16_pack(((r + c) & 1) as u16, exp, ((r * 7 + c * 5) & 0x7F) as u16);
            }
        }
        let opts = Bf16EncodeOptions {
            format_id: FormatId::Bf16SubtractiveSevenOctave,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: false,
        };
        let profile = RooflineProfile::default();
        let selected = select_two_way_shared_shift_bf16(&[(&weights, m)], k, opts, &profile)
            .expect("subtractive shift selector");
        if let Some(sh) = selected {
            assert!(
                shift_respects_blk64_b0_headroom(&sh, MODE_A_MAX_BLK64_SHIFT_SPAN),
                "SubtractiveSevenOctave column_shift must respect Draft blk64 span cap (got {:?})",
                &sh[..8]
            );
            let mut enc_opts = opts;
            enc_opts.has_column_shift = true;
            let enc = encode_bf16_tensor(&weights, 1, m, k, &sh, enc_opts).expect("encode");
            let dec =
                decode_bf16_tensor(&enc.buf1_u32, enc.buf2_u32.as_deref(), &sh).expect("decode");
            assert_eq!(dec, weights);
        }
    }
}
