// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-integer `16`-sub-block ceiling L2 residual norms (`20 B/row = 5 x u32`)
//! for `lm_head` `ExactFunnel` (`Stage E`, `Layout D`).
//!
//! Backed formally by:
//! - `LosslessSparseInt4.NextGenLosslessOperational.funnel_subblock16_partition_exact`
//! - `LosslessSparseInt4.NextGenLosslessOperational.funnel_4opudot_u8_bound_exact`
//! - `LosslessSparseInt4.NextGenLosslessOperational.exact_funnel_i16_shift_zero_false_negatives`
//!
//! Zero hardware float math (`u128` / `i128` exact dyadic integer arithmetic only).
//!
//! Used by: `anchor_and_pack.rs`, `quantize_model.rs`, `bitnest_1r.rs` (`isqrt_ceil_u128`).
//! Calls: `binary_format::bf16_unpack`.

use crate::next_gen_codec::binary_format::bf16_unpack;
use rayon::prelude::*;

/// Exact integer ceiling square root `ceil(sqrt(value))` for arbitrary `u128`.
pub fn isqrt_ceil_u128(value: u128) -> u128 {
    if value == 0 {
        return 0;
    }
    let mut low_bound: u128 = 1;
    let mut high_bound: u128 = 1u128 << ((128 - value.leading_zeros() + 1) / 2).min(64);
    while low_bound < high_bound {
        let midpoint = low_bound + ((high_bound - low_bound) >> 1);
        if midpoint.saturating_mul(midpoint) < value {
            low_bound = midpoint + 1;
        } else {
            high_bound = midpoint;
        }
    }
    low_bound
}

/// Compute exact dyadic residual magnitude `|W[k] - W_draft[k]|` scaled to a common
/// per-sub-block integer grid, returning `(max_sub_exp, sum_sq_u128)` for sub-block `g`.
///
/// For `lm_head` with `PLANE_A_IS_8BIT == 1` (`8+2` split):
/// - Inline normal weights keep `sign, exp, mant[6:2]` in `Plane-A`; residual is strictly
///   `mant[1:0] * 2^(e - 127 - 7) = (mant & 3) * 2^(e - 134)`.
/// - Escaped finite `Row-CSR` weights are merged EXACTLY during Pass-1 (`funnel_pass1_draft_8p2_o1`
///   and `gemv_bf16_draft`), so their finite residual is `0` (`0` survivor inflation from CSR outliers!).
///   Non-finite (`±Inf`/`NaN`) weights still force maximum sentinel norm (`255` with `shift = 32767`)
///   so `ExactFunnel` never prunes a row containing `±Inf`/`NaN`.
pub fn compute_bf16_lm_head_funnel_norms_u32(
    weights_bf16: &[u16],
    m: usize,
    k: usize,
    plane_a_is_8bit: bool,
    csr_mask_per_elem: &[bool],
) -> Vec<u32> {
    let mut out = vec![0u32; m * 5];
    let mant_lo_mask: u16 = if plane_a_is_8bit { 0x03 } else { 0x0F };

    for row in 0..m {
        let row_slice = &weights_bf16[row * k..(row + 1) * k];
        let csr_slice = &csr_mask_per_elem[row * k..(row + 1) * k];

        let mut has_non_finite = false;
        let mut blk_norms: [(u128, i32); 16] = [(0, i32::MIN); 16];

        for g in 0..16usize {
            let start = (g * k) >> 4;
            let end = ((g + 1) * k) >> 4;
            let mut max_exp2: i32 = i32::MIN;

            for col in start..end {
                let raw = row_slice[col];
                let (_, exp, mant) = bf16_unpack(raw);
                if exp == 0xFF {
                    has_non_finite = true;
                    break;
                }
                let is_csr = csr_slice[col];
                let (mag, exp2): (u128, i32) = if is_csr || exp == 0 {
                    // Finite Row-CSR weights are merged exactly in Pass-1 (`0` residual).
                    (0, i32::MIN)
                } else {
                    let rem = (mant & mant_lo_mask) as u128;
                    if rem == 0 {
                        (0, i32::MIN)
                    } else {
                        (rem, (exp as i32) - 134)
                    }
                };
                if mag > 0 && exp2 > max_exp2 {
                    max_exp2 = exp2;
                }
            }
            if has_non_finite {
                break;
            }
            if max_exp2 == i32::MIN {
                blk_norms[g] = (0, i32::MIN);
                continue;
            }

            // Use a 24-bit guard grid below max_exp2 so sum-of-squares fits easily in u128
            // with ceiling rounding for any tiny dropped bits (0 false negatives).
            let grid_exp2 = max_exp2 - 24;
            let mut sum_sq: u128 = 0;
            for col in start..end {
                let raw = row_slice[col];
                let (_, exp, mant) = bf16_unpack(raw);
                let is_csr = csr_slice[col];
                let (mag, exp2): (u128, i32) = if is_csr || exp == 0 {
                    // Finite Row-CSR weights are merged exactly in Pass-1 (`0` residual).
                    (0, i32::MIN)
                } else {
                    let rem = (mant & mant_lo_mask) as u128;
                    if rem == 0 {
                        (0, i32::MIN)
                    } else {
                        (rem, (exp as i32) - 134)
                    }
                };
                if mag == 0 {
                    continue;
                }
                let shift = exp2 - grid_exp2;
                let scaled: u128 = if shift >= 0 {
                    mag << (shift as u32)
                } else {
                    let rsh = (-shift) as u32;
                    if rsh >= 128 {
                        1
                    } else {
                        let add = (1u128 << rsh) - 1;
                        (mag + add) >> rsh
                    }
                };
                sum_sq = sum_sq.saturating_add(scaled.saturating_mul(scaled));
            }
            let norm_ceil = isqrt_ceil_u128(sum_sq);
            blk_norms[g] = (norm_ceil, grid_exp2);
        }

        let base = row * 5;
        if has_non_finite {
            out[base] = u32::MAX;
            out[base + 1] = u32::MAX;
            out[base + 2] = u32::MAX;
            out[base + 3] = u32::MAX;
            out[base + 4] = (i16::MAX as u16) as u32;
            continue;
        }

        // Find the minimum signed i16 weight_norm_shift such that every sub-block ceiling norm
        // satisfies `ceil(norm_g * 2^(grid_exp2 - weight_norm_shift)) <= 255`.
        let mut row_shift: i32 = i32::MIN;
        for &(norm_g, grid_exp2) in &blk_norms {
            if norm_g == 0 {
                continue;
            }
            let msb = (127 - norm_g.leading_zeros()) as i32;
            // We want norm_g <= 255 * 2^s; taking s = msb - 7 guarantees norm_g / 2^s < 256,
            // and if ceiling bumps 255 -> 256 we increment s by 1 below.
            let mut cand_s = grid_exp2 + msb - 7;
            loop {
                let q = ceil_shift_u128(norm_g, grid_exp2 - cand_s);
                if q <= 255 {
                    break;
                }
                cand_s += 1;
            }
            if cand_s > row_shift {
                row_shift = cand_s;
            }
        }

        if row_shift == i32::MIN {
            // Exact zero residual across the entire row.
            out[base..base + 5].fill(0);
            continue;
        }

        let row_shift_i16 = row_shift.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let shift_i32 = row_shift_i16 as i32;

        let mut words = [0u32; 4];
        for (g, &(norm_g, grid_exp2)) in blk_norms.iter().enumerate() {
            let q = if norm_g == 0 {
                0u32
            } else {
                ceil_shift_u128(norm_g, grid_exp2 - shift_i32).min(255) as u32
            };
            words[g >> 2] |= (q & 0xFF) << ((g & 3) * 8);
        }
        out[base] = words[0];
        out[base + 1] = words[1];
        out[base + 2] = words[2];
        out[base + 3] = words[3];
        out[base + 4] = (row_shift_i16 as u16) as u32;
    }

    out
}

/// Compute `16`-sub-block ceiling L2 residual norms (`20 B/row = 5 x u32`) for the Lean-proved
/// (`wave19_s8_plane_a_funnel_bijection_and_residual_exact`, `#1097`) coalesced `1`-byte `SINT8`
/// `Plane-A` `ExactFunnel` (`BUF1_FLAG_PLANE_A_IS_S8`), where Pass-1 executes `0` `submask`/`ext3`/`ge8`/`Row-CSR`
/// reads and evaluates `q_s8 * 2^(A - 133)` across `d in [0..6]`:
/// - `d in [0..6]`: exact residual `|w - w_draft| = (mant & ((1 << (d + 1)) - 1)) * 2^(exp - 134)`.
/// - `+0.0` / `-0.0`: `0` residual.
/// - Finite `Row-CSR` (`d < 0`, `d >= 7`, or subnormals, skipped in Pass-1): full `|w|` residual.
/// - Non-finite (`±Inf`/`NaN`): sentinel `(u32::MAX x 4, i16::MAX)` so Pass-2 never prunes the row.
pub fn compute_bf16_lm_head_s8_funnel_norms_u32(
    weights_bf16: &[u16],
    m: usize,
    k: usize,
    col_shifts_i8: &[i8],
) -> Vec<u32> {
    let k_tiles = (k + 63) >> 6;
    let rows_out: Vec<[u32; 5]> = (0..m)
        .into_par_iter()
        .map(|row| {
            let row_slice = &weights_bf16[row * k..(row + 1) * k];
            let mut anchors = vec![127i32; k_tiles];
            for kt in 0..k_tiles {
                let c0 = kt << 6;
                let c1 = (c0 + 64).min(k);
                let mut e_max_adj: Option<i32> = None;
                for col in c0..c1 {
                    let (_, exp, _) = bf16_unpack(row_slice[col]);
                    if (1..=254).contains(&exp) {
                        let sh = if col_shifts_i8.is_empty() {
                            0i32
                        } else {
                            col_shifts_i8[col] as i32
                        };
                        let adj = (exp as i32) - sh;
                        e_max_adj = Some(match e_max_adj {
                            Some(prev) => prev.max(adj),
                            None => adj,
                        });
                    }
                }
                if let Some(em) = e_max_adj {
                    anchors[kt] = em.clamp(-8, 247);
                }
            }

            let elem_res = |col: usize| -> Result<(u128, i32), ()> {
                let raw = row_slice[col];
                let (_, exp, mant) = bf16_unpack(raw);
                if exp == 0xFF {
                    return Err(());
                }
                if (raw & 0x7FFF) == 0 {
                    return Ok((0, i32::MIN));
                }
                if exp == 0 {
                    return Ok((mant as u128, -133));
                }
                let sh = if col_shifts_i8.is_empty() {
                    0i32
                } else {
                    col_shifts_i8[col] as i32
                };
                let d = anchors[col >> 6] - ((exp as i32) - sh);
                if (0..=6).contains(&d) {
                    let rem_bits = (d + 1) as u32;
                    let rem = (mant as u128) & ((1u128 << rem_bits) - 1);
                    if rem == 0 {
                        Ok((0, i32::MIN))
                    } else {
                        Ok((rem, (exp as i32) - 134))
                    }
                } else {
                    Ok((128u128 + (mant as u128), (exp as i32) - 134))
                }
            };

            let mut has_non_finite = false;
            let mut blk_norms: [(u128, i32); 16] = [(0, i32::MIN); 16];

            for g in 0..16usize {
                let start = (g * k) >> 4;
                let end = ((g + 1) * k) >> 4;
                let mut max_exp2: i32 = i32::MIN;
                for col in start..end {
                    match elem_res(col) {
                        Err(()) => {
                            has_non_finite = true;
                            break;
                        }
                        Ok((mag, exp2)) => {
                            if mag > 0 && exp2 > max_exp2 {
                                max_exp2 = exp2;
                            }
                        }
                    }
                }
                if has_non_finite {
                    break;
                }
                if max_exp2 == i32::MIN {
                    blk_norms[g] = (0, i32::MIN);
                    continue;
                }
                let grid_exp2 = max_exp2 - 24;
                let mut sum_sq: u128 = 0;
                for col in start..end {
                    let (mag, exp2) = elem_res(col).unwrap();
                    if mag == 0 {
                        continue;
                    }
                    let shift = exp2 - grid_exp2;
                    let scaled: u128 = if shift >= 0 {
                        mag << (shift as u32)
                    } else {
                        let rsh = (-shift) as u32;
                        if rsh >= 128 {
                            1
                        } else {
                            let add = (1u128 << rsh) - 1;
                            (mag + add) >> rsh
                        }
                    };
                    sum_sq = sum_sq.saturating_add(scaled.saturating_mul(scaled));
                }
                blk_norms[g] = (isqrt_ceil_u128(sum_sq), grid_exp2);
            }

            if has_non_finite {
                return [
                    u32::MAX,
                    u32::MAX,
                    u32::MAX,
                    u32::MAX,
                    (i16::MAX as u16) as u32,
                ];
            }

            let mut row_shift: i32 = i32::MIN;
            for &(norm_g, grid_exp2) in &blk_norms {
                if norm_g == 0 {
                    continue;
                }
                let msb = (127 - norm_g.leading_zeros()) as i32;
                let mut cand_s = grid_exp2 + msb - 7;
                loop {
                    let q = ceil_shift_u128(norm_g, grid_exp2 - cand_s);
                    if q <= 255 {
                        break;
                    }
                    cand_s += 1;
                }
                if cand_s > row_shift {
                    row_shift = cand_s;
                }
            }
            if row_shift == i32::MIN {
                return [0u32; 5];
            }
            let row_shift_i16 = row_shift.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            let shift_i32 = row_shift_i16 as i32;
            let mut words = [0u32; 4];
            for (g, &(norm_g, grid_exp2)) in blk_norms.iter().enumerate() {
                let q = if norm_g == 0 {
                    0u32
                } else {
                    ceil_shift_u128(norm_g, grid_exp2 - shift_i32).min(255) as u32
                };
                words[g >> 2] |= (q & 0xFF) << ((g & 3) * 8);
            }
            [
                words[0],
                words[1],
                words[2],
                words[3],
                (row_shift_i16 as u16) as u32,
            ]
        })
        .collect();

    let mut out = Vec::with_capacity(m * 5);
    for r5 in rows_out {
        out.extend_from_slice(&r5);
    }
    out
}

/// Exact ceiling of `val * 2^delta_exp` as `u128`.
#[inline]
fn ceil_shift_u128(val: u128, delta_exp: i32) -> u128 {
    if val == 0 {
        return 0;
    }
    if delta_exp >= 0 {
        let sh = delta_exp as u32;
        if sh >= 128 || val.leading_zeros() < sh {
            u128::MAX
        } else {
            val << sh
        }
    } else {
        let rsh = (-delta_exp) as u32;
        if rsh >= 128 {
            1
        } else {
            let mask = (1u128 << rsh) - 1;
            (val >> rsh) + u128::from((val & mask) != 0)
        }
    }
}
