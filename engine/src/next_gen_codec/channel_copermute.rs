// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Architecture-safe paired channel sorting (`MLP`, per-expert `MoE`, and `GQA`-joint
//! `v_proj`/`o_proj`) plus `verify_inv_perm_u16` inverse permutation generation.
//!
//! 100% pure integer (`0` hardware float math).
//! Backed formally by:
//! - `LosslessSparseInt4.NextGenLosslessOperational.bilinear_copermutation_and_dyadic_shift_exact`
//! - `LosslessSparseInt4.NextGenLosslessOperational.gqa_head_copermutation_dot_exact`
//!
//! Used by: `quantize_model.rs`, `verify_lossless.rs`.
//! Calls: `binary_format::bf16_unpack`.

use crate::next_gen_codec::binary_format::bf16_unpack;

/// Compute the pure-integer paired channel permutation `perm[new_col] = old_col`
/// by sorting columns `[0, k)` of a `[m, k]` BF16 matrix according to either
/// `(p50_exp, p92_exp, old_col)` when `use_p50_p92_key` is `true` or
/// `(p95_exp, p50_exp, old_col)` otherwise.
///
/// Sorting by column exponent groups high-exponent outlier channels into contiguous
/// `[16 x 64]` tiles, shrinking row-anchor spread and `Row-CSR` outliers at `0` runtime ops.
pub fn compute_column_exponent_permutation_bf16_with_mode(
    weights_bf16: &[u16],
    m: usize,
    k: usize,
    use_p50_p92_key: bool,
) -> Vec<u16> {
    if k == 0 || k > u16::MAX as usize {
        return (0..k).map(|i| i as u16).collect();
    }
    let mut keys: Vec<(u16, u16, usize)> = Vec::with_capacity(k);
    let mut hist = [0u32; 256];

    for col in 0..k {
        hist.fill(0);
        let mut count = 0u32;
        for row in 0..m {
            let (_, exp, _) = bf16_unpack(weights_bf16[row * k + col]);
            if (1..=254).contains(&exp) {
                hist[exp as usize] += 1;
                count += 1;
            }
        }
        let (primary_key, secondary_key) = if count == 0 {
            (0u16, 0u16)
        } else {
            let target_p50 = (count * 50) / 100;
            let target_high = if use_p50_p92_key {
                (count * 92) / 100
            } else {
                (count * 95) / 100
            };
            let mut acc = 0u32;
            let mut exp_p50 = 0u16;
            let mut exp_high = 0u16;
            let mut got_p50 = false;
            for (exp_idx, &bucket_cnt) in hist.iter().enumerate() {
                acc += bucket_cnt;
                if !got_p50 && acc > target_p50 {
                    exp_p50 = exp_idx as u16;
                    got_p50 = true;
                }
                if acc > target_high {
                    exp_high = exp_idx as u16;
                    break;
                }
            }
            if use_p50_p92_key {
                (exp_p50, exp_high)
            } else {
                (exp_high, exp_p50)
            }
        };
        keys.push((primary_key, secondary_key, col));
    }

    keys.sort_unstable();
    keys.into_iter().map(|(_, _, col)| col as u16).collect()
}

/// Environment-delegating wrapper for `compute_column_exponent_permutation_bf16_with_mode`
/// preserving compatibility with external callers that rely on `LSI4_NEXT_GEN_BITNEST_1R` or
/// `LSI4_NEXT_GEN_SUBTRACTIVE_SEVEN_OCTAVE`.
pub fn compute_column_exponent_permutation_bf16(weights_bf16: &[u16], m: usize, k: usize) -> Vec<u16> {
    let use_p50_p92_key = crate::next_gen_codec::binary_format::bitnest_1r_env_enabled()
        || crate::next_gen_codec::binary_format::subtractive_seven_octave_env_enabled();
    compute_column_exponent_permutation_bf16_with_mode(weights_bf16, m, k, use_p50_p92_key)
}

/// Compute GQA-joint per-KV-head permutations `perm_per_kv_head[g]` (`len = head_dim`)
/// by aggregating column exponent histograms **jointly across all `q_per_kv` query-head
/// slices** of `o_proj [hidden_size, num_q_heads * head_dim]` that consume KV head `g`.
///
/// Applying `perm_per_kv_head[g]` identically to `v_proj` head `g` rows and to every
/// query-head slice `h in [g*q_per_kv .. (g+1)*q_per_kv)` of `o_proj` columns is 100%
/// mathematically exact (`gqa_head_copermutation_dot_exact`).
pub fn compute_gqa_joint_permutations_bf16_with_mode(
    o_proj_bf16: &[u16],
    hidden_size: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    use_p50_p92_key: bool,
) -> Result<Vec<Vec<u16>>, String> {
    if num_kv_heads == 0 || num_q_heads == 0 || num_q_heads % num_kv_heads != 0 {
        return Err(format!(
            "Invalid GQA head counts: num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}"
        ));
    }
    let total_k = num_q_heads * head_dim;
    if o_proj_bf16.len() != hidden_size * total_k {
        return Err(format!(
            "o_proj length {} != {} * {}",
            o_proj_bf16.len(),
            hidden_size,
            total_k
        ));
    }
    let q_per_kv = num_q_heads / num_kv_heads;
    let mut perms = Vec::with_capacity(num_kv_heads);
    let mut hist = [0u32; 256];

    for g in 0..num_kv_heads {
        let mut keys: Vec<(u16, u16, usize)> = Vec::with_capacity(head_dim);
        for d in 0..head_dim {
            hist.fill(0);
            let mut count = 0u32;
            for q_off in 0..q_per_kv {
                let col = (g * q_per_kv + q_off) * head_dim + d;
                for row in 0..hidden_size {
                    let (_, exp, _) = bf16_unpack(o_proj_bf16[row * total_k + col]);
                    if (1..=254).contains(&exp) {
                        hist[exp as usize] += 1;
                        count += 1;
                    }
                }
            }
            let (primary_key, secondary_key) = if count == 0 {
                (0u16, 0u16)
            } else if use_p50_p92_key {
                let t50 = (count * 50) / 100;
                let t92 = (count * 92) / 100;
                let mut acc = 0u32;
                let mut e50 = 0u16;
                let mut e92 = 0u16;
                let mut got50 = false;
                for (e, &c) in hist.iter().enumerate() {
                    acc += c;
                    if !got50 && acc > t50 {
                        e50 = e as u16;
                        got50 = true;
                    }
                    if acc > t92 {
                        e92 = e as u16;
                        break;
                    }
                }
                (e50, e92)
            } else {
                let t50 = (count * 50) / 100;
                let t95 = (count * 95) / 100;
                let mut acc = 0u32;
                let mut e50 = 0u16;
                let mut e95 = 0u16;
                let mut got50 = false;
                for (e, &c) in hist.iter().enumerate() {
                    acc += c;
                    if !got50 && acc > t50 {
                        e50 = e as u16;
                        got50 = true;
                    }
                    if acc > t95 {
                        e95 = e as u16;
                        break;
                    }
                }
                (e95, e50)
            };
            keys.push((primary_key, secondary_key, d));
        }
        keys.sort_unstable();
        perms.push(keys.into_iter().map(|(_, _, d)| d as u16).collect());
    }
    Ok(perms)
}

pub fn compute_gqa_joint_permutations_bf16(
    o_proj_bf16: &[u16],
    hidden_size: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<Vec<Vec<u16>>, String> {
    let use_p50_p92_key = crate::next_gen_codec::binary_format::bitnest_1r_env_enabled()
        || crate::next_gen_codec::binary_format::subtractive_seven_octave_env_enabled();
    compute_gqa_joint_permutations_bf16_with_mode(
        o_proj_bf16,
        hidden_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        use_p50_p92_key,
    )
}

/// Invert a permutation `perm[new_idx] = old_idx` into `inv[old_idx] = new_idx`.
pub fn invert_permutation_u16(perm: &[u16]) -> Vec<u16> {
    let mut inv = vec![0u16; perm.len()];
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        inv[old_idx as usize] = new_idx as u16;
    }
    inv
}

/// Expand per-KV-head permutations into full `v_proj` row permutation (`[num_kv_heads * head_dim]`)
/// and full `o_proj` column permutation (`[num_q_heads * head_dim]`).
pub fn expand_gqa_head_perms(
    head_perms: &[Vec<u16>],
    num_q_heads: usize,
    head_dim: usize,
) -> (Vec<u16>, Vec<u16>) {
    let num_kv_heads = head_perms.len();
    let q_per_kv = num_q_heads / num_kv_heads;
    let mut v_row_perm = Vec::with_capacity(num_kv_heads * head_dim);
    for (g, hp) in head_perms.iter().enumerate() {
        let base = g * head_dim;
        for &d in hp {
            v_row_perm.push((base + d as usize) as u16);
        }
    }
    let mut o_col_perm = Vec::with_capacity(num_q_heads * head_dim);
    for (g, hp) in head_perms.iter().enumerate() {
        for q_off in 0..q_per_kv {
            let base = (g * q_per_kv + q_off) * head_dim;
            for &d in hp {
                o_col_perm.push((base + d as usize) as u16);
            }
        }
    }
    (v_row_perm, o_col_perm)
}

/// Permute rows of a `[m, k]` matrix: `out[new_r, c] = input[perm[new_r], c]`.
pub fn permute_rows_bf16(input: &[u16], m: usize, k: usize, row_perm: &[u16]) -> Vec<u16> {
    debug_assert_eq!(row_perm.len(), m);
    let mut out = vec![0u16; m * k];
    for (new_r, &old_r) in row_perm.iter().enumerate() {
        let src = (old_r as usize) * k;
        let dst = new_r * k;
        out[dst..dst + k].copy_from_slice(&input[src..src + k]);
    }
    out
}

/// Permute columns of a `[m, k]` matrix: `out[r, new_c] = input[r, perm[new_c]]`.
pub fn permute_cols_bf16(input: &[u16], m: usize, k: usize, col_perm: &[u16]) -> Vec<u16> {
    debug_assert_eq!(col_perm.len(), k);
    let mut out = vec![0u16; m * k];
    for r in 0..m {
        let row_off = r * k;
        for (new_c, &old_c) in col_perm.iter().enumerate() {
            out[row_off + new_c] = input[row_off + old_c as usize];
        }
    }
    out
}

/// Permute a 1D vector (e.g. `gate`/`up`/`v_proj` bias) in place by `perm[new_i] = old_i`.
pub fn permute_vec_bf16(input: &[u16], perm: &[u16]) -> Vec<u16> {
    debug_assert_eq!(input.len(), perm.len());
    perm.iter().map(|&old_i| input[old_i as usize]).collect()
}
