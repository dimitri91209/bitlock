// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Register-resident pure-integer Zen 4 `AVX-512 VNNI`/`VBMI` Wave32 swizzled-tile evaluators across
//! `subfmt 1..21`, two-plane Cauchy-Schwarz `ExactFunnel` Plane-A / Plane-B evaluators, grouped
//! `BitLockMoeExperts` routed Mixture-of-Experts evaluators, and GPU-verification tile-matching kernels.
//!
//! Ordered top-to-bottom in chronological execution sequence:
//! 1. Pure-integer 32-lane wavefront butterfly reduction helper (`butterfly_reduce_32_bits`).
//! 2. GPU-verification tile-pass, in-register `NVFP4`, split-limb `BF16`, paired `BF16`, and Plane-A
//!    reference kernels (`0` `ldexp_f32` calls, pure-integer bit assembly).
//! 3. Two-plane `ExactFunnel` Cauchy-Schwarz survivor filter and Plane-B patchers.
//! 4. Register-resident pure-integer Zen 4 `AVX-512 VNNI`/`VBMI` (+ bit-identical scalar integer fallback)
//!    Wave32 `[16 x 64]` tile evaluators across `subfmt 1..21` (explicitly guarding `subfmt 21` `e_max == 0`,
//!    `+0.0`/`-0.0`, and `BF16` subnormals, `subfmt 20` fine-zero skip, inline `32`-lane `4`-byte dyadic
//!    outliers, and pure-integer `fwht64_i32_unscaled` `H_64` rotation).
//! 5. Pure-integer Zen 4 `AVX-512 VNNI` `ExactFunnel` (`Plane-A` + Cauchy-Schwarz survivor filter +
//!    `Plane-B`) and grouped `BitLockMoeExperts` (`BTreeMap` deterministic expert bucketing + shared integer
//!    activation slicing + `SwiGLU`) executors matching the `Kulisch896` rational `Q -> RNE` oracle.
//!
//! Used by: `crate::backends::cpu`, `crate::verification::gpu_verify_suite`,
//! `crate::verification::backend_bench_runner`, `crate::cli::commands_bench`, `crate::runtime`,
//! `engine/tests/exhaustive_parity.rs`, and `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
//! Calls: `crate::backends::cpu::avx512_kernels`, `crate::backends::cpu::cpuid_caps`,
//! `crate::codec::cascade_selector`, `crate::codec::descriptor_types`,
//! `crate::codec::dyadic_bijections`, `crate::codec::exact_funnel_planes`,
//! `crate::codec::gpu_execution_metadata`, `crate::codec::orthogonal_transforms`, `crate::codec`,
//! `crate::common::binary_io`, `crate::common::dtypes`, `crate::common::float_formats`,
//! `crate::common::gpu_abi_layout`, `crate::runtime::pointer_and_aux`, and `rayon`.

use crate::backends::cpu::avx512_kernels::{
    cpu_epilogue_apply_f32, cpu_sign_flip, cpu_slice_act_elems_block64,
    decode_3mode_quad_nibble_pair, decode_float_elem_f32, decode_float_elem_f64,
    dot_1byte_weight_act_block64, dot_3byte_weight_act_block64, ieee_f32_add_bits_int,
    ieee_f32_mul_bits_int, mul_u64_u64_to_u128_pair, rne_i64_exp2_to_f32_bits_int,
    transform_block16_int_k16, transform_block64_int_h64, unpack_elem_to_int, CpuPolicyAPrecision,
    CpuSlicedActBlock64, StickyAccI64, StickySuperAccU128, UnpackedIntElem, LUT_E2M1_2X_I8,
};
#[cfg(target_arch = "x86_64")]
use crate::backends::cpu::avx512_kernels::{
    avx512_vnni_swizzled_2of4_iu4_sub16_dots_i64, avx512_vnni_swizzled_2of4_iu8_dot_i64,
    avx512_vnni_swizzled_byte_limb_dot_i64, avx512_vnni_swizzled_evod_iu4_dot_i64,
    avx512_vnni_swizzled_nvfp4_sub16_dots_i64, avx512_vnni_swizzled_subfmt21_dot_i64,
    avx512_vnni_swizzled_wmma_iu4_dot_i64,
};
use crate::backends::cpu::cpuid_caps::CpuCaps;
use crate::codec::{
    DirectNvfp4Matrix, GpuGemmBuffers, FullBf16GpuBuffers, ExactFunnelMatrix,
};
use crate::codec::cascade_selector::{decode_cascade_chunk, decode_bitlock_v3};
use crate::codec::descriptor_types::{
    csr_patch_record_count, decode_csr_patch_record_f64, parse_swizzled_tile_plane_header,
    parse_v3_payload_directory, tile_scale_stride_bytes, unpack_indexed_tier_plane, v3_plane_slice,
    DtypeCode, BitLockIntPostScale, SwizzledTilePlaneHeader, TensorRuntimeDesc, V3PlaneEntry,
    DESC_FLAG_HAS_SIMHASH_FUNNEL, DESC_FLAG_IS_MULTI_CHUNK_PLANES, DESC_FLAG_IS_PASSTHROUGH,
    DESC_FLAG_STRICT, DESC_FLAG_USE_24BIT_ACT_LOW, ENC_ASYM_AFFINE_INT4, ENC_BALANCED_DUAL_S4,
    ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ,
    ENC_BF16_CAST, ENC_BLOCK_CSR_PATCH, ENC_COMPACT_DELTA_INT8, ENC_E2M1_PAIR_SPLIT, ENC_F16_CAST,
    ENC_F32_CAST, ENC_FINE_SLICE_2OF4, ENC_FP8_CAST, ENC_H64_SLICE1_INT4, ENC_INT8_SCALED,
    ENC_MIXED_S4_U4, ENC_NF4_LUT_Q16, ENC_PASSTHROUGH, ENC_SPARSE_2OF4, ENC_SPLIT3_BF16,
    ENC_LEGACY_CASCADE_V2_COMPAT, ENC_UNSIGNED_MID_RISER, BITLOCK_POST_SCALE_FLAG_NEGATIVE,
    BITLOCK_POST_SCALE_FLAG_POW2, BITLOCK_POST_SCALE_FLAG_ZERO, PLANE_FLAG_CSR_PATCH, PLANE_FLAG_H64,
    PLANE_FLAG_INDEXED_BLOCKS, PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EVEN_ODD,
    PLANE_TIER_BIAS, PLANE_TIER_ROW_ENVELOPE, PLANE_TIER_SCALE, PLANE_TIER_SIGN_MASK,
    TILE_SCALE_BF16_16, TILE_SCALE_BF16_PAIR_16, TILE_SCALE_EXP8_16, TILE_SCALE_F32_16,
    TILE_SCALE_F32_AFFINE_16, TILE_SCALE_NONE, TILE_SUBFMT_BF16_8OCT_11BIT,
    TILE_SUBFMT_FP16_8OCT_14BIT, TILE_SUBFMT_FP32_8OCT_27BIT, TILE_SUBFMT_FP8_8OCT_7BIT,
    TILE_SUBFMT_SPARSE_INT4_2OF4,
    TILE_SUBFMT_ASYM_AFFINE_INT4, TILE_SUBFMT_NVFP4_E2M1_INT8, TILE_SUBFMT_SWMMAC_INT4_EVEN_ODD_DENSE,
    TILE_SUBFMT_DENSE_INT4_WMMA, TILE_SUBFMT_SPARSE_FINE_INT4, TILE_SUBFMT_DUAL_S4U4_INT8,
    TILE_SUBFMT_SPARSE_INT8_2OF4, TILE_SUBFMT_DENSE_INT8,
    TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4, TILE_SUBFMT_DUAL_16B_INT8,
    TILE_SUBFMT_DYADIC_EXPDELTA_INT8, TILE_SUBFMT_HYBRID_12B_INT8_DENSE4,
    TILE_SUBFMT_HYBRID_12B_INT8_SPARSE4, TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8,
    TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4, TILE_SUBFMT_SPLIT3_24B_INT8,
    TILE_SUBFMT_SPLIT4_28B_INT8_INT4, TILE_SUBFMT_SPLIT4_32B_INT8,
};
use crate::codec::dyadic_bijections::{
    balanced_dual_s4_combine, decode_exp_delta_single_block64, float_exp_delta_params,
    mixed_s4u4_combine, unsigned_mid_riser_combine, NF4_Q16_LEVELS,
};
use crate::codec::exact_funnel_planes::decode_exp_delta_two_plane_block64;
use crate::codec::gpu_execution_metadata::{
    combine_scales_to_int_post_scale, decompose_f32_to_int_post_scale,
    parse_gpu_exec_meta_from_payload, runtime_dispatch_subfmt, visit_dyadic_outliers_in_meta,
};
use crate::codec::orthogonal_transforms::block64_rademacher_signs;
use crate::codec::octave8_delta_exp3_decode_dyadic_int;
use crate::common::binary_io::{read_f32_le, read_u32_le};
use crate::runtime::pointer_and_aux::madvise_dontneed_slice;
use crate::common::dtypes::{
    dtype_byte_len, BITLOCK_DTYPE_BF16, BITLOCK_DTYPE_F16, BITLOCK_DTYPE_F32, BITLOCK_DTYPE_F64,
    BITLOCK_DTYPE_F8_E4M3, BITLOCK_DTYPE_F8_E5M2, BITLOCK_DTYPE_I4_PACKED, BITLOCK_DTYPE_I8, BITLOCK_DTYPE_NF4,
    BITLOCK_DTYPE_NVFP4, BITLOCK_DTYPE_U4_PACKED, BITLOCK_DTYPE_U8, BITLOCK_DTYPE_UE4M3,
};
use crate::common::float_formats::{
    f8e4m3_to_f32, next_up_f32_pos, sign_extend_i4, sign_extend_i8_from_u32,
    unpack_nvfp4_u32_to_dual_i4,
};
use crate::common::gpu_abi_layout::{is_raw_passthrough_payload_bytes, parse_multi_chunk_dir};
use rayon::prelude::*;
use std::collections::BTreeMap;

// ============================================================================
// Stage 1: Pure-Integer 32-Lane Wavefront Butterfly Reduction Helper
// ============================================================================

/// Reduce 32 per-lane `FP32` bit patterns using the exact 5-stage XOR butterfly schedule
/// (`offset = 16, 8, 4, 2, 1`) via pure-integer IEEE-754 addition (`ieee_f32_add_bits_int`).
///
/// Used by: `cpu_nvfp4_inreg_gemv_f32`, `cpu_native_bf16_gemv_f32`, and `cpu_funnel_gemv_f32`.
/// Calls: `ieee_f32_add_bits_int`.
#[inline]
fn butterfly_reduce_32_bits(mut lane_bits: [u32; 32]) -> u32 {
    for &offset in &[16usize, 8, 4, 2, 1] {
        let mut next = [0u32; 32];
        for lane in 0..32 {
            next[lane] = ieee_f32_add_bits_int(lane_bits[lane], lane_bits[lane ^ offset]);
        }
        lane_bits = next;
    }
    lane_bits[0]
}

// ============================================================================
// Stage 2: GPU-Verification Tile-Pass, NVFP4, Split-Limb BF16 & Native BF16 Kernels
// ============================================================================

/// Execute multi-threaded `Rayon` `2-of-4` Sparse-`INT4` general matrix multiplication over pre-swizzled
/// `16x16` tile passes (`GpuGemmBuffers`) using pure-integer Horner shifting and IEEE-754 bit assembly
/// (`0` `ldexp_f32` calls, `0` bit mismatches against GPU `v_swmmac_i32_16x16x64_iu4` and Vulkan WGSL).
///
/// Used by: `crate::cli::commands_bench` and `crate::verification::gpu_verify_suite`.
/// Calls: `decode_3mode_quad_nibble_pair`, `sign_extend_i8_from_u32`, `sign_extend_i4`,
/// `rne_i64_exp2_to_f32_bits_int`, `ieee_f32_mul_bits_int`, and `ieee_f32_add_bits_int`.
pub fn cpu_octave_2of4_clz_sparse_int4_gemm(
    w_gemm: &GpuGemmBuffers,
    x_packed_colmajor: &[u32],
    n: usize,
    act_scale_exp: i32,
) -> Vec<f32> {
    let m = w_gemm.m as usize;
    let k = w_gemm.k as usize;
    let n_slices = w_gemm.n_slices as usize;
    let num_k_blocks = k / 16;
    let k_words_per_col = k / 4;

    let mut c_out = vec![0.0f32; m * n];

    c_out
        .par_chunks_mut(16 * n)
        .enumerate()
        .for_each(|(tile_m, c_tile_rows)| {
            for col_n in 0..n {
                let x_col =
                    &x_packed_colmajor[col_n * k_words_per_col..(col_n + 1) * k_words_per_col];
                let mut acc_bits = [0u32; 16];

                for blk in 0..num_k_blocks {
                    let mut x_hi = [0i32; 16];
                    let mut x_lo = [0i32; 16];
                    for w_idx in 0..4 {
                        let word = x_col[blk * 4 + w_idx];
                        for b in 0..4 {
                            let xi8 = sign_extend_i8_from_u32(word >> (8 * b));
                            x_hi[w_idx * 4 + b] = xi8 >> 4;
                            x_lo[w_idx * 4 + b] = xi8 & 0xF;
                        }
                    }

                    let tb_idx = tile_m * num_k_blocks + blk;
                    let tp_begin = w_gemm.tile_pass_offsets[tb_idx] as usize;
                    let tp_end = w_gemm.tile_pass_offsets[tb_idx + 1] as usize;

                    for tp in tp_begin..tp_end {
                        for r_local in 0..16 {
                            let modes_sels = w_gemm.tp_modes_sels[tp * 16 + r_local];
                            let exp_shift = w_gemm.tp_exp_shifts[tp * 16 + r_local];

                            let mut group_sum = 0i32;
                            let mut group_cnt = 0usize;

                            for step in 0..n_slices {
                                let slice_r = (n_slices - 1) - step;
                                let mut slice_contrib = 0i32;
                                if modes_sels != 0 {
                                    let is_signed_a = step == 0;
                                    let sw_base = (tp * n_slices + slice_r) * 32 + r_local * 2;
                                    let w0 = w_gemm.tp_slices[sw_base];
                                    let w1 = w_gemm.tp_slices[sw_base + 1];

                                    let mut nib_off = 0u32;
                                    let mut dot_hi = 0i32;
                                    let mut dot_lo = 0i32;

                                    for q in 0..4usize {
                                        let mq = (modes_sels >> (2 * q)) & 3;
                                        if mq == 1 {
                                            let (n0, n1) =
                                                decode_3mode_quad_nibble_pair(w0, w1, nib_off);
                                            nib_off += 2;
                                            let sel = (modes_sels >> (8 + 4 * q)) & 0xF;
                                            let l0 = (sel & 3) as usize;
                                            let l1 = ((sel >> 2) & 3) as usize;
                                            let a0 = if is_signed_a {
                                                sign_extend_i4(n0)
                                            } else {
                                                n0 as i32
                                            };
                                            let a1 = if is_signed_a {
                                                sign_extend_i4(n1)
                                            } else {
                                                n1 as i32
                                            };
                                            dot_hi += a0 * x_hi[q * 4 + l0] + a1 * x_hi[q * 4 + l1];
                                            dot_lo += a0 * x_lo[q * 4 + l0] + a1 * x_lo[q * 4 + l1];
                                        } else if mq == 2 {
                                            let (n0, n1) =
                                                decode_3mode_quad_nibble_pair(w0, w1, nib_off);
                                            let (n2, n3) =
                                                decode_3mode_quad_nibble_pair(w0, w1, nib_off + 2);
                                            nib_off += 4;
                                            let a0 = if is_signed_a {
                                                sign_extend_i4(n0)
                                            } else {
                                                n0 as i32
                                            };
                                            let a1 = if is_signed_a {
                                                sign_extend_i4(n1)
                                            } else {
                                                n1 as i32
                                            };
                                            let a2 = if is_signed_a {
                                                sign_extend_i4(n2)
                                            } else {
                                                n2 as i32
                                            };
                                            let a3 = if is_signed_a {
                                                sign_extend_i4(n3)
                                            } else {
                                                n3 as i32
                                            };
                                            dot_hi += a0 * x_hi[q * 4]
                                                + a1 * x_hi[q * 4 + 1]
                                                + a2 * x_hi[q * 4 + 2]
                                                + a3 * x_hi[q * 4 + 3];
                                            dot_lo += a0 * x_lo[q * 4]
                                                + a1 * x_lo[q * 4 + 1]
                                                + a2 * x_lo[q * 4 + 2]
                                                + a3 * x_lo[q * 4 + 3];
                                        }
                                    }

                                    slice_contrib = (dot_hi << 4) + dot_lo;
                                }
                                group_sum = (group_sum << 4) + slice_contrib;
                                group_cnt += 1;
                                if group_cnt == 3 || slice_r == 0 {
                                    let term_b = rne_i64_exp2_to_f32_bits_int(
                                        group_sum as i64,
                                        exp_shift + 4 * (slice_r as i32),
                                    );
                                    acc_bits[r_local] =
                                        ieee_f32_add_bits_int(acc_bits[r_local], term_b);
                                    group_sum = 0;
                                    group_cnt = 0;
                                }
                            }
                        }
                    }
                }

                for r_local in 0..16 {
                    let row_m = tile_m * 16 + r_local;
                    let e_begin = w_gemm.row_esc_offsets[row_m] as usize;
                    let e_end = w_gemm.row_esc_offsets[row_m + 1] as usize;
                    let mut esc_bits = 0u32;
                    for e in e_begin..e_end {
                        let k_idx = w_gemm.esc_k_indices[e] as usize;
                        let x_word = x_col[k_idx / 4];
                        let x_i8 = sign_extend_i8_from_u32(x_word >> (8 * (k_idx & 3)));
                        let x_bits = rne_i64_exp2_to_f32_bits_int(x_i8 as i64, act_scale_exp);
                        let prod_b = ieee_f32_mul_bits_int(w_gemm.esc_w_f32[e].to_bits(), x_bits);
                        esc_bits = ieee_f32_add_bits_int(esc_bits, prod_b);
                    }
                    c_tile_rows[r_local * n + col_n] =
                        f32::from_bits(ieee_f32_add_bits_int(acc_bits[r_local], esc_bits));
                }
            }
        });

    c_out
}

/// Execute multi-threaded `Rayon` `2-of-4` Sparse-`INT4` general matrix-vector multiplication over
/// pre-swizzled `GpuGemmBuffers` using pure-integer `StickySuperAccU128` accumulation (`0` float inner loops).
///
/// Used by: `crate::cli::commands_bench`.
/// Calls: `unpack_elem_to_int`, `decode_3mode_quad_nibble_pair`, `sign_extend_i4`,
/// `mul_u64_u64_to_u128_pair`, `StickySuperAccU128::zero`, `StickySuperAccU128::canonicalize`,
/// `StickySuperAccU128::merge`, and `StickySuperAccU128::to_f32_bits`.
pub fn cpu_octave_2of4_clz_sparse_int4_gemv_f32(w_gemm: &GpuGemmBuffers, x_f32: &[f32]) -> Vec<f32> {
    let m = w_gemm.m as usize;
    let k = w_gemm.k as usize;
    assert_eq!(x_f32.len(), k);
    let n_slices = w_gemm.n_slices as usize;
    let num_k_blocks = k / 16;
    let x_bytes: &[u8] = bytemuck::cast_slice(x_f32);
    let x_unpacked: Vec<UnpackedIntElem> = (0..k)
        .map(|i| unpack_elem_to_int(x_bytes, i, BITLOCK_DTYPE_F32))
        .collect();

    let mut y_out = vec![0.0f32; m];
    y_out
        .par_chunks_mut(16)
        .enumerate()
        .for_each(|(tile_m, y_tile)| {
            let mut acc = [StickySuperAccU128::zero(); 16];
            for blk in 0..num_k_blocks {
                let x_blk = &x_unpacked[blk * 16..(blk + 1) * 16];
                let tb_idx = tile_m * num_k_blocks + blk;
                let tp_begin = w_gemm.tile_pass_offsets[tb_idx] as usize;
                let tp_end = w_gemm.tile_pass_offsets[tb_idx + 1] as usize;

                for tp in tp_begin..tp_end {
                    for r_local in 0..16 {
                        let modes_sels = w_gemm.tp_modes_sels[tp * 16 + r_local];
                        if modes_sels == 0 {
                            continue;
                        }
                        let exp_shift =
                            w_gemm.tp_exp_shifts[tp * 16 + r_local] - w_gemm.act_scale_exp;
                        let mut q_full = [0i32; 16];
                        for step in 0..n_slices {
                            let slice_r = (n_slices - 1) - step;
                            let is_signed_a = step == 0;
                            let sw_base = (tp * n_slices + slice_r) * 32 + r_local * 2;
                            let w0 = w_gemm.tp_slices[sw_base];
                            let w1 = w_gemm.tp_slices[sw_base + 1];
                            let mut nib_off = 0u32;
                            for q in 0..4usize {
                                let mq = (modes_sels >> (2 * q)) & 3;
                                if mq == 1 {
                                    let (n0, n1) = decode_3mode_quad_nibble_pair(w0, w1, nib_off);
                                    nib_off += 2;
                                    let sel = (modes_sels >> (8 + 4 * q)) & 0xF;
                                    let l0 = (sel & 3) as usize;
                                    let l1 = ((sel >> 2) & 3) as usize;
                                    let a0 = if is_signed_a {
                                        sign_extend_i4(n0)
                                    } else {
                                        n0 as i32
                                    };
                                    let a1 = if is_signed_a {
                                        sign_extend_i4(n1)
                                    } else {
                                        n1 as i32
                                    };
                                    q_full[q * 4 + l0] = (q_full[q * 4 + l0] << 4) + a0;
                                    q_full[q * 4 + l1] = (q_full[q * 4 + l1] << 4) + a1;
                                } else if mq == 2 {
                                    let (n0, n1) = decode_3mode_quad_nibble_pair(w0, w1, nib_off);
                                    let (n2, n3) =
                                        decode_3mode_quad_nibble_pair(w0, w1, nib_off + 2);
                                    nib_off += 4;
                                    let ns = [n0, n1, n2, n3];
                                    for l in 0..4 {
                                        let av = if is_signed_a {
                                            sign_extend_i4(ns[l])
                                        } else {
                                            ns[l] as i32
                                        };
                                        q_full[q * 4 + l] = (q_full[q * 4 + l] << 4) + av;
                                    }
                                }
                            }
                        }
                        for j in 0..16 {
                            let wq = q_full[j];
                            let xe = x_blk[j];
                            if wq != 0 && xe.sig != 0 {
                                let (ph, pl) =
                                    mul_u64_u64_to_u128_pair(wq.unsigned_abs() as u64, xe.sig);
                                acc[r_local] = acc[r_local].merge(
                                    StickySuperAccU128 {
                                        sign: u32::from(wq < 0) ^ xe.sign,
                                        hi: ph,
                                        lo: pl,
                                        exp2: exp_shift + xe.exp2,
                                    }
                                    .canonicalize(),
                                );
                            }
                        }
                    }
                }
            }

            for r_local in 0..16 {
                let row_m = tile_m * 16 + r_local;
                let e_begin = w_gemm.row_esc_offsets[row_m] as usize;
                let e_end = w_gemm.row_esc_offsets[row_m + 1] as usize;
                for e in e_begin..e_end {
                    let k_idx = w_gemm.esc_k_indices[e] as usize;
                    let wu = unpack_elem_to_int(
                        &w_gemm.esc_w_f32[e].to_le_bytes(),
                        0,
                        BITLOCK_DTYPE_F32,
                    );
                    let xe = x_unpacked[k_idx];
                    if wu.sig != 0 && xe.sig != 0 {
                        let (ph, pl) = mul_u64_u64_to_u128_pair(wu.sig, xe.sig);
                        acc[r_local] = acc[r_local].merge(
                            StickySuperAccU128 {
                                sign: wu.sign ^ xe.sign,
                                hi: ph,
                                lo: pl,
                                exp2: wu.exp2 + xe.exp2,
                            }
                            .canonicalize(),
                        );
                    }
                }
                y_tile[r_local] = f32::from_bits(acc[r_local].to_f32_bits());
            }
        });

    y_out
}

/// Execute CPU reference general matrix-vector multiplication matching GPU Kernel 5
/// (`bitlock_nvfp4_inreg_gemv_f32`) bit-for-bit via pure-integer IEEE-754 bit operations (`0` float inner loops).
///
/// Used by: `crate::verification::gpu_verify_suite` and `engine/tests/exhaustive_parity.rs`.
/// Calls: `unpack_nvfp4_u32_to_dual_i4`, `f8e4m3_to_f32`, `sign_extend_i4`,
/// `rne_i64_exp2_to_f32_bits_int`, `ieee_f32_mul_bits_int`, `ieee_f32_add_bits_int`, and
/// `butterfly_reduce_32_bits`.
pub fn cpu_nvfp4_inreg_gemv_f32(mat: &DirectNvfp4Matrix, x_f32: &[f32]) -> Vec<f32> {
    let m = mat.m as usize;
    let k = mat.k as usize;
    assert_eq!(x_f32.len(), k, "cpu_nvfp4_inreg_gemv_f32 x length mismatch");
    let num_blks = k / 16;
    let u32_per_row = k / 8;
    let half_s2_bits = ieee_f32_mul_bits_int(0.5_f32.to_bits(), mat.tensor_scale_secondary.to_bits());

    let mut y_out = vec![0.0f32; m];
    y_out.par_iter_mut().enumerate().for_each(|(row, y_slot)| {
        let mut lane_bits = [0u32; 32];
        for lane in 0..32 {
            let mut acc_b = 0u32;
            let mut blk = lane;
            while blk < num_blks {
                let w0 = mat.w_nvfp4_u32[row * u32_per_row + blk * 2];
                let w1 = mat.w_nvfp4_u32[row * u32_per_row + blk * 2 + 1];
                let (qa0, qb0) = unpack_nvfp4_u32_to_dual_i4(w0);
                let (qa1, qb1) = unpack_nvfp4_u32_to_dual_i4(w1);

                let s_idx = row * num_blks + blk;
                let sb = ((mat.w_scale_e4m3_pk[s_idx >> 2] >> ((s_idx & 3) << 3)) & 0xFF) as u8;
                let sc_b = ieee_f32_mul_bits_int(f8e4m3_to_f32(sb).to_bits(), half_s2_bits);

                let xp = &x_f32[blk * 16..(blk + 1) * 16];
                let mut blk_sum_b = 0u32;
                for j in 0..8 {
                    let v0 = sign_extend_i4(((qa0 >> (4 * j)) & 0xF) as u8)
                        + sign_extend_i4(((qb0 >> (4 * j)) & 0xF) as u8);
                    let v1 = sign_extend_i4(((qa1 >> (4 * j)) & 0xF) as u8)
                        + sign_extend_i4(((qb1 >> (4 * j)) & 0xF) as u8);
                    let p0 = ieee_f32_mul_bits_int(
                        rne_i64_exp2_to_f32_bits_int(v0 as i64, 0),
                        xp[j].to_bits(),
                    );
                    let p1 = ieee_f32_mul_bits_int(
                        rne_i64_exp2_to_f32_bits_int(v1 as i64, 0),
                        xp[8 + j].to_bits(),
                    );
                    let pair_b = ieee_f32_add_bits_int(p0, p1);
                    blk_sum_b = ieee_f32_add_bits_int(blk_sum_b, pair_b);
                }
                acc_b = ieee_f32_add_bits_int(acc_b, ieee_f32_mul_bits_int(blk_sum_b, sc_b));
                blk += 32;
            }
            lane_bits[lane] = acc_b;
        }
        *y_slot = f32::from_bits(butterfly_reduce_32_bits(lane_bits));
    });
    y_out
}

/// Execute CPU reference general matrix multiplication matching GPU Kernel 4
/// (`bitlock_swmmac_nvfp4_inreg_gemm_f32`) bit-for-bit over `NVFP4` blocks and column-major packed `i8`
/// activations (`0` `ldexp_f32`, pure-integer dot products and IEEE-754 bit assembly).
///
/// Used by: `crate::verification::gpu_verify_suite` and `engine/tests/exhaustive_parity.rs`.
/// Calls: `decompose_f32_to_int_post_scale`, `StickyAccI64::from_i64`,
/// `StickyAccI64::apply_post_scale`, `StickyAccI64::to_f32_bits`, `unpack_nvfp4_u32_to_dual_i4`,
/// `sign_extend_i8_from_u32`, `sign_extend_i4`, `f8e4m3_to_f32`, `rne_i64_exp2_to_f32_bits_int`,
/// `ieee_f32_mul_bits_int`, and `ieee_f32_add_bits_int`.
pub fn cpu_nvfp4_inreg_gemm_f32(
    mat: &DirectNvfp4Matrix,
    x_packed_colmajor: &[u32],
    n: usize,
    act_scale_exp: i32,
) -> Vec<f32> {
    let m = mat.m as usize;
    let k = mat.k as usize;
    let num_blks = k / 16;
    let u32_per_row = k / 8;
    let k_words_per_col = k / 4;
    assert_eq!(x_packed_colmajor.len(), n * k_words_per_col);
    let s2_ps = decompose_f32_to_int_post_scale(mat.tensor_scale_secondary);
    let half_s2_x_bits = StickyAccI64::from_i64(1, act_scale_exp - 1)
        .apply_post_scale(s2_ps)
        .to_f32_bits();

    let mut c_out = vec![0.0f32; m * n];
    c_out.par_chunks_mut(n).enumerate().for_each(|(row, c_row)| {
        for col_n in 0..n {
            let x_col =
                &x_packed_colmajor[col_n * k_words_per_col..(col_n + 1) * k_words_per_col];
            let mut acc_b = 0u32;
            for blk in 0..num_blks {
                let w0 = mat.w_nvfp4_u32[row * u32_per_row + blk * 2];
                let w1 = mat.w_nvfp4_u32[row * u32_per_row + blk * 2 + 1];
                let (qa0, qb0) = unpack_nvfp4_u32_to_dual_i4(w0);
                let (qa1, qb1) = unpack_nvfp4_u32_to_dual_i4(w1);

                let mut dot_i = 0i32;
                for j in 0..8 {
                    let xw0 = x_col[blk * 4 + (j / 4)];
                    let xi0 = sign_extend_i8_from_u32(xw0 >> (8 * (j & 3)));
                    let v0 = sign_extend_i4(((qa0 >> (4 * j)) & 0xF) as u8)
                        + sign_extend_i4(((qb0 >> (4 * j)) & 0xF) as u8);
                    dot_i += v0 * xi0;

                    let j8 = 8 + j;
                    let xw1 = x_col[blk * 4 + (j8 / 4)];
                    let xi1 = sign_extend_i8_from_u32(xw1 >> (8 * (j8 & 3)));
                    let v1 = sign_extend_i4(((qa1 >> (4 * j)) & 0xF) as u8)
                        + sign_extend_i4(((qb1 >> (4 * j)) & 0xF) as u8);
                    dot_i += v1 * xi1;
                }

                let s_idx = row * num_blks + blk;
                let sb = ((mat.w_scale_e4m3_pk[s_idx >> 2] >> ((s_idx & 3) << 3)) & 0xFF) as u8;
                let sc_b = ieee_f32_mul_bits_int(f8e4m3_to_f32(sb).to_bits(), half_s2_x_bits);
                let dot_b = rne_i64_exp2_to_f32_bits_int(dot_i as i64, 0);
                acc_b = ieee_f32_add_bits_int(acc_b, ieee_f32_mul_bits_int(dot_b, sc_b));
            }
            c_row[col_n] = f32::from_bits(acc_b);
        }
    });
    c_out
}

/// Execute CPU reference lossless split-limb `BF16` general matrix multiplication matching GPU Kernel 7
/// (`bitlock_swmmac_tcas_full_bf16_gemm_f32`) bit-for-bit (`0` `ldexp_f32`, pure-integer math).
///
/// Used by: `crate::cli::commands_bench`, `crate::verification::gpu_verify_suite`, and
/// `engine/tests/exhaustive_parity.rs`.
/// Calls: `sign_extend_i8_from_u32`, `rne_i64_exp2_to_f32_bits_int`, `ieee_f32_mul_bits_int`, and
/// `ieee_f32_add_bits_int`.
pub fn cpu_full_bf16_gemm_f32(
    bufs: &FullBf16GpuBuffers,
    x_packed_colmajor: &[u32],
    n: usize,
    act_scale_exp: i32,
) -> Vec<f32> {
    let m = bufs.m as usize;
    let k = bufs.k as usize;
    let num_blks = k / 16;
    let qwords_per_row = k / 4;
    let u4words_per_row = k / 8;
    let k_words_per_col = k / 4;
    assert_eq!(x_packed_colmajor.len(), n * k_words_per_col);

    let mut c_out = vec![0.0f32; m * n];
    c_out.par_chunks_mut(n).enumerate().for_each(|(row, c_row)| {
        for col_n in 0..n {
            let x_col =
                &x_packed_colmajor[col_n * k_words_per_col..(col_n + 1) * k_words_per_col];
            let mut acc_b = 0u32;

            for blk in 0..num_blks {
                let e_idx = row * num_blks + blk;
                let emax = ((bufs.plane_a_exp_max_packed[e_idx >> 2] >> ((e_idx & 3) << 3)) & 0xFF) as i32;
                if emax != 0 {
                    let qp = &bufs.plane_a_i8_packed[row * qwords_per_row + blk * 4..];
                    let u0 = bufs.w_ulo4_u32[row * u4words_per_row + blk * 2];
                    let u1 = bufs.w_ulo4_u32[row * u4words_per_row + blk * 2 + 1];

                    let mut dot_qhi8 = 0i32;
                    let mut dot_u = 0i32;
                    let mut dot_m = 0i32;

                    for w_idx in 0..4 {
                        let qw = qp[w_idx];
                        let xw = x_col[blk * 4 + w_idx];
                        let u_word = if w_idx < 2 { u0 } else { u1 };
                        let u_nib_base = (w_idx & 1) * 4;
                        for b in 0..4 {
                            let raw_q = sign_extend_i8_from_u32(qw >> (8 * b));
                            if raw_q >= 8 || raw_q <= -8 {
                                let xi = sign_extend_i8_from_u32(xw >> (8 * b));
                                let un = ((u_word >> (4 * (u_nib_base + b))) & 0xF) as i32;
                                dot_qhi8 += raw_q * xi;
                                dot_u += un * xi;
                                dot_m += xi;
                            }
                        }
                    }

                    let dot_top = (dot_qhi8 << 4) + dot_u - 7 * dot_m;
                    let term_b =
                        rne_i64_exp2_to_f32_bits_int(dot_top as i64, emax - 137 + act_scale_exp);
                    acc_b = ieee_f32_add_bits_int(acc_b, term_b);
                }
            }

            let mut rem_b = 0u32;
            let t_begin = bufs.row_tail_offsets[row] as usize;
            let t_end = bufs.row_tail_offsets[row + 1] as usize;
            for t in t_begin..t_end {
                let k_idx = bufs.tail_k_indices[t] as usize;
                let meta = bufs.tail_sm8_meta[t];
                let sign = (meta >> 7) & 1;
                let exp = (meta >> 8) & 0xFF;
                let mant = meta & 0x7F;
                let w_b = (sign << 31) | (exp << 23) | (mant << 16);
                let x_word = x_col[k_idx >> 2];
                let x_i8 = sign_extend_i8_from_u32(x_word >> (8 * (k_idx & 3)));
                let x_b = rne_i64_exp2_to_f32_bits_int(x_i8 as i64, act_scale_exp);
                rem_b = ieee_f32_add_bits_int(rem_b, ieee_f32_mul_bits_int(w_b, x_b));
            }

            let e_begin = bufs.row_esc_offsets[row] as usize;
            let e_end = bufs.row_esc_offsets[row + 1] as usize;
            for e in e_begin..e_end {
                let k_idx = bufs.esc_k_indices[e] as usize;
                let w_b = bufs.esc_raw_hi16[e];
                let x_word = x_col[k_idx >> 2];
                let x_i8 = sign_extend_i8_from_u32(x_word >> (8 * (k_idx & 3)));
                let x_b = rne_i64_exp2_to_f32_bits_int(x_i8 as i64, act_scale_exp);
                rem_b = ieee_f32_add_bits_int(rem_b, ieee_f32_mul_bits_int(w_b, x_b));
            }

            c_row[col_n] = f32::from_bits(ieee_f32_add_bits_int(acc_b, rem_b));
        }
    });
    c_out
}

/// Execute CPU reference paired-`BF16` general matrix-vector multiplication matching GPU Kernel 9
/// (`bitlock_native_bf16_gemv_f32`) bit-for-bit via pure-integer IEEE-754 bit operations (`0` float inner loops).
///
/// Used by: `crate::cli::commands_bench` and `crate::verification::gpu_verify_suite`.
/// Calls: `ieee_f32_mul_bits_int`, `ieee_f32_add_bits_int`, and `butterfly_reduce_32_bits`.
pub fn cpu_native_bf16_gemv_f32(
    w_bf16_pairs: &[u32],
    x_f32: &[f32],
    m: usize,
    k: usize,
) -> Vec<f32> {
    assert_eq!(k % 16, 0, "cpu_native_bf16_gemv_f32 requires K % 16 == 0");
    assert_eq!(w_bf16_pairs.len(), m * (k / 2));
    assert_eq!(x_f32.len(), k);
    let num_blks = k / 16;
    let pairs_per_row = k / 2;

    let mut y_out = vec![0.0f32; m];
    y_out.par_iter_mut().enumerate().for_each(|(row, y_slot)| {
        let mut lane_bits = [0u32; 32];
        for lane in 0..32 {
            let mut acc_b = 0u32;
            let mut blk = lane;
            while blk < num_blks {
                let wp = &w_bf16_pairs[row * pairs_per_row + blk * 8..];
                let xp = &x_f32[blk * 16..];
                for i in 0..8 {
                    let pair = wp[i];
                    let p_lo = ieee_f32_mul_bits_int(pair << 16, xp[2 * i].to_bits());
                    let p_hi =
                        ieee_f32_mul_bits_int(pair & 0xFFFF_0000, xp[2 * i + 1].to_bits());
                    acc_b = ieee_f32_add_bits_int(acc_b, ieee_f32_add_bits_int(p_lo, p_hi));
                }
                blk += 32;
            }
            lane_bits[lane] = acc_b;
        }
        *y_slot = f32::from_bits(butterfly_reduce_32_bits(lane_bits));
    });
    y_out
}

/// Execute CPU reference paired-`BF16` general matrix multiplication matching GPU Kernel 10
/// (`bitlock_native_bf16_gemm_f32`) bit-for-bit (`0` `ldexp_f32`, pure-integer IEEE-754 bit operations).
///
/// Used by: `crate::cli::commands_bench`, `crate::verification::gpu_verify_suite`, and
/// `engine/tests/exhaustive_parity.rs`.
/// Calls: `sign_extend_i8_from_u32`, `rne_i64_exp2_to_f32_bits_int`, `ieee_f32_mul_bits_int`, and
/// `ieee_f32_add_bits_int`.
pub fn cpu_native_bf16_gemm_f32(
    w_bf16_pairs: &[u32],
    x_packed_colmajor: &[u32],
    m: usize,
    n: usize,
    k: usize,
    act_scale_exp: i32,
) -> Vec<f32> {
    assert_eq!(k % 16, 0, "cpu_native_bf16_gemm_f32 requires K % 16 == 0");
    assert_eq!(w_bf16_pairs.len(), m * (k / 2));
    let k_words_per_col = k / 4;
    assert_eq!(x_packed_colmajor.len(), n * k_words_per_col);
    let num_blks = k / 16;
    let pairs_per_row = k / 2;

    let mut c_out = vec![0.0f32; m * n];
    c_out.par_chunks_mut(n).enumerate().for_each(|(row, c_row)| {
        for col_n in 0..n {
            let x_col =
                &x_packed_colmajor[col_n * k_words_per_col..(col_n + 1) * k_words_per_col];
            let mut acc_b = 0u32;
            for blk in 0..num_blks {
                let wp = &w_bf16_pairs[row * pairs_per_row + blk * 8..];
                let mut sum_b = 0u32;
                for w_idx in 0..4 {
                    let xw = x_col[blk * 4 + w_idx];
                    for p in 0..2 {
                        let pair = wp[w_idx * 2 + p];
                        let xi0 = sign_extend_i8_from_u32(xw >> (8 * (2 * p)));
                        let xi1 = sign_extend_i8_from_u32(xw >> (8 * (2 * p + 1)));
                        let x0_b = rne_i64_exp2_to_f32_bits_int(xi0 as i64, act_scale_exp);
                        let x1_b = rne_i64_exp2_to_f32_bits_int(xi1 as i64, act_scale_exp);
                        let m0 = ieee_f32_mul_bits_int(pair << 16, x0_b);
                        let m1 = ieee_f32_mul_bits_int(pair & 0xFFFF_0000, x1_b);
                        sum_b = ieee_f32_add_bits_int(sum_b, ieee_f32_add_bits_int(m0, m1));
                    }
                }
                acc_b = ieee_f32_add_bits_int(acc_b, sum_b);
            }
            c_row[col_n] = f32::from_bits(acc_b);
        }
    });
    c_out
}

/// Execute CPU reference `ExactFunnel` Plane-A general matrix-vector multiplication matching GPU
/// Kernel 8 (`bitlock_tcas_funnel_gemv_f32`) bit-for-bit (`0` `ldexp_f32`, pure-integer bit operations).
///
/// Used by: `crate::cli::commands_bench`, `crate::verification::gpu_verify_suite`, and
/// `engine/tests/exhaustive_parity.rs`.
/// Calls: `sign_extend_i8_from_u32`, `rne_i64_exp2_to_f32_bits_int`, `ieee_f32_mul_bits_int`,
/// `ieee_f32_add_bits_int`, `StickyAccI64::from_f32_bits`, `StickyAccI64::apply_post_scale`,
/// `StickyAccI64::to_f32_bits`, and `butterfly_reduce_32_bits`.
pub fn cpu_funnel_gemv_f32(mat: &ExactFunnelMatrix, x_f32: &[f32]) -> Vec<f32> {
    let m = mat.m as usize;
    let k = mat.k as usize;
    assert_eq!(x_f32.len(), k, "cpu_funnel_gemv_f32 x length mismatch");
    let num_blks = k / 16;
    let qwords_per_row = k / 4;

    let mut y_out = vec![0.0f32; m];
    y_out.par_iter_mut().enumerate().for_each(|(row, y_slot)| {
        let mut lane_bits = [0u32; 32];
        for lane in 0..32 {
            let mut acc_b = 0u32;
            let mut blk = lane;
            while blk < num_blks {
                let e_idx = row * num_blks + blk;
                let emax = ((mat.plane_a_exp_max_packed[e_idx >> 2] >> ((e_idx & 3) << 3)) & 0xFF) as i32;
                if emax != 0 {
                    let qp = &mat.plane_a_i8_packed[row * qwords_per_row + blk * 4..];
                    let qw0 = qp[0];
                    let qw1 = qp[1];
                    let qw2 = qp[2];
                    let qw3 = qp[3];
                    let xp = &x_f32[blk * 16..(blk + 1) * 16];
                    let mut blk_sum_b = 0u32;
                    for b in 0..4 {
                        let v0 = sign_extend_i8_from_u32(qw0 >> (8 * b));
                        let v1 = sign_extend_i8_from_u32(qw1 >> (8 * b));
                        let v2 = sign_extend_i8_from_u32(qw2 >> (8 * b));
                        let v3 = sign_extend_i8_from_u32(qw3 >> (8 * b));
                        let p0 = ieee_f32_mul_bits_int(
                            rne_i64_exp2_to_f32_bits_int(v0 as i64, 0),
                            xp[b].to_bits(),
                        );
                        let p1 = ieee_f32_mul_bits_int(
                            rne_i64_exp2_to_f32_bits_int(v1 as i64, 0),
                            xp[4 + b].to_bits(),
                        );
                        let p2 = ieee_f32_mul_bits_int(
                            rne_i64_exp2_to_f32_bits_int(v2 as i64, 0),
                            xp[8 + b].to_bits(),
                        );
                        let p3 = ieee_f32_mul_bits_int(
                            rne_i64_exp2_to_f32_bits_int(v3 as i64, 0),
                            xp[12 + b].to_bits(),
                        );
                        let s01 = ieee_f32_add_bits_int(p0, p1);
                        let s012 = ieee_f32_add_bits_int(s01, p2);
                        let s0123 = ieee_f32_add_bits_int(s012, p3);
                        blk_sum_b = ieee_f32_add_bits_int(blk_sum_b, s0123);
                    }
                    let scaled_b = StickyAccI64::from_f32_bits(blk_sum_b)
                        .apply_post_scale(BitLockIntPostScale {
                            sig24_u32: 1 << 23,
                            exp2_i16: (emax - 133 + 1) as i16,
                            flags_u16: BITLOCK_POST_SCALE_FLAG_POW2,
                        })
                        .to_f32_bits();
                    // Preserve signed zero if `blk_sum_b` was `-0.0` (`0x8000_0000`).
                    let term_b = if (blk_sum_b & 0x7FFF_FFFF) == 0 {
                        blk_sum_b
                    } else {
                        scaled_b
                    };
                    acc_b = ieee_f32_add_bits_int(acc_b, term_b);
                }
                blk += 32;
            }
            lane_bits[lane] = acc_b;
        }
        *y_slot = f32::from_bits(butterfly_reduce_32_bits(lane_bits));
    });
    y_out
}

/// Execute CPU reference `ExactFunnel` Plane-A general matrix multiplication matching GPU Kernel 6
/// (`bitlock_swmmac_tcas_plane_a_gemm_f32`) bit-for-bit (`0` `ldexp_f32`, pure-integer dot products).
///
/// Used by: Public CPU reference API (`crate::backends::cpu`).
/// Calls: `sign_extend_i8_from_u32`, `rne_i64_exp2_to_f32_bits_int`, and `ieee_f32_add_bits_int`.
pub fn cpu_funnel_plane_a_gemm_f32(
    mat: &ExactFunnelMatrix,
    x_packed_colmajor: &[u32],
    n: usize,
    act_scale_exp: i32,
) -> Vec<f32> {
    let m = mat.m as usize;
    let k = mat.k as usize;
    let num_blks = k / 16;
    let qwords_per_row = k / 4;
    let k_words_per_col = k / 4;
    assert_eq!(x_packed_colmajor.len(), n * k_words_per_col);

    let mut c_out = vec![0.0f32; m * n];
    c_out.par_chunks_mut(n).enumerate().for_each(|(row, c_row)| {
        for col_n in 0..n {
            let x_col =
                &x_packed_colmajor[col_n * k_words_per_col..(col_n + 1) * k_words_per_col];
            let mut acc_b = 0u32;
            for blk in 0..num_blks {
                let e_idx = row * num_blks + blk;
                let emax = ((mat.plane_a_exp_max_packed[e_idx >> 2] >> ((e_idx & 3) << 3)) & 0xFF) as i32;
                if emax != 0 {
                    let qp = &mat.plane_a_i8_packed[row * qwords_per_row + blk * 4..];
                    let mut dot_i = 0i32;
                    for w_idx in 0..4 {
                        let qw = qp[w_idx];
                        let xw = x_col[blk * 4 + w_idx];
                        for b in 0..4 {
                            let wv = sign_extend_i8_from_u32(qw >> (8 * b));
                            let xv = sign_extend_i8_from_u32(xw >> (8 * b));
                            dot_i += wv * xv;
                        }
                    }
                    let term_b =
                        rne_i64_exp2_to_f32_bits_int(dot_i as i64, emax - 133 + act_scale_exp);
                    acc_b = ieee_f32_add_bits_int(acc_b, term_b);
                }
            }
            c_row[col_n] = f32::from_bits(acc_b);
        }
    });
    c_out
}

// ============================================================================
// Stage 3: Two-Plane ExactFunnel Cauchy-Schwarz Survivor Filter & Patchers
// ============================================================================

/// Filter `n` columns of Plane-A approximate vocabulary scores (`scores_colmajor[col_n * m + row_m]`)
/// using conservative per-row Cauchy-Schwarz bounds `err = row_err_f32[row_m] * x_l2_norms[col_n]`.
///
/// Used by: `cpu_vnni_exact_funnel_exec_with_companions` and `crate::runtime::funnel_executor`.
/// Calls: `f32::is_finite`.
pub fn cpu_exact_funnel_filter_f32(
    scores_colmajor: &[f32],
    row_err_f32: &[f32],
    x_l2_norms: &[f32],
    m: usize,
    n: usize,
) -> (Vec<Vec<u32>>, usize) {
    let mut survivors = Vec::with_capacity(n);
    let mut total = 0usize;
    for col_n in 0..n {
        let xn = x_l2_norms[col_n];
        let mut max_lb = f32::NEG_INFINITY;
        for row_m in 0..m {
            let sa = scores_colmajor[col_n * m + row_m];
            let err = row_err_f32[row_m] * xn;
            if sa.is_finite() && err.is_finite() {
                let lb = sa - err;
                if lb > max_lb {
                    max_lb = lb;
                }
            }
        }
        let mut col_surv = Vec::new();
        for row_m in 0..m {
            let sa = scores_colmajor[col_n * m + row_m];
            let err = row_err_f32[row_m] * xn;
            if !sa.is_finite() || !err.is_finite() || (sa + err) >= max_lb {
                col_surv.push(row_m as u32);
            }
        }
        total += col_surv.len();
        survivors.push(col_surv);
    }
    (survivors, total)
}

/// Filter a single token column of Plane-A approximate scores via conservative Cauchy-Schwarz
/// intervals and evaluate exact `f64` dot products on surviving rows (`0` greedy argmax divergence).
///
/// Used by: `exact_funnel_patch_gemv` and `exact_funnel_patch_gemm`.
/// Calls: `ExactFunnelMatrix::row_total_err_bound`, `ExactFunnelMatrix::eval_row_exact_f64`, and
/// `next_up_f32_pos`.
fn exact_funnel_patch_column(
    mat: &ExactFunnelMatrix,
    y_col: &[f32],
    x_col_f64: &[f64],
    x_l2_norm: f64,
    out_col: &mut [f32],
) -> usize {
    let m = mat.m as usize;
    let k = mat.k as usize;
    debug_assert_eq!(y_col.len(), m);
    debug_assert_eq!(out_col.len(), m);
    out_col.copy_from_slice(y_col);
    if m == 0 {
        return 0;
    }

    let mut best_lb = f64::NEG_INFINITY;
    let mut row_bounds = Vec::with_capacity(m);
    for r in 0..m {
        let sa = y_col[r] as f64;
        if !sa.is_finite() || mat.row_has_nonfinite[r] {
            row_bounds.push((f64::NEG_INFINITY, f64::INFINITY));
            continue;
        }
        let err = mat.row_total_err_bound(r, x_l2_norm, k);
        let lb = sa - err;
        let ub = sa + err;
        if lb > best_lb {
            best_lb = lb;
        }
        row_bounds.push((lb, ub));
    }

    let mut survivors = Vec::new();
    for (r, &(_lb, ub)) in row_bounds.iter().enumerate() {
        if ub >= best_lb {
            survivors.push(r);
        }
    }
    if survivors.is_empty() {
        survivors.extend(0..m);
    }

    let mut best_row = survivors[0];
    let mut best_exact = f64::NEG_INFINITY;
    let mut best_is_nan = false;

    for &r in &survivors {
        let exact = mat.eval_row_exact_f64(r, x_col_f64);
        out_col[r] = exact as f32;
        if exact.is_nan() {
            if !best_is_nan {
                best_row = r;
                best_exact = exact;
                best_is_nan = true;
            }
        } else if !best_is_nan
            && (best_exact == f64::NEG_INFINITY
                && best_row == survivors[0]
                && r == survivors[0]
                || exact > best_exact)
        {
            best_row = r;
            best_exact = exact;
        }
    }

    let mut max_other_f32 = f32::NEG_INFINITY;
    for (r, &val) in out_col.iter().enumerate() {
        if r != best_row && val > max_other_f32 {
            max_other_f32 = val;
        }
    }
    if !best_is_nan && out_col[best_row] <= max_other_f32 {
        out_col[best_row] = next_up_f32_pos(max_other_f32);
    }

    survivors.len()
}

/// Filter single-token Plane-A logits `y_plane_a[M]` via Cauchy-Schwarz bounds and patch surviving rows.
///
/// Used by: `crate::cli::commands_bench`, `crate::codec::exact_funnel_planes`,
/// `crate::verification::backend_bench_runner`, and `engine/tests/exhaustive_parity.rs`.
/// Calls: `exact_funnel_patch_column`.
pub fn exact_funnel_patch_gemv(
    mat: &ExactFunnelMatrix,
    y_plane_a: &[f32],
    x_f32: &[f32],
) -> (Vec<f32>, usize) {
    let m = mat.m as usize;
    let k = mat.k as usize;
    assert_eq!(y_plane_a.len(), m, "exact_funnel_patch_gemv y_plane_a len mismatch");
    assert_eq!(x_f32.len(), k, "exact_funnel_patch_gemv x_f32 len mismatch");

    let mut x_f64 = Vec::with_capacity(k);
    let mut x_l2_sq = 0.0_f64;
    for &xv in x_f32 {
        let xd = xv as f64;
        x_f64.push(xd);
        x_l2_sq += xd * xd;
    }
    let x_l2_norm = x_l2_sq.sqrt();

    let mut out = vec![0.0f32; m];
    let n_surv = exact_funnel_patch_column(mat, y_plane_a, &x_f64, x_l2_norm, &mut out);
    (out, n_surv)
}

/// Filter batched row-major Plane-A logits `c_plane_a[M, N]` and patch surviving rows (`0` `ldexp_f32`).
///
/// Used by: `crate::codec::exact_funnel_planes`, `crate::verification::backend_bench_runner`, and
/// `engine/tests/exhaustive_parity.rs`.
/// Calls: `sign_extend_i8_from_u32`, `rne_i64_exp2_to_f32_bits_int`, and `exact_funnel_patch_column`.
pub fn exact_funnel_patch_gemm(
    mat: &ExactFunnelMatrix,
    c_plane_a: &[f32],
    x_packed_colmajor: &[u32],
    n: usize,
    act_scale_exp: i32,
) -> (Vec<f32>, usize) {
    let m = mat.m as usize;
    let k = mat.k as usize;
    let k_words_per_col = k / 4;
    assert_eq!(c_plane_a.len(), m * n, "exact_funnel_patch_gemm c_plane_a len mismatch");
    assert_eq!(
        x_packed_colmajor.len(),
        n * k_words_per_col,
        "exact_funnel_patch_gemm x_packed_colmajor len mismatch"
    );

    let per_col: Vec<(Vec<f32>, usize)> = (0..n)
        .into_par_iter()
        .map(|col| {
            let x_words =
                &x_packed_colmajor[col * k_words_per_col..(col + 1) * k_words_per_col];
            let mut x_col_f64 = Vec::with_capacity(k);
            let mut x_l2_sq = 0.0_f64;
            for &xw in x_words {
                for b in 0..4 {
                    let xi8 = sign_extend_i8_from_u32(xw >> (8 * b));
                    let xd =
                        f32::from_bits(rne_i64_exp2_to_f32_bits_int(xi8 as i64, act_scale_exp))
                            as f64;
                    x_col_f64.push(xd);
                    x_l2_sq += xd * xd;
                }
            }
            let x_l2_norm = x_l2_sq.sqrt();
            let mut y_col = Vec::with_capacity(m);
            for r in 0..m {
                y_col.push(c_plane_a[r * n + col]);
            }
            let mut out_col = vec![0.0f32; m];
            let surv =
                exact_funnel_patch_column(mat, &y_col, &x_col_f64, x_l2_norm, &mut out_col);
            (out_col, surv)
        })
        .collect();

    let mut c_out = vec![0.0f32; m * n];
    let mut total_surv = 0usize;
    for (col, (col_vec, surv)) in per_col.into_iter().enumerate() {
        total_surv += surv;
        for r in 0..m {
            c_out[r * n + col] = col_vec[r];
        }
    }
    (c_out, total_surv)
}

// ============================================================================
// Stage 4: Register-Resident Pure-Integer Zen 4 AVX-512 VNNI/VBMI Evaluators
//          Across Swizzled Tiles (`subfmt 1..21`)
// ============================================================================

#[derive(Clone, Copy)]
struct DecodedTileRowScales {
    sc_hi: [BitLockIntPostScale; 16],
    sc_lo: [BitLockIntPostScale; 16],
    zp_eff: [BitLockIntPostScale; 16],
    has_zp: bool,
    raw_e_top: [u8; 16],
    raw_sc_bits: [u32; 16],
}

impl Default for DecodedTileRowScales {
    /// Construct unit `DecodedTileRowScales` (`1.0` high scale, zero low scale and zero-point) for `16` tile rows.
    ///
    /// Used by: `decode_tile_scales_int`.
    /// Calls: `BitLockIntPostScale::default`.
    fn default() -> Self {
        let unit = BitLockIntPostScale {
            sig24_u32: 1 << 23,
            exp2_i16: 1,
            flags_u16: BITLOCK_POST_SCALE_FLAG_POW2,
        };
        Self {
            sc_hi: [unit; 16],
            sc_lo: [BitLockIntPostScale::default(); 16],
            zp_eff: [BitLockIntPostScale::default(); 16],
            has_zp: false,
            raw_e_top: [0; 16],
            raw_sc_bits: [0x3F80_0000; 16],
        }
    }
}

/// Decode the per-tile `16`-row scale/zero-point header (`TILE_SCALE_*`) into pure-integer
/// `BitLockIntPostScale` descriptors (`0` floating-point arithmetic).
///
/// Used by: `eval_v3_single_chunk_vnni_into_accs`.
/// Calls: `DecodedTileRowScales::default` and `decompose_f32_to_int_post_scale`.
#[inline]
fn decode_tile_scales_int(
    hdr: &SwizzledTilePlaneHeader,
    sc_raw: &[u8],
    native_dtype: u8,
) -> Result<DecodedTileRowScales, String> {
    let mut out = DecodedTileRowScales::default();
    match hdr.scale_fmt {
        TILE_SCALE_NONE => {}
        TILE_SCALE_BF16_16 => {
            for r in 0..16 {
                let bf = u16::from_le_bytes([sc_raw[2 * r], sc_raw[2 * r + 1]]);
                let bits = (bf as u32) << 16;
                out.raw_sc_bits[r] = bits;
                out.sc_hi[r] = decompose_f32_to_int_post_scale(f32::from_bits(bits));
            }
        }
        TILE_SCALE_F32_16 => {
            for r in 0..16 {
                let bits = u32::from_le_bytes(sc_raw[4 * r..4 * r + 4].try_into().unwrap());
                out.raw_sc_bits[r] = bits;
                out.sc_hi[r] = decompose_f32_to_int_post_scale(f32::from_bits(bits));
            }
        }
        TILE_SCALE_BF16_PAIR_16 => {
            for r in 0..16 {
                let bh = u16::from_le_bytes([sc_raw[2 * r], sc_raw[2 * r + 1]]);
                let bl = u16::from_le_bytes([sc_raw[32 + 2 * r], sc_raw[32 + 2 * r + 1]]);
                out.raw_sc_bits[r] = (bh as u32) << 16;
                out.sc_hi[r] = decompose_f32_to_int_post_scale(f32::from_bits((bh as u32) << 16));
                out.sc_lo[r] = decompose_f32_to_int_post_scale(f32::from_bits((bl as u32) << 16));
            }
        }
        TILE_SCALE_F32_AFFINE_16 => {
            for r in 0..16 {
                let s_bits = u32::from_le_bytes(sc_raw[4 * r..4 * r + 4].try_into().unwrap());
                let z_bits =
                    u32::from_le_bytes(sc_raw[64 + 4 * r..64 + 4 * r + 4].try_into().unwrap());
                out.raw_sc_bits[r] = s_bits;
                out.sc_hi[r] = decompose_f32_to_int_post_scale(f32::from_bits(s_bits));
                if (z_bits & 0x7FFF_FFFF) != 0 {
                    out.has_zp = true;
                }
                out.zp_eff[r] = decompose_f32_to_int_post_scale(f32::from_bits(z_bits));
            }
        }
        TILE_SCALE_EXP8_16 => {
            let exp_bias: i32 = match hdr.subfmt {
                TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4 => {
                    if native_dtype == BITLOCK_DTYPE_F16 {
                        29
                    } else {
                        141
                    }
                }
                TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4 => 148,
                TILE_SUBFMT_BF16_8OCT_11BIT => 141,
                TILE_SUBFMT_FP16_8OCT_14BIT => 32,
                TILE_SUBFMT_FP32_8OCT_27BIT => 157,
                TILE_SUBFMT_FP8_8OCT_7BIT => 17,
                _ => 141,
            };
            for r in 0..16 {
                let e_top = sc_raw[r];
                out.raw_e_top[r] = e_top;
                out.sc_hi[r] = if e_top == 0 {
                    BitLockIntPostScale {
                        sig24_u32: 0,
                        exp2_i16: 0,
                        flags_u16: crate::codec::descriptor_types::BITLOCK_POST_SCALE_FLAG_ZERO,
                    }
                } else {
                    BitLockIntPostScale {
                        sig24_u32: 1 << 23,
                        exp2_i16: ((e_top as i32) - exp_bias + 1) as i16,
                        flags_u16: BITLOCK_POST_SCALE_FLAG_POW2,
                    }
                };
            }
        }
        _ => return Err(format!("unknown swizzled tile scale_fmt {}", hdr.scale_fmt)),
    }
    Ok(out)
}

#[derive(Clone, Copy)]
enum DualStickyAcc {
    I64(StickyAccI64),
    U128(StickySuperAccU128),
}

impl DualStickyAcc {
    /// Construct a zero-initialized `DualStickyAcc` (`StickySuperAccU128` when `use_u128` is true, else `StickyAccI64`).
    ///
    /// Used by: `eval_v3_single_chunk_vnni_into_accs`, `eval_raw_passthrough_vnni_into_accs`,
    /// `cpu_vnni_swizzled_v3_linear_exec_with_companions`, `cpu_vnni_exact_funnel_exec_with_companions`,
    /// `cpu_vnni_moe_grouped_linear_exec_with_isa`, and `cpu_vnni_moe_experts_swiglu_exec_with_isa`.
    /// Calls: `StickySuperAccU128::zero` and `StickyAccI64::zero`.
    #[inline]
    fn zero(use_u128: bool) -> Self {
        if use_u128 {
            Self::U128(StickySuperAccU128::zero())
        } else {
            Self::I64(StickyAccI64::zero())
        }
    }

    /// Scale signed `64`-bit dot product `c * 2^exp2` by `sc` in pure integer and merge into `self`.
    ///
    /// Used by: `eval_swizzled_tile_row_all_subfmts`, `eval_v3_single_chunk_vnni_into_accs`, and
    /// `eval_raw_passthrough_vnni_into_accs`.
    /// Calls: `StickyAccI64::from_i64_scaled_post`, `StickyAccI64::merge`,
    /// `StickySuperAccU128::from_i64_scaled_post`, and `StickySuperAccU128::merge`.
    #[inline]
    fn add_i64_scaled(&mut self, c: i64, exp2: i32, sc: BitLockIntPostScale) {
        if c == 0 {
            return;
        }
        match self {
            Self::I64(a) => {
                *a = a.merge(StickyAccI64::from_i64_scaled_post(c, exp2, sc));
            }
            Self::U128(a) => {
                *a = a.merge(StickySuperAccU128::from_i64_scaled_post(c, exp2, sc));
            }
        }
    }

    /// Merge dyadic power-of-two integer contribution `c * 2^exp2` directly into `self`.
    ///
    /// Used by: `eval_swizzled_tile_row_all_subfmts`, `eval_v3_single_chunk_vnni_into_accs`, and
    /// `eval_raw_passthrough_vnni_into_accs`.
    /// Calls: `StickyAccI64::from_i64`, `StickyAccI64::merge`, `StickySuperAccU128::from_i64`, and
    /// `StickySuperAccU128::merge`.
    #[inline]
    fn add_i64_pow2(&mut self, c: i64, exp2: i32) {
        if c == 0 {
            return;
        }
        match self {
            Self::I64(a) => {
                *a = a.merge(StickyAccI64::from_i64(c, exp2));
            }
            Self::U128(a) => {
                *a = a.merge(StickySuperAccU128::from_i64(c, exp2));
            }
        }
    }

    /// Merge another `DualStickyAcc` (`I64` or `U128`) into `self` preserving sticky rounding bits.
    ///
    /// Used by: `eval_v3_single_chunk_vnni_into_accs`, `eval_raw_passthrough_vnni_into_accs`,
    /// `cpu_vnni_moe_grouped_linear_exec_with_isa`, and `cpu_vnni_moe_experts_swiglu_exec_with_isa`.
    /// Calls: `StickyAccI64::merge`, `StickySuperAccU128::merge`, `StickySuperAccU128::to_sticky_i64`,
    /// and `StickySuperAccU128::from_i64`.
    #[inline]
    fn merge_other(&mut self, other: Self) {
        match (self, other) {
            (Self::I64(a), Self::I64(b)) => *a = a.merge(b),
            (Self::U128(a), Self::U128(b)) => *a = a.merge(b),
            (Self::I64(a), Self::U128(b)) => *a = a.merge(b.to_sticky_i64()),
            (Self::U128(a), Self::I64(b)) => {
                *a = a.merge(StickySuperAccU128::from_i64(b.acc, b.exp2));
            }
        }
    }

    /// Apply integer `post` scale, merge optional unpacked `bias_elem`, and write single-step RNE `out_dtype` bytes.
    ///
    /// Used by: `write_accs_with_epilogue`, `cpu_vnni_moe_grouped_linear_exec_with_isa`, and
    /// `cpu_vnni_moe_experts_swiglu_exec_with_isa`.
    /// Calls: `StickyAccI64::apply_post_scale`, `StickyAccI64::from_i64`, `StickyAccI64::merge`,
    /// `StickyAccI64::write_to_dtype_bytes`, `StickySuperAccU128::apply_post_scale_u128`,
    /// `StickySuperAccU128::canonicalize`, `StickySuperAccU128::merge`, and
    /// `StickySuperAccU128::write_to_dtype_bytes`.
    #[inline]
    fn apply_post_scale_and_write(
        self,
        post: BitLockIntPostScale,
        bias_elem: Option<UnpackedIntElem>,
        out_dtype: u8,
        out_bytes: &mut [u8],
        dst_idx: usize,
    ) {
        match self {
            Self::I64(a) => {
                let mut s = a.apply_post_scale(post);
                if let Some(bu) = bias_elem {
                    if bu.sig != 0 {
                        let signed_b = if bu.sign != 0 {
                            0u64.wrapping_sub(bu.sig) as i64
                        } else {
                            bu.sig as i64
                        };
                        s = s.merge(StickyAccI64::from_i64(signed_b, bu.exp2));
                    }
                }
                s.write_to_dtype_bytes(out_dtype, out_bytes, dst_idx);
            }
            Self::U128(a) => {
                let mut s = a.apply_post_scale_u128(post);
                if let Some(bu) = bias_elem {
                    if bu.sig != 0 {
                        s = s.merge(
                            (StickySuperAccU128 {
                                sign: bu.sign,
                                hi: 0,
                                lo: bu.sig,
                                exp2: bu.exp2,
                            })
                            .canonicalize(),
                        );
                    }
                }
                s.write_to_dtype_bytes(out_dtype, out_bytes, dst_idx);
            }
        }
    }

    /// Apply integer `post` scale and round `self` to `f32` via pure-integer RNE bit conversion.
    ///
    /// Used by: `write_accs_with_epilogue` and `cpu_vnni_exact_funnel_exec_with_companions`.
    /// Calls: `StickyAccI64::apply_post_scale`, `StickyAccI64::to_f32_bits`,
    /// `StickySuperAccU128::apply_post_scale_u128`, and `StickySuperAccU128::to_f32_bits`.
    #[inline]
    fn to_f32_after_post_scale(self, post: BitLockIntPostScale) -> f32 {
        match self {
            Self::I64(a) => f32::from_bits(a.apply_post_scale(post).to_f32_bits()),
            Self::U128(a) => f32::from_bits(a.apply_post_scale_u128(post).to_f32_bits()),
        }
    }
}

/// Reconstruct the signed `8`/`16`/`24`-bit integer activation limb value at element `j` (`0..63`)
/// matching the exact integer semantics of the `AVX-512 VNNI`/`VBMI` tile microkernels across `subfmt 1..21`.
///
/// Used by: `eval_swizzled_byte_limb_row_i64`, `eval_swizzled_wmma_iu4_row_i64`,
/// `eval_swizzled_evod_iu4_row_i64`, `eval_swizzled_2of4_iu4_sub16_dots_i64`,
/// `eval_swizzled_2of4_iu8_row_i64`, `eval_swizzled_nvfp4_sub16_dots_i64`, and
/// `eval_swizzled_subfmt21_row_i64`.
/// Calls: None (pure integer limb assembly).
#[inline]
fn scalar_act_q_at(act: &CpuSlicedActBlock64, j: usize) -> i64 {
    match act.num_limbs {
        0 => 0,
        1 => act.b2_s8[j] as i64,
        2 => ((act.b2_s8[j] as i64) << 8) | (act.b1_u8[j] as i64),
        _ => {
            ((act.b2_s8[j] as i64) << 16)
                | ((act.b1_u8[j] as i64) << 8)
                | (act.b0_u8[j] as i64)
        }
    }
}

/// Compute the `64`-element integer dot product of one Wave32-swizzled `8`-bit weight limb row
/// (`va_1024`, signed or unsigned) against `act` using `AVX-512 VNNI` or bit-identical scalar integer math.
///
/// Used by: `eval_swizzled_tile_row_all_subfmts`.
/// Calls: `avx512_vnni_swizzled_byte_limb_dot_i64` and `scalar_act_q_at`.
#[inline]
fn eval_swizzled_byte_limb_row_i64(
    va_1024: &[u8],
    row_r: usize,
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
            avx512_vnni_swizzled_byte_limb_dot_i64(va_1024.as_ptr(), row_r, w_is_signed, act)
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx512;

    let mut dot = 0i64;
    for g in 0..4usize {
        for half in 0..2usize {
            let lane = (half << 4) | row_r;
            let base_j = g * 16 + half * 8;
            let off = g * 256 + lane * 8;
            for b in 0..8usize {
                let wv = if w_is_signed {
                    (va_1024[off + b] as i8) as i64
                } else {
                    va_1024[off + b] as i64
                };
                dot += wv * scalar_act_q_at(act, base_j + b);
            }
        }
    }
    dot
}

/// Compute the `64`-element integer dot product of one `WMMA`-swizzled `4`-bit weight row (`va_512`,
/// signed `i4`, unsigned `u4`, or `2 * E2M1`) against `act` via `AVX-512 VNNI` or scalar integer math.
///
/// Used by: `eval_swizzled_tile_row_all_subfmts`.
/// Calls: `avx512_vnni_swizzled_wmma_iu4_dot_i64`, `sign_extend_i4`, and `scalar_act_q_at`.
#[inline]
fn eval_swizzled_wmma_iu4_row_i64(
    va_512: &[u8],
    row_r: usize,
    kind: u8,
    act: &CpuSlicedActBlock64,
    use_avx512: bool,
) -> i64 {
    if act.num_limbs == 0 {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
        return unsafe {
            avx512_vnni_swizzled_wmma_iu4_dot_i64(va_512.as_ptr(), row_r, kind, act)
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx512;

    let mut dot = 0i64;
    for s in 0..2usize {
        for half in 0..2usize {
            let lane = (half << 4) | row_r;
            let base_j = s * 32 + half * 16;
            let off = s * 256 + lane * 8;
            for b in 0..8usize {
                let vb = va_512[off + b];
                let n0 = vb & 0xF;
                let n1 = vb >> 4;
                let (w0, w1) = match kind {
                    1 => (n0 as i64, n1 as i64),
                    2 => (
                        LUT_E2M1_2X_I8[n0 as usize] as i64,
                        LUT_E2M1_2X_I8[n1 as usize] as i64,
                    ),
                    _ => (sign_extend_i4(n0) as i64, sign_extend_i4(n1) as i64),
                };
                dot += w0 * scalar_act_q_at(act, base_j + 2 * b)
                    + w1 * scalar_act_q_at(act, base_j + 2 * b + 1);
            }
        }
    }
    dot
}

/// Compute the `64`-element integer dot product of one even/odd-swizzled `4`-bit weight row (`va_512`)
/// against `act` via `AVX-512 VNNI` or bit-identical scalar integer math.
///
/// Used by: `eval_swizzled_tile_row_all_subfmts`.
/// Calls: `avx512_vnni_swizzled_evod_iu4_dot_i64`, `sign_extend_i4`, and `scalar_act_q_at`.
#[inline]
fn eval_swizzled_evod_iu4_row_i64(
    va_512: &[u8],
    row_r: usize,
    is_unsigned: bool,
    act: &CpuSlicedActBlock64,
    use_avx512: bool,
) -> i64 {
    if act.num_limbs == 0 {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
        return unsafe {
            avx512_vnni_swizzled_evod_iu4_dot_i64(va_512.as_ptr(), row_r, is_unsigned, act)
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx512;

    let mut dot = 0i64;
    for half in 0..2usize {
        let lane = (half << 4) | row_r;
        for q in 0..8usize {
            let qb = (half * 8 + q) * 4;
            let ev = va_512[lane * 8 + q];
            let od = va_512[256 + lane * 8 + q];
            let dec = |n: u8| -> i64 {
                if is_unsigned {
                    (n & 0xF) as i64
                } else {
                    sign_extend_i4(n & 0xF) as i64
                }
            };
            dot += dec(ev & 0xF) * scalar_act_q_at(act, qb)
                + dec(ev >> 4) * scalar_act_q_at(act, qb + 1)
                + dec(od & 0xF) * scalar_act_q_at(act, qb + 2)
                + dec(od >> 4) * scalar_act_q_at(act, qb + 3);
        }
    }
    dot
}

/// Compute four `16`-element sub-block integer dot products for one `2-of-4` sparse `4`-bit swizzled
/// tile row (`va_256` + `aux_128` selector indices) via `AVX-512 VNNI` or scalar integer math.
///
/// Used by: `eval_swizzled_tile_row_all_subfmts`.
/// Calls: `avx512_vnni_swizzled_2of4_iu4_sub16_dots_i64`, `sign_extend_i4`, and `scalar_act_q_at`.
#[inline]
fn eval_swizzled_2of4_iu4_sub16_dots_i64(
    va_256: &[u8],
    aux_128: &[u8],
    row_r: usize,
    kind: u8,
    act: &CpuSlicedActBlock64,
    use_avx512: bool,
) -> [i64; 4] {
    if act.num_limbs == 0 {
        return [0; 4];
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
        return unsafe {
            avx512_vnni_swizzled_2of4_iu4_sub16_dots_i64(
                va_256.as_ptr(),
                aux_128.as_ptr(),
                row_r,
                kind,
                act,
            )
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx512;

    let mut out = [0i64; 4];
    for half in 0..2usize {
        let lane = (half << 4) | row_r;
        let vidx = u32::from_le_bytes(aux_128[lane * 4..lane * 4 + 4].try_into().unwrap());
        for q in 0..8usize {
            let gq = half * 8 + q;
            let qb = gq * 4;
            let sel = ((vidx >> (4 * q)) & 0xF) as usize;
            let l0 = sel & 3;
            let l1 = (sel >> 2) & 3;
            if l0 == l1 {
                continue;
            }
            let sb = va_256[lane * 8 + q];
            let (w0, w1) = match kind {
                1 => ((sb & 0xF) as i64, (sb >> 4) as i64),
                2 => (
                    LUT_E2M1_2X_I8[(sb & 0xF) as usize] as i64,
                    LUT_E2M1_2X_I8[(sb >> 4) as usize] as i64,
                ),
                _ => (
                    sign_extend_i4(sb & 0xF) as i64,
                    sign_extend_i4(sb >> 4) as i64,
                ),
            };
            out[gq >> 2] += w0 * scalar_act_q_at(act, qb + l0) + w1 * scalar_act_q_at(act, qb + l1);
        }
    }
    out
}

/// Compute the `64`-element integer dot product of one `2-of-4` sparse `8`-bit swizzled tile row
/// (`va_512` + `aux_128` selector indices) via `AVX-512 VNNI` or scalar integer math.
///
/// Used by: `eval_swizzled_tile_row_all_subfmts`.
/// Calls: `avx512_vnni_swizzled_2of4_iu8_dot_i64` and `scalar_act_q_at`.
#[inline]
fn eval_swizzled_2of4_iu8_row_i64(
    va_512: &[u8],
    aux_128: &[u8],
    row_r: usize,
    act: &CpuSlicedActBlock64,
    use_avx512: bool,
) -> i64 {
    if act.num_limbs == 0 {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
        return unsafe {
            avx512_vnni_swizzled_2of4_iu8_dot_i64(va_512.as_ptr(), aux_128.as_ptr(), row_r, act)
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx512;

    let mut dot = 0i64;
    for s in 0..2usize {
        for half in 0..2usize {
            let lane = (half << 4) | row_r;
            let aux_o = s * 64 + lane * 2;
            let vidx16 = u16::from_le_bytes([aux_128[aux_o], aux_128[aux_o + 1]]);
            for q in 0..4usize {
                let qb = s * 32 + half * 16 + q * 4;
                let sel = ((vidx16 >> (4 * q)) & 0xF) as usize;
                let l0 = sel & 3;
                let l1 = (sel >> 2) & 3;
                if l0 != l1 {
                    let a0 = (va_512[s * 256 + lane * 8 + 2 * q] as i8) as i64;
                    let a1 = (va_512[s * 256 + lane * 8 + 2 * q + 1] as i8) as i64;
                    dot += a0 * scalar_act_q_at(act, qb + l0) + a1 * scalar_act_q_at(act, qb + l1);
                }
            }
        }
    }
    dot
}

/// Compute four `16`-element sub-block integer dot products (`2 * E2M1` scaled integers) for one
/// swizzled `NVFP4` tile row (`va_512`) via `AVX-512 VNNI` or bit-identical scalar integer math.
///
/// Used by: `eval_swizzled_tile_row_all_subfmts`.
/// Calls: `avx512_vnni_swizzled_nvfp4_sub16_dots_i64` and `scalar_act_q_at`.
#[inline]
fn eval_swizzled_nvfp4_sub16_dots_i64(
    va_512: &[u8],
    row_r: usize,
    act: &CpuSlicedActBlock64,
    use_avx512: bool,
) -> [i64; 4] {
    if act.num_limbs == 0 {
        return [0; 4];
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
        return unsafe {
            avx512_vnni_swizzled_nvfp4_sub16_dots_i64(va_512.as_ptr(), row_r, act)
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx512;

    let mut out = [0i64; 4];
    for g in 0..4usize {
        let mut s = 0i64;
        for half in 0..2usize {
            let lane = (half << 4) | row_r;
            let base_j = g * 16 + half * 8;
            let off = g * 128 + lane * 4;
            for b in 0..4usize {
                let pk = va_512[off + b];
                let w0 = LUT_E2M1_2X_I8[(pk & 0xF) as usize] as i64;
                let w1 = LUT_E2M1_2X_I8[(pk >> 4) as usize] as i64;
                s += w0 * scalar_act_q_at(act, base_j + b)
                    + w1 * scalar_act_q_at(act, base_j + b + 4);
            }
        }
        out[g] = s;
    }
    out
}

/// Compute the `64`-element integer dot product of one `subfmt 21` (`sm_byte + sh_nib` memory-saver
/// `BF16`) swizzled tile row (`va_1536`) guarding `e_top == 0`, zeros, and subnormals.
///
/// Used by: `eval_swizzled_tile_row_all_subfmts`.
/// Calls: `avx512_vnni_swizzled_subfmt21_dot_i64` and `scalar_act_q_at`.
#[inline]
fn eval_swizzled_subfmt21_row_i64(
    va_1536: &[u8],
    row_r: usize,
    e_top: u8,
    act: &CpuSlicedActBlock64,
    use_avx512: bool,
) -> i64 {
    if e_top == 0 || act.num_limbs == 0 {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
        return unsafe {
            avx512_vnni_swizzled_subfmt21_dot_i64(va_1536.as_ptr(), row_r, e_top, act)
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx512;

    let mut dot = 0i64;
    for g in 0..4usize {
        let g_pair = g >> 1;
        let sub = g & 1;
        for half in 0..2usize {
            let lane = (half << 4) | row_r;
            let base_j = g * 16 + half * 8;
            let o0 = g * 256 + lane * 8;
            let noff = 1024 + g_pair * 256 + lane * 8 + sub * 4;
            let nw = u32::from_le_bytes(va_1536[noff..noff + 4].try_into().unwrap());
            for jb in 0..8usize {
                let sm = va_1536[o0 + jb];
                let sh_nib = ((nw >> (jb * 4)) & 0xF) as u8;
                if sh_nib == 0 {
                    continue;
                }
                let sign = (sm >> 7) & 1;
                let mant = (sm & 0x7F) as i64;
                let mag = if sh_nib <= e_top {
                    (128i64 | mant) << (15 - sh_nib)
                } else {
                    mant << (16 - sh_nib)
                };
                let z = if sign != 0 { -mag } else { mag };
                dot += z * scalar_act_q_at(act, base_j + jb);
            }
        }
    }
    dot
}

/// Convert an unpacked integer scalar `(-1)^sign * sig * 2^exp2` directly into an `BitLockIntPostScale`
/// (`sig24 * 2^(exp2_i16 - 24)`) using pure `64`-bit integer round-to-nearest-even (`0` float ops).
///
/// Used by: `eval_swizzled_tile_row_all_subfmts` and `CpuV3CompanionSpec::tile_uniform_scale`.
/// Calls: None (pure `64`-bit integer RNE normalization).
#[inline]
fn elem_to_int_post_scale(u: UnpackedIntElem) -> BitLockIntPostScale {
    if u.sig == 0 || u.nonfin != 0 {
        return BitLockIntPostScale {
            sig24_u32: 0,
            exp2_i16: 0,
            flags_u16: BITLOCK_POST_SCALE_FLAG_ZERO
                | if u.sign != 0 {
                    BITLOCK_POST_SCALE_FLAG_NEGATIVE
                } else {
                    0
                },
        };
    }
    let neg_flag = if u.sign != 0 {
        BITLOCK_POST_SCALE_FLAG_NEGATIVE
    } else {
        0
    };
    let msb = 63 - u.sig.leading_zeros();
    let (mut sig24, mut exp2) = if msb <= 23 {
        let lsh = 23 - msb;
        (u.sig << lsh, u.exp2 - (lsh as i32) + 24)
    } else {
        let shr = msb - 23;
        let half = 1u64 << (shr - 1);
        let rem = u.sig & ((1u64 << shr) - 1);
        let q = u.sig >> shr;
        let rne = q + u64::from(rem > half || (rem == half && (q & 1) != 0));
        (rne, u.exp2 + (shr as i32) + 24)
    };
    if sig24 == (1u64 << 24) {
        sig24 >>= 1;
        exp2 += 1;
    }
    let pow2_flag = if sig24 == (1u64 << 23) {
        BITLOCK_POST_SCALE_FLAG_POW2
    } else {
        0
    };
    BitLockIntPostScale {
        sig24_u32: sig24 as u32,
        exp2_i16: exp2.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        flags_u16: neg_flag | pow2_flag,
    }
}

/// Multiply two `BitLockIntPostScale` descriptors (`24`-bit significand + base-2 exponent) using pure
/// `64`-bit integer round-to-nearest-even (`0` floating-point instructions).
///
/// Used by: `eval_swizzled_tile_row_all_subfmts`.
/// Calls: None (pure `64`-bit integer RNE multiplication).
#[inline]
fn mul_int_post_scales(a: BitLockIntPostScale, b: BitLockIntPostScale) -> BitLockIntPostScale {
    let neg_flag = (a.flags_u16 ^ b.flags_u16) & BITLOCK_POST_SCALE_FLAG_NEGATIVE;
    if (a.flags_u16 & BITLOCK_POST_SCALE_FLAG_ZERO) != 0
        || (b.flags_u16 & BITLOCK_POST_SCALE_FLAG_ZERO) != 0
        || a.sig24_u32 == 0
        || b.sig24_u32 == 0
    {
        return BitLockIntPostScale {
            sig24_u32: 0,
            exp2_i16: 0,
            flags_u16: BITLOCK_POST_SCALE_FLAG_ZERO | neg_flag,
        };
    }
    if (a.flags_u16 & BITLOCK_POST_SCALE_FLAG_POW2) != 0 {
        let exp2 = (b.exp2_i16 as i32) + (a.exp2_i16 as i32) - 1;
        return BitLockIntPostScale {
            sig24_u32: b.sig24_u32,
            exp2_i16: exp2.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            flags_u16: neg_flag | (b.flags_u16 & BITLOCK_POST_SCALE_FLAG_POW2),
        };
    }
    if (b.flags_u16 & BITLOCK_POST_SCALE_FLAG_POW2) != 0 {
        let exp2 = (a.exp2_i16 as i32) + (b.exp2_i16 as i32) - 1;
        return BitLockIntPostScale {
            sig24_u32: a.sig24_u32,
            exp2_i16: exp2.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            flags_u16: neg_flag | (a.flags_u16 & BITLOCK_POST_SCALE_FLAG_POW2),
        };
    }
    let prod48 = (a.sig24_u32 as u64) * (b.sig24_u32 as u64);
    let msb = 63 - prod48.leading_zeros();
    let shr = msb - 23;
    let half = 1u64 << (shr - 1);
    let rem = prod48 & ((1u64 << shr) - 1);
    let q = prod48 >> shr;
    let mut sig24 = q + u64::from(rem > half || (rem == half && (q & 1) != 0));
    let mut exp2 = (a.exp2_i16 as i32) + (b.exp2_i16 as i32) - 24 + (shr as i32);
    if sig24 == (1u64 << 24) {
        sig24 >>= 1;
        exp2 += 1;
    }
    let pow2_flag = if sig24 == (1u64 << 23) {
        BITLOCK_POST_SCALE_FLAG_POW2
    } else {
        0
    };
    BitLockIntPostScale {
        sig24_u32: sig24 as u32,
        exp2_i16: exp2.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        flags_u16: neg_flag | pow2_flag,
    }
}

/// Evaluate row `row_r` (`0..15`) of one `[16 x 64]` Wave32 swizzled tile across ALL `subfmt 1..21`
/// (`runtime_dispatch_subfmt` `1..=21`) against `act_slices` (`CpuSlicedActBlock64`) and accumulate
/// into `row_acc` (`DualStickyAcc`).
///
/// Used by: `eval_v3_single_chunk_vnni_into_accs`.
/// Calls: `unpack_elem_to_int`, `elem_to_int_post_scale`, `mul_int_post_scales`,
/// `eval_swizzled_2of4_iu4_sub16_dots_i64`, `eval_swizzled_wmma_iu4_row_i64`,
/// `eval_swizzled_evod_iu4_row_i64`, `eval_swizzled_2of4_iu8_row_i64`,
/// `eval_swizzled_byte_limb_row_i64`, `eval_swizzled_nvfp4_sub16_dots_i64`,
/// `dot_3byte_weight_act_block64`, `dot_1byte_weight_act_block64`, `eval_swizzled_subfmt21_row_i64`,
/// `DualStickyAcc::add_i64_scaled`, and `DualStickyAcc::add_i64_pow2`.
#[allow(clippy::too_many_arguments)]
fn eval_swizzled_tile_row_all_subfmts(
    rt_subfmt: u8,
    hdr: &SwizzledTilePlaneHeader,
    va: &[u8],
    aux: &[u8],
    scales: &DecodedTileRowScales,
    native_dtype: u8,
    elem_dtype: u8,
    row_r: usize,
    global_row: usize,
    col_blk: usize,
    k_cols: usize,
    companion_scale: Option<(&[u8], u8, usize)>,
    uniform_ext_scale: Option<BitLockIntPostScale>,
    act_slices: &[CpuSlicedActBlock64],
    use_avx512: bool,
    row_acc: &mut DualStickyAcc,
) -> Result<(), String> {
    if act_slices.is_empty() {
        return Ok(());
    }

    // Companion scale support (`PLANE_TIER_SCALE`, e.g., 16-element `UE4M3` micro-scales on `NVFP4`
    // `subfmt 8` / `subfmt 1`, or per-row `FP32` companion scales on `INT8` `subfmt 7`).
    let inline_row_sc: Option<BitLockIntPostScale> =
        if let Some((sbytes, sdtype, group_sz)) = companion_scale {
            if group_sz == 0 {
                Some(elem_to_int_post_scale(unpack_elem_to_int(
                    sbytes, global_row, sdtype,
                )))
            } else {
                None
            }
        } else {
            None
        };

    let row_comp_scale: Option<BitLockIntPostScale> = match (inline_row_sc, uniform_ext_scale) {
        (Some(a), Some(b)) => Some(mul_int_post_scales(a, b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    let fold_row_sc = |sc: BitLockIntPostScale| -> BitLockIntPostScale {
        if let Some(rcs) = row_comp_scale {
            mul_int_post_scales(sc, rcs)
        } else {
            sc
        }
    };

    let sc_r = fold_row_sc(scales.sc_hi[row_r]);

    match rt_subfmt {
        TILE_SUBFMT_SPARSE_INT4_2OF4 => {
            let is_nvfp4 = elem_dtype == BITLOCK_DTYPE_NVFP4;
            let kind = if is_nvfp4 { 2 } else { 0 };
            let exp_adj = if is_nvfp4 { -1 } else { 0 };
            let num_g16 = k_cols.div_ceil(16);
            for xs in act_slices {
                let sub_dots = eval_swizzled_2of4_iu4_sub16_dots_i64(
                    &va[..256],
                    &aux[..128],
                    row_r,
                    kind,
                    xs,
                    use_avx512,
                );
                if let Some((sbytes, sdtype, group_sz)) = companion_scale {
                    if group_sz == 16 {
                        for g in 0..4 {
                            let b16 = col_blk * 4 + g;
                            if b16 < num_g16 && sub_dots[g] != 0 {
                                let su = unpack_elem_to_int(
                                    sbytes,
                                    global_row * num_g16 + b16,
                                    sdtype,
                                );
                                let gps = fold_row_sc(elem_to_int_post_scale(su));
                                row_acc.add_i64_scaled(sub_dots[g], xs.exp_x + exp_adj, gps);
                            }
                        }
                        continue;
                    }
                }
                let tot: i64 = sub_dots.iter().sum();
                row_acc.add_i64_scaled(tot, xs.exp_x + exp_adj, sc_r);
            }
        }
        TILE_SUBFMT_DENSE_INT4_WMMA | TILE_SUBFMT_ASYM_AFFINE_INT4 => {
            let is_u4_unit =
                native_dtype == BITLOCK_DTYPE_U4_PACKED && hdr.scale_fmt == TILE_SCALE_NONE;
            let zp_r = if scales.has_zp {
                fold_row_sc(scales.zp_eff[row_r])
            } else {
                scales.zp_eff[row_r]
            };
            for xs in act_slices {
                let mut dot =
                    eval_swizzled_wmma_iu4_row_i64(&va[..512], row_r, 0, xs, use_avx512);
                if is_u4_unit {
                    dot += 8 * xs.sum_q_x;
                }
                row_acc.add_i64_scaled(dot, xs.exp_x, sc_r);
                if scales.has_zp {
                    row_acc.add_i64_scaled(xs.sum_q_x, xs.exp_x, zp_r);
                }
            }
        }
        TILE_SUBFMT_SWMMAC_INT4_EVEN_ODD_DENSE => {
            for xs in act_slices {
                let dot = eval_swizzled_evod_iu4_row_i64(&va[..512], row_r, false, xs, use_avx512);
                row_acc.add_i64_scaled(dot, xs.exp_x, sc_r);
            }
        }
        TILE_SUBFMT_SPARSE_FINE_INT4 => {
            let sc_lo_r = fold_row_sc(scales.sc_lo[row_r]);
            for xs in act_slices {
                let dot_hi =
                    eval_swizzled_evod_iu4_row_i64(&va[..512], row_r, false, xs, use_avx512);
                let sub_lo = eval_swizzled_2of4_iu4_sub16_dots_i64(
                    &va[512..768],
                    &aux[..128],
                    row_r,
                    0,
                    xs,
                    use_avx512,
                );
                let dot_lo: i64 = sub_lo.iter().sum();
                row_acc.add_i64_scaled(dot_hi, xs.exp_x, sc_r);
                row_acc.add_i64_scaled(dot_lo, xs.exp_x, sc_lo_r);
            }
        }
        TILE_SUBFMT_SPARSE_INT8_2OF4 => {
            for xs in act_slices {
                let dot = eval_swizzled_2of4_iu8_row_i64(&va[..512], &aux[..128], row_r, xs, use_avx512);
                row_acc.add_i64_scaled(dot, xs.exp_x, sc_r);
            }
        }
        TILE_SUBFMT_DUAL_S4U4_INT8 => {
            for xs in act_slices {
                let dot_hi =
                    eval_swizzled_evod_iu4_row_i64(&va[..512], row_r, false, xs, use_avx512);
                let dot_lo =
                    eval_swizzled_evod_iu4_row_i64(&va[512..1024], row_r, true, xs, use_avx512);
                row_acc.add_i64_scaled((dot_hi << 4) + dot_lo, xs.exp_x, sc_r);
            }
        }
        TILE_SUBFMT_DENSE_INT8 => {
            for xs in act_slices {
                let dot =
                    eval_swizzled_byte_limb_row_i64(&va[..1024], row_r, true, xs, use_avx512);
                row_acc.add_i64_scaled(dot, xs.exp_x, sc_r);
            }
        }
        TILE_SUBFMT_NVFP4_E2M1_INT8 => {
            let num_g16 = k_cols.div_ceil(16);
            for xs in act_slices {
                let sub_dots =
                    eval_swizzled_nvfp4_sub16_dots_i64(&va[..512], row_r, xs, use_avx512);
                if let Some((sbytes, sdtype, group_sz)) = companion_scale {
                    if group_sz == 16 {
                        for g in 0..4 {
                            let b16 = col_blk * 4 + g;
                            if b16 < num_g16 && sub_dots[g] != 0 {
                                if (sdtype == BITLOCK_DTYPE_UE4M3 || sdtype == BITLOCK_DTYPE_F8_E4M3)
                                    && row_comp_scale.is_none()
                                {
                                    let u = unpack_elem_to_int(
                                        sbytes,
                                        global_row * num_g16 + b16,
                                        sdtype,
                                    );
                                    if u.sig != 0 {
                                        let s_prod = if u.sign != 0 {
                                            -(sub_dots[g] * (u.sig as i64))
                                        } else {
                                            sub_dots[g] * (u.sig as i64)
                                        };
                                        row_acc.add_i64_pow2(s_prod, xs.exp_x - 1 + u.exp2);
                                    }
                                } else {
                                    let su = unpack_elem_to_int(
                                        sbytes,
                                        global_row * num_g16 + b16,
                                        sdtype,
                                    );
                                    let gps = fold_row_sc(elem_to_int_post_scale(su));
                                    row_acc.add_i64_scaled(sub_dots[g], xs.exp_x - 1, gps);
                                }
                            }
                        }
                        continue;
                    }
                }
                let tot: i64 = sub_dots.iter().sum();
                row_acc.add_i64_scaled(tot, xs.exp_x - 1, sc_r);
            }
        }
        TILE_SUBFMT_HYBRID_12B_INT8_SPARSE4 => {
            for xs in act_slices {
                let dot_hi =
                    eval_swizzled_byte_limb_row_i64(&va[..1024], row_r, true, xs, use_avx512);
                let sub_sp = eval_swizzled_2of4_iu4_sub16_dots_i64(
                    &va[1024..1280],
                    &aux[..128],
                    row_r,
                    0,
                    xs,
                    use_avx512,
                );
                let dot_sp: i64 = sub_sp.iter().sum();
                row_acc.add_i64_scaled((dot_hi << 4) + dot_sp, xs.exp_x, sc_r);
            }
        }
        TILE_SUBFMT_HYBRID_12B_INT8_DENSE4 => {
            for xs in act_slices {
                let dot_hi =
                    eval_swizzled_byte_limb_row_i64(&va[..1024], row_r, true, xs, use_avx512);
                let dot_lo =
                    eval_swizzled_wmma_iu4_row_i64(&va[1024..1536], row_r, 1, xs, use_avx512);
                row_acc.add_i64_scaled((dot_hi << 4) + dot_lo, xs.exp_x, sc_r);
            }
        }
        TILE_SUBFMT_HYBRID_16B_INT8_SPARSE8 => {
            for xs in act_slices {
                let dot_hi =
                    eval_swizzled_byte_limb_row_i64(&va[..1024], row_r, true, xs, use_avx512);
                let dot_sp = eval_swizzled_2of4_iu8_row_i64(
                    &va[1024..1536],
                    &aux[..128],
                    row_r,
                    xs,
                    use_avx512,
                );
                row_acc.add_i64_scaled((dot_hi << 8) + dot_sp, xs.exp_x, sc_r);
            }
        }
        TILE_SUBFMT_DUAL_16B_INT8 => {
            for xs in act_slices {
                let dot_hi =
                    eval_swizzled_byte_limb_row_i64(&va[..1024], row_r, true, xs, use_avx512);
                let dot_lo = eval_swizzled_byte_limb_row_i64(
                    &va[1024..2048],
                    row_r,
                    false,
                    xs,
                    use_avx512,
                );
                row_acc.add_i64_scaled((dot_hi << 8) + dot_lo, xs.exp_x, sc_r);
            }
        }
        TILE_SUBFMT_SPLIT3_24B_INT8 => {
            for xs in act_slices {
                let d2 =
                    eval_swizzled_byte_limb_row_i64(&va[..1024], row_r, true, xs, use_avx512);
                let d1 = eval_swizzled_byte_limb_row_i64(
                    &va[1024..2048],
                    row_r,
                    false,
                    xs,
                    use_avx512,
                );
                let d0 = eval_swizzled_byte_limb_row_i64(
                    &va[2048..3072],
                    row_r,
                    false,
                    xs,
                    use_avx512,
                );
                let comb = (((d2 << 8) + d1) << 8) + d0;
                row_acc.add_i64_scaled(comb, xs.exp_x, sc_r);
                if scales.has_zp {
                    row_acc.add_i64_scaled(xs.sum_q_x, xs.exp_x, scales.zp_eff[row_r]);
                }
            }
        }
        TILE_SUBFMT_SPLIT4_28B_INT8_INT4 => {
            for xs in act_slices {
                let d2 =
                    eval_swizzled_byte_limb_row_i64(&va[..1024], row_r, true, xs, use_avx512);
                let d1 = eval_swizzled_byte_limb_row_i64(
                    &va[1024..2048],
                    row_r,
                    false,
                    xs,
                    use_avx512,
                );
                let d0 = eval_swizzled_byte_limb_row_i64(
                    &va[2048..3072],
                    row_r,
                    false,
                    xs,
                    use_avx512,
                );
                let du4 =
                    eval_swizzled_wmma_iu4_row_i64(&va[3072..3584], row_r, 1, xs, use_avx512);
                let comb = (((((d2 << 8) + d1) << 8) + d0) << 4) + du4;
                row_acc.add_i64_scaled(comb, xs.exp_x, sc_r);
            }
        }
        TILE_SUBFMT_DYADIC_EXPDELTA_INT8 => {
            // `subfmt 16` (`va_slices == 6`, `BF16` 15-octave dyadic): `< 2^22` signed `3`-byte `z`!
            let mut zb2 = [0i8; 64];
            let mut zb1 = [0u8; 64];
            let mut zb0 = [0u8; 64];
            let mut any = false;
            for g in 0..4usize {
                let g_pair = g >> 1;
                let sub = g & 1;
                for half in 0..2usize {
                    let lane = (half << 4) | row_r;
                    let base_j = g * 16 + half * 8;
                    let o0 = g * 256 + lane * 8;
                    let noff = 1024 + g_pair * 256 + lane * 8 + sub * 4;
                    let nw = u32::from_le_bytes(va[noff..noff + 4].try_into().unwrap());
                    for jb in 0..8usize {
                        let lo = va[o0 + jb] as u32;
                        let hi_nib = (nw >> (jb * 4)) & 0xF;
                        let pk12 = lo | (hi_nib << 8);
                        let edp1 = (pk12 >> 7) & 0xF;
                        if edp1 != 0 {
                            any = true;
                            let sign = (pk12 >> 11) & 1;
                            let mant = pk12 & 0x7F;
                            let mag = ((128u32 | mant) << (15 - edp1)) as i32;
                            let z = if sign != 0 { -mag } else { mag };
                            let col = base_j + jb;
                            zb2[col] = (z >> 16) as i8;
                            zb1[col] = ((z >> 8) & 0xFF) as u8;
                            zb0[col] = (z & 0xFF) as u8;
                        }
                    }
                }
            }
            if any {
                for xs in act_slices {
                    let d = dot_3byte_weight_act_block64(&zb2, &zb1, &zb0, xs, use_avx512);
                    row_acc.add_i64_scaled(d, xs.exp_x, sc_r);
                }
            }
        }
        TILE_SUBFMT_SPLIT4_32B_INT8 => {
            // `subfmt 17` (`va_slices == 16`, `FP32` 32-bit `4 x iu8`): `64 * 2^31 * 2^23 = 2^60 < 2^62`!
            for xs in act_slices {
                let d3 =
                    eval_swizzled_byte_limb_row_i64(&va[..1024], row_r, true, xs, use_avx512);
                let d2 = eval_swizzled_byte_limb_row_i64(
                    &va[1024..2048],
                    row_r,
                    false,
                    xs,
                    use_avx512,
                );
                let d1 = eval_swizzled_byte_limb_row_i64(
                    &va[2048..3072],
                    row_r,
                    false,
                    xs,
                    use_avx512,
                );
                let d0 = eval_swizzled_byte_limb_row_i64(
                    &va[3072..4096],
                    row_r,
                    false,
                    xs,
                    use_avx512,
                );
                let comb = (((((d3 << 8) + d2) << 8) + d1) << 8) + d0;
                row_acc.add_i64_scaled(comb, xs.exp_x, sc_r);
                if scales.has_zp {
                    row_acc.add_i64_scaled(xs.sum_q_x, xs.exp_x, scales.zp_eff[row_r]);
                }
            }
        }
        18 => {
            // `subfmt 18` (`subfmt == 16, va_slices == 14`, `FP32` 14-octave `5`-byte dyadic):
            let sc_bits = scales.raw_sc_bits[row_r];
            if (sc_bits & 0x7FFF_FFFF) == 0 {
                return Ok(());
            }
            let e_top = ((sc_bits >> 23) as i32) + 37;
            let row_exp_base = e_top - 164;
            let mut zb4 = [0i8; 64];
            let mut zb3 = [0u8; 64];
            let mut zb2 = [0u8; 64];
            let mut zb1 = [0u8; 64];
            let mut zb0 = [0u8; 64];
            let mut any = false;
            for g in 0..4usize {
                let g_pair = g >> 1;
                let sub = g & 1;
                for half in 0..2usize {
                    let lane = (half << 4) | row_r;
                    let base_j = g * 16 + half * 8;
                    let o0 = g * 256 + lane * 8;
                    let o1 = 1024 + g * 256 + lane * 8;
                    let o2 = 2048 + g * 256 + lane * 8;
                    let noff = 3072 + g_pair * 256 + lane * 8 + sub * 4;
                    let nw = u32::from_le_bytes(va[noff..noff + 4].try_into().unwrap());
                    for jb in 0..8usize {
                        let code28 = (va[o0 + jb] as u32)
                            | ((va[o1 + jb] as u32) << 8)
                            | ((va[o2 + jb] as u32) << 16)
                            | (((nw >> (jb * 4)) & 0xF) << 24);
                        let edp1 = (code28 >> 23) & 0xF;
                        if edp1 != 0 {
                            any = true;
                            let sign = (code28 >> 27) & 1;
                            let mant = (code28 & 0x7F_FFFF) as u64;
                            let mag = ((0x80_0000u64 | mant) << (15 - edp1)) as i64;
                            let z = if sign != 0 { -mag } else { mag };
                            let col = base_j + jb;
                            zb4[col] = (z >> 32) as i8;
                            zb3[col] = ((z >> 24) & 0xFF) as u8;
                            zb2[col] = ((z >> 16) & 0xFF) as u8;
                            zb1[col] = ((z >> 8) & 0xFF) as u8;
                            zb0[col] = (z & 0xFF) as u8;
                        }
                    }
                }
            }
            if any {
                let zb4_u8: &[u8; 64] = unsafe { &*(&zb4 as *const [i8; 64] as *const [u8; 64]) };
                for xs in act_slices {
                    let d_top3 = dot_3byte_weight_act_block64(&zb4, &zb3, &zb2, xs, use_avx512);
                    let d1 = dot_1byte_weight_act_block64(&zb1, false, xs, use_avx512);
                    let d0 = dot_1byte_weight_act_block64(&zb0, false, xs, use_avx512);
                    let _ = zb4_u8;
                    let d_low2 = (d1 << 8) + d0;
                    if let Some(rcs) = row_comp_scale {
                        row_acc.add_i64_scaled(d_top3, row_exp_base + xs.exp_x + 16, rcs);
                        row_acc.add_i64_scaled(d_low2, row_exp_base + xs.exp_x, rcs);
                    } else {
                        row_acc.add_i64_pow2(d_top3, row_exp_base + xs.exp_x + 16);
                        row_acc.add_i64_pow2(d_low2, row_exp_base + xs.exp_x);
                    }
                }
            }
        }
        19 => {
            // `subfmt 19` (`subfmt == 16, va_slices == 7`, `FP16` 12-octave + subnormal dyadic):
            let sc_bits = scales.raw_sc_bits[row_r];
            if (sc_bits & 0x7FFF_FFFF) == 0 {
                return Ok(());
            }
            let e_top = ((sc_bits >> 23) as i32) - 91;
            let mut zb2 = [0i8; 64];
            let mut zb1 = [0u8; 64];
            let mut zb0 = [0u8; 64];
            let mut any = false;
            for g in 0..4usize {
                let g_pair = g >> 1;
                let sub = g & 1;
                for half in 0..2usize {
                    let lane = (half << 4) | row_r;
                    let base_j = g * 16 + half * 8;
                    let o0 = g * 256 + lane * 8;
                    let noff = 1024 + g_pair * 256 + lane * 8 + sub * 4;
                    let nw = u32::from_le_bytes(va[noff..noff + 4].try_into().unwrap());
                    let coff = 1536 + lane * 8 + g_pair * 4;
                    let cw = u32::from_le_bytes(va[coff..coff + 4].try_into().unwrap());
                    let sgn_w =
                        u32::from_le_bytes(aux[lane * 4..lane * 4 + 4].try_into().unwrap());
                    for jb in 0..8usize {
                        let lo = va[o0 + jb] as u32;
                        let mid = (nw >> (jb * 4)) & 0xF;
                        let cr = (cw >> (sub * 16 + jb * 2)) & 0x3;
                        let code14 = lo | (mid << 8) | (cr << 12);
                        let edp1 = (code14 >> 10) & 0xF;
                        if edp1 != 0 {
                            any = true;
                            let sign = (sgn_w >> (g * 8 + jb)) & 1;
                            let mant = code14 & 0x3FF;
                            let mag: i32 = if edp1 <= 12 {
                                let exp = e_top + 1 - (edp1 as i32);
                                if exp >= 1 {
                                    ((1024u32 | mant) << (12 - edp1)) as i32
                                } else {
                                    (mant << ((12 - e_top).max(0) as u32)) as i32
                                }
                            } else {
                                (mant << ((12 - e_top).max(0) as u32)) as i32
                            };
                            let z = if sign != 0 { -mag } else { mag };
                            let col = base_j + jb;
                            zb2[col] = (z >> 16) as i8;
                            zb1[col] = ((z >> 8) & 0xFF) as u8;
                            zb0[col] = (z & 0xFF) as u8;
                        }
                    }
                }
            }
            if any {
                for xs in act_slices {
                    let d = dot_3byte_weight_act_block64(&zb2, &zb1, &zb0, xs, use_avx512);
                    row_acc.add_i64_scaled(d, xs.exp_x, sc_r);
                }
            }
        }
        TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4 => {
            // `subfmt 20` (`256 * q_hi8 + 16 * u_mid4 + u_lo4`, with fine-zero skip on `u_lo4 == 0`!):
            if hdr.scale_fmt == TILE_SCALE_EXP8_16 && scales.raw_e_top[row_r] == 0 {
                return Ok(());
            }
            for xs in act_slices {
                let d_hi8 =
                    eval_swizzled_byte_limb_row_i64(&va[..1024], row_r, true, xs, use_avx512);
                let d_mid4 =
                    eval_swizzled_wmma_iu4_row_i64(&va[1024..1536], row_r, 1, xs, use_avx512);
                let sub_lo4 = eval_swizzled_2of4_iu4_sub16_dots_i64(
                    &va[1536..1792],
                    &aux[..128],
                    row_r,
                    1,
                    xs,
                    use_avx512,
                );
                let d_lo4: i64 = sub_lo4.iter().sum();
                let comb = (d_hi8 << 8) + (d_mid4 << 4) + d_lo4;
                row_acc.add_i64_scaled(comb, xs.exp_x, sc_r);
            }
        }
        TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4 => {
            // `subfmt 21` (`sm_byte + sh_nib`, explicitly guarding `e_top == 0`, `+0.0/-0.0`, and subnormals!):
            let e_top = scales.raw_e_top[row_r];
            if e_top == 0 {
                return Ok(());
            }
            let row_exp = (e_top as i32) - 148;
            for xs in act_slices {
                let d = eval_swizzled_subfmt21_row_i64(&va[..1536], row_r, e_top, xs, use_avx512);
                if let Some(rcs) = row_comp_scale {
                    row_acc.add_i64_scaled(d, row_exp + xs.exp_x, rcs);
                } else {
                    row_acc.add_i64_pow2(d, row_exp + xs.exp_x);
                }
            }
        }
        TILE_SUBFMT_BF16_8OCT_11BIT
        | TILE_SUBFMT_FP16_8OCT_14BIT
        | TILE_SUBFMT_FP32_8OCT_27BIT
        | TILE_SUBFMT_FP8_8OCT_7BIT => {
            let e_top = scales.raw_e_top[row_r];
            if e_top == 0 {
                return Ok(());
            }
            let (vals, exp_bias) = match hdr.subfmt {
                TILE_SUBFMT_BF16_8OCT_11BIT => {
                    if hdr.weight_slice_count != 5 || aux.len() < 128 {
                        return Err(format!("invalid subfmt 22 layout on CPU (va_slices={}, aux_len={})", hdr.weight_slice_count, aux.len()));
                    }
                    let mut out = [0i64; 64];
                    for g in 0..4usize {
                        for half in 0..2usize {
                            let lane = (half << 4) | row_r;
                            let base_j = g * 16 + half * 8;
                            let o0 = g * 256 + lane * 8;
                            let cw = u32::from_le_bytes(va[1024 + lane * 8 + (g >> 1) * 4..1024 + lane * 8 + (g >> 1) * 4 + 4].try_into().unwrap());
                            let hi1w = u32::from_le_bytes(aux[lane * 4..lane * 4 + 4].try_into().unwrap());
                            for jb in 0..8usize {
                                let sm = va[o0 + jb];
                                let de3 = (((hi1w >> (g * 8 + jb)) & 1) << 2) | ((cw >> ((g & 1) * 16 + jb * 2)) & 0x3);
                                out[base_j + jb] = octave8_delta_exp3_decode_dyadic_int(7, e_top, ((sm >> 7) & 1) as u32, (sm & 0x7F) as u32, de3) as i64;
                            }
                        }
                    }
                    (out, 141i32)
                }
                TILE_SUBFMT_FP16_8OCT_14BIT => {
                    if hdr.weight_slice_count != 7 {
                        return Err(format!("invalid subfmt 23 layout on CPU (va_slices={})", hdr.weight_slice_count));
                    }
                    let mut out = [0i64; 64];
                    for g in 0..4usize {
                        let (g_pair, sub) = (g >> 1, g & 1);
                        for half in 0..2usize {
                            let lane = (half << 4) | row_r;
                            let base_j = g * 16 + half * 8;
                            let o0 = g * 256 + lane * 8;
                            let noff = 1024 + g_pair * 256 + lane * 8 + sub * 4;
                            let nw = u32::from_le_bytes(va[noff..noff + 4].try_into().unwrap());
                            let coff = 1536 + lane * 8 + g_pair * 4;
                            let cw = u32::from_le_bytes(va[coff..coff + 4].try_into().unwrap());
                            for jb in 0..8usize {
                                let sm_hi = va[o0 + jb];
                                let nib4 = (nw >> (jb * 4)) & 0xF;
                                let de_hi2 = (cw >> (sub * 16 + jb * 2)) & 0x3;
                                let mant10 = (((sm_hi & 0x7F) as u32) << 3) | (nib4 & 0x7);
                                let de3 = (de_hi2 << 1) | ((nib4 >> 3) & 1);
                                out[base_j + jb] = octave8_delta_exp3_decode_dyadic_int(10, e_top, ((sm_hi >> 7) & 1) as u32, mant10, de3) as i64;
                            }
                        }
                    }
                    (out, 32i32)
                }
                TILE_SUBFMT_FP32_8OCT_27BIT => {
                    if hdr.weight_slice_count != 13 || aux.len() < 128 {
                        return Err(format!("invalid subfmt 24 layout on CPU (va_slices={}, aux_len={})", hdr.weight_slice_count, aux.len()));
                    }
                    let mut out = [0i64; 64];
                    for g in 0..4usize {
                        for half in 0..2usize {
                            let lane = (half << 4) | row_r;
                            let base_j = g * 16 + half * 8;
                            let o0 = g * 256 + lane * 8;
                            let coff = 3072 + lane * 8 + (g >> 1) * 4;
                            let cw = u32::from_le_bytes(va[coff..coff + 4].try_into().unwrap());
                            let hi1w = u32::from_le_bytes(aux[lane * 4..lane * 4 + 4].try_into().unwrap());
                            for jb in 0..8usize {
                                let sm_hi = va[o0 + jb];
                                let mid = va[1024 + o0 + jb] as u32;
                                let lo = va[2048 + o0 + jb] as u32;
                                let mant23 = (((sm_hi & 0x7F) as u32) << 16) | (mid << 8) | lo;
                                let de3 = (((hi1w >> (g * 8 + jb)) & 1) << 2) | ((cw >> ((g & 1) * 16 + jb * 2)) & 0x3);
                                out[base_j + jb] = octave8_delta_exp3_decode_dyadic_int(23, e_top, ((sm_hi >> 7) & 1) as u32, mant23, de3) as i64;
                            }
                        }
                    }
                    (out, 157i32)
                }
                _ => {
                    if hdr.weight_slice_count != 3 || aux.len() < 128 {
                        return Err(format!("invalid subfmt 25 layout on CPU (va_slices={}, aux_len={})", hdr.weight_slice_count, aux.len()));
                    }
                    let mut out = [0i64; 64];
                    for g in 0..4usize {
                        let (g_pair, sub) = (g >> 1, g & 1);
                        for half in 0..2usize {
                            let lane = (half << 4) | row_r;
                            let base_j = g * 16 + half * 8;
                            let noff = g_pair * 256 + lane * 8 + sub * 4;
                            let nw = u32::from_le_bytes(va[noff..noff + 4].try_into().unwrap());
                            let coff = 512 + lane * 8 + g_pair * 4;
                            let cw = u32::from_le_bytes(va[coff..coff + 4].try_into().unwrap());
                            let hi1w = u32::from_le_bytes(aux[lane * 4..lane * 4 + 4].try_into().unwrap());
                            for jb in 0..8usize {
                                let sm4 = (nw >> (jb * 4)) & 0xF;
                                let de3 = (((hi1w >> (g * 8 + jb)) & 1) << 2) | ((cw >> (sub * 16 + jb * 2)) & 0x3);
                                out[base_j + jb] = octave8_delta_exp3_decode_dyadic_int(3, e_top, (sm4 >> 3) & 1, sm4 & 0x7, de3) as i64;
                            }
                        }
                    }
                    (out, 17i32)
                }
            };
            let row_exp = (e_top as i32) - exp_bias;
            for xs in act_slices {
                let mut d = 0i64;
                for j in 0..64 {
                    if vals[j] != 0 {
                        d += vals[j] * scalar_act_q_at(xs, j);
                    }
                }
                if let Some(rcs) = row_comp_scale {
                    row_acc.add_i64_scaled(d, row_exp + xs.exp_x, rcs);
                } else {
                    row_acc.add_i64_pow2(d, row_exp + xs.exp_x);
                }
            }
        }
        other => {
            return Err(format!(
                "unsupported runtime swizzled tile subformat {}",
                other
            ));
        }
    }
    Ok(())
}

/// Optional host-accessible companion scale, zero-point, `g_idx`, `sign_mask`, and scale-override
/// specification for pure-integer CPU `V3` linear and `ExactFunnel` execution (`0` float inner loops).
#[derive(Clone, Copy, Default)]
pub struct CpuV3CompanionSpec<'a> {
    /// Optional external scale buffer (`BITLOCK_DTYPE_*` encoded according to `scale_dtype`).
    pub scale_bytes: Option<&'a [u8]>,
    /// Data-type code of `scale_bytes`.
    pub scale_dtype: u8,
    /// Scale addressing mode (`0 = none`, `1 = per-tensor`, `2 = per-row`, `3..5 = per-block16`,
    /// `8 = 2D block`, `9 = group row-major`, `10 = group K-major`).
    pub scale_mode: u32,
    /// Group size along `K` (`>= 1`).
    pub group_size: usize,
    /// Number of scale columns along `K` (`>= 1`).
    pub scale_cols: usize,
    /// Row block height for `scale_mode == 8`.
    pub block_n: usize,
    /// Column block width for `scale_mode == 8`.
    pub block_k: usize,
    /// Optional external zero-point buffer (`GPTQ` / `AWQ` / affine integer).
    pub qzeros_bytes: Option<&'a [u8]>,
    /// Data-type code of `qzeros_bytes` (`0` when absent).
    pub zero_dtype: u8,
    /// Add `+1` to unpacked `4`-bit `AutoGPTQ` v1 zero-points.
    pub gptq_v1_plus_one: bool,
    /// Optional per-column group index table (`g_idx[0..k_cols]`).
    pub g_idx: Option<&'a [u32]>,
    /// Optional explicit diagonal sign-flip bitmask overriding `sign_seed_u64`.
    pub sign_mask: Option<&'a [u8]>,
    /// Optional override for `desc.tensor_scale_secondary` from `BitLockAuxTensors`.
    pub tensor_scale_secondary_override: Option<f32>,
    /// Optional override for `desc.post_scale_f32` from `BitLockAuxTensors`.
    pub post_scale_f32_override: Option<f32>,
    /// Optional logical output data-type override passed to `CpuPolicyAPrecision::select` when writing
    /// intermediate `FP32` accumulation buffers (`tmp_f32`) for a narrower logical activation/output dtype.
    pub prec_out_dtype_override: Option<u8>,
}

impl<'a> CpuV3CompanionSpec<'a> {
    /// Construct an empty companion specification (`0` external companion buffers).
    ///
    /// Used by: `cpu_vnni_swizzled_v3_linear_exec_with_isa`, `cpu_vnni_exact_funnel_exec_with_isa`,
    /// `cpu_vnni_moe_grouped_linear_exec_with_isa`, and `crate::runtime::linear_executor`.
    /// Calls: None (constant struct literal).
    #[inline]
    pub const fn none() -> Self {
        Self {
            scale_bytes: None,
            scale_dtype: 0,
            scale_mode: 0,
            group_size: 0,
            scale_cols: 0,
            block_n: 0,
            block_k: 0,
            qzeros_bytes: None,
            zero_dtype: 0,
            gptq_v1_plus_one: false,
            g_idx: None,
            sign_mask: None,
            tensor_scale_secondary_override: None,
            post_scale_f32_override: None,
            prec_out_dtype_override: None,
        }
    }

    /// Return `true` when an external companion scale buffer (`scale_mode != 0`) is attached.
    ///
    /// Used by: `CpuV3CompanionSpec::tile_uniform_scale`, `eval_v3_single_chunk_vnni_into_accs`,
    /// `eval_raw_passthrough_vnni_into_accs`, `cpu_vnni_swizzled_v3_linear_exec_with_companions`, and
    /// `cpu_vnni_exact_funnel_exec_with_companions`.
    /// Calls: `Option::is_some`.
    #[inline]
    fn has_external_scale(&self) -> bool {
        self.scale_bytes.is_some() && self.scale_mode != 0
    }

    /// Return `true` when an external companion zero-point buffer (`zero_dtype != 0`) is attached.
    ///
    /// Used by: `eval_v3_single_chunk_vnni_into_accs`, `eval_raw_passthrough_vnni_into_accs`, and
    /// `inspect_payload_requirements`.
    /// Calls: `Option::is_some`.
    #[inline]
    fn has_external_qzeros(&self) -> bool {
        self.qzeros_bytes.is_some() && self.zero_dtype != 0
    }

    /// Fetch and unpack the exact integer companion scale element at global coordinate `(rg, kg)`.
    ///
    /// Used by: `CpuV3CompanionSpec::tile_uniform_scale`, `PreparedCpuActSlices::slice_subtile_scaled_block`,
    /// `eval_v3_single_chunk_vnni_into_accs`, and `eval_raw_passthrough_vnni_into_accs`.
    /// Calls: `dtype_byte_len` and `unpack_elem_to_int`.
    #[inline]
    fn scale_elem_int(
        &self,
        rg: usize,
        kg: usize,
        m_global: usize,
        k_cols: usize,
    ) -> UnpackedIntElem {
        let unit = UnpackedIntElem {
            sign: 0,
            sig: 1,
            exp2: 0,
            nonfin: 0,
        };
        let Some(sb) = self.scale_bytes else {
            return unit;
        };
        if self.scale_mode == 0 {
            return unit;
        }
        let g_col = match self.g_idx {
            Some(g) if kg < g.len() => g[kg] as usize,
            _ => kg / self.group_size.max(1),
        };
        let num_blks16 = k_cols.div_ceil(16);
        let s_idx = match self.scale_mode {
            2 => rg,
            3..=5 => rg * num_blks16 + (kg >> 4),
            8 => {
                (rg / self.block_n.max(1)) * self.scale_cols.max(1) + (kg / self.block_k.max(1))
            }
            9 => rg * self.scale_cols.max(1) + g_col,
            10 => g_col * m_global + rg,
            _ => 0,
        };
        let s_elem_b = dtype_byte_len(self.scale_dtype, 1).max(1);
        if s_idx.saturating_add(1).saturating_mul(s_elem_b) > sb.len() {
            return unit;
        }
        unpack_elem_to_int(sb, s_idx, self.scale_dtype)
    }

    /// Return `Some(BitLockIntPostScale)` when all columns in `64`-column block `col_blk` of row `rg`
    /// share a uniform external companion scale so it can be hoisted out of the tile dot product.
    ///
    /// Used by: `eval_v3_single_chunk_vnni_into_accs` and `eval_raw_passthrough_vnni_into_accs`.
    /// Calls: `CpuV3CompanionSpec::has_external_scale`, `CpuV3CompanionSpec::scale_elem_int`, and
    /// `elem_to_int_post_scale`.
    #[inline]
    fn tile_uniform_scale(
        &self,
        rg: usize,
        col_blk: usize,
        m_global: usize,
        k_cols: usize,
    ) -> Option<BitLockIntPostScale> {
        if !self.has_external_scale() {
            return None;
        }
        let kg0 = col_blk * 64;
        let kg_end = (kg0 + 64).min(k_cols);
        if kg0 >= kg_end {
            return None;
        }
        let is_uniform = match self.scale_mode {
            1 | 2 => true,
            8 => self.block_k >= 64 && (kg0 / self.block_k) == ((kg_end - 1) / self.block_k),
            9 | 10 => {
                if let Some(g) = self.g_idx {
                    if kg_end <= g.len() {
                        let g0 = g[kg0];
                        g[kg0..kg_end].iter().all(|&v| v == g0)
                    } else {
                        false
                    }
                } else {
                    let gs = self.group_size.max(1);
                    gs >= 64 && (kg0 / gs) == ((kg_end - 1) / gs)
                }
            }
            _ => false,
        };
        if is_uniform {
            Some(elem_to_int_post_scale(
                self.scale_elem_int(rg, kg0, m_global, k_cols),
            ))
        } else {
            None
        }
    }

    /// Fetch and unpack the integer zero-point element at `(rg, kg)` (applying `AutoGPTQ` `+1` when set).
    ///
    /// Used by: `eval_v3_single_chunk_vnni_into_accs` and `eval_raw_passthrough_vnni_into_accs`.
    /// Calls: `read_u32_le`, `dtype_byte_len`, `unpack_elem_to_int`, and `add_unpacked_int`.
    #[inline]
    fn zp_elem_int(&self, rg: usize, kg: usize, m_global: usize) -> UnpackedIntElem {
        let Some(zb) = self.qzeros_bytes else {
            return UnpackedIntElem::default();
        };
        if self.zero_dtype == 0 {
            return UnpackedIntElem::default();
        }
        let g_col = match self.g_idx {
            Some(g) if kg < g.len() => g[kg] as usize,
            _ => kg / self.group_size.max(1),
        };
        if self.scale_mode == 10 || self.gptq_v1_plus_one {
            let m8 = m_global.div_ceil(8);
            let w_idx = g_col.saturating_mul(m8).saturating_add(rg >> 3);
            if w_idx.saturating_mul(4).saturating_add(4) > zb.len() {
                return UnpackedIntElem::default();
            }
            let word = read_u32_le(zb, w_idx);
            let u = ((word >> ((rg & 7) * 4)) & 0xF) + u32::from(self.gptq_v1_plus_one);
            return UnpackedIntElem {
                sign: 0,
                sig: u as u64,
                exp2: 0,
                nonfin: 0,
            };
        }
        let z_idx = if self.scale_mode == 2 || (self.scale_mode == 0 && self.scale_cols <= 1) {
            rg
        } else {
            rg.saturating_mul(self.scale_cols.max(1))
                .saturating_add(g_col)
        };
        let in_bounds = match self.zero_dtype {
            BITLOCK_DTYPE_I4_PACKED | BITLOCK_DTYPE_NVFP4 | BITLOCK_DTYPE_U4_PACKED | BITLOCK_DTYPE_NF4 => {
                (z_idx >> 1) < zb.len()
            }
            _ => {
                let eb = dtype_byte_len(self.zero_dtype, 1).max(1);
                z_idx.saturating_add(1).saturating_mul(eb) <= zb.len()
            }
        };
        if !in_bounds {
            return UnpackedIntElem::default();
        }
        let z = unpack_elem_to_int(zb, z_idx, self.zero_dtype);
        if self.gptq_v1_plus_one {
            add_unpacked_int(
                z,
                UnpackedIntElem {
                    sign: 0,
                    sig: 1,
                    exp2: 0,
                    nonfin: 0,
                },
            )
        } else {
            z
        }
    }
}

/// Multiply two `UnpackedIntElem` values via `128`-bit integer arithmetic and round to `64`-bit RNE.
///
/// Used by: `unpack_v3_non_swizzled_block64_int`, `PreparedCpuActSlices::slice_subtile_scaled_block`,
/// `eval_v3_single_chunk_vnni_into_accs`, and `eval_raw_passthrough_vnni_into_accs`.
/// Calls: `mul_u64_u64_to_u128_pair` and `UnpackedIntElem::default`.
#[inline]
fn mul_unpacked_int(a: UnpackedIntElem, b: UnpackedIntElem) -> UnpackedIntElem {
    if a.nonfin != 0 || b.nonfin != 0 {
        return UnpackedIntElem {
            sign: a.sign ^ b.sign,
            sig: 0,
            exp2: 0,
            nonfin: a.nonfin.max(b.nonfin),
        };
    }
    if a.sig == 0 || b.sig == 0 {
        return UnpackedIntElem::default();
    }
    let (ph, pl) = mul_u64_u64_to_u128_pair(a.sig, b.sig);
    let sign = a.sign ^ b.sign;
    let exp_sum = a.exp2 + b.exp2;
    if ph == 0 {
        UnpackedIntElem {
            sign,
            sig: pl,
            exp2: exp_sum,
            nonfin: 0,
        }
    } else {
        let shr = 64 - ph.leading_zeros();
        let q = (ph << (64 - shr)) | (pl >> shr);
        let rem = pl & ((1u64 << shr) - 1);
        let half = 1u64 << (shr - 1);
        let rne = q.wrapping_add(u64::from(rem > half || (rem == half && (q & 1) != 0)));
        if rne == 0 {
            UnpackedIntElem {
                sign,
                sig: 1u64 << 63,
                exp2: exp_sum + (shr as i32) + 1,
                nonfin: 0,
            }
        } else {
            UnpackedIntElem {
                sign,
                sig: rne,
                exp2: exp_sum + (shr as i32),
                nonfin: 0,
            }
        }
    }
}

/// Add two `UnpackedIntElem` values in pure integer using `StickyAccI64` sticky alignment.
///
/// Used by: `CpuV3CompanionSpec::zp_elem_int`, `unpack_v3_non_swizzled_block64_int`, and
/// `eval_raw_passthrough_vnni_into_accs`.
/// Calls: `StickyAccI64::from_i64`, `StickyAccI64::merge`, and `UnpackedIntElem::default`.
#[inline]
fn add_unpacked_int(a: UnpackedIntElem, b: UnpackedIntElem) -> UnpackedIntElem {
    if a.sig == 0 && a.nonfin == 0 {
        return b;
    }
    if b.sig == 0 && b.nonfin == 0 {
        return a;
    }
    let to_acc = |u: UnpackedIntElem| -> StickyAccI64 {
        let (mag, exp) = if u.sig >= (1u64 << 61) {
            let shr = 64 - u.sig.leading_zeros() - 60;
            let rem = u.sig & ((1u64 << shr) - 1);
            ((u.sig >> shr) | u64::from(rem != 0), u.exp2 + (shr as i32))
        } else {
            (u.sig, u.exp2)
        };
        let signed = if u.sign != 0 {
            -(mag as i64)
        } else {
            mag as i64
        };
        StickyAccI64::from_i64(signed, exp)
    };
    let merged = to_acc(a).merge(to_acc(b));
    if merged.acc == 0 {
        UnpackedIntElem::default()
    } else {
        UnpackedIntElem {
            sign: u32::from(merged.acc < 0),
            sig: merged.acc.unsigned_abs(),
            exp2: merged.exp2,
            nonfin: 0,
        }
    }
}

/// Convert raw little-endian IEEE bit pattern `raw` of `dtype_u8` into an `UnpackedIntElem`.
///
/// Used by: `unpack_split3_plane_a_or_ab_block64_int` and `unpack_v3_non_swizzled_block64_int`.
/// Calls: `unpack_elem_to_int`.
#[inline]
fn raw_ieee_u64_to_unpacked_int(dtype_u8: u8, raw: u64) -> UnpackedIntElem {
    let le = raw.to_le_bytes();
    unpack_elem_to_int(&le, 0, dtype_u8)
}

/// Collect `(block_id, body_bytes)` pairs for either a flat or an indexed `block64` `V3` tier plane.
///
/// Used by: `eval_v3_single_chunk_vnni_into_accs`.
/// Calls: `v3_plane_slice`, `unpack_indexed_tier_plane`, and `read_u32_le`.
fn collect_v3_plane_block64_slices_local<'a>(
    payload: &'a [u8],
    e: &V3PlaneEntry,
    num_blocks: usize,
) -> Result<Vec<(usize, &'a [u8])>, String> {
    let pslice = v3_plane_slice(payload, e)?;
    if (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0 {
        let (count, fixed_stride, idx_slice, bodies, offsets_opt) =
            unpack_indexed_tier_plane(pslice)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let blk_id = read_u32_le(idx_slice, i) as usize;
            if blk_id >= num_blocks {
                return Err("V3 indexed block64 blk_id out of bounds".to_string());
            }
            let body = if fixed_stride > 0 {
                let s = i * fixed_stride;
                let en = s + fixed_stride;
                if en > bodies.len() {
                    return Err("V3 fixed_stride block64 slice out of bounds".to_string());
                }
                &bodies[s..en]
            } else {
                let offs = offsets_opt.ok_or_else(|| "missing V3 block64 offsets".to_string())?;
                let s = read_u32_le(offs, i) as usize;
                let en = read_u32_le(offs, i + 1) as usize;
                if s > en || en > bodies.len() {
                    return Err("V3 variable-stride block64 offset out of bounds".to_string());
                }
                &bodies[s..en]
            };
            out.push((blk_id, body));
        }
        Ok(out)
    } else {
        if num_blocks == 0 {
            return Ok(Vec::new());
        }
        if pslice.len() % num_blocks != 0 {
            return Err(format!(
                "corrupt flat V3 block64 plane length {} for {} blocks",
                pslice.len(),
                num_blocks
            ));
        }
        let stride = pslice.len() / num_blocks;
        let mut out = Vec::with_capacity(num_blocks);
        for blk_id in 0..num_blocks {
            out.push((blk_id, &pslice[blk_id * stride..(blk_id + 1) * stride]));
        }
        Ok(out)
    }
}

/// Unpack a `64`-element two-plane `ENC_SPLIT3_BF16` block (`Plane-A` alone or spliced `Plane-A | Plane-B`)
/// directly into `UnpackedIntElem` scalars (`0` floating-point arithmetic).
///
/// Used by: `unpack_v3_non_swizzled_block64_int` and `eval_v3_single_chunk_vnni_into_accs`.
/// Calls: `decode_exp_delta_two_plane_block64`, `float_exp_delta_params`, and
/// `raw_ieee_u64_to_unpacked_int`.
fn unpack_split3_plane_a_or_ab_block64_int(
    edtype: DtypeCode,
    body_a: &[u8],
    body_b: Option<&[u8]>,
) -> Result<[UnpackedIntElem; 64], String> {
    let dt_u8 = edtype as u8;
    if let Some(bb) = body_b {
        let raw_arr = decode_exp_delta_two_plane_block64(edtype, body_a, bb)?;
        let mut out = [UnpackedIntElem::default(); 64];
        for j in 0..64 {
            out[j] = raw_ieee_u64_to_unpacked_int(dt_u8, raw_arr[j]);
        }
        return Ok(out);
    }
    if body_a.len() < 4 {
        return Err("truncated two-plane Plane-A header".to_string());
    }
    let (e_bits, p_bits, _, max_normal_exp, _) = float_exp_delta_params(edtype)
        .ok_or_else(|| format!("unsupported two-plane dtype {:?}", edtype))?;
    let e_max = u16::from_le_bytes([body_a[0], body_a[1]]) as u64;
    let hdr_flags = body_a[2];
    let de_bits = (hdr_flags & 0x0F) as u32;
    if (de_bits != 3 && de_bits != 4) || e_max == 0 || e_max > (max_normal_exp as u64) {
        return Err("invalid two-plane Plane-A header".to_string());
    }
    let has_zero = (hdr_flags & 0x80) != 0;
    let esc_count = body_a[3] as usize;
    if esc_count > 64 {
        return Err("two-plane esc_count > 64".to_string());
    }
    let mut pos_a = 4usize;
    let zero_mask = if has_zero {
        if pos_a + 8 > body_a.len() {
            return Err("truncated two-plane zero_mask".to_string());
        }
        let m = u64::from_le_bytes(body_a[pos_a..pos_a + 8].try_into().unwrap());
        pos_a += 8;
        m
    } else {
        0u64
    };
    let esc_mask = if esc_count > 0 {
        if pos_a + 8 > body_a.len() {
            return Err("truncated two-plane esc_mask".to_string());
        }
        let m = u64::from_le_bytes(body_a[pos_a..pos_a + 8].try_into().unwrap());
        pos_a += 8;
        m
    } else {
        0u64
    };
    if (esc_mask.count_ones() as usize) != esc_count || (zero_mask & esc_mask) != 0 {
        return Err("corrupt two-plane masks".to_string());
    }
    let n_coded = 64 - (zero_mask.count_ones() as usize) - esc_count;
    if body_a.len() != pos_a + n_coded {
        return Err("two-plane Plane-A length mismatch".to_string());
    }
    let packed_a = &body_a[pos_a..pos_a + n_coded];
    let hi_m = 7 - de_bits;
    let lo_m = p_bits - hi_m;
    let hi_mask = (1u64 << hi_m) - 1;
    let de_mask = (1u64 << de_bits) - 1;
    let mut out = [UnpackedIntElem::default(); 64];
    let mut c_idx = 0usize;
    for j in 0..64 {
        if ((zero_mask >> j) & 1) == 0 && ((esc_mask >> j) & 1) == 0 {
            let ba = packed_a[c_idx] as u64;
            c_idx += 1;
            let sign = (ba >> 7) & 1;
            let de = (ba >> hi_m) & de_mask;
            let mant_hi = ba & hi_mask;
            if de >= e_max {
                return Err("two-plane Plane-A exponent delta underflow".to_string());
            }
            let exp = e_max - de;
            let raw_a_mid = (sign << (e_bits + p_bits))
                | (exp << p_bits)
                | (mant_hi << lo_m)
                | (1u64 << (lo_m - 1));
            out[j] = raw_ieee_u64_to_unpacked_int(dt_u8, raw_a_mid);
        }
    }
    Ok(out)
}

/// Unpack any non-swizzled `64`-element `V3` tier block (`T1..T7`) into `UnpackedIntElem` scalars.
///
/// Used by: `eval_v3_single_chunk_vnni_into_accs`.
/// Calls: `unpack_elem_to_int`, `decode_exp_delta_single_block64`, `raw_ieee_u64_to_unpacked_int`,
/// `unpack_split3_plane_a_or_ab_block64_int`, `sign_extend_i4`, `mul_unpacked_int`, `add_unpacked_int`,
/// `mixed_s4u4_combine`, `balanced_dual_s4_combine`, and `unsigned_mid_riser_combine`.
fn unpack_v3_non_swizzled_block64_int(
    tier_id: u8,
    encoding: u8,
    edtype: DtypeCode,
    native_dtype: DtypeCode,
    body: &[u8],
) -> Result<[UnpackedIntElem; 64], String> {
    let mut out = [UnpackedIntElem::default(); 64];
    if tier_id == 7 && encoding == ENC_PASSTHROUGH {
        let blk_b = if native_dtype.is_packed_4bit() {
            32
        } else {
            64 * native_dtype.elem_byte_width()
        };
        if body.len() != blk_b {
            return Err("invalid V3 block64 passthrough length".to_string());
        }
        let dt_u8 = native_dtype as u8;
        for j in 0..64 {
            out[j] = unpack_elem_to_int(body, j, dt_u8);
        }
        return Ok(out);
    }
    if encoding == ENC_COMPACT_DELTA_INT8 {
        if body.len() < 2 {
            return Err("truncated compact INT8 block64".to_string());
        }
        let has_shift = (body[0] & 0x80) != 0;
        let bits = (body[0] & 0x7F) as usize;
        if !(4..=7).contains(&bits) {
            return Err(format!("invalid compact INT8 bits {}", bits));
        }
        let hdr_len = if has_shift { 3 } else { 2 };
        let packed_len = (64 * bits).div_ceil(8);
        if body.len() != hdr_len + packed_len {
            return Err("compact INT8 length mismatch".to_string());
        }
        let signed_i8 = has_shift
            || native_dtype == DtypeCode::I8
            || edtype == DtypeCode::I8
            || (native_dtype as u8) != BITLOCK_DTYPE_U8;
        let signed_mode = has_shift || native_dtype == DtypeCode::I8 || edtype == DtypeCode::I8;
        let _ = signed_i8;
        let base_v = if signed_mode {
            (body[1] as i8) as i32
        } else {
            body[1] as i32
        };
        let sh = if has_shift {
            (body[2] as i8) as i32
        } else {
            0
        };
        let mask = (1u32 << bits) - 1;
        for j in 0..64 {
            let bit_pos = j * bits;
            let byte_idx = hdr_len + (bit_pos >> 3);
            let bit_off = bit_pos & 7;
            let mut w = body[byte_idx] as u32;
            if bit_off + bits > 8 && byte_idx + 1 < body.len() {
                w |= (body[byte_idx + 1] as u32) << 8;
            }
            let delta = ((w >> bit_off) & mask) as i32;
            let raw_u8 = (base_v + delta) as u8;
            let q = if signed_mode {
                (raw_u8 as i8) as i32
            } else {
                raw_u8 as i32
            };
            if q != 0 {
                out[j] = UnpackedIntElem {
                    sign: u32::from(q < 0),
                    sig: q.unsigned_abs() as u64,
                    exp2: sh,
                    nonfin: 0,
                };
            }
        }
        return Ok(out);
    }
    match (tier_id, encoding) {
        (5..=7, ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ) => {
            let raw_arr = decode_exp_delta_single_block64(edtype, body)?;
            let dt_u8 = edtype as u8;
            for j in 0..64 {
                out[j] = raw_ieee_u64_to_unpacked_int(dt_u8, raw_arr[j]);
            }
        }
        (5..=7, ENC_SPLIT3_BF16) => {
            return unpack_split3_plane_a_or_ab_block64_int(edtype, body, None);
        }
        (1, ENC_SPARSE_2OF4) => {
            if body.len() != 28 {
                return Err(format!("invalid T1 block64 length {}", body.len()));
            }
            let sc_u = unpack_elem_to_int(&body[0..4], 0, BITLOCK_DTYPE_F32);
            let sels = &body[4..12];
            let vals = &body[12..28];
            let is_nvfp4 = edtype == DtypeCode::Nvfp4;
            for q_idx in 0..16 {
                let s_byte = sels[q_idx >> 1];
                let sel = if (q_idx & 1) == 0 {
                    s_byte & 0xF
                } else {
                    s_byte >> 4
                };
                let l0 = (sel & 3) as usize;
                let l1 = ((sel >> 2) & 3) as usize;
                if l0 == l1 {
                    continue;
                }
                let vb = vals[q_idx];
                let n0 = vb & 0xF;
                let n1 = vb >> 4;
                let to_u = |n: u8| -> UnpackedIntElem {
                    if is_nvfp4 {
                        let v2 = LUT_E2M1_2X_I8[n as usize] as i32;
                        UnpackedIntElem {
                            sign: u32::from(v2 < 0),
                            sig: v2.unsigned_abs() as u64,
                            exp2: -1,
                            nonfin: 0,
                        }
                    } else {
                        let v = sign_extend_i4(n);
                        UnpackedIntElem {
                            sign: u32::from(v < 0),
                            sig: v.unsigned_abs() as u64,
                            exp2: 0,
                            nonfin: 0,
                        }
                    }
                };
                out[q_idx * 4 + l0] = mul_unpacked_int(to_u(n0), sc_u);
                out[q_idx * 4 + l1] = mul_unpacked_int(to_u(n1), sc_u);
            }
        }
        (2, ENC_H64_SLICE1_INT4) | (2, ENC_E2M1_PAIR_SPLIT) => {
            if body.len() != 36 {
                return Err(format!("invalid T2 block64 length {}", body.len()));
            }
            let sc_u = unpack_elem_to_int(&body[0..4], 0, BITLOCK_DTYPE_F32);
            let is_nvfp4 = edtype == DtypeCode::Nvfp4;
            for j in 0..64 {
                let b = body[4 + (j >> 1)];
                let n = if (j & 1) == 0 { b & 0xF } else { b >> 4 };
                let u = if is_nvfp4 {
                    let v2 = LUT_E2M1_2X_I8[n as usize] as i32;
                    UnpackedIntElem {
                        sign: u32::from(v2 < 0),
                        sig: v2.unsigned_abs() as u64,
                        exp2: -1,
                        nonfin: 0,
                    }
                } else {
                    let v = sign_extend_i4(n);
                    UnpackedIntElem {
                        sign: u32::from(v < 0),
                        sig: v.unsigned_abs() as u64,
                        exp2: 0,
                        nonfin: 0,
                    }
                };
                out[j] = mul_unpacked_int(u, sc_u);
            }
        }
        (2, ENC_ASYM_AFFINE_INT4) => {
            if body.len() != 40 {
                return Err("invalid T2 AsymAffineInt4 block64 len".to_string());
            }
            let sc_u = unpack_elem_to_int(&body[0..4], 0, BITLOCK_DTYPE_F32);
            let zp_u = unpack_elem_to_int(&body[4..8], 0, BITLOCK_DTYPE_F32);
            for j in 0..64 {
                let b = body[8 + (j >> 1)];
                let nib = if (j & 1) == 0 { b & 0xF } else { b >> 4 };
                let nu = UnpackedIntElem {
                    sign: 0,
                    sig: nib as u64,
                    exp2: 0,
                    nonfin: 0,
                };
                out[j] = add_unpacked_int(mul_unpacked_int(nu, sc_u), zp_u);
            }
        }
        (3, ENC_FINE_SLICE_2OF4) => {
            if body.len() != 60 {
                return Err(format!("invalid T3 FineSlice block64 length {}", body.len()));
            }
            let s_hi = unpack_elem_to_int(&body[0..2], 0, BITLOCK_DTYPE_BF16);
            let s_lo = unpack_elem_to_int(&body[2..4], 0, BITLOCK_DTYPE_BF16);
            let hi4_bytes = &body[4..36];
            let sels = &body[36..44];
            let lo24_bytes = &body[44..60];
            for j in 0..64 {
                let b = hi4_bytes[j >> 1];
                let nib = if (j & 1) == 0 { b & 0xF } else { b >> 4 };
                let q = sign_extend_i4(nib);
                let qu = UnpackedIntElem {
                    sign: u32::from(q < 0),
                    sig: q.unsigned_abs() as u64,
                    exp2: 0,
                    nonfin: 0,
                };
                out[j] = mul_unpacked_int(qu, s_hi);
            }
            for q_idx in 0..16 {
                let s_byte = sels[q_idx >> 1];
                let sel = if (q_idx & 1) == 0 {
                    s_byte & 0xF
                } else {
                    s_byte >> 4
                };
                let l0 = (sel & 3) as usize;
                let l1 = ((sel >> 2) & 3) as usize;
                if l0 != l1 {
                    let vb = lo24_bytes[q_idx];
                    let q0 = sign_extend_i4(vb & 0xF);
                    let q1 = sign_extend_i4(vb >> 4);
                    let u0 = UnpackedIntElem {
                        sign: u32::from(q0 < 0),
                        sig: q0.unsigned_abs() as u64,
                        exp2: 0,
                        nonfin: 0,
                    };
                    let u1 = UnpackedIntElem {
                        sign: u32::from(q1 < 0),
                        sig: q1.unsigned_abs() as u64,
                        exp2: 0,
                        nonfin: 0,
                    };
                    out[q_idx * 4 + l0] =
                        add_unpacked_int(out[q_idx * 4 + l0], mul_unpacked_int(u0, s_lo));
                    out[q_idx * 4 + l1] =
                        add_unpacked_int(out[q_idx * 4 + l1], mul_unpacked_int(u1, s_lo));
                }
            }
        }
        (4, ENC_MIXED_S4_U4) | (4, ENC_BALANCED_DUAL_S4) | (4, ENC_UNSIGNED_MID_RISER) => {
            if body.len() != 68 {
                return Err(format!("invalid T4 Dual-INT4 block64 length {}", body.len()));
            }
            let sc_u = unpack_elem_to_int(&body[0..4], 0, BITLOCK_DTYPE_F32);
            let hi_bytes = &body[4..36];
            let lo_bytes = &body[36..68];
            for j in 0..64 {
                let hb = hi_bytes[j >> 1];
                let lb = lo_bytes[j >> 1];
                let hn = if (j & 1) == 0 { hb & 0xF } else { hb >> 4 };
                let ln = if (j & 1) == 0 { lb & 0xF } else { lb >> 4 };
                let q: i32 = match encoding {
                    ENC_MIXED_S4_U4 => mixed_s4u4_combine(sign_extend_i4(hn) as i8, ln) as i32,
                    ENC_BALANCED_DUAL_S4 => {
                        balanced_dual_s4_combine(sign_extend_i4(hn) as i8, sign_extend_i4(ln) as i8)
                            as i32
                    }
                    _ => {
                        unsigned_mid_riser_combine(
                            sign_extend_i4(hn) as i8,
                            sign_extend_i4(ln) as i8,
                        ) as i32
                    }
                };
                let qu = UnpackedIntElem {
                    sign: u32::from(q < 0),
                    sig: q.unsigned_abs() as u64,
                    exp2: 0,
                    nonfin: 0,
                };
                out[j] = mul_unpacked_int(qu, sc_u);
            }
        }
        (4, ENC_NF4_LUT_Q16) => {
            if body.len() != 36 {
                return Err(format!("invalid T4 NF4 block64 len {}", body.len()));
            }
            let sc_u = unpack_elem_to_int(&body[0..4], 0, BITLOCK_DTYPE_F32);
            for j in 0..64 {
                let b = body[4 + (j >> 1)];
                let c = if (j & 1) == 0 { b & 0xF } else { b >> 4 };
                let q = NF4_Q16_LEVELS[c as usize] as i32;
                let qu = UnpackedIntElem {
                    sign: u32::from(q < 0),
                    sig: q.unsigned_abs() as u64,
                    exp2: 0,
                    nonfin: 0,
                };
                out[j] = mul_unpacked_int(qu, sc_u);
            }
        }
        (4, ENC_INT8_SCALED) => {
            if body.len() != 68 {
                return Err(format!("invalid T4 INT8 block64 len {}", body.len()));
            }
            let sc_u = unpack_elem_to_int(&body[0..4], 0, BITLOCK_DTYPE_F32);
            for j in 0..64 {
                let q = (body[4 + j] as i8) as i32;
                let qu = UnpackedIntElem {
                    sign: u32::from(q < 0),
                    sig: q.unsigned_abs() as u64,
                    exp2: 0,
                    nonfin: 0,
                };
                out[j] = mul_unpacked_int(qu, sc_u);
            }
        }
        (4, ENC_FP8_CAST) => {
            if body.len() != 68 {
                return Err(format!("invalid T4 FP8 block64 len {}", body.len()));
            }
            let sc_u = unpack_elem_to_int(&body[0..4], 0, BITLOCK_DTYPE_F32);
            let src_dt = if (edtype as u8) == BITLOCK_DTYPE_F8_E5M2 {
                BITLOCK_DTYPE_F8_E5M2
            } else {
                BITLOCK_DTYPE_F8_E4M3
            };
            for j in 0..64 {
                let u = unpack_elem_to_int(&body[4..68], j, src_dt);
                out[j] = mul_unpacked_int(u, sc_u);
            }
        }
        (5, ENC_F16_CAST) => {
            if body.len() != 128 {
                return Err("invalid T5 FP16 block64 len".to_string());
            }
            for j in 0..64 {
                out[j] = unpack_elem_to_int(body, j, BITLOCK_DTYPE_F16);
            }
        }
        (5, ENC_BF16_CAST) => {
            if body.len() != 128 {
                return Err("invalid T5 BF16 block64 len".to_string());
            }
            for j in 0..64 {
                out[j] = unpack_elem_to_int(body, j, BITLOCK_DTYPE_BF16);
            }
        }
        (6, ENC_F32_CAST) => {
            if body.len() != 256 {
                return Err("invalid T6 FP32 block64 len".to_string());
            }
            for j in 0..64 {
                out[j] = unpack_elem_to_int(body, j, BITLOCK_DTYPE_F32);
            }
        }
        _ => {
            return Err(format!(
                "unsupported V3 block64 (tier={}, encoding={})",
                tier_id, encoding
            ))
        }
    }
    Ok(out)
}

/// Prepared per-token natural and/or `H_64`-rotated integer activation slices shared across single-tensor
/// linear, `ExactFunnel`, and grouped `BitLockMoeExperts` executions (`O(N * K)` once per forward step).
struct PreparedCpuActSlices {
    n_tokens: usize,
    k_cols: usize,
    tiles_k: usize,
    prec: CpuPolicyAPrecision,
    strict_multi_window: bool,
    transform_kind: u8,
    sign_seed_u64: u64,
    sign_mask_owned: Option<Vec<u8>>,
    tok_has_nonfin: Vec<bool>,
    raw_elems_nat: Vec<UnpackedIntElem>,
    nat_blocks: Vec<Vec<CpuSlicedActBlock64>>,
    h64_blocks: Option<Vec<Vec<CpuSlicedActBlock64>>>,
}

impl PreparedCpuActSlices {
    /// Unpack `n_tokens` activation rows into `UnpackedIntElem` scalars and slice natural and/or
    /// `H_64`/`K_16`-rotated `64`-element Policy (A) integer limb blocks once per forward call.
    ///
    /// Used by: `cpu_vnni_swizzled_v3_linear_exec_with_companions`,
    /// `cpu_vnni_exact_funnel_exec_with_companions`, and `cpu_vnni_moe_grouped_linear_exec_with_isa`.
    /// Calls: `unpack_elem_to_int`, `cpu_slice_act_elems_block64`, and
    /// `PreparedCpuActSlices::rotate_elems_block64`.
    #[allow(clippy::too_many_arguments)]
    fn build(
        x_bytes: &[u8],
        n_tokens: usize,
        k_cols: usize,
        act_dtype: u8,
        prec: CpuPolicyAPrecision,
        strict_multi_window: bool,
        need_nat: bool,
        need_h64: bool,
        transform_kind: u8,
        sign_mask: Option<&[u8]>,
        sign_seed_u64: u64,
    ) -> Self {
        let tiles_k = k_cols.max(1).div_ceil(64);
        let mut raw_elems_nat = vec![UnpackedIntElem::default(); n_tokens * k_cols];
        let mut tok_has_nonfin = vec![false; n_tokens];
        for tok in 0..n_tokens {
            let mut nf = false;
            for kk in 0..k_cols {
                let u = unpack_elem_to_int(x_bytes, tok * k_cols + kk, act_dtype);
                if u.nonfin != 0 {
                    nf = true;
                }
                raw_elems_nat[tok * k_cols + kk] = u;
            }
            tok_has_nonfin[tok] = nf;
        }

        let mut nat_blocks = Vec::new();
        if need_nat {
            nat_blocks.resize(n_tokens * tiles_k, Vec::new());
            for tok in 0..n_tokens {
                for cb in 0..tiles_k {
                    let mut elems = [UnpackedIntElem::default(); 64];
                    for j in 0..64 {
                        let kg = cb * 64 + j;
                        if kg < k_cols {
                            elems[j] = raw_elems_nat[tok * k_cols + kg];
                        }
                    }
                    let mut slices = Vec::new();
                    cpu_slice_act_elems_block64(&elems, prec, strict_multi_window, &mut slices);
                    nat_blocks[tok * tiles_k + cb] = slices;
                }
            }
        }

        let h64_blocks = if need_h64 {
            let mut hb = vec![Vec::new(); n_tokens * tiles_k];
            for tok in 0..n_tokens {
                for cb in 0..tiles_k {
                    let mut elems = [UnpackedIntElem::default(); 64];
                    for j in 0..64 {
                        let kg = cb * 64 + j;
                        if kg < k_cols {
                            elems[j] = raw_elems_nat[tok * k_cols + kg];
                        }
                    }
                    let rot_elems = Self::rotate_elems_block64(
                        &elems,
                        cb,
                        k_cols,
                        transform_kind,
                        sign_mask,
                        sign_seed_u64,
                    );
                    // Rotated `H_64` activations span up to 18 octaves -> use at least `BFP16`/`BFP24`!
                    let rot_prec = if prec == CpuPolicyAPrecision::W8A8I8StickyI64 {
                        CpuPolicyAPrecision::Bfp16StickyI64
                    } else {
                        prec
                    };
                    let mut slices = Vec::new();
                    cpu_slice_act_elems_block64(
                        &rot_elems,
                        rot_prec,
                        strict_multi_window,
                        &mut slices,
                    );
                    hb[tok * tiles_k + cb] = slices;
                }
            }
            Some(hb)
        } else {
            None
        };

        Self {
            n_tokens,
            k_cols,
            tiles_k,
            prec,
            strict_multi_window,
            transform_kind,
            sign_seed_u64,
            sign_mask_owned: sign_mask.map(|s| s.to_vec()),
            tok_has_nonfin,
            raw_elems_nat,
            nat_blocks,
            h64_blocks,
        }
    }

    /// Apply exact integer `H_64` Walsh-Hadamard or `K_16` butterfly rotation with Rademacher sign flips
    /// to one `64`-element `UnpackedIntElem` block.
    ///
    /// Used by: `PreparedCpuActSlices::build`, `PreparedCpuActSlices::slice_subtile_scaled_block`, and
    /// `eval_v3_single_chunk_vnni_into_accs`.
    /// Calls: `cpu_sign_flip`, `transform_block16_int_k16`, `block64_rademacher_signs`, and
    /// `transform_block64_int_h64`.
    #[inline]
    fn rotate_elems_block64(
        elems: &[UnpackedIntElem; 64],
        cb: usize,
        k_cols: usize,
        transform_kind: u8,
        sign_mask: Option<&[u8]>,
        sign_seed_u64: u64,
    ) -> [UnpackedIntElem; 64] {
        if transform_kind == 2 {
            let mut out64 = [UnpackedIntElem::default(); 64];
            for q16 in 0..4 {
                let mut sub = [UnpackedIntElem::default(); 16];
                let mut sbits = 0u16;
                for j in 0..16 {
                    let kg = cb * 64 + q16 * 16 + j;
                    sub[j] = elems[q16 * 16 + j];
                    if kg < k_cols && cpu_sign_flip(sign_mask, sign_seed_u64, kg) {
                        sbits |= 1u16 << j;
                    }
                }
                let r16 = transform_block16_int_k16(&sub, sbits, false);
                out64[q16 * 16..(q16 + 1) * 16].copy_from_slice(&r16);
            }
            out64
        } else {
            let sbits = if let Some(sm) = sign_mask {
                let mut sb = 0u64;
                for j in 0..64 {
                    let kg = cb * 64 + j;
                    if kg < k_cols && cpu_sign_flip(Some(sm), 0, kg) {
                        sb |= 1u64 << j;
                    }
                }
                sb
            } else {
                block64_rademacher_signs(sign_seed_u64, cb as u64)
            };
            transform_block64_int_h64(elems, sbits)
        }
    }

    /// Pre-multiply activation block `(tok, cb)` by sub-tile per-element companion scales for row `gr`
    /// (with optional `H_64`/`K_16` rotation) and slice into Policy (A) integer limbs.
    ///
    /// Used by: `eval_v3_single_chunk_vnni_into_accs` and `eval_raw_passthrough_vnni_into_accs`.
    /// Calls: `CpuV3CompanionSpec::scale_elem_int`, `mul_unpacked_int`,
    /// `PreparedCpuActSlices::rotate_elems_block64`, and `cpu_slice_act_elems_block64`.
    fn slice_subtile_scaled_block(
        &self,
        tok: usize,
        cb: usize,
        gr: usize,
        m_global: usize,
        is_h64: bool,
        comp: &CpuV3CompanionSpec<'_>,
        out_slices: &mut Vec<CpuSlicedActBlock64>,
    ) {
        let mut elems = [UnpackedIntElem::default(); 64];
        for j in 0..64 {
            let kg = cb * 64 + j;
            if kg < self.k_cols {
                let xu = self.raw_elems_nat[tok * self.k_cols + kg];
                let su = comp.scale_elem_int(gr, kg, m_global, self.k_cols);
                elems[j] = mul_unpacked_int(xu, su);
            }
        }
        let target_prec = if self.prec == CpuPolicyAPrecision::W8A8I8StickyI64 {
            CpuPolicyAPrecision::Bfp16StickyI64
        } else {
            self.prec
        };
        if is_h64 {
            let rot = Self::rotate_elems_block64(
                &elems,
                cb,
                self.k_cols,
                self.transform_kind,
                self.sign_mask_owned.as_deref(),
                self.sign_seed_u64,
            );
            cpu_slice_act_elems_block64(&rot, target_prec, self.strict_multi_window, out_slices);
        } else {
            cpu_slice_act_elems_block64(&elems, target_prec, self.strict_multi_window, out_slices);
        }
    }
}

/// Evaluate a single `V3` chunk (`m_chunk` rows starting at `row_offset` inside `[m_global, k_cols]`)
/// into per-`(token, row)` `DualStickyAcc` accumulators using pure-integer Zen 4 `AVX-512 VNNI`/`VBMI`
/// (or bit-identical scalar integer fallback when `!use_avx512`).
///
/// Used by: `cpu_vnni_swizzled_v3_linear_exec_with_companions`,
/// `cpu_vnni_exact_funnel_exec_with_companions`, and `cpu_vnni_moe_grouped_linear_exec_with_isa`.
/// Calls: `parse_v3_payload_directory`, `decode_bitlock_v3`, `eval_raw_passthrough_vnni_into_accs`,
/// `parse_gpu_exec_meta_from_payload`, `v3_plane_slice`, `parse_swizzled_tile_plane_header`,
/// `decode_tile_scales_int`, `eval_swizzled_tile_row_all_subfmts`,
/// `collect_v3_plane_block64_slices_local`, `unpack_split3_plane_a_or_ab_block64_int`,
/// `unpack_v3_non_swizzled_block64_int`, `dot_3byte_weight_act_block64`, and
/// `visit_dyadic_outliers_in_meta`.
#[allow(clippy::too_many_arguments)]
fn eval_v3_single_chunk_vnni_into_accs(
    desc: &TensorRuntimeDesc,
    chunk_payload: &[u8],
    m_chunk: usize,
    row_offset: usize,
    m_global: usize,
    acts: &PreparedCpuActSlices,
    comp: &CpuV3CompanionSpec<'_>,
    include_plane_a: bool,
    include_plane_b: bool,
    row_filter: Option<&[bool]>,
    use_avx512: bool,
    accs_n_major: &mut [DualStickyAcc],
) -> Result<(), String> {
    if m_chunk == 0 || acts.k_cols == 0 || acts.n_tokens == 0 {
        return Ok(());
    }
    let n_tokens = acts.n_tokens;
    let k_cols = acts.k_cols;
    let tiles_k = acts.tiles_k;
    let tiles_m = m_chunk.max(1).div_ceil(16);

    let (hdr, entries) = parse_v3_payload_directory(chunk_payload)?;
    if entries.is_empty() {
        return Ok(());
    }
    let blk_size = hdr.block_size.max(16) as usize;
    if blk_size == 16 && !entries.iter().any(|e| e.encoding == ENC_LEGACY_CASCADE_V2_COMPAT) {
        let mut sub_desc = *desc;
        sub_desc.m_rows = m_chunk as u32;
        sub_desc.num_experts = 1;
        sub_desc.flags &= !(DESC_FLAG_IS_PASSTHROUGH | DESC_FLAG_IS_MULTI_CHUNK_PLANES);
        let mut raw_chunk = Vec::new();
        decode_bitlock_v3(&sub_desc, chunk_payload, &mut raw_chunk)?;
        eval_raw_passthrough_vnni_into_accs(
            &raw_chunk,
            desc.native_dtype,
            m_chunk,
            row_offset,
            m_global,
            acts,
            comp,
            false,
            row_filter,
            use_avx512,
            accs_n_major,
        );
        return Ok(());
    }

    let meta_opt = parse_gpu_exec_meta_from_payload(chunk_payload)?;

    // Discover optional inline `PLANE_TIER_SCALE` companion scale plane inside the V3 payload,
    // or bind 16-element external companion micro-scales (`scale_mode` `3..=5`).
    let mut companion_scale: Option<(&[u8], u8, usize)> = None;
    for e in &entries {
        if e.tier_id == PLANE_TIER_SCALE {
            let sl = v3_plane_slice(chunk_payload, e)?;
            let gs = if sl.len() == m_chunk * k_cols.div_ceil(16) && e.elem_dtype != BITLOCK_DTYPE_F32
            {
                16usize
            } else if sl.len() == m_chunk * dtype_byte_len(e.elem_dtype, 1) {
                0usize
            } else {
                16usize
            };
            companion_scale = Some((sl, e.elem_dtype, gs));
            break;
        }
    }
    if companion_scale.is_none() && matches!(comp.scale_mode, 3..=5) {
        if let Some(sb) = comp.scale_bytes {
            companion_scale = Some((sb, comp.scale_dtype, 16));
        }
    }

    let total_chunk_elems = m_chunk * k_cols;
    let total_b64 = total_chunk_elems.div_ceil(64);
    let nat_dt_code = DtypeCode::from_u8(desc.native_dtype).unwrap_or(DtypeCode::BF16);

    // Pre-index two-plane `ENC_SPLIT3_BF16` `Plane-B` slices when both `Plane-A` and `Plane-B` are requested.
    let mut split3_b_map: Option<Vec<Option<&[u8]>>> = None;
    if include_plane_a && include_plane_b {
        for eb in &entries {
            if eb.encoding == ENC_SPLIT3_BF16 && (eb.plane_flags & PLANE_FLAG_PLANE_B) != 0 {
                let b_slices = collect_v3_plane_block64_slices_local(chunk_payload, eb, total_b64)?;
                let mut map = vec![None; total_b64];
                for (bid, bbody) in b_slices {
                    map[bid] = Some(bbody);
                }
                split3_b_map = Some(map);
                break;
            }
        }
    }

    let mut inline_affine_zp_seen = false;

    for e in &entries {
        if (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0 || e.tier_id == 0 || e.tier_id >= 0x80 {
            if (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0 {
                continue;
            }
        }
        let is_plane_b = (e.plane_flags & PLANE_FLAG_PLANE_B) != 0;
        if is_plane_b && e.encoding == ENC_SPLIT3_BF16 {
            // Spliced together with `Plane-A` via `split3_b_map` when `include_plane_a && include_plane_b`.
            continue;
        }
        if is_plane_b && !include_plane_b {
            continue;
        }
        if !is_plane_b && !include_plane_a {
            continue;
        }

        let pslice = v3_plane_slice(chunk_payload, e)?;

        if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
            let shdr = parse_swizzled_tile_plane_header(pslice)?;
            if shdr.scale_fmt == TILE_SCALE_F32_AFFINE_16 {
                inline_affine_zp_seen = true;
            }
            let elem_dt = if e.elem_dtype != 0 {
                e.elem_dtype
            } else {
                desc.native_dtype
            };
            let rt_subfmt =
                if shdr.subfmt == TILE_SUBFMT_DYADIC_EXPDELTA_INT8 && shdr.weight_slice_count == 7 {
                    19
                } else {
                    runtime_dispatch_subfmt(shdr.subfmt, shdr.weight_slice_count, desc.native_dtype)
                };
            let tcount = shdr.tile_count as usize;
            let bpr = (shdr.blocks_per_row as usize).max(tiles_k).max(1);
            let va_stride = (shdr.weight_slice_count as usize) * 256;
            let aux_stride = (shdr.aux_stride_64 as usize) * 64;
            let sc_stride = tile_scale_stride_bytes(shdr.scale_fmt);
            let indexed = (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0 && shdr.idx_offset > 0;
            let is_h64 = (e.plane_flags & PLANE_FLAG_H64) != 0;
            let handled_blk16_ext = matches!(comp.scale_mode, 3..=5)
                && matches!(
                    rt_subfmt,
                    TILE_SUBFMT_SPARSE_INT4_2OF4 | TILE_SUBFMT_NVFP4_E2M1_INT8
                );

            // Group tiles by `tile_m` (`0..tiles_m`) so rows evaluate in parallel across `Rayon` with zero lock contention!
            let mut tiles_by_tm: Vec<Vec<(usize, usize)>> = vec![Vec::new(); tiles_m];
            for local_t in 0..tcount {
                let tid = if indexed {
                    read_u32_le(&pslice[shdr.idx_offset as usize..], local_t) as usize
                } else {
                    local_t
                };
                let tm = tid / bpr;
                let cb = tid % bpr;
                if tm < tiles_m && cb < tiles_k {
                    tiles_by_tm[tm].push((local_t, cb));
                }
            }

            let per_tm_results: Result<Vec<(usize, Vec<DualStickyAcc>)>, String> = tiles_by_tm
                .into_par_iter()
                .enumerate()
                .filter(|(_, list)| !list.is_empty())
                .map(|(tm, list)| {
                    let rows_in_tm = 16.min(m_chunk.saturating_sub(tm * 16));
                    let mut local_accs =
                        vec![DualStickyAcc::zero(acts.prec.uses_u128()); n_tokens * rows_in_tm];
                    let any_row_active = (0..rows_in_tm).any(|r| {
                        let gr = row_offset + tm * 16 + r;
                        gr < m_global && row_filter.map(|f| f[gr]).unwrap_or(true)
                    });
                    if !any_row_active {
                        return Ok((tm, local_accs));
                    }
                    let mut scaled_act_buf = Vec::new();

                    for &(local_t, cb) in &list {
                        let va_off = (shdr.weight_slice_offset as usize) + local_t * va_stride;
                        let aux_off = (shdr.aux_offset as usize) + local_t * aux_stride;
                        let sc_off = (shdr.scale_offset as usize) + local_t * sc_stride;
                        let va = &pslice[va_off..va_off + va_stride];
                        let aux = if aux_stride > 0 {
                            &pslice[aux_off..aux_off + aux_stride]
                        } else {
                            &[][..]
                        };
                        let sc_raw = if sc_stride > 0 {
                            &pslice[sc_off..sc_off + sc_stride]
                        } else {
                            &[][..]
                        };
                        let scales = decode_tile_scales_int(&shdr, sc_raw, desc.native_dtype)?;

                        for r in 0..rows_in_tm {
                            let lr = tm * 16 + r;
                            let gr = row_offset + lr;
                            if gr >= m_global || row_filter.map(|f| !f[gr]).unwrap_or(false) {
                                continue;
                            }
                            let uniform_ext_sc =
                                comp.tile_uniform_scale(gr, cb, m_global, k_cols);
                            let need_subtile_act_scale = comp.has_external_scale()
                                && uniform_ext_sc.is_none()
                                && !handled_blk16_ext;

                            for tok in 0..n_tokens {
                                let act_slices: &[CpuSlicedActBlock64] = if need_subtile_act_scale {
                                    acts.slice_subtile_scaled_block(
                                        tok,
                                        cb,
                                        gr,
                                        m_global,
                                        is_h64,
                                        comp,
                                        &mut scaled_act_buf,
                                    );
                                    &scaled_act_buf
                                } else if is_h64 {
                                    &acts.h64_blocks.as_ref().unwrap()[tok * tiles_k + cb]
                                } else {
                                    &acts.nat_blocks[tok * tiles_k + cb]
                                };
                                eval_swizzled_tile_row_all_subfmts(
                                    rt_subfmt,
                                    &shdr,
                                    va,
                                    aux,
                                    &scales,
                                    desc.native_dtype,
                                    elem_dt,
                                    r,
                                    gr,
                                    cb,
                                    k_cols,
                                    companion_scale,
                                    uniform_ext_sc,
                                    act_slices,
                                    use_avx512,
                                    &mut local_accs[tok * rows_in_tm + r],
                                )?;
                            }
                        }
                    }
                    Ok((tm, local_accs))
                })
                .collect();

            for (tm, local_accs) in per_tm_results? {
                let rows_in_tm = 16.min(m_chunk.saturating_sub(tm * 16));
                for r in 0..rows_in_tm {
                    let gr = row_offset + tm * 16 + r;
                    if gr < m_global {
                        for tok in 0..n_tokens {
                            accs_n_major[tok * m_global + gr]
                                .merge_other(local_accs[tok * rows_in_tm + r]);
                        }
                    }
                }
            }
            continue;
        }

        // Legacy CSR patch plane (`ENC_BLOCK_CSR_PATCH`) ONLY if `PLANE_ID_GPU_EXEC_META` dyadic strips are absent!
        if (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 && e.encoding == ENC_BLOCK_CSR_PATCH {
            let has_dyadic_meta = meta_opt.as_ref().is_some_and(|(_, mh, _)| {
                (mh.meta_flags_u32
                    & (crate::codec::descriptor_types::BITLOCK_EXEC_META_FLAG_HAS_DYADIC_STRIPS
                        | crate::codec::descriptor_types::BITLOCK_EXEC_META_FLAG_HAS_FLAT_OUTLIERS))
                    != 0
                    && (e.plane_flags & PLANE_FLAG_H64) == 0
            });
            if !has_dyadic_meta {
                let count = csr_patch_record_count(pslice, e.elem_dtype)?;
                let is_h64_csr = (e.plane_flags & PLANE_FLAG_H64) != 0;
                for i in 0..count {
                    let (e_idx, raw_val, _) = decode_csr_patch_record_f64(pslice, i, e.elem_dtype);
                    if raw_val == 0.0 {
                        continue;
                    }
                    let lr = e_idx / k_cols;
                    let kg = e_idx % k_cols;
                    let gr = row_offset + lr;
                    if lr >= m_chunk
                        || gr >= m_global
                        || row_filter.map(|f| !f[gr]).unwrap_or(false)
                    {
                        continue;
                    }
                    let mut wu = unpack_elem_to_int(&raw_val.to_le_bytes(), 0, BITLOCK_DTYPE_F64);
                    if !is_h64_csr && comp.has_external_scale() {
                        wu = mul_unpacked_int(wu, comp.scale_elem_int(gr, kg, m_global, k_cols));
                    }
                    for tok in 0..n_tokens {
                        let xu = if is_h64_csr {
                            let cb = kg >> 6;
                            let mut elems = [UnpackedIntElem::default(); 64];
                            for j in 0..64 {
                                let c_kg = cb * 64 + j;
                                if c_kg < k_cols {
                                    elems[j] = acts.raw_elems_nat[tok * k_cols + c_kg];
                                }
                            }
                            PreparedCpuActSlices::rotate_elems_block64(
                                &elems,
                                cb,
                                k_cols,
                                acts.transform_kind,
                                acts.sign_mask_owned.as_deref(),
                                acts.sign_seed_u64,
                            )[kg & 63]
                        } else {
                            acts.raw_elems_nat[tok * k_cols + kg]
                        };
                        if wu.sig != 0 && xu.sig != 0 {
                            let (ph, pl) = mul_u64_u64_to_u128_pair(wu.sig, xu.sig);
                            accs_n_major[tok * m_global + gr].merge_other(DualStickyAcc::U128(
                                StickySuperAccU128 {
                                    sign: wu.sign ^ xu.sign,
                                    hi: ph,
                                    lo: pl,
                                    exp2: wu.exp2 + xu.exp2,
                                }
                                .canonicalize(),
                            ));
                        }
                    }
                }
            }
            continue;
        }

        // Legacy `v0.2` compatibility stream (`ENC_LEGACY_CASCADE_V2_COMPAT`):
        if e.encoding == ENC_LEGACY_CASCADE_V2_COMPAT {
            let dt_u8 = if e.elem_dtype != 0 {
                e.elem_dtype
            } else {
                desc.native_dtype
            };
            let dt_code = DtypeCode::from_u8(dt_u8)
                .ok_or_else(|| format!("unsupported V2 compat dtype {}", dt_u8))?;
            let tfmt = dt_code
                .to_cascade_input_format()
                .ok_or_else(|| format!("unsupported V2 compat format {:?}", dt_code))?;
            let mut raw_chunk = Vec::new();
            decode_cascade_chunk(tfmt, total_chunk_elems, pslice, &mut raw_chunk)?;
            eval_raw_passthrough_vnni_into_accs(
                &raw_chunk,
                dt_u8,
                m_chunk,
                row_offset,
                m_global,
                acts,
                comp,
                (e.plane_flags & PLANE_FLAG_H64) != 0,
                row_filter,
                use_avx512,
                accs_n_major,
            );
            continue;
        }

        // Unindexed `ENC_PASSTHROUGH` plane inside a V3 container:
        if (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0 && e.encoding == ENC_PASSTHROUGH {
            eval_raw_passthrough_vnni_into_accs(
                pslice,
                desc.native_dtype,
                m_chunk,
                row_offset,
                m_global,
                acts,
                comp,
                (e.plane_flags & PLANE_FLAG_H64) != 0,
                row_filter,
                use_avx512,
                accs_n_major,
            );
            continue;
        }

        // Non-swizzled `block_size == 64` plane (`ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ`, `ENC_SPLIT3_BF16`, `T1..T7` flat/indexed):
        let edtype = DtypeCode::from_u8(if e.elem_dtype != 0 {
            e.elem_dtype
        } else {
            desc.native_dtype
        })
        .unwrap_or(nat_dt_code);
        let is_h64 = (e.plane_flags & PLANE_FLAG_H64) != 0;
        let blk_slices = collect_v3_plane_block64_slices_local(chunk_payload, e, total_b64)?;

        if k_cols % 64 == 0 {
            let bpr = k_cols / 64;
            let mut blks_by_lr: Vec<Vec<(usize, &[u8])>> = vec![Vec::new(); m_chunk];
            for (bid, body) in blk_slices {
                let lr = bid / bpr;
                let cb = bid % bpr;
                if lr < m_chunk {
                    blks_by_lr[lr].push((cb, body));
                }
            }
            let b_map_ref = split3_b_map.as_deref();
            let per_row: Result<Vec<(usize, Vec<DualStickyAcc>)>, String> = blks_by_lr
                .into_par_iter()
                .enumerate()
                .filter(|&(lr, ref list)| {
                    let gr = row_offset + lr;
                    !list.is_empty()
                        && gr < m_global
                        && row_filter.map(|f| f[gr]).unwrap_or(true)
                })
                .map(|(lr, list)| {
                    let gr = row_offset + lr;
                    let mut r_accs = vec![DualStickyAcc::zero(acts.prec.uses_u128()); n_tokens];
                    let mut tmp_w_slices = Vec::new();
                    let mut scaled_x_buf = Vec::new();
                    for (cb, body) in list {
                        let bid = lr * bpr + cb;
                        let mut blk_e = if e.encoding == ENC_SPLIT3_BF16 {
                            let bb = b_map_ref.and_then(|m| m.get(bid).and_then(|x| *x));
                            unpack_split3_plane_a_or_ab_block64_int(edtype, body, bb)?
                        } else {
                            unpack_v3_non_swizzled_block64_int(
                                e.tier_id,
                                e.encoding,
                                edtype,
                                nat_dt_code,
                                body,
                            )?
                        };
                        if !is_h64 && comp.has_external_scale() {
                            for j in 0..64 {
                                let kg = cb * 64 + j;
                                blk_e[j] = mul_unpacked_int(
                                    blk_e[j],
                                    comp.scale_elem_int(gr, kg, m_global, k_cols),
                                );
                            }
                        }
                        cpu_slice_act_elems_block64(
                            &blk_e,
                            CpuPolicyAPrecision::Bfp24StickyU128,
                            true,
                            &mut tmp_w_slices,
                        );
                        if tmp_w_slices.is_empty() {
                            continue;
                        }
                        let h64_unif_sc = if is_h64 && comp.has_external_scale() {
                            comp.tile_uniform_scale(gr, cb, m_global, k_cols)
                        } else {
                            None
                        };
                        let h64_subtile_sc =
                            is_h64 && comp.has_external_scale() && h64_unif_sc.is_none();

                        for tok in 0..n_tokens {
                            let act_slices: &[CpuSlicedActBlock64] = if h64_subtile_sc {
                                acts.slice_subtile_scaled_block(
                                    tok,
                                    cb,
                                    gr,
                                    m_global,
                                    true,
                                    comp,
                                    &mut scaled_x_buf,
                                );
                                &scaled_x_buf
                            } else if is_h64 {
                                &acts.h64_blocks.as_ref().unwrap()[tok * tiles_k + cb]
                            } else {
                                &acts.nat_blocks[tok * tiles_k + cb]
                            };
                            for ws in &tmp_w_slices {
                                let (wb2, wb1, wb0, w_exp) = if ws.num_limbs == 2 {
                                    (ws.b2_s8, ws.b1_u8, [0u8; 64], ws.exp_x - 8)
                                } else {
                                    (ws.b2_s8, ws.b1_u8, ws.b0_u8, ws.exp_x)
                                };
                                for xs in act_slices {
                                    let d =
                                        dot_3byte_weight_act_block64(&wb2, &wb1, &wb0, xs, use_avx512);
                                    if let Some(usc) = h64_unif_sc {
                                        r_accs[tok].add_i64_scaled(d, w_exp + xs.exp_x, usc);
                                    } else {
                                        r_accs[tok].add_i64_pow2(d, w_exp + xs.exp_x);
                                    }
                                }
                            }
                        }
                    }
                    Ok((gr, r_accs))
                })
                .collect();

            for (gr, r_accs) in per_row? {
                for tok in 0..n_tokens {
                    accs_n_major[tok * m_global + gr].merge_other(r_accs[tok]);
                }
            }
        } else {
            // Unaligned `k_cols % 64 != 0` flat `block64` layout (`g = bid * 64 + j -> lr = g / k_cols, kg = g % k_cols`):
            let b_map_ref = split3_b_map.as_deref();
            for (bid, body) in blk_slices {
                let blk_e = if e.encoding == ENC_SPLIT3_BF16 {
                    let bb = b_map_ref.and_then(|m| m.get(bid).and_then(|x| *x));
                    unpack_split3_plane_a_or_ab_block64_int(edtype, body, bb)?
                } else {
                    unpack_v3_non_swizzled_block64_int(
                        e.tier_id,
                        e.encoding,
                        edtype,
                        nat_dt_code,
                        body,
                    )?
                };
                for j in 0..64 {
                    let g = bid * 64 + j;
                    if g >= total_chunk_elems {
                        break;
                    }
                    let lr = g / k_cols;
                    let kg = g % k_cols;
                    let gr = row_offset + lr;
                    if gr >= m_global || row_filter.map(|f| !f[gr]).unwrap_or(false) {
                        continue;
                    }
                    let mut wu = blk_e[j];
                    if wu.sig == 0 {
                        continue;
                    }
                    if comp.has_external_scale() {
                        wu = mul_unpacked_int(wu, comp.scale_elem_int(gr, kg, m_global, k_cols));
                    }
                    if wu.sig == 0 {
                        continue;
                    }
                    for tok in 0..n_tokens {
                        let xu = acts.raw_elems_nat[tok * k_cols + kg];
                        if xu.sig != 0 {
                            let (ph, pl) = mul_u64_u64_to_u128_pair(wu.sig, xu.sig);
                            accs_n_major[tok * m_global + gr].merge_other(DualStickyAcc::U128(
                                StickySuperAccU128 {
                                    sign: wu.sign ^ xu.sign,
                                    hi: ph,
                                    lo: pl,
                                    exp2: wu.exp2 + xu.exp2,
                                }
                                .canonicalize(),
                            ));
                        }
                    }
                }
            }
        }
    }

    // Inline `32`-lane `4`-byte dyadic integer outlier strips in `PLANE_ID_GPU_EXEC_META`!
    if include_plane_a {
        if let Some((_, ref meta, mslice)) = meta_opt {
            visit_dyadic_outliers_in_meta(meta, mslice, |lr, kg, vf, _is_nz| {
                if vf == 0.0 || lr >= m_chunk || kg >= k_cols {
                    return;
                }
                let gr = row_offset + lr;
                if gr >= m_global || row_filter.map(|f| !f[gr]).unwrap_or(false) {
                    return;
                }
                let mut wu = unpack_elem_to_int(&vf.to_le_bytes(), 0, BITLOCK_DTYPE_F64);
                if comp.has_external_scale() {
                    wu = mul_unpacked_int(wu, comp.scale_elem_int(gr, kg, m_global, k_cols));
                }
                if wu.sig == 0 {
                    return;
                }
                for tok in 0..n_tokens {
                    let xu = acts.raw_elems_nat[tok * k_cols + kg];
                    if xu.sig != 0 {
                        let (ph, pl) = mul_u64_u64_to_u128_pair(wu.sig, xu.sig);
                        accs_n_major[tok * m_global + gr].merge_other(DualStickyAcc::U128(
                            StickySuperAccU128 {
                                sign: wu.sign ^ xu.sign,
                                hi: ph,
                                lo: pl,
                                exp2: wu.exp2 + xu.exp2,
                            }
                            .canonicalize(),
                        ));
                    }
                }
            })?;
        }
    }

    // Subtract external `qzeros` bilinear dot-product term `sum_k zp(gr, k) * scale(gr, k) * x(tok, k)`
    // in pure integer when external `qzeros` are present and not already baked into `TILE_SCALE_F32_AFFINE_16`.
    if include_plane_a && comp.has_external_qzeros() && !inline_affine_zp_seen {
        let zp_rows: Vec<(usize, Vec<DualStickyAcc>)> = (0..m_chunk)
            .into_par_iter()
            .filter(|&lr| {
                let gr = row_offset + lr;
                gr < m_global && row_filter.map(|f| f[gr]).unwrap_or(true)
            })
            .map(|lr| {
                let gr = row_offset + lr;
                let mut r_accs = vec![DualStickyAcc::zero(acts.prec.uses_u128()); n_tokens];
                let mut tmp_z_slices = Vec::new();
                for cb in 0..tiles_k {
                    let mut z_blk = [UnpackedIntElem::default(); 64];
                    let mut any_z = false;
                    for j in 0..64 {
                        let kg = cb * 64 + j;
                        if kg < k_cols {
                            let mut zu = comp.zp_elem_int(gr, kg, m_global);
                            if zu.sig != 0 {
                                zu.sign ^= 1;
                                if comp.has_external_scale() {
                                    zu = mul_unpacked_int(
                                        zu,
                                        comp.scale_elem_int(gr, kg, m_global, k_cols),
                                    );
                                }
                                if zu.sig != 0 {
                                    any_z = true;
                                    z_blk[j] = zu;
                                }
                            }
                        }
                    }
                    if !any_z {
                        continue;
                    }
                    cpu_slice_act_elems_block64(
                        &z_blk,
                        CpuPolicyAPrecision::Bfp24StickyU128,
                        true,
                        &mut tmp_z_slices,
                    );
                    for zs in &tmp_z_slices {
                        let (zb2, zb1, zb0, z_exp) = if zs.num_limbs == 2 {
                            (zs.b2_s8, zs.b1_u8, [0u8; 64], zs.exp_x - 8)
                        } else {
                            (zs.b2_s8, zs.b1_u8, zs.b0_u8, zs.exp_x)
                        };
                        for tok in 0..n_tokens {
                            for xs in &acts.nat_blocks[tok * tiles_k + cb] {
                                let d = dot_3byte_weight_act_block64(&zb2, &zb1, &zb0, xs, use_avx512);
                                r_accs[tok].add_i64_pow2(d, z_exp + xs.exp_x);
                            }
                        }
                    }
                }
                (gr, r_accs)
            })
            .collect();

        for (gr, r_accs) in zp_rows {
            for tok in 0..n_tokens {
                accs_n_major[tok * m_global + gr].merge_other(r_accs[tok]);
            }
        }
    }

    Ok(())
}

/// Evaluate a raw dense/passthrough weight chunk (`[m_chunk, k_cols]`, optional companion scales,
/// zero-points, and `H_64` rotation) into `DualStickyAcc` accumulators via `AVX-512 VNNI` or scalar math.
///
/// Used by: `eval_v3_single_chunk_vnni_into_accs`,
/// `cpu_vnni_swizzled_v3_linear_exec_with_companions`, and `cpu_vnni_moe_grouped_linear_exec_with_isa`.
/// Calls: `unpack_elem_to_int`, `CpuV3CompanionSpec::zp_elem_int`, `add_unpacked_int`,
/// `CpuV3CompanionSpec::scale_elem_int`, `mul_unpacked_int`, `cpu_slice_act_elems_block64`,
/// `PreparedCpuActSlices::slice_subtile_scaled_block`, and `dot_3byte_weight_act_block64`.
#[allow(clippy::too_many_arguments)]
fn eval_raw_passthrough_vnni_into_accs(
    raw_w: &[u8],
    w_dtype: u8,
    m_chunk: usize,
    row_offset: usize,
    m_global: usize,
    acts: &PreparedCpuActSlices,
    comp: &CpuV3CompanionSpec<'_>,
    is_h64: bool,
    row_filter: Option<&[bool]>,
    use_avx512: bool,
    accs_n_major: &mut [DualStickyAcc],
) {
    let n_tokens = acts.n_tokens;
    let k_cols = acts.k_cols;
    let tiles_k = acts.tiles_k;
    let use_u128 = acts.prec.uses_u128();

    let per_row: Vec<(usize, Vec<DualStickyAcc>)> = (0..m_chunk)
        .into_par_iter()
        .filter(|&lr| {
            let gr = row_offset + lr;
            gr < m_global && row_filter.map(|f| f[gr]).unwrap_or(true)
        })
        .map(|lr| {
            let gr = row_offset + lr;
            let mut r_accs = vec![DualStickyAcc::zero(use_u128); n_tokens];
            let mut tmp_slices = Vec::new();
            let mut scaled_x_buf = Vec::new();
            for cb in 0..tiles_k {
                let mut blk_e = [UnpackedIntElem::default(); 64];
                for j in 0..64 {
                    let kg = cb * 64 + j;
                    if kg < k_cols {
                        let mut wu = unpack_elem_to_int(raw_w, lr * k_cols + kg, w_dtype);
                        if !is_h64 && comp.has_external_qzeros() {
                            let mut zu = comp.zp_elem_int(gr, kg, m_global);
                            if zu.sig != 0 {
                                zu.sign ^= 1;
                                wu = add_unpacked_int(wu, zu);
                            }
                        }
                        if !is_h64 && comp.has_external_scale() {
                            wu = mul_unpacked_int(wu, comp.scale_elem_int(gr, kg, m_global, k_cols));
                        }
                        blk_e[j] = wu;
                    }
                }
                cpu_slice_act_elems_block64(
                    &blk_e,
                    CpuPolicyAPrecision::Bfp24StickyU128,
                    true,
                    &mut tmp_slices,
                );
                let h64_unif_sc = if is_h64 && comp.has_external_scale() {
                    comp.tile_uniform_scale(gr, cb, m_global, k_cols)
                } else {
                    None
                };
                let h64_subtile_sc =
                    is_h64 && comp.has_external_scale() && h64_unif_sc.is_none();

                for tok in 0..n_tokens {
                    let act_slices: &[CpuSlicedActBlock64] = if h64_subtile_sc {
                        acts.slice_subtile_scaled_block(
                            tok,
                            cb,
                            gr,
                            m_global,
                            true,
                            comp,
                            &mut scaled_x_buf,
                        );
                        &scaled_x_buf
                    } else if is_h64 {
                        &acts.h64_blocks.as_ref().unwrap()[tok * tiles_k + cb]
                    } else {
                        &acts.nat_blocks[tok * tiles_k + cb]
                    };
                    for ws in &tmp_slices {
                        let (wb2, wb1, wb0, w_exp) = if ws.num_limbs == 2 {
                            (ws.b2_s8, ws.b1_u8, [0u8; 64], ws.exp_x - 8)
                        } else {
                            (ws.b2_s8, ws.b1_u8, ws.b0_u8, ws.exp_x)
                        };
                        for xs in act_slices {
                            let d = dot_3byte_weight_act_block64(&wb2, &wb1, &wb0, xs, use_avx512);
                            if let Some(usc) = h64_unif_sc {
                                r_accs[tok].add_i64_scaled(d, w_exp + xs.exp_x, usc);
                            } else {
                                r_accs[tok].add_i64_pow2(d, w_exp + xs.exp_x);
                            }
                        }
                    }
                }
            }
            let _ = &acts.tok_has_nonfin;
            (gr, r_accs)
        })
        .collect();

    for (gr, r_accs) in per_row {
        for tok in 0..n_tokens {
            accs_n_major[tok * m_global + gr].merge_other(r_accs[tok]);
        }
    }
}

/// Inspect single-chunk, multi-chunk, or passthrough payload headers to determine whether natural
/// and/or `H_64`-rotated activation slices, affine zero-points, exact float planes, and Rademacher
/// sign seeds/masks are required.
///
/// Used by: `cpu_vnni_swizzled_v3_linear_exec_with_companions`,
/// `cpu_vnni_exact_funnel_exec_with_companions`, and `cpu_vnni_moe_grouped_linear_exec_with_isa`.
/// Calls: `CpuV3CompanionSpec::has_external_qzeros`, `parse_v3_payload_directory`,
/// `parse_gpu_exec_meta_from_payload`, `v3_plane_slice`, `parse_swizzled_tile_plane_header`,
/// `parse_multi_chunk_dir`, and `is_v3_single_chunk_payload`.
fn inspect_payload_requirements(
    desc: &TensorRuntimeDesc,
    payload: &[u8],
    comp: &CpuV3CompanionSpec<'_>,
) -> Result<(bool, bool, bool, bool, u64, Option<Vec<u8>>), String> {
    let mut need_nat = comp.has_external_qzeros();
    let mut need_h64 = false;
    let mut has_asym_zp = comp.has_external_qzeros();
    let mut has_exact_float_plane = false;
    let mut sign_seed = desc.sign_seed_u64;
    let mut explicit_sign_mask: Option<Vec<u8>> = comp.sign_mask.map(|s| s.to_vec());

    let scan_chunk = |chunk: &[u8],
                      nn: &mut bool,
                      nh: &mut bool,
                      az: &mut bool,
                      ef: &mut bool,
                      ss: &mut u64,
                      sm: &mut Option<Vec<u8>>|
     -> Result<(), String> {
        let (h, ents) = parse_v3_payload_directory(chunk)?;
        if h.block_size == 16 {
            *nn = true;
            *ef = true;
        }
        if let Some((_, mh, _)) = parse_gpu_exec_meta_from_payload(chunk)? {
            if mh.sign_seed_u64 != 0 && *ss == 0 {
                *ss = mh.sign_seed_u64;
            }
            if (mh.meta_flags_u32
                & (crate::codec::descriptor_types::BITLOCK_EXEC_META_FLAG_HAS_DYADIC_STRIPS
                    | crate::codec::descriptor_types::BITLOCK_EXEC_META_FLAG_HAS_FLAT_OUTLIERS))
                != 0
            {
                *nn = true;
            }
        }
        for e in &ents {
            if e.tier_id == PLANE_TIER_SIGN_MASK {
                let sl = v3_plane_slice(chunk, e)?;
                if sl.len() == 8 && *ss == 0 {
                    *ss = u64::from_le_bytes(sl[0..8].try_into().unwrap());
                } else if sl.len() > 8 && sm.is_none() {
                    *sm = Some(sl.to_vec());
                }
                continue;
            }
            if (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0
                && (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0
            {
                continue;
            }
            if e.tier_id == 0 || e.tier_id >= 0x80 {
                if (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0 {
                    continue;
                }
            }
            if (e.plane_flags & PLANE_FLAG_H64) != 0 {
                *nh = true;
            } else {
                *nn = true;
            }
            if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
                let sl = v3_plane_slice(chunk, e)?;
                let sh = parse_swizzled_tile_plane_header(sl)?;
                if sh.scale_fmt == TILE_SCALE_F32_AFFINE_16 {
                    *az = true;
                }
            } else if matches!(
                e.encoding,
                ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ
                    | ENC_SPLIT3_BF16
                    | ENC_PASSTHROUGH
                    | ENC_BF16_CAST
                    | ENC_F16_CAST
                    | ENC_F32_CAST
                    | ENC_LEGACY_CASCADE_V2_COMPAT
            ) {
                *ef = true;
            }
        }
        Ok(())
    };

    if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
        let chunks = parse_multi_chunk_dir(payload)?;
        for (off, len, _) in chunks {
            scan_chunk(
                &payload[off..off + len],
                &mut need_nat,
                &mut need_h64,
                &mut has_asym_zp,
                &mut has_exact_float_plane,
                &mut sign_seed,
                &mut explicit_sign_mask,
            )?;
        }
    } else if is_v3_single_chunk_payload(desc, payload) {
        scan_chunk(
            payload,
            &mut need_nat,
            &mut need_h64,
            &mut has_asym_zp,
            &mut has_exact_float_plane,
            &mut sign_seed,
            &mut explicit_sign_mask,
        )?;
    } else {
        need_nat = true;
        has_exact_float_plane = true;
    }

    Ok((
        need_nat,
        need_h64,
        has_asym_zp,
        has_exact_float_plane,
        sign_seed,
        explicit_sign_mask,
    ))
}

/// Return `true` when `planes` holds a raw passthrough byte matrix matching `desc` dimensions.
///
/// Used by: `is_v3_single_chunk_payload` and `cpu_vnni_swizzled_v3_linear_exec_with_companions`.
/// Calls: `dtype_byte_len` and `is_raw_passthrough_payload_bytes`.
#[inline]
fn is_raw_passthrough_payload(desc: &TensorRuntimeDesc, planes: &[u8]) -> bool {
    let expected_raw = dtype_byte_len(
        desc.native_dtype,
        (desc.m_rows as usize).saturating_mul(desc.k_cols as usize),
    );
    is_raw_passthrough_payload_bytes(desc, planes, expected_raw)
}

/// Return `true` when `payload` is a single-chunk `V3` plane directory rather than multi-chunk or raw bytes.
///
/// Used by: `inspect_payload_requirements`, `cpu_vnni_swizzled_v3_linear_exec_with_companions`,
/// `extract_v3_funnel_row_err_next_up`, `inspect_funnel_plane_b_kind`, and
/// `cpu_vnni_moe_grouped_linear_exec_with_isa`.
/// Calls: `is_raw_passthrough_payload` and `parse_v3_payload_directory`.
#[inline]
fn is_v3_single_chunk_payload(desc: &TensorRuntimeDesc, payload: &[u8]) -> bool {
    (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0
        && !is_raw_passthrough_payload(desc, payload)
        && parse_v3_payload_directory(payload).is_ok()
}

/// Extract an optional embedded `PLANE_TIER_BIAS` vector (`m` elements) and its dtype from a `V3` payload.
///
/// Used by: `cpu_vnni_swizzled_v3_linear_exec_with_companions` and
/// `cpu_vnni_exact_funnel_exec_with_companions`.
/// Calls: `parse_v3_payload_directory`, `v3_plane_slice`, and `dtype_byte_len`.
fn extract_embedded_v3_bias_local(payload: &[u8], m: usize) -> Option<(Vec<u8>, u8)> {
    let (_hdr, entries) = parse_v3_payload_directory(payload).ok()?;
    for e in entries {
        if e.tier_id == PLANE_TIER_BIAS {
            let sl = v3_plane_slice(payload, &e).ok()?;
            if sl.len() >= dtype_byte_len(e.elem_dtype, m) {
                return Some((sl.to_vec(), e.elem_dtype));
            }
        }
    }
    None
}

/// Apply `(eff_s2, eff_post)` tensor/post scales and optional `bias_bytes` to `DualStickyAcc`
/// accumulators and write single-step RNE `out_d` elements into `out_bytes`.
///
/// Used by: `cpu_vnni_swizzled_v3_linear_exec_with_companions` and
/// `cpu_vnni_exact_funnel_exec_with_companions`.
/// Calls: `unpack_elem_to_int`, `DualStickyAcc::to_f32_after_post_scale`, `ieee_f32_mul_bits_int`,
/// `cpu_epilogue_apply_f32`, `combine_scales_to_int_post_scale`, and
/// `DualStickyAcc::apply_post_scale_and_write`.
#[allow(clippy::too_many_arguments)]
fn write_accs_with_epilogue(
    accs: &[DualStickyAcc],
    eff_s2: f32,
    eff_post: f32,
    bias_bytes: Option<&[u8]>,
    bias_dtype: u8,
    out_d: u8,
    m: usize,
    n_tokens: usize,
    row_filter: Option<&[bool]>,
    out_bytes: &mut [u8],
) {
    let b_dt = if bias_dtype == 0 { out_d } else { bias_dtype };
    let special_scale = !eff_s2.is_finite()
        || !eff_post.is_finite()
        || eff_s2.to_bits() == 0x8000_0000
        || eff_post.to_bits() == 0x8000_0000;
    let bias_unpacked: Option<Vec<UnpackedIntElem>> =
        bias_bytes.map(|bb| (0..m).map(|r| unpack_elem_to_int(bb, r, b_dt)).collect());
    let bias_has_nonfin = bias_unpacked
        .as_ref()
        .is_some_and(|v| v.iter().any(|u| u.nonfin != 0));

    if special_scale || bias_has_nonfin {
        let unit_ps = BitLockIntPostScale {
            sig24_u32: 1 << 23,
            exp2_i16: 1,
            flags_u16: BITLOCK_POST_SCALE_FLAG_POW2,
        };
        let s2_bits = eff_s2.to_bits();
        let mut c_scaled = vec![0.0f32; n_tokens * m];
        for idx in 0..(n_tokens * m) {
            let raw_b = accs[idx].to_f32_after_post_scale(unit_ps).to_bits();
            c_scaled[idx] = f32::from_bits(ieee_f32_mul_bits_int(raw_b, s2_bits));
        }
        if row_filter.is_none() {
            cpu_epilogue_apply_f32(
                &c_scaled,
                bias_bytes,
                out_bytes,
                eff_post,
                m,
                n_tokens,
                b_dt,
                out_d,
                true,
            );
        } else {
            let mut tmp_out = vec![0u8; dtype_byte_len(out_d, n_tokens * m)];
            cpu_epilogue_apply_f32(
                &c_scaled,
                bias_bytes,
                &mut tmp_out,
                eff_post,
                m,
                n_tokens,
                b_dt,
                out_d,
                true,
            );
            let elem_b = dtype_byte_len(out_d, 1).max(1);
            for tok in 0..n_tokens {
                for r in 0..m {
                    if row_filter.map(|f| f[r]).unwrap_or(true) {
                        let o = (tok * m + r) * elem_b;
                        out_bytes[o..o + elem_b].copy_from_slice(&tmp_out[o..o + elem_b]);
                    }
                }
            }
        }
        return;
    }

    let post_sc = combine_scales_to_int_post_scale(eff_s2, eff_post, 1.0);
    for tok in 0..n_tokens {
        for r in 0..m {
            if row_filter.map(|f| !f[r]).unwrap_or(false) {
                continue;
            }
            let bu = bias_unpacked.as_ref().map(|v| v[r]);
            accs[tok * m + r].apply_post_scale_and_write(
                post_sc,
                bu,
                out_d,
                out_bytes,
                tok * m + r,
            );
        }
    }
}

/// Decide whether CPU Policy (A) input activation slicing must promote to `3`-limb `24`-bit `BFP24`
/// (`strict_or_xlo`) for `desc`, mirroring `BitLockRuntime::should_promote_bfp24` on GPU.
///
/// Mathematical exactness:
/// - `DESC_FLAG_STRICT` or `DESC_FLAG_USE_24BIT_ACT_LOW` always promotes to `BFP24`.
/// - Two-Plane `ExactFunnel` (`DESC_FLAG_HAS_SIMHASH_FUNNEL != 0` without `DESC_FLAG_USE_24BIT_ACT_LOW` or
///   `DESC_FLAG_STRICT`) keeps `2`-limb `16`-bit `BFP16` screening (even when `Plane-B` carries
///   `ENC_SPLIT3_BF16`), while asymmetric `qzeros` is still promoted via `has_asym_zp` in
///   `CpuPolicyAPrecision::select`.
/// - `W8A8` `INT8`/`UINT8` (`BITLOCK_DTYPE_I8`, `BITLOCK_DTYPE_U8`) is never auto-promoted unless
///   `DESC_FLAG_STRICT` or `DESC_FLAG_USE_24BIT_ACT_LOW` is set, preserving exact `BFP16` parity.
/// - All other exact-float planes (`has_exact_float_plane`), compressed `BF16`/`FP16`/`FP32`
///   projections (`DESC_FLAG_IS_PASSTHROUGH == 0`), and quantized floating-point / `4`-bit families
///   (`FP8` `E4M3`/`E5M2`, `NVFP4`, `NF4`, packed `INT4`/`UINT4`) promote to `BFP24`.
///
/// Used by: `cpu_vnni_swizzled_v3_linear_exec_with_companions`,
/// `cpu_vnni_exact_funnel_exec_with_companions`, and `cpu_vnni_moe_grouped_linear_exec_with_isa`.
/// Calls: None.
#[inline]
fn cpu_should_promote_bfp24(desc: &TensorRuntimeDesc, has_exact_float_plane: bool) -> bool {
    if (desc.flags & (DESC_FLAG_STRICT | DESC_FLAG_USE_24BIT_ACT_LOW)) != 0 {
        return true;
    }
    if (desc.flags & DESC_FLAG_HAS_SIMHASH_FUNNEL) != 0 {
        return false;
    }
    if matches!(desc.native_dtype, BITLOCK_DTYPE_I8 | BITLOCK_DTYPE_U8) {
        return false;
    }
    has_exact_float_plane
        || ((desc.flags & DESC_FLAG_IS_PASSTHROUGH) == 0
            && matches!(
                desc.native_dtype,
                BITLOCK_DTYPE_BF16 | BITLOCK_DTYPE_F16 | BITLOCK_DTYPE_F32
            ))
        || matches!(
            desc.native_dtype,
            BITLOCK_DTYPE_F8_E4M3
                | BITLOCK_DTYPE_F8_E5M2
                | BITLOCK_DTYPE_NVFP4
                | BITLOCK_DTYPE_NF4
                | BITLOCK_DTYPE_I4_PACKED
                | BITLOCK_DTYPE_U4_PACKED
        )
}

/// Execute a `V3` swizzled-tile (`subfmt 1..21`), non-swizzled `block64`/`block16`, multi-chunk, or
/// passthrough linear projection on CPU with optional external companions (`scale`, `qzeros`, `g_idx`,
/// `sign_mask`) using register-resident pure-integer Zen 4 `AVX-512 VNNI`/`VBMI` kernels, Policy (A)
/// barrel-shift `BFP16`/`BFP24` activation slicing, `StickyAccI64` / `StickySuperAccU128` (`FP32`-only)
/// accumulation, and single-step integer RNE output.
///
/// Used by: `cpu_vnni_swizzled_v3_linear_exec_with_isa`, `cpu_vnni_exact_funnel_exec_with_companions`,
/// `crate::runtime::linear_executor`, and `crate::runtime::moe_executor`.
/// Calls: `inspect_payload_requirements`, `cpu_should_promote_bfp24`, `CpuPolicyAPrecision::select`,
/// `PreparedCpuActSlices::build`, `CpuCaps::detect`, `parse_multi_chunk_dir`,
/// `eval_v3_single_chunk_vnni_into_accs`, `madvise_dontneed_slice`,
/// `eval_raw_passthrough_vnni_into_accs`, `extract_embedded_v3_bias_local`, and
/// `write_accs_with_epilogue`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_vnni_swizzled_v3_linear_exec_with_companions(
    desc: &TensorRuntimeDesc,
    payload: &[u8],
    comp: &CpuV3CompanionSpec<'_>,
    x_bytes: &[u8],
    bias_bytes: Option<&[u8]>,
    out_bytes: &mut [u8],
    act_dtype: u8,
    bias_dtype: u8,
    out_dtype: u8,
    n_tokens: usize,
    row_filter: Option<&[bool]>,
    force_scalar: bool,
) -> Result<(), String> {
    let m = desc.m_rows as usize;
    let k = desc.k_cols as usize;
    if n_tokens == 0 || m == 0 {
        return Ok(());
    }
    let act_d = if act_dtype == 0 {
        desc.native_dtype
    } else {
        act_dtype
    };
    let out_d = if out_dtype == 0 { act_d } else { out_dtype };
    let need_out_bytes = dtype_byte_len(out_d, n_tokens * m);
    if out_bytes.len() < need_out_bytes {
        return Err(format!(
            "out_bytes too short: {} < {}",
            out_bytes.len(),
            need_out_bytes
        ));
    }

    let (need_nat, need_h64, has_asym_zp, has_exact_float_plane, sign_seed, sign_mask_vec) =
        inspect_payload_requirements(desc, payload, comp)?;
    let eff_s2 = comp.tensor_scale_secondary_override.unwrap_or(desc.tensor_scale_secondary);
    let eff_post = comp.post_scale_f32_override.unwrap_or(desc.post_scale_f32);
    let strict_or_xlo = cpu_should_promote_bfp24(desc, has_exact_float_plane);
    let strict_multi_window = (desc.flags & DESC_FLAG_STRICT) != 0 || has_exact_float_plane;
    let unit_scale = eff_s2 == 1.0 && eff_post == 1.0 && !comp.has_external_scale();
    let prec = CpuPolicyAPrecision::select(
        desc.native_dtype,
        act_d,
        comp.prec_out_dtype_override.unwrap_or(out_d),
        strict_or_xlo,
        has_asym_zp,
        need_h64,
        unit_scale,
    );

    let tkind = if desc.transform_kind != 0 {
        desc.transform_kind
    } else {
        1
    };
    let acts = PreparedCpuActSlices::build(
        x_bytes,
        n_tokens,
        k,
        act_d,
        prec,
        strict_multi_window,
        need_nat,
        need_h64,
        tkind,
        sign_mask_vec.as_deref(),
        sign_seed,
    );

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = !force_scalar && CpuCaps::detect().has_avx512_vnni();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = {
        let _ = force_scalar;
        false
    };

    let mut accs = vec![DualStickyAcc::zero(prec.uses_u128()); n_tokens * m];

    if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
        let chunks = parse_multi_chunk_dir(payload)?;
        let mut rc = 0usize;
        for (off, len, crows) in chunks {
            if off.saturating_add(len) > payload.len() {
                return Err("multi-chunk offset out of bounds".to_string());
            }
            let sub = &payload[off..off + len];
            eval_v3_single_chunk_vnni_into_accs(
                desc,
                sub,
                crows,
                rc,
                m,
                &acts,
                comp,
                true,
                true,
                row_filter,
                use_avx512,
                &mut accs,
            )?;
            madvise_dontneed_slice(sub);
            rc += crows;
        }
    } else if is_v3_single_chunk_payload(desc, payload) {
        eval_v3_single_chunk_vnni_into_accs(
            desc,
            payload,
            m,
            0,
            m,
            &acts,
            comp,
            true,
            true,
            row_filter,
            use_avx512,
            &mut accs,
        )?;
    } else if is_raw_passthrough_payload(desc, payload)
        || (desc.flags & DESC_FLAG_IS_PASSTHROUGH) != 0
    {
        eval_raw_passthrough_vnni_into_accs(
            payload,
            desc.native_dtype,
            m,
            0,
            m,
            &acts,
            comp,
            false,
            row_filter,
            use_avx512,
            &mut accs,
        );
    } else {
        return Err(
            "unrecognized V3 payload directory in cpu_vnni_swizzled_v3_linear_exec".to_string(),
        );
    }

    let emb_bias = if bias_bytes.is_none() && (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0 {
        extract_embedded_v3_bias_local(payload, m)
    } else {
        None
    };
    let (eff_bias_bytes, eff_bias_dt) = if let Some(bb) = bias_bytes {
        (Some(bb), bias_dtype)
    } else if let Some((ref bvec, bdt)) = emb_bias {
        (Some(bvec.as_slice()), bdt)
    } else {
        (None, bias_dtype)
    };

    write_accs_with_epilogue(
        &accs,
        eff_s2,
        eff_post,
        eff_bias_bytes,
        eff_bias_dt,
        out_d,
        m,
        n_tokens,
        row_filter,
        out_bytes,
    );
    Ok(())
}

/// Execute a `V3` swizzled-tile (`subfmt 1..21`), multi-chunk, or passthrough linear projection on CPU
/// using register-resident pure-integer Zen 4 `AVX-512 VNNI`/`VBMI` kernels (or bit-identical scalar
/// integer fallback when `force_scalar == true` or `AVX-512 VNNI` is absent).
///
/// Used by: `cpu_vnni_swizzled_v3_linear_exec` and `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `cpu_vnni_swizzled_v3_linear_exec_with_companions` and `CpuV3CompanionSpec::none`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_vnni_swizzled_v3_linear_exec_with_isa(
    desc: &TensorRuntimeDesc,
    payload: &[u8],
    x_bytes: &[u8],
    bias_bytes: Option<&[u8]>,
    out_bytes: &mut [u8],
    act_dtype: u8,
    bias_dtype: u8,
    out_dtype: u8,
    n_tokens: usize,
    row_filter: Option<&[bool]>,
    force_scalar: bool,
) -> Result<(), String> {
    cpu_vnni_swizzled_v3_linear_exec_with_companions(
        desc,
        payload,
        &CpuV3CompanionSpec::none(),
        x_bytes,
        bias_bytes,
        out_bytes,
        act_dtype,
        bias_dtype,
        out_dtype,
        n_tokens,
        row_filter,
        force_scalar,
    )
}

/// Dispatch `cpu_vnni_swizzled_v3_linear_exec_with_isa` using runtime `CPUID` detection.
///
/// Used by: Public CPU VNNI execution API (`crate::backends::cpu`).
/// Calls: `cpu_vnni_swizzled_v3_linear_exec_with_isa`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cpu_vnni_swizzled_v3_linear_exec(
    desc: &TensorRuntimeDesc,
    payload: &[u8],
    x_bytes: &[u8],
    bias_bytes: Option<&[u8]>,
    out_bytes: &mut [u8],
    act_dtype: u8,
    bias_dtype: u8,
    out_dtype: u8,
    n_tokens: usize,
    row_filter: Option<&[bool]>,
) -> Result<(), String> {
    cpu_vnni_swizzled_v3_linear_exec_with_isa(
        desc,
        payload,
        x_bytes,
        bias_bytes,
        out_bytes,
        act_dtype,
        bias_dtype,
        out_dtype,
        n_tokens,
        row_filter,
        false,
    )
}

// ============================================================================
// Stage 5: Pure-Integer Zen 4 AVX-512 VNNI ExactFunnel & Grouped BitLockMoeExperts
// ============================================================================

/// Extract conservative upward-rounded per-row `ExactFunnel` residual `L2` error bounds (`row_err`)
/// from `PLANE_ID_GPU_EXEC_META` or `PLANE_TIER_ROW_ENVELOPE` across single- or multi-chunk payloads.
///
/// Used by: `cpu_vnni_exact_funnel_exec_with_companions`.
/// Calls: `parse_gpu_exec_meta_from_payload`, `read_f32_le`, `parse_v3_payload_directory`,
/// `v3_plane_slice`, `parse_multi_chunk_dir`, and `is_v3_single_chunk_payload`.
fn extract_v3_funnel_row_err_next_up(
    desc: &TensorRuntimeDesc,
    payload: &[u8],
    eff_s2: f32,
) -> Result<Option<Vec<f32>>, String> {
    let m = desc.m_rows as usize;
    let s2_abs = (eff_s2 as f64).abs();
    let extract_chunk_err =
        |chunk: &[u8], crows: usize, out: &mut Vec<f32>| -> Result<bool, String> {
            if let Some((_, mh, mslice)) = parse_gpu_exec_meta_from_payload(chunk)? {
                if (mh.meta_flags_u32
                    & crate::codec::descriptor_types::BITLOCK_EXEC_META_FLAG_HAS_ROW_ERR_NEXTUP)
                    != 0
                    && (mh.row_err_count_u32 as usize) >= crows
                {
                    let roff = mh.row_err_off_u32 as usize;
                    let scale_adj = if desc.tensor_scale_secondary != 0.0
                        && eff_s2 != desc.tensor_scale_secondary
                    {
                        Some((eff_s2 / desc.tensor_scale_secondary).abs())
                    } else {
                        None
                    };
                    for r in 0..crows {
                        let v = read_f32_le(&mslice[roff..], r);
                        if let Some(adj) = scale_adj {
                            out.push(if v == 0.0 { 0.0 } else { (v * adj).next_up() });
                        } else {
                            out.push(v);
                        }
                    }
                    return Ok(true);
                }
            }
            let (_h, ents) = parse_v3_payload_directory(chunk)?;
            if let Some(env_e) = ents.iter().find(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE) {
                let sl = v3_plane_slice(chunk, env_e)?;
                if sl.len() >= crows * 16 {
                    for r in 0..crows {
                        let off = r * 16 + 12;
                        let res_sq =
                            f32::from_bits(u32::from_le_bytes(sl[off..off + 4].try_into().unwrap()))
                                .max(0.0);
                        if res_sq == 0.0 {
                            out.push(0.0);
                        } else {
                            let l2 = (res_sq as f64).sqrt() * s2_abs;
                            out.push(((l2 as f32).max(0.0)).next_up());
                        }
                    }
                    return Ok(true);
                }
            }
            Ok(false)
        };

    if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
        let chunks = parse_multi_chunk_dir(payload)?;
        let mut out = Vec::with_capacity(m);
        for (off, len, crows) in chunks {
            if !extract_chunk_err(&payload[off..off + len], crows, &mut out)? {
                return Ok(None);
            }
        }
        return Ok(if out.len() >= m { Some(out) } else { None });
    }
    if is_v3_single_chunk_payload(desc, payload) {
        let mut out = Vec::with_capacity(m);
        if extract_chunk_err(payload, m, &mut out)? {
            return Ok(Some(out));
        }
    }
    Ok(None)
}

/// Inspect single- or multi-chunk `V3` payload headers for `PLANE_FLAG_PLANE_B` and `ENC_SPLIT3_BF16`
/// residual planes.
///
/// Used by: `cpu_vnni_exact_funnel_exec_with_companions`.
/// Calls: `parse_v3_payload_directory`, `parse_multi_chunk_dir`, and `is_v3_single_chunk_payload`.
fn inspect_funnel_plane_b_kind(
    desc: &TensorRuntimeDesc,
    payload: &[u8],
) -> Result<(bool, bool), String> {
    let mut has_plane_b = false;
    let mut has_split3_b = false;
    let check_chunk = |chunk: &[u8], pb: &mut bool, sb: &mut bool| -> Result<(), String> {
        let (_, ents) = parse_v3_payload_directory(chunk)?;
        for e in ents {
            if (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 {
                *pb = true;
                if e.encoding == ENC_SPLIT3_BF16 {
                    *sb = true;
                }
            }
        }
        Ok(())
    };
    if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
        for (off, len, _) in parse_multi_chunk_dir(payload)? {
            check_chunk(&payload[off..off + len], &mut has_plane_b, &mut has_split3_b)?;
        }
    } else if is_v3_single_chunk_payload(desc, payload) {
        check_chunk(payload, &mut has_plane_b, &mut has_split3_b)?;
    }
    Ok((has_plane_b, has_split3_b))
}

/// Execute two-plane `ExactFunnel` vocabulary evaluation with optional external companions (`Pass 1`
/// `Plane-A` screening via pure-integer Zen 4 `AVX-512 VNNI`, `Pass 2` conservative Cauchy-Schwarz
/// survivor filtering using `next_up` `row_err[row]`, and `Pass 3` exact `Plane-B` evaluation strictly
/// on surviving rows), returning `Ok(total_survivors)` with `0` greedy argmax divergence.
///
/// Used by: `cpu_vnni_exact_funnel_exec_with_isa` and `crate::runtime::funnel_executor`.
/// Calls: `inspect_funnel_plane_b_kind`, `extract_v3_funnel_row_err_next_up`,
/// `cpu_vnni_swizzled_v3_linear_exec_with_companions`, `inspect_payload_requirements`,
/// `cpu_should_promote_bfp24`, `CpuPolicyAPrecision::select`, `PreparedCpuActSlices::build`,
/// `parse_multi_chunk_dir`, `eval_v3_single_chunk_vnni_into_accs`, `decode_float_elem_f64`,
/// `cpu_exact_funnel_filter_f32`, `madvise_dontneed_slice`, and `write_accs_with_epilogue`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_vnni_exact_funnel_exec_with_companions(
    desc: &TensorRuntimeDesc,
    payload: &[u8],
    comp: &CpuV3CompanionSpec<'_>,
    x_bytes: &[u8],
    bias_bytes: Option<&[u8]>,
    out_bytes: &mut [u8],
    act_dtype: u8,
    bias_dtype: u8,
    out_dtype: u8,
    n_tokens: usize,
    explicit_row_err_f32: Option<&[f32]>,
    force_scalar: bool,
) -> Result<usize, String> {
    let m = desc.m_rows as usize;
    let k = desc.k_cols as usize;
    if n_tokens == 0 || m == 0 {
        return Ok(0);
    }
    let act_d = if act_dtype == 0 {
        desc.native_dtype
    } else {
        act_dtype
    };
    let out_d = if out_dtype == 0 { act_d } else { out_dtype };
    let need_out_bytes = dtype_byte_len(out_d, n_tokens * m);
    if out_bytes.len() < need_out_bytes {
        return Err(format!(
            "out_bytes too short: {} < {}",
            out_bytes.len(),
            need_out_bytes
        ));
    }

    let eff_s2 = comp.tensor_scale_secondary_override.unwrap_or(desc.tensor_scale_secondary);
    let eff_post = comp.post_scale_f32_override.unwrap_or(desc.post_scale_f32);
    let (has_plane_b, _any_split3_b) = inspect_funnel_plane_b_kind(desc, payload)?;

    let row_err_owned = if explicit_row_err_f32.is_none() && has_plane_b {
        extract_v3_funnel_row_err_next_up(desc, payload, eff_s2)?
    } else {
        None
    };
    let row_err_opt = explicit_row_err_f32.or(row_err_owned.as_deref());

    if !has_plane_b {
        cpu_vnni_swizzled_v3_linear_exec_with_companions(
            desc,
            payload,
            comp,
            x_bytes,
            bias_bytes,
            out_bytes,
            act_d,
            bias_dtype,
            out_d,
            n_tokens,
            None,
            force_scalar,
        )?;
        return Ok(m * n_tokens);
    }

    let all_zero_err = row_err_opt
        .map(|re| re.iter().all(|&v| v == 0.0))
        .unwrap_or(true);

    let (need_nat, need_h64, has_asym_zp, has_exact_float_plane, sign_seed, sign_mask_vec) =
        inspect_payload_requirements(desc, payload, comp)?;
    let strict_or_xlo = cpu_should_promote_bfp24(desc, has_exact_float_plane);
    let strict_multi_window = (desc.flags & DESC_FLAG_STRICT) != 0 || has_exact_float_plane;
    let unit_scale = eff_s2 == 1.0 && eff_post == 1.0 && !comp.has_external_scale();
    let prec = CpuPolicyAPrecision::select(
        desc.native_dtype,
        act_d,
        comp.prec_out_dtype_override.unwrap_or(out_d),
        strict_or_xlo,
        has_asym_zp,
        need_h64,
        unit_scale,
    );
    let tkind = if desc.transform_kind != 0 {
        desc.transform_kind
    } else {
        1
    };
    let acts = PreparedCpuActSlices::build(
        x_bytes,
        n_tokens,
        k,
        act_d,
        prec,
        strict_multi_window,
        need_nat,
        need_h64,
        tkind,
        sign_mask_vec.as_deref(),
        sign_seed,
    );

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = !force_scalar && CpuCaps::detect().has_avx512_vnni();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = {
        let _ = force_scalar;
        false
    };

    // Pass 1: Evaluate `Plane-A` ONLY (`include_plane_a = true, include_plane_b = false`).
    let mut accs = vec![DualStickyAcc::zero(prec.uses_u128()); n_tokens * m];
    let chunks_opt = if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0 {
        Some(parse_multi_chunk_dir(payload)?)
    } else {
        None
    };

    if let Some(ref chunks) = chunks_opt {
        let mut rc = 0usize;
        for &(off, len, crows) in chunks {
            if off.saturating_add(len) > payload.len() {
                return Err("multi-chunk offset out of bounds".to_string());
            }
            eval_v3_single_chunk_vnni_into_accs(
                desc,
                &payload[off..off + len],
                crows,
                rc,
                m,
                &acts,
                comp,
                true,
                false,
                None,
                use_avx512,
                &mut accs,
            )?;
            rc += crows;
        }
    } else {
        eval_v3_single_chunk_vnni_into_accs(
            desc,
            payload,
            m,
            0,
            m,
            &acts,
            comp,
            true,
            false,
            None,
            use_avx512,
            &mut accs,
        )?;
    }

    let emb_bias = if bias_bytes.is_none() && chunks_opt.is_none() {
        extract_embedded_v3_bias_local(payload, m)
    } else {
        None
    };
    let (eff_bias_bytes, eff_bias_dt) = if let Some(bb) = bias_bytes {
        (Some(bb), bias_dtype)
    } else if let Some((ref bvec, bdt)) = emb_bias {
        (Some(bvec.as_slice()), bdt)
    } else {
        (None, bias_dtype)
    };

    // When `row_err == 0` everywhere, `Plane-B` is provably skipped (`0` survivors)!
    if all_zero_err {
        write_accs_with_epilogue(
            &accs,
            eff_s2,
            eff_post,
            eff_bias_bytes,
            eff_bias_dt,
            out_d,
            m,
            n_tokens,
            None,
            out_bytes,
        );
        return Ok(0);
    }

    let row_err = row_err_opt.unwrap();
    let s2_only_ps = combine_scales_to_int_post_scale(eff_s2, 1.0, 1.0);
    let mut scores_a = vec![0.0f32; n_tokens * m];
    for idx in 0..(n_tokens * m) {
        scores_a[idx] = accs[idx].to_f32_after_post_scale(s2_only_ps);
    }

    // Pass 2: Conservative upward-rounded `||x||_2` + Cauchy-Schwarz survivor filter.
    let mut x_l2_norms = vec![0.0f32; n_tokens];
    for tok in 0..n_tokens {
        let mut sum_sq = 0.0f64;
        for kk in 0..k {
            let xv = decode_float_elem_f64(x_bytes, tok * k + kk, act_d);
            sum_sq += xv * xv;
        }
        let n32 = (sum_sq.sqrt() as f32).max(0.0);
        x_l2_norms[tok] = if n32 == 0.0 { 0.0 } else { n32.next_up() };
    }
    let (surv_cols, total_surv) =
        cpu_exact_funnel_filter_f32(&scores_a, row_err, &x_l2_norms, m, n_tokens);

    // Pass 3: Evaluate `Plane-B` strictly on surviving rows (`Plane-A | Plane-B` spliced on `ENC_SPLIT3_BF16`,
    // or additive `Plane-B` residual on swizzled `subfmt 7` / `ENC_BLOCK_CSR_PATCH`).
    for tok in 0..n_tokens {
        if surv_cols[tok].is_empty() {
            continue;
        }
        let mut mask = vec![false; m];
        for &r in &surv_cols[tok] {
            if (r as usize) < m {
                mask[r as usize] = true;
            }
        }
        let single_tok_acts = PreparedCpuActSlices {
            n_tokens: 1,
            k_cols: k,
            tiles_k: acts.tiles_k,
            prec: acts.prec,
            strict_multi_window: acts.strict_multi_window,
            transform_kind: acts.transform_kind,
            sign_seed_u64: acts.sign_seed_u64,
            sign_mask_owned: acts.sign_mask_owned.clone(),
            tok_has_nonfin: vec![acts.tok_has_nonfin[tok]],
            raw_elems_nat: acts.raw_elems_nat[tok * k..(tok + 1) * k].to_vec(),
            nat_blocks: if acts.nat_blocks.is_empty() {
                Vec::new()
            } else {
                acts.nat_blocks[tok * acts.tiles_k..(tok + 1) * acts.tiles_k].to_vec()
            },
            h64_blocks: acts
                .h64_blocks
                .as_ref()
                .map(|hb| hb[tok * acts.tiles_k..(tok + 1) * acts.tiles_k].to_vec()),
        };

        if let Some(ref chunks) = chunks_opt {
            let mut rc = 0usize;
            for &(off, len, crows) in chunks {
                let any_in_chunk = (rc..(rc + crows).min(m)).any(|gr| mask[gr]);
                if any_in_chunk {
                    let sub = &payload[off..off + len];
                    let (_, ents) = parse_v3_payload_directory(sub)?;
                    let chunk_split3 = ents.iter().any(|e| {
                        (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 && e.encoding == ENC_SPLIT3_BF16
                    });
                    if chunk_split3 {
                        for gr in rc..(rc + crows).min(m) {
                            if mask[gr] {
                                accs[tok * m + gr] = DualStickyAcc::zero(prec.uses_u128());
                            }
                        }
                    }
                    eval_v3_single_chunk_vnni_into_accs(
                        desc,
                        sub,
                        crows,
                        rc,
                        m,
                        &single_tok_acts,
                        comp,
                        chunk_split3,
                        true,
                        Some(&mask),
                        use_avx512,
                        &mut accs[tok * m..(tok + 1) * m],
                    )?;
                }
                rc += crows;
            }
        } else {
            let (_, ents) = parse_v3_payload_directory(payload)?;
            let chunk_split3 = ents.iter().any(|e| {
                (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 && e.encoding == ENC_SPLIT3_BF16
            });
            if chunk_split3 {
                for &r in &surv_cols[tok] {
                    let gr = r as usize;
                    if gr < m {
                        accs[tok * m + gr] = DualStickyAcc::zero(prec.uses_u128());
                    }
                }
            }
            eval_v3_single_chunk_vnni_into_accs(
                desc,
                payload,
                m,
                0,
                m,
                &single_tok_acts,
                comp,
                chunk_split3,
                true,
                Some(&mask),
                use_avx512,
                &mut accs[tok * m..(tok + 1) * m],
            )?;
        }
    }

    if let Some(ref chunks) = chunks_opt {
        for &(off, len, _) in chunks {
            madvise_dontneed_slice(&payload[off..off + len]);
        }
    }

    write_accs_with_epilogue(
        &accs,
        eff_s2,
        eff_post,
        eff_bias_bytes,
        eff_bias_dt,
        out_d,
        m,
        n_tokens,
        None,
        out_bytes,
    );
    Ok(total_surv)
}

/// Execute two-plane `ExactFunnel` vocabulary evaluation (`Pass 1` `Plane-A` screening via pure-integer
/// Zen 4 `AVX-512 VNNI`, `Pass 2` conservative Cauchy-Schwarz survivor filtering using offline
/// `next_up` `row_err[row]`, and `Pass 3` exact `Plane-B` residual accumulation strictly on surviving
/// rows), returning `Ok(total_survivors)` with `0` greedy argmax divergence.
///
/// Used by: `cpu_vnni_exact_funnel_exec` and `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `cpu_vnni_exact_funnel_exec_with_companions` and `CpuV3CompanionSpec::none`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_vnni_exact_funnel_exec_with_isa(
    desc: &TensorRuntimeDesc,
    payload: &[u8],
    x_bytes: &[u8],
    bias_bytes: Option<&[u8]>,
    out_bytes: &mut [u8],
    act_dtype: u8,
    bias_dtype: u8,
    out_dtype: u8,
    n_tokens: usize,
    explicit_row_err_f32: Option<&[f32]>,
    force_scalar: bool,
) -> Result<usize, String> {
    cpu_vnni_exact_funnel_exec_with_companions(
        desc,
        payload,
        &CpuV3CompanionSpec::none(),
        x_bytes,
        bias_bytes,
        out_bytes,
        act_dtype,
        bias_dtype,
        out_dtype,
        n_tokens,
        explicit_row_err_f32,
        force_scalar,
    )
}

/// Dispatch `cpu_vnni_exact_funnel_exec_with_isa` using runtime `CPUID` detection.
///
/// Used by: Public CPU VNNI execution API (`crate::backends::cpu`).
/// Calls: `cpu_vnni_exact_funnel_exec_with_isa`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cpu_vnni_exact_funnel_exec(
    desc: &TensorRuntimeDesc,
    payload: &[u8],
    x_bytes: &[u8],
    bias_bytes: Option<&[u8]>,
    out_bytes: &mut [u8],
    act_dtype: u8,
    bias_dtype: u8,
    out_dtype: u8,
    n_tokens: usize,
    explicit_row_err_f32: Option<&[f32]>,
) -> Result<usize, String> {
    cpu_vnni_exact_funnel_exec_with_isa(
        desc,
        payload,
        x_bytes,
        bias_bytes,
        out_bytes,
        act_dtype,
        bias_dtype,
        out_dtype,
        n_tokens,
        explicit_row_err_f32,
        false,
    )
}

/// Execute a grouped `BitLockMoeExperts` routed projection (`Y[tok] = sum_{slot=0..top_k-1} ew[tok, slot] * W_{eid}[X[tok]]`)
/// using `1` shared pure-integer Policy (A) activation slice across all routed experts, deterministic
/// ascending `expert_id` bucketing (`BTreeMap`), register-resident Zen 4 `AVX-512 VNNI`/`VBMI` `subfmt 1..21`
/// evaluation strictly over active expert slices `[eid * m_rows .. (eid + 1) * m_rows)`, integer `(sig24, exp2)`
/// routing-weight scaling, and single-step RNE output (`0x0000` zero-filled on zero/unrouted outputs).
///
/// Used by: `cpu_vnni_moe_grouped_linear_exec`, `cpu_vnni_moe_experts_swiglu_exec_with_isa`, and
/// `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `inspect_payload_requirements`, `cpu_should_promote_bfp24`, `CpuPolicyAPrecision::select`,
/// `PreparedCpuActSlices::build`, `eval_raw_passthrough_vnni_into_accs`, `parse_multi_chunk_dir`,
/// `eval_v3_single_chunk_vnni_into_accs`, `combine_scales_to_int_post_scale`,
/// `DualStickyAcc::merge_other`, and `DualStickyAcc::apply_post_scale_and_write`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_vnni_moe_grouped_linear_exec_with_isa(
    desc: &TensorRuntimeDesc,
    payload: &[u8],
    x_bytes: &[u8],
    expert_ids_i32: &[i32],
    expert_weights_f32: Option<&[f32]>,
    out_bytes: &mut [u8],
    act_dtype: u8,
    out_dtype: u8,
    n_tokens: usize,
    top_k: usize,
    force_scalar: bool,
) -> Result<(), String> {
    let m = desc.m_rows as usize;
    let k = desc.k_cols as usize;
    let n_experts = desc.num_experts.max(1) as usize;
    if m == 0 || k == 0 || top_k == 0 {
        return Err("invalid MoE shape parameters".to_string());
    }
    if n_tokens == 0 {
        return Ok(());
    }
    if expert_ids_i32.len() < n_tokens * top_k {
        return Err("expert_ids_i32 shorter than n_tokens * top_k".to_string());
    }
    if let Some(ew) = expert_weights_f32 {
        if ew.len() < n_tokens * top_k {
            return Err("expert_weights_f32 shorter than n_tokens * top_k".to_string());
        }
    }

    let act_d = if act_dtype == 0 {
        desc.native_dtype
    } else {
        act_dtype
    };
    let out_d = if out_dtype == 0 { act_d } else { out_dtype };
    let need_out = dtype_byte_len(out_d, n_tokens * m);
    if out_bytes.len() < need_out {
        return Err("MoE out_bytes buffer too small".to_string());
    }
    out_bytes[..need_out].fill(0);

    // Bucket `(tok, ew)` routes deterministically by ascending `expert_id` (`BTreeMap`).
    let mut by_expert: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
    for tok in 0..n_tokens {
        for slot in 0..top_k {
            let eid = expert_ids_i32[tok * top_k + slot];
            if eid < 0 || (eid as usize) >= n_experts {
                return Err(format!(
                    "MoE expert_id {} out of range [0, {})",
                    eid, n_experts
                ));
            }
            let ew = expert_weights_f32
                .map(|w| w[tok * top_k + slot])
                .unwrap_or(1.0);
            if ew != 0.0 {
                by_expert.entry(eid as usize).or_default().push((tok, ew));
            }
        }
    }

    let total_rows = n_experts * m;
    let mut full_desc = *desc;
    full_desc.m_rows = total_rows as u32;
    full_desc.num_experts = 1;

    let empty_comp = CpuV3CompanionSpec::none();
    let (need_nat, need_h64, has_asym_zp, has_exact_float_plane, sign_seed, sign_mask_vec) =
        inspect_payload_requirements(&full_desc, payload, &empty_comp)?;
    let strict_or_xlo = cpu_should_promote_bfp24(&full_desc, has_exact_float_plane);
    let strict_multi_window = (desc.flags & DESC_FLAG_STRICT) != 0 || has_exact_float_plane;
    let prec = CpuPolicyAPrecision::select(
        desc.native_dtype,
        act_d,
        out_d,
        strict_or_xlo,
        has_asym_zp,
        need_h64,
        desc.tensor_scale_secondary == 1.0 && desc.post_scale_f32 == 1.0 && expert_weights_f32.is_none(),
    );
    let tkind = if desc.transform_kind != 0 {
        desc.transform_kind
    } else {
        1
    };

    // Slice ALL `n_tokens` activations ONCE and share across every active expert!
    let shared_acts = PreparedCpuActSlices::build(
        x_bytes,
        n_tokens,
        k,
        act_d,
        prec,
        strict_multi_window,
        need_nat,
        need_h64,
        tkind,
        sign_mask_vec.as_deref(),
        sign_seed,
    );

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = !force_scalar && CpuCaps::detect().has_avx512_vnni();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = {
        let _ = force_scalar;
        false
    };

    let is_v3_single = is_v3_single_chunk_payload(desc, payload);
    let is_v3_multi = (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) != 0;

    let mut token_accs = vec![DualStickyAcc::zero(prec.uses_u128()); n_tokens * m];

    for (eid, routes) in by_expert {
        let n_e = routes.len();
        let mut e_raw_nat = Vec::with_capacity(n_e * k);
        let mut e_tok_nonfin = Vec::with_capacity(n_e);
        let mut e_nat_blocks = Vec::new();
        if need_nat {
            e_nat_blocks.reserve(n_e * shared_acts.tiles_k);
        }
        let mut e_h64_blocks = shared_acts
            .h64_blocks
            .as_ref()
            .map(|_| Vec::with_capacity(n_e * shared_acts.tiles_k));

        for &(tok, _ew) in &routes {
            e_tok_nonfin.push(shared_acts.tok_has_nonfin[tok]);
            e_raw_nat.extend_from_slice(&shared_acts.raw_elems_nat[tok * k..(tok + 1) * k]);
            if need_nat {
                e_nat_blocks.extend_from_slice(
                    &shared_acts.nat_blocks
                        [tok * shared_acts.tiles_k..(tok + 1) * shared_acts.tiles_k],
                );
            }
            if let (Some(ref mut dst), Some(ref src)) = (&mut e_h64_blocks, &shared_acts.h64_blocks)
            {
                dst.extend_from_slice(
                    &src[tok * shared_acts.tiles_k..(tok + 1) * shared_acts.tiles_k],
                );
            }
        }
        let expert_acts = PreparedCpuActSlices {
            n_tokens: n_e,
            k_cols: k,
            tiles_k: shared_acts.tiles_k,
            prec: shared_acts.prec,
            strict_multi_window: shared_acts.strict_multi_window,
            transform_kind: shared_acts.transform_kind,
            sign_seed_u64: shared_acts.sign_seed_u64,
            sign_mask_owned: shared_acts.sign_mask_owned.clone(),
            tok_has_nonfin: e_tok_nonfin,
            raw_elems_nat: e_raw_nat,
            nat_blocks: e_nat_blocks,
            h64_blocks: e_h64_blocks,
        };

        if !is_v3_single && !is_v3_multi {
            let per_e_bytes = dtype_byte_len(desc.native_dtype, m * k);
            let e_slice = &payload[eid * per_e_bytes..(eid + 1) * per_e_bytes];
            let mut e_accs = vec![DualStickyAcc::zero(prec.uses_u128()); n_e * m];
            eval_raw_passthrough_vnni_into_accs(
                e_slice,
                desc.native_dtype,
                m,
                0,
                m,
                &expert_acts,
                &empty_comp,
                false,
                None,
                use_avx512,
                &mut e_accs,
            );
            for (r_i, &(tok, ew)) in routes.iter().enumerate() {
                let combined_ps = combine_scales_to_int_post_scale(
                    desc.tensor_scale_secondary,
                    desc.post_scale_f32 * ew,
                    1.0,
                );
                for rm in 0..m {
                    let scaled = match e_accs[r_i * m + rm] {
                        DualStickyAcc::I64(a) => DualStickyAcc::I64(a.apply_post_scale(combined_ps)),
                        DualStickyAcc::U128(a) => {
                            DualStickyAcc::U128(a.apply_post_scale_u128(combined_ps))
                        }
                    };
                    token_accs[tok * m + rm].merge_other(scaled);
                }
            }
        } else {
            let mut row_mask = vec![false; total_rows];
            row_mask[eid * m..(eid + 1) * m].fill(true);
            let mut full_accs = vec![DualStickyAcc::zero(prec.uses_u128()); n_e * total_rows];
            if is_v3_multi {
                let chunks = parse_multi_chunk_dir(payload)?;
                let mut rc = 0usize;
                for (off, len, crows) in chunks {
                    if rc < (eid + 1) * m && rc + crows > eid * m {
                        eval_v3_single_chunk_vnni_into_accs(
                            &full_desc,
                            &payload[off..off + len],
                            crows,
                            rc,
                            total_rows,
                            &expert_acts,
                            &empty_comp,
                            true,
                            true,
                            Some(&row_mask),
                            use_avx512,
                            &mut full_accs,
                        )?;
                    }
                    rc += crows;
                }
            } else {
                eval_v3_single_chunk_vnni_into_accs(
                    &full_desc,
                    payload,
                    total_rows,
                    0,
                    total_rows,
                    &expert_acts,
                    &empty_comp,
                    true,
                    true,
                    Some(&row_mask),
                    use_avx512,
                    &mut full_accs,
                )?;
            }
            for (r_i, &(tok, ew)) in routes.iter().enumerate() {
                let combined_ps = combine_scales_to_int_post_scale(
                    desc.tensor_scale_secondary,
                    desc.post_scale_f32 * ew,
                    1.0,
                );
                for rm in 0..m {
                    let src = full_accs[r_i * total_rows + eid * m + rm];
                    let scaled = match src {
                        DualStickyAcc::I64(a) => DualStickyAcc::I64(a.apply_post_scale(combined_ps)),
                        DualStickyAcc::U128(a) => {
                            DualStickyAcc::U128(a.apply_post_scale_u128(combined_ps))
                        }
                    };
                    token_accs[tok * m + rm].merge_other(scaled);
                }
            }
        }
    }

    let unit_ps = BitLockIntPostScale {
        sig24_u32: 1 << 23,
        exp2_i16: 1,
        flags_u16: BITLOCK_POST_SCALE_FLAG_POW2,
    };
    for idx in 0..(n_tokens * m) {
        token_accs[idx].apply_post_scale_and_write(unit_ps, None, out_d, out_bytes, idx);
    }
    Ok(())
}

/// Dispatch `cpu_vnni_moe_grouped_linear_exec_with_isa` using runtime `CPUID` detection.
///
/// Used by: `crate::runtime::moe_executor` and `engine/tests/cdna_wave64_semantic_audit.rs`.
/// Calls: `cpu_vnni_moe_grouped_linear_exec_with_isa`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cpu_vnni_moe_grouped_linear_exec(
    desc: &TensorRuntimeDesc,
    payload: &[u8],
    x_bytes: &[u8],
    expert_ids_i32: &[i32],
    expert_weights_f32: Option<&[f32]>,
    out_bytes: &mut [u8],
    act_dtype: u8,
    out_dtype: u8,
    n_tokens: usize,
    top_k: usize,
) -> Result<(), String> {
    cpu_vnni_moe_grouped_linear_exec_with_isa(
        desc,
        payload,
        x_bytes,
        expert_ids_i32,
        expert_weights_f32,
        out_bytes,
        act_dtype,
        out_dtype,
        n_tokens,
        top_k,
        false,
    )
}

/// Execute a full `BitLockMoeExperts` routed `SwiGLU` feed-forward block (`gate + up -> silu(gate) * up -> down -> weighted combine`)
/// across `n_tokens` tokens and `top_k` routed experts per token using pure-integer Zen 4 `AVX-512 VNNI`/`VBMI`
/// swizzled-tile (`subfmt 1..21`) execution, shared integer activation slicing across `gate` and `up`,
/// deterministic ascending `expert_id` bucketing, and single-step RNE output combine.
///
/// Used by: `cpu_vnni_moe_experts_swiglu_exec` and `engine/tests/runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `cpu_vnni_moe_grouped_linear_exec_with_isa`, `read_f32_le`, `StickyAccI64::from_f32_bits`,
/// `StickyAccI64::write_to_dtype_bytes`, `decompose_f32_to_int_post_scale`,
/// `DualStickyAcc::merge_other`, and `DualStickyAcc::apply_post_scale_and_write`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_vnni_moe_experts_swiglu_exec_with_isa(
    gate_desc: &TensorRuntimeDesc,
    gate_payload: &[u8],
    up_desc: &TensorRuntimeDesc,
    up_payload: &[u8],
    down_desc: &TensorRuntimeDesc,
    down_payload: &[u8],
    x_bytes: &[u8],
    expert_ids_i32: &[i32],
    expert_weights_f32: Option<&[f32]>,
    out_bytes: &mut [u8],
    act_dtype: u8,
    out_dtype: u8,
    n_tokens: usize,
    top_k: usize,
    force_scalar: bool,
) -> Result<(), String> {
    let inter_dim = gate_desc.m_rows as usize;
    let hidden_dim = gate_desc.k_cols as usize;
    let n_experts = gate_desc.num_experts.max(1) as usize;
    if up_desc.m_rows as usize != inter_dim
        || up_desc.k_cols as usize != hidden_dim
        || down_desc.m_rows as usize != hidden_dim
        || down_desc.k_cols as usize != inter_dim
    {
        return Err("mismatched gate/up/down dimensions in cpu_vnni_moe_experts_swiglu_exec".to_string());
    }
    if n_tokens == 0 {
        return Ok(());
    }
    let act_d = if act_dtype == 0 {
        gate_desc.native_dtype
    } else {
        act_dtype
    };
    let out_d = if out_dtype == 0 { act_d } else { out_dtype };
    let need_out = dtype_byte_len(out_d, n_tokens * hidden_dim);
    if out_bytes.len() < need_out {
        return Err("out_bytes too small in cpu_vnni_moe_experts_swiglu_exec".to_string());
    }
    out_bytes[..need_out].fill(0);

    let mut by_expert: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
    for tok in 0..n_tokens {
        for slot in 0..top_k {
            let eid = expert_ids_i32[tok * top_k + slot];
            if eid < 0 || (eid as usize) >= n_experts {
                return Err(format!(
                    "MoE expert_id {} out of range [0, {})",
                    eid, n_experts
                ));
            }
            let ew = expert_weights_f32
                .map(|w| w[tok * top_k + slot])
                .unwrap_or(1.0);
            if ew != 0.0 {
                by_expert.entry(eid as usize).or_default().push((tok, ew));
            }
        }
    }

    let mut single_gate_desc = *gate_desc;
    single_gate_desc.num_experts = 1;
    let mut single_up_desc = *up_desc;
    single_up_desc.num_experts = 1;
    let mut single_down_desc = *down_desc;
    single_down_desc.num_experts = 1;

    let use_u128 = out_d == BITLOCK_DTYPE_F32
        || act_d == BITLOCK_DTYPE_F32
        || down_desc.native_dtype == BITLOCK_DTYPE_F32;
    let mut combine_accs = vec![DualStickyAcc::zero(use_u128); n_tokens * hidden_dim];

    // Evaluate each active expert in ascending `expert_id` order (`gate + up` sharing `x_e`, fused `SwiGLU`, `down`):
    for (eid, routes) in by_expert {
        let n_e = routes.len();
        let x_elem_bytes = dtype_byte_len(act_d, hidden_dim);
        let mut x_e = Vec::with_capacity(n_e * x_elem_bytes);
        for &(tok, _ew) in &routes {
            x_e.extend_from_slice(&x_bytes[tok * x_elem_bytes..(tok + 1) * x_elem_bytes]);
        }

        let eids_single: Vec<i32> = vec![eid as i32; n_e];
        let mut gate_inter = vec![0u8; n_e * inter_dim * 4];
        let mut up_inter = vec![0u8; n_e * inter_dim * 4];
        cpu_vnni_moe_grouped_linear_exec_with_isa(
            gate_desc,
            gate_payload,
            &x_e,
            &eids_single,
            None,
            &mut gate_inter,
            act_d,
            BITLOCK_DTYPE_F32,
            n_e,
            1,
            force_scalar,
        )?;
        cpu_vnni_moe_grouped_linear_exec_with_isa(
            up_desc,
            up_payload,
            &x_e,
            &eids_single,
            None,
            &mut up_inter,
            act_d,
            BITLOCK_DTYPE_F32,
            n_e,
            1,
            force_scalar,
        )?;

        // Fused `SwiGLU` (`silu(g) * u`), cast to `act_d` matching intermediate expert input precision:
        let inter_bytes_len = dtype_byte_len(act_d, n_e * inter_dim);
        let mut swiglu_bytes = vec![0u8; inter_bytes_len];
        for i in 0..(n_e * inter_dim) {
            let g = read_f32_le(&gate_inter, i);
            let u = read_f32_le(&up_inter, i);
            let silu = g / (1.0f32 + (-g).exp());
            let prod = silu * u;
            let s_acc = StickyAccI64::from_f32_bits(prod.to_bits());
            s_acc.write_to_dtype_bytes(act_d, &mut swiglu_bytes, i);
        }

        let mut down_f32_bytes = vec![0u8; n_e * hidden_dim * 4];
        cpu_vnni_moe_grouped_linear_exec_with_isa(
            down_desc,
            down_payload,
            &swiglu_bytes,
            &eids_single,
            None,
            &mut down_f32_bytes,
            act_d,
            BITLOCK_DTYPE_F32,
            n_e,
            1,
            force_scalar,
        )?;
        let _ = (single_gate_desc, single_up_desc, single_down_desc);

        for (r_i, &(tok, ew)) in routes.iter().enumerate() {
            let ew_ps = decompose_f32_to_int_post_scale(ew);
            for hd in 0..hidden_dim {
                let dbits = read_f32_le(&down_f32_bytes, r_i * hidden_dim + hd).to_bits();
                let d_acc = StickyAccI64::from_f32_bits(dbits);
                if d_acc.acc != 0 {
                    let weighted = if use_u128 {
                        DualStickyAcc::U128(
                            StickySuperAccU128::from_i64(d_acc.acc, d_acc.exp2)
                                .apply_post_scale_u128(ew_ps),
                        )
                    } else {
                        DualStickyAcc::I64(d_acc.apply_post_scale(ew_ps))
                    };
                    combine_accs[tok * hidden_dim + hd].merge_other(weighted);
                }
            }
        }
    }

    let unit_ps = BitLockIntPostScale {
        sig24_u32: 1 << 23,
        exp2_i16: 1,
        flags_u16: BITLOCK_POST_SCALE_FLAG_POW2,
    };
    for idx in 0..(n_tokens * hidden_dim) {
        combine_accs[idx].apply_post_scale_and_write(unit_ps, None, out_d, out_bytes, idx);
    }
    let _ = decode_float_elem_f32;
    Ok(())
}

/// Dispatch `cpu_vnni_moe_experts_swiglu_exec_with_isa` using runtime `CPUID` detection.
///
/// Used by: `crate::runtime::moe_executor` and `engine/tests/cdna_wave64_semantic_audit.rs`.
/// Calls: `cpu_vnni_moe_experts_swiglu_exec_with_isa`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn cpu_vnni_moe_experts_swiglu_exec(
    gate_desc: &TensorRuntimeDesc,
    gate_payload: &[u8],
    up_desc: &TensorRuntimeDesc,
    up_payload: &[u8],
    down_desc: &TensorRuntimeDesc,
    down_payload: &[u8],
    x_bytes: &[u8],
    expert_ids_i32: &[i32],
    expert_weights_f32: Option<&[f32]>,
    out_bytes: &mut [u8],
    act_dtype: u8,
    out_dtype: u8,
    n_tokens: usize,
    top_k: usize,
) -> Result<(), String> {
    cpu_vnni_moe_experts_swiglu_exec_with_isa(
        gate_desc,
        gate_payload,
        up_desc,
        up_payload,
        down_desc,
        down_payload,
        x_bytes,
        expert_ids_i32,
        expert_weights_f32,
        out_bytes,
        act_dtype,
        out_dtype,
        n_tokens,
        top_k,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_funnel_filter_prunes_strictly_dominated_rows() {
        let scores = vec![10.0f32, 9.5, 2.0, -5.0];
        let row_err = vec![0.2f32, 0.4, 1.0, 0.5];
        let x_norms = vec![1.0f32];
        let (surv, total) = cpu_exact_funnel_filter_f32(&scores, &row_err, &x_norms, 4, 1);
        assert_eq!(total, 2);
        assert_eq!(surv[0], vec![0, 1]);
    }
}
