// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Orthogonal preconditioning transforms: 64-point Walsh-Hadamard (`H_64`) and 16-point Kronecker (`K_16`).
//!
//! Provides deterministic sibling-shared Rademacher `+-1` diagonal sign generation, zero-overflow
//! 32-bit and 64-bit integer Sylvester Fast Walsh-Hadamard (`FWHT_64`) butterflies, multi-window
//! 18-octave integer barrel-shift forward `H_64` rotation across all integer, micro-float, and IEEE
//! floating-point data types, involutive orthonormal `H_64` inverse reconstruction, and the 16-point
//! circulant Kronecker transform `K_16 = (1/4) * (C_4 x C_4)` (`C_4 = circ(1, 1, 1, -1)`).
//!
//! Used by: `crate::codec::{swizzled_matrix_tiles, cascade_selector}`, `crate::tops_cascade`,
//! `crate::packaging`, `crate::backends::cpu`, `crate::runtime`, and `engine/tests/`.
//! Calls: `crate::common::prng::derive_sibling_sign_seed_u64`, `crate::codec::descriptor_types`,
//! and `crate::codec::dyadic_bijections::sign_extend_i4`.

use crate::codec::descriptor_types::{DtypeCode, FloatFormat, TensorRole};
use crate::codec::dyadic_bijections::sign_extend_i4;

/// Derive a deterministic non-zero 64-bit Rademacher diagonal sign seed from `(tensor_name, role, k_cols)`
/// shared identically across sibling Transformer projections (`{q,k,v}_proj` and `{gate,up}_proj` / `{w1,w3}`).
///
/// Mathematical exactness: Sharing one deterministic diagonal `D` across sibling projections reading
/// the same input activation `X` allows `H_64 * D * X` to be computed once per layer and reused across
/// all sibling Matrix-Core launches (`5 -> 2` activation transforms per Transformer block).
///
/// Used by: `crate::packaging` (`stream.rs`), `crate::tops_cascade`, and `engine/tests/runtime_parity/hipblaslt_wmma_and_telemetry.rs`.
/// Calls: `crate::common::prng::derive_sibling_sign_seed_u64`.
#[inline]
pub fn derive_sibling_sign_seed_u64(tensor_name: &str, role: TensorRole, k_cols: u32) -> u64 {
    crate::common::prng::derive_sibling_sign_seed_u64(tensor_name, role as u8, k_cols)
}

/// Compute the deterministic 64-bit Rademacher `+-1` sign bitmask (`bit j = 1` means `-1`, `0` means `+1`)
/// for 64-element block `block_idx` from `seed` (`seed == 0` returns `0` = all `+1` identity signs).
///
/// Mathematical exactness: Applies Stafford's bijective `SplitMix64` Mix13 finalizer to
/// `seed ^ (block_idx * 0x9E37_79B9_7F4A_7C15)`, producing independent-looking `+-1` signs in `O(1)`
/// integer operations identically across Rust, C++ GPU kernels, and WGSL shaders.
///
/// Used by: `crate::codec::{swizzled_matrix_tiles, cascade_selector}`, `crate::backends::cpu`,
/// `crate::runtime`, and `engine/tests/`.
/// Calls: `u64::wrapping_mul`.
#[inline]
pub fn block64_rademacher_signs(seed: u64, block_idx: u64) -> u64 {
    if seed == 0 {
        return 0;
    }
    let mut z = seed ^ block_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Multiply lane `j` of `buf` by `-1.0` wherever bit `j` of `sign_bits` is `1` (`sign_bits == 0` is a no-op).
///
/// Mathematical exactness: IEEE-754 negation flips only bit 63 (`sign`) with `0` rounding error, and
/// diagonal sign matrices `D = diag(+-1)` satisfy `D * D = I_64`.
///
/// Used by: `forward_h64_block_exact` and `inverse_h64_block_exact`.
/// Calls: None.
#[inline]
pub(crate) fn apply_sign_mask64(buf: &mut [f64; 64], sign_bits: u64) {
    if sign_bits == 0 {
        return;
    }
    for j in 0..64 {
        if ((sign_bits >> j) & 1) != 0 {
            buf[j] = -buf[j];
        }
    }
}

/// Execute the 6-stage unnormalized Sylvester Fast Walsh-Hadamard Transform (`H_64`) in-place on `[i32; 64]`.
///
/// Mathematical exactness: Six radix-2 butterfly stages (`stride = 1, 2, 4, 8, 16, 32`) compute exact
/// integer sums/differences `y = H_64 * z` where `||y||_inf <= 64 * ||z||_inf`; for `BF16` 18-octave
/// windows (`|z_j| <= 255 * 2^17 = 33,423,360`), `|y_i| <= 2,139,095,040 < 2^31 - 1`, guaranteeing
/// zero 32-bit signed overflow and zero floating-point rounding inside the transform.
///
/// Used by: `forward_h64_block_exact` and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `i32::wrapping_add`, `i32::wrapping_sub`.
#[inline]
pub fn fwht64_i32_unscaled(buf: &mut [i32; 64]) {
    let mut stride = 1usize;
    while stride < 64 {
        let mut i = 0usize;
        while i < 64 {
            for j in 0..stride {
                let a = buf[i + j];
                let b = buf[i + j + stride];
                buf[i + j] = a.wrapping_add(b);
                buf[i + j + stride] = a.wrapping_sub(b);
            }
            i += stride * 2;
        }
        stride <<= 1;
    }
}

/// Execute the 6-stage unnormalized Sylvester Fast Walsh-Hadamard Transform (`H_64`) in-place on `[i64; 64]`.
///
/// Mathematical exactness: For 18-octave `F16` (`p=10`) and `F32` (`p=23`) windows, `|z_j| < 2^41`, so
/// after 6 stages `|y_i| <= 64 * |z_j| < 2^47 << 2^63 - 1`, guaranteeing zero 64-bit signed overflow
/// and exact `f64` conversion (`47 < 53` significand bits).
///
/// Used by: `forward_h64_block_exact` and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `i64::wrapping_add`, `i64::wrapping_sub`.
#[inline]
pub fn fwht64_i64_unscaled(buf: &mut [i64; 64]) {
    let mut stride = 1usize;
    while stride < 64 {
        let mut i = 0usize;
        while i < 64 {
            for j in 0..stride {
                let a = buf[i + j];
                let b = buf[i + j + stride];
                buf[i + j] = a.wrapping_add(b);
                buf[i + j + stride] = a.wrapping_sub(b);
            }
            i += stride * 2;
        }
        stride <<= 1;
    }
}

/// Execute the involutive orthonormal 64-point Walsh-Hadamard transform `H~_64 = (1/8) * H_64` in-place on `[f64; 64]`.
///
/// Mathematical exactness: Because `H_64^T = H_64` and `H_64 * H_64 = 64 * I_64`, scaling by `0.125 = 2^-3`
/// (an exact power of two in IEEE-754) makes `H~_64` symmetric, orthogonal, and self-inverse (`H~_64(H~_64(x)) == x`).
///
/// Used by: `forward_h64_block_exact`, `inverse_h64_block_exact`, `crate::backends::cpu`, and `engine/tests/`.
/// Calls: None.
#[inline]
pub fn fwht64_ortho_f64(buf: &mut [f64; 64]) {
    let mut stride = 1usize;
    while stride < 64 {
        let mut i = 0usize;
        while i < 64 {
            for j in 0..stride {
                let a = buf[i + j];
                let b = buf[i + j + stride];
                buf[i + j] = a + b;
                buf[i + j + stride] = a - b;
            }
            i += stride * 2;
        }
        stride <<= 1;
    }
    for v in buf.iter_mut() {
        *v *= 0.125;
    }
}

/// Compute the exact forward preconditioned 64-point Walsh-Hadamard transform `H~_64 * (D * w)` for a
/// 64-element block of `native_dtype` with Rademacher sign mask `sign_bits`.
///
/// Mathematical exactness: Lifts discrete integers (`I8`, `U8`, `I4`, `U4`), `NVFP4` (`2 * E2M1`), and
/// `F8E4M3` (`2^-9` integer units) directly into a single exact `fwht64_i32_unscaled` call, and peels
/// finite `BF16`/`F8E5M2`/`F16`/`F32` blocks (including subnormals) into exact 18-octave integer
/// windows (`fwht64_i32_unscaled` / `fwht64_i64_unscaled`) summed via linearity `H_64(a + b) = H_64(a) + H_64(b)`,
/// falling back to `fwht64_ortho_f64` only on `F64`, `Nf4`, or non-finite inputs.
///
/// Used by: `crate::codec::{swizzled_matrix_tiles::encode_v3_swizzled_wave32_grid, cascade_selector::encode_v3_h64_grid}`
/// and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `sign_extend_i4`, `fwht64_i32_unscaled`, `fwht64_i64_unscaled`, `DtypeCode::to_float_format`,
/// `FloatFormat::spec`, `apply_sign_mask64`, `fwht64_ortho_f64`.
pub fn forward_h64_block_exact(
    native_dtype: DtypeCode,
    raw_u64: &[u64; 64],
    vals_f64: &[f64; 64],
    sign_bits: u64,
) -> [f64; 64] {
    match native_dtype {
        DtypeCode::I8 | DtypeCode::U8 | DtypeCode::I4 | DtypeCode::U4 | DtypeCode::Nvfp4 => {
            const TWO_E2M1: [i32; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
            let mut zi = [0i32; 64];
            for j in 0..64 {
                let r = raw_u64[j];
                let mut v = match native_dtype {
                    DtypeCode::I8 => (r as u8 as i8) as i32,
                    DtypeCode::U8 => (r as u8) as i32,
                    DtypeCode::I4 => sign_extend_i4(r as u8),
                    DtypeCode::U4 => (r & 0xF) as i32,
                    DtypeCode::Nvfp4 => TWO_E2M1[(r & 0xF) as usize],
                    _ => unreachable!(),
                };
                if ((sign_bits >> j) & 1) != 0 {
                    v = -v;
                }
                zi[j] = v;
            }
            fwht64_i32_unscaled(&mut zi);
            let scale = if native_dtype == DtypeCode::Nvfp4 {
                0.0625f64
            } else {
                0.125f64
            };
            let mut out = [0.0f64; 64];
            for j in 0..64 {
                out[j] = (zi[j] as f64) * scale;
            }
            return out;
        }
        DtypeCode::F8E4M3 => {
            let mut zi = [0i32; 64];
            let mut all_finite = true;
            for j in 0..64 {
                let b = (raw_u64[j] & 0xFF) as u8;
                let mag7 = b & 0x7F;
                if mag7 == 0x7F {
                    all_finite = false;
                    break;
                }
                if mag7 == 0 {
                    continue;
                }
                let e = (mag7 >> 3) as u32;
                let m = (mag7 & 7) as i32;
                let nz = u32::from(e != 0);
                let mut z = (m | ((nz as i32) << 3)) << (e - nz);
                if (b & 0x80) != 0 {
                    z = -z;
                }
                if ((sign_bits >> j) & 1) != 0 {
                    z = -z;
                }
                zi[j] = z;
            }
            if all_finite {
                fwht64_i32_unscaled(&mut zi);
                let scale = 2.0_f64.powi(-12);
                let mut out = [0.0f64; 64];
                for j in 0..64 {
                    out[j] = (zi[j] as f64) * scale;
                }
                return out;
            }
        }
        _ => {}
    }

    if let Some(ff) = native_dtype.to_float_format() {
        let spec = ff.spec();
        if matches!(
            ff,
            FloatFormat::BF16 | FloatFormat::F8E5M2 | FloatFormat::F16 | FloatFormat::F32
        ) {
            let mut all_finite = true;
            let mut e_effs = [0u32; 64];
            let mut smants = [0i64; 64];
            let mut any_nz = false;
            let e_mask = (1u64 << spec.e_bits) - 1;
            let m_mask = (1u64 << spec.p_bits) - 1;
            for j in 0..64 {
                let raw = raw_u64[j];
                let e = ((raw >> spec.p_bits) & e_mask) as u32;
                let m = raw & m_mask;
                if e > spec.max_normal_exp {
                    all_finite = false;
                    break;
                }
                if e == 0 && m == 0 {
                    continue;
                }
                let s = (raw >> (spec.e_bits + spec.p_bits)) & 1;
                let (e_eff, mag) = if e == 0 {
                    (1u32, m as i64)
                } else {
                    (e, ((1u64 << spec.p_bits) | m) as i64)
                };
                let mut sm = if s != 0 { -mag } else { mag };
                if ((sign_bits >> j) & 1) != 0 {
                    sm = -sm;
                }
                e_effs[j] = e_eff;
                smants[j] = sm;
                any_nz = true;
            }
            if all_finite {
                if !any_nz {
                    return [0.0f64; 64];
                }
                let mut done = [false; 64];
                let mut out = [0.0f64; 64];
                let use_i32 = matches!(ff, FloatFormat::BF16 | FloatFormat::F8E5M2);
                loop {
                    let mut e_win_top = 0u32;
                    for j in 0..64 {
                        if !done[j] && e_effs[j] > e_win_top {
                            e_win_top = e_effs[j];
                        }
                    }
                    if e_win_top == 0 {
                        break;
                    }
                    let e_base = e_win_top.saturating_sub(17).max(1);
                    let scale =
                        2.0_f64.powi((e_base as i32) - spec.bias - (spec.p_bits as i32) - 3);
                    if use_i32 {
                        let mut zi = [0i32; 64];
                        for j in 0..64 {
                            if !done[j] && e_effs[j] >= e_base {
                                zi[j] = (smants[j] as i32) << (e_effs[j] - e_base);
                                done[j] = true;
                            }
                        }
                        fwht64_i32_unscaled(&mut zi);
                        for j in 0..64 {
                            out[j] += (zi[j] as f64) * scale;
                        }
                    } else {
                        let mut zi = [0i64; 64];
                        for j in 0..64 {
                            if !done[j] && e_effs[j] >= e_base {
                                zi[j] = smants[j] << (e_effs[j] - e_base);
                                done[j] = true;
                            }
                        }
                        fwht64_i64_unscaled(&mut zi);
                        for j in 0..64 {
                            out[j] += (zi[j] as f64) * scale;
                        }
                    }
                }
                return out;
            }
        }
    }
    let mut out = *vals_f64;
    apply_sign_mask64(&mut out, sign_bits);
    fwht64_ortho_f64(&mut out);
    out
}

/// Invert `forward_h64_block_exact`, computing `D * (H~_64 * vals_h64)` to recover natural-domain weights.
///
/// Mathematical exactness: Since `(H~_64 * D)^-1 = D^-1 * H~_64^-1 = D * H~_64`, applying `fwht64_ortho_f64`
/// followed by `apply_sign_mask64` is the exact algebraic inverse of `forward_h64_block_exact`.
///
/// Used by: `crate::codec::{swizzled_matrix_tiles, cascade_selector}` and `engine/tests/`.
/// Calls: `fwht64_ortho_f64`, `apply_sign_mask64`.
#[inline]
pub fn inverse_h64_block_exact(vals_h64: &[f64; 64], sign_bits: u64) -> [f64; 64] {
    let mut out = *vals_h64;
    fwht64_ortho_f64(&mut out);
    apply_sign_mask64(&mut out, sign_bits);
    out
}

/// Apply the forward 16-point orthonormal Kronecker transform `K_16 = (1/4) * (C_4 x C_4)` in-place
/// on `[f64; 16]`, where `C_4 = circ(1, 1, 1, -1)` is the 4x4 right-circulant Hadamard core.
///
/// Mathematical exactness: `C_4 * C_4^T = 4 * I_4` implies `(C_4 x C_4) * (C_4^T x C_4^T) = 16 * I_16`,
/// bypassing Turyn's non-existence obstruction for 16x16 circulant Hadamard matrices while keeping all
/// entries in `{+-1/4}` (`0.25 = 2^-2`, exact in IEEE-754).
///
/// Used by: `crate::backends::cpu` and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: None.
#[inline]
pub fn kronecker16_c4xc4_forward_f64(buf: &mut [f64; 16]) {
    let c4 = |v: [f64; 4]| -> [f64; 4] {
        [
            v[0] + v[1] + v[2] - v[3],
            -v[0] + v[1] + v[2] + v[3],
            v[0] - v[1] + v[2] + v[3],
            v[0] + v[1] - v[2] + v[3],
        ]
    };
    let mut tmp = [0.0f64; 16];
    for r in 0..4 {
        let out = c4([buf[r * 4], buf[r * 4 + 1], buf[r * 4 + 2], buf[r * 4 + 3]]);
        for c in 0..4 {
            tmp[r * 4 + c] = out[c];
        }
    }
    for c in 0..4 {
        let out = c4([tmp[c], tmp[4 + c], tmp[8 + c], tmp[12 + c]]);
        for r in 0..4 {
            buf[r * 4 + c] = out[r] * 0.25;
        }
    }
}

/// Apply the exact inverse `K_16^-1 = K_16^T = (1/4) * (C_4^T x C_4^T)` in-place on `[f64; 16]`
/// (`kronecker16_c4xc4_forward_f64` inverse).
///
/// Used by: `inverse_k16_block_exact`, `crate::backends::cpu`, and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: None.
#[inline]
pub fn kronecker16_c4xc4_inverse_f64(buf: &mut [f64; 16]) {
    let c4t = |v: [f64; 4]| -> [f64; 4] {
        [
            v[0] - v[1] + v[2] + v[3],
            v[0] + v[1] - v[2] + v[3],
            v[0] + v[1] + v[2] - v[3],
            -v[0] + v[1] + v[2] + v[3],
        ]
    };
    let mut tmp = [0.0f64; 16];
    for c in 0..4 {
        let out = c4t([buf[c], buf[4 + c], buf[8 + c], buf[12 + c]]);
        for r in 0..4 {
            tmp[r * 4 + c] = out[r];
        }
    }
    for r in 0..4 {
        let out = c4t([tmp[r * 4], tmp[r * 4 + 1], tmp[r * 4 + 2], tmp[r * 4 + 3]]);
        for c in 0..4 {
            buf[r * 4 + c] = out[c] * 0.25;
        }
    }
}

/// Extract the deterministic 16-bit Rademacher `+-1` sign bitmask (`bit j = 1` means `-1`, `0` means `+1`)
/// for 16-column block `col_block16_idx` within a matrix row from `seed` (`seed == 0` returns `0`).
///
/// Mathematical exactness: Slices the 16-bit quarter `(col_block16_idx & 3) * 16` out of
/// `block64_rademacher_signs(seed, col_block16_idx >> 2)` so column `kg = col_block16_idx * 16 + j`
/// matches `cpu_sign_flip(None, seed, kg)` in `crate::backends::cpu::avx512_kernels` bit-for-bit.
///
/// Used by: `crate::codec::cascade_selector` (`encode_v3_block16_path`) and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `block64_rademacher_signs`.
#[inline]
pub fn block16_rademacher_signs(seed: u64, col_block16_idx: u64) -> u16 {
    if seed == 0 {
        return 0;
    }
    let sb64 = block64_rademacher_signs(seed, col_block16_idx >> 2);
    ((sb64 >> ((col_block16_idx & 3) * 16)) & 0xFFFF) as u16
}

/// Multiply lane `j` of `buf` by `-1.0` wherever bit `j` of `sign_bits_16` is `1` (`0` is a no-op).
///
/// Mathematical exactness: IEEE-754 negation flips only bit 63 (`sign`) with zero rounding error.
///
/// Used by: `forward_k16_block_exact` and `inverse_k16_block_exact`.
/// Calls: None.
#[inline]
pub(crate) fn apply_sign_mask16(buf: &mut [f64; 16], sign_bits_16: u16) {
    if sign_bits_16 == 0 {
        return;
    }
    for j in 0..16 {
        if ((sign_bits_16 >> j) & 1) != 0 {
            buf[j] = -buf[j];
        }
    }
}

/// Execute the unscaled integer 16-point Kronecker transform `4 * K_16 = C_4 x C_4` in-place on `[i32; 16]`.
///
/// Mathematical exactness: Every entry of `C_4 x C_4` lies in `{+1, -1}`, so `||y||_inf <= 16 * ||z||_inf`.
/// For 18-octave 16-bit brain-float (`BF16`) windows (`|z_j| <= 255 * 2^17 = 33,423,360`),
/// `|y_i| <= 534,773,760 < 2^31 - 1`, guaranteeing zero 32-bit signed integer overflow and zero rounding.
///
/// Used by: `forward_k16_block_exact` and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `i32::wrapping_add`, `i32::wrapping_sub`.
#[inline]
pub fn kronecker16_c4xc4_i32_unscaled(buf: &mut [i32; 16]) {
    let c4 = |v: [i32; 4]| -> [i32; 4] {
        [
            v[0].wrapping_add(v[1]).wrapping_add(v[2]).wrapping_sub(v[3]),
            v[1].wrapping_add(v[2]).wrapping_add(v[3]).wrapping_sub(v[0]),
            v[0].wrapping_sub(v[1]).wrapping_add(v[2]).wrapping_add(v[3]),
            v[0].wrapping_add(v[1]).wrapping_sub(v[2]).wrapping_add(v[3]),
        ]
    };
    let mut tmp = [0i32; 16];
    for r in 0..4 {
        let out = c4([buf[r * 4], buf[r * 4 + 1], buf[r * 4 + 2], buf[r * 4 + 3]]);
        for c in 0..4 {
            tmp[r * 4 + c] = out[c];
        }
    }
    for c in 0..4 {
        let out = c4([tmp[c], tmp[4 + c], tmp[8 + c], tmp[12 + c]]);
        for r in 0..4 {
            buf[r * 4 + c] = out[r];
        }
    }
}

/// Execute the unscaled integer 16-point Kronecker transform `4 * K_16 = C_4 x C_4` in-place on `[i64; 16]`.
///
/// Mathematical exactness: For 18-octave `FP16` (`p = 10`) and `FP32` (`p = 23`) windows, `|z_j| < 2^41`,
/// so `|y_i| <= 16 * |z_j| < 2^45 < 2^53`, guaranteeing zero 64-bit integer overflow and exact `FP64` conversion.
///
/// Used by: `forward_k16_block_exact` and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `i64::wrapping_add`, `i64::wrapping_sub`.
#[inline]
pub fn kronecker16_c4xc4_i64_unscaled(buf: &mut [i64; 16]) {
    let c4 = |v: [i64; 4]| -> [i64; 4] {
        [
            v[0].wrapping_add(v[1]).wrapping_add(v[2]).wrapping_sub(v[3]),
            v[1].wrapping_add(v[2]).wrapping_add(v[3]).wrapping_sub(v[0]),
            v[0].wrapping_sub(v[1]).wrapping_add(v[2]).wrapping_add(v[3]),
            v[0].wrapping_add(v[1]).wrapping_sub(v[2]).wrapping_add(v[3]),
        ]
    };
    let mut tmp = [0i64; 16];
    for r in 0..4 {
        let out = c4([buf[r * 4], buf[r * 4 + 1], buf[r * 4 + 2], buf[r * 4 + 3]]);
        for c in 0..4 {
            tmp[r * 4 + c] = out[c];
        }
    }
    for c in 0..4 {
        let out = c4([tmp[c], tmp[4 + c], tmp[8 + c], tmp[12 + c]]);
        for r in 0..4 {
            buf[r * 4 + c] = out[r];
        }
    }
}

/// Compute the exact pure-integer forward preconditioned 16-point Kronecker transform
/// `K_16 * (D_16 * w) = (1/4) * (C_4 x C_4) * (D_16 * w)` for a 16-element block (`K % 64 != 0, K % 16 == 0`).
///
/// Mathematical exactness: Lifts discrete integers (`INT8`, `U8`, `INT4`, `U4`), `NVFP4` (`2 * E2M1`), and
/// `FP8` `E4M3` (`2^-9` integer units) directly into `kronecker16_c4xc4_i32_unscaled`, and peels finite
/// `BF16`, `FP8` `E5M2`, `FP16`, and `FP32` blocks (including subnormals) into exact 18-octave integer
/// barrel-shift windows (`kronecker16_c4xc4_i32_unscaled` / `kronecker16_c4xc4_i64_unscaled`) summed via
/// linearity `K_16(a + b) = K_16(a) + K_16(b)` and scaled by exact powers of two (`1/4 = 2^-2`),
/// falling back to `kronecker16_c4xc4_forward_f64` only on `FP64`, `NF4`, or non-finite inputs.
///
/// Used by: `crate::codec::cascade_selector` (`encode_v3_block16_path`) and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `sign_extend_i4`, `kronecker16_c4xc4_i32_unscaled`, `kronecker16_c4xc4_i64_unscaled`,
/// `DtypeCode::to_float_format`, `FloatFormat::spec`, `apply_sign_mask16`, `kronecker16_c4xc4_forward_f64`.
pub fn forward_k16_block_exact(
    native_dtype: DtypeCode,
    raw_u64: &[u64; 16],
    vals_f64: &[f64; 16],
    sign_bits_16: u16,
) -> [f64; 16] {
    match native_dtype {
        DtypeCode::I8 | DtypeCode::U8 | DtypeCode::I4 | DtypeCode::U4 | DtypeCode::Nvfp4 => {
            const TWO_E2M1: [i32; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
            let mut zi = [0i32; 16];
            for j in 0..16 {
                let r = raw_u64[j];
                let mut v = match native_dtype {
                    DtypeCode::I8 => (r as u8 as i8) as i32,
                    DtypeCode::U8 => (r as u8) as i32,
                    DtypeCode::I4 => sign_extend_i4(r as u8),
                    DtypeCode::U4 => (r & 0xF) as i32,
                    DtypeCode::Nvfp4 => TWO_E2M1[(r & 0xF) as usize],
                    _ => unreachable!(),
                };
                if ((sign_bits_16 >> j) & 1) != 0 {
                    v = -v;
                }
                zi[j] = v;
            }
            kronecker16_c4xc4_i32_unscaled(&mut zi);
            let scale = if native_dtype == DtypeCode::Nvfp4 {
                0.125f64
            } else {
                0.25f64
            };
            let mut out = [0.0f64; 16];
            for j in 0..16 {
                out[j] = (zi[j] as f64) * scale;
            }
            return out;
        }
        DtypeCode::F8E4M3 => {
            let mut zi = [0i32; 16];
            let mut all_finite = true;
            for j in 0..16 {
                let b = (raw_u64[j] & 0xFF) as u8;
                let mag7 = b & 0x7F;
                if mag7 == 0x7F {
                    all_finite = false;
                    break;
                }
                if mag7 == 0 {
                    continue;
                }
                let e = (mag7 >> 3) as u32;
                let m = (mag7 & 7) as i32;
                let nz = u32::from(e != 0);
                let mut z = (m | ((nz as i32) << 3)) << (e - nz);
                if (b & 0x80) != 0 {
                    z = -z;
                }
                if ((sign_bits_16 >> j) & 1) != 0 {
                    z = -z;
                }
                zi[j] = z;
            }
            if all_finite {
                kronecker16_c4xc4_i32_unscaled(&mut zi);
                let scale = 2.0_f64.powi(-11);
                let mut out = [0.0f64; 16];
                for j in 0..16 {
                    out[j] = (zi[j] as f64) * scale;
                }
                return out;
            }
        }
        _ => {}
    }

    if let Some(ff) = native_dtype.to_float_format() {
        let spec = ff.spec();
        if matches!(
            ff,
            FloatFormat::BF16 | FloatFormat::F8E5M2 | FloatFormat::F16 | FloatFormat::F32
        ) {
            let mut all_finite = true;
            let mut e_effs = [0u32; 16];
            let mut smants = [0i64; 16];
            let mut any_nz = false;
            let e_mask = (1u64 << spec.e_bits) - 1;
            let m_mask = (1u64 << spec.p_bits) - 1;
            for j in 0..16 {
                let raw = raw_u64[j];
                let e = ((raw >> spec.p_bits) & e_mask) as u32;
                let m = raw & m_mask;
                if e > spec.max_normal_exp {
                    all_finite = false;
                    break;
                }
                if e == 0 && m == 0 {
                    continue;
                }
                let s = (raw >> (spec.e_bits + spec.p_bits)) & 1;
                let (e_eff, mag) = if e == 0 {
                    (1u32, m as i64)
                } else {
                    (e, ((1u64 << spec.p_bits) | m) as i64)
                };
                let mut sm = if s != 0 { -mag } else { mag };
                if ((sign_bits_16 >> j) & 1) != 0 {
                    sm = -sm;
                }
                e_effs[j] = e_eff;
                smants[j] = sm;
                any_nz = true;
            }
            if all_finite {
                if !any_nz {
                    return [0.0f64; 16];
                }
                let mut done = [false; 16];
                let mut out = [0.0f64; 16];
                let use_i32 = matches!(ff, FloatFormat::BF16 | FloatFormat::F8E5M2);
                loop {
                    let mut e_win_top = 0u32;
                    for j in 0..16 {
                        if !done[j] && e_effs[j] > e_win_top {
                            e_win_top = e_effs[j];
                        }
                    }
                    if e_win_top == 0 {
                        break;
                    }
                    let e_base = e_win_top.saturating_sub(17).max(1);
                    let scale =
                        2.0_f64.powi((e_base as i32) - spec.bias - (spec.p_bits as i32) - 2);
                    if use_i32 {
                        let mut zi = [0i32; 16];
                        for j in 0..16 {
                            if !done[j] && e_effs[j] >= e_base {
                                zi[j] = (smants[j] as i32) << (e_effs[j] - e_base);
                                done[j] = true;
                            }
                        }
                        kronecker16_c4xc4_i32_unscaled(&mut zi);
                        for j in 0..16 {
                            out[j] += (zi[j] as f64) * scale;
                        }
                    } else {
                        let mut zi = [0i64; 16];
                        for j in 0..16 {
                            if !done[j] && e_effs[j] >= e_base {
                                zi[j] = smants[j] << (e_effs[j] - e_base);
                                done[j] = true;
                            }
                        }
                        kronecker16_c4xc4_i64_unscaled(&mut zi);
                        for j in 0..16 {
                            out[j] += (zi[j] as f64) * scale;
                        }
                    }
                }
                return out;
            }
        }
    }
    let mut out = *vals_f64;
    apply_sign_mask16(&mut out, sign_bits_16);
    kronecker16_c4xc4_forward_f64(&mut out);
    out
}

/// Invert `forward_k16_block_exact`, computing `D_16 * (K_16^T * vals_k16)` to recover natural-domain weights.
///
/// Mathematical exactness: Since `(K_16 * D_16)^-1 = D_16^-1 * K_16^-1 = D_16 * K_16^T`, applying
/// `kronecker16_c4xc4_inverse_f64` followed by `apply_sign_mask16` is the exact algebraic inverse of
/// `forward_k16_block_exact`.
///
/// Used by: `crate::codec::cascade_selector` (`decode_tcas_v3_inner`) and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `kronecker16_c4xc4_inverse_f64`, `apply_sign_mask16`.
#[inline]
pub fn inverse_k16_block_exact(vals_k16: &[f64; 16], sign_bits_16: u16) -> [f64; 16] {
    let mut out = *vals_k16;
    kronecker16_c4xc4_inverse_f64(&mut out);
    apply_sign_mask16(&mut out, sign_bits_16);
    out
}
