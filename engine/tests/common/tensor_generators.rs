// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Deterministic synthetic tensor and multi-family byte-buffer generators for integration tests.
//!
//! Re-exports canonical PRNGs and float conversions from `lsi4::common` and provides shared
//! multi-dtype encoders, decoders, and 8-family `.safetensors` test-tensor synthesis.
//!
//! Used by: `cli_and_abi_integration.rs`, `exhaustive_parity.rs`, `tcas_v3_codec_parity.rs`,
//! `v03_streaming_packager.rs`, and `runtime_parity/*`.
//! Calls: `lsi4::common::{binary_io, dtypes, float_formats, prng}`, `lsi4::cpu_matmul`, and `lsi4::tops_cascade`.

pub use lsi4::common::binary_io::pack_4bit_nibbles as pack_4bit;
pub use lsi4::common::float_formats::{
    e2m1_nib_to_f32, f32_to_bf16_bits_rne_nan_safe, f32_to_bf16_bits_trunc as f32_to_bf16_bits,
    f32_to_e2m1_nib_fast, f32_to_e4m3fn_signed_byte_rne, f32_to_e5m2_signed_byte_rne,
    f32_to_f16_bits_rne_safe,
};
pub use lsi4::common::prng::{
    lcg64_next as lcg_next, lcg_f64_uniform, lcg_normal_approx, splitmix64_next as splitmix64,
};

use lsi4::baost4::FloatFormat;
use lsi4::common::dtypes::{
    LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F64, LSI4_DTYPE_F8_E4M3,
    LSI4_DTYPE_F8_E5M2,
};
use lsi4::cpu_matmul::{decode_float_elem_f32, read_f64_le};
use lsi4::tops_cascade::{DtypeCode, NF4_QLORA_LEVELS};

/// Truncating `f32 -> F16` helper matching synthetic test-fixture bit patterns in packager tests.
///
/// Used by: `u8_bytes_from_f32_fn` and `build_all_8_families_tensors`.
/// Calls: `f32::to_bits`.
#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits & 0x007f_ffff) as u32;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

/// Encode an `f32` slice into little-endian raw bytes of floating-point C-ABI `dtype` (`F32`, `F64`, `BF16`, `F16`, `F8_E4M3`, `F8_E5M2`).
///
/// Used by: `runtime_parity/*` multi-backend parity tests.
/// Calls: `f32_to_bf16_bits_rne_nan_safe`, `f32_to_f16_bits_rne_safe`, `f32_to_e4m3fn_signed_byte_rne`, `f32_to_e5m2_signed_byte_rne`.
pub fn encode_f32_to_bytes(vals: &[f32], dtype: u8) -> Vec<u8> {
    let mut out = Vec::new();
    match dtype {
        LSI4_DTYPE_F32 => {
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        LSI4_DTYPE_F64 => {
            for &v in vals {
                out.extend_from_slice(&(v as f64).to_le_bytes());
            }
        }
        LSI4_DTYPE_BF16 => {
            for &v in vals {
                out.extend_from_slice(&f32_to_bf16_bits_rne_nan_safe(v).to_le_bytes());
            }
        }
        LSI4_DTYPE_F16 => {
            for &v in vals {
                out.extend_from_slice(&f32_to_f16_bits_rne_safe(v).to_le_bytes());
            }
        }
        LSI4_DTYPE_F8_E4M3 => {
            for &v in vals {
                out.push(f32_to_e4m3fn_signed_byte_rne(v));
            }
        }
        LSI4_DTYPE_F8_E5M2 => {
            for &v in vals {
                out.push(f32_to_e5m2_signed_byte_rne(v));
            }
        }
        _ => panic!("unsupported float encode dtype {}", dtype),
    }
    out
}

/// Decode `count` floating-point elements of C-ABI `dtype` from `bytes` into an exact `Vec<f64>`.
///
/// Used by: `runtime_parity/*` output accuracy checks.
/// Calls: `read_f64_le`, `decode_float_elem_f32`.
pub fn decode_bytes_to_f64_vec(bytes: &[u8], count: usize, dtype: u8) -> Vec<f64> {
    (0..count)
        .map(|i| match dtype {
            LSI4_DTYPE_F64 => read_f64_le(bytes, i),
            _ => decode_float_elem_f32(bytes, i, dtype) as f64,
        })
        .collect()
}

/// Decode raw tensor bytes of any `DtypeCode` (`F64`, `F32`, `BF16`, `F16`, `F8`, `I8`, `U8`, `I4`, `U4`, `Nvfp4`, `Nf4`, `I32`) into `Vec<f64>`.
///
/// Used by: `tcas_v3_codec_parity.rs` oracle comparisons.
/// Calls: `FloatFormat::raw_bits_to_f64`, `e2m1_nib_to_f32`, `NF4_QLORA_LEVELS`.
pub fn decode_elements_to_f64(dtype: DtypeCode, raw: &[u8]) -> Vec<f64> {
    match dtype {
        DtypeCode::F64 => raw
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        DtypeCode::F32 => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        DtypeCode::BF16 => raw
            .chunks_exact(2)
            .map(|c| FloatFormat::BF16.raw_bits_to_f64(u16::from_le_bytes([c[0], c[1]]) as u32))
            .collect(),
        DtypeCode::F16 => raw
            .chunks_exact(2)
            .map(|c| FloatFormat::F16.raw_bits_to_f64(u16::from_le_bytes([c[0], c[1]]) as u32))
            .collect(),
        DtypeCode::F8E4M3 => raw
            .iter()
            .map(|&b| FloatFormat::F8E4M3.raw_bits_to_f64(b as u32))
            .collect(),
        DtypeCode::F8E5M2 => raw
            .iter()
            .map(|&b| FloatFormat::F8E5M2.raw_bits_to_f64(b as u32))
            .collect(),
        DtypeCode::I8 => raw.iter().map(|&b| (b as i8) as f64).collect(),
        DtypeCode::U8 => raw.iter().map(|&b| b as f64).collect(),
        DtypeCode::I4 => {
            let mut out = Vec::with_capacity(raw.len() * 2);
            for &b in raw {
                let lo = b & 0xF;
                let hi = b >> 4;
                let s_lo = if (lo & 8) != 0 { (lo as i8) - 16 } else { lo as i8 };
                let s_hi = if (hi & 8) != 0 { (hi as i8) - 16 } else { hi as i8 };
                out.push(s_lo as f64);
                out.push(s_hi as f64);
            }
            out
        }
        DtypeCode::U4 => {
            let mut out = Vec::with_capacity(raw.len() * 2);
            for &b in raw {
                out.push((b & 0xF) as f64);
                out.push((b >> 4) as f64);
            }
            out
        }
        DtypeCode::Nvfp4 => {
            let mut out = Vec::with_capacity(raw.len() * 2);
            for &b in raw {
                out.push(e2m1_nib_to_f32(b & 0xF) as f64);
                out.push(e2m1_nib_to_f32(b >> 4) as f64);
            }
            out
        }
        DtypeCode::Nf4 => {
            let mut out = Vec::with_capacity(raw.len() * 2);
            for &b in raw {
                out.push(NF4_QLORA_LEVELS[(b & 0xF) as usize]);
                out.push(NF4_QLORA_LEVELS[(b >> 4) as usize]);
            }
            out
        }
        DtypeCode::I32 => raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        _ => Vec::new(),
    }
}

/// Generate a deterministic `[m, k]` raw byte tensor for `dtype` (with optional 2-of-4 structured sparsity).
///
/// Used by: `tcas_v3_codec_parity.rs` across all 8 dtype families and disable-flag sweeps.
/// Calls: `lcg_next`, `lcg_normal_approx`, `f32_to_bf16_bits_rne_nan_safe`, `f32_to_f16_bits_rne_safe`,
/// `f32_to_e4m3fn_signed_byte_rne`, `f32_to_e5m2_signed_byte_rne`, `f32_to_e2m1_nib_fast`.
pub fn build_structured_tensor(
    dtype: DtypeCode,
    m: usize,
    k: usize,
    sparse: bool,
    seed: u64,
) -> Vec<u8> {
    let mut rng = seed;
    let n = m * k;
    let mut fvals = Vec::with_capacity(n);
    for idx in 0..n {
        if sparse && (idx % 4 >= 2) {
            fvals.push(0.0);
        } else if sparse {
            let q = ((lcg_next(&mut rng) % 13) as i32 - 6) as f64;
            fvals.push(q * 0.125);
        } else {
            fvals.push(lcg_normal_approx(&mut rng) * 0.25);
        }
    }

    match dtype {
        DtypeCode::F64 => fvals.iter().flat_map(|&v| v.to_le_bytes()).collect(),
        DtypeCode::F32 => fvals.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect(),
        DtypeCode::BF16 => fvals
            .iter()
            .flat_map(|&v| f32_to_bf16_bits_rne_nan_safe(v as f32).to_le_bytes())
            .collect(),
        DtypeCode::F16 => fvals
            .iter()
            .flat_map(|&v| f32_to_f16_bits_rne_safe(v as f32).to_le_bytes())
            .collect(),
        DtypeCode::F8E4M3 => fvals
            .iter()
            .map(|&v| {
                let f = if sparse { v as f32 } else { (v * 8.0) as f32 };
                f32_to_e4m3fn_signed_byte_rne(f)
            })
            .collect(),
        DtypeCode::F8E5M2 => fvals
            .iter()
            .map(|&v| {
                let f = if sparse { v as f32 } else { (v * 8.0) as f32 };
                f32_to_e5m2_signed_byte_rne(f)
            })
            .collect(),
        DtypeCode::I8 => fvals
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if sparse && i % 4 >= 2 {
                    0u8
                } else if sparse {
                    (((v * 8.0).round() as i32).clamp(-7, 7) as i8) as u8
                } else {
                    (((v * 64.0).round() as i32).clamp(-127, 127) as i8) as u8
                }
            })
            .collect(),
        DtypeCode::U8 => fvals
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if sparse && i % 4 >= 2 {
                    0u8
                } else if sparse {
                    ((v.abs() * 8.0).round() as i32).clamp(0, 7) as u8
                } else {
                    (((v + 0.5) * 64.0).round() as i32).clamp(0, 255) as u8
                }
            })
            .collect(),
        DtypeCode::I4 => {
            assert_eq!(n % 2, 0);
            let mut out = Vec::with_capacity(n / 2);
            for idx in (0..n).step_by(2) {
                let q0 = if sparse && idx % 4 >= 2 {
                    0i8
                } else {
                    ((fvals[idx] * 8.0).round() as i32).clamp(-8, 7) as i8
                };
                let q1 = if sparse && (idx + 1) % 4 >= 2 {
                    0i8
                } else {
                    ((fvals[idx + 1] * 8.0).round() as i32).clamp(-8, 7) as i8
                };
                out.push(((q0 as u8) & 0xF) | (((q1 as u8) & 0xF) << 4));
            }
            out
        }
        DtypeCode::U4 => {
            assert_eq!(n % 2, 0);
            let mut out = Vec::with_capacity(n / 2);
            for idx in (0..n).step_by(2) {
                let q0 = if sparse && idx % 4 >= 2 {
                    0u8
                } else {
                    ((fvals[idx].abs() * 12.0).round() as u32).min(15) as u8
                };
                let q1 = if sparse && (idx + 1) % 4 >= 2 {
                    0u8
                } else {
                    ((fvals[idx + 1].abs() * 12.0).round() as u32).min(15) as u8
                };
                out.push(q0 | (q1 << 4));
            }
            out
        }
        DtypeCode::Nvfp4 => {
            assert_eq!(n % 2, 0);
            let mut out = Vec::with_capacity(n / 2);
            for idx in (0..n).step_by(2) {
                let q0 = if sparse && idx % 4 >= 2 {
                    0u8
                } else {
                    f32_to_e2m1_nib_fast((fvals[idx] * 4.0) as f32)
                };
                let q1 = if sparse && (idx + 1) % 4 >= 2 {
                    0u8
                } else {
                    f32_to_e2m1_nib_fast((fvals[idx + 1] * 4.0) as f32)
                };
                out.push(q0 | (q1 << 4));
            }
            out
        }
        DtypeCode::Nf4 => {
            assert_eq!(n % 2, 0);
            let mut out = Vec::with_capacity(n / 2);
            for idx in (0..n).step_by(2) {
                let q0 = if sparse && idx % 4 >= 2 {
                    7u8
                } else {
                    (lcg_next(&mut rng) % 16) as u8
                };
                let q1 = if sparse && (idx + 1) % 4 >= 2 {
                    7u8
                } else {
                    (lcg_next(&mut rng) % 16) as u8
                };
                out.push(q0 | (q1 << 4));
            }
            out
        }
        _ => Vec::new(),
    }
}

/// Generate `n` elements serialized as `"F16"`, `"BF16"`, or `"F32"` little-endian bytes by evaluating `f(i)`.
///
/// Used by: `v03_streaming_packager.rs` and CLI fixture builders.
/// Calls: `f32_to_f16_bits`, `f32_to_bf16_bits`.
pub fn u8_bytes_from_f32_fn<F: Fn(usize) -> f32>(n: usize, dtype: &str, f: F) -> Vec<u8> {
    let mut out = Vec::new();
    for i in 0..n {
        let v = f(i);
        match dtype {
            "F16" => out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes()),
            "BF16" => out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes()),
            "F32" => out.extend_from_slice(&v.to_le_bytes()),
            _ => unreachable!("unsupported dtype {}", dtype),
        }
    }
    out
}

/// Build a synthetic multi-tensor `.safetensors` fixture covering all 8 dtype families (`NVFP4`, `GPTQ INT4`,
/// native `I4`, `FP8` `E4M3`/`E5M2`, `INT8`, `BF16`, `FP16`, `FP32`, `FP64`) plus embedding, LayerNorm,
/// Mixture-of-Experts router gate, 3D expert stack, companion scales/zeros, and bias tensors.
///
/// Used by: `v03_streaming_packager.rs` multi-format and disable-filter tests.
/// Calls: `f32_to_bf16_bits`, `f32_to_f16_bits`.
pub fn build_all_8_families_tensors() -> Vec<(String, &'static str, Vec<usize>, Vec<u8>)> {
    let rows = 32usize;
    let cols = 64usize;
    let elems = rows * cols;

    let mut nvfp4_w = vec![0u8; rows * (cols / 2)];
    for r in 0..rows {
        for c in 0..(cols / 2) {
            if r < 8 {
                nvfp4_w[r * 32 + c] = 0;
            } else if r < 16 {
                nvfp4_w[r * 32 + c] = if c % 2 == 0 { 0x03 } else { 0x00 };
            } else {
                let lo = ((r + c) % 7 + 1) as u8;
                let hi = if c == 0 { 0x8u8 } else { ((r * 3 + c) % 7 + 1) as u8 };
                nvfp4_w[r * 32 + c] = lo | (hi << 4);
            }
        }
    }
    let nvfp4_ws = vec![0x38u8; rows * (cols / 16)];
    let nvfp4_ws2 = 0.5f32.to_le_bytes().to_vec();
    let nvfp4_in = 0.25f32.to_le_bytes().to_vec();

    let mut gptq_qweight = Vec::with_capacity(8 * 32 * 4);
    for k8 in 0..8usize {
        for n in 0..32usize {
            let word: i32 = if n < 8 {
                0
            } else if n < 16 {
                0x0302_0001u32 as i32
            } else {
                (((k8 * 17 + n * 5) as u32) | 0x8765_4321u32) as i32
            };
            gptq_qweight.extend_from_slice(&word.to_le_bytes());
        }
    }
    let mut gptq_scales = Vec::with_capacity(4 * 32 * 2);
    for _ in 0..(4 * 32) {
        gptq_scales.extend_from_slice(&f32_to_f16_bits(0.125).to_le_bytes());
    }
    let gptq_qzeros = vec![0x8888_8888u32 as i32; 16]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<u8>>();
    let gptq_g_idx = (0..64i32)
        .flat_map(|i| (i / 16).to_le_bytes())
        .collect::<Vec<u8>>();

    let mut native_i4 = vec![0u8; rows * 32];
    for r in 8..rows {
        for c in 0..32 {
            native_i4[r * 32 + c] = if r < 16 && (c % 2 == 1) {
                0
            } else {
                ((r + c) as u8 & 0x0f) | ((((r * 3 + c) as u8) & 0x0f) << 4)
            };
        }
    }
    let mut fp8_e4m3 = vec![0u8; elems];
    let mut fp8_e5m2 = vec![0u8; elems];
    for r in 0..rows {
        for c in 0..cols {
            let i = r * cols + c;
            if r < 8 {
                fp8_e4m3[i] = 0;
                fp8_e5m2[i] = 0;
            } else if r < 16 {
                fp8_e4m3[i] = if c % 2 == 0 { 0x38 } else { 0 };
                fp8_e5m2[i] = if c % 2 == 0 { 0x3C } else { 0 };
            } else if r == 16 && c == 0 {
                fp8_e4m3[i] = 0x80;
                fp8_e5m2[i] = 0x80;
            } else {
                fp8_e4m3[i] = ((i % 50) + 20) as u8;
                fp8_e5m2[i] = ((i % 40) + 24) as u8;
            }
        }
    }
    let fp8_scale_inv = 0.0625f32.to_le_bytes().to_vec();

    let mut int8_w = vec![0u8; elems];
    for r in 0..rows {
        for c in 0..cols {
            let i = r * cols + c;
            let v: i8 = if r < 8 {
                0
            } else if r < 16 {
                if c % 2 == 0 { ((c % 7) as i8) + 1 } else { 0 }
            } else if r < 24 {
                ((c % 12) as i8) - 5
            } else {
                (((i * 19) % 240) as i16 - 120) as i8
            };
            int8_w[i] = v as u8;
        }
    }

    let mut bf16_w = Vec::with_capacity(elems * 2);
    for r in 0..rows {
        for c in 0..cols {
            let bits: u16 = if r < 8 {
                0
            } else if r < 16 {
                if c % 2 == 0 {
                    f32_to_bf16_bits(((c % 5) + 1) as f32)
                } else {
                    0
                }
            } else if r < 24 {
                f32_to_bf16_bits(((c % 15) as f32) * 0.25 - 1.5)
            } else if r == 24 && c == 0 {
                0x8000
            } else {
                0x3F81u16.wrapping_add(((r * 7 + c * 13) & 0x037F) as u16)
            };
            bf16_w.extend_from_slice(&bits.to_le_bytes());
        }
    }

    let mut f16_w = Vec::with_capacity(elems * 2);
    for r in 0..rows {
        for c in 0..cols {
            let bits: u16 = if r < 8 {
                0
            } else if r < 16 {
                f32_to_f16_bits((c % 8) as f32 * 0.5)
            } else {
                0x3C03u16.wrapping_add(((r * 11 + c * 5) & 0x07FF) as u16)
            };
            f16_w.extend_from_slice(&bits.to_le_bytes());
        }
    }

    let mut f32_w = Vec::with_capacity(elems * 4);
    for r in 0..rows {
        for c in 0..cols {
            let val: f32 = if r < 8 {
                0.0
            } else if r < 16 {
                if c % 2 == 0 {
                    ((c % 6) + 1) as f32
                } else {
                    0.0
                }
            } else if r < 24 {
                f32::from_bits((f32_to_bf16_bits(1.25 + (c as f32) * 0.03125) as u32) << 16)
            } else {
                1.0 + ((r * cols + c) as f32) * 1.234567e-5 + 0.00012345679
            };
            f32_w.extend_from_slice(&val.to_le_bytes());
        }
    }

    let mut f64_w = Vec::with_capacity(elems * 8);
    for r in 0..rows {
        for c in 0..cols {
            let val: f64 = if r < 8 {
                0.0
            } else if r < 16 {
                (1.5f32 + (c as f32) * 0.125) as f64
            } else {
                std::f64::consts::PI * 0.1 + ((r * cols + c) as f64) * 1.000000000001e-9
            };
            f64_w.extend_from_slice(&val.to_le_bytes());
        }
    }

    let norm_w: Vec<u8> = (0..64)
        .flat_map(|i| f32_to_bf16_bits(1.0 + i as f32 * 0.01).to_le_bytes())
        .collect();
    let gate_w: Vec<u8> = (0..4 * 64)
        .flat_map(|i| f32_to_bf16_bits((i as f32) * 0.02 - 1.0).to_le_bytes())
        .collect();
    let embed_w: Vec<u8> = vec![0u8; 32 * 64 * 2];
    let moe_w: Vec<u8> = vec![0u8; 2 * 16 * 64 * 2];
    let bias_w: Vec<u8> = (0..rows).flat_map(|i| (i as f32 * 0.1).to_le_bytes()).collect();

    vec![
        ("model.embed_tokens.weight".to_string(), "BF16", vec![32, 64], embed_w),
        ("model.layers.0.input_layernorm.weight".to_string(), "BF16", vec![64], norm_w),
        ("model.layers.0.mlp.gate.weight".to_string(), "BF16", vec![4, 64], gate_w),
        ("model.layers.0.mlp.experts.gate_up_proj.weight".to_string(), "BF16", vec![2, 16, 64], moe_w),
        ("model.layers.0.fp4_proj.weight".to_string(), "U8", vec![32, 32], nvfp4_w),
        ("model.layers.0.fp4_proj.weight_scale".to_string(), "F8_E4M3", vec![32, 4], nvfp4_ws),
        ("model.layers.0.fp4_proj.weight_scale_2".to_string(), "F32", vec![], nvfp4_ws2),
        ("model.layers.0.fp4_proj.input_scale".to_string(), "F32", vec![], nvfp4_in),
        ("model.layers.0.gptq_proj.qweight".to_string(), "I32", vec![8, 32], gptq_qweight),
        ("model.layers.0.gptq_proj.scales".to_string(), "F16", vec![4, 32], gptq_scales),
        ("model.layers.0.gptq_proj.qzeros".to_string(), "I32", vec![4, 4], gptq_qzeros),
        ("model.layers.0.gptq_proj.g_idx".to_string(), "I32", vec![64], gptq_g_idx),
        ("model.layers.0.i4_proj.weight".to_string(), "I4", vec![32, 64], native_i4),
        ("model.layers.0.fp8_e4_proj.weight".to_string(), "F8_E4M3", vec![32, 64], fp8_e4m3),
        ("model.layers.0.fp8_e4_proj.weight_scale_inv".to_string(), "F32", vec![], fp8_scale_inv),
        ("model.layers.0.fp8_e5_proj.weight".to_string(), "F8_E5M2", vec![32, 64], fp8_e5m2),
        ("model.layers.0.int8_proj.weight".to_string(), "I8", vec![32, 64], int8_w),
        ("model.layers.0.bf16_proj.weight".to_string(), "BF16", vec![32, 64], bf16_w),
        ("model.layers.0.bf16_proj.bias".to_string(), "F32", vec![32], bias_w),
        ("model.layers.0.f16_proj.weight".to_string(), "F16", vec![32, 64], f16_w),
        ("model.layers.0.f32_proj.weight".to_string(), "F32", vec![32, 64], f32_w),
        ("model.layers.0.f64_proj.weight".to_string(), "F64", vec![32, 64], f64_w),
    ]
}
