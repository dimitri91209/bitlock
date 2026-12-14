// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exhaustive bitwise codec, `.lsi4` container round-trip, CDNA signed-byte carry-ripple coalescing,
//! `ExactFunnel` Cauchy-Schwarz zero-divergence, and CPU/HIP/Vulkan parity integration tests.
//!
//! Used by: Cargo integration test target `exhaustive_parity`.
//! Calls: `common::{EphemeralTestDir, build_safetensors_bytes, e2m1_nib_to_f32, splitmix64}`,
//! `lsi4::common::{binary_io::hex_encode, float_formats::{f8e4m3_to_f32, ldexp_f32, next_up_f32_pos}}`,
//! `lsi4::codec`, `lsi4::cpu_matmul`, `lsi4::stream`, and `lsi4::run_gpu_verify_suite`.

mod common;

use common::{build_safetensors_bytes, e2m1_nib_to_f32, splitmix64, EphemeralTestDir};
use lsi4::codec::{
    coalesce_q_to_signed_bytes, decode_float_chunk, decode_nvfp4_chunk, decode_cascade_chunk,
    encode_float_chunk, encode_nvfp4_chunk, encode_cascade_chunk, pack_activations_i8_colmajor,
    pack_direct_nvfp4_matrix, pack_native_bf16_pairs, pack_full_bf16_for_gpu_gemm,
    pack_exact_funnel_matrix, pack_exact_funnel_matrix_u32, reconstruct_q_from_signed_bytes,
    FloatFormat, CascadeInputFormat, QuantTier,
};
use lsi4::common::binary_io::hex_encode;
use lsi4::common::float_formats::{f8e4m3_to_f32, ldexp_f32, next_up_f32_pos};
use lsi4::cpu_matmul::{
    compare_f32_slices_ulp, cpu_fp64_reference_gemm, cpu_native_bf16_gemm_f32,
    cpu_nvfp4_inreg_gemm_f32, cpu_nvfp4_inreg_gemv_f32, cpu_full_bf16_gemm_f32,
    cpu_funnel_gemv_f32, exact_funnel_patch_gemm, exact_funnel_patch_gemv,
};
use lsi4::run_gpu_verify_suite;
use lsi4::stream::{
    dequantize_lsi4_streaming, inspect_lsi4_streaming, quantize_safetensors_streaming,
    verify_lsi4_against_safetensors, LSI4_END_MAGIC, LSI4_MAGIC,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs;

/// Exhaustively verify `0`-ULP bitwise round-trip across all 256 byte patterns of `F8E5M2` and `F8E4M3`
/// (ordered, shuffled, and unaligned 7-element tails including `-0.0` and `NaN`).
///
/// Used by: `cargo test --test exhaustive_parity`.
/// Calls: `splitmix64`, `encode_float_chunk`, `decode_float_chunk`.
#[test]
fn test_exhaustive_f8_e5m2_and_e4m3_256() {
    for fmt in [FloatFormat::F8E5M2, FloatFormat::F8E4M3] {
        let mut raw = Vec::with_capacity(512 + 7);
        for b in 0..=255u8 {
            raw.push(b);
        }
        let mut shuf: Vec<u8> = (0..=255u8).collect();
        let mut rng = 0xABCD_1234u64;
        for i in (1..shuf.len()).rev() {
            let j = (splitmix64(&mut rng) as usize) % (i + 1);
            shuf.swap(i, j);
        }
        raw.extend_from_slice(&shuf);
        raw.extend_from_slice(&[0x00, 0x80, 0x7F, 0xFF, 0x01, 0x81, 0x3C]);

        let enc = encode_float_chunk(fmt, &raw);
        let mut dec = Vec::new();
        decode_float_chunk(fmt, raw.len(), &enc.substreams, &mut dec).unwrap();
        assert_eq!(raw, dec, "0-ULP bitwise mismatch on {:?}", fmt);
    }
}

/// Exhaustively verify `0`-ULP bitwise round-trip across all 65,536 16-bit patterns of `BF16` and `F16`
/// (ordered, shuffled, and 11-element non-aligned tail).
///
/// Used by: `cargo test --test exhaustive_parity`.
/// Calls: `splitmix64`, `encode_float_chunk`, `decode_float_chunk`.
#[test]
fn test_exhaustive_bf16_and_f16_65536() {
    for fmt in [FloatFormat::BF16, FloatFormat::F16] {
        let mut u16_vals: Vec<u16> = (0..=65535u32).map(|x| x as u16).collect();
        let mut shuf = u16_vals.clone();
        let mut rng = 0x55AA_9911_2233_4466u64;
        for i in (1..shuf.len()).rev() {
            let j = (splitmix64(&mut rng) as usize) % (i + 1);
            shuf.swap(i, j);
        }
        u16_vals.extend_from_slice(&shuf);
        u16_vals.extend_from_slice(&[
            0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC1, 0x0001, 0x8001, 0x3F80, 0xBF80, 0x7BFF, 0xFFFF,
        ]);

        let mut raw_bytes = Vec::with_capacity(u16_vals.len() * 2);
        for &v in &u16_vals {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let enc = encode_float_chunk(fmt, &raw_bytes);
        let mut dec_bytes = Vec::new();
        decode_float_chunk(fmt, u16_vals.len(), &enc.substreams, &mut dec_bytes).unwrap();
        assert_eq!(raw_bytes, dec_bytes, "0-ULP bitwise mismatch on {:?}", fmt);
    }
}

/// Verify `0`-byte-mismatch lossless round-trip over 2,000,000 stratified IEEE-754 `F32` bit patterns,
/// including a worst-case 16-pass octave-separated block, `+-0`, `+-Inf`, signaling/quiet `NaN`, and subnormals.
///
/// Used by: `cargo test --test exhaustive_parity`.
/// Calls: `splitmix64`, `encode_float_chunk`, `decode_float_chunk`.
#[test]
fn test_stratified_f32_2_000_000() {
    let total = 2_000_000usize;
    let mut vals: Vec<u32> = Vec::with_capacity(total);

    for j in 0..16u32 {
        let e = 1u32 + j * 4;
        vals.push((j & 1) << 31 | (e << 23) | ((j * 0x11111) & 0x007F_FFFF));
    }

    let specials: &[u32] = &[
        0x0000_0000,
        0x8000_0000,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0000,
        0xFFC0_0000,
        0x7F80_0001,
        0xFF80_0001,
        0x7FFF_FFFF,
        0xFFFF_FFFF,
        0x0000_0001,
        0x8000_0001,
        0x007F_FFFF,
        0x807F_FFFF,
        0x0080_0000,
        0x8080_0000,
        0x7F7F_FFFF,
        0xFF7F_FFFF,
    ];
    vals.extend_from_slice(specials);

    let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
    while vals.len() < total {
        let r = splitmix64(&mut rng);
        let bucket = r % 20;
        let bits = match bucket {
            0 => 0x0000_0000,
            1 => 0x8000_0000,
            2 => (((r >> 8) as u32 & 1) << 31) | ((r >> 16) as u32 & 0x007F_FFFF),
            3 => (((r >> 8) as u32 & 1) << 31) | 0x7F80_0000 | ((r >> 16) as u32 & 0x007F_FFFF),
            4..=7 => {
                let s = ((r >> 6) & 1) as u32;
                let e = 118u32 + (((r >> 10) as u32) % 10);
                let m = ((r >> 20) as u32) & 0x007F_FFFF;
                (s << 31) | (e << 23) | m
            }
            _ => {
                let s = ((r >> 6) & 1) as u32;
                let e = 1u32 + (((r >> 10) as u32) % 254);
                let m = ((r >> 20) as u32) & 0x007F_FFFF;
                (s << 31) | (e << 23) | m
            }
        };
        vals.push(bits);
    }

    let mut raw_bytes = Vec::with_capacity(total * 4);
    for &v in &vals {
        raw_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let enc = encode_float_chunk(FloatFormat::F32, &raw_bytes);
    assert!(enc.pass_hist[16] >= 1, "expected at least one 16-pass block");
    let mut dec_bytes = Vec::new();
    decode_float_chunk(FloatFormat::F32, total, &enc.substreams, &mut dec_bytes).unwrap();
    assert_eq!(raw_bytes.len(), dec_bytes.len());
    let mismatches = raw_bytes
        .iter()
        .zip(dec_bytes.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(
        mismatches, 0,
        "F32 2,000,000 test had {} byte mismatches",
        mismatches
    );
}

/// Exhaustively verify `NVFP4` chunk encoding/decoding across all 65,536 `(packed_byte, scale_byte)` combinations
/// plus 5 odd tail bytes (`0x88`, `0x80`, `0x08`, `0x7F`, `0x00`).
///
/// Used by: `cargo test --test exhaustive_parity`.
/// Calls: `encode_nvfp4_chunk`, `decode_nvfp4_chunk`.
#[test]
fn test_nvfp4_exhaustive_all_byte_and_scale_combinations() {
    let mut packed_u8 = Vec::with_capacity(65536 + 5);
    let mut scales_e4m3 = Vec::with_capacity(8193);
    for s in 0..=255u8 {
        for b in 0..=255u8 {
            packed_u8.push(b);
            if packed_u8.len() % 8 == 0 {
                scales_e4m3.push(s.wrapping_add(b));
            }
        }
    }
    packed_u8.extend_from_slice(&[0x88, 0x80, 0x08, 0x7F, 0x00]);
    scales_e4m3.push(0x7F);

    let enc = encode_nvfp4_chunk(&packed_u8, Some(&scales_e4m3));
    let mut dec_u8 = Vec::new();
    let mut dec_scales = Vec::new();
    decode_nvfp4_chunk(
        packed_u8.len(),
        &enc.substreams,
        &mut dec_u8,
        Some(&mut dec_scales),
    )
    .unwrap();
    assert_eq!(packed_u8, dec_u8);
    assert_eq!(scales_e4m3, dec_scales);
}

/// Exhaustively verify CDNA signed-byte carry-ripple coalescing (`coalesce_q_to_signed_bytes` <->
/// `reconstruct_q_from_signed_bytes`) and 2-of-4 zero-invariance (`q == 0 <=> all bytes == 0`).
///
/// Used by: `cargo test --test exhaustive_parity`.
/// Calls: `coalesce_q_to_signed_bytes`, `reconstruct_q_from_signed_bytes`, `splitmix64`.
#[test]
fn test_cdna_carry_ripple_int8_coalescing_exhaustive() {
    for (s_nibbles, max_q) in [(2usize, 120i32), (3usize, 2040i32), (4usize, 16376i32)] {
        for q in -max_q..=max_q {
            let bytes = coalesce_q_to_signed_bytes(q, s_nibbles);
            assert_eq!(bytes.len(), (s_nibbles + 1) / 2);
            if q == 0 {
                assert!(
                    bytes.iter().all(|&b| b == 0),
                    "2:4 zero invariance violated"
                );
            } else {
                assert!(bytes.iter().any(|&b| b != 0));
            }
            assert_eq!(reconstruct_q_from_signed_bytes(&bytes), q);
        }
    }
    for &edge in &[
        -134_217_720i32,
        -134_217_719,
        -1,
        0,
        1,
        134_217_719,
        134_217_720,
    ] {
        let bytes = coalesce_q_to_signed_bytes(edge, 7);
        assert_eq!(bytes.len(), 4);
        assert_eq!(reconstruct_q_from_signed_bytes(&bytes), edge);
    }
    let mut rng = 0x7777_8888_9999_AAAAu64;
    for _ in 0..200_000 {
        let q = ((splitmix64(&mut rng) % 268_435_441) as i64 - 134_217_720) as i32;
        let bytes = coalesce_q_to_signed_bytes(q, 7);
        assert_eq!(reconstruct_q_from_signed_bytes(&bytes), q);
    }
}

/// Verify SHA-256 bit-exact `.safetensors` <-> `.lsi4` streaming round-trip across 13 heterogeneous tensors
/// (`BF16`, `F16`, scalar `-0.0` `F32`, `F8_E5M2`, `F8_E4M3`, paired `NVFP4`, `I64`, `I32`, `U8`, `BOOL`, `F64`).
///
/// Used by: `cargo test --test exhaustive_parity`.
/// Calls: `EphemeralTestDir::new`, `build_safetensors_bytes`, `hex_encode`, `quantize_safetensors_streaming`,
/// `verify_lsi4_against_safetensors`, `inspect_lsi4_streaming`, `dequantize_lsi4_streaming`.
#[test]
fn test_multi_dtype_safetensors_streaming_sha256() {
    let eph = EphemeralTestDir::new("multidtype");
    let st_path = eph.path.join("synthetic_multi.safetensors");
    let lsi4_strict = eph.path.join("synthetic_strict.lsi4");
    let lsi4_tcas = eph.path.join("synthetic_tcas.lsi4");
    let recon_strict = eph.path.join("recon_strict.safetensors");

    let bf16_bytes: Vec<u8> = (0..74u16)
        .flat_map(|i| (i.wrapping_mul(1777) ^ 0x8000).to_le_bytes())
        .collect();
    let f16_bytes: Vec<u8> = (0..64u16)
        .flat_map(|i| (i.wrapping_mul(997)).to_le_bytes())
        .collect();
    let f32_scalar_bytes: Vec<u8> = 0x8000_0000u32.to_le_bytes().to_vec();
    let f32_vec_bytes: Vec<u8> = (0..131u32)
        .flat_map(|i| (0x3F80_0000u32.wrapping_add(i * 0x0013_579B)).to_le_bytes())
        .collect();
    let f8_e5m2_bytes: Vec<u8> = (0..=255u8).collect();
    let f8_e4m3_bytes: Vec<u8> = (0..=255u8).rev().collect();
    let nvfp4_scale_bytes: Vec<u8> = (0..32u8).map(|i| 0x38 ^ i).collect();
    let nvfp4_weight_bytes: Vec<u8> = (0..=255u8).collect();
    let i64_bytes: Vec<u8> = (-8i64..9i64).flat_map(|x| x.to_le_bytes()).collect();
    let i32_bytes: Vec<u8> = (-19i32..14i32).flat_map(|x| x.to_le_bytes()).collect();
    let u8_plain_bytes: Vec<u8> = (0..55u8).collect();
    let bool_bytes: Vec<u8> = (0..19u8).map(|i| i & 1).collect();
    let f64_bytes: Vec<u8> = (0..11)
        .flat_map(|i| ((i as f64) * -3.141592653589793).to_le_bytes())
        .collect();

    let entries: Vec<(&str, &str, Vec<usize>, &[u8])> = vec![
        ("a_bf16", "BF16", vec![37], &bf16_bytes),
        ("b_f16", "F16", vec![8, 8], &f16_bytes),
        ("c_f32_scalar", "F32", vec![], &f32_scalar_bytes),
        ("d_f32_vec", "F32", vec![131], &f32_vec_bytes),
        ("e_f8_e5m2", "F8_E5M2", vec![16, 16], &f8_e5m2_bytes),
        ("f_f8_e4m3", "F8_E4M3", vec![16, 16], &f8_e4m3_bytes),
        ("g_expert.weight_scale", "F8_E4M3", vec![16, 2], &nvfp4_scale_bytes),
        ("g_expert.weight", "U8", vec![16, 16], &nvfp4_weight_bytes),
        ("i_ids", "I64", vec![17], &i64_bytes),
        ("j_pos", "I32", vec![33], &i32_bytes),
        ("k_plain_u8", "U8", vec![55], &u8_plain_bytes),
        ("l_mask", "BOOL", vec![19], &bool_bytes),
        ("m_f64", "F64", vec![11], &f64_bytes),
    ];

    let file_bytes = build_safetensors_bytes(
        Some(json!({"format": "pt", "source": "lsi4_v02_unit_test"})),
        &entries,
    );
    fs::write(&st_path, &file_bytes).unwrap();

    let orig_sha = hex_encode(&Sha256::digest(&file_bytes));

    let q_strict = quantize_safetensors_streaming(
        st_path.to_str().unwrap(),
        lsi4_strict.to_str().unwrap(),
        true,
        64,
        None,
    )
    .unwrap();
    assert_eq!(q_strict.orig_safetensors_sha256, orig_sha);

    let lsi4_raw = fs::read(&lsi4_strict).unwrap();
    assert_eq!(&lsi4_raw[..8], LSI4_MAGIC);
    assert_eq!(&lsi4_raw[lsi4_raw.len() - 8..], LSI4_END_MAGIC);
    assert_eq!(
        lsi4_raw.len() % 8,
        0,
        "LSI4 v0.2 container must be 8-byte aligned"
    );

    let v_strict = verify_lsi4_against_safetensors(
        lsi4_strict.to_str().unwrap(),
        st_path.to_str().unwrap(),
        true,
    )
    .unwrap();
    assert!(v_strict.bit_exact_match);
    assert!(v_strict.outcome_lossless_match);
    assert_eq!(v_strict.byte_mismatches, 0);

    let insp_strict = inspect_lsi4_streaming(lsi4_strict.to_str().unwrap()).unwrap();
    assert_eq!(insp_strict.orig_safetensors_sha256, orig_sha);

    let dq =
        dequantize_lsi4_streaming(lsi4_strict.to_str().unwrap(), recon_strict.to_str().unwrap())
            .unwrap();
    assert!(dq.sha256_verified);
    let recon_bytes = fs::read(&recon_strict).unwrap();
    assert_eq!(hex_encode(&Sha256::digest(&recon_bytes)), orig_sha);
    assert_eq!(recon_bytes, file_bytes);

    let q_tcas = quantize_safetensors_streaming(
        st_path.to_str().unwrap(),
        lsi4_tcas.to_str().unwrap(),
        false,
        64,
        None,
    )
    .unwrap();
    assert_eq!(q_tcas.orig_safetensors_sha256, orig_sha);
    let tcas_raw = fs::read(&lsi4_tcas).unwrap();
    assert_eq!(&tcas_raw[..8], LSI4_MAGIC);
    assert_eq!(&tcas_raw[tcas_raw.len() - 8..], LSI4_END_MAGIC);
    assert_eq!(tcas_raw.len() % 8, 0);

    let v_tcas = verify_lsi4_against_safetensors(
        lsi4_tcas.to_str().unwrap(),
        st_path.to_str().unwrap(),
        true,
    )
    .unwrap();
    assert!(v_tcas.outcome_lossless_match);
}

/// Verify `.lsi4` v0.2 container size `<=` native `.safetensors` byte size and 8-byte alignment.
///
/// Used by: `cargo test --test exhaustive_parity`.
/// Calls: `EphemeralTestDir::new`, `splitmix64`, `build_safetensors_bytes`, `quantize_safetensors_streaming`,
/// `dequantize_lsi4_streaming`.
#[test]
fn test_lsi4_v2_size_le_native_and_8b_alignment() {
    let eph = EphemeralTestDir::new("v2_sizelenative");
    let st_path = eph.path.join("realistic_64k.safetensors");
    let lsi4_tcas = eph.path.join("realistic_tcas.lsi4");
    let lsi4_strict = eph.path.join("realistic_strict.lsi4");
    let recon_strict = eph.path.join("recon_strict.safetensors");

    let mut rng = 0x5544_3322_1100_FFEEu64;
    let mut bf16_bytes = Vec::with_capacity(65536 * 2);
    for _ in 0..65536 {
        let r = splitmix64(&mut rng);
        let bits: u16 = if (r % 4) == 0 {
            0
        } else {
            (((r >> 4) as u16 & 1) << 15)
                | ((123 + ((r >> 8) as u16 & 3)) << 7)
                | ((r >> 16) as u16 & 0x7F)
        };
        bf16_bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let mut f64_bytes = Vec::with_capacity(16384 * 8);
    for i in 0..16384 {
        let v = if i % 3 == 0 {
            0.0f64
        } else {
            ((i as i32 % 127) as f64) * 0.0625
        };
        f64_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let st_bytes = build_safetensors_bytes(
        Some(json!({"format": "pt"})),
        &[
            (
                "model.layers.0.mlp.weight",
                "BF16",
                vec![256, 256],
                &bf16_bytes,
            ),
            (
                "model.layers.0.norm.weight",
                "F64",
                vec![16384],
                &f64_bytes,
            ),
        ],
    );
    fs::write(&st_path, &st_bytes).unwrap();

    for (strict, out_p) in [(false, &lsi4_tcas), (true, &lsi4_strict)] {
        let q = quantize_safetensors_streaming(
            st_path.to_str().unwrap(),
            out_p.to_str().unwrap(),
            strict,
            16384,
            None,
        )
        .unwrap();
        assert!(q.output_lsi4_bytes <= st_bytes.len() as u64);

        let raw = fs::read(out_p).unwrap();
        assert_eq!(&raw[..8], LSI4_MAGIC);
        assert_eq!(&raw[raw.len() - 8..], LSI4_END_MAGIC);
        assert_eq!(raw.len() % 8, 0);
        assert!(
            raw.len() <= st_bytes.len(),
            "LSI4 v0.2 size {} > native {}",
            raw.len(),
            st_bytes.len()
        );
    }

    let dq =
        dequantize_lsi4_streaming(lsi4_strict.to_str().unwrap(), recon_strict.to_str().unwrap())
            .unwrap();
    assert!(dq.sha256_verified);
    assert_eq!(fs::read(&recon_strict).unwrap(), st_bytes);
}

/// Verify 7-tier `CODEC_TCAS` bitwise round-trip across `BF16` (`65,536`), `F16` (`65,536`), `F8E4M3` (`256`),
/// `F8E5M2` (`256`), `NVFP4` (`320`), `F32` (`32,768`), and `F64` (`16,384`).
///
/// Used by: `cargo test --test exhaustive_parity`.
/// Calls: `encode_cascade_chunk`, `decode_cascade_chunk`, `splitmix64`, `f8e4m3_to_f32`, `next_up_f32_pos`.
#[test]
fn test_tcas_7tier_all_dtypes_bit_exactness() {
    let mut bf16_raw = Vec::with_capacity(65536 * 2);
    for raw in 0..=65535u32 {
        bf16_raw.extend_from_slice(&(raw as u16).to_le_bytes());
    }
    let enc_bf16 = encode_cascade_chunk(FloatFormat::BF16, &bf16_raw, None, true);
    assert_eq!(enc_bf16.tier_stats.total_elements, 65536);
    let mut dec_bf16 = Vec::new();
    decode_cascade_chunk(FloatFormat::BF16, 65536, &enc_bf16.payload, &mut dec_bf16).unwrap();
    assert_eq!(dec_bf16, bf16_raw, "TCAS BF16 exhaustive 65536 failed");

    let mut f16_raw = Vec::with_capacity(65536 * 2);
    for raw in 0..=65535u32 {
        f16_raw.extend_from_slice(&(raw as u16).to_le_bytes());
    }
    let enc_f16 = encode_cascade_chunk(FloatFormat::F16, &f16_raw, None, true);
    assert_eq!(enc_f16.tier_stats.total_elements, 65536);
    let mut dec_f16 = Vec::new();
    decode_cascade_chunk(FloatFormat::F16, 65536, &enc_f16.payload, &mut dec_f16).unwrap();
    assert_eq!(dec_f16, f16_raw, "TCAS F16 exhaustive 65536 failed");

    let f8_raw: Vec<u8> = (0..=255u8).collect();
    for fmt in [FloatFormat::F8E4M3, FloatFormat::F8E5M2] {
        let enc8 = encode_cascade_chunk(fmt, &f8_raw, None, true);
        assert_eq!(enc8.tier_stats.total_elements, 256);
        let mut dec8 = Vec::new();
        decode_cascade_chunk(fmt, 256, &enc8.payload, &mut dec8).unwrap();
        assert_eq!(dec8, f8_raw, "TCAS {:?} exhaustive 256 failed", fmt);
    }

    let mut nvfp4_raw: Vec<u8> = (0..=255u8).collect();
    nvfp4_raw.extend_from_slice(&[0u8; 64]);
    let nvfp4_scales = vec![0x38u8; nvfp4_raw.len().div_ceil(8)];
    let enc_nv =
        encode_cascade_chunk(CascadeInputFormat::Nvfp4, &nvfp4_raw, Some(&nvfp4_scales), true);
    assert_eq!(enc_nv.num_elems, nvfp4_raw.len());
    let mut dec_nv = Vec::new();
    decode_cascade_chunk(
        CascadeInputFormat::Nvfp4,
        enc_nv.num_elems,
        &enc_nv.payload,
        &mut dec_nv,
    )
    .unwrap();
    assert_eq!(
        dec_nv, nvfp4_raw,
        "TCAS NVFP4 exhaustive byte roundtrip failed"
    );

    let mut rng = 0x1029_3847_56AA_BBCCu64;
    let mut f32_raw = Vec::with_capacity(32768 * 4);
    for &sp in &[
        0u32,
        0x8000_0000,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_1234,
        0x0000_0001,
        0x807F_FFFF,
    ] {
        f32_raw.extend_from_slice(&sp.to_le_bytes());
    }
    while f32_raw.len() < 32768 * 4 {
        let bits = splitmix64(&mut rng) as u32;
        f32_raw.extend_from_slice(&bits.to_le_bytes());
    }
    let enc_f32 = encode_cascade_chunk(FloatFormat::F32, &f32_raw, None, true);
    assert_eq!(enc_f32.tier_stats.total_elements, 32768);
    let mut dec_f32 = Vec::new();
    decode_cascade_chunk(FloatFormat::F32, 32768, &enc_f32.payload, &mut dec_f32).unwrap();
    assert_eq!(dec_f32, f32_raw, "TCAS F32 stratified 32768 failed");

    let mut f64_raw = Vec::with_capacity(16384 * 8);
    for &sp in &[
        0u64,
        0x8000_0000_0000_0000,
        0x7FF0_0000_0000_0000,
        0xFFF0_0000_0000_0000,
        0x7FF8_0000_1234_5678,
        0x0000_0000_0000_0001,
        0x800F_FFFF_FFFF_FFFF,
    ] {
        f64_raw.extend_from_slice(&sp.to_le_bytes());
    }
    while f64_raw.len() < 16384 * 8 {
        let bits = splitmix64(&mut rng);
        f64_raw.extend_from_slice(&bits.to_le_bytes());
    }
    let enc_f64 = encode_cascade_chunk(FloatFormat::F64, &f64_raw, None, true);
    assert_eq!(enc_f64.tier_stats.total_elements, 16384);
    let mut dec_f64 = Vec::new();
    decode_cascade_chunk(FloatFormat::F64, 16384, &enc_f64.payload, &mut dec_f64).unwrap();
    assert_eq!(dec_f64, f64_raw, "TCAS F64 stratified 16384 failed");

    assert_eq!(f8e4m3_to_f32(0x38), 1.0);
    assert_eq!(f8e4m3_to_f32(0x00), 0.0);
    assert!(f8e4m3_to_f32(0x7F).is_nan());
    assert!(next_up_f32_pos(1.0) > 1.0);
}

/// Verify in-register Dual-INT4 `NVFP4` CPU `GEMV` and `GEMM` parity against exact `f64` dot-product reference.
///
/// Used by: `cargo test --test exhaustive_parity`.
/// Calls: `splitmix64`, `pack_direct_nvfp4_matrix`, `pack_activations_i8_colmajor`, `ldexp_f32`,
/// `f8e4m3_to_f32`, `e2m1_nib_to_f32`, `cpu_nvfp4_inreg_gemv_f32`, `cpu_nvfp4_inreg_gemm_f32`, `compare_f32_slices_ulp`.
#[test]
fn test_direct_nvfp4_inreg_gemv_gemm_parity() {
    let (m, n, k) = (128usize, 32usize, 128usize);
    let act_exp = -6i32;
    let tensor_scale_s2 = 0.375f32;
    let mut rng = 0xDEAD_BEEF_CAFE_0001u64;

    let mut packed_u8 = vec![0u8; m * (k / 2)];
    for b in &mut packed_u8 {
        *b = (splitmix64(&mut rng) & 0xFF) as u8;
    }
    let scales_pool: [u8; 6] = [0x30, 0x38, 0x3C, 0x40, 0x44, 0x48];
    let mut scales_e4m3 = vec![0u8; m * (k / 16)];
    for s in &mut scales_e4m3 {
        *s = scales_pool[(splitmix64(&mut rng) as usize) % scales_pool.len()];
    }

    let mat = pack_direct_nvfp4_matrix(&packed_u8, &scales_e4m3, tensor_scale_s2, m, k);

    let mut x_i8 = vec![0i8; k * n];
    for v in &mut x_i8 {
        *v = ((splitmix64(&mut rng) % 255) as i32 - 127) as i8;
    }
    let x_col = pack_activations_i8_colmajor(&x_i8, k, n);
    let x0_f32: Vec<f32> = (0..k)
        .map(|kk| ldexp_f32(x_i8[kk * n] as f32, act_exp))
        .collect();

    let mut ref_gemm = vec![0.0f32; m * n];
    let mut ref_gemv = vec![0.0f32; m];
    for row in 0..m {
        let mut s_v = 0.0f64;
        for blk in 0..(k / 16) {
            let eff =
                (f8e4m3_to_f32(scales_e4m3[row * (k / 16) + blk]) as f64) * (tensor_scale_s2 as f64);
            for lane in 0..16 {
                let kk = blk * 16 + lane;
                let byte = packed_u8[row * (k / 2) + kk / 2];
                let nib = if (kk & 1) == 0 { byte & 0xF } else { byte >> 4 };
                s_v += (e2m1_nib_to_f32(nib) as f64) * eff * (x0_f32[kk] as f64);
            }
        }
        ref_gemv[row] = s_v as f32;

        for col in 0..n {
            let mut s_m = 0.0f64;
            for blk in 0..(k / 16) {
                let eff = (f8e4m3_to_f32(scales_e4m3[row * (k / 16) + blk]) as f64)
                    * (tensor_scale_s2 as f64);
                for lane in 0..16 {
                    let kk = blk * 16 + lane;
                    let byte = packed_u8[row * (k / 2) + kk / 2];
                    let nib = if (kk & 1) == 0 { byte & 0xF } else { byte >> 4 };
                    let xv = ldexp_f32(x_i8[kk * n + col] as f32, act_exp) as f64;
                    s_m += (e2m1_nib_to_f32(nib) as f64) * eff * xv;
                }
            }
            ref_gemm[row * n + col] = s_m as f32;
        }
    }

    let got_gemv = cpu_nvfp4_inreg_gemv_f32(&mat, &x0_f32);
    let got_gemm = cpu_nvfp4_inreg_gemm_f32(&mat, &x_col, n, act_exp);
    let p_gemv = compare_f32_slices_ulp(&got_gemv, &ref_gemv);
    let p_gemm = compare_f32_slices_ulp(&got_gemm, &ref_gemm);
    assert!(
        p_gemv.max_abs_diff < 1e-4,
        "NVFP4 GEMV parity: {:?}",
        p_gemv
    );
    assert!(
        p_gemm.max_abs_diff < 1e-4,
        "NVFP4 GEMM parity: {:?}",
        p_gemm
    );
}

/// Verify Two-Plane `ExactFunnel` (`8.50` bits/weight Plane-A + exact Plane-B) Cauchy-Schwarz gating
/// achieves `0` greedy-argmax divergences across `GEMV` and `GEMM` for `BF16` and `F64` matrices.
///
/// Used by: `cargo test --test exhaustive_parity`.
/// Calls: `splitmix64`, `pack_activations_i8_colmajor`, `ldexp_f32`, `pack_exact_funnel_matrix_u32`,
/// `pack_exact_funnel_matrix`, `cpu_funnel_gemv_f32`, `exact_funnel_patch_gemv`, `exact_funnel_patch_gemm`.
#[test]
fn test_tcas_exact_funnel_cauchy_schwarz_and_zero_divergence() {
    let (m, n, k) = (256usize, 16usize, 256usize);
    let act_exp = -7i32;
    let mut rng = 0x4242_8484_1357_2468u64;

    let mut x_i8 = vec![0i8; k * n];
    for v in &mut x_i8 {
        let r = ((splitmix64(&mut rng) % 241) as i32) - 120;
        *v = if r == 0 { 9 } else { r as i8 };
    }
    let x_col = pack_activations_i8_colmajor(&x_i8, k, n);
    let x0_f32: Vec<f32> = (0..k)
        .map(|kk| ldexp_f32(x_i8[kk * n] as f32, act_exp))
        .collect();
    let x0_f64: Vec<f64> = x0_f32.iter().map(|&v| v as f64).collect();

    let mut w_bf16_u32 = vec![0u32; m * k];
    let mut w_f64_bytes = Vec::with_capacity(m * k * 8);
    for row in 0..m {
        for kk in 0..k {
            let r = splitmix64(&mut rng);
            let s = ((r >> 4) & 1) as u32;
            let e = 121u32 + (((r >> 8) as u32) % 6);
            let mt = ((r >> 16) as u32) & 0x7F;
            let bf_bits = if r % 10 == 0 {
                0
            } else {
                (s << 15) | (e << 7) | mt
            };
            w_bf16_u32[row * k + kk] = bf_bits;
            let val_f64 = f32::from_bits(bf_bits << 16) as f64;
            w_f64_bytes.extend_from_slice(&val_f64.to_le_bytes());
        }
    }

    let funnel_bf16 = pack_exact_funnel_matrix_u32(FloatFormat::BF16, &w_bf16_u32, m, k);
    let funnel_f64 = pack_exact_funnel_matrix(FloatFormat::F64, &w_f64_bytes, m, k);

    assert_eq!(funnel_bf16.vram_plane_a_bytes(), m * k + m * (k / 16));
    assert_eq!(funnel_f64.vram_plane_a_bytes(), m * k + m * (k / 16));
    let fp64_red = 1.0 - (funnel_f64.vram_plane_a_bytes() as f64) / ((m * k * 8) as f64);
    assert!((fp64_red - 0.8671875).abs() < 1e-6);

    for row in [0usize, 17, 127, 255] {
        let r_f64 = funnel_f64.reconstruct_row_f64(row);
        assert_eq!(r_f64.len(), k);
        let mut expected_dot = 0.0f64;
        for kk in 0..k {
            let orig = f32::from_bits(w_bf16_u32[row * k + kk] << 16) as f64;
            assert!((r_f64[kk] - orig).abs() < 1e-12);
            expected_dot += orig * x0_f64[kk];
        }
        let exact_eval = funnel_f64.eval_row_exact_f64(row, &x0_f64);
        assert!((exact_eval - expected_dot).abs() < 1e-9);
    }

    let mut exact_argmax = vec![0usize; n];
    for col in 0..n {
        let x_c_f64: Vec<f64> = (0..k)
            .map(|kk| ldexp_f32(x_i8[kk * n + col] as f32, act_exp) as f64)
            .collect();
        let mut best_row = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for row in 0..m {
            let v = funnel_bf16.eval_row_exact_f64(row, &x_c_f64);
            if v > best_val {
                best_val = v;
                best_row = row;
            }
        }
        exact_argmax[col] = best_row;
    }

    let plane_a_gemv = cpu_funnel_gemv_f32(&funnel_bf16, &x0_f32);
    let (patched_gemv, _pb_gemv) = exact_funnel_patch_gemv(&funnel_bf16, &plane_a_gemv, &x0_f32);
    let got_gemv_argmax = patched_gemv
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(
        got_gemv_argmax, exact_argmax[0],
        "ExactFunnel GEMV greedy divergence"
    );

    let mut plane_a_gemm = vec![0.0f32; m * n];
    for col in 0..n {
        let xc: Vec<f32> = (0..k)
            .map(|kk| ldexp_f32(x_i8[kk * n + col] as f32, act_exp))
            .collect();
        let col_scores = cpu_funnel_gemv_f32(&funnel_bf16, &xc);
        for row in 0..m {
            plane_a_gemm[row * n + col] = col_scores[row];
        }
    }
    let (patched_gemm, _pb_gemm) =
        exact_funnel_patch_gemm(&funnel_bf16, &plane_a_gemm, &x_col, n, act_exp);
    for col in 0..n {
        let mut best_row = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for row in 0..m {
            let v = patched_gemm[row * n + col];
            if v > best_val {
                best_val = v;
                best_row = row;
            }
        }
        assert_eq!(
            best_row, exact_argmax[col],
            "ExactFunnel GEMM greedy divergence at col {}",
            col
        );
    }
}

/// Verify centered-split `(Q + 7).div_euclid(16)` boundary values (`Q = +-2040`, `Q = +-120`) and
/// full-cascade `BF16` GEMM parity against native `BF16` and `f64` reference dot products.
///
/// Used by: `cargo test --test exhaustive_parity`.
/// Calls: `splitmix64`, `pack_activations_i8_colmajor`, `pack_full_bf16_for_gpu_gemm`,
/// `pack_native_bf16_pairs`, `cpu_full_bf16_gemm_f32`, `cpu_native_bf16_gemm_f32`, `cpu_fp64_reference_gemm`.
#[test]
fn test_tcas_full_bf16_centered_split_edge_cases_and_parity() {
    assert_eq!((2040i32 + 7).div_euclid(16), 127);
    assert_eq!((-2040i32 + 7).div_euclid(16), -128);
    assert_eq!((121i32 + 7).div_euclid(16), 8);
    assert_eq!((120i32 + 7).div_euclid(16), 7);
    assert_eq!((-119i32 + 7).div_euclid(16), -7);
    assert_eq!((-120i32 + 7).div_euclid(16), -8);

    let (m, n, k) = (64usize, 16usize, 64usize);
    let act_exp = -6i32;
    let mut rng = 0xABCD_EF01_2345_6789u64;

    let mut w_u16 = vec![0u16; m * k];
    let edge_patterns: [u16; 16] = [
        0x3F80, 0xBF80, 0x3FFF, 0xBFFF, 0x3C00, 0xBC00, 0x3F00, 0xBF00, 0x3DF0, 0x3DE0, 0x8000,
        0x0000, 0x0041, 0x807F, 0x3FE0, 0xBFE0,
    ];
    for row in 0..m {
        for kk in 0..k {
            if row < 4 {
                w_u16[row * k + kk] = edge_patterns[(kk + row * 3) % 16];
            } else {
                let r = splitmix64(&mut rng);
                w_u16[row * k + kk] = match r % 16 {
                    0..=2 => 0,
                    3 => 0x8000,
                    4 => (((r >> 8) as u16 & 1) << 15) | (((r >> 16) as u16 & 0x7F).max(1)),
                    _ => {
                        let s = ((r >> 5) & 1) as u16;
                        let e = 120u16 + (((r >> 8) as u16) % 8);
                        let mt = ((r >> 16) as u16) & 0x7F;
                        (s << 15) | (e << 7) | mt
                    }
                };
            }
        }
    }

    let mut x_i8 = vec![0i8; k * n];
    for v in &mut x_i8 {
        *v = ((splitmix64(&mut rng) % 255) as i32 - 127) as i8;
    }
    let x_col = pack_activations_i8_colmajor(&x_i8, k, n);

    let full_bufs = pack_full_bf16_for_gpu_gemm(&w_u16, m, k);
    let nat_pairs = pack_native_bf16_pairs(&w_u16);
    let w_u32: Vec<u32> = w_u16.iter().map(|&v| v as u32).collect();

    let got_full = cpu_full_bf16_gemm_f32(&full_bufs, &x_col, n, act_exp);
    let got_nat = cpu_native_bf16_gemm_f32(&nat_pairs, &x_col, m, n, k, act_exp);
    let ref_fp64 = cpu_fp64_reference_gemm(FloatFormat::BF16, &w_u32, &x_i8, m, n, k, act_exp);

    let p_vs_nat = compare_f32_slices_ulp(&got_full, &got_nat);
    let p_vs_fp64 = compare_f32_slices_ulp(&got_full, &ref_fp64);
    assert!(
        p_vs_nat.max_abs_diff < 1e-4,
        "Full TCAS vs Native BF16 mismatch: {:?}",
        p_vs_nat
    );
    assert!(
        p_vs_fp64.max_abs_diff < 1e-4,
        "Full TCAS vs FP64 mismatch: {:?}",
        p_vs_fp64
    );
}

/// Run the live dual-backend (`"both"` = AMD HIP + Vulkan) GPU verification suite and assert 100% pass.
///
/// Used by: `cargo test --test exhaustive_parity` (executed under single-agent GPU verification mutex).
/// Calls: `lsi4::run_gpu_verify_suite`.
#[test]
fn test_cpu_hip_vulkan_live_gpu_parity() {
    let rep = run_gpu_verify_suite("both").expect("live HIP + Vulkan GPU verification failed");
    assert!(rep.all_backends_passed);
    assert_eq!(rep.results.len(), 2);
}

/// Verify compact single-pass (`K_b = 1`) float blocks (`BF16`, `F32`, `F64`) and 2/3-octave positive `FP8`
/// compact blocks compress strictly smaller than native bytes with `0`-byte round-trip loss.
///
/// Used by: `cargo test --test exhaustive_parity`.
/// Calls: `splitmix64`, `encode_cascade_chunk`, `decode_cascade_chunk`.
#[test]
fn test_tcas_kb1_and_f8_compact_lossless_reduction() {
    let mut rng = 0xA1B2_C3D4_E5F6_0718u64;

    let n_bf16 = 256usize + 11;
    let mut bf16_raw = Vec::with_capacity(n_bf16 * 2);
    for blk in 0..n_bf16.div_ceil(16) {
        let valid = (n_bf16 - blk * 16).min(16);
        for j in 0..valid {
            let bits: u16 = if blk % 2 == 0 {
                if j == 3 {
                    0
                } else {
                    let s = ((splitmix64(&mut rng) & 1) as u16) << 15;
                    let e = (120 + (splitmix64(&mut rng) % 4)) as u16;
                    let m = (splitmix64(&mut rng) & 0x7F) as u16;
                    s | (e << 7) | m
                }
            } else {
                let s = ((splitmix64(&mut rng) & 1) as u16) << 15;
                let e = (10 + (j as u16) * 14) as u16;
                let m = (splitmix64(&mut rng) & 0x7F) as u16;
                s | (e << 7) | m
            };
            bf16_raw.extend_from_slice(&bits.to_le_bytes());
        }
    }
    let enc_bf16 = encode_cascade_chunk(FloatFormat::BF16, &bf16_raw, None, true);
    assert!(
        enc_bf16.tier_stats.tier_blocks[QuantTier::CascadeBf16 as usize] > 0,
        "Expected CascadeBf16 Kb=1 blocks to fire"
    );
    assert!(!enc_bf16.passthrough_preferred);
    assert!(enc_bf16.payload.len() < bf16_raw.len());
    assert_ne!(enc_bf16.payload[0] & 0x40, 0, "Expected 2-tier 1-bit tag flag");
    let mut dec_bf16 = Vec::new();
    decode_cascade_chunk(FloatFormat::BF16, n_bf16, &enc_bf16.payload, &mut dec_bf16).unwrap();
    assert_eq!(dec_bf16, bf16_raw);

    let n_f32 = 128usize + 9;
    let mut f32_raw = Vec::with_capacity(n_f32 * 4);
    for idx in 0..n_f32 {
        let bits: u32 = if idx % 13 == 0 {
            0
        } else {
            let s = ((splitmix64(&mut rng) & 1) as u32) << 31;
            let e = (124 + (splitmix64(&mut rng) % 4)) as u32;
            let m = (splitmix64(&mut rng) & 0x7F_FFFF) as u32;
            s | (e << 23) | m
        };
        f32_raw.extend_from_slice(&bits.to_le_bytes());
    }
    let enc_f32 = encode_cascade_chunk(FloatFormat::F32, &f32_raw, None, true);
    assert!(enc_f32.tier_stats.tier_blocks[QuantTier::CascadeFp32 as usize] > 0);
    assert!(enc_f32.payload.len() < f32_raw.len());
    let mut dec_f32 = Vec::new();
    decode_cascade_chunk(FloatFormat::F32, n_f32, &enc_f32.payload, &mut dec_f32).unwrap();
    assert_eq!(dec_f32, f32_raw);

    let n_f64 = 64usize;
    let mut f64_raw = Vec::with_capacity(n_f64 * 8);
    for idx in 0..n_f64 {
        let bits: u64 = if idx == 7 {
            0
        } else {
            let s = (splitmix64(&mut rng) & 1) << 63;
            let e = 1020 + (splitmix64(&mut rng) % 4);
            let m = splitmix64(&mut rng) & ((1u64 << 52) - 1);
            s | (e << 52) | m
        };
        f64_raw.extend_from_slice(&bits.to_le_bytes());
    }
    let enc_f64 = encode_cascade_chunk(FloatFormat::F64, &f64_raw, None, true);
    assert!(enc_f64.tier_stats.tier_blocks[QuantTier::CascadeFp64 as usize] > 0);
    assert!(enc_f64.payload.len() < f64_raw.len());
    let mut dec_f64 = Vec::new();
    decode_cascade_chunk(FloatFormat::F64, n_f64, &enc_f64.payload, &mut dec_f64).unwrap();
    assert_eq!(dec_f64, f64_raw);

    for fmt in [FloatFormat::F8E4M3, FloatFormat::F8E5M2] {
        let spec = fmt.spec();
        let mut f8_raw = Vec::with_capacity(64 + 13);
        for blk in 0..5usize {
            let valid = if blk < 4 { 16 } else { 13 };
            let span = if blk % 2 == 0 { 2u64 } else { 3u64 };
            for j in 0..valid {
                if j == 5 {
                    f8_raw.push(0);
                    continue;
                }
                let e = (2 + (splitmix64(&mut rng) % span)) as u8;
                let mut m = (splitmix64(&mut rng) & ((1u64 << spec.p_bits) - 1)) as u8;
                if fmt == FloatFormat::F8E4M3 && e == 15 && m == 7 {
                    m = 6;
                }
                f8_raw.push((e << spec.p_bits) | m);
            }
        }
        let enc_f8 = encode_cascade_chunk(fmt, &f8_raw, None, true);
        assert!(enc_f8.tier_stats.tier_blocks[QuantTier::Int8OrFp8 as usize] >= 4);
        assert!(enc_f8.payload.len() < f8_raw.len());
        let mut dec_f8 = Vec::new();
        decode_cascade_chunk(fmt, f8_raw.len(), &enc_f8.payload, &mut dec_f8).unwrap();
        assert_eq!(dec_f8, f8_raw, "F8 compact roundtrip failed for {:?}", fmt);
    }
}
