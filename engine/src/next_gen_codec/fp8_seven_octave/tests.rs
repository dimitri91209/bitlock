// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unit tests for `FP8 E4M3` Seven-Octave Split-Draft encoding, decoding, and checkpoint quantization.
//!
//! Used by: `fp8_seven_octave/mod.rs` (`#[cfg(test)]`).
//! Calls: `fp8_seven_octave::{encoder, decoder, checkpoint}`, `binary_format`, `safetensors_io`.

use super::encoder::encode_one_fp8_tile;
use super::*;
use crate::next_gen_codec::binary_format::{
    ceil_div, SourceLayout, TensorDescriptorMap, TILE_COLS, TILE_ROWS,
};
use crate::next_gen_codec::quantize_model::QuantizeConfig;
use crate::next_gen_codec::safetensors_io::{LoadedSafetensors, OutputTensor};
use std::collections::BTreeMap;

#[test]
fn roundtrip_all_256_fp8_byte_patterns_and_ragged_shapes() {
    // 1. Exhaustive all 256 F8_E4M3 patterns across 17 x 67 ragged matrix.
    let m = 17usize;
    let k = 67usize;
    let mut raw = Vec::with_capacity(m * k);
    for i in 0..(m * k) {
        raw.push((i % 256) as u8);
    }
    let scale_bf16 = 0x3A99u16;
    let enc = encode_fp8_seven_octave_tensor(&raw, m, k, scale_bf16).expect("encode");
    let (dec, dm, dk, dscale) =
        decode_fp8_seven_octave_tensor(&enc.buf1_words, &enc.buf2_words).expect("decode");
    assert_eq!(dm, m);
    assert_eq!(dk, k);
    assert_eq!(dscale, scale_bf16);
    assert_eq!(dec, raw, "bit-exact round-trip mismatch on all 256 FP8 patterns");

    // 2. Realistic concentrated exponent distribution (exp in 8..12) strictly shrinks < 8 bpw.
    let m2 = 64usize;
    let k2 = 256usize;
    let mut realistic = Vec::with_capacity(m2 * k2);
    for i in 0..(m2 * k2) {
        let sgn = ((i * 7) & 1) as u8;
        let exp = (8 + (i % 5)) as u8; // 8..12
        let mant = ((i * 3) & 7) as u8;
        realistic.push((sgn << 7) | (exp << 3) | mant);
    }
    let enc2 = encode_fp8_seven_octave_tensor(&realistic, m2, k2, 0x3F80).expect("encode2");
    let (dec2, _, _, _) =
        decode_fp8_seven_octave_tensor(&enc2.buf1_words, &enc2.buf2_words).expect("decode2");
    assert_eq!(dec2, realistic);
    let compressed_bytes = (enc2.buf1_words.len() + enc2.buf2_words.len()) * 4;
    assert!(
        compressed_bytes < realistic.len(),
        "expected strict shrink: {} >= {}",
        compressed_bytes,
        realistic.len()
    );
}

#[test]
fn roundtrip_3d_fp8_moe_with_per_expert_scales() {
    let e_cnt = 5usize;
    let m = 19usize;
    let k = 70usize;
    let mut raw = Vec::with_capacity(e_cnt * m * k);
    let scales = vec![0x3967u16, 0x3985, 0x3A11, 0x3F80, 0x3800];
    for e in 0..e_cnt {
        for i in 0..(m * k) {
            raw.push(((e * 53 + i * 7) % 256) as u8);
        }
    }
    let enc = encode_fp8_seven_octave_3d_tensor(&raw, e_cnt, m, k, &scales).expect("encode 3d");
    let (dec, dm, dk, _) =
        decode_fp8_seven_octave_tensor(&enc.buf1_words, &enc.buf2_words).expect("decode 3d");
    let dec_scales = decode_fp8_expert_scales_bf16(&enc.buf1_words).expect("decode scales");
    assert_eq!(dm, m);
    assert_eq!(dk, k);
    assert_eq!(dec_scales, scales);
    assert_eq!(dec, raw);
}

#[test]
fn max_e_anchor_preserves_outlier_spikes_for_draft_and_roundtrips_exact() {
    // 32 x 128 (4 tiles): every row has 63 weights spanning exp 5..=11 and 1 outlier spike at
    // exp 15 per 64-col block. Because Draft Buffer 1 drops c == 7 to 0, row_anchor MUST stay
    // at max_e = 15 (0 largest-magnitude spikes dropped to 0, keeping graphed speculative burst
    // at ~133 tok/s instead of ~59 tok/s), while still round-tripping 100% bit-exactly.
    let m = 32usize;
    let k = 128usize;
    let mut raw = Vec::with_capacity(m * k);
    for r in 0..m {
        for c in 0..k {
            let c_blk = c & 63;
            let sgn = ((r + c) & 1) as u8;
            let (exp, mant) = if c_blk == 0 {
                (15u8, 6u8) // max finite E4M3 spike (not NaN)
            } else {
                ((5 + ((c_blk - 1) % 7)) as u8, ((r * 3 + c) & 7) as u8)
            };
            raw.push((sgn << 7) | (exp << 3) | mant);
        }
    }
    let enc = encode_fp8_seven_octave_tensor(&raw, m, k, 0x3D80).expect("encode outlier");
    let t1 = Fp8SevenOctaveBuffer1Header::WORD_COUNT;
    let anc0 = enc.buf1_words[t1];
    let anc1 = enc.buf1_words[t1 + 1];
    for r in 0..8 {
        assert_eq!((anc0 >> (r * 4)) & 0xF, 15, "row {r} anchor must preserve max_e=15");
        assert_eq!((anc1 >> (r * 4)) & 0xF, 15, "row {} anchor must preserve max_e=15", r + 8);
    }
    let (dec, dm, dk, dscale) =
        decode_fp8_seven_octave_tensor(&enc.buf1_words, &enc.buf2_words).expect("decode outlier");
    assert_eq!((dm, dk, dscale), (m, k, 0x3D80));
    assert_eq!(dec, raw, "bit-exact round-trip mismatch on outlier spike tile");
}

#[test]
fn cross_shard_native_3d_fp8_moe_weight_scale_roundtrips_exact() {
    use crate::next_gen_codec::safetensors_io::encode_aligned_safetensors_bytes;

    let base = std::path::PathBuf::from(format!(
        "/dev/shm/bitlock_ephemeral_fixer7_fp8_xshard_{}",
        std::process::id()
    ));
    let in_dir = base.join("in");
    let out_dir = base.join("out");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&in_dir).expect("create in_dir");

    let (e_cnt, m, k) = (4usize, 32usize, 128usize);
    let mut raw_w = Vec::with_capacity(e_cnt * m * k);
    for e in 0..e_cnt {
        for i in 0..(m * k) {
            let sgn = ((e + i * 3) & 1) as u8;
            let exp = (8 + ((e + i) % 4)) as u8;
            let mant = ((e * 5 + i * 7) & 7) as u8;
            raw_w.push((sgn << 7) | (exp << 3) | mant);
        }
    }
    // Distinct F32 per-expert scales that convert cleanly to BF16.
    let scales_bf16 = [0x3980u16, 0x3A20u16, 0x3B40u16, 0x3C60u16];
    let mut scales_f32_bytes = Vec::with_capacity(e_cnt * 4);
    for &sb in &scales_bf16 {
        scales_f32_bytes.extend_from_slice(&((sb as u32) << 16).to_le_bytes());
    }

    let shard0 = encode_aligned_safetensors_bytes(
        &BTreeMap::new(),
        &[OutputTensor {
            name: "model.layers.0.mlp.experts.gate_up_proj.weight".to_string(),
            dtype: "F8_E4M3".to_string(),
            shape: vec![e_cnt, m, k],
            data: raw_w.clone(),
        }],
    )
    .expect("encode shard0");
    let shard1 = encode_aligned_safetensors_bytes(
        &BTreeMap::new(),
        &[OutputTensor {
            name: "model.layers.0.mlp.experts.gate_up_proj.weight_scale".to_string(),
            dtype: "F32".to_string(),
            shape: vec![e_cnt],
            data: scales_f32_bytes,
        }],
    )
    .expect("encode shard1");
    std::fs::write(in_dir.join("model-00001-of-00002.safetensors"), shard0).unwrap();
    std::fs::write(in_dir.join("model-00002-of-00002.safetensors"), shard1).unwrap();

    assert!(is_fp8_e4m3_checkpoint(&in_dir), "native 3D FP8 checkpoint must be detected");
    let cfg = QuantizeConfig::default();
    let summary = quantize_fp8_checkpoint_dir(&in_dir, &out_dir, &cfg).expect("quantize");
    assert_eq!(summary.fused_moe_slabs, 1);

    let q0 = LoadedSafetensors::open(&out_dir.join("model-00001-of-00002.safetensors")).unwrap();
    let desc_json = q0.metadata.get("tensor_descriptors_json").expect("descriptors");
    let descs: TensorDescriptorMap = serde_json::from_str(desc_json).unwrap();
    let desc = &descs["model.layers.0.mlp.experts.gate_up_proj.weight"];
    assert_eq!(desc.source_layout, SourceLayout::Native3dExperts);
    assert_eq!(desc.orig_shape, vec![e_cnt, m, k]);

    let b1 = crate::next_gen_codec::binary_format::le_bytes_to_u32_vec(
        q0.tensor_bytes("model.layers.0.mlp.experts.gate_up_proj.weight.weight_buf1_u32")
            .unwrap(),
    )
    .unwrap();
    let b2 = crate::next_gen_codec::binary_format::le_bytes_to_u32_vec(
        q0.tensor_bytes("model.layers.0.mlp.experts.gate_up_proj.weight.weight_buf2_u32")
            .unwrap(),
    )
    .unwrap();
    let (dec_w, dm, dk, _) = decode_fp8_seven_octave_tensor(&b1, &b2).unwrap();
    let dec_scales = decode_fp8_expert_scales_bf16(&b1).unwrap();
    assert_eq!((dm, dk), (m, k));
    assert_eq!(dec_w, raw_w);
    assert_eq!(dec_scales, scales_bf16.to_vec());

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn parallel_fp8_encode_decode_matches_sequential_bit_exact() {
    // E=4, M=67 (ragged!), K=515 (ragged!) -> 4 * 5 * 9 = 180 tiles (>= FP8_PAR_TILE_THRESHOLD).
    let (e_cnt, m, k) = (4usize, 67usize, 515usize);
    let mut raw = vec![0u8; e_cnt * m * k];
    for (i, b) in raw.iter_mut().enumerate() {
        let sgn = ((i * 7) & 1) as u8;
        let exp = (7 + (i % 6)) as u8;
        let mant = ((i * 3 + 1) & 7) as u8;
        *b = if i % 97 == 0 {
            (i & 0xFF) as u8 // Mix in zeros, subnormals, and NaN codes
        } else {
            (sgn << 7) | (exp << 3) | mant
        };
    }
    let scales = vec![0x3951u16, 0x3A10, 0x3B20, 0x3F80];

    // Parallel public path.
    let t_par = std::time::Instant::now();
    let enc_par = encode_fp8_seven_octave_3d_tensor(&raw, e_cnt, m, k, &scales).expect("par enc");
    let par_enc_us = t_par.elapsed().as_micros();
    let t_dec = std::time::Instant::now();
    let (dec_par, dm, dk, _) =
        decode_fp8_seven_octave_tensor(&enc_par.buf1_words, &enc_par.buf2_words).expect("par dec");
    let par_dec_us = t_dec.elapsed().as_micros();

    // Direct sequential tile-by-tile oracle.
    let t_seq = std::time::Instant::now();
    let num_m_tiles = ceil_div(m, TILE_ROWS);
    let num_blk64 = ceil_div(k, TILE_COLS);
    let mut seq_b1_tiles = Vec::new();
    let mut seq_b2_tiles = Vec::new();
    let mut seq_off2 = Vec::new();
    let mut seq_esc = 0u64;
    for e in 0..e_cnt {
        for rt in 0..num_m_tiles {
            for blk in 0..num_blk64 {
                let (b1, b2, ec) = encode_one_fp8_tile(
                    &raw,
                    e * m * k,
                    rt * TILE_ROWS,
                    blk * TILE_COLS,
                    m,
                    k,
                );
                seq_b1_tiles.extend_from_slice(&b1);
                seq_off2.push(seq_b2_tiles.len() as u32);
                seq_b2_tiles.extend_from_slice(&b2);
                seq_esc += ec;
            }
        }
    }
    seq_off2.push(seq_b2_tiles.len() as u32);
    let seq_enc_us = t_seq.elapsed().as_micros();

    let b1_start = Fp8SevenOctaveBuffer1Header::WORD_COUNT;
    assert_eq!(
        &enc_par.buf1_words[b1_start..b1_start + seq_b1_tiles.len()],
        &seq_b1_tiles[..]
    );
    let off2_start = Fp8SevenOctaveBuffer2Header::WORD_COUNT;
    assert_eq!(
        &enc_par.buf2_words[off2_start..off2_start + seq_off2.len()],
        &seq_off2[..]
    );
    let b2_start = off2_start + seq_off2.len();
    assert_eq!(
        &enc_par.buf2_words[b2_start..b2_start + seq_b2_tiles.len()],
        &seq_b2_tiles[..]
    );
    assert_eq!(enc_par.total_escapes as u64, seq_esc);
    assert_eq!((dm, dk), (m, k));
    assert_eq!(dec_par, raw);
    eprintln!(
        "fp8_seven_octave MT check (180 tiles): seq_enc={}us par_enc={}us par_dec={}us",
        seq_enc_us, par_enc_us, par_dec_us
    );
}
