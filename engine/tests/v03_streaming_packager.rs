// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Comprehensive integration tests for v0.3 dual-dispatch `.lsi4` streaming and `.safetensors`-packed
//! (`quant_method: "lsi4"`) checkpoint packaging across all 8 input/output data-type families,
//! individual `--disable-*` filters, companion/`GPTQ`/`AWQ`/`NVFP4`/`FP8` preservation, strict end-of-file
//! checks, 8-byte alignment, multi-shard `CRC32C`/`SHA-256` indices, adaptive `--mem-max`, and 16-row multi-chunking.
//!
//! Used by: Cargo integration test target `v03_streaming_packager`.
//! Calls: `common::{EphemeralTestDir, build_all_8_families_tensors, f32_to_bf16_bits,
//! f32_to_e4m3fn_signed_byte_rne, f32_to_f16_bits, u8_bytes_from_f32_fn, write_safetensors_file}`,
//! `lsi4::model_packager`, `lsi4::runtime_exec`, and `lsi4::stream`.

mod common;

use common::{
    build_all_8_families_tensors, f32_to_bf16_bits,
    f32_to_e4m3fn_signed_byte_rne as f32_to_e4m3_byte, f32_to_f16_bits, u8_bytes_from_f32_fn,
    write_safetensors_file, EphemeralTestDir,
};
use lsi4::model_packager::{
    dequantize_auto, inspect_auto, quantize_model_streaming, verify_auto, ModelOutputFormat,
    QuantizeModelOpts,
};
use lsi4::runtime_exec::{
    lsi4_linear_exec_bf16, lsi4_model_close, lsi4_model_open, lsi4_tensor_lookup,
    Lsi4RuntimeOpts, LSI4_BACKEND_CPU, LSI4_MEM_ALL_HOST,
};
use lsi4::stream::{
    classify_tensor_role, dequantize_lsi4_streaming, detect_all_companions,
    ensure_rlimit_nofile_4096, inspect_lsi4_streaming, parse_disabled_dtypes_csv,
    parse_safetensors_header, parse_v3_payload_directory, quantize_safetensors_streaming,
    quantize_safetensors_streaming_v3, verify_lsi4_against_safetensors, Lsi4V3StreamOpts,
    MemBudget, MmapLsi4File, TensorMeta, TensorRole, TensorRuntimeDesc, CODEC_BITLOCK_V3,
    DESC_FLAG_HAS_INPUT_SCALE, DESC_FLAG_HAS_SCALE2, DESC_FLAG_IS_MULTI_CHUNK_PLANES, DISABLE_BF16,
    DISABLE_DENSE_INT4, DISABLE_F64, DISABLE_FP16, DISABLE_FP32, DISABLE_FP4, DISABLE_FP8,
    DISABLE_INT4, DISABLE_INT8, DISABLE_SPARSE_INT4, DTYPE_CODE_U4_PACKED, LSI4_END_MAGIC,
    LSI4_FLAG_COMPACT_HEADER, LSI4_FLAG_PASSTHROUGH_SHARD, LSI4_MAGIC, LSI4_V3_END_MAGIC,
    LSI4_V3_MAGIC, MULTI_CHUNK_MAGIC, PLANE_FLAG_PLANE_B, PLANE_TIER_ROW_ENVELOPE,
    PLANE_TIER_SIMHASH,
};
use serde_json::{json, Value};
use std::ffi::{c_void, CString};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::process::{Command, Stdio};

/// Verify v0.2 (`LSI4\x02`) and v0.3 (`LSI4\x03`) dual-dispatch `.lsi4` container streaming and
/// strict end-of-file rejection when trailing garbage bytes follow `LSI4END\x03`.
///
/// Used by: `cargo test --test v03_streaming_packager`.
/// Calls: `EphemeralTestDir::new`, `build_all_8_families_tensors`, `write_safetensors_file`,
/// `quantize_safetensors_streaming`, `quantize_safetensors_streaming_v3`, `MmapLsi4File::open`.
#[test]
fn test_v3_dual_dispatch_and_strict_eof() {
    let dir = EphemeralTestDir::new("dual_dispatch_strict_eof");
    let raw = build_all_8_families_tensors();
    let borrowed: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = raw
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    let orig_st = dir.join("orig.safetensors");
    write_safetensors_file(&orig_st, Some(json!({"format": "pt"})), &borrowed);

    // 1) v0.2 container check
    let out_v2 = dir.join("out_v2.lsi4");
    let sum_v2 = quantize_safetensors_streaming(
        orig_st.to_str().unwrap(),
        out_v2.to_str().unwrap(),
        true,
        4096,
        None,
    )
    .unwrap();
    assert_eq!(sum_v2.format_version, "LSI4v2");
    assert!(sum_v2.bit_exact_match);
    let mut magic_v2 = [0u8; 8];
    File::open(&out_v2).unwrap().read_exact(&mut magic_v2).unwrap();
    assert_eq!(&magic_v2, LSI4_MAGIC);

    // 2) v0.3 container check
    let out_v3 = dir.join("out_v3.lsi4");
    let opts_v3 = Lsi4V3StreamOpts {
        mem_max: "auto".to_string(),
        bitwise_strict: true,
        accuracy_mode: 0,
        disabled_dtypes_mask: 0,
        ..Default::default()
    };
    let sum_v3 = quantize_safetensors_streaming_v3(
        orig_st.to_str().unwrap(),
        out_v3.to_str().unwrap(),
        &opts_v3,
    )
    .unwrap();
    assert_eq!(sum_v3.format_version, "LSI4v3");
    assert!(sum_v3.bit_exact_match);
    let mut f3 = File::open(&out_v3).unwrap();
    let mut magic_v3 = [0u8; 8];
    f3.read_exact(&mut magic_v3).unwrap();
    assert_eq!(&magic_v3, LSI4_V3_MAGIC);
    let len_v3 = f3.seek(SeekFrom::End(0)).unwrap();
    f3.seek(SeekFrom::Start(len_v3 - 8)).unwrap();
    let mut end_v3 = [0u8; 8];
    f3.read_exact(&mut end_v3).unwrap();
    assert_eq!(&end_v3, LSI4_V3_END_MAGIC);
    let mut f2 = File::open(&out_v2).unwrap();
    let len_v2 = f2.seek(SeekFrom::End(0)).unwrap();
    f2.seek(SeekFrom::Start(len_v2 - 8)).unwrap();
    let mut end_v2 = [0u8; 8];
    f2.read_exact(&mut end_v2).unwrap();
    assert_eq!(&end_v2, LSI4_END_MAGIC);

    // Verify mmap 8B alignment on v0.3
    let mm = MmapLsi4File::open(out_v3.to_str().unwrap()).unwrap();
    assert!(mm.is_v3());
    assert!(!mm.runtime_descs().is_empty());
    for (idx, fe) in mm.footer_entries().iter().enumerate() {
        assert_eq!(fe.file_offset % 8, 0, "chunk {} offset not 8B aligned", idx);
    }

    // Both v0.2 and v0.3 dispatch transparently via stream & auto readers
    let ver_v2 = verify_lsi4_against_safetensors(out_v2.to_str().unwrap(), orig_st.to_str().unwrap(), true).unwrap();
    let ver_v3 = verify_lsi4_against_safetensors(out_v3.to_str().unwrap(), orig_st.to_str().unwrap(), true).unwrap();
    assert!(ver_v2.bit_exact_match);
    assert!(ver_v3.bit_exact_match);

    let deq_v2 = dir.join("deq_v2.safetensors");
    let deq_v3 = dir.join("deq_v3.safetensors");
    let dq2 = dequantize_lsi4_streaming(out_v2.to_str().unwrap(), deq_v2.to_str().unwrap()).unwrap();
    let dq3 = dequantize_lsi4_streaming(out_v3.to_str().unwrap(), deq_v3.to_str().unwrap()).unwrap();
    assert!(dq2.sha256_verified && dq2.bit_exact_match);
    assert!(dq3.sha256_verified && dq3.bit_exact_match);

    // Strict-EOF rejection: append 1 trailing garbage byte to v0.3 and verify BOTH dequantize and verify reject it!
    let corrupt_v3 = dir.join("corrupt_v3.lsi4");
    fs::copy(&out_v3, &corrupt_v3).unwrap();
    OpenOptions::new()
        .append(true)
        .open(&corrupt_v3)
        .unwrap()
        .write_all(&[0xABu8])
        .unwrap();
    let err_verify = verify_lsi4_against_safetensors(
        corrupt_v3.to_str().unwrap(),
        orig_st.to_str().unwrap(),
        false,
    );
    assert!(err_verify.is_err(), "LSI4v3 must reject trailing EOF bytes on verify");
    let err_deq = dequantize_lsi4_streaming(corrupt_v3.to_str().unwrap(), dir.join("bad.safetensors").to_str().unwrap());
    assert!(err_deq.is_err(), "LSI4v3 must reject trailing EOF bytes on dequantize");
}

/// Verify lossless round-trip across all 8 input/output dtype families in both `.safetensors` and `.lsi4` formats.
///
/// Used by: `cargo test --test v03_streaming_packager`.
/// Calls: `EphemeralTestDir::new`, `build_all_8_families_tensors`, `quantize_model_streaming`, `verify_auto`, `dequantize_auto`.
#[test]
fn test_all_8_families_roundtrip_both_formats() {
    let dir = EphemeralTestDir::new("all8_both");
    let raw = build_all_8_families_tensors();
    let borrowed: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = raw
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    let in_st = dir.join("model.safetensors");
    write_safetensors_file(&in_st, Some(json!({"format": "pt", "custom_k": "val"})), &borrowed);
    let orig_len = fs::metadata(&in_st).unwrap().len();

    for &(strict_bits, fmt, tag) in &[
        (false, ModelOutputFormat::Safetensors, "st_canonical"),
        (true, ModelOutputFormat::Safetensors, "st_bitwise"),
        (false, ModelOutputFormat::Lsi4, "lsi4_canonical"),
        (true, ModelOutputFormat::Lsi4, "lsi4_bitwise"),
    ] {
        let out_p = match fmt {
            ModelOutputFormat::Safetensors => dir.join(format!("{}.safetensors", tag)),
            ModelOutputFormat::Lsi4 => dir.join(format!("{}.lsi4", tag)),
            ModelOutputFormat::Both => unreachable!(),
        };
        let opts = QuantizeModelOpts {
            input: in_st.to_string_lossy().to_string(),
            output: out_p.to_string_lossy().to_string(),
            format: fmt,
            mem_max: "auto".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: strict_bits,
            accuracy_mode: 0,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        };
        let summary = quantize_model_streaming(&opts).unwrap();
        assert!(summary.num_tensors_quantized > 0, "{} expected >= 1 quantized tensor", tag);
        assert!(summary.all_shards_le_native, "{} expected all_shards_le_native", tag);
        assert!(summary.shards[0].size_le_native, "{} shard size <= native", tag);
        if strict_bits {
            assert!(summary.bitwise_strict, "{} expected bitwise_strict", tag);
            assert_eq!(summary.shards[0].orig_sha256, summary.shards[0].recon_expected_sha256);
        }

        if fmt == ModelOutputFormat::Safetensors {
            let new_len = fs::metadata(&out_p).unwrap().len();
            assert!(new_len <= orig_len, "{} size invariant {} > {}", tag, new_len, orig_len);

            // Check `.lsi4_desc` 64B validity and 8B file-offset alignment
            let mut f = File::open(&out_p).unwrap();
            let mut hl = [0u8; 8];
            f.read_exact(&mut hl).unwrap();
            let hlen = u64::from_le_bytes(hl) as usize;
            let mut hb = vec![0u8; hlen];
            f.read_exact(&mut hb).unwrap();
            let (metas, meta_v) = parse_safetensors_header(&hb).unwrap();
            let m_obj = meta_v.as_ref().unwrap().as_object().unwrap();
            assert_eq!(m_obj.get("lsi4_format_version").and_then(|v| v.as_str()), Some("0.3"));
            assert_eq!(m_obj.get("custom_k").and_then(|v| v.as_str()), Some("val"));

            let base = 8u64 + hlen as u64;
            let mut has_desc = false;
            for t in &metas {
                if t.name.ends_with(".lsi4_desc") {
                    has_desc = true;
                    assert_eq!(t.byte_len(), 64);
                    assert_eq!((base + t.data_start) % 8, 0);
                    let mut db = [0u8; 64];
                    f.seek(SeekFrom::Start(base + t.data_start)).unwrap();
                    f.read_exact(&mut db).unwrap();
                    let _ = TensorRuntimeDesc::from_bytes(&db).unwrap();
                } else if t.name.ends_with(".lsi4_planes") {
                    assert_eq!((base + t.data_start) % 8, 0);
                }
            }
            assert!(has_desc, "{} produced zero .lsi4_desc tensors", tag);
            // Companion scales remain standalone in shard
            assert!(metas.iter().any(|t| t.name == "model.layers.0.fp4_proj.weight_scale"));
            assert!(metas.iter().any(|t| t.name == "model.layers.0.gptq_proj.scales"));
            assert!(metas.iter().any(|t| t.name == "model.layers.0.gptq_proj.qzeros"));
            assert!(metas.iter().any(|t| t.name == "model.layers.0.fp8_e4_proj.weight_scale_inv"));
        }

        // Format-agnostic verify, inspect, dequantize
        let ver_v = verify_auto(
            out_p.to_str().unwrap(),
            in_st.to_str().unwrap(),
            true,
        )
        .unwrap();
        assert!(ver_v["outcome_lossless_match"].as_bool().unwrap());
        if strict_bits {
            assert!(ver_v["bit_exact_match"].as_bool().unwrap());
        }

        let insp_v = inspect_auto(out_p.to_str().unwrap()).unwrap();
        assert_eq!(insp_v["aligned_8byte_payloads"].as_bool(), Some(true));

        let deq_p = dir.join(format!("{}_deq.safetensors", tag));
        let deq_v = dequantize_auto(out_p.to_str().unwrap(), deq_p.to_str().unwrap()).unwrap();
        assert_eq!(deq_v["sha256_verified"].as_bool(), Some(true));
        if strict_bits {
            assert_eq!(fs::read(&deq_p).unwrap(), fs::read(&in_st).unwrap());
        }
    }
}

/// Verify individual `--disable-*` filters across `.safetensors` and `.lsi4` formats preserve exact round-trip.
///
/// Used by: `cargo test --test v03_streaming_packager`.
/// Calls: `EphemeralTestDir::new`, `build_all_8_families_tensors`, `quantize_model_streaming`, `verify_auto`, `dequantize_auto`.
#[test]
fn test_individual_dtype_disable_filters_both_formats() {
    let dir = EphemeralTestDir::new("disable_filters");
    let raw = build_all_8_families_tensors();
    let borrowed: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = raw
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    let in_st = dir.join("model.safetensors");
    write_safetensors_file(&in_st, None, &borrowed);

    let cases: [(&str, u32); 11] = [
        ("fp4", DISABLE_FP4),
        ("sparse_int4", DISABLE_SPARSE_INT4),
        ("dense_int4", DISABLE_DENSE_INT4),
        ("int4", DISABLE_INT4),
        ("fp8", DISABLE_FP8),
        ("int8", DISABLE_INT8),
        ("bf16", DISABLE_BF16),
        ("fp16", DISABLE_FP16),
        ("fp32", DISABLE_FP32),
        ("f64", DISABLE_F64),
        ("combo", DISABLE_SPARSE_INT4 | DISABLE_FP8 | DISABLE_BF16),
    ];

    for (label, mask) in cases {
        for &(fmt, ext) in &[
            (ModelOutputFormat::Safetensors, "safetensors"),
            (ModelOutputFormat::Lsi4, "lsi4"),
        ] {
            let out_p = dir.join(format!("{}.{}", label, ext));
            let opts = QuantizeModelOpts {
                input: in_st.to_string_lossy().to_string(),
                output: out_p.to_string_lossy().to_string(),
                format: fmt,
                mem_max: "auto".to_string(),
                vram_max: "auto".to_string(),
                bitwise_strict: false,
                accuracy_mode: 0,
                disabled_dtypes_mask: mask,
                max_tensors: None,
            };
            let sum = quantize_model_streaming(&opts).unwrap();
            assert!(sum.all_shards_le_native, "size violation for {} ({})", label, ext);
            assert_eq!(sum.disabled_dtypes_mask, mask);
            if fmt == ModelOutputFormat::Safetensors {
                assert!(
                    fs::metadata(&out_p).unwrap().len() <= fs::metadata(&in_st).unwrap().len(),
                    "size violation for {} ({})",
                    label,
                    ext
                );
            }
            // `verify_auto` validates EVERY plane in CODEC_BITLOCK_V3 against `DisabledDtypesMask`!
            let ver = verify_auto(out_p.to_str().unwrap(), in_st.to_str().unwrap(), true).unwrap();
            assert_eq!(ver["outcome_lossless_match"].as_bool(), Some(true));

            // Also test dequantize round-trip
            let dq_p = dir.join(format!("{}_{}_deq.safetensors", label, ext));
            let dq = dequantize_auto(out_p.to_str().unwrap(), dq_p.to_str().unwrap()).unwrap();
            assert_eq!(dq["sha256_verified"].as_bool(), Some(true));
        }
    }

    // Verify `sparse-int4`, `dense-int4`, and `fp4` decoupling:
    // - `--disable-sparse-int4` forbids T1 sparse while keeping T2 dense active.
    let ins_no_sparse = inspect_lsi4_streaming(dir.join("sparse_int4.lsi4").to_str().unwrap()).unwrap();
    assert_eq!(ins_no_sparse.quant_tiers.tier_blocks[1], 0, "T1 sparse must be 0 when disabled");
    assert!(ins_no_sparse.quant_tiers.tier_blocks[2] > 0, "T2 dense/fp4 must still work when only sparse-int4 disabled");

    // - `--disable-dense-int4` keeps T1 sparse active and emits 0 DenseInt4 (`I4`/`U4`) planes while FP4 remains allowed.
    let ins_no_dense = inspect_lsi4_streaming(dir.join("dense_int4.lsi4").to_str().unwrap()).unwrap();
    assert!(ins_no_dense.quant_tiers.tier_blocks[1] > 0, "T1 sparse must still work when only dense-int4 disabled");

    // - `--disable-dense-int4` + `--disable-fp4` forces bucket 2 (`T2` + `DIRECT_NVFP4`) to 0 while keeping T1 sparse active!
    let no_dense_or_fp4 = dir.join("no_dense_or_fp4.lsi4");
    let opts_ndf = QuantizeModelOpts {
        input: in_st.to_string_lossy().to_string(),
        output: no_dense_or_fp4.to_string_lossy().to_string(),
        format: ModelOutputFormat::Lsi4,
        mem_max: "auto".to_string(),
        vram_max: "auto".to_string(),
        bitwise_strict: false,
        accuracy_mode: 0,
        disabled_dtypes_mask: DISABLE_DENSE_INT4 | DISABLE_FP4,
        max_tensors: None,
    };
    quantize_model_streaming(&opts_ndf).unwrap();
    verify_auto(no_dense_or_fp4.to_str().unwrap(), in_st.to_str().unwrap(), true).unwrap();
    let ins_ndf = inspect_lsi4_streaming(no_dense_or_fp4.to_str().unwrap()).unwrap();
    assert_eq!(ins_ndf.quant_tiers.tier_blocks[2], 0, "T2 dense+fp4 must be 0 when both disabled");
    assert!(ins_ndf.quant_tiers.tier_blocks[1] > 0, "T1 sparse must stay active when dense-int4+fp4 disabled");

    // - 100% 2:4-sparse Nvfp4 (`[0x9, 0x5, 0, 0]` = -0.5, +3.0) under `--disable-fp4` must remain verbatim native Nvfp4 Passthrough!
    let sparse_fp4_st = dir.join("sparse_fp4_orig.safetensors");
    let mut sparse_fp4_bytes = vec![0u8; 16 * 32];
    for pair in sparse_fp4_bytes.chunks_exact_mut(2) {
        pair[0] = 0x59;
        pair[1] = 0x00;
    }
    let sparse_ws = vec![0x38u8; 16 * 4];
    write_safetensors_file(
        &sparse_fp4_st,
        None,
        &[
            ("model.layers.0.sparse_fp4.weight", "U8", vec![16, 32], sparse_fp4_bytes),
            ("model.layers.0.sparse_fp4.weight_scale", "F8_E4M3", vec![16, 4], sparse_ws),
        ],
    );
    for &(fmt, name) in &[(ModelOutputFormat::Safetensors, "sp_fp4_dis.safetensors"), (ModelOutputFormat::Lsi4, "sp_fp4_dis.lsi4")] {
        let out_p = dir.join(name);
        let o = QuantizeModelOpts {
            input: sparse_fp4_st.to_string_lossy().to_string(),
            output: out_p.to_string_lossy().to_string(),
            format: fmt,
            mem_max: "auto".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: true,
            accuracy_mode: 0,
            disabled_dtypes_mask: DISABLE_FP4,
            max_tensors: None,
        };
        let s = quantize_model_streaming(&o).unwrap();
        if fmt == ModelOutputFormat::Safetensors {
            assert_eq!(
                s.num_tensors_quantized, 0,
                "sparse Nvfp4 under --disable-fp4 must not emit T1 quantized planes in safetensors"
            );
        } else {
            let ins_sp = inspect_lsi4_streaming(out_p.to_str().unwrap()).unwrap();
            assert_eq!(
                ins_sp.quant_tiers.tier_blocks[..7],
                [0u64; 7],
                "sparse Nvfp4 under --disable-fp4 must keep 0 blocks in T0..T6 on .lsi4"
            );
        }
        verify_auto(out_p.to_str().unwrap(), sparse_fp4_st.to_str().unwrap(), true).unwrap();
        let dq = dir.join(format!("dq_{}", name));
        dequantize_auto(out_p.to_str().unwrap(), dq.to_str().unwrap()).unwrap();
        assert_eq!(fs::read(&dq).unwrap(), fs::read(&sparse_fp4_st).unwrap());
    }
}

/// Verify multi-shard directory packaging, `RLIMIT_NOFILE >= 4096`, `model.lsi4.index.json` `CRC32C`/`SHA-256`,
/// and tokenizer/chat-template sidecar copying.
///
/// Used by: `cargo test --test v03_streaming_packager`.
/// Calls: `ensure_rlimit_nofile_4096`, `EphemeralTestDir::new`, `quantize_model_streaming`, `verify_auto`, `dequantize_auto`.
#[test]
fn test_multi_shard_directory_index_crc32c_sha256_and_sidecars() {
    let rlim = ensure_rlimit_nofile_4096();
    assert!(rlim >= 256, "RLIMIT_NOFILE query failed cleanly");

    let dir = EphemeralTestDir::new("multishard_hf");
    let src_dir = dir.join("src");
    let out_dir = dir.join("out_both");
    let deq_dir = dir.join("deq");
    fs::create_dir_all(&src_dir).unwrap();

    let all = build_all_8_families_tensors();
    let split = all.len() / 2;
    let s1_t: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = all[..split]
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    let s2_t: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = all[split..]
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();

    let s1_name = "model-00001-of-00002.safetensors";
    let s2_name = "model-00002-of-00002.safetensors";
    write_safetensors_file(&src_dir.join(s1_name), Some(json!({"format": "pt"})), &s1_t);
    write_safetensors_file(&src_dir.join(s2_name), Some(json!({"format": "pt"})), &s2_t);

    let mut wmap = serde_json::Map::new();
    let mut tot_payload = 0u64;
    for (n, _, _, b) in &all[..split] {
        wmap.insert(n.clone(), Value::String(s1_name.to_string()));
        tot_payload += b.len() as u64;
    }
    for (n, _, _, b) in &all[split..] {
        wmap.insert(n.clone(), Value::String(s2_name.to_string()));
        tot_payload += b.len() as u64;
    }
    fs::write(
        src_dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&json!({
            "metadata": {"total_size": tot_payload},
            "weight_map": wmap
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        src_dir.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "architectures": ["LlamaForCausalLM"],
            "tie_word_embeddings": true,
            "hidden_size": 64
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(src_dir.join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();
    fs::write(src_dir.join("tokenizer_config.json"), r#"{"model_max_length":32768}"#).unwrap();
    fs::write(src_dir.join("chat_template.jinja"), "{{ messages }}").unwrap();
    fs::write(src_dir.join("generation_config.json"), r#"{"do_sample":false}"#).unwrap();

    let opts = QuantizeModelOpts {
        input: src_dir.to_string_lossy().to_string(),
        output: out_dir.to_string_lossy().to_string(),
        format: ModelOutputFormat::Both,
        mem_max: "auto".to_string(),
        vram_max: "auto".to_string(),
        bitwise_strict: true,
        accuracy_mode: 0,
        disabled_dtypes_mask: DISABLE_FP16,
        max_tensors: None,
    };
    let summary = quantize_model_streaming(&opts).unwrap();
    assert_eq!(summary.num_shards, 2);
    assert!(summary.all_shards_le_native);
    assert!(summary.bitwise_strict);
    assert!(summary.output_total_bytes <= summary.orig_total_bytes * 2 || matches!(opts.format, ModelOutputFormat::Both));

    // Verify outputs & sidecars
    assert!(out_dir.join(s1_name).exists());
    assert!(out_dir.join(s2_name).exists());
    assert!(out_dir.join("model-00001-of-00002.lsi4").exists());
    assert!(out_dir.join("model-00002-of-00002.lsi4").exists());
    assert_eq!(fs::read_to_string(out_dir.join("chat_template.jinja")).unwrap(), "{{ messages }}");
    assert!(out_dir.join("tokenizer.json").exists());
    assert!(out_dir.join("generation_config.json").exists());

    let cfg: Value = serde_json::from_str(&fs::read_to_string(out_dir.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg["quantization_config"]["quant_method"], "lsi4");
    assert_eq!(cfg["quantization_config"]["disabled_dtypes"], json!(["fp16"]));
    assert!(cfg["quantization_config"]["modules_to_not_convert"].as_array().unwrap().iter().any(|v| v == "model.layers.0.input_layernorm"));

    let st_idx: Value = serde_json::from_str(&fs::read_to_string(out_dir.join("model.safetensors.index.json")).unwrap()).unwrap();
    assert!(st_idx["weight_map"].as_object().unwrap().keys().any(|k| k.ends_with(".lsi4_desc")));

    let lsi4_idx: Value = serde_json::from_str(&fs::read_to_string(out_dir.join("model.lsi4.index.json")).unwrap()).unwrap();
    assert_eq!(lsi4_idx["quant_method"], "lsi4");
    assert_eq!(lsi4_idx["model_hash_crc32c"], json!(summary.model_hash_crc32c));
    assert_eq!(lsi4_idx["model_sha256"], json!(summary.model_sha256));
    assert!(lsi4_idx["shards"].as_array().unwrap().len() == 2);

    // Full directory verify & dequantize
    let ver = verify_auto(out_dir.to_str().unwrap(), src_dir.to_str().unwrap(), true).unwrap();
    assert_eq!(ver["bit_exact_match"].as_bool(), Some(true));
    let deq = dequantize_auto(out_dir.to_str().unwrap(), deq_dir.to_str().unwrap()).unwrap();
    assert_eq!(deq["bit_exact_match"].as_bool(), Some(true));
    assert_eq!(fs::read(deq_dir.join(s1_name)).unwrap(), fs::read(src_dir.join(s1_name)).unwrap());
    assert_eq!(fs::read(deq_dir.join(s2_name)).unwrap(), fs::read(src_dir.join(s2_name)).unwrap());
}

/// Verify `MemBudget::resolve` scaling (`512M`..`60G`) and 16-row-aligned `L3MC` multi-chunk streaming.
///
/// Used by: `cargo test --test v03_streaming_packager`.
/// Calls: `MemBudget::resolve`, `EphemeralTestDir::new`, `quantize_model_streaming`, `verify_auto`.
#[test]
fn test_adaptive_mem_budget_and_multichunk_16row_tiling() {
    let auto_b = MemBudget::resolve("auto").unwrap();
    assert!(auto_b.limit_bytes >= 16 * 1024 * 1024);
    assert!(auto_b.limit_bytes <= 12 * 1024 * 1024 * 1024);
    if auto_b.cgroup_memory_max_bytes.is_none() && auto_b.mem_available_bytes.unwrap_or(0) >= 32 * 1024 * 1024 * 1024 {
        assert!(auto_b.limit_bytes > 2 * 1024 * 1024 * 1024, "auto must scale above old 2G cap when RAM available");
    }
    assert_eq!(auto_b.chunk_rows_for_shape(256, 4096) % 16, 0);

    // Check `LSI4_MAX_MEMORY` / `LSI4_MEM_MAX` env overrides vs explicit spec
    let prev_mm = std::env::var("LSI4_MAX_MEMORY").ok();
    let prev_legacy = std::env::var("LSI4_MEM_MAX").ok();
    std::env::set_var("LSI4_MEM_MAX", "256M");
    std::env::set_var("LSI4_MAX_MEMORY", "512M");
    let env_b = MemBudget::resolve("auto").unwrap();
    assert_eq!(env_b.spec, "512M");
    assert!(env_b.limit_bytes <= 512 * 1024 * 1024);
    let exp_b = MemBudget::resolve("1G").unwrap();
    assert_eq!(exp_b.spec, "1G");
    if let Some(v) = prev_mm { std::env::set_var("LSI4_MAX_MEMORY", v); } else { std::env::remove_var("LSI4_MAX_MEMORY"); }
    if let Some(v) = prev_legacy { std::env::set_var("LSI4_MEM_MAX", v); } else { std::env::remove_var("LSI4_MEM_MAX"); }

    let tight_b = MemBudget::resolve("8M").unwrap();
    assert_eq!(tight_b.target_chunk_bytes, 1024 * 1024);
    // 256 rows * 16384 bytes/row = 4 MiB tensor -> chunk_rows = 64 (multiple of 16, 4 chunks)
    let cr = tight_b.chunk_rows_for_shape(256, 16384);
    assert_eq!(cr % 16, 0);
    assert_eq!(cr, 64);

    // Verify #399 / #431 scaling deterministically across all 3 tiers + live MemBudget::resolve
    assert_eq!(MemBudget::compute_target_chunk_bytes(8 * 1024 * 1024), 1024 * 1024);
    assert_eq!(MemBudget::compute_target_chunk_bytes(64 * 1024 * 1024), 4 * 1024 * 1024);
    assert_eq!(MemBudget::compute_target_chunk_bytes(512 * 1024 * 1024), 32 * 1024 * 1024);
    assert_eq!(MemBudget::compute_target_chunk_bytes(4 * 1024 * 1024 * 1024), 256 * 1024 * 1024);
    assert_eq!(MemBudget::compute_target_chunk_bytes(12 * 1024 * 1024 * 1024), 3 * 1024 * 1024 * 1024);
    assert_eq!(MemBudget::compute_target_chunk_bytes(32 * 1024 * 1024 * 1024), 8 * 1024 * 1024 * 1024);
    assert_eq!(MemBudget::compute_target_chunk_bytes(60 * 1024 * 1024 * 1024), 15 * 1024 * 1024 * 1024);
    assert_eq!(MemBudget::compute_target_chunk_bytes(64 * 1024 * 1024 * 1024), 16 * 1024 * 1024 * 1024);
    assert_eq!(MemBudget::compute_target_chunk_bytes(128 * 1024 * 1024 * 1024), 16 * 1024 * 1024 * 1024);

    let b_512m = MemBudget::resolve("512M").unwrap();
    assert!(b_512m.target_chunk_bytes <= 512 * 1024 * 1024);
    if b_512m.cgroup_memory_max_bytes.unwrap_or(u64::MAX) >= 1024 * 1024 * 1024 {
        assert_eq!(b_512m.target_chunk_bytes, 32 * 1024 * 1024);
        // 151936 x 4096 B (593.5 MiB lm_head) splits into multi-chunks under 512M
        assert!(b_512m.chunk_rows_for_shape(151_936, 4096) < 151_936);
    }
    let b_4g = MemBudget::resolve("4G").unwrap();
    assert!(b_4g.target_chunk_bytes <= 512 * 1024 * 1024);
    if b_4g.cgroup_memory_max_bytes.unwrap_or(u64::MAX) >= 6 * 1024 * 1024 * 1024 {
        assert_eq!(b_4g.target_chunk_bytes, 256 * 1024 * 1024);
    }
    let b_12g = MemBudget::resolve("12G").unwrap();
    if b_12g.cgroup_memory_max_bytes.is_none() {
        assert_eq!(b_12g.target_chunk_bytes, 3 * 1024 * 1024 * 1024);
    } else if b_12g.cgroup_memory_max_bytes == Some(12 * 1024 * 1024 * 1024) {
        // Under systemd-run MemoryMax=12G (75% cgroup clamp = 9 GiB -> 9 GiB / 4 = 2304 MiB)
        assert_eq!(b_12g.target_chunk_bytes, 2304 * 1024 * 1024);
    }
    let b_60g = MemBudget::resolve("60G").unwrap();
    if b_60g.cgroup_memory_max_bytes.is_none() {
        assert_eq!(b_60g.limit_bytes, 60 * 1024 * 1024 * 1024);
        assert_eq!(b_60g.target_chunk_bytes, 15 * 1024 * 1024 * 1024);
    } else if b_60g.cgroup_memory_max_bytes == Some(60 * 1024 * 1024 * 1024) {
        // Under systemd-run MemoryMax=60G (75% cgroup clamp = 45 GiB -> 45 GiB / 4 = 11520 MiB)
        assert_eq!(b_60g.limit_bytes, 45 * 1024 * 1024 * 1024);
        assert_eq!(b_60g.target_chunk_bytes, 11520 * 1024 * 1024);
    }
    if b_12g.cgroup_memory_max_bytes.unwrap_or(u64::MAX) >= 12 * 1024 * 1024 * 1024 {
        // 622 MB..1.24 GB lm_head ([151936, 4096] FP32 / [151936, 8192] BF16 = 1.18 GiB) stays single-chunk!
        assert_eq!(b_12g.chunk_rows_for_shape(151_936, 8192), 151_936);
    }

    let dir = EphemeralTestDir::new("multichunk_streaming");
    // Build a 256 x 4096 F32 tensor = 4.0 MiB (> 1.0 MiB chunk target at --mem-max 8M => 4 chunks!)
    let rows = 256usize;
    let cols = 4096usize;
    let mut big_f32 = Vec::with_capacity(rows * cols * 4);
    for r in 0..rows {
        for c in 0..cols {
            let v: f32 = if r < 128 {
                0.0
            } else if c % 2 == 0 {
                ((r % 7) + 1) as f32
            } else {
                0.0
            };
            big_f32.extend_from_slice(&v.to_le_bytes());
        }
    }
    let in_st = dir.join("big.safetensors");
    write_safetensors_file(
        &in_st,
        None,
        &[("model.layers.0.mlp.down_proj.weight", "F32", vec![rows, cols], big_f32)],
    );

    let out_st = dir.join("big_lsi4.safetensors");
    let out_lsi4 = dir.join("big.lsi4");
    for &(fmt, ref out_p) in &[
        (ModelOutputFormat::Safetensors, &out_st),
        (ModelOutputFormat::Lsi4, &out_lsi4),
    ] {
        let opts = QuantizeModelOpts {
            input: in_st.to_string_lossy().to_string(),
            output: out_p.to_string_lossy().to_string(),
            format: fmt,
            mem_max: "8M".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: true,
            accuracy_mode: 0,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        };
        let sum = quantize_model_streaming(&opts).unwrap();
        assert!(sum.all_shards_le_native);
        assert!(sum.bitwise_strict);
        assert!(verify_auto(out_p.to_str().unwrap(), in_st.to_str().unwrap(), true).is_ok());
        let dq = dir.join(format!("deq_{}.safetensors", fmt.as_str()));
        dequantize_auto(out_p.to_str().unwrap(), dq.to_str().unwrap()).unwrap();
        assert_eq!(fs::read(&dq).unwrap(), fs::read(&in_st).unwrap());
    }

    // Confirm DESC_FLAG_IS_MULTI_CHUNK_PLANES & MULTI_CHUNK_MAGIC in the .safetensors shard
    let mut f = File::open(&out_st).unwrap();
    let mut hl = [0u8; 8];
    f.read_exact(&mut hl).unwrap();
    let hlen = u64::from_le_bytes(hl) as usize;
    let mut hb = vec![0u8; hlen];
    f.read_exact(&mut hb).unwrap();
    let (metas, _) = parse_safetensors_header(&hb).unwrap();
    let dmeta = metas.iter().find(|t| t.name.ends_with(".lsi4_desc")).unwrap();
    let pmeta = metas.iter().find(|t| t.name.ends_with(".lsi4_planes")).unwrap();
    let mut db = [0u8; 64];
    f.seek(SeekFrom::Start(8 + hlen as u64 + dmeta.data_start)).unwrap();
    f.read_exact(&mut db).unwrap();
    let desc = TensorRuntimeDesc::from_bytes(&db).unwrap();
    assert_ne!(desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES, 0, "expected multi-chunk planes flag");

    let mut mc = [0u8; 8];
    f.seek(SeekFrom::Start(8 + hlen as u64 + pmeta.data_start)).unwrap();
    f.read_exact(&mut mc).unwrap();
    assert_eq!(u32::from_le_bytes(mc[0..4].try_into().unwrap()), MULTI_CHUNK_MAGIC);
    assert_eq!(u32::from_le_bytes(mc[4..8].try_into().unwrap()), 4);
}

/// Verify HuggingFace non-alphabetical JSON header key order and exact `SHA-256` restoration under `--bitwise-strict`.
///
/// Used by: `cargo test --test v03_streaming_packager`.
/// Calls: `EphemeralTestDir::new`, `quantize_model_streaming`, `verify_auto`, `dequantize_auto`.
#[test]
fn test_hf_ordered_header_bitwise_strict_safetensors_sha256_identity() {
    let dir = EphemeralTestDir::new("hf_bitwise_strict_sha256");

    // Deliberately use HF JSON formatting: non-sorted keys ("z_last", "a_first")
    // and field order ("dtype","shape","data_offsets") rather than serde_json alphabetical sorting.
    let rows = 64usize;
    let cols = 128usize;
    let mut bf16_w = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        for c in 0..cols {
            let bits = if r < 32 {
                if c % 3 == 0 { 0x8000u16 } else { 0u16 }
            } else {
                f32_to_bf16_bits(((r % 9) + 1) as f32 * 0.25)
            };
            bf16_w.extend_from_slice(&bits.to_le_bytes());
        }
    }
    let mut norm_f32 = Vec::with_capacity(rows * 4);
    for r in 0..rows {
        norm_f32.extend_from_slice(&(1.0f32 + r as f32 * 0.01).to_le_bytes());
    }
    let b1 = bf16_w.len() as u64;
    let b2 = b1 + norm_f32.len() as u64;
    let b3 = b2 + bf16_w.len() as u64;

    let mut hdr_str = format!(
        "{{\"__metadata__\":{{\"format\":\"pt\",\"custom_tag\":\"hf_order_v1\"}},\"z_layer.0.self_attn.q_proj.weight\":{{\"dtype\":\"BF16\",\"shape\":[64,128],\"data_offsets\":[0,{}]}},\"model.norm.weight\":{{\"dtype\":\"F32\",\"shape\":[64],\"data_offsets\":[{},{}]}},\"a_alpha.mlp.up_proj.weight\":{{\"dtype\":\"BF16\",\"shape\":[64,128],\"data_offsets\":[{},{}]}}}}",
        b1, b1, b2, b2, b3
    );
    while hdr_str.len() % 8 != 0 {
        hdr_str.push(' ');
    }

    let orig_st = dir.join("hf_orig.safetensors");
    {
        let mut f = File::create(&orig_st).unwrap();
        f.write_all(&(hdr_str.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr_str.as_bytes()).unwrap();
        f.write_all(&bf16_w).unwrap();
        f.write_all(&norm_f32).unwrap();
        f.write_all(&bf16_w).unwrap();
    }
    let orig_bytes = fs::read(&orig_st).unwrap();

    // Case 1: Active quantization with --bitwise-strict
    let q_st = dir.join("q_strict.safetensors");
    let sum1 = quantize_model_streaming(&QuantizeModelOpts {
        input: orig_st.to_string_lossy().to_string(),
        output: q_st.to_string_lossy().to_string(),
        format: ModelOutputFormat::Safetensors,
        mem_max: "auto".to_string(),
        vram_max: "auto".to_string(),
        bitwise_strict: true,
        accuracy_mode: 0,
        disabled_dtypes_mask: 0,
        max_tensors: None,
    })
    .unwrap();
    assert!(sum1.all_shards_le_native);
    assert!(sum1.shards[0].num_tensors_quantized >= 1);
    assert!(verify_auto(q_st.to_str().unwrap(), orig_st.to_str().unwrap(), true).is_ok());

    let dq1 = dir.join("dq1.safetensors");
    let dq1_rep = dequantize_auto(q_st.to_str().unwrap(), dq1.to_str().unwrap()).unwrap();
    assert_eq!(dq1_rep["sha256_verified"], Value::Bool(true), "rep={}", dq1_rep);
    assert_eq!(dq1_rep["bit_exact_match"], Value::Bool(true), "rep={}", dq1_rep);
    assert_eq!(dq1_rep["outcome_lossless_match"], Value::Bool(true), "rep={}", dq1_rep);
    assert_eq!(fs::read(&dq1).unwrap(), orig_bytes);

    // Case 2: All-disabled -> num_tensors_quantized == 0 verbatim shard -> must STILL report bit_exact_match == true!
    let q_zero = dir.join("q_zero_quant.safetensors");
    let sum2 = quantize_model_streaming(&QuantizeModelOpts {
        input: orig_st.to_string_lossy().to_string(),
        output: q_zero.to_string_lossy().to_string(),
        format: ModelOutputFormat::Safetensors,
        mem_max: "auto".to_string(),
        vram_max: "auto".to_string(),
        bitwise_strict: true,
        accuracy_mode: 0,
        disabled_dtypes_mask: parse_disabled_dtypes_csv("fp4,int4,fp8,int8,bf16,fp16,fp32,f64").unwrap(),
        max_tensors: None,
    })
    .unwrap();
    assert_eq!(sum2.shards[0].num_tensors_quantized, 0);
    assert!(sum2.all_shards_le_native);

    let dq2 = dir.join("dq2.safetensors");
    let dq2_rep = dequantize_auto(q_zero.to_str().unwrap(), dq2.to_str().unwrap()).unwrap();
    assert_eq!(dq2_rep["sha256_verified"], Value::Bool(true), "rep={}", dq2_rep);
    assert_eq!(dq2_rep["bit_exact_match"], Value::Bool(true), "rep={}", dq2_rep);
    assert_eq!(dq2_rep["outcome_lossless_match"], Value::Bool(true), "rep={}", dq2_rep);
    assert_eq!(fs::read(&dq2).unwrap(), orig_bytes);
}

/// Verify `lsi4 dequantize --output -` binary streaming to standard output without creating literal `"-"` files.
///
/// Used by: `cargo test --test v03_streaming_packager`.
/// Calls: `EphemeralTestDir::new`, `quantize_model_streaming`, `Command` (`lsi4 dequantize`).
#[test]
fn test_dequantize_safetensors_and_lsi4_stdout_dash() {
    let dir = EphemeralTestDir::new("stdout_dash_pipe");

    // Mix regular Row BF16 weights + GPTQ packed I32 qweight + companion qzeros/scales
    let rows = 64usize;
    let cols = 128usize;
    let mut bf16_w = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        for c in 0..cols {
            let bits = if r < 32 {
                0u16
            } else {
                f32_to_bf16_bits(((r + c) % 5 + 1) as f32 * 0.5)
            };
            bf16_w.extend_from_slice(&bits.to_le_bytes());
        }
    }
    // GPTQ qweight I32 [K/8 = 8, N = 64] -> transposed layout PackLayout::GptqK8NI32
    let k8 = 8usize;
    let n_gptq = 64usize;
    let mut gptq_qw = Vec::with_capacity(k8 * n_gptq * 4);
    for r in 0..k8 {
        for c in 0..n_gptq {
            let val: u32 = if c < 32 { 0x8888_8888u32 } else { ((r as u32 + 1) << 4) | 0x2222_1111 };
            gptq_qw.extend_from_slice(&(val as i32).to_le_bytes());
        }
    }
    let gptq_qz = vec![0u8; 1 * (n_gptq / 8) * 4];
    let gptq_sc = vec![0u8; 1 * n_gptq * 2];

    let orig_st = dir.join("mixed_gptq.safetensors");
    write_safetensors_file(
        &orig_st,
        None,
        &[
            ("model.layers.0.mlp.gate_proj.weight", "BF16", vec![rows, cols], bf16_w),
            ("model.layers.0.self_attn.q_proj.qweight", "I32", vec![k8, n_gptq], gptq_qw),
            ("model.layers.0.self_attn.q_proj.qzeros", "I32", vec![1, n_gptq / 8], gptq_qz),
            ("model.layers.0.self_attn.q_proj.scales", "F16", vec![1, n_gptq], gptq_sc),
        ],
    );
    let orig_bytes = fs::read(&orig_st).unwrap();

    let q_st = dir.join("out.safetensors");
    let q_lsi4 = dir.join("out.lsi4");
    for &(fmt, ref out_p) in &[
        (ModelOutputFormat::Safetensors, &q_st),
        (ModelOutputFormat::Lsi4, &q_lsi4),
    ] {
        let sum = quantize_model_streaming(&QuantizeModelOpts {
            input: orig_st.to_string_lossy().to_string(),
            output: out_p.to_string_lossy().to_string(),
            format: fmt,
            mem_max: "auto".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: true,
            accuracy_mode: 0,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        })
        .unwrap();
        assert!(sum.all_shards_le_native);

        // Pipe stdout `-` via actual lsi4 binary in clean cwd `dir` and verify NO `./-` file created!
        let bin = env!("CARGO_BIN_EXE_lsi4");
        let cmd_out = Command::new(bin)
            .current_dir(&dir)
            .args([
                "dequantize",
                "--input",
                out_p.to_str().unwrap(),
                "--output",
                "-",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert!(
            cmd_out.status.success(),
            "dequantize --output - failed for {}: {}",
            out_p.display(),
            String::from_utf8_lossy(&cmd_out.stderr)
        );
        assert!(
            !dir.join("-").exists(),
            "BUG: dequantize --output - created literal ./- file for {}",
            out_p.display()
        );
        assert_eq!(
            cmd_out.stdout, orig_bytes,
            "stdout bytes diverged from original safetensors for {}",
            out_p.display()
        );
    }

    // Multi-file directory -> `-` must return Err cleanly without creating `./-`
    let q_dir = dir.join("dir_model");
    quantize_model_streaming(&QuantizeModelOpts {
        input: orig_st.to_string_lossy().to_string(),
        output: q_dir.to_string_lossy().to_string(),
        format: ModelOutputFormat::Safetensors,
        mem_max: "auto".to_string(),
        vram_max: "auto".to_string(),
        bitwise_strict: true,
        accuracy_mode: 0,
        disabled_dtypes_mask: 0,
        max_tensors: None,
    })
    .unwrap();
    let dir_dash_cwd = dir.join("cwd_check");
    fs::create_dir_all(&dir_dash_cwd).unwrap();
    let old_cwd = std::env::current_dir().unwrap();
    std::env::set_current_dir(&dir_dash_cwd).unwrap();
    let dir_res = dequantize_auto(q_dir.to_str().unwrap(), "-");
    std::env::set_current_dir(old_cwd).unwrap();
    assert!(dir_res.is_err());
    assert!(!dir_dash_cwd.join("-").exists());
}

/// Verify v0.2 `LSI4END\x02` containers reject trailing bytes across `verify`, `inspect`, `dequantize`, and `MmapLsi4File`.
///
/// Used by: `cargo test --test v03_streaming_packager`.
/// Calls: `EphemeralTestDir::new`, `quantize_safetensors_streaming`, `MmapLsi4File::open`.
#[test]
fn test_v02_strict_eof_trailing_byte_rejected() {
    let dir = EphemeralTestDir::new("v02_strict_eof");
    let rows = 32usize;
    let cols = 64usize;
    let mut f32_w = Vec::with_capacity(rows * cols * 4);
    for i in 0..(rows * cols) {
        let v = if i % 2 == 0 { 0.0f32 } else { (i % 13) as f32 };
        f32_w.extend_from_slice(&v.to_le_bytes());
    }
    let in_st = dir.join("v2_src.safetensors");
    write_safetensors_file(&in_st, None, &[("w", "F32", vec![rows, cols], f32_w)]);

    let v2_path = dir.join("out_v2.lsi4");
    let sum = quantize_safetensors_streaming(
        in_st.to_str().unwrap(),
        v2_path.to_str().unwrap(),
        true,
        4096,
        None,
    )
    .unwrap();
    assert_eq!(sum.format_version, "LSI4v2");
    assert_eq!(&fs::read(&v2_path).unwrap()[..8], LSI4_MAGIC);

    // Baseline valid v0.2 succeeds on all three readers
    assert!(verify_lsi4_against_safetensors(v2_path.to_str().unwrap(), in_st.to_str().unwrap(), false).is_ok());
    assert!(dequantize_lsi4_streaming(v2_path.to_str().unwrap(), dir.join("dq_ok.safetensors").to_str().unwrap()).is_ok());
    assert!(MmapLsi4File::open(v2_path.to_str().unwrap()).is_ok());

    // Append 1 trailing byte after LSI4END\x02 -> MUST fail strict-EOF in verify, dequantize, and MmapLsi4File
    {
        let mut f = OpenOptions::new().append(true).open(&v2_path).unwrap();
        f.write_all(&[0x5Au8]).unwrap();
    }
    assert!(
        verify_lsi4_against_safetensors(v2_path.to_str().unwrap(), in_st.to_str().unwrap(), false).is_err(),
        "v0.2 verify must reject trailing byte after LSI4END\\x02"
    );
    assert!(
        dequantize_lsi4_streaming(v2_path.to_str().unwrap(), dir.join("dq_fail.safetensors").to_str().unwrap()).is_err(),
        "v0.2 dequantize must reject trailing byte after LSI4END\\x02"
    );
    assert!(
        MmapLsi4File::open(v2_path.to_str().unwrap()).is_err(),
        "v0.2 MmapLsi4File must reject trailing byte after LSI4END\\x02"
    );
}

/// Verify full-entropy incompressible shards and all-disabled runs emit compact passthrough `.lsi4`
/// files strictly `<=` original `.safetensors` byte length.
///
/// Used by: `cargo test --test v03_streaming_packager`.
/// Calls: `EphemeralTestDir::new`, `quantize_model_streaming`, `quantize_safetensors_streaming_v3`, `MmapLsi4File::open`.
#[test]
fn test_incompressible_and_all_disabled_lsi4_size_le_native() {
    let dir = EphemeralTestDir::new("lsi4_passthrough_size_le_native");

    // 1) All-disabled multi-dtype shard with FP32 + mixed small-tensor overhead
    let mut st_mix = Vec::new();
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u32 = || -> u32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state & 0xFFFF_FFFF) as u32
    };
    let mut tensors = Vec::new();
    for i in 0..8 {
        let mut buf = Vec::with_capacity(32 * 32 * 4);
        for _ in 0..(32 * 32) {
            let bits = (next_u32() & 0x007F_FFFF) | 0x3F80_0000; // dense random floats in [1.0, 2.0)
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        tensors.push((
            format!("backbone.encoder.layer.{}.attention.self.query.weight", i),
            "F32",
            vec![32, 32],
            buf,
        ));
    }
    for (n, dt, sh, d) in &tensors {
        st_mix.push((n.as_str(), *dt, sh.clone(), d.clone()));
    }
    let in_f32 = dir.join("incompressible_f32.safetensors");
    write_safetensors_file(&in_f32, None, &st_mix);
    let orig_bytes = fs::read(&in_f32).unwrap();

    // Test (a) full-32b-entropy FP32 shard under default (triggers passthrough fallback when uncompressible),
    // (b) --disable-fp32, and (c) --disable-dtypes all8
    let mut full_entropy_tensors = Vec::new();
    for i in 0..8 {
        let mut buf = Vec::with_capacity(32 * 32 * 4);
        for _ in 0..(32 * 32) {
            let bits = next_u32();
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        full_entropy_tensors.push((
            format!("backbone.encoder.layer.{}.attention.self.key.weight", i),
            "F32",
            vec![32, 32],
            buf,
        ));
    }
    let full_ent_mix: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = full_entropy_tensors
        .iter()
        .map(|(n, dt, sh, d)| (n.as_str(), *dt, sh.clone(), d.clone()))
        .collect();
    let in_ent = dir.join("full_entropy_f32.safetensors");
    write_safetensors_file(&in_ent, None, &full_ent_mix);
    let ent_orig_bytes = fs::read(&in_ent).unwrap();

    for (tag, src_path, src_bytes, mask, expect_passthrough) in &[
        ("default_random", &in_f32, &orig_bytes, 0u32, false),
        ("full_entropy_default", &in_ent, &ent_orig_bytes, 0u32, true),
        ("disable_fp32", &in_f32, &orig_bytes, DISABLE_FP32, true),
        (
            "disable_all8",
            &in_f32,
            &orig_bytes,
            parse_disabled_dtypes_csv("fp4,int4,fp8,int8,bf16,fp16,fp32,f64").unwrap(),
            true,
        ),
    ] {
        let out_lsi4 = dir.join(format!("{}.lsi4", tag));
        let sum = quantize_model_streaming(&QuantizeModelOpts {
            input: src_path.to_string_lossy().to_string(),
            output: out_lsi4.to_string_lossy().to_string(),
            format: ModelOutputFormat::Lsi4,
            mem_max: "auto".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: true,
            accuracy_mode: 0,
            disabled_dtypes_mask: *mask,
            max_tensors: None,
        })
        .unwrap();
        let out_sz = fs::metadata(&out_lsi4).unwrap().len();
        assert!(
            out_sz <= src_bytes.len() as u64 && sum.all_shards_le_native,
            "case '{}' exceeded native size: {} > {}",
            tag,
            out_sz,
            src_bytes.len()
        );

        let vrep = verify_auto(out_lsi4.to_str().unwrap(), src_path.to_str().unwrap(), true).unwrap();
        let insp_total = vrep["inspect"]["total_lsi4_bytes"].as_u64().unwrap();
        let insp_orig = vrep["inspect"]["original_safetensors_bytes"].as_u64().unwrap();
        assert!(insp_total <= insp_orig, "vrep={}", vrep);
        assert_eq!(vrep["bit_exact_match"], Value::Bool(true), "vrep={}", vrep);
        assert_eq!(vrep["outcome_lossless_match"], Value::Bool(true), "vrep={}", vrep);

        let dq = dir.join(format!("{}_dq.safetensors", tag));
        let dq_rep = dequantize_auto(out_lsi4.to_str().unwrap(), dq.to_str().unwrap()).unwrap();
        assert_eq!(dq_rep["bit_exact_match"], Value::Bool(true));
        assert_eq!(fs::read(&dq).unwrap(), **src_bytes);

        let insp = inspect_auto(out_lsi4.to_str().unwrap()).unwrap();
        assert!(insp.is_object());

        let mmap = MmapLsi4File::open(out_lsi4.to_str().unwrap()).unwrap();
        assert!(mmap.is_v3());
        if *expect_passthrough {
            let flags = u32::from_le_bytes(mmap.as_bytes()[8..12].try_into().unwrap());
            assert_ne!(flags & LSI4_FLAG_PASSTHROUGH_SHARD, 0, "tag={} expected passthrough flag", tag);
            assert_ne!(flags & LSI4_FLAG_COMPACT_HEADER, 0, "tag={} expected compact hdr flag", tag);
        }
        let (parsed_meta, _) = parse_safetensors_header(mmap.hdr_json_bytes()).unwrap();
        assert_eq!(parsed_meta.len(), tensors.len());
        assert_eq!(mmap.footer_entries().len(), tensors.len());
        for entry in mmap.footer_entries() {
            let (_chdr, _orig_len, slice) = mmap.chunk_payload_slice_v3(entry).unwrap();
            assert!(!slice.is_empty());
        }
    }

    // Also test direct `quantize_safetensors_streaming_v3` API path
    let direct_out = dir.join("direct_v3.lsi4");
    let v3_sum = quantize_safetensors_streaming_v3(
        in_f32.to_str().unwrap(),
        direct_out.to_str().unwrap(),
        &Lsi4V3StreamOpts {
            bitwise_strict: true,
            disabled_dtypes_mask: DISABLE_FP32,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(v3_sum.output_lsi4_bytes <= v3_sum.input_safetensors_bytes);
    assert!(verify_lsi4_against_safetensors(direct_out.to_str().unwrap(), in_f32.to_str().unwrap(), true).is_ok());
}

/// Verify `GPTQ` symmetric `qzeros` (`sym = true`) maps `.qweight` to unsigned `DTYPE_CODE_U4_PACKED` (`11`).
///
/// Used by: `cargo test --test v03_streaming_packager`.
/// Calls: `detect_all_companions`, `EphemeralTestDir::new`, `quantize_model_streaming`, `MmapLsi4File::open`.
#[test]
fn test_gptq_sym_true_qzeros_maps_to_unsigned_u4() {
    let tensors = vec![
        TensorMeta {
            name: "model.layers.0.self_attn.q_proj.qweight".to_string(),
            dtype: "I32".to_string(),
            shape: vec![8, 64],
            data_start: 0,
            data_end: 8 * 64 * 4,
        },
        TensorMeta {
            name: "model.layers.0.self_attn.q_proj.qzeros".to_string(),
            dtype: "I32".to_string(),
            shape: vec![1, 8],
            data_start: 8 * 64 * 4,
            data_end: 8 * 64 * 4 + 32,
        },
        TensorMeta {
            name: "model.layers.0.self_attn.q_proj.scales".to_string(),
            dtype: "F16".to_string(),
            shape: vec![1, 64],
            data_start: 8 * 64 * 4 + 32,
            data_end: 8 * 64 * 4 + 32 + 128,
        },
    ];
    let cfg = json!({
        "quantization_config": {
            "quant_method": "gptq",
            "bits": 4,
            "group_size": 128,
            "sym": true
        }
    });
    let comp_sym = detect_all_companions(&tensors, Some(&cfg));
    let qw = comp_sym
        .get("model.layers.0.self_attn.q_proj.qweight")
        .expect("qweight companion entry missing");
    assert!(qw.is_packed_int4);
    assert!(
        qw.is_unsigned_int4,
        "GPTQ sym:true + qzeros must stay unsigned U4 (11)"
    );

    // Also verify when config.json is absent
    let comp_nocfg = detect_all_companions(&tensors, None);
    let qw_nc = comp_nocfg
        .get("model.layers.0.self_attn.q_proj.qweight")
        .unwrap();
    assert!(qw_nc.is_packed_int4);
    assert!(qw_nc.is_unsigned_int4);

    // Verify end-to-end encoded descriptor carries DTYPE_CODE_U4_PACKED (11)
    let dir = EphemeralTestDir::new("gptq_sym_u4");
    let in_dir = dir.join("in_gptq");
    let out_dir = dir.join("out_lsi4");
    fs::create_dir_all(&in_dir).unwrap();
    fs::write(in_dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let k8_e2e = 32usize;
    let n_e2e = 128usize;
    let qw_bytes: Vec<u8> = (0..(k8_e2e * n_e2e))
        .flat_map(|i| if i % 4 != 0 { 0i32 } else { 0x0807_0201u32 as i32 }.to_le_bytes())
        .collect();
    let qz_bytes: Vec<u8> = [0x7777_7777u32 as i32; 16]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let sc_bytes = vec![0u8; n_e2e * 2];
    write_safetensors_file(
        &in_dir.join("model.safetensors"),
        None,
        &[
            ("model.layers.0.self_attn.q_proj.qweight", "I32", vec![k8_e2e, n_e2e], qw_bytes),
            ("model.layers.0.self_attn.q_proj.qzeros", "I32", vec![1, n_e2e / 8], qz_bytes),
            ("model.layers.0.self_attn.q_proj.scales", "F16", vec![1, n_e2e], sc_bytes),
        ],
    );
    let sum = quantize_model_streaming(&QuantizeModelOpts {
        input: in_dir.to_string_lossy().to_string(),
        output: out_dir.to_string_lossy().to_string(),
        format: ModelOutputFormat::Lsi4,
        mem_max: "auto".to_string(),
        vram_max: "auto".to_string(),
        bitwise_strict: true,
        accuracy_mode: 0,
        disabled_dtypes_mask: 0,
        max_tensors: None,
    })
    .unwrap();
    assert!(sum.all_shards_le_native);
    let mmap = MmapLsi4File::open(out_dir.join("model.lsi4").to_str().unwrap()).unwrap();
    let descs = mmap.runtime_descs();
    assert_eq!(descs[0].native_dtype, DTYPE_CODE_U4_PACKED);
    let (chdr, _len, _pl) = mmap.chunk_payload_slice_v3(&mmap.footer_entries()[0]).unwrap();
    assert_eq!(chdr.base.dtype_code, DTYPE_CODE_U4_PACKED);
}

/// Verify Two-Plane `ExactFunnel` scoping on `lm_head` / `embed_tokens`, Plane-B sideband presence,
/// and bounded `--mem-max` multi-chunking.
///
/// Used by: `cargo test --test v03_streaming_packager`.
/// Calls: `EphemeralTestDir::new`, `quantize_model_streaming`, `parse_v3_payload_directory`, `verify_auto`, `dequantize_auto`.
#[test]
fn test_stage2_exact_funnel_scoping_plane_b_and_bounded_multichunk() {
    let dir = EphemeralTestDir::new("stage2_funnel_plane_b");

    // Multi-octave realistic Gaussian-like weights spanning 6-7 octaves + exact zeros + tiny escapes
    let rows = 128usize;
    let cols = 128usize;
    let sample_f64 = |r: usize, c: usize| -> f64 {
        let idx = r * cols + c;
        if idx % 31 == 0 {
            return if idx % 62 == 0 { 0.0 } else { -0.0 };
        }
        let sign = if ((r * 7 + c * 13) & 1) == 0 { 1.0 } else { -1.0 };
        let de = if idx % 64 == 17 {
            10i32 // occasional tiny escape > 7 octaves
        } else {
            ((idx * 5 + r * 3) % 7) as i32 // realistic 0..=6 octave span
        };
        let mant_frac = 1.0 + (((idx * 37 + c * 11) % 1021) as f64) / 1024.0;
        sign * mant_frac * 2.0f64.powi(-4 - de)
    };

    let mut embed_bf16 = Vec::with_capacity(rows * cols * 2);
    let mut lm_head_f16 = Vec::with_capacity(rows * cols * 2);
    let mut lin_bf16 = Vec::with_capacity(rows * cols * 2);
    let mut lin_f16 = Vec::with_capacity(rows * cols * 2);
    let mut lin_f32 = Vec::with_capacity(rows * cols * 4);
    let mut lin_f64 = Vec::with_capacity(rows * cols * 8);
    for r in 0..rows {
        for c in 0..cols {
            let v = sample_f64(r, c);
            let vf = v as f32;
            embed_bf16.extend_from_slice(&f32_to_bf16_bits(vf).to_le_bytes());
            lm_head_f16.extend_from_slice(&f32_to_f16_bits(vf).to_le_bytes());
            lin_bf16.extend_from_slice(&f32_to_bf16_bits(vf * 0.75).to_le_bytes());
            lin_f16.extend_from_slice(&f32_to_f16_bits(vf * 0.5).to_le_bytes());
            lin_f32.extend_from_slice(&vf.to_le_bytes());
            lin_f64.extend_from_slice(&v.to_le_bytes());
        }
    }

    let in_st = dir.join("multi_octave.safetensors");
    write_safetensors_file(
        &in_st,
        None,
        &[
            ("model.embed_tokens.weight", "BF16", vec![rows, cols], embed_bf16),
            ("lm_head.weight", "F16", vec![rows, cols], lm_head_f16),
            ("model.layers.0.self_attn.q_proj.weight", "BF16", vec![rows, cols], lin_bf16),
            ("model.layers.0.self_attn.k_proj.weight", "F16", vec![rows, cols], lin_f16),
            ("model.layers.0.self_attn.v_proj.weight", "F32", vec![rows, cols], lin_f32),
            ("model.layers.0.self_attn.o_proj.weight", "F64", vec![rows, cols], lin_f64),
        ],
    );

    for &(tag, strict, acc, mask) in &[
        ("bh7_default", false, 1u8, 0u32),
        ("strict_default", true, 0u8, 0u32),
        ("bh7_no_int4", false, 1u8, DISABLE_INT4),
        ("bh7_no_bf16", false, 1u8, DISABLE_BF16),
    ] {
        // 1) Safetensors format
        let out_st = dir.join(format!("{}.safetensors", tag));
        let sum_st = quantize_model_streaming(&QuantizeModelOpts {
            input: in_st.to_string_lossy().to_string(),
            output: out_st.to_string_lossy().to_string(),
            format: ModelOutputFormat::Safetensors,
            mem_max: "auto".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: strict,
            accuracy_mode: acc,
            disabled_dtypes_mask: mask,
            max_tensors: None,
        })
        .unwrap();
        assert!(sum_st.all_shards_le_native, "tag={} st size > native", tag);
        let v_st = verify_auto(out_st.to_str().unwrap(), in_st.to_str().unwrap(), true).unwrap();
        assert_eq!(v_st["outcome_lossless_match"], Value::Bool(true), "v_st={}", v_st);
        if strict {
            assert_eq!(v_st["bit_exact_match"], Value::Bool(true), "v_st={}", v_st);
        }
        let dq_st = dir.join(format!("{}_dq.safetensors", tag));
        let dq_rep = dequantize_auto(out_st.to_str().unwrap(), dq_st.to_str().unwrap()).unwrap();
        assert_eq!(dq_rep["sha256_verified"], Value::Bool(true), "dq_rep={}", dq_rep);
        assert_eq!(dq_rep["outcome_lossless_match"], Value::Bool(true), "dq_rep={}", dq_rep);
        if strict {
            assert_eq!(dq_rep["bit_exact_match"], Value::Bool(true));
        }

        // Audit V3 plane directories in .safetensors: LinearWeight2D must have 0 RowEnvelope & 0 SimHash!
        {
            let raw_file = fs::read(&out_st).unwrap();
            let hlen = u64::from_le_bytes(raw_file[0..8].try_into().unwrap()) as usize;
            let (tmetas, _) = parse_safetensors_header(&raw_file[8..8 + hlen]).unwrap();
            let dbase = 8 + hlen;
            for tm in &tmetas {
                if !tm.name.ends_with(".lsi4_planes") {
                    continue;
                }
                let pl = &raw_file[dbase + tm.data_start as usize..dbase + tm.data_end as usize];
                let chunk_slices: Vec<&[u8]> = if pl.len() >= 8
                    && u32::from_le_bytes(pl[0..4].try_into().unwrap()) == MULTI_CHUNK_MAGIC
                {
                    let nc = u32::from_le_bytes(pl[4..8].try_into().unwrap()) as usize;
                    (0..nc)
                        .map(|ci| {
                            let base = 8 + ci * 16;
                            let off = u64::from_le_bytes(pl[base..base + 8].try_into().unwrap()) as usize;
                            let len = u32::from_le_bytes(pl[base + 8..base + 12].try_into().unwrap()) as usize;
                            &pl[off..off + len]
                        })
                        .collect()
                } else {
                    vec![pl]
                };
                let is_lm_head = tm.name.starts_with("lm_head.");
                for cs in chunk_slices {
                    let (_vh, entries) = parse_v3_payload_directory(cs).unwrap();
                    for e in &entries {
                        assert_ne!(
                            e.tier_id, PLANE_TIER_SIMHASH,
                            "dead SimHash emitted in {} ({})",
                            tm.name, tag
                        );
                        if !is_lm_head {
                            assert_ne!(
                                e.tier_id, PLANE_TIER_ROW_ENVELOPE,
                                "Non-head tensor {} emitted RowEnvelope in {}",
                                tm.name, tag
                            );
                            assert_eq!(
                                e.plane_flags & PLANE_FLAG_PLANE_B,
                                0,
                                "Non-head tensor {} emitted Plane-B in {}",
                                tm.name, tag
                            );
                        }
                    }
                    if is_lm_head
                        && entries.iter().any(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE)
                    {
                        assert!(
                            entries.iter().any(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0),
                            "{} emitted orphan RowEnvelope without PLANE_FLAG_PLANE_B ({})",
                            tm.name,
                            tag
                        );
                    }
                }
            }
        }

        // 2) .lsi4 v0.3 format
        let out_lsi4 = dir.join(format!("{}.lsi4", tag));
        let sum_l = quantize_model_streaming(&QuantizeModelOpts {
            input: in_st.to_string_lossy().to_string(),
            output: out_lsi4.to_string_lossy().to_string(),
            format: ModelOutputFormat::Lsi4,
            mem_max: "auto".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: strict,
            accuracy_mode: acc,
            disabled_dtypes_mask: mask,
            max_tensors: None,
        })
        .unwrap();
        assert!(sum_l.all_shards_le_native, "tag={} lsi4 size > native", tag);
        let v_l = verify_auto(out_lsi4.to_str().unwrap(), in_st.to_str().unwrap(), true).unwrap();
        assert_eq!(v_l["outcome_lossless_match"], Value::Bool(true), "v_l={}", v_l);

        let mmap = MmapLsi4File::open(out_lsi4.to_str().unwrap()).unwrap();
        let (orig_metas, _) = parse_safetensors_header(mmap.hdr_json_bytes()).unwrap();
        for entry in mmap.footer_entries() {
            let (chdr, _orig_len, slice) = mmap.chunk_payload_slice_v3(entry).unwrap();
            if chdr.base.codec != CODEC_BITLOCK_V3 {
                continue;
            }
            let tname = &orig_metas[chdr.base.tensor_id as usize].name;
            let is_lm_head = tname.starts_with("lm_head.");
            let (_vh, entries) = parse_v3_payload_directory(slice).unwrap();
            for e in &entries {
                assert_ne!(e.tier_id, PLANE_TIER_SIMHASH, "SimHash in .lsi4 {}", tname);
                if !is_lm_head {
                    assert_ne!(
                        e.tier_id, PLANE_TIER_ROW_ENVELOPE,
                        "RowEnvelope on non-head tensor {} in .lsi4",
                        tname
                    );
                    assert_eq!(
                        e.plane_flags & PLANE_FLAG_PLANE_B,
                        0,
                        "Plane-B on non-head tensor {} in .lsi4",
                        tname
                    );
                }
            }
        }
    }

    // 3) Bounded multi-chunk streaming (`--mem-max 8M`, 4 chunks per [256, 4096] BF16 tensor = 2 MiB -> 2 chunks; F32 = 4 MiB -> 4 chunks)
    let mc_rows = 256usize;
    let mc_cols = 4096usize;
    let mut big_embed_f32 = Vec::with_capacity(mc_rows * mc_cols * 4);
    let mut big_lin_f32 = Vec::with_capacity(mc_rows * mc_cols * 4);
    for r in 0..mc_rows {
        for c in 0..mc_cols {
            let idx = r * mc_cols + c;
            let de = ((idx * 3 + r) % 6) as i32;
            let val = (((idx % 511) as f32) / 512.0 + 1.0) * 2.0f32.powi(-3 - de);
            big_embed_f32.extend_from_slice(&val.to_le_bytes());
            big_lin_f32.extend_from_slice(&(val * -0.5).to_le_bytes());
        }
    }
    let mc_in = dir.join("mc_stage2_in.safetensors");
    write_safetensors_file(
        &mc_in,
        None,
        &[
            ("model.embed_tokens.weight", "F32", vec![mc_rows, mc_cols], big_embed_f32),
            ("model.layers.0.mlp.gate_proj.weight", "F32", vec![mc_rows, mc_cols], big_lin_f32),
        ],
    );
    for fmt in [ModelOutputFormat::Safetensors, ModelOutputFormat::Lsi4] {
        let mc_out = dir.join(format!("mc_out.{}", if fmt == ModelOutputFormat::Safetensors { "safetensors" } else { "lsi4" }));
        let mc_sum = quantize_model_streaming(&QuantizeModelOpts {
            input: mc_in.to_string_lossy().to_string(),
            output: mc_out.to_string_lossy().to_string(),
            format: fmt,
            mem_max: "8M".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: false,
            accuracy_mode: 1,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        })
        .unwrap();
        assert!(mc_sum.all_shards_le_native);
        let vr = verify_auto(mc_out.to_str().unwrap(), mc_in.to_str().unwrap(), true).unwrap();
        assert_eq!(vr["outcome_lossless_match"], Value::Bool(true), "vr={}", vr);
        let dq_mc = dir.join(format!("mc_dq_{}.safetensors", fmt.as_str()));
        let dqr = dequantize_auto(mc_out.to_str().unwrap(), dq_mc.to_str().unwrap()).unwrap();
        assert_eq!(dqr["outcome_lossless_match"], Value::Bool(true));
        assert_eq!(dqr["sha256_verified"], Value::Bool(true));
    }
}

/// Verify `GPTNeoXForCausalLM` (`Pythia`) `embed_in` / `embed_out` role classification and mandatory
/// exact passthrough of 4D `attention.bias` (`U8`) and 0D `masked_bias`.
///
/// Used by: `cargo test --test v03_streaming_packager`.
/// Calls: `classify_tensor_role`, `EphemeralTestDir::new`, `u8_bytes_from_f32_fn`, `quantize_model_streaming`.
#[test]
fn test_pythia_schema_and_mandatory_passthrough() {
    assert_eq!(
        classify_tensor_role("gpt_neox.embed_in.weight", &[256, 64], false),
        TensorRole::EmbedOrTiedLmHead
    );
    assert_eq!(
        classify_tensor_role("embed_out.weight", &[256, 64], false),
        TensorRole::EmbedOrTiedLmHead
    );
    assert_eq!(
        classify_tensor_role("lm.embed_out.weight", &[256, 64], false),
        TensorRole::EmbedOrTiedLmHead
    );
    assert!(
        classify_tensor_role("gpt_neox.layers.0.attention.bias", &[1, 1, 16, 16], false)
            .is_mandatory_exact_keep()
    );
    assert!(
        classify_tensor_role("gpt_neox.layers.0.attention.masked_bias", &[], false)
            .is_mandatory_exact_keep()
    );

    let dir = EphemeralTestDir::new("pythia_schema");
    let in_dir = dir.join("in_pythia");
    fs::create_dir_all(&in_dir).unwrap();
    fs::write(
        in_dir.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "architectures": ["GPTNeoXForCausalLM"],
            "model_type": "gpt_neox",
            "torch_dtype": "float16",
            "hidden_size": 64,
            "vocab_size": 64,
            "tie_word_embeddings": false
        }))
        .unwrap(),
    )
    .unwrap();

    let embed_in = u8_bytes_from_f32_fn(64 * 64, "F16", |i| ((i % 29) as f32 - 14.0) * 0.0625);
    let qkv = u8_bytes_from_f32_fn(192 * 64, "F16", |i| ((i % 23) as f32 - 11.0) * 0.03125);
    let embed_out = u8_bytes_from_f32_fn(64 * 64, "F16", |i| ((i % 31) as f32 - 15.0) * 0.0625);
    let attn_bias: Vec<u8> = (0..(16 * 16))
        .map(|i| if (i % 16) <= (i / 16) { 1u8 } else { 0u8 })
        .collect();
    let masked_bias = f32_to_f16_bits(-1e4f32).to_le_bytes().to_vec();

    write_safetensors_file(
        &in_dir.join("model.safetensors"),
        None,
        &[
            ("gpt_neox.embed_in.weight", "F16", vec![64, 64], embed_in),
            (
                "gpt_neox.layers.0.attention.query_key_value.weight",
                "F16",
                vec![192, 64],
                qkv,
            ),
            (
                "gpt_neox.layers.0.attention.bias",
                "U8",
                vec![1, 1, 16, 16],
                attn_bias,
            ),
            (
                "gpt_neox.layers.0.attention.masked_bias",
                "F16",
                vec![],
                masked_bias,
            ),
            ("embed_out.weight", "F16", vec![64, 64], embed_out),
        ],
    );

    for fmt in [ModelOutputFormat::Safetensors, ModelOutputFormat::Lsi4] {
        let out_dir = dir.join(format!("out_{}", fmt.as_str()));
        let sum = quantize_model_streaming(&QuantizeModelOpts {
            input: in_dir.to_string_lossy().to_string(),
            output: out_dir.to_string_lossy().to_string(),
            format: fmt,
            mem_max: "512M".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: false,
            accuracy_mode: 1,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        })
        .unwrap();
        assert!(sum.all_shards_le_native);

        let out_cfg: Value =
            serde_json::from_str(&fs::read_to_string(out_dir.join("config.json")).unwrap())
                .unwrap();
        assert_eq!(out_cfg["tie_word_embeddings"], Value::Bool(false));
        assert_eq!(out_cfg["quantization_config"]["quant_method"], "lsi4");

        let vr = verify_auto(out_dir.to_str().unwrap(), in_dir.to_str().unwrap(), true).unwrap();
        assert_eq!(vr["outcome_lossless_match"], Value::Bool(true), "vr={}", vr);
        let dq_dir = dir.join(format!("dq_{}", fmt.as_str()));
        let dqr = dequantize_auto(out_dir.to_str().unwrap(), dq_dir.to_str().unwrap()).unwrap();
        assert_eq!(dqr["outcome_lossless_match"], Value::Bool(true));
        assert_eq!(dqr["sha256_verified"], Value::Bool(true));
    }
}

/// Verify `compressed-tensors` `nvfp4-pack-quantized` (`.weight_packed` + `1 / weight_global_scale` +
/// `.input_global_scale`), `FP8` scalar `[1] BF16` `weight_scale` + `compression_config` relocation, and `GPTQ` CPU runtime execution.
///
/// Used by: `cargo test --test v03_streaming_packager`.
/// Calls: `EphemeralTestDir::new`, `f32_to_e4m3_byte`, `quantize_model_streaming`, `lsi4_model_open`, `lsi4_linear_exec_bf16`.
#[test]
fn test_nvfp4_pack_quantized_and_fp8_compression_config_and_gptq() {
    let dir = EphemeralTestDir::new("ct_fp8_gptq");

    // 1) compressed-tensors nvfp4-pack-quantized + compression_config relocation
    let in_ct = dir.join("in_ct");
    fs::create_dir_all(&in_ct).unwrap();
    let orig_cc = json!({
        "format": "nvfp4-pack-quantized",
        "quant_method": "compressed-tensors",
        "config_groups": {"group_0": {"targets": ["Linear"]}}
    });
    fs::write(
        in_ct.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "architectures": ["LlamaForCausalLM"],
            "torch_dtype": "bfloat16",
            "hidden_size": 128,
            "compression_config": orig_cc
        }))
        .unwrap(),
    )
    .unwrap();

    let m_ct = 64usize;
    let k_ct = 256usize;
    let packed_ct: Vec<u8> = (0..(m_ct * (k_ct / 2)))
        .map(|i| {
            // 50% sparse / low-magnitude E2M1 codes (nibbles in {0, 1, 2, 9}) so V3 beats passthrough
            let lo = if i % 2 == 0 { 0u8 } else { ((i % 3) as u8) + 1 };
            let hi = if i % 4 == 0 { 9u8 } else { 0u8 };
            lo | (hi << 4)
        })
        .collect();
    let wscale_ct: Vec<u8> = (0..(m_ct * (k_ct / 16)))
        .map(|i| f32_to_e4m3_byte(0.25 + (i % 4) as f32 * 0.25))
        .collect();
    let wgs_ct = 4.0f32.to_le_bytes().to_vec(); // weight_scale_2_is_inv => 1/4 = 0.25
    let igs_ct = 2.0f32.to_le_bytes().to_vec();

    write_safetensors_file(
        &in_ct.join("model.safetensors"),
        None,
        &[
            (
                "model.layers.0.mlp.down_proj.weight_packed",
                "U8",
                vec![m_ct, k_ct / 2],
                packed_ct,
            ),
            (
                "model.layers.0.mlp.down_proj.weight_scale",
                "F8_E4M3",
                vec![m_ct, k_ct / 16],
                wscale_ct,
            ),
            (
                "model.layers.0.mlp.down_proj.weight_global_scale",
                "F32",
                vec![1],
                wgs_ct,
            ),
            (
                "model.layers.0.mlp.down_proj.input_global_scale",
                "F32",
                vec![1],
                igs_ct,
            ),
        ],
    );

    // Direct detect_all_companions verification
    {
        let raw_st = fs::read(in_ct.join("model.safetensors")).unwrap();
        let hlen = u64::from_le_bytes(raw_st[0..8].try_into().unwrap()) as usize;
        let (metas, _) = parse_safetensors_header(&raw_st[8..8 + hlen]).unwrap();
        let comps = detect_all_companions(&metas, None);
        let ci = comps
            .get("model.layers.0.mlp.down_proj.weight_packed")
            .expect("companion for weight_packed");
        assert!(ci.weight_scale_2_is_inv);
        assert_eq!(
            ci.weight_scale_2_name.as_deref(),
            Some("model.layers.0.mlp.down_proj.weight_global_scale")
        );
        assert_eq!(
            ci.input_scale_name.as_deref(),
            Some("model.layers.0.mlp.down_proj.input_global_scale")
        );
    }

    for fmt in [ModelOutputFormat::Safetensors, ModelOutputFormat::Lsi4] {
        let out_ct = dir.join(format!("out_ct_{}", fmt.as_str()));
        let sum = quantize_model_streaming(&QuantizeModelOpts {
            input: in_ct.to_string_lossy().to_string(),
            output: out_ct.to_string_lossy().to_string(),
            format: fmt,
            mem_max: "512M".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: false,
            accuracy_mode: 1,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        })
        .unwrap();
        assert!(sum.all_shards_le_native);

        let out_cfg: Value =
            serde_json::from_str(&fs::read_to_string(out_ct.join("config.json")).unwrap()).unwrap();
        assert!(
            out_cfg.get("compression_config").is_none(),
            "top-level compression_config must be moved out: {}",
            out_cfg
        );
        assert_eq!(
            out_cfg["quantization_config"]["upstream_compression_config"],
            orig_cc
        );
        let idx_val: Value =
            serde_json::from_str(&fs::read_to_string(out_ct.join("model.lsi4.index.json")).unwrap())
                .unwrap();
        assert_eq!(idx_val["orig_config_json"]["compression_config"], orig_cc);
        assert_eq!(
            idx_val["companion_bindings"]["model.layers.0.mlp.down_proj"]
                ["weight_scale_2_is_inv"],
            Value::Bool(true)
        );

        let vr = verify_auto(out_ct.to_str().unwrap(), in_ct.to_str().unwrap(), true).unwrap();
        assert_eq!(vr["outcome_lossless_match"], Value::Bool(true));
        let dq_ct = dir.join(format!("dq_ct_{}", fmt.as_str()));
        let dqr = dequantize_auto(out_ct.to_str().unwrap(), dq_ct.to_str().unwrap()).unwrap();
        assert_eq!(dqr["sha256_verified"], Value::Bool(true));
    }

    // Verify Lsi4ModelHandle CPU execution parity between original nvfp4-pack-quantized & packed .lsi4
    {
        let out_ct_lsi4 = dir.join("out_ct_lsi4");
        let rt_opts = Lsi4RuntimeOpts {
            backend_pref: LSI4_BACKEND_CPU,
            ..Default::default()
        };
        let x_f32: Vec<f32> = (0..k_ct).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let x_bf16: Vec<u8> = u8_bytes_from_f32_fn(k_ct, "BF16", |i| x_f32[i]);
        let mut y_orig = vec![0u8; m_ct * 2];
        let mut y_lsi4 = vec![0u8; m_ct * 2];

        unsafe {
            let p_orig = CString::new(in_ct.to_str().unwrap()).unwrap();
            let mut m_orig = std::ptr::null_mut();
            assert_eq!(lsi4_model_open(p_orig.as_ptr(), &rt_opts, &mut m_orig), 0);
            let tname = CString::new("model.layers.0.mlp.down_proj.weight_packed").unwrap();
            let mut th_orig = std::ptr::null_mut();
            let mut d_orig = TensorRuntimeDesc::default();
            assert_eq!(
                lsi4_tensor_lookup(m_orig, tname.as_ptr(), &mut th_orig, &mut d_orig),
                0
            );
            assert_eq!(d_orig.flags & DESC_FLAG_HAS_SCALE2, DESC_FLAG_HAS_SCALE2);
            assert_eq!(
                lsi4_linear_exec_bf16(
                    m_orig,
                    th_orig,
                    x_bf16.as_ptr() as *const c_void,
                    y_orig.as_mut_ptr() as *mut c_void,
                    1,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut()
                ),
                0
            );
            lsi4_model_close(m_orig);
            assert!(
                y_orig.iter().any(|&b| b != 0),
                "expected non-zero nvfp4-pack-quantized linear output"
            );

            let p_lsi4 = CString::new(out_ct_lsi4.to_str().unwrap()).unwrap();
            let mut m_q = std::ptr::null_mut();
            assert_eq!(lsi4_model_open(p_lsi4.as_ptr(), &rt_opts, &mut m_q), 0);
            let mut th_q = std::ptr::null_mut();
            let mut d_q = TensorRuntimeDesc::default();
            assert_eq!(
                lsi4_tensor_lookup(m_q, tname.as_ptr(), &mut th_q, &mut d_q),
                0
            );
            assert!(
                (d_q.tensor_scale_secondary - 0.25).abs() < 1e-6,
                "lsi4 tensor_scale_secondary={}",
                d_q.tensor_scale_secondary
            );
            assert_eq!(d_q.flags & DESC_FLAG_HAS_SCALE2, DESC_FLAG_HAS_SCALE2);
            assert_eq!(
                d_q.flags & DESC_FLAG_HAS_INPUT_SCALE,
                DESC_FLAG_HAS_INPUT_SCALE
            );
            assert!(
                (d_q.input_scale_f32 - 2.0).abs() < 1e-6,
                "lsi4 input_scale={}",
                d_q.input_scale_f32
            );
            assert_eq!(
                lsi4_linear_exec_bf16(
                    m_q,
                    th_q,
                    x_bf16.as_ptr() as *const c_void,
                    y_lsi4.as_mut_ptr() as *mut c_void,
                    1,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut()
                ),
                0
            );
            lsi4_model_close(m_q);
        }
        assert_eq!(y_orig, y_lsi4, "orig vs packed .lsi4 nvfp4-pack-quantized mismatch");
    }

    // 2) horheynm-style FP8 (scalar [1] BF16 weight_scale + compression_config + 0 ENC_FP8_CAST)
    let in_fp8 = dir.join("in_fp8");
    fs::create_dir_all(&in_fp8).unwrap();
    let fp8_cc = json!({
        "format": "float-quantized",
        "quant_method": "compressed-tensors"
    });
    fs::write(
        in_fp8.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "architectures": ["LlamaForCausalLM"],
            "torch_dtype": "bfloat16",
            "hidden_size": 128,
            "compression_config": fp8_cc
        }))
        .unwrap(),
    )
    .unwrap();
    let w_fp8: Vec<u8> = (0..(64 * 128))
        .map(|i| f32_to_e4m3_byte((((i % 15) as f32) - 7.0) * 0.25))
        .collect();
    let ws_fp8 = f32_to_bf16_bits(0.5).to_le_bytes().to_vec();
    write_safetensors_file(
        &in_fp8.join("model.safetensors"),
        None,
        &[
            (
                "model.layers.0.self_attn.q_proj.weight",
                "F8_E4M3",
                vec![64, 128],
                w_fp8,
            ),
            (
                "model.layers.0.self_attn.q_proj.weight_scale",
                "BF16",
                vec![1],
                ws_fp8,
            ),
        ],
    );
    let out_fp8 = dir.join("out_fp8_lsi4");
    let sum_fp8 = quantize_model_streaming(&QuantizeModelOpts {
        input: in_fp8.to_string_lossy().to_string(),
        output: out_fp8.to_string_lossy().to_string(),
        format: ModelOutputFormat::Lsi4,
        mem_max: "512M".to_string(),
        vram_max: "auto".to_string(),
        bitwise_strict: false,
        accuracy_mode: 1,
        disabled_dtypes_mask: 0,
        max_tensors: None,
    })
    .unwrap();
    assert!(sum_fp8.all_shards_le_native);
    let out_fp8_cfg: Value =
        serde_json::from_str(&fs::read_to_string(out_fp8.join("config.json")).unwrap()).unwrap();
    assert!(out_fp8_cfg.get("compression_config").is_none());
    assert_eq!(
        out_fp8_cfg["quantization_config"]["upstream_compression_config"],
        fp8_cc
    );
    let vr_fp8 = verify_auto(out_fp8.to_str().unwrap(), in_fp8.to_str().unwrap(), true).unwrap();
    assert_eq!(vr_fp8["outcome_lossless_match"], Value::Bool(true));

    let hdr_info = inspect_lsi4_streaming(out_fp8.join("model.lsi4").to_str().unwrap()).unwrap();
    assert!(hdr_info.num_tensors >= 2);
    let dq_fp8 = dir.join("dq_fp8");
    let dqr_fp8 = dequantize_auto(out_fp8.to_str().unwrap(), dq_fp8.to_str().unwrap()).unwrap();
    assert_eq!(dqr_fp8["sha256_verified"], Value::Bool(true));

    // Check inspect_auto works across directory
    let ins_fp8 = inspect_auto(out_fp8.to_str().unwrap()).unwrap();
    assert!(ins_fp8["shards"].as_array().map(|a| !a.is_empty()).unwrap_or(false));

    // 3) GPTQ square [K/8, M] qweight ([64, 64] for K=512, M=64) + scales/qzeros/g_idx/bias
    let in_gptq = dir.join("in_gptq");
    fs::create_dir_all(&in_gptq).unwrap();
    fs::write(
        in_gptq.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "architectures": ["LlamaForCausalLM"],
            "torch_dtype": "float16",
            "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "desc_act": true, "sym": true}
        }))
        .unwrap(),
    )
    .unwrap();
    let k_g = 512usize;
    let m_g = 64usize;
    let gs_g = 128usize;
    let groups_g = k_g / gs_g;
    let qweight_bytes: Vec<u8> = (0..((k_g / 8) * m_g))
        .flat_map(|i| (((i as u32).wrapping_mul(0x1357_2468)) ^ 0x8888_8888).to_le_bytes())
        .collect();
    let scales_bytes = u8_bytes_from_f32_fn(groups_g * m_g, "F16", |i| 0.0625 + (i % 5) as f32 * 0.03125);
    let qzeros_bytes: Vec<u8> = (0..(groups_g * (m_g / 8)))
        .flat_map(|_| 0x7777_7777u32.to_le_bytes())
        .collect();
    let g_idx_bytes: Vec<u8> = (0..k_g)
        .flat_map(|i| (((i * 7) % groups_g) as i32).to_le_bytes())
        .collect();
    let bias_bytes = u8_bytes_from_f32_fn(m_g, "F16", |i| (i as f32 - 32.0) * 0.015625);

    write_safetensors_file(
        &in_gptq.join("model.safetensors"),
        None,
        &[
            ("model.layers.0.mlp.up_proj.qweight", "I32", vec![k_g / 8, m_g], qweight_bytes),
            ("model.layers.0.mlp.up_proj.scales", "F16", vec![groups_g, m_g], scales_bytes),
            ("model.layers.0.mlp.up_proj.qzeros", "I32", vec![groups_g, m_g / 8], qzeros_bytes),
            ("model.layers.0.mlp.up_proj.g_idx", "I32", vec![k_g], g_idx_bytes),
            ("model.layers.0.mlp.up_proj.bias", "F16", vec![m_g], bias_bytes),
        ],
    );
    for fmt in [ModelOutputFormat::Safetensors, ModelOutputFormat::Lsi4] {
        let out_g = dir.join(format!("out_gptq_{}", fmt.as_str()));
        let sum_g = quantize_model_streaming(&QuantizeModelOpts {
            input: in_gptq.to_string_lossy().to_string(),
            output: out_g.to_string_lossy().to_string(),
            format: fmt,
            mem_max: "512M".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: false,
            accuracy_mode: 1,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        })
        .unwrap();
        assert!(sum_g.all_shards_le_native);
        let vr_g = verify_auto(out_g.to_str().unwrap(), in_gptq.to_str().unwrap(), true).unwrap();
        assert_eq!(vr_g["outcome_lossless_match"], Value::Bool(true));
        let dq_g = dir.join(format!("dq_gptq_{}", fmt.as_str()));
        let dqr_g = dequantize_auto(out_g.to_str().unwrap(), dq_g.to_str().unwrap()).unwrap();
        assert_eq!(dqr_g["sha256_verified"], Value::Bool(true));
    }
}

/// Verify Phase 3B.2 untied `embed_tokens` `O(1)` (`0` funnel sidebands) vs tied `embed_tokens` / `lm_head`
/// `ExactFunnel`, lossless Mixture-of-Experts router-gate quantization + bit-exact dequantization, `1D` norm
/// native `BF16` preservation, `K_16` (`K = 48`) packaging, `"lossless": true` metadata in `config.json` and
/// `model.lsi4.index.json`, and strict rejection of non-lossless `accuracy_mode >= 2`.
#[test]
fn test_phase3b1_untied_vs_tied_embed_router_gate_bf16_and_near_lossless_packaging() {
    let dir = EphemeralTestDir::new("phase3b2_untied_router_lossless");
    let src_untied = dir.join("src_untied");
    fs::create_dir_all(&src_untied).unwrap();
    fs::write(
        src_untied.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "architectures": ["Qwen3MoeForCausalLM"],
            "torch_dtype": "bfloat16",
            "tie_word_embeddings": false
        }))
        .unwrap(),
    )
    .unwrap();

    let v_rows = 64usize;
    let hidden = 128usize;
    let gen_bf16 = |rows: usize, cols: usize, max_de: usize, salt: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let de = ((r * 5 + c * 3 + salt) % max_de) as i32;
                let sgn = if ((r + c + salt) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                let mant = 1.0f32 + (((r * 19 + c * 11 + salt) % 127) as f32) / 128.0f32;
                out.extend_from_slice(&f32_to_bf16_bits(sgn * mant * 2.0f32.powi(-2 - de)).to_le_bytes());
            }
        }
        out
    };

    let emb_bytes = gen_bf16(v_rows, hidden, 6, 1);
    let head_bytes = gen_bf16(v_rows, hidden, 6, 2);
    let gate1_bytes = gen_bf16(32, hidden, 7, 3);
    let gate2_bytes = gen_bf16(32, hidden, 7, 4);
    let norm_bytes = gen_bf16(1, hidden, 3, 5);
    let qproj_bytes = gen_bf16(64, hidden, 8, 6);
    let k16_proj_bytes = gen_bf16(64, 48, 8, 7); // `K = 48` (`K % 64 != 0 && K % 16 == 0`)

    write_safetensors_file(
        &src_untied.join("model.safetensors"),
        None,
        &[
            ("model.embed_tokens.weight", "BF16", vec![v_rows, hidden], emb_bytes.clone()),
            ("lm_head.weight", "BF16", vec![v_rows, hidden], head_bytes.clone()),
            ("model.layers.0.mlp.gate.weight", "BF16", vec![32, hidden], gate1_bytes.clone()),
            (
                "model.layers.0.block_sparse_moe.gate.weight",
                "BF16",
                vec![32, hidden],
                gate2_bytes.clone(),
            ),
            ("model.layers.0.input_layernorm.weight", "BF16", vec![hidden], norm_bytes.clone()),
            ("model.layers.0.self_attn.q_proj.weight", "BF16", vec![64, hidden], qproj_bytes.clone()),
            ("model.layers.0.self_attn.k_proj.weight", "BF16", vec![64, 48], k16_proj_bytes.clone()),
        ],
    );

    // Non-lossless mode codes (`2`, `3`) must be cleanly rejected (`0` lossy modes).
    for rejected_code in [2u8, 3u8, 99u8] {
        let rej_dir = dir.join(format!("out_rej_{}", rejected_code));
        assert!(
            quantize_model_streaming(&QuantizeModelOpts {
                input: src_untied.to_string_lossy().to_string(),
                output: rej_dir.to_string_lossy().to_string(),
                format: ModelOutputFormat::Safetensors,
                mem_max: "auto".to_string(),
                vram_max: "auto".to_string(),
                bitwise_strict: false,
                accuracy_mode: rejected_code,
                disabled_dtypes_mask: 0,
                max_tensors: None,
            })
            .is_err(),
            "expected accuracy_mode={} to be rejected",
            rejected_code
        );
    }

    for &(mode_code, mode_str) in &[(0u8, "strict"), (1u8, "bh7")] {
        let out_dir = dir.join(format!("out_{}", mode_str));
        let sum = quantize_model_streaming(&QuantizeModelOpts {
            input: src_untied.to_string_lossy().to_string(),
            output: out_dir.to_string_lossy().to_string(),
            format: ModelOutputFormat::Both,
            mem_max: "auto".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: mode_code == 0,
            accuracy_mode: mode_code,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        })
        .unwrap();
        assert!(sum.all_shards_le_native);

        let cfg: Value =
            serde_json::from_str(&fs::read_to_string(out_dir.join("config.json")).unwrap()).unwrap();
        assert_eq!(cfg["quantization_config"]["accuracy_mode"], Value::String(mode_str.to_string()));
        assert_eq!(cfg["quantization_config"]["lossless"], Value::Bool(true));

        let idx: Value = serde_json::from_str(
            &fs::read_to_string(out_dir.join("model.lsi4.index.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(idx["accuracy_mode"], Value::String(mode_str.to_string()));
        assert_eq!(idx["accuracy_mode_code"], json!(mode_code));
        assert_eq!(idx["lossless"], Value::Bool(true));

        // Check untied `embed_tokens` (`0` Plane-B & `0` RowEnvelope) vs `lm_head` (`ExactFunnel` in `bh7`).
        let st_bytes = fs::read(out_dir.join("model.safetensors")).unwrap();
        let hlen = u64::from_le_bytes(st_bytes[0..8].try_into().unwrap()) as usize;
        let (tmetas, _) = parse_safetensors_header(&st_bytes[8..8 + hlen]).unwrap();
        let dbase = 8 + hlen;
        let find_meta = |n: &str| tmetas.iter().find(|t| t.name == n);

        if let Some(emb_pl_m) = find_meta("model.embed_tokens.lsi4_planes") {
            let pl = &st_bytes[dbase + emb_pl_m.data_start as usize..dbase + emb_pl_m.data_end as usize];
            let (_, ents) = parse_v3_payload_directory(pl).unwrap();
            assert!(ents.iter().all(|e| e.tier_id != PLANE_TIER_ROW_ENVELOPE));
            assert!(ents.iter().all(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) == 0));
        }
        let head_pl_m = find_meta("lm_head.lsi4_planes").expect("lm_head must be quantized");
        if mode_code == 1 {
            let pl = &st_bytes[dbase + head_pl_m.data_start as usize..dbase + head_pl_m.data_end as usize];
            let (_, ents) = parse_v3_payload_directory(pl).unwrap();
            assert!(ents.iter().any(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE));
            assert!(ents.iter().any(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0));
        }
        // Verify MoE router gates are quantized as `TensorRole::MoeRouterGate` (`stored < native`) while `1D` norm stays `.weight`.
        let gate_desc_m =
            find_meta("model.layers.0.block_sparse_moe.gate.lsi4_desc").expect("router gate quantized");
        let gate_desc = TensorRuntimeDesc::from_bytes(
            st_bytes[dbase + gate_desc_m.data_start as usize..dbase + gate_desc_m.data_end as usize]
                .try_into()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(gate_desc.role, TensorRole::MoeRouterGate as u8);
        assert!(find_meta("model.layers.0.input_layernorm.weight").is_some());

        // Verify all tensors reconstruct bit-identically on `verify_auto` and `dequantize_auto`!
        let vr = verify_auto(out_dir.to_str().unwrap(), src_untied.to_str().unwrap(), true).unwrap();
        assert_eq!(vr["outcome_lossless_match"], Value::Bool(true));
        let dq_dir = dir.join(format!("dq_{}", mode_str));
        let dqr = dequantize_auto(out_dir.to_str().unwrap(), dq_dir.to_str().unwrap()).unwrap();
        assert_eq!(dqr["sha256_verified"], Value::Bool(true));
        let dq_st = fs::read(dq_dir.join("model.safetensors")).unwrap();
        let dq_hlen = u64::from_le_bytes(dq_st[0..8].try_into().unwrap()) as usize;
        let (dq_metas, _) = parse_safetensors_header(&dq_st[8..8 + dq_hlen]).unwrap();
        let dq_base = 8 + dq_hlen;
        for (rname, expected_raw) in [
            ("model.layers.0.mlp.gate.weight", &gate1_bytes),
            ("model.layers.0.block_sparse_moe.gate.weight", &gate2_bytes),
            ("model.layers.0.input_layernorm.weight", &norm_bytes),
            ("model.embed_tokens.weight", &emb_bytes),
            ("lm_head.weight", &head_bytes),
            ("model.layers.0.self_attn.q_proj.weight", &qproj_bytes),
            ("model.layers.0.self_attn.k_proj.weight", &k16_proj_bytes),
        ] {
            let dm = dq_metas.iter().find(|t| t.name == rname).unwrap();
            let got = &dq_st[dq_base + dm.data_start as usize..dq_base + dm.data_end as usize];
            assert_eq!(got, expected_raw.as_slice(), "tensor {} altered in {}", rname, mode_str);
        }
    }

    // Tied checkpoint (`tie_word_embeddings: true`, no `lm_head.weight`) MUST keep `ExactFunnel` on `embed_tokens`!
    let src_tied = dir.join("src_tied");
    fs::create_dir_all(&src_tied).unwrap();
    fs::write(
        src_tied.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "architectures": ["Qwen3ForCausalLM"],
            "torch_dtype": "bfloat16",
            "tie_word_embeddings": true
        }))
        .unwrap(),
    )
    .unwrap();
    write_safetensors_file(
        &src_tied.join("model.safetensors"),
        None,
        &[("model.embed_tokens.weight", "BF16", vec![v_rows, hidden], emb_bytes)],
    );
    let out_tied = dir.join("out_tied");
    quantize_model_streaming(&QuantizeModelOpts {
        input: src_tied.to_string_lossy().to_string(),
        output: out_tied.to_string_lossy().to_string(),
        format: ModelOutputFormat::Safetensors,
        mem_max: "auto".to_string(),
        vram_max: "auto".to_string(),
        bitwise_strict: false,
        accuracy_mode: 1,
        disabled_dtypes_mask: 0,
        max_tensors: None,
    })
    .unwrap();
    let tied_st = fs::read(out_tied.join("model.safetensors")).unwrap();
    let tied_hlen = u64::from_le_bytes(tied_st[0..8].try_into().unwrap()) as usize;
    let (tied_metas, _) = parse_safetensors_header(&tied_st[8..8 + tied_hlen]).unwrap();
    let tied_pl_m = tied_metas
        .iter()
        .find(|t| t.name == "model.embed_tokens.lsi4_planes")
        .expect("tied embed_tokens must be quantized");
    let tied_pl = &tied_st[8 + tied_hlen + tied_pl_m.data_start as usize
        ..8 + tied_hlen + tied_pl_m.data_end as usize];
    let (_, tied_ents) = parse_v3_payload_directory(tied_pl).unwrap();
    assert!(tied_ents.iter().any(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE));
    assert!(tied_ents.iter().any(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0));
}

#[test]
fn test_phase3b3_multilayer_downstream_alpha_and_exec_meta_packaging() {
    use lsi4::codec::{
        parse_gpu_exec_meta_from_payload, LSI4_EXEC_META_FLAG_HAS_EMAX_EXP8,
        LSI4_EXEC_META_FLAG_HAS_ROW_ERR_NEXTUP, LSI4_EXEC_META_FLAG_ZERO_F64_GPU_CSR,
        PLANE_FLAG_CSR_PATCH, PLANE_ID_GPU_EXEC_META,
    };

    let dir = EphemeralTestDir::new("phase3b3_downstream_alpha_meta");
    let src_dir = dir.join("src_ckpt");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        src_dir.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "architectures": ["LlamaForCausalLM"],
            "torch_dtype": "bfloat16",
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "vocab_size": 64,
            "tie_word_embeddings": false
        }))
        .unwrap(),
    )
    .unwrap();

    let h = 128usize;
    let v = 64usize;
    let norm_gain = u8_bytes_from_f32_fn(h, "BF16", |i| 1.5 + (i % 4) as f32 * 0.125);
    let make_lin = |salt: usize| {
        u8_bytes_from_f32_fn(h * h, "BF16", |i| {
            let v0 = (((i * 7 + salt * 13) % 15) as f32 - 7.0) * 0.0625;
            if i % 5 == 0 { 0.0 } else { v0 }
        })
    };
    let emb_w = u8_bytes_from_f32_fn(v * h, "BF16", |i| (((i * 3) % 15) as f32 - 7.0) * 0.125);
    let lm_head_w = u8_bytes_from_f32_fn(v * h, "BF16", |i| {
        let sgn = if (i & 1) == 0 { 1.0f32 } else { -1.0f32 };
        let mag = 0.25f32 + ((i * 11 + 3) % 15) as f32 * 0.0625f32;
        sgn * (mag + ((i % 7) as f32) * (1.0f32 / 256.0f32))
    });

    let mut tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
        ("model.embed_tokens.weight", "BF16", vec![v, h], emb_w),
        ("model.layers.0.input_layernorm.weight", "BF16", vec![h], norm_gain.clone()),
        ("model.layers.0.self_attn.q_proj.weight", "BF16", vec![h, h], make_lin(1)),
        ("model.layers.0.mlp.down_proj.weight", "BF16", vec![h, h], make_lin(2)),
        ("model.layers.1.input_layernorm.weight", "BF16", vec![h], norm_gain.clone()),
        ("model.layers.1.self_attn.q_proj.weight", "BF16", vec![h, h], make_lin(3)),
        ("model.layers.1.mlp.down_proj.weight", "BF16", vec![h, h], make_lin(4)),
        ("model.layers.2.input_layernorm.weight", "BF16", vec![h], norm_gain.clone()),
        ("model.layers.2.self_attn.q_proj.weight", "BF16", vec![h, h], make_lin(5)),
        ("model.layers.2.mlp.down_proj.weight", "BF16", vec![h, h], make_lin(6)),
        ("model.layers.3.input_layernorm.weight", "BF16", vec![h], norm_gain.clone()),
        ("model.layers.3.self_attn.q_proj.weight", "BF16", vec![h, h], make_lin(7)),
        ("model.layers.3.mlp.down_proj.weight", "BF16", vec![h, h], make_lin(8)),
        ("model.norm.weight", "BF16", vec![h], norm_gain),
        ("lm_head.weight", "BF16", vec![v, h], lm_head_w),
    ];
    write_safetensors_file(&src_dir.join("model.safetensors"), None, &tensors);
    tensors.clear();

    let out_st_dir = dir.join("out_st");
    let sum_st = quantize_model_streaming(&QuantizeModelOpts {
        input: src_dir.to_string_lossy().to_string(),
        output: out_st_dir.to_string_lossy().to_string(),
        format: ModelOutputFormat::Safetensors,
        mem_max: "8M".to_string(),
        vram_max: "auto".to_string(),
        bitwise_strict: false,
        accuracy_mode: 1,
        disabled_dtypes_mask: 0,
        max_tensors: None,
    })
    .unwrap();
    assert!(sum_st.all_shards_le_native);

    let st_bytes = fs::read(out_st_dir.join("model.safetensors")).unwrap();
    let st_hlen = u64::from_le_bytes(st_bytes[0..8].try_into().unwrap()) as usize;
    let (st_metas, _) = parse_safetensors_header(&st_bytes[8..8 + st_hlen]).unwrap();
    let dbase = 8 + st_hlen;

    let read_desc = |prefix: &str| -> TensorRuntimeDesc {
        let dm = st_metas
            .iter()
            .find(|t| t.name == format!("{}.lsi4_desc", prefix))
            .unwrap_or_else(|| panic!("missing {}.lsi4_desc", prefix));
        let sl = &st_bytes[dbase + dm.data_start as usize..dbase + dm.data_end as usize];
        bytemuck::pod_read_unaligned(&sl[0..64])
    };

    let d0 = read_desc("model.layers.0.self_attn.q_proj");
    let d1 = read_desc("model.layers.1.self_attn.q_proj");
    let d2 = read_desc("model.layers.2.self_attn.q_proj");
    let d3 = read_desc("model.layers.3.self_attn.q_proj");
    let d_head = read_desc("lm_head");

    assert!(d0.downstream_alpha_f32.is_finite() && d0.downstream_alpha_f32 > d1.downstream_alpha_f32);
    assert!(d1.downstream_alpha_f32 > d2.downstream_alpha_f32);
    assert!(d2.downstream_alpha_f32 > d3.downstream_alpha_f32);
    assert!(d3.downstream_alpha_f32 > 1.0);
    assert_eq!(d_head.downstream_alpha_f32, 1.0);

    // Audit 256-byte-aligned PLANE_ID_GPU_EXEC_META on linear & ExactFunnel lm_head payloads.
    let mut saw_lin_meta = false;
    let mut saw_head_meta = false;
    for pm in st_metas.iter().filter(|t| t.name.ends_with(".lsi4_planes")) {
        let pl = &st_bytes[dbase + pm.data_start as usize..dbase + pm.data_end as usize];
        let (_, ents) = parse_v3_payload_directory(pl).unwrap();
        assert!(
            !ents.iter().any(|e| (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 && e.elem_dtype == 7),
            "0 F64 GPU CSR planes allowed in {}",
            pm.name
        );
        if let Some((moff, mhdr, _msl)) = parse_gpu_exec_meta_from_payload(pl).unwrap() {
            assert_eq!(moff % 256, 0, "PLANE_ID_GPU_EXEC_META must be 256B aligned");
            assert_ne!(mhdr.meta_flags_u32 & LSI4_EXEC_META_FLAG_ZERO_F64_GPU_CSR, 0);
            assert!(mhdr.tensor_post_scale.sig24_u32 < (1u32 << 24));
            if pm.name.starts_with("model.layers.0.self_attn.q_proj") {
                saw_lin_meta = true;
                assert_eq!(mhdr.downstream_alpha_f32, d0.downstream_alpha_f32);
                assert_ne!(mhdr.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_EMAX_EXP8, 0);
            }
            if pm.name == "lm_head.lsi4_planes" {
                saw_head_meta = true;
                assert_ne!(mhdr.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_ROW_ERR_NEXTUP, 0);
                assert_eq!(mhdr.row_err_count_u32 as usize, v);
            }
        }
        if !pm.name.contains("norm") && !pm.name.contains("embed_tokens") {
            assert!(
                ents.iter().any(|e| e.tier_id == PLANE_ID_GPU_EXEC_META),
                "expected PLANE_ID_GPU_EXEC_META in {}",
                pm.name
            );
        }
    }
    assert!(saw_lin_meta, "linear layer must carry PLANE_ID_GPU_EXEC_META");
    assert!(saw_head_meta, "ExactFunnel lm_head must carry PLANE_ID_GPU_EXEC_META with next_up row_err");

    let vr_st = verify_auto(out_st_dir.to_str().unwrap(), src_dir.to_str().unwrap(), true).unwrap();
    assert_eq!(vr_st["outcome_lossless_match"], Value::Bool(true));

    // Also verify .lsi4 + model.lsi4.index.json downstream_alpha_f32 propagation.
    let out_lsi4_dir = dir.join("out_lsi4");
    quantize_model_streaming(&QuantizeModelOpts {
        input: src_dir.to_string_lossy().to_string(),
        output: out_lsi4_dir.to_string_lossy().to_string(),
        format: ModelOutputFormat::Lsi4,
        mem_max: "8M".to_string(),
        vram_max: "auto".to_string(),
        bitwise_strict: false,
        accuracy_mode: 1,
        disabled_dtypes_mask: 0,
        max_tensors: None,
    })
    .unwrap();
    let idx_st_json: Value =
        serde_json::from_str(&fs::read_to_string(out_st_dir.join("model.lsi4.index.json")).unwrap())
            .unwrap();
    let st_descs = idx_st_json["tensor_descs"].as_array().unwrap();
    let a0_idx = st_descs
        .iter()
        .find(|e| e["prefix"] == "model.layers.0.self_attn.q_proj")
        .unwrap()["downstream_alpha_f32"]
        .as_f64()
        .unwrap() as f32;
    let a3_idx = st_descs
        .iter()
        .find(|e| e["prefix"] == "model.layers.3.self_attn.q_proj")
        .unwrap()["downstream_alpha_f32"]
        .as_f64()
        .unwrap() as f32;
    assert!(a0_idx > a3_idx && a3_idx > 1.0);

    let mmap_l = MmapLsi4File::open(out_lsi4_dir.join("model.lsi4").to_str().unwrap()).unwrap();
    let (l_metas, _) = parse_safetensors_header(mmap_l.hdr_json_bytes()).unwrap();
    let t0_pos = l_metas
        .iter()
        .position(|t| t.name == "model.layers.0.self_attn.q_proj.weight")
        .unwrap();
    let t3_pos = l_metas
        .iter()
        .position(|t| t.name == "model.layers.3.self_attn.q_proj.weight")
        .unwrap();
    let l_a0 = mmap_l.runtime_descs()[t0_pos].downstream_alpha_f32;
    let l_a3 = mmap_l.runtime_descs()[t3_pos].downstream_alpha_f32;
    assert!(l_a0 > l_a3 && l_a3 > 1.0);
    let vr_l = verify_auto(out_lsi4_dir.to_str().unwrap(), src_dir.to_str().unwrap(), true).unwrap();
    assert_eq!(vr_l["outcome_lossless_match"], Value::Bool(true));
}

#[test]
fn test_phase3b3_canonical_preswizzled_gptq_nvfp4_fp8_int8_codec() {
    use lsi4::codec::{
        decode_bitlock_v3, encode_canonical_fp8_matrix_core, encode_canonical_gptq_awq_matrix_core,
        encode_canonical_int8_matrix_core, encode_canonical_nvfp4_matrix_core,
        parse_gpu_exec_meta_from_payload, parse_swizzled_tile_plane_header, v3_plane_slice,
        DisabledDtypesMask, DtypeCode, PLANE_FLAG_SWIZZLED_EVEN_ODD, TILE_SUBFMT_ASYM_AFFINE_INT4,
    };
    use lsi4::common::float_formats::{e2m1_nib_to_f32, f32_to_ue4m3_byte_exact, ue4m3_to_f32};
    use lsi4::runtime_exec::{Lsi4Runtime, LSI4_DTYPE_BF16, LSI4_DTYPE_F32};

    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();

    let m = 32usize;
    let k = 128usize;
    let group_size = 64usize;
    let num_groups = k / group_size;

    // 1a) Canonical 0..K GPTQ (`subfmt 14` compact affine INT4, AutoGPTQ `qzeros + 1`).
    let mut norm_qweight_u8 = vec![0u8; m * (k / 2)];
    for rg in 0..m {
        for kg in 0..k {
            let nib = ((rg * 3 + kg * 5 + 1) & 0xF) as u8;
            norm_qweight_u8[rg * (k / 2) + (kg / 2)] |= nib << ((kg & 1) * 4);
        }
    }
    let mut qzeros_i32 = vec![0u32; num_groups * (m / 8)];
    for g in 0..num_groups {
        for rg in 0..m {
            let zp_minus1 = ((g + rg) % 7) as u32; // actual zp = zp_minus1 + 1
            qzeros_i32[g * (m / 8) + (rg / 8)] |= zp_minus1 << ((rg & 7) * 4);
        }
    }
    let mut scales_bf16 = Vec::with_capacity(num_groups * m * 2);
    for g in 0..num_groups {
        for rg in 0..m {
            let sc = 0.0625f32 * (1.0 + ((g + rg) % 4) as f32 * 0.5);
            scales_bf16.extend_from_slice(&f32_to_bf16_bits(sc).to_le_bytes());
        }
    }
    let enc_gptq = encode_canonical_gptq_awq_matrix_core(
        &norm_qweight_u8,
        &scales_bf16,
        DtypeCode::BF16,
        Some(bytemuck::cast_slice(&qzeros_i32)),
        true,
        None,
        group_size,
        m,
        k,
        true,
        DisabledDtypesMask(0),
        1.0,
    )
    .unwrap();
    assert!(!enc_gptq.passthrough_preferred);
    assert!(enc_gptq.payload.len() <= m * k * 2);
    let (_, g_ents) = parse_v3_payload_directory(&enc_gptq.payload).unwrap();
    let sw_ent = g_ents
        .iter()
        .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
        .unwrap();
    let shdr = parse_swizzled_tile_plane_header(v3_plane_slice(&enc_gptq.payload, sw_ent).unwrap()).unwrap();
    assert_eq!(shdr.subfmt, TILE_SUBFMT_ASYM_AFFINE_INT4);
    assert!(parse_gpu_exec_meta_from_payload(&enc_gptq.payload).unwrap().is_some());

    let x_f32: Vec<f32> = (0..k).map(|j| ((j % 13) as f32 - 6.0) * 0.25).collect();
    let x_bf16: Vec<u8> = x_f32
        .iter()
        .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
        .collect();
    let x_bf16_f64: Vec<f64> = x_f32
        .iter()
        .map(|&v| f32::from_bits((f32_to_bf16_bits(v) as u32) << 16) as f64)
        .collect();
    let mut y_gptq_bytes = vec![0u8; m * 4];
    rt_cpu
        .exec_linear_desc(
            &enc_gptq.desc,
            enc_gptq.payload.as_ptr() as *const c_void,
            enc_gptq.payload.len(),
            None,
            x_bf16.as_ptr() as *const c_void,
            y_gptq_bytes.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            1,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    for rg in 0..m {
        let mut expected = 0.0f64;
        for kg in 0..k {
            let g = kg / group_size;
            let byte = norm_qweight_u8[rg * (k / 2) + (kg / 2)];
            let nib = (if (kg & 1) == 0 { byte & 0xF } else { byte >> 4 }) as i32;
            let zp = (((qzeros_i32[g * (m / 8) + (rg / 8)] >> ((rg & 7) * 4)) & 0xF) + 1) as i32;
            let sc_off = (g * m + rg) * 2;
            let sc_bits = u16::from_le_bytes([scales_bf16[sc_off], scales_bf16[sc_off + 1]]);
            let sc = f32::from_bits((sc_bits as u32) << 16) as f64;
            expected += ((nib - zp) as f64) * sc * x_bf16_f64[kg];
        }
        let got = f32::from_le_bytes(y_gptq_bytes[rg * 4..rg * 4 + 4].try_into().unwrap()) as f64;
        assert!(
            (got - expected).abs() <= 1e-4,
            "GPTQ subfmt 14 row {} mismatch: got={} expected={}",
            rg,
            got,
            expected
        );
    }

    // 1b) Non-contiguous `desc_act` `g_idx` GPTQ -> canonical `0..K` `BF16` Matrix-Core pre-swizzle (`0` runtime `perm_k`).
    let g_idx_perm: Vec<u32> = (0..k).map(|kg| (kg % num_groups) as u32).collect();
    let enc_desc_act = encode_canonical_gptq_awq_matrix_core(
        &norm_qweight_u8,
        &scales_bf16,
        DtypeCode::BF16,
        Some(bytemuck::cast_slice(&qzeros_i32)),
        true,
        Some(&g_idx_perm),
        group_size,
        m,
        k,
        true,
        DisabledDtypesMask(0),
        1.0,
    )
    .unwrap();
    assert!(enc_desc_act.payload.len() <= m * k * 2);
    let mut dec_da = Vec::new();
    decode_bitlock_v3(&enc_desc_act.desc, &enc_desc_act.payload, &mut dec_da).unwrap();
    for rg in 0..m {
        for kg in 0..k {
            let g = g_idx_perm[kg] as usize;
            let byte = norm_qweight_u8[rg * (k / 2) + (kg / 2)];
            let nib = (if (kg & 1) == 0 { byte & 0xF } else { byte >> 4 }) as i32;
            let zp = (((qzeros_i32[g * (m / 8) + (rg / 8)] >> ((rg & 7) * 4)) & 0xF) + 1) as i32;
            let sc_off = (g * m + rg) * 2;
            let sc_bits = u16::from_le_bytes([scales_bf16[sc_off], scales_bf16[sc_off + 1]]);
            let sc = f32::from_bits((sc_bits as u32) << 16);
            let exp_bf16 = f32_to_bf16_bits(((nib - zp) as f32) * sc);
            let idx = (rg * k + kg) * 2;
            let got_bf16 = u16::from_le_bytes([dec_da[idx], dec_da[idx + 1]]);
            assert_eq!(got_bf16, exp_bf16, "desc_act (r={}, k={}) mismatch", rg, kg);
        }
    }

    // 2) Canonical NVFP4: respects default DISABLE_FP4, succeeds under --fp4=true override, folds 1/wgs.
    let m_nv = 64usize;
    let k_nv = 256usize;
    let packed_nvfp4: Vec<u8> = (0..(m_nv * (k_nv / 2)))
        .map(|i| if i % 3 == 0 { 0x21u8 } else { 0x00u8 })
        .collect();
    let ue4m3_scales: Vec<u8> = (0..(m_nv * (k_nv / 16)))
        .map(|i| f32_to_ue4m3_byte_exact(0.5 * (1.0 + (i % 2) as f32)))
        .collect();
    let enc_nv_disabled = encode_canonical_nvfp4_matrix_core(
        &packed_nvfp4,
        &ue4m3_scales,
        Some(0.25),
        m_nv,
        k_nv,
        DisabledDtypesMask(DISABLE_FP4),
        1.0,
    )
    .unwrap();
    assert!(
        enc_nv_disabled.passthrough_preferred,
        "default DISABLE_FP4 policy must route NVFP4 pre-swizzle to passthrough"
    );
    let enc_nvfp4 = encode_canonical_nvfp4_matrix_core(
        &packed_nvfp4,
        &ue4m3_scales,
        Some(0.25), // 1 / wgs = 4.0 folded offline into tensor_scale_secondary
        m_nv,
        k_nv,
        DisabledDtypesMask(0),
        1.0,
    )
    .unwrap();
    assert!(!enc_nvfp4.passthrough_preferred);
    assert!(enc_nvfp4.payload.len() <= packed_nvfp4.len() + ue4m3_scales.len());
    assert_eq!(enc_nvfp4.desc.tensor_scale_secondary, 4.0f32);
    assert!(parse_gpu_exec_meta_from_payload(&enc_nvfp4.payload).unwrap().is_some());
    let x_nv_f32: Vec<f32> = (0..k_nv).map(|j| ((j % 13) as f32 - 6.0) * 0.25).collect();
    let x_nv_bf16: Vec<u8> = x_nv_f32
        .iter()
        .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
        .collect();
    let x_nv_bf16_f64: Vec<f64> = x_nv_f32
        .iter()
        .map(|&v| f32::from_bits((f32_to_bf16_bits(v) as u32) << 16) as f64)
        .collect();
    let mut y_nv_bytes = vec![0u8; m_nv * 4];
    let mut nv_aux = lsi4::runtime_exec::Lsi4AuxTensors::default();
    nv_aux.weight_scale_ptr = ue4m3_scales.as_ptr() as *const c_void;
    nv_aux.scale_dtype = lsi4::runtime_exec::LSI4_DTYPE_UE4M3;
    nv_aux.scale_kind = lsi4::runtime_exec::LSI4_SCALE_PER_BLK16;
    nv_aux.scale_rows = m_nv as u32;
    nv_aux.scale_cols = (k_nv / 16) as u32;
    rt_cpu
        .exec_linear_desc(
            &enc_nvfp4.desc,
            enc_nvfp4.payload.as_ptr() as *const c_void,
            enc_nvfp4.payload.len(),
            Some(&nv_aux),
            x_nv_bf16.as_ptr() as *const c_void,
            y_nv_bytes.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            1,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    for rg in 0..m_nv {
        let mut exp_nv = 0.0f64;
        for kg in 0..k_nv {
            let byte = packed_nvfp4[rg * (k_nv / 2) + (kg / 2)];
            let nib = if (kg & 1) == 0 { byte & 0xF } else { byte >> 4 };
            let bs = ue4m3_to_f32(ue4m3_scales[rg * (k_nv / 16) + (kg / 16)]) as f64;
            exp_nv += (e2m1_nib_to_f32(nib) as f64) * bs * 4.0 * x_nv_bf16_f64[kg];
        }
        let got_nv = f32::from_le_bytes(y_nv_bytes[rg * 4..rg * 4 + 4].try_into().unwrap()) as f64;
        assert!((got_nv - exp_nv).abs() <= 1e-4, "NVFP4 row {} mismatch: got={} exp={}", rg, got_nv, exp_nv);
    }

    // 3) Canonical FP8 & INT8 Matrix-Core pre-swizzlers (`stored_bytes <= native_bytes`).
    let fp8_raw: Vec<u8> = (0..(m * k))
        .map(|i| if i % 2 == 0 { 0u8 } else { f32_to_e4m3_byte(((i % 7) as f32 - 3.0) * 0.5) })
        .collect();
    let enc_fp8 = encode_canonical_fp8_matrix_core(
        &fp8_raw,
        DtypeCode::F8E4M3,
        None,
        1,
        1,
        m,
        k,
        DisabledDtypesMask(0),
        1.0,
    )
    .unwrap();
    assert!(enc_fp8.payload.len() <= fp8_raw.len());

    let int8_raw: Vec<u8> = (0..(m * k))
        .map(|i| if i % 2 == 0 { 0u8 } else { (((i % 9) as i8) - 4) as u8 })
        .collect();
    let enc_int8 = encode_canonical_int8_matrix_core(
        &int8_raw,
        None,
        m,
        k,
        DisabledDtypesMask(0),
        1.0,
    )
    .unwrap();
    assert!(enc_int8.payload.len() <= int8_raw.len());
}

/// Verify Phase 6.5 universal `.safetensors` & `.lsi4` multimodal (audio `Conv1d`, vision/video
/// `Conv2d`/`Conv3d`, `3D` `pos_embed`/`cls_token`/`embed_positions`, standalone `2D` `query_tokens`
/// / `in_proj_weight`, unaligned SigLIP `1152 <-> 4304`, nested tied `language_model` `embed_tokens`
/// & nested `language_model.lm_head`), expert-aligned `L3MC` multi-chunk `MoeExpert3D`, and fused
/// `3D` `gate_up_proj` `create_moe_experts_plan_stacked` execution parity (aligned & unaligned `inter_dim`).
#[test]
fn test_phase65_multimodal_audio_video_siglip_and_diverse_moe_packaging() {
    use lsi4::common::gpu_abi_layout::DESC_FLAG_TIED_EMBED_LM_HEAD;
    use lsi4::runtime::{Lsi4MoeExpertTriplet, Lsi4MoeProjInput, Lsi4Runtime, LSI4_DTYPE_BF16};

    let dir = EphemeralTestDir::new("phase65_multimodal_moe");
    let make_bf16 = |elems: usize, salt: usize| -> Vec<u8> {
        u8_bytes_from_f32_fn(elems, "BF16", |i| {
            if (i + salt) % 4 == 0 {
                0.0
            } else {
                let sgn = if ((i + salt) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                let mag = 0.125f32 * (((i * 7 + salt * 11) % 7 + 1) as f32);
                sgn * mag
            }
        })
    };

    // 1. Multimodal VLM + Audio + Diverse 2D/3D MoE checkpoint with nested `text_config.tie_word_embeddings: true`
    let in_mm = dir.join("in_multimodal");
    fs::create_dir_all(&in_mm).unwrap();
    fs::write(
        in_mm.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "architectures": ["Qwen2VLForConditionalGeneration"],
            "tie_word_embeddings": false,
            "vision_config": { "hidden_size": 1152, "intermediate_size": 4304 },
            "audio_config": { "d_model": 64 },
            "text_config": {
                "torch_dtype": "bfloat16",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "tie_word_embeddings": true
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let conv1_w = make_bf16(64 * 128 * 3, 1);
    let conv2_w = make_bf16(64 * 64 * 3, 2);
    let pos_conv_w = make_bf16(64 * 16 * 32, 3);
    let audio_pos_3d = make_bf16(1 * 32 * 64, 4);
    let patch_conv2d = make_bf16(64 * 3 * 14 * 14, 5);
    let video_conv3d = make_bf16(32 * 3 * 2 * 7 * 7, 6);
    let vis_pos_3d = make_bf16(1 * 16 * 64, 7);
    let vis_cls_3d = make_bf16(1 * 1 * 64, 8);
    let query_tok_2d = make_bf16(32 * 64, 9);
    let in_proj_2d = make_bf16(192 * 64, 10);
    let vis_pos_emb_2d = make_bf16(64 * 64, 11);
    let siglip_fc1 = make_bf16(64 * 4304, 12); // unaligned 4304 = 67 * 64 + 16
    let siglip_fc2 = make_bf16(1152 * 64, 13); // exact SigLIP 1152 hidden size
    let mm_proj = make_bf16(64 * 1152, 14);
    let nested_tied_emb = u8_bytes_from_f32_fn(64 * 64, "BF16", |i| {
        let sgn = if (i & 1) == 0 { 1.0f32 } else { -1.0f32 };
        sgn * (0.25f32 + ((i * 13 + 5) % 15) as f32 * 0.0625f32 + ((i % 7) as f32) / 256.0f32)
    });
    let router_gate = make_bf16(32 * 128, 15);
    let shared_exp_gate = make_bf16(2 * 64, 16); // tiny 256B router gate -> stays native Passthrough under Rule #1 size gate
    let shared_exp_down = make_bf16(64 * 64, 17);
    let exp2d_gate = make_bf16(32 * 64, 18);
    let exp2d_w1 = make_bf16(32 * 64, 19);
    let exp3d_gu = make_bf16(4 * 64 * 64, 20);
    let exp3d_down = make_bf16(4 * 64 * 32, 21);
    let exp3d_w1 = make_bf16(4 * 32 * 64, 22);
    let exp3d_w2 = make_bf16(4 * 64 * 32, 23);
    let exp3d_w3 = make_bf16(4 * 32 * 64, 24);
    let depthwise_conv = make_bf16(64 * 1 * 4, 25);

    write_safetensors_file(
        &in_mm.join("model.safetensors"),
        None,
        &[
            ("audio_tower.conv1.weight", "BF16", vec![64, 128, 3], conv1_w),
            ("audio_tower.conv2.weight", "BF16", vec![64, 64, 3], conv2_w),
            ("audio_tower.pos_conv_embed.conv.weight", "BF16", vec![64, 16, 32], pos_conv_w),
            ("mamba.conv1d.weight", "BF16", vec![64, 1, 4], depthwise_conv),
            ("audio_tower.embed_positions.weight", "BF16", vec![1, 32, 64], audio_pos_3d),
            ("vision_tower.patch_embed.proj.weight", "BF16", vec![64, 3, 14, 14], patch_conv2d),
            ("visual.patch_embed.proj.weight", "BF16", vec![32, 3, 2, 7, 7], video_conv3d),
            ("vision_tower.pos_embed", "BF16", vec![1, 16, 64], vis_pos_3d),
            ("vision_tower.cls_token", "BF16", vec![1, 1, 64], vis_cls_3d),
            ("qformer.query_tokens", "BF16", vec![32, 64], query_tok_2d),
            ("vision_tower.attn.in_proj_weight", "BF16", vec![192, 64], in_proj_2d),
            ("vision_tower.embeddings.position_embedding.weight", "BF16", vec![64, 64], vis_pos_emb_2d),
            ("vision_tower.encoder.layers.0.mlp.fc1.weight", "BF16", vec![64, 4304], siglip_fc1),
            ("vision_tower.encoder.layers.0.mlp.fc2.weight", "BF16", vec![1152, 64], siglip_fc2),
            ("multi_modal_projector.linear_1.weight", "BF16", vec![64, 1152], mm_proj),
            ("language_model.model.embed_tokens.weight", "BF16", vec![64, 64], nested_tied_emb),
            ("language_model.model.layers.0.mlp.gate.weight", "BF16", vec![32, 128], router_gate),
            ("language_model.model.layers.0.mlp.shared_expert_gate.weight", "BF16", vec![2, 64], shared_exp_gate),
            ("language_model.model.layers.0.mlp.shared_expert.down_proj.weight", "BF16", vec![64, 64], shared_exp_down),
            ("language_model.model.layers.0.mlp.experts.0.gate_proj.weight", "BF16", vec![32, 64], exp2d_gate),
            ("language_model.model.layers.0.block_sparse_moe.experts.0.w1.weight", "BF16", vec![32, 64], exp2d_w1),
            ("language_model.model.layers.0.mlp.experts.gate_up_proj", "BF16", vec![4, 64, 64], exp3d_gu),
            ("language_model.model.layers.0.mlp.experts.down_proj", "BF16", vec![4, 64, 32], exp3d_down),
            ("language_model.model.layers.1.block_sparse_moe.experts.w1", "BF16", vec![4, 32, 64], exp3d_w1),
            ("language_model.model.layers.1.block_sparse_moe.experts.w2", "BF16", vec![4, 64, 32], exp3d_w2),
            ("language_model.model.layers.1.block_sparse_moe.experts.w3", "BF16", vec![4, 32, 64], exp3d_w3),
        ],
    );

    let out_mm = dir.join("out_multimodal");
    let sum_mm = quantize_model_streaming(&QuantizeModelOpts {
        input: in_mm.to_string_lossy().to_string(),
        output: out_mm.to_string_lossy().to_string(),
        format: ModelOutputFormat::Both,
        mem_max: "64M".to_string(),
        vram_max: "auto".to_string(),
        bitwise_strict: false,
        accuracy_mode: 1,
        disabled_dtypes_mask: 0,
        max_tensors: None,
    })
    .unwrap();
    assert!(sum_mm.all_shards_le_native);
    assert!(sum_mm.output_total_bytes < sum_mm.orig_total_bytes);

    let st_mm = fs::read(out_mm.join("model.safetensors")).unwrap();
    let st_hlen = u64::from_le_bytes(st_mm[0..8].try_into().unwrap()) as usize;
    let (st_metas, _) = parse_safetensors_header(&st_mm[8..8 + st_hlen]).unwrap();
    let st_dbase = 8 + st_hlen;
    let has_tensor = |name: &str| st_metas.iter().any(|t| t.name == name);

    // Depthwise (shape[1] == 1) convs, 3D positional/token buffers, and standalone 2D raw Parameters stay verbatim Passthrough
    for exact_native_name in [
        "mamba.conv1d.weight",
        "audio_tower.embed_positions.weight",
        "vision_tower.pos_embed",
        "vision_tower.cls_token",
        "qformer.query_tokens",
        "vision_tower.attn.in_proj_weight",
        "language_model.model.layers.0.mlp.shared_expert_gate.weight",
    ] {
        assert!(
            has_tensor(exact_native_name),
            "expected native passthrough tensor {}",
            exact_native_name
        );
    }

    // Eligible 3D/4D/5D Conv1d/Conv2d/Conv3d, 2D Linear / Embedding (including unaligned SigLIP 1152 <-> 4304), nested tied embed, and 2D/3D MoE are quantized
    for quant_prefix in [
        "audio_tower.conv1",
        "audio_tower.conv2",
        "audio_tower.pos_conv_embed.conv",
        "vision_tower.patch_embed.proj",
        "visual.patch_embed.proj",
        "vision_tower.embeddings.position_embedding",
        "vision_tower.encoder.layers.0.mlp.fc1",
        "vision_tower.encoder.layers.0.mlp.fc2",
        "multi_modal_projector.linear_1",
        "language_model.model.embed_tokens",
        "language_model.model.layers.0.mlp.gate",
        "language_model.model.layers.0.mlp.shared_expert.down_proj",
        "language_model.model.layers.0.mlp.experts.0.gate_proj",
        "language_model.model.layers.0.block_sparse_moe.experts.0.w1",
        "language_model.model.layers.0.mlp.experts.gate_up_proj",
        "language_model.model.layers.0.mlp.experts.down_proj",
        "language_model.model.layers.1.block_sparse_moe.experts.w1",
        "language_model.model.layers.1.block_sparse_moe.experts.w2",
        "language_model.model.layers.1.block_sparse_moe.experts.w3",
    ] {
        assert!(
            has_tensor(&format!("{}.lsi4_desc", quant_prefix)),
            "expected quantized {}.lsi4_desc",
            quant_prefix
        );
    }

    // Nested `text_config.tie_word_embeddings: true` tags `language_model.model.embed_tokens` with ExactFunnel & TIED flag
    let emb_desc_m = st_metas
        .iter()
        .find(|t| t.name == "language_model.model.embed_tokens.lsi4_desc")
        .unwrap();
    let emb_desc = TensorRuntimeDesc::from_bytes(
        st_mm[st_dbase + emb_desc_m.data_start as usize..st_dbase + emb_desc_m.data_end as usize]
            .try_into()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(emb_desc.role, TensorRole::EmbedOrTiedLmHead as u8);
    assert_ne!(emb_desc.flags & DESC_FLAG_TIED_EMBED_LM_HEAD, 0);
    let emb_pl_m = st_metas
        .iter()
        .find(|t| t.name == "language_model.model.embed_tokens.lsi4_planes")
        .unwrap();
    let emb_pl = &st_mm[st_dbase + emb_pl_m.data_start as usize..st_dbase + emb_pl_m.data_end as usize];
    let (_, emb_ents) = parse_v3_payload_directory(emb_pl).unwrap();
    assert!(emb_ents.iter().any(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE));
    assert!(emb_ents.iter().any(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0));

    let vr_mm = verify_auto(out_mm.to_str().unwrap(), in_mm.to_str().unwrap(), true).unwrap();
    assert_eq!(vr_mm["outcome_lossless_match"], Value::Bool(true));
    let dq_mm = dir.join("dq_multimodal");
    let dqr_mm = dequantize_auto(out_mm.to_str().unwrap(), dq_mm.to_str().unwrap()).unwrap();
    assert_eq!(dqr_mm["sha256_verified"], Value::Bool(true));

    // Also verify standalone nested `language_model.lm_head.weight` (untied)
    let in_untied_vlm = dir.join("in_untied_vlm.safetensors");
    let out_untied_vlm = dir.join("out_untied_vlm.safetensors");
    write_safetensors_file(
        &in_untied_vlm,
        None,
        &[(
            "language_model.lm_head.weight",
            "BF16",
            vec![64, 64],
            make_bf16(64 * 64, 31),
        )],
    );
    quantize_model_streaming(&QuantizeModelOpts {
        input: in_untied_vlm.to_string_lossy().to_string(),
        output: out_untied_vlm.to_string_lossy().to_string(),
        format: ModelOutputFormat::Safetensors,
        mem_max: "64M".to_string(),
        vram_max: "auto".to_string(),
        bitwise_strict: false,
        accuracy_mode: 1,
        disabled_dtypes_mask: 0,
        max_tensors: None,
    })
    .unwrap();
    let vr_uv = verify_auto(out_untied_vlm.to_str().unwrap(), in_untied_vlm.to_str().unwrap(), false).unwrap();
    assert_eq!(vr_uv["outcome_lossless_match"], Value::Bool(true));

    // 2. Expert-aligned `L3MC` multi-chunk `MoeExpert3D` (`--mem-max 8M` -> 1 MiB target chunk):
    // `[6, 48, 4096]` BF16 = 2.25 MiB (`m_rows = 48`); raw 16-row chunk would be `128` rows (splitting expert 2),
    // whereas `align_chunk_rows_for_role` aligns `chunk_rows` to `96` (`2 * 48`) so `rows_c % 48 == 0` on every chunk!
    let in_mc_moe = dir.join("in_mc_moe.safetensors");
    let out_mc_moe = dir.join("out_mc_moe.safetensors");
    let out_mc_lsi4 = dir.join("out_mc_moe.lsi4");
    write_safetensors_file(
        &in_mc_moe,
        None,
        &[(
            "model.layers.0.mlp.experts.gate_up_proj",
            "BF16",
            vec![6, 48, 4096],
            make_bf16(6 * 48 * 4096, 41),
        )],
    );
    for (fmt, out_p) in [
        (ModelOutputFormat::Safetensors, &out_mc_moe),
        (ModelOutputFormat::Lsi4, &out_mc_lsi4),
    ] {
        quantize_model_streaming(&QuantizeModelOpts {
            input: in_mc_moe.to_string_lossy().to_string(),
            output: out_p.to_string_lossy().to_string(),
            format: fmt,
            mem_max: "8M".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: false,
            accuracy_mode: 1,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        })
        .unwrap();
        let vr = verify_auto(out_p.to_str().unwrap(), in_mc_moe.to_str().unwrap(), false).unwrap();
        assert_eq!(vr["outcome_lossless_match"], Value::Bool(true));
    }
    let mc_bytes = fs::read(&out_mc_moe).unwrap();
    let mc_hlen = u64::from_le_bytes(mc_bytes[0..8].try_into().unwrap()) as usize;
    let (mc_metas, _) = parse_safetensors_header(&mc_bytes[8..8 + mc_hlen]).unwrap();
    let mc_dbase = 8 + mc_hlen;
    let mc_pm = mc_metas
        .iter()
        .find(|t| t.name == "model.layers.0.mlp.experts.gate_up_proj.lsi4_planes")
        .unwrap();
    let mc_pl = &mc_bytes[mc_dbase + mc_pm.data_start as usize..mc_dbase + mc_pm.data_end as usize];
    assert_eq!(
        u32::from_le_bytes(mc_pl[0..4].try_into().unwrap()),
        MULTI_CHUNK_MAGIC
    );
    let nc = u32::from_le_bytes(mc_pl[4..8].try_into().unwrap()) as usize;
    assert_eq!(nc, 3, "6 experts * 48 rows at 96 rows/chunk must form 3 whole-expert chunks");
    for ci in 0..nc {
        let base = 8 + ci * 16;
        let rows_c = u32::from_le_bytes(mc_pl[base + 12..base + 16].try_into().unwrap()) as usize;
        assert_eq!(rows_c % 48, 0, "chunk {} split an expert: rows_c={}", ci, rows_c);
    }

    // 3. Fused 3D `gate_up_proj` `[E, 2 * I, H]` passed as both `gate` and `up` in
    // `create_moe_experts_plan_stacked` vs per-expert `[I, H]` `create_moe_experts_plan_per_expert`
    // across both 16-aligned (`inter_dim = 32`) and unaligned (`inter_dim = 24`) intermediate dimensions!
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();

    for inter_dim in [32usize, 24usize] {
        let num_experts = 4usize;
        let hidden_dim = 64usize;
        let n_tok = 5usize;
        let top_k = 2usize;

        let mut fused_gu_raw = Vec::with_capacity(num_experts * 2 * inter_dim * hidden_dim * 2);
        let mut stacked_down_raw = Vec::with_capacity(num_experts * hidden_dim * inter_dim * 2);
        let mut per_exp_tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();

        for eid in 0..num_experts {
            let g_e = make_bf16(inter_dim * hidden_dim, 100 + eid * 3);
            let u_e = make_bf16(inter_dim * hidden_dim, 101 + eid * 3);
            let d_e = make_bf16(hidden_dim * inter_dim, 102 + eid * 3);
            fused_gu_raw.extend_from_slice(&g_e);
            fused_gu_raw.extend_from_slice(&u_e);
            stacked_down_raw.extend_from_slice(&d_e);
            per_exp_tensors.push((
                format!("experts.{}.gate_proj.weight", eid),
                "BF16",
                vec![inter_dim, hidden_dim],
                g_e,
            ));
            per_exp_tensors.push((
                format!("experts.{}.up_proj.weight", eid),
                "BF16",
                vec![inter_dim, hidden_dim],
                u_e,
            ));
            per_exp_tensors.push((
                format!("experts.{}.down_proj.weight", eid),
                "BF16",
                vec![hidden_dim, inter_dim],
                d_e,
            ));
        }
        per_exp_tensors.push((
            "experts.gate_up_proj".to_string(),
            "BF16",
            vec![num_experts, 2 * inter_dim, hidden_dim],
            fused_gu_raw,
        ));
        per_exp_tensors.push((
            "experts.down_proj".to_string(),
            "BF16",
            vec![num_experts, hidden_dim, inter_dim],
            stacked_down_raw,
        ));

        let in_f = dir.join(format!("in_fused_i{}.safetensors", inter_dim));
        let out_f = dir.join(format!("out_fused_i{}.safetensors", inter_dim));
        let borrowed: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = per_exp_tensors
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone()))
            .collect();
        write_safetensors_file(&in_f, None, &borrowed);
        quantize_model_streaming(&QuantizeModelOpts {
            input: in_f.to_string_lossy().to_string(),
            output: out_f.to_string_lossy().to_string(),
            format: ModelOutputFormat::Safetensors,
            mem_max: "64M".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: false,
            accuracy_mode: 1,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        })
        .unwrap();

        let q_bytes = fs::read(&out_f).unwrap();
        let q_hlen = u64::from_le_bytes(q_bytes[0..8].try_into().unwrap()) as usize;
        let (q_metas, _) = parse_safetensors_header(&q_bytes[8..8 + q_hlen]).unwrap();
        let q_dbase = 8 + q_hlen;
        let load_q = |prefix: &str| -> (TensorRuntimeDesc, &[u8]) {
            let dm = q_metas
                .iter()
                .find(|t| t.name == format!("{}.lsi4_desc", prefix))
                .unwrap_or_else(|| panic!("missing {}.lsi4_desc", prefix));
            let pm = q_metas
                .iter()
                .find(|t| t.name == format!("{}.lsi4_planes", prefix))
                .unwrap_or_else(|| panic!("missing {}.lsi4_planes", prefix));
            let d = TensorRuntimeDesc::from_bytes(
                q_bytes[q_dbase + dm.data_start as usize..q_dbase + dm.data_end as usize]
                    .try_into()
                    .unwrap(),
            )
            .unwrap();
            let p = &q_bytes[q_dbase + pm.data_start as usize..q_dbase + pm.data_end as usize];
            (d, p)
        };

        let (gu_desc, gu_pl) = load_q("experts.gate_up_proj");
        let (dn_desc, dn_pl) = load_q("experts.down_proj");
        assert_eq!(gu_desc.m_rows as usize, 2 * inter_dim);
        assert_eq!(dn_desc.k_cols as usize, inter_dim);

        let gu_inp = Lsi4MoeProjInput {
            desc: &gu_desc,
            planes_ptr: gu_pl.as_ptr() as *const c_void,
            planes_len: gu_pl.len(),
            aux: None,
            mem_flags: LSI4_MEM_ALL_HOST,
        };
        let dn_inp = Lsi4MoeProjInput {
            desc: &dn_desc,
            planes_ptr: dn_pl.as_ptr() as *const c_void,
            planes_len: dn_pl.len(),
            aux: None,
            mem_flags: LSI4_MEM_ALL_HOST,
        };
        let fused_plan = rt_cpu
            .create_moe_experts_plan_stacked(gu_inp, gu_inp, dn_inp)
            .unwrap();
        assert_eq!(fused_plan.inter_dim as usize, inter_dim);
        assert_eq!(fused_plan.hidden_dim as usize, hidden_dim);
        assert_eq!(fused_plan.num_experts as usize, num_experts);

        let per_loaded: Vec<_> = (0..num_experts)
            .map(|eid| {
                (
                    load_q(&format!("experts.{}.gate_proj", eid)),
                    load_q(&format!("experts.{}.up_proj", eid)),
                    load_q(&format!("experts.{}.down_proj", eid)),
                )
            })
            .collect();
        let triplets: Vec<Lsi4MoeExpertTriplet<'_>> = per_loaded
            .iter()
            .map(|((gd, gp), (ud, up), (dd, dp))| Lsi4MoeExpertTriplet {
                gate: Lsi4MoeProjInput {
                    desc: gd,
                    planes_ptr: gp.as_ptr() as *const c_void,
                    planes_len: gp.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
                up: Lsi4MoeProjInput {
                    desc: ud,
                    planes_ptr: up.as_ptr() as *const c_void,
                    planes_len: up.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
                down: Lsi4MoeProjInput {
                    desc: dd,
                    planes_ptr: dp.as_ptr() as *const c_void,
                    planes_len: dp.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
            })
            .collect();
        let per_plan = rt_cpu.create_moe_experts_plan_per_expert(&triplets).unwrap();

        let x_bf16 = make_bf16(n_tok * hidden_dim, 200 + inter_dim);
        let eids: [i32; 10] = [0, 2, 1, 3, 2, 0, 3, 1, 0, 3];
        let ews: [f32; 10] = [0.625, 0.375, 0.5, 0.5, 0.75, 0.25, 0.875, 0.125, 0.5, 0.5];
        let mut y_fused = vec![0u8; n_tok * hidden_dim * 2];
        let mut y_per = vec![0u8; n_tok * hidden_dim * 2];

        rt_cpu
            .exec_moe_experts_plan(
                &fused_plan,
                x_bf16.as_ptr() as *const c_void,
                eids.as_ptr() as *const c_void,
                ews.as_ptr() as *const c_void,
                y_fused.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        rt_cpu
            .exec_moe_experts_plan(
                &per_plan,
                x_bf16.as_ptr() as *const c_void,
                eids.as_ptr() as *const c_void,
                ews.as_ptr() as *const c_void,
                y_per.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        assert_eq!(
            y_fused, y_per,
            "fused 3D gate_up_proj diverged from per-expert MoE for inter_dim={}",
            inter_dim
        );
    }
}

/// Verify Stage 6.5-Conv-2A zero-unpack `Conv1d` (`[384, 128, 3]`), `Conv2d` (`[1152, 3, 14, 14]`
/// SigLIP `patch_embed`), `Conv3d` (`[1280, 3, 2, 14, 14]` video `patch_embed`), grouped `Conv1d`
/// (`groups = 4, C_out = 64` via `Lsi4MoeGroupedPlan` and `groups = 2, C_out = 48` unaligned `m_g = 24`),
/// and depthwise `[64, 1, 4]` `Passthrough` across `.safetensors` + `.lsi4` packaging, `verify_auto`,
/// `dequantize_auto`, and live `gfx1201` GPU execution (`Lsi4ConvPlan` + C-ABI `lsi4_conv_plan_*` +
/// `lsi4_exec_conv3d_desc`) against an explicit 5D reference convolution across `BF16`, `FP16`, and `FP32`.
#[test]
fn test_phase65_conv1d_conv2d_conv3d_zero_unpack_packaging_and_gpu_parity() {
    use common::{
        encode_f32_to_bytes, f32_to_bf16_bits_rne_nan_safe, f32_to_f16_bits_rne_safe, gpu_is_idle,
        GPU_TEST_MUTEX,
    };
    use lsi4::common::dtypes::{LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32};
    use lsi4::cpu_matmul::decode_float_elem_f32;
    use lsi4::runtime::{
        lsi4_aux_tensors_default, lsi4_conv_plan_create, lsi4_conv_plan_exec, lsi4_conv_plan_free,
        lsi4_exec_conv3d_desc, lsi4_runtime_create, lsi4_runtime_destroy,
        lsi4_runtime_get_telemetry, lsi4_runtime_opts_default, lsi4_runtime_reset_telemetry,
        Lsi4AuxTensors, Lsi4Conv3dShapeC, Lsi4Runtime, Lsi4RuntimeTelemetry, LSI4_AUX_MEM_HIP_DEVICE,
        LSI4_BACKEND_HIP, LSI4_CONV_PAD_ZERO, LSI4_MEM_ALL_HIP_DEVICE, LSI4_MEM_ALL_HOST,
        LSI4_MEM_HIP_DATA_HOST_DESC,
    };

    struct ConvCaseSpec {
        prefix: &'static str,
        weight_shape: Vec<usize>,
        shape_c: Lsi4Conv3dShapeC,
        expect_quantized: bool,
    }

    let cases = vec![
        ConvCaseSpec {
            prefix: "audio_tower.conv1",
            weight_shape: vec![384, 128, 3],
            shape_c: Lsi4Conv3dShapeC {
                batch_size: 2,
                in_channels: 128,
                out_channels: 384,
                groups: 1,
                d_in: 1,
                h_in: 1,
                w_in: 15,
                k_d: 1,
                k_h: 1,
                k_w: 3,
                stride_d: 1,
                stride_h: 1,
                stride_w: 2,
                pad_d: 0,
                pad_h: 0,
                pad_w: 1,
                dil_d: 1,
                dil_h: 1,
                dil_w: 2,
                padding_mode: LSI4_CONV_PAD_ZERO,
            },
            expect_quantized: true,
        },
        ConvCaseSpec {
            prefix: "vision_tower.patch_embed.proj",
            weight_shape: vec![1152, 3, 14, 14],
            shape_c: Lsi4Conv3dShapeC {
                batch_size: 2,
                in_channels: 3,
                out_channels: 1152,
                groups: 1,
                d_in: 1,
                h_in: 28,
                w_in: 42,
                k_d: 1,
                k_h: 14,
                k_w: 14,
                stride_d: 1,
                stride_h: 14,
                stride_w: 14,
                pad_d: 0,
                pad_h: 0,
                pad_w: 0,
                dil_d: 1,
                dil_h: 1,
                dil_w: 1,
                padding_mode: LSI4_CONV_PAD_ZERO,
            },
            expect_quantized: true,
        },
        ConvCaseSpec {
            prefix: "visual.patch_embed.proj",
            weight_shape: vec![1280, 3, 2, 14, 14],
            shape_c: Lsi4Conv3dShapeC {
                batch_size: 1,
                in_channels: 3,
                out_channels: 1280,
                groups: 1,
                d_in: 4,
                h_in: 28,
                w_in: 28,
                k_d: 2,
                k_h: 14,
                k_w: 14,
                stride_d: 2,
                stride_h: 14,
                stride_w: 14,
                pad_d: 0,
                pad_h: 0,
                pad_w: 0,
                dil_d: 1,
                dil_h: 1,
                dil_w: 1,
                padding_mode: LSI4_CONV_PAD_ZERO,
            },
            expect_quantized: true,
        },
        ConvCaseSpec {
            prefix: "audio_tower.grouped_conv",
            weight_shape: vec![64, 16, 5],
            shape_c: Lsi4Conv3dShapeC {
                batch_size: 2,
                in_channels: 64,
                out_channels: 64,
                groups: 4,
                d_in: 1,
                h_in: 1,
                w_in: 13,
                k_d: 1,
                k_h: 1,
                k_w: 5,
                stride_d: 1,
                stride_h: 1,
                stride_w: 1,
                pad_d: 0,
                pad_h: 0,
                pad_w: 2,
                dil_d: 1,
                dil_h: 1,
                dil_w: 1,
                padding_mode: LSI4_CONV_PAD_ZERO,
            },
            expect_quantized: true,
        },
        ConvCaseSpec {
            prefix: "audio_tower.unaligned_grouped_conv",
            weight_shape: vec![48, 32, 3],
            shape_c: Lsi4Conv3dShapeC {
                batch_size: 2,
                in_channels: 64,
                out_channels: 48,
                groups: 2,
                d_in: 1,
                h_in: 1,
                w_in: 9,
                k_d: 1,
                k_h: 1,
                k_w: 3,
                stride_d: 1,
                stride_h: 1,
                stride_w: 2,
                pad_d: 0,
                pad_h: 0,
                pad_w: 1,
                dil_d: 1,
                dil_h: 1,
                dil_w: 1,
                padding_mode: LSI4_CONV_PAD_ZERO,
            },
            expect_quantized: true,
        },
        ConvCaseSpec {
            prefix: "mamba.depthwise_conv1d",
            weight_shape: vec![64, 1, 4],
            shape_c: Lsi4Conv3dShapeC {
                batch_size: 2,
                in_channels: 64,
                out_channels: 64,
                groups: 64,
                d_in: 1,
                h_in: 1,
                w_in: 11,
                k_d: 1,
                k_h: 1,
                k_w: 4,
                stride_d: 1,
                stride_h: 1,
                stride_w: 1,
                pad_d: 0,
                pad_h: 0,
                pad_w: 1,
                dil_d: 1,
                dil_h: 1,
                dil_w: 1,
                padding_mode: LSI4_CONV_PAD_ZERO,
            },
            expect_quantized: false,
        },
    ];

    let direct_conv3d_ref_bytes = |x_f32: &[f32],
                                   w_f32: &[f32],
                                   bias_f32: &[f32],
                                   s: &Lsi4Conv3dShapeC,
                                   out_dtype: u8|
     -> Vec<u8> {
        let b_sz = s.batch_size as usize;
        let g_cnt = s.groups as usize;
        let c_in = s.in_channels as usize;
        let c_out = s.out_channels as usize;
        let c_in_g = c_in / g_cnt;
        let m_g = c_out / g_cnt;
        let d_in = s.d_in as usize;
        let h_in = s.h_in as usize;
        let w_in = s.w_in as usize;
        let k_d = s.k_d as usize;
        let k_h = s.k_h as usize;
        let k_w = s.k_w as usize;
        let k_patch = c_in_g * k_d * k_h * k_w;
        let d_out = (d_in + 2 * (s.pad_d as usize) - ((k_d - 1) * (s.dil_d as usize) + 1))
            / (s.stride_d as usize)
            + 1;
        let h_out = (h_in + 2 * (s.pad_h as usize) - ((k_h - 1) * (s.dil_h as usize) + 1))
            / (s.stride_h as usize)
            + 1;
        let w_out = (w_in + 2 * (s.pad_w as usize) - ((k_w - 1) * (s.dil_w as usize) + 1))
            / (s.stride_w as usize)
            + 1;
        let s_out = d_out * h_out * w_out;

        let mut y_f32 = vec![0.0f32; b_sz * c_out * s_out];
        for b in 0..b_sz {
            for g in 0..g_cnt {
                for mg in 0..m_g {
                    let oc = g * m_g + mg;
                    for od in 0..d_out {
                        for oh in 0..h_out {
                            for ow in 0..w_out {
                                let mut acc = bias_f32[oc] as f64;
                                for icg in 0..c_in_g {
                                    let ic = g * c_in_g + icg;
                                    for kd in 0..k_d {
                                        let id = (od * (s.stride_d as usize)
                                            + kd * (s.dil_d as usize))
                                            as isize
                                            - (s.pad_d as isize);
                                        if id < 0 || (id as usize) >= d_in {
                                            continue;
                                        }
                                        for kh in 0..k_h {
                                            let ih = (oh * (s.stride_h as usize)
                                                + kh * (s.dil_h as usize))
                                                as isize
                                                - (s.pad_h as isize);
                                            if ih < 0 || (ih as usize) >= h_in {
                                                continue;
                                            }
                                            for kw in 0..k_w {
                                                let iw = (ow * (s.stride_w as usize)
                                                    + kw * (s.dil_w as usize))
                                                    as isize
                                                    - (s.pad_w as isize);
                                                if iw < 0 || (iw as usize) >= w_in {
                                                    continue;
                                                }
                                                let x_idx = (((b * c_in + ic) * d_in
                                                    + (id as usize))
                                                    * h_in
                                                    + (ih as usize))
                                                    * w_in
                                                    + (iw as usize);
                                                let w_col =
                                                    ((icg * k_d + kd) * k_h + kh) * k_w + kw;
                                                acc += (x_f32[x_idx] as f64)
                                                    * (w_f32[oc * k_patch + w_col] as f64);
                                            }
                                        }
                                    }
                                }
                                let s_idx = (od * h_out + oh) * w_out + ow;
                                y_f32[(b * c_out + oc) * s_out + s_idx] = acc as f32;
                            }
                        }
                    }
                }
            }
        }
        match out_dtype {
            LSI4_DTYPE_BF16 => {
                let mut out = Vec::with_capacity(y_f32.len() * 2);
                for &v in &y_f32 {
                    out.extend_from_slice(&f32_to_bf16_bits_rne_nan_safe(v).to_le_bytes());
                }
                out
            }
            LSI4_DTYPE_F16 => {
                let mut out = Vec::with_capacity(y_f32.len() * 2);
                for &v in &y_f32 {
                    out.extend_from_slice(&f32_to_f16_bits_rne_safe(v).to_le_bytes());
                }
                out
            }
            LSI4_DTYPE_F32 => encode_f32_to_bytes(&y_f32, LSI4_DTYPE_F32),
            _ => unreachable!(),
        }
    };

    let dir = EphemeralTestDir::new("phase65_rust_conv_stage2a");
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let _ = gpu_is_idle();
    let mut hip_opts = Lsi4RuntimeOpts::default();
    hip_opts.backend_pref = LSI4_BACKEND_HIP;
    let hip_rt_opt = Lsi4Runtime::new(Some(&hip_opts)).ok();

    for &(st_dtype, rt_dtype) in &[
        ("BF16", LSI4_DTYPE_BF16),
        ("F16", LSI4_DTYPE_F16),
        ("F32", LSI4_DTYPE_F32),
    ] {
        let in_dir = dir.join(&format!("in_{}", st_dtype));
        let out_dir = dir.join(&format!("out_{}", st_dtype));
        let dq_dir = dir.join(&format!("dq_{}", st_dtype));
        fs::create_dir_all(&in_dir).unwrap();
        fs::write(
            in_dir.join("config.json"),
            r#"{"architectures":["Qwen2AudioForConditionalGeneration"]}"#,
        )
        .unwrap();

        let mut st_entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut ref_weights: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();

        for (ci, case) in cases.iter().enumerate() {
            let w_elems: usize = case.weight_shape.iter().product();
            let c_out = case.shape_c.out_channels as usize;
            // Exact dyadic multiples of 2^-4 in [-7/16, +7/16] representable losslessly in BF16, FP16, and FP32.
            let w_f32: Vec<f32> = (0..w_elems)
                .map(|i| {
                    let k = ((i.wrapping_mul(17).wrapping_add(ci * 11 + 3)) % 15) as i32 - 7;
                    (k as f32) * 0.0625f32
                })
                .collect();
            let b_f32: Vec<f32> = (0..c_out)
                .map(|i| {
                    let k = ((i.wrapping_mul(7).wrapping_add(ci * 5 + 1)) % 9) as i32 - 4;
                    (k as f32) * 0.125f32
                })
                .collect();
            let w_bytes = encode_f32_to_bytes(&w_f32, rt_dtype);
            let b_bytes = encode_f32_to_bytes(&b_f32, rt_dtype);
            st_entries.push((
                format!("{}.weight", case.prefix),
                st_dtype,
                case.weight_shape.clone(),
                w_bytes,
            ));
            st_entries.push((
                format!("{}.bias", case.prefix),
                st_dtype,
                vec![c_out],
                b_bytes,
            ));
            ref_weights.push((w_f32, b_f32));
        }

        let borrowed: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = st_entries
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        write_safetensors_file(&in_dir.join("model.safetensors"), None, &borrowed);

        let sum = quantize_model_streaming(&QuantizeModelOpts {
            input: in_dir.to_string_lossy().to_string(),
            output: out_dir.to_string_lossy().to_string(),
            format: ModelOutputFormat::Both,
            mem_max: "64M".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: true,
            accuracy_mode: 1,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        })
        .unwrap();
        assert!(sum.all_shards_le_native);
        assert!(
            sum.output_total_bytes < sum.orig_total_bytes,
            "expected quantized conv checkpoint to compress for {}",
            st_dtype
        );

        let vr = verify_auto(out_dir.to_str().unwrap(), in_dir.to_str().unwrap(), true).unwrap();
        assert_eq!(vr["outcome_lossless_match"], Value::Bool(true));
        let dqr = dequantize_auto(out_dir.to_str().unwrap(), dq_dir.to_str().unwrap()).unwrap();
        assert_eq!(dqr["sha256_verified"], Value::Bool(true));

        let st_out = fs::read(out_dir.join("model.safetensors")).unwrap();
        let st_hlen = u64::from_le_bytes(st_out[0..8].try_into().unwrap()) as usize;
        let (st_metas, _) = parse_safetensors_header(&st_out[8..8 + st_hlen]).unwrap();
        let st_dbase = 8 + st_hlen;

        for (ci, case) in cases.iter().enumerate() {
            let (ref w_f32, ref b_f32) = ref_weights[ci];
            let bias_meta = st_metas
                .iter()
                .find(|t| t.name == format!("{}.bias", case.prefix))
                .unwrap();
            let bias_slice =
                &st_out[st_dbase + bias_meta.data_start as usize..st_dbase + bias_meta.data_end as usize];

            let (desc, planes_slice): (lsi4::common::gpu_abi_layout::TensorRuntimeDesc, &[u8]) =
                if case.expect_quantized {
                    let dm = st_metas
                        .iter()
                        .find(|t| t.name == format!("{}.lsi4_desc", case.prefix))
                        .unwrap_or_else(|| panic!("missing {}.lsi4_desc", case.prefix));
                    let pm = st_metas
                        .iter()
                        .find(|t| t.name == format!("{}.lsi4_planes", case.prefix))
                        .unwrap_or_else(|| panic!("missing {}.lsi4_planes", case.prefix));
                    let raw_desc: [u8; 64] = st_out
                        [st_dbase + dm.data_start as usize..st_dbase + dm.data_end as usize]
                        .try_into()
                        .unwrap();
                    let d_parsed = TensorRuntimeDesc::from_bytes(&raw_desc).unwrap();
                    assert_eq!(d_parsed.role, TensorRole::Conv1dWeight as u8);
                    let d_rt: lsi4::common::gpu_abi_layout::TensorRuntimeDesc =
                        *bytemuck::from_bytes(&raw_desc);
                    let p_slice =
                        &st_out[st_dbase + pm.data_start as usize..st_dbase + pm.data_end as usize];
                    (d_rt, p_slice)
                } else {
                    let wm = st_metas
                        .iter()
                        .find(|t| t.name == format!("{}.weight", case.prefix))
                        .unwrap_or_else(|| panic!("missing passthrough {}.weight", case.prefix));
                    let p_slice =
                        &st_out[st_dbase + wm.data_start as usize..st_dbase + wm.data_end as usize];
                    let mut d_rt = lsi4::common::gpu_abi_layout::TensorRuntimeDesc::default();
                    d_rt.role = TensorRole::Conv1dWeight as u8;
                    d_rt.native_dtype = rt_dtype;
                    d_rt.flags = lsi4::common::gpu_abi_layout::DESC_FLAG_IS_PASSTHROUGH;
                    d_rt.num_experts = 1;
                    d_rt.m_rows = case.shape_c.out_channels;
                    d_rt.k_cols = (case.shape_c.in_channels / case.shape_c.groups)
                        * case.shape_c.k_d
                        * case.shape_c.k_h
                        * case.shape_c.k_w;
                    d_rt.planes_byte_len = p_slice.len() as u64;
                    (d_rt, p_slice)
                };

            let s = &case.shape_c;
            let x_elems =
                (s.batch_size * s.in_channels * s.d_in * s.h_in * s.w_in) as usize;
            let x_f32: Vec<f32> = (0..x_elems)
                .map(|i| {
                    let k = ((i.wrapping_mul(13).wrapping_add(ci * 3 + 5)) % 11) as i32 - 5;
                    (k as f32) * 0.125f32
                })
                .collect();
            let x_bytes = encode_f32_to_bytes(&x_f32, rt_dtype);
            let y_ref_bytes = direct_conv3d_ref_bytes(&x_f32, w_f32, b_f32, s, rt_dtype);

            if let Some(ref rt) = hip_rt_opt {
                if rt.active_backend == LSI4_BACKEND_HIP {
                    let hip = rt.hip.as_ref().unwrap();
                    assert!(
                        hip.has_rdna4_conv_kernels(),
                        "expected RDNA 4 conv kernels on {}",
                        hip.loaded_arch
                    );

                    let d_planes = hip.upload_bytes(planes_slice).unwrap();
                    let d_bias = hip.upload_bytes(bias_slice).unwrap();
                    let d_x = hip.upload_bytes(&x_bytes).unwrap();
                    let d_y = hip.alloc_bytes(y_ref_bytes.len()).unwrap();

                    let mut aux = Lsi4AuxTensors::default();
                    aux.bias_ptr = d_bias.as_raw_ptr() as *const c_void;
                    aux.bias_dtype = rt_dtype;
                    aux.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;

                    let mut template_s = *s;
                    template_s.batch_size = 0;
                    template_s.d_in = 0;
                    template_s.h_in = 0;
                    template_s.w_in = 0;

                    let plan = rt
                        .create_conv_plan(
                            &desc,
                            d_planes.as_raw_ptr() as *const c_void,
                            planes_slice.len(),
                            Some(&aux),
                            &template_s,
                            LSI4_MEM_HIP_DATA_HOST_DESC,
                        )
                        .unwrap();

                    // Warmup launch (sizes workspace & caches group_ids if grouped).
                    rt.exec_conv_plan(
                        &plan,
                        d_x.as_raw_ptr() as *const c_void,
                        d_y.as_raw_ptr(),
                        rt_dtype,
                        rt_dtype,
                        s.batch_size,
                        s.d_in,
                        s.h_in,
                        s.w_in,
                        LSI4_MEM_ALL_HIP_DEVICE,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                    hip.device_synchronize().unwrap();

                    // Steady-state zero-unpack, zero-sync, zero-alloc, zero-D2H, zero-query check!
                    hip.reset_telemetry();
                    for _ in 0..3 {
                        rt.exec_conv_plan(
                            &plan,
                            d_x.as_raw_ptr() as *const c_void,
                            d_y.as_raw_ptr(),
                            rt_dtype,
                            rt_dtype,
                            s.batch_size,
                            s.d_in,
                            s.h_in,
                            s.w_in,
                            LSI4_MEM_ALL_HIP_DEVICE,
                            std::ptr::null_mut(),
                        )
                        .unwrap();
                    }
                    assert_eq!(
                        hip.telemetry_scratch_unpack_launches
                            .load(std::sync::atomic::Ordering::Relaxed),
                        0,
                        "Zero-Unpack Invariant violated on {} ({})",
                        case.prefix,
                        st_dtype
                    );
                    assert_eq!(
                        hip.telemetry_stream_sync_calls
                            .load(std::sync::atomic::Ordering::Relaxed),
                        0,
                        "unexpected stream_synchronize on GPU pointers for {} ({})",
                        case.prefix,
                        st_dtype
                    );
                    assert_eq!(
                        hip.hip_malloc_calls(),
                        0,
                        "unexpected steady-state hipMalloc on {} ({})",
                        case.prefix,
                        st_dtype
                    );
                    assert_eq!(
                        hip.d2h_transfer_bytes(),
                        0,
                        "unexpected steady-state D2H transfer on {} ({})",
                        case.prefix,
                        st_dtype
                    );
                    assert_eq!(
                        hip.pointer_query_calls(),
                        0,
                        "unexpected hipPointerGetAttributes on {} ({})",
                        case.prefix,
                        st_dtype
                    );

                    hip.device_synchronize().unwrap();
                    let mut y_gpu = vec![0u8; y_ref_bytes.len()];
                    hip.download_bytes_async(
                        &mut y_gpu,
                        d_y.as_raw_ptr() as *const c_void,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                    hip.device_synchronize().unwrap();

                    if y_gpu != y_ref_bytes {
                        let n_out = y_ref_bytes.len() / if rt_dtype == LSI4_DTYPE_F32 { 4 } else { 2 };
                        for idx in 0..n_out {
                            let gv = decode_float_elem_f32(&y_gpu, idx, rt_dtype);
                            let rv = decode_float_elem_f32(&y_ref_bytes, idx, rt_dtype);
                            assert_eq!(
                                gv.to_bits(),
                                rv.to_bits(),
                                "GPU conv mismatch on {} ({}) at elem {}/{}: gpu={} vs ref={}",
                                case.prefix,
                                st_dtype,
                                idx,
                                n_out,
                                gv,
                                rv
                            );
                        }
                    }

                    // Also exercise exported C-ABI lsi4_conv_plan_* and lsi4_exec_conv3d_desc on HIP
                    // for grouped_conv (groups == 4) and audio_tower.conv1 (groups == 1).
                    if ci == 0 || ci == 3 {
                        unsafe {
                            let mut c_opts = Lsi4RuntimeOpts::default();
                            lsi4_runtime_opts_default(&mut c_opts);
                            c_opts.backend_pref = LSI4_BACKEND_HIP;
                            let mut c_ctx: *mut Lsi4Runtime = std::ptr::null_mut();
                            assert_eq!(lsi4_runtime_create(&c_opts, &mut c_ctx), 0);

                            let mut c_aux = Lsi4AuxTensors::default();
                            lsi4_aux_tensors_default(&mut c_aux);
                            c_aux.bias_ptr = bias_slice.as_ptr() as *const c_void;
                            c_aux.bias_dtype = rt_dtype;

                            let c_plan = lsi4_conv_plan_create(
                                c_ctx,
                                &desc,
                                planes_slice.as_ptr() as *const c_void,
                                planes_slice.len(),
                                &c_aux,
                                &template_s,
                                LSI4_MEM_ALL_HOST,
                            );
                            assert!(!c_plan.is_null());

                            let mut y_c_plan = vec![0u8; y_ref_bytes.len()];
                            assert_eq!(
                                lsi4_conv_plan_exec(
                                    c_ctx,
                                    c_plan,
                                    x_bytes.as_ptr() as *const c_void,
                                    y_c_plan.as_mut_ptr() as *mut c_void,
                                    rt_dtype,
                                    rt_dtype,
                                    s.batch_size,
                                    s.d_in,
                                    s.h_in,
                                    s.w_in,
                                    LSI4_MEM_ALL_HOST,
                                    std::ptr::null_mut(),
                                ),
                                0
                            );
                            assert_eq!(y_c_plan, y_ref_bytes);

                            assert_eq!(lsi4_runtime_reset_telemetry(c_ctx), 0);
                            let mut y_c_desc = vec![0u8; y_ref_bytes.len()];
                            assert_eq!(
                                lsi4_exec_conv3d_desc(
                                    c_ctx,
                                    &desc,
                                    planes_slice.as_ptr() as *const c_void,
                                    planes_slice.len(),
                                    &c_aux,
                                    s,
                                    x_bytes.as_ptr() as *const c_void,
                                    y_c_desc.as_mut_ptr() as *mut c_void,
                                    rt_dtype,
                                    rt_dtype,
                                    LSI4_MEM_ALL_HOST,
                                    std::ptr::null_mut(),
                                ),
                                0
                            );
                            assert_eq!(y_c_desc, y_ref_bytes);
                            let mut tel = Lsi4RuntimeTelemetry::default();
                            assert_eq!(lsi4_runtime_get_telemetry(c_ctx, &mut tel), 0);
                            assert_eq!(tel.scratch_unpack_launches, 0);

                            lsi4_conv_plan_free(c_plan);
                            lsi4_runtime_destroy(c_ctx);
                        }
                    }
                }
            }
        }
    }
}

/// Verify universal `k % 16 == 0` (`k % 64 != 0`) tail-padded GPU execution and exact
/// `group_size` / `block_n` / `block_k` inference across raw `Passthrough` pre-quantized linear
/// weights (`GPTQ` canonical `subfmt 14`, `GPTQ` scrambled `desc_act` `.g_idx` in both compact
/// `mode 6` and strict column-sorted mode, `NVFP4`, `INT8`, and `FP8` `BLOCK2D_INV`) on shapes
/// `[128 x 208]` and SigLIP `[1152 x 4304]` at `N = 1` (`V_DOT`) and `N = 20` (`WMMA`).
#[test]
fn test_phase65_unaligned_k16_raw_passthrough_gpu_parity() {
    use common::{gpu_is_idle, GPU_TEST_MUTEX};
    use lsi4::common::dtypes::{
        FloatFormat, LSI4_DTYPE_BF16, LSI4_DTYPE_F32, LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_I32,
        LSI4_DTYPE_I8, LSI4_DTYPE_NVFP4,
    };
    use lsi4::common::float_formats::e2m1_nib_to_f32;
    use lsi4::common::gpu_abi_layout::{
        TensorRuntimeDesc as RtDesc, DESC_FLAG_IS_PASSTHROUGH, DESC_FLAG_STRICT, LSI4_DESC_MAGIC_V3,
    };
    use lsi4::runtime::{
        Lsi4AuxTensors, Lsi4Runtime, LSI4_AUX_MEM_HIP_DEVICE, LSI4_BACKEND_HIP,
        LSI4_MEM_HIP_DATA_HOST_DESC, LSI4_SCALE_BLOCK2D_INV, LSI4_SCALE_GROUP_WISE,
        LSI4_SCALE_PER_BLK16, LSI4_SCALE_PER_ROW,
    };
    use std::sync::atomic::Ordering::Relaxed;

    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let _ = gpu_is_idle();

    let mut hip_opts_fast = Lsi4RuntimeOpts::default();
    hip_opts_fast.backend_pref = LSI4_BACKEND_HIP;
    hip_opts_fast.disabled_dtypes_mask = 0; // enable NVFP4 (`--fp4=true`) as well as INT4/INT8/FP8
    let Ok(rt_fast) = Lsi4Runtime::new(Some(&hip_opts_fast)) else {
        return;
    };
    if rt_fast.active_backend != LSI4_BACKEND_HIP {
        return;
    }
    let hip = rt_fast.hip.as_ref().unwrap();
    if !hip.is_rdna4() || !hip.has_matrix_core_kernels() {
        return;
    }

    let mut hip_opts_strict = hip_opts_fast;
    hip_opts_strict.flags |= 2; // bitwise strict runtime option for `need_col_sort` verification
    let rt_strict = Lsi4Runtime::new(Some(&hip_opts_strict)).unwrap();

    // Retain uploaded layer buffers across sub-cases so sequential `hipFree`/`hipMalloc` recycling
    // does not reuse identical VRAM pointer addresses inside `raw_mc_cache`.
    let mut keep_alive_bufs: Vec<Box<dyn std::any::Any>> = Vec::new();

    let mut run_gpu_case = |rt: &Lsi4Runtime,
                        label: &str,
                        desc: &RtDesc,
                        raw_bytes: &[u8],
                        scales_bytes: &[u8],
                        qzeros_bytes: Option<&[u8]>,
                        g_idx_words: Option<&[u32]>,
                        scale_dtype: u8,
                        scale_kind: u8,
                        scale_rows: u32,
                        scale_cols: u32,
                        group_size_in: u32,
                        block_n_in: u16,
                        block_k_in: u16,
                        zero_dtype: u8,
                        w_oracle_f64: &[f64]| {
        let hip_dev = rt.hip.as_ref().unwrap();
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;

        let d_w = hip_dev.upload_bytes(raw_bytes).unwrap();
        let d_sc = hip_dev.upload_bytes(scales_bytes).unwrap();
        let d_qz = qzeros_bytes.map(|b| hip_dev.upload_bytes(b).unwrap());
        let d_gi = g_idx_words.map(|w| hip_dev.upload_bytes(bytemuck::cast_slice(w)).unwrap());

        let mut aux = Lsi4AuxTensors::default();
        aux.weight_scale_ptr = d_sc.as_raw_ptr() as *const c_void;
        aux.scale_dtype = scale_dtype;
        aux.scale_kind = scale_kind;
        aux.scale_rows = scale_rows;
        aux.scale_cols = scale_cols;
        aux.group_size = group_size_in;
        aux.scale_inv_block_n = block_n_in;
        aux.scale_inv_block_k = block_k_in;
        if let Some(ref b) = d_qz {
            aux.qzeros_ptr = b.as_raw_ptr() as *const c_void;
            aux.zero_dtype = zero_dtype;
        }
        if let Some(ref b) = d_gi {
            aux.g_idx_ptr = b.as_raw_ptr() as *const c_void;
        }
        aux.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;

        let plan = rt
            .create_linear_plan(
                desc,
                d_w.as_raw_ptr() as *const c_void,
                raw_bytes.len(),
                Some(&aux),
                LSI4_MEM_HIP_DATA_HOST_DESC,
                0,
            )
            .unwrap_or_else(|e| panic!("create_linear_plan failed on {}: {}", label, e));

        for &n_tok in &[1usize, 20usize] {
            let mut x_bf16_bytes = Vec::with_capacity(n_tok * k * 2);
            let mut x_f64 = Vec::with_capacity(n_tok * k);
            for t in 0..n_tok {
                for c in 0..k {
                    let xv = (((t * 7 + c * 3 + 1) % 9) as i32 - 4) as f32 * 0.25f32;
                    let bits = f32_to_bf16_bits(xv);
                    x_bf16_bytes.extend_from_slice(&bits.to_le_bytes());
                    x_f64.push(f32::from_bits((bits as u32) << 16) as f64);
                }
            }
            let d_x = hip_dev.upload_bytes(&x_bf16_bytes).unwrap();
            let d_y = hip_dev.alloc_bytes(n_tok * m * 4).unwrap();

            // Warmup launch sizes stream workspace once.
            rt.exec_linear_plan(
                &plan,
                d_x.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n_tok as u32,
                std::ptr::null_mut(),
            )
            .unwrap_or_else(|e| panic!("exec_linear_plan failed on {} (N={}): {}", label, n_tok, e));
            hip_dev.device_synchronize().unwrap();

            // Steady-state launch: assert Matrix-Core / V_DOT GPU execution (`> 0` launches) and `0` fallback/unpack/sync/D2H!
            hip_dev.reset_telemetry();
            rt.exec_linear_plan(
                &plan,
                d_x.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n_tok as u32,
                std::ptr::null_mut(),
            )
            .unwrap();
            let mc_launches = hip_dev.telemetry_matrix_core_launches.load(Relaxed);
            assert!(
                mc_launches > 0,
                "expected GPU Matrix-Core / V_DOT launch on {} (N={}), got 0",
                label,
                n_tok
            );
            assert_eq!(
                hip_dev.telemetry_scratch_unpack_launches.load(Relaxed),
                0,
                "unexpected scratch unpack on {} (N={})",
                label,
                n_tok
            );
            assert_eq!(
                hip_dev.telemetry_stream_sync_calls.load(Relaxed),
                0,
                "unexpected stream sync on {} (N={})",
                label,
                n_tok
            );
            assert_eq!(
                hip_dev.d2h_transfer_bytes(),
                0,
                "unexpected steady-state D2H on {} (N={})",
                label,
                n_tok
            );

            hip_dev.device_synchronize().unwrap();
            let mut y_plan_bytes = vec![0u8; n_tok * m * 4];
            hip_dev
                .download_bytes_async(
                    &mut y_plan_bytes,
                    d_y.as_raw_ptr() as *const c_void,
                    std::ptr::null_mut(),
                )
                .unwrap();
            hip_dev.device_synchronize().unwrap();

            // Also verify direct `exec_linear_desc` (`try_exec_matrix_core_hip`) with `LSI4_MEM_HIP_DATA_HOST_DESC`!
            let d_y_desc = hip_dev.alloc_bytes(n_tok * m * 4).unwrap();
            rt.exec_linear_desc(
                desc,
                d_w.as_raw_ptr() as *const c_void,
                raw_bytes.len(),
                Some(&aux),
                d_x.as_raw_ptr() as *const c_void,
                d_y_desc.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n_tok as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                std::ptr::null_mut(),
            )
            .unwrap_or_else(|e| panic!("exec_linear_desc failed on {} (N={}): {}", label, n_tok, e));
            hip_dev.device_synchronize().unwrap();
            let mut y_desc_bytes = vec![0u8; n_tok * m * 4];
            hip_dev
                .download_bytes_async(
                    &mut y_desc_bytes,
                    d_y_desc.as_raw_ptr() as *const c_void,
                    std::ptr::null_mut(),
                )
                .unwrap();
            hip_dev.device_synchronize().unwrap();

            for t in 0..n_tok {
                let xt = &x_f64[t * k..(t + 1) * k];
                for r in 0..m {
                    let wr = &w_oracle_f64[r * k..(r + 1) * k];
                    let mut acc = 0.0f64;
                    for c in 0..k {
                        acc += wr[c] * xt[c];
                    }
                    let exp_f32 = acc as f32;
                    let off = (t * m + r) * 4;
                    let got_plan = f32::from_le_bytes(y_plan_bytes[off..off + 4].try_into().unwrap());
                    let got_desc = f32::from_le_bytes(y_desc_bytes[off..off + 4].try_into().unwrap());
                    assert_eq!(
                        got_plan.to_bits(),
                        exp_f32.to_bits(),
                        "plan mismatch on {} (N={}, tok={}, row={}): got={} exp={}",
                        label,
                        n_tok,
                        t,
                        r,
                        got_plan,
                        exp_f32
                    );
                    assert_eq!(
                        got_desc.to_bits(),
                        exp_f32.to_bits(),
                        "desc mismatch on {} (N={}, tok={}, row={}): got={} exp={}",
                        label,
                        n_tok,
                        t,
                        r,
                        got_desc,
                        exp_f32
                    );
                }
            }
        }
        keep_alive_bufs.push(Box::new((d_w, d_sc, d_qz, d_gi)));
    };

    for &(m, k) in &[(128usize, 208usize), (1152usize, 4304usize)] {
        let group_size = 128usize;
        let n_groups = k.div_ceil(group_size);
        let m8 = m / 8;

        let make_base_desc = |native_dtype: u8, accuracy_mode: u8, extra_flags: u16| -> RtDesc {
            let mut d = RtDesc::default();
            d.magic_ver = LSI4_DESC_MAGIC_V3;
            d.role = TensorRole::LinearWeight2D as u8;
            d.native_dtype = native_dtype;
            d.accuracy_mode = accuracy_mode;
            d.flags = DESC_FLAG_IS_PASSTHROUGH | extra_flags;
            d.m_rows = m as u32;
            d.k_cols = k as u32;
            d.num_experts = 1;
            d.tensor_scale_secondary = 1.0;
            d.post_scale_f32 = 1.0;
            d.input_scale_f32 = 1.0;
            d
        };

        // 1) GPTQ INT4 (`k_major` `[K/8, M]` `I32` `qweight`, `[n_groups, M/8]` `I32` `qzeros`, `[n_groups, M]` `BF16` `scales`).
        let mut qweight_words = vec![0u32; (k / 8) * m];
        let mut u4_grid = vec![0i32; m * k];
        for r in 0..m {
            for c in 0..k {
                let q_signed = (((r * 5 + c * 3 + 2) % 11) as i32) - 5; // -5..=+5
                let u4 = (q_signed + 8) as u32;
                u4_grid[r * k + c] = u4 as i32;
                qweight_words[(c / 8) * m + r] |= (u4 & 0xF) << ((c & 7) * 4);
            }
        }
        let mut qzeros_words = vec![0u32; n_groups * m8];
        let mut zp_grid = vec![0i32; n_groups * m];
        for g in 0..n_groups {
            for r in 0..m {
                let zp = 7 + ((g + r) % 3) as i32; // {7, 8, 9}; AutoGPTQ stores zp - 1
                zp_grid[g * m + r] = zp;
                qzeros_words[g * m8 + (r / 8)] |= (((zp - 1) as u32) & 0xF) << ((r & 7) * 4);
            }
        }
        let sc_choices = [1.0f32 / 128.0, 2.0f32 / 128.0, 3.0f32 / 128.0, 4.0f32 / 128.0];
        let mut gptq_scales_bf16 = Vec::with_capacity(n_groups * m * 2);
        let mut gptq_sc_f64 = vec![0.0f64; n_groups * m];
        for g in 0..n_groups {
            for r in 0..m {
                let sv = sc_choices[(g * 3 + r) & 3];
                let bits = f32_to_bf16_bits(sv);
                gptq_scales_bf16.extend_from_slice(&bits.to_le_bytes());
                gptq_sc_f64[g * m + r] = f32::from_bits((bits as u32) << 16) as f64;
            }
        }

        // 1a) Canonical `.g_idx` (`c / 128`) -> `subfmt 14` preswizzle, testing BOTH `group_size = 0`
        // (`infer_group_size_from_counts`) and legacy floor `k / n_groups` (`gs_canon` `run0 = 128` recovery).
        let g_idx_canon: Vec<u32> = (0..k).map(|c| (c / group_size) as u32).collect();
        let mut w_canon_f64 = vec![0.0f64; m * k];
        for r in 0..m {
            for c in 0..k {
                let g = g_idx_canon[c] as usize;
                w_canon_f64[r * k + c] =
                    ((u4_grid[r * k + c] - zp_grid[g * m + r]) as f64) * gptq_sc_f64[g * m + r];
            }
        }
        let mut d_gptq = make_base_desc(LSI4_DTYPE_I32, 1, 0);
        d_gptq.planes_byte_len = (qweight_words.len() * 4) as u64;
        for &(gs_arg, tag) in &[
            (0u32, "gs0_inferred"),
            ((k / n_groups) as u32, "gs_legacy_floor_run0"),
        ] {
            run_gpu_case(
                &rt_fast,
                &format!("gptq_canon_{}_{}x{}", tag, m, k),
                &d_gptq,
                bytemuck::cast_slice(&qweight_words),
                &gptq_scales_bf16,
                Some(bytemuck::cast_slice(&qzeros_words)),
                Some(&g_idx_canon),
                LSI4_DTYPE_BF16,
                LSI4_SCALE_GROUP_WISE,
                n_groups as u32,
                m as u32,
                gs_arg,
                0,
                0,
                LSI4_DTYPE_I32,
                &w_canon_f64,
            );
        }

        // 1b) Scrambled `desc_act` `.g_idx` (`gcd(37, 208) == gcd(37, 4304) == 1`):
        // exercises both compact `mode 6` (`IS_GPTQ_GIDX`) and strict `need_col_sort` (`perm_k`).
        let g_idx_scram: Vec<u32> = (0..k)
            .map(|c| (((c * 37 + 11) % k) / group_size) as u32)
            .collect();
        let mut w_scram_f64 = vec![0.0f64; m * k];
        for r in 0..m {
            for c in 0..k {
                let g = g_idx_scram[c] as usize;
                w_scram_f64[r * k + c] =
                    ((u4_grid[r * k + c] - zp_grid[g * m + r]) as f64) * gptq_sc_f64[g * m + r];
            }
        }
        run_gpu_case(
            &rt_fast,
            &format!("gptq_desc_act_fast_{}x{}", m, k),
            &d_gptq,
            bytemuck::cast_slice(&qweight_words),
            &gptq_scales_bf16,
            Some(bytemuck::cast_slice(&qzeros_words)),
            Some(&g_idx_scram),
            LSI4_DTYPE_BF16,
            LSI4_SCALE_GROUP_WISE,
            n_groups as u32,
            m as u32,
            0,
            0,
            0,
            LSI4_DTYPE_I32,
            &w_scram_f64,
        );
        let mut d_gptq_strict = make_base_desc(LSI4_DTYPE_I32, 0, DESC_FLAG_STRICT);
        d_gptq_strict.planes_byte_len = (qweight_words.len() * 4) as u64;
        run_gpu_case(
            &rt_strict,
            &format!("gptq_desc_act_colsort_{}x{}", m, k),
            &d_gptq_strict,
            bytemuck::cast_slice(&qweight_words),
            &gptq_scales_bf16,
            Some(bytemuck::cast_slice(&qzeros_words)),
            Some(&g_idx_scram),
            LSI4_DTYPE_BF16,
            LSI4_SCALE_GROUP_WISE,
            n_groups as u32,
            m as u32,
            0,
            0,
            0,
            LSI4_DTYPE_I32,
            &w_scram_f64,
        );

        // 2) NVFP4 (`LSI4_DTYPE_NVFP4`, `LSI4_SCALE_PER_BLK16` `F8_E4M3` scales + `tensor_scale_secondary`).
        let nv_codes: [u8; 8] = [0, 1, 2, 3, 4, 9, 10, 12]; // {0, 0.5, 1.0, 1.5, 2.0, -0.5, -1.0, -2.0}
        let mut nv_packed = vec![0u8; m * (k / 2)];
        let mut nv_sc_bytes = vec![0u8; m * (k / 16)];
        let nv_sc_vals = [0.125f32, 0.25f32, 0.375f32, 0.5f32];
        let nv_s2 = 0.0625f32;
        for r in 0..m {
            for b16 in 0..(k / 16) {
                let sb = f32_to_e4m3_byte(nv_sc_vals[(r + b16) & 3]);
                nv_sc_bytes[r * (k / 16) + b16] = sb;
            }
            for p in 0..(k / 2) {
                let n0 = nv_codes[(r * 3 + p * 2) & 7];
                let n1 = nv_codes[(r * 3 + p * 2 + 5) & 7];
                nv_packed[r * (k / 2) + p] = n0 | (n1 << 4);
            }
        }
        let mut w_nv_f64 = vec![0.0f64; m * k];
        for r in 0..m {
            for c in 0..k {
                let b = nv_packed[r * (k / 2) + (c / 2)];
                let nib = if (c & 1) == 0 { b & 0xF } else { b >> 4 };
                let sb = nv_sc_bytes[r * (k / 16) + (c / 16)];
                let sc = FloatFormat::F8E4M3.raw_bits_to_f64(sb as u32);
                w_nv_f64[r * k + c] = (e2m1_nib_to_f32(nib) as f64) * sc * (nv_s2 as f64);
            }
        }
        let mut d_nv = make_base_desc(LSI4_DTYPE_NVFP4, 1, 0);
        d_nv.tensor_scale_secondary = nv_s2;
        d_nv.planes_byte_len = nv_packed.len() as u64;
        run_gpu_case(
            &rt_fast,
            &format!("nvfp4_{}x{}", m, k),
            &d_nv,
            &nv_packed,
            &nv_sc_bytes,
            None,
            None,
            LSI4_DTYPE_F8_E4M3,
            LSI4_SCALE_PER_BLK16,
            m as u32,
            (k / 16) as u32,
            16,
            0,
            0,
            0,
            &w_nv_f64,
        );

        // 3) INT8 (`LSI4_DTYPE_I8`, `LSI4_SCALE_PER_ROW` `BF16` scales -> `subfmt 7` preswizzle).
        let mut i8_bytes = vec![0u8; m * k];
        let mut i8_sc_bf16 = Vec::with_capacity(m * 2);
        let mut w_i8_f64 = vec![0.0f64; m * k];
        for r in 0..m {
            let sv = sc_choices[r & 3];
            let sbits = f32_to_bf16_bits(sv);
            i8_sc_bf16.extend_from_slice(&sbits.to_le_bytes());
            let sf64 = f32::from_bits((sbits as u32) << 16) as f64;
            for c in 0..k {
                let q = (((r * 7 + c * 5 + 1) % 15) as i32 - 7) as i8;
                i8_bytes[r * k + c] = q as u8;
                w_i8_f64[r * k + c] = (q as f64) * sf64;
            }
        }
        let mut d_i8 = make_base_desc(LSI4_DTYPE_I8, 1, 0);
        d_i8.planes_byte_len = i8_bytes.len() as u64;
        run_gpu_case(
            &rt_fast,
            &format!("int8_{}x{}", m, k),
            &d_i8,
            &i8_bytes,
            &i8_sc_bf16,
            None,
            None,
            LSI4_DTYPE_BF16,
            LSI4_SCALE_PER_ROW,
            m as u32,
            1,
            0,
            0,
            0,
            0,
            &w_i8_f64,
        );

        // 4) FP8 (`LSI4_DTYPE_F8_E4M3`, `LSI4_SCALE_BLOCK2D_INV` `[ceil(M/128), ceil(K/128)]` `F32`,
        // passing `block_n = 0, block_k = 0` to exercise exact `128x128` block inference + raw mode).
        let sr_fp8 = m.div_ceil(128);
        let sc_fp8 = k.div_ceil(128);
        let fp8_vals = [0.0f32, 0.5, 1.0, 1.5, 2.0, -0.5, -1.0, -1.5];
        let mut fp8_bytes = vec![0u8; m * k];
        let mut fp8_sc_f32_bytes = Vec::with_capacity(sr_fp8 * sc_fp8 * 4);
        let mut fp8_sc_f64 = vec![0.0f64; sr_fp8 * sc_fp8];
        for br in 0..sr_fp8 {
            for bc in 0..sc_fp8 {
                let sv = ((1 + ((br + bc) & 3)) as f32) * (1.0f32 / 64.0f32);
                fp8_sc_f32_bytes.extend_from_slice(&sv.to_le_bytes());
                fp8_sc_f64[br * sc_fp8 + bc] = sv as f64;
            }
        }
        let mut w_fp8_f64 = vec![0.0f64; m * k];
        for r in 0..m {
            for c in 0..k {
                let b = f32_to_e4m3_byte(fp8_vals[(r * 3 + c * 5) & 7]);
                fp8_bytes[r * k + c] = b;
                let wv = FloatFormat::F8E4M3.raw_bits_to_f64(b as u32);
                w_fp8_f64[r * k + c] = wv * fp8_sc_f64[(r / 128) * sc_fp8 + (c / 128)];
            }
        }
        let mut d_fp8 = make_base_desc(LSI4_DTYPE_F8_E4M3, 1, 0);
        d_fp8.planes_byte_len = fp8_bytes.len() as u64;
        run_gpu_case(
            &rt_fast,
            &format!("fp8_block2d_inv_{}x{}", m, k),
            &d_fp8,
            &fp8_bytes,
            &fp8_sc_f32_bytes,
            None,
            None,
            LSI4_DTYPE_F32,
            LSI4_SCALE_BLOCK2D_INV,
            sr_fp8 as u32,
            sc_fp8 as u32,
            0,
            0,
            0,
            0,
            &w_fp8_f64,
        );
    }
}

/// Verify single-token (`N = 1`) RDNA 4 `8`-Wave32 `1`-cycle `v_dot4_i32_iu8 + permlanex16` `FP32`
/// Mixture-of-Experts kernels (`lsi4_rdna4_moe_gate_up_swiglu_fp32_n1_vdot` and
/// `lsi4_rdna4_moe_grouped_down_fp32_n1_vdot`) across `DYADIC_FP32` (`subformat 24` & `subformat 18`)
/// and `DIRECT_FP32` (`subformat 15`, `subformat 17`, and `H_64`-rotated `subformat 13`), covering
/// fused `3D`, separate `3D` with `NAT_CSR` outliers, per-expert `2D` `SwiGLU`, and grouped `2D`
/// single-projection plans with `0`-ULP bit-identity vs `dyadic_fp32_mc` / `direct_fp32_mc`,
/// exact `FP64` reference accuracy, `0` unpack/sync/D2H, and strictly faster GPU latency.
#[test]
fn test_phase65_moe_fp32_n1_vdot_parity_and_speed() {
    use common::{gpu_is_idle, GPU_TEST_MUTEX};
    use lsi4::codec::descriptor_types::{
        parse_swizzled_tile_plane_header, parse_v3_payload_directory, v3_plane_slice, AccuracyMode,
        DisabledDtypesMask, DtypeCode, BitLockV3EncodeSpec, TransformKind, PLANE_FLAG_CSR_PATCH,
        PLANE_FLAG_H64, PLANE_FLAG_SWIZZLED_EVEN_ODD,
    };
    use lsi4::codec::gpu_execution_metadata::parse_gpu_exec_meta_from_payload;
    use lsi4::codec::orthogonal_transforms::block64_rademacher_signs;
    use lsi4::common::dtypes::LSI4_DTYPE_F32;
    use lsi4::runtime::{
        Lsi4MoeExpertTriplet, Lsi4MoeProjInput, Lsi4Runtime, LSI4_BACKEND_HIP,
        LSI4_MEM_ALL_HIP_DEVICE, LSI4_MEM_HIP_DATA_HOST_DESC,
    };
    use lsi4::codec::encode_bitlock_v3;
    use std::sync::atomic::Ordering::Relaxed;
    use std::time::Instant;

    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let _ = gpu_is_idle();

    let mut hip_opts = Lsi4RuntimeOpts::default();
    hip_opts.backend_pref = LSI4_BACKEND_HIP;
    let Ok(rt) = Lsi4Runtime::new(Some(&hip_opts)) else {
        return;
    };
    if rt.active_backend != LSI4_BACKEND_HIP {
        return;
    }
    let hip = rt.hip.as_ref().unwrap();
    if !hip.is_rdna4() || !hip.has_rdna4_grouped_moe_kernels() {
        return;
    }

    struct ToggleResetGuard<'a>(&'a lsi4::backends::hip::HipBackend);
    impl<'a> Drop for ToggleResetGuard<'a> {
        fn drop(&mut self) {
            self.0.set_force_moe_fp32_wmma_for_test(false);
        }
    }
    let _reset_guard = ToggleResetGuard(hip);

    let encode_fp32_v3 = |f32_vals: &[f32],
                          role: TensorRole,
                          num_experts: u32,
                          m_rows: u32,
                          k_cols: u32,
                          tkind: Option<TransformKind>,
                          sign_seed: u64| {
        let mut raw = Vec::with_capacity(f32_vals.len() * 4);
        for &v in f32_vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let spec = BitLockV3EncodeSpec {
            native_dtype: DtypeCode::F32,
            role,
            m_rows,
            k_cols,
            num_experts,
            accuracy_mode: AccuracyMode::OutputReferred,
            activation_dtype: LSI4_DTYPE_F32,
            disabled_dtypes: DisabledDtypesMask(0),
            bitwise_strict: false,
            transform_kind: tkind,
            sign_seed_u64: sign_seed,
            ..Default::default()
        };
        let enc = encode_bitlock_v3(&spec, &raw).expect("encode_bitlock_v3 FP32 MoE failed");
        assert!(
            !enc.passthrough_preferred && enc.payload.len() < raw.len(),
            "expected strictly compressed V3 payload ({} >= {})",
            enc.payload.len(),
            raw.len()
        );
        enc
    };

    let inspect_subfmts = |payload: &[u8]| -> (Vec<(u8, u8, bool)>, bool) {
        let (_, entries) = parse_v3_payload_directory(payload).unwrap();
        let mut subfmts = Vec::new();
        let mut any_csr = false;
        for e in &entries {
            if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
                let sl = v3_plane_slice(payload, e).unwrap();
                let hdr = parse_swizzled_tile_plane_header(sl).unwrap();
                subfmts.push((hdr.subfmt, hdr.weight_slice_count, (e.plane_flags & PLANE_FLAG_H64) != 0));
            }
            if (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 {
                any_csr = true;
            }
        }
        if let Ok(Some((_, meta, _))) = parse_gpu_exec_meta_from_payload(payload) {
            if meta.outlier_dir_count_u32 > 0 || meta.outlier_strips_count_u32 > 0 {
                any_csr = true;
            }
        }
        (subfmts, any_csr)
    };

    let eval_swiglu_ref_f64 = |x: &[f32],
                               w_gate: &[f32],
                               w_up: &[f32],
                               w_down: &[f32],
                               eids: &[i32],
                               ews: &[f32],
                               inter_dim: usize,
                               hidden_dim: usize|
     -> Vec<f32> {
        let mut out = vec![0.0f64; hidden_dim];
        for (slot, &eid_i32) in eids.iter().enumerate() {
            let eid = eid_i32 as usize;
            let ew = ews[slot] as f64;
            let g_base = eid * inter_dim * hidden_dim;
            let u_base = eid * inter_dim * hidden_dim;
            let d_base = eid * hidden_dim * inter_dim;
            let mut inter = vec![0.0f32; inter_dim];
            for m in 0..inter_dim {
                let mut g_sum = 0.0f64;
                let mut u_sum = 0.0f64;
                for k in 0..hidden_dim {
                    let xv = x[k] as f64;
                    g_sum += (w_gate[g_base + m * hidden_dim + k] as f64) * xv;
                    u_sum += (w_up[u_base + m * hidden_dim + k] as f64) * xv;
                }
                let gf = g_sum as f32;
                let uf = u_sum as f32;
                let silu = gf / (1.0f32 + (-gf).exp());
                inter[m] = silu * uf;
            }
            for h in 0..hidden_dim {
                let mut d_sum = 0.0f64;
                for m in 0..inter_dim {
                    d_sum += (w_down[d_base + h * inter_dim + m] as f64) * (inter[m] as f64);
                }
                out[h] += ew * d_sum;
            }
        }
        out.into_iter().map(|v| v as f32).collect()
    };

    let mut keep_alive: Vec<Box<dyn std::any::Any>> = Vec::new();

    // =========================================================================
    // 1) Fused 3D `gate_up_proj` + `down_proj` (`subfmt 24`, `DYADIC_FP32`, `0` outliers):
    //    `[E=8, 2*512, 512]` + `[E=8, 512, 512]`, `top_k = 2` -> `0`-ULP + latency speedup!
    // =========================================================================
    {
        let num_e = 8usize;
        let inter_d = 512usize;
        let hid_d = 512usize;
        let top_k = 2usize;

        let make_subfmt24_val = |idx: usize, with_outlier: bool, col_in_64: usize, row_in_16: usize| -> f32 {
            if with_outlier && row_in_16 < 3 && col_in_64 == row_in_16 * 17 + 5 {
                let sgn = if (idx & 1) == 0 { 1.0f32 } else { -1.0f32 };
                return sgn * f32::from_bits(0x3880_0123); // ~2^-14 outlier outside 8-octave window
            }
            let oct = (idx * 5 + 3) % 7; // 0..6 octaves -> fits 8-octave `subfmt 24` with 0 outliers
            let exp_b = (124u32 - oct as u32) << 23;
            let mant23 = (((idx as u32).wrapping_mul(0x0045_D9F3) ^ 0x0013_579B) & 0x007F_FFFF) | 1u32;
            let sgn = if ((idx * 7 + 1) & 3) == 0 { 0x8000_0000u32 } else { 0u32 };
            f32::from_bits(sgn | exp_b | mant23)
        };

        let mut w_gate = vec![0.0f32; num_e * inter_d * hid_d];
        let mut w_up = vec![0.0f32; num_e * inter_d * hid_d];
        let mut w_fused_gu = vec![0.0f32; num_e * 2 * inter_d * hid_d];
        for e in 0..num_e {
            for r in 0..inter_d {
                for c in 0..hid_d {
                    let gv = make_subfmt24_val((e * inter_d + r) * hid_d + c + 11, false, c & 63, r & 15);
                    let uv = make_subfmt24_val((e * inter_d + r) * hid_d + c + 9973, false, c & 63, r & 15);
                    w_gate[(e * inter_d + r) * hid_d + c] = gv;
                    w_up[(e * inter_d + r) * hid_d + c] = uv;
                    w_fused_gu[(e * 2 * inter_d + r) * hid_d + c] = gv;
                    w_fused_gu[(e * 2 * inter_d + inter_d + r) * hid_d + c] = uv;
                }
            }
        }
        let mut w_down = vec![0.0f32; num_e * hid_d * inter_d];
        for e in 0..num_e {
            for r in 0..hid_d {
                for c in 0..inter_d {
                    w_down[(e * hid_d + r) * inter_d + c] =
                        make_subfmt24_val((e * hid_d + r) * inter_d + c + 31337, false, c & 63, r & 15);
                }
            }
        }

        let enc_gu = encode_fp32_v3(
            &w_fused_gu,
            TensorRole::MoeExpert3D,
            num_e as u32,
            (2 * inter_d) as u32,
            hid_d as u32,
            None,
            0,
        );
        let enc_dn = encode_fp32_v3(
            &w_down,
            TensorRole::MoeExpert3D,
            num_e as u32,
            hid_d as u32,
            inter_d as u32,
            None,
            0,
        );
        let (gu_subs, gu_csr) = inspect_subfmts(&enc_gu.payload);
        let (dn_subs, dn_csr) = inspect_subfmts(&enc_dn.payload);
        assert!(gu_subs.iter().any(|&(s, _, _)| s == 24) && !gu_csr, "expected clean subfmt 24 on fused gate_up: {:?}", gu_subs);
        assert!(dn_subs.iter().any(|&(s, _, _)| s == 24) && !dn_csr, "expected clean subfmt 24 on down: {:?}", dn_subs);

        let d_gu = hip.upload_bytes(&enc_gu.payload).unwrap();
        let d_dn = hip.upload_bytes(&enc_dn.payload).unwrap();
        let gu_in = Lsi4MoeProjInput {
            desc: &enc_gu.desc,
            planes_ptr: d_gu.as_raw_ptr() as *const c_void,
            planes_len: enc_gu.payload.len(),
            aux: None,
            mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
        };
        let dn_in = Lsi4MoeProjInput {
            desc: &enc_dn.desc,
            planes_ptr: d_dn.as_raw_ptr() as *const c_void,
            planes_len: enc_dn.payload.len(),
            aux: None,
            mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
        };
        let plan = rt.create_moe_experts_plan_stacked(gu_in, gu_in, dn_in).unwrap();

        let x_host: Vec<f32> = (0..hid_d)
            .map(|c| (((c * 13 + 5) % 19) as f32 - 9.0) * 0.125 + 0.00390625)
            .collect();
        let eids_host: [i32; 2] = [2, 6];
        let ews_host: [f32; 2] = [0.625, 0.375];
        let y_ref = eval_swiglu_ref_f64(&x_host, &w_gate, &w_up, &w_down, &eids_host, &ews_host, inter_d, hid_d);

        let d_x = hip.upload_bytes(bytemuck::cast_slice(&x_host)).unwrap();
        let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids_host)).unwrap();
        let d_ews = hip.upload_bytes(bytemuck::cast_slice(&ews_host)).unwrap();
        let d_y_vdot = hip.alloc_bytes(hid_d * 4).unwrap();
        let d_y_mc = hip.alloc_bytes(hid_d * 4).unwrap();

        // Warmup + telemetry audit on `fp32_n1_vdot` (`force = false`).
        hip.set_force_moe_fp32_wmma_for_test(false);
        for _ in 0..8 {
            rt.exec_moe_experts_plan(
                &plan,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ews.as_raw_ptr() as *const c_void,
                d_y_vdot.as_raw_ptr(),
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                1,
                top_k as u32,
                LSI4_MEM_ALL_HIP_DEVICE,
                std::ptr::null_mut(),
            )
            .unwrap();
        }
        hip.device_synchronize().unwrap();

        hip.reset_telemetry();
        let t0_vdot = Instant::now();
        let bench_iters = 60usize;
        for _ in 0..bench_iters {
            rt.exec_moe_experts_plan(
                &plan,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ews.as_raw_ptr() as *const c_void,
                d_y_vdot.as_raw_ptr(),
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                1,
                top_k as u32,
                LSI4_MEM_ALL_HIP_DEVICE,
                std::ptr::null_mut(),
            )
            .unwrap();
        }
        assert_eq!(hip.telemetry_matrix_core_launches.load(Relaxed), (bench_iters * 2) as u64);
        assert_eq!(hip.telemetry_scratch_unpack_launches.load(Relaxed), 0);
        assert_eq!(hip.telemetry_stream_sync_calls.load(Relaxed), 0);
        assert_eq!(hip.d2h_transfer_bytes(), 0);
        hip.device_synchronize().unwrap();
        let vdot_us = t0_vdot.elapsed().as_secs_f64() * 1e6 / (bench_iters as f64);

        // Baseline `dyadic_fp32_mc` (`force = true`) on identical `N = 1` inputs.
        hip.set_force_moe_fp32_wmma_for_test(true);
        for _ in 0..8 {
            rt.exec_moe_experts_plan(
                &plan,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ews.as_raw_ptr() as *const c_void,
                d_y_mc.as_raw_ptr(),
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                1,
                top_k as u32,
                LSI4_MEM_ALL_HIP_DEVICE,
                std::ptr::null_mut(),
            )
            .unwrap();
        }
        hip.device_synchronize().unwrap();
        let t0_mc = Instant::now();
        for _ in 0..bench_iters {
            rt.exec_moe_experts_plan(
                &plan,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ews.as_raw_ptr() as *const c_void,
                d_y_mc.as_raw_ptr(),
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                1,
                top_k as u32,
                LSI4_MEM_ALL_HIP_DEVICE,
                std::ptr::null_mut(),
            )
            .unwrap();
        }
        hip.device_synchronize().unwrap();
        let mc_us = t0_mc.elapsed().as_secs_f64() * 1e6 / (bench_iters as f64);
        hip.set_force_moe_fp32_wmma_for_test(false);

        let mut b_vdot = vec![0u8; hid_d * 4];
        let mut b_mc = vec![0u8; hid_d * 4];
        hip.download_bytes_async(&mut b_vdot, d_y_vdot.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.download_bytes_async(&mut b_mc, d_y_mc.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.device_synchronize().unwrap();

        for h in 0..hid_d {
            let fv = f32::from_le_bytes(b_vdot[h * 4..h * 4 + 4].try_into().unwrap());
            let fm = f32::from_le_bytes(b_mc[h * 4..h * 4 + 4].try_into().unwrap());
            assert_eq!(
                fv.to_bits(),
                fm.to_bits(),
                "0-ULP mismatch on fused 3D subfmt 24 col {}: vdot={:#010x} ({}) vs mc={:#010x} ({})",
                h,
                fv.to_bits(),
                fv,
                fm.to_bits(),
                fm
            );
            assert!(
                (fv - y_ref[h]).abs() < 2e-5,
                "ref mismatch on fused 3D subfmt 24 col {}: got={} ref={}",
                h,
                fv,
                y_ref[h]
            );
        }
        println!(
            "[phase65-moe-fp32-vdot] fused_3d_subfmt24 [E=8, inter=512, hid=512, top_k=2]: fp32_n1_vdot={:.2} us vs dyadic_fp32_mc={:.2} us ({:.2}x speedup, 0-ULP exact)",
            vdot_us,
            mc_us,
            mc_us / vdot_us
        );
        assert!(
            vdot_us < mc_us,
            "expected fp32_n1_vdot ({:.2} us) < dyadic_fp32_mc ({:.2} us) on fused 3D subfmt 24",
            vdot_us,
            mc_us
        );

        // =====================================================================
        // 2) Separate 3D `gate_proj` / `up_proj` / `down_proj` with `subfmt 24 + NAT_CSR` outliers
        // =====================================================================
        let e_sep = 4usize;
        let inter_sep = 128usize;
        let hid_sep = 128usize;
        let mut wg_csr = vec![0.0f32; e_sep * inter_sep * hid_sep];
        let mut wu_csr = vec![0.0f32; e_sep * inter_sep * hid_sep];
        let mut wd_csr = vec![0.0f32; e_sep * hid_sep * inter_sep];
        for e in 0..e_sep {
            for r in 0..inter_sep {
                for c in 0..hid_sep {
                    wg_csr[(e * inter_sep + r) * hid_sep + c] =
                        make_subfmt24_val((e * inter_sep + r) * hid_sep + c + 7, true, c & 63, r & 15);
                    wu_csr[(e * inter_sep + r) * hid_sep + c] =
                        make_subfmt24_val((e * inter_sep + r) * hid_sep + c + 4099, true, c & 63, r & 15);
                }
            }
            for r in 0..hid_sep {
                for c in 0..inter_sep {
                    wd_csr[(e * hid_sep + r) * inter_sep + c] =
                        make_subfmt24_val((e * hid_sep + r) * inter_sep + c + 8191, true, c & 63, r & 15);
                }
            }
        }
        let enc_g_c = encode_fp32_v3(&wg_csr, TensorRole::MoeExpert3D, e_sep as u32, inter_sep as u32, hid_sep as u32, None, 0);
        let enc_u_c = encode_fp32_v3(&wu_csr, TensorRole::MoeExpert3D, e_sep as u32, inter_sep as u32, hid_sep as u32, None, 0);
        let enc_d_c = encode_fp32_v3(&wd_csr, TensorRole::MoeExpert3D, e_sep as u32, hid_sep as u32, inter_sep as u32, None, 0);
        let (gc_subs, gc_csr) = inspect_subfmts(&enc_g_c.payload);
        assert!(gc_subs.iter().any(|&(s, _, _)| s == 24) && gc_csr, "expected subfmt 24 + NAT_CSR: {:?}", gc_subs);

        let d_gc = hip.upload_bytes(&enc_g_c.payload).unwrap();
        let d_uc = hip.upload_bytes(&enc_u_c.payload).unwrap();
        let d_dc = hip.upload_bytes(&enc_d_c.payload).unwrap();
        let plan_csr = rt
            .create_moe_experts_plan_stacked(
                Lsi4MoeProjInput {
                    desc: &enc_g_c.desc,
                    planes_ptr: d_gc.as_raw_ptr() as *const c_void,
                    planes_len: enc_g_c.payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
                Lsi4MoeProjInput {
                    desc: &enc_u_c.desc,
                    planes_ptr: d_uc.as_raw_ptr() as *const c_void,
                    planes_len: enc_u_c.payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
                Lsi4MoeProjInput {
                    desc: &enc_d_c.desc,
                    planes_ptr: d_dc.as_raw_ptr() as *const c_void,
                    planes_len: enc_d_c.payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
            )
            .unwrap();

        let x_sep = &x_host[..hid_sep];
        let eids_sep: [i32; 2] = [1, 3];
        let y_ref_csr = eval_swiglu_ref_f64(x_sep, &wg_csr, &wu_csr, &wd_csr, &eids_sep, &ews_host, inter_sep, hid_sep);
        let d_x_sep = hip.upload_bytes(bytemuck::cast_slice(x_sep)).unwrap();
        let d_eids_sep = hip.upload_bytes(bytemuck::cast_slice(&eids_sep)).unwrap();
        let d_yc_vdot = hip.alloc_bytes(hid_sep * 4).unwrap();
        let d_yc_mc = hip.alloc_bytes(hid_sep * 4).unwrap();

        hip.set_force_moe_fp32_wmma_for_test(false);
        rt.exec_moe_experts_plan(
            &plan_csr,
            d_x_sep.as_raw_ptr() as *const c_void,
            d_eids_sep.as_raw_ptr() as *const c_void,
            d_ews.as_raw_ptr() as *const c_void,
            d_yc_vdot.as_raw_ptr(),
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.set_force_moe_fp32_wmma_for_test(true);
        rt.exec_moe_experts_plan(
            &plan_csr,
            d_x_sep.as_raw_ptr() as *const c_void,
            d_eids_sep.as_raw_ptr() as *const c_void,
            d_ews.as_raw_ptr() as *const c_void,
            d_yc_mc.as_raw_ptr(),
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.set_force_moe_fp32_wmma_for_test(false);
        hip.device_synchronize().unwrap();

        let mut bc_v = vec![0u8; hid_sep * 4];
        let mut bc_m = vec![0u8; hid_sep * 4];
        hip.download_bytes_async(&mut bc_v, d_yc_vdot.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.download_bytes_async(&mut bc_m, d_yc_mc.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.device_synchronize().unwrap();
        for h in 0..hid_sep {
            let fv = f32::from_le_bytes(bc_v[h * 4..h * 4 + 4].try_into().unwrap());
            let fm = f32::from_le_bytes(bc_m[h * 4..h * 4 + 4].try_into().unwrap());
            assert_eq!(fv.to_bits(), fm.to_bits(), "0-ULP mismatch on separate 3D subfmt 24 + NAT_CSR col {}", h);
            assert!((fv - y_ref_csr[h]).abs() < 2e-5, "ref mismatch on subfmt 24 + NAT_CSR col {}", h);
        }

        keep_alive.push(Box::new((d_gu, d_dn, plan, d_gc, d_uc, d_dc, plan_csr)));
    }

    // =========================================================================
    // 3) `subfmt 18` (`subfmt 16, va_slices = 14`, `RUNTIME_DYADIC_F32_14`) on 2D Per-Expert
    //    `create_moe_experts_plan_per_expert` & `create_moe_grouped_plan`
    // =========================================================================
    {
        let num_e = 2usize;
        let dim = 256usize; // 256x256 = 64 tiles -> `large_nat_float` selects 14-slice `subfmt 18`
        let make_subfmt18_mat = |seed_add: usize| -> Vec<f32> {
            let mut m_out = vec![0.0f32; dim * dim];
            for r in 0..dim {
                for c in 0..dim {
                    let idx = r * dim + c + seed_add;
                    let oct = (c * 3 + r) % 12; // 12 octaves (> 8-octave prelim1, <= 14-octave subfmt 18)
                    let exp_b = (125u32 - oct as u32) << 23;
                    let mant23 = (((idx as u32).wrapping_mul(0x0027_D4EB) ^ 0x0055_AA33) & 0x007F_FFFF) | 3u32;
                    let sgn = if ((idx * 5) & 1) != 0 { 0x8000_0000u32 } else { 0u32 };
                    m_out[r * dim + c] = f32::from_bits(sgn | exp_b | mant23);
                }
            }
            m_out
        };

        let mut g_mats = Vec::new();
        let mut u_mats = Vec::new();
        let mut d_mats = Vec::new();
        let mut enc_gs = Vec::new();
        let mut enc_us = Vec::new();
        let mut enc_ds = Vec::new();
        let mut dev_gs = Vec::new();
        let mut dev_us = Vec::new();
        let mut dev_ds = Vec::new();

        for e in 0..num_e {
            let gm = make_subfmt18_mat(e * 1009 + 1);
            let um = make_subfmt18_mat(e * 2003 + 17);
            let dm = make_subfmt18_mat(e * 3001 + 53);
            let eg = encode_fp32_v3(&gm, TensorRole::LinearWeight2D, 1, dim as u32, dim as u32, None, 0);
            let eu = encode_fp32_v3(&um, TensorRole::LinearWeight2D, 1, dim as u32, dim as u32, None, 0);
            let ed = encode_fp32_v3(&dm, TensorRole::LinearWeight2D, 1, dim as u32, dim as u32, None, 0);
            let (subs, _) = inspect_subfmts(&eg.payload);
            assert!(
                subs.iter().any(|&(s, vs, _)| s == 16 && vs == 14),
                "expected subfmt 18 (subfmt=16, va_slices=14), got {:?}",
                subs
            );
            dev_gs.push(hip.upload_bytes(&eg.payload).unwrap());
            dev_us.push(hip.upload_bytes(&eu.payload).unwrap());
            dev_ds.push(hip.upload_bytes(&ed.payload).unwrap());
            g_mats.extend_from_slice(&gm);
            u_mats.extend_from_slice(&um);
            d_mats.extend_from_slice(&dm);
            enc_gs.push(eg);
            enc_us.push(eu);
            enc_ds.push(ed);
        }

        let triplets: Vec<Lsi4MoeExpertTriplet<'_>> = (0..num_e)
            .map(|e| Lsi4MoeExpertTriplet {
                gate: Lsi4MoeProjInput {
                    desc: &enc_gs[e].desc,
                    planes_ptr: dev_gs[e].as_raw_ptr() as *const c_void,
                    planes_len: enc_gs[e].payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
                up: Lsi4MoeProjInput {
                    desc: &enc_us[e].desc,
                    planes_ptr: dev_us[e].as_raw_ptr() as *const c_void,
                    planes_len: enc_us[e].payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
                down: Lsi4MoeProjInput {
                    desc: &enc_ds[e].desc,
                    planes_ptr: dev_ds[e].as_raw_ptr() as *const c_void,
                    planes_len: enc_ds[e].payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
            })
            .collect();
        let plan_2d = rt.create_moe_experts_plan_per_expert(&triplets).unwrap();

        let x_256: Vec<f32> = (0..dim).map(|c| (((c * 11 + 3) % 17) as f32 - 8.0) * 0.25).collect();
        let eids_2: [i32; 2] = [0, 1];
        let ews_2: [f32; 2] = [0.4, 0.6];
        let y_ref_18 = eval_swiglu_ref_f64(&x_256, &g_mats, &u_mats, &d_mats, &eids_2, &ews_2, dim, dim);

        let d_x = hip.upload_bytes(bytemuck::cast_slice(&x_256)).unwrap();
        let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids_2)).unwrap();
        let d_ews = hip.upload_bytes(bytemuck::cast_slice(&ews_2)).unwrap();
        let d_yv = hip.alloc_bytes(dim * 4).unwrap();
        let d_ym = hip.alloc_bytes(dim * 4).unwrap();

        hip.set_force_moe_fp32_wmma_for_test(false);
        rt.exec_moe_experts_plan(
            &plan_2d,
            d_x.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ews.as_raw_ptr() as *const c_void,
            d_yv.as_raw_ptr(),
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.set_force_moe_fp32_wmma_for_test(true);
        rt.exec_moe_experts_plan(
            &plan_2d,
            d_x.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ews.as_raw_ptr() as *const c_void,
            d_ym.as_raw_ptr(),
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.set_force_moe_fp32_wmma_for_test(false);
        hip.device_synchronize().unwrap();

        let mut bv = vec![0u8; dim * 4];
        let mut bm = vec![0u8; dim * 4];
        hip.download_bytes_async(&mut bv, d_yv.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.download_bytes_async(&mut bm, d_ym.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.device_synchronize().unwrap();
        for h in 0..dim {
            let fv = f32::from_le_bytes(bv[h * 4..h * 4 + 4].try_into().unwrap());
            let fm = f32::from_le_bytes(bm[h * 4..h * 4 + 4].try_into().unwrap());
            assert_eq!(fv.to_bits(), fm.to_bits(), "0-ULP mismatch on 2D subfmt 18 col {}", h);
            assert!((fv - y_ref_18[h]).abs() < 5e-5, "ref mismatch on 2D subfmt 18 col {}", h);
        }

        keep_alive.push(Box::new((dev_gs, dev_us, dev_ds, plan_2d)));
    }

    // =========================================================================
    // 4) `DIRECT_FP32` (`subfmt 15`, `subfmt 17`, and `H_64`-rotated `subfmt 13`) on
    //    grouped single-projection (`create_moe_grouped_plan`) and 3D SwiGLU
    // =========================================================================
    {
        let num_e = 2usize;
        let m_d = 64usize;
        let k_d = 128usize;

        // 4a) Natural `subfmt 15` + `subfmt 17` (`DIRECT_FP32`):
        // Tile 0 (`e=0, r=0..15, c=0..63`) uses 30-bit integer range (`2^29` + `1` + 9 octaves -> `subfmt 17`),
        // remaining tiles use 26-bit integer range (`2^25` + `1` -> `subfmt 15`).
        let mut w_dir = vec![0.0f32; num_e * m_d * k_d];
        for e in 0..num_e {
            for r in 0..m_d {
                for c in 0..k_d {
                    let sgn = if ((e + r + c) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                    let cb = c & 63;
                    let v = if e == 0 && r < 16 && c < 64 {
                        if cb == 0 {
                            2.0f32.powi(29)
                        } else if cb == 1 {
                            1.0f32
                        } else {
                            2.0f32.powi(((cb % 10) as i32) * 2)
                        }
                    } else if cb == 0 {
                        2.0f32.powi(25)
                    } else if cb == 1 {
                        1.0f32
                    } else {
                        ((1 + ((r * 7 + cb * 3) % 1023)) as f32) * 4.0f32
                    };
                    w_dir[(e * m_d + r) * k_d + c] = (sgn * v) * 2.0f32.powi(-26);
                }
            }
        }
        let enc_dir = encode_fp32_v3(&w_dir, TensorRole::MoeExpert3D, num_e as u32, m_d as u32, k_d as u32, None, 0);
        let (dir_subs, _) = inspect_subfmts(&enc_dir.payload);
        assert!(
            dir_subs.iter().any(|&(s, _, _)| s == 15) && dir_subs.iter().any(|&(s, _, _)| s == 17),
            "expected DIRECT_FP32 subfmt 15 and subfmt 17, got {:?}",
            dir_subs
        );

        // 4b) Mixed `H_64` (`PLANE_FLAG_H64`, `subfmt 3`) + `DIRECT_FP32` (`subfmt 15`) in one MoE tensor,
        //     plus `subfmt 13` (`DIRECT_FP32` 3-limb `3,136 B/tile` with `DISABLE_DENSE_INT4`):
        let h64_seed = 0x517C_C1B7_2722_0A95u64;
        let mut w_h64 = vec![0.0f32; num_e * m_d * k_d];
        for e in 0..num_e {
            for r in 0..m_d {
                // `blk == 0`: exact `H_64` `4`-bit (`z in [-5..+5]`, `max |w_nat| > 127` so natural `INT8` overflows -> `H_64` `subfmt 3` wins).
                let mut z = [0i32; 64];
                for k_idx in 0..35usize {
                    z[(k_idx + r + e) & 63] = 5;
                }
                z[(35 + r + e) & 63] = 3;
                z[(36 + r + e) & 63] = 1;
                let mut step = 1usize;
                while step < 64 {
                    for base in (0..64).step_by(step * 2) {
                        for j in 0..step {
                            let a = z[base + j];
                            let b = z[base + j + step];
                            z[base + j] = a + b;
                            z[base + j + step] = a - b;
                        }
                    }
                    step *= 2;
                }
                let sb0 = block64_rademacher_signs(h64_seed, 0);
                for cb in 0..64 {
                    let d_sgn = if ((sb0 >> cb) & 1) != 0 { -1i32 } else { 1i32 };
                    w_h64[(e * m_d + r) * k_d + cb] = ((z[cb] * d_sgn) as f32) * 0.125;
                }
                // `blk == 1`: `DIRECT_FP32` `subfmt 15` (`26`-bit integer range).
                for cb in 0..64 {
                    let sgn = if ((e + r + cb) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                    let v = if cb == 0 {
                        2.0f32.powi(25)
                    } else if cb == 1 {
                        1.0f32
                    } else {
                        ((1 + ((r * 7 + cb * 3) % 1023)) as f32) * 4.0f32
                    };
                    w_h64[(e * m_d + r) * k_d + 64 + cb] = (sgn * v) * 2.0f32.powi(-26);
                }
            }
        }
        let enc_h64 = encode_fp32_v3(
            &w_h64,
            TensorRole::MoeExpert3D,
            num_e as u32,
            m_d as u32,
            k_d as u32,
            Some(TransformKind::Wht64Dyadic),
            h64_seed,
        );
        let (h64_subs, _) = inspect_subfmts(&enc_h64.payload);
        assert!(
            h64_subs.iter().any(|&(_, _, is_h)| is_h)
                && h64_subs.iter().any(|&(s, _, _)| matches!(s, 15 | 24)),
            "expected mixed H_64 + FP32 tiles, got {:?}",
            h64_subs
        );

        // 4c) `subfmt 13` (`DIRECT_FP32` 3-limb `24`-bit `3,136 B/tile` when `DISABLE_DENSE_INT4` is set):
        let mut w_sub13 = vec![0.0f32; num_e * m_d * k_d];
        for e in 0..num_e {
            for r in 0..m_d {
                for c in 0..k_d {
                    let cb = c & 63;
                    let sgn = if ((e + r + c) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                    let v = if cb == 0 {
                        2.0f32.powi(20)
                    } else if cb < 34 {
                        1.0f32 + (cb as f32)
                    } else {
                        2.0f32.powi((cb - 33) as i32 % 18)
                    };
                    w_sub13[(e * m_d + r) * k_d + c] = (sgn * v) * 2.0f32.powi(-20);
                }
            }
        }
        let mut raw_13 = Vec::with_capacity(w_sub13.len() * 4);
        for &v in &w_sub13 {
            raw_13.extend_from_slice(&v.to_le_bytes());
        }
        let enc_sub13 = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::F32,
                role: TensorRole::MoeExpert3D,
                m_rows: m_d as u32,
                k_cols: k_d as u32,
                num_experts: num_e as u32,
                accuracy_mode: AccuracyMode::OutputReferred,
                activation_dtype: LSI4_DTYPE_F32,
                disabled_dtypes: DisabledDtypesMask(lsi4::common::disable_flags::DISABLE_DENSE_INT4),
                ..Default::default()
            },
            &raw_13,
        )
        .unwrap();
        assert!(!enc_sub13.passthrough_preferred && enc_sub13.payload.len() < raw_13.len());
        let (s13_subs, _) = inspect_subfmts(&enc_sub13.payload);
        assert!(
            s13_subs.iter().any(|&(s, _, _)| s == 13),
            "expected DIRECT_FP32 subfmt 13, got {:?}",
            s13_subs
        );

        let x_128: Vec<f32> = (0..k_d).map(|c| (((c * 5 + 1) % 13) as f32 - 6.0) * 0.125).collect();
        let eids_g: [i32; 2] = [0, 1];
        let ews_g: [f32; 2] = [0.75, 0.25];
        let d_x = hip.upload_bytes(bytemuck::cast_slice(&x_128)).unwrap();
        let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids_g)).unwrap();
        let d_ews = hip.upload_bytes(bytemuck::cast_slice(&ews_g)).unwrap();

        for (label, enc_p, w_ref) in [
            ("direct_fp32_sub15_17", &enc_dir, &w_dir),
            ("mixed_h64_and_direct_fp32", &enc_h64, &w_h64),
            ("direct_fp32_sub13", &enc_sub13, &w_sub13),
        ] {
            let d_p = hip.upload_bytes(&enc_p.payload).unwrap();
            let gplan = rt
                .create_moe_grouped_plan(
                    &enc_p.desc,
                    d_p.as_raw_ptr() as *const c_void,
                    enc_p.payload.len(),
                    None,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                )
                .unwrap();
            let d_yv = hip.alloc_bytes(m_d * 4).unwrap();
            let d_ym = hip.alloc_bytes(m_d * 4).unwrap();

            hip.set_force_moe_fp32_wmma_for_test(false);
            rt.exec_moe_grouped_plan(
                &gplan,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ews.as_raw_ptr() as *const c_void,
                d_yv.as_raw_ptr(),
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                1,
                2,
                LSI4_MEM_ALL_HIP_DEVICE,
                std::ptr::null_mut(),
            )
            .unwrap();
            hip.set_force_moe_fp32_wmma_for_test(true);
            rt.exec_moe_grouped_plan(
                &gplan,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ews.as_raw_ptr() as *const c_void,
                d_ym.as_raw_ptr(),
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                1,
                2,
                LSI4_MEM_ALL_HIP_DEVICE,
                std::ptr::null_mut(),
            )
            .unwrap();
            hip.set_force_moe_fp32_wmma_for_test(false);
            hip.device_synchronize().unwrap();

            let mut bv = vec![0u8; m_d * 4];
            let mut bm = vec![0u8; m_d * 4];
            hip.download_bytes_async(&mut bv, d_yv.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
            hip.download_bytes_async(&mut bm, d_ym.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
            hip.device_synchronize().unwrap();

            for r in 0..m_d {
                let mut ref_sum = 0.0f64;
                for (slot, &eid) in eids_g.iter().enumerate() {
                    let mut d0 = 0.0f64;
                    for c in 0..k_d {
                        d0 += (w_ref[(eid as usize * m_d + r) * k_d + c] as f64) * (x_128[c] as f64);
                    }
                    ref_sum += (ews_g[slot] as f64) * d0;
                }
                let exp_f32 = ref_sum as f32;
                let fv = f32::from_le_bytes(bv[r * 4..r * 4 + 4].try_into().unwrap());
                let fm = f32::from_le_bytes(bm[r * 4..r * 4 + 4].try_into().unwrap());
                assert_eq!(fv.to_bits(), fm.to_bits(), "0-ULP mismatch on {} row {}", label, r);
                assert!((fv - exp_f32).abs() <= 1e-6, "ref mismatch on {} row {}: got={} exp={}", label, r, fv, exp_f32);
            }
            keep_alive.push(Box::new((d_p, gplan)));
        }
    }
}

/// Verify single-token (`N = 1`) RDNA 4 `8`-Wave32 `1`-cycle `v_dot4_i32_iu8 + permlanex16`
/// pure-integer & pre-quantized Mixture-of-Experts kernels (`lsi4_rdna4_moe_gate_up_swiglu_int_n1_vdot`
/// and `lsi4_rdna4_moe_grouped_down_int_n1_vdot`) across `FP8` (`subformat 25` + `[128, 128]`
/// `BLOCK2D_INV`), `NVFP4` (mixed `subformat 8` + `subformat 1` + `16`-col `UE4M3` + `weight_scale_2`),
/// `INT8` (mixed `subformat 1, 2, 5, 7` + per-row `weight_scale`), and `GPTQ INT4` (`RAW` +
/// canonical `subformat 14` with `128`-col `scales` + `qzeros`) across `2D` and `3D` MoE plans,
/// proving `0`-ULP bit-identity vs `set_force_moe_int_wmma_for_test(true)`, `0` unpack/sync/D2H,
/// and `>= 8x` steady-state GPU speedup on `FP8` and `NVFP4`.
#[test]
fn test_phase65_moe_int_n1_vdot_parity_and_speed() {
    use common::{gpu_is_idle, GPU_TEST_MUTEX};
    use lsi4::codec::descriptor_types::{
        parse_swizzled_tile_plane_header, parse_v3_payload_directory, v3_plane_slice, AccuracyMode,
        DisabledDtypesMask, DtypeCode, BitLockV3EncodeSpec, PLANE_FLAG_SWIZZLED_EVEN_ODD,
    };
    use lsi4::common::dtypes::{
        FloatFormat, LSI4_DTYPE_BF16, LSI4_DTYPE_F32, LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_I32,
        LSI4_DTYPE_U4_PACKED, LSI4_DTYPE_U8,
    };
    use lsi4::common::float_formats::e2m1_nib_to_f32;
    use lsi4::common::gpu_abi_layout::{
        TensorRuntimeDesc as RtDesc, DESC_FLAG_HAS_QZEROS, DESC_FLAG_HAS_SCALE,
        DESC_FLAG_HAS_SCALE2, DESC_FLAG_HAS_WEIGHT_SCALE_INV, DESC_FLAG_IS_PASSTHROUGH,
        LSI4_DESC_MAGIC_V3,
    };
    use lsi4::runtime::{
        Lsi4AuxTensors, Lsi4MoeExpertTriplet, Lsi4MoeProjInput, Lsi4Runtime,
        LSI4_AUX_MEM_HIP_DEVICE, LSI4_BACKEND_HIP, LSI4_MEM_ALL_HIP_DEVICE,
        LSI4_MEM_HIP_DATA_HOST_DESC, LSI4_SCALE_BLOCK2D_INV, LSI4_SCALE_GROUP_WISE,
        LSI4_SCALE_PER_BLK16, LSI4_SCALE_PER_ROW,
    };
    use lsi4::codec::encode_bitlock_v3;
    use std::sync::atomic::Ordering::Relaxed;
    use std::time::Instant;

    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let _ = gpu_is_idle();

    let mut hip_opts = Lsi4RuntimeOpts::default();
    hip_opts.backend_pref = LSI4_BACKEND_HIP;
    hip_opts.disabled_dtypes_mask = 0; // enable NVFP4 (`subformat 8` & `subformat 1`)
    let Ok(rt) = Lsi4Runtime::new(Some(&hip_opts)) else {
        return;
    };
    if rt.active_backend != LSI4_BACKEND_HIP {
        return;
    }
    let hip = rt.hip.as_ref().unwrap();
    if !hip.is_rdna4() || !hip.has_rdna4_grouped_moe_kernels() {
        return;
    }

    struct IntWmmaResetGuard<'a>(&'a lsi4::backends::hip::HipBackend);
    impl<'a> Drop for IntWmmaResetGuard<'a> {
        fn drop(&mut self) {
            self.0.set_force_moe_int_wmma_for_test(false);
        }
    }
    let _reset_guard = IntWmmaResetGuard(hip);

    let inspect_subfmt_ids = |payload: &[u8]| -> Vec<u8> {
        let (_, entries) = parse_v3_payload_directory(payload).unwrap();
        let mut subs = Vec::new();
        for e in &entries {
            if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
                let sl = v3_plane_slice(payload, e).unwrap();
                let hdr = parse_swizzled_tile_plane_header(sl).unwrap();
                if !subs.contains(&hdr.subfmt) {
                    subs.push(hdr.subfmt);
                }
            }
        }
        subs.sort_unstable();
        subs
    };

    let make_bf16_vec = |len: usize, seed: usize| -> (Vec<u8>, Vec<f64>) {
        let mut raw = Vec::with_capacity(len * 2);
        let mut f64_vec = Vec::with_capacity(len);
        for i in 0..len {
            let v = (((i * 11 + seed * 7 + 3) % 17) as i32 - 8) as f32 * 0.125f32;
            let bits = f32_to_bf16_bits(v);
            raw.extend_from_slice(&bits.to_le_bytes());
            f64_vec.push(f32::from_bits((bits as u32) << 16) as f64);
        }
        (raw, f64_vec)
    };

    let eval_grouped_ref_f32 = |x_f64: &[f64],
                                w_f64: &[f64],
                                eids: &[i32],
                                ews: &[f32],
                                m_rows: usize,
                                k_cols: usize|
     -> Vec<f32> {
        let mut out = vec![0.0f64; m_rows];
        for (slot, &eid_i32) in eids.iter().enumerate() {
            let eid = eid_i32 as usize;
            let ew = ews[slot] as f64;
            let base = eid * m_rows * k_cols;
            for r in 0..m_rows {
                let mut acc = 0.0f64;
                for c in 0..k_cols {
                    acc += w_f64[base + r * k_cols + c] * x_f64[c];
                }
                out[r] += ew * acc;
            }
        }
        out.into_iter().map(|v| v as f32).collect()
    };

    let mut keep_alive: Vec<Box<dyn std::any::Any>> = Vec::new();

    // =========================================================================
    // 1) `FP8` (`subformat 25` + `[128, 128]` `LSI4_SCALE_BLOCK2D_INV` `FP32` scales):
    //    (a) `2D` per-expert `SwiGLU` `[E = 16, inter = 768, hid = 1536, top_k = 2]` (`>= 8x` speedup + `0`-ULP)
    //    (b) `3D` stacked `create_moe_grouped_plan` `[E = 4, M = 256, K = 256, top_k = 2]` (`0`-ULP + `FP64` ref)
    // =========================================================================
    {
        let build_fp8_matrix = |m: usize, k: usize, seed: usize| -> (Vec<u8>, Vec<u8>, Vec<f64>) {
            let sr = m.div_ceil(128);
            let sc = k.div_ceil(128);
            let mut sc_bytes = Vec::with_capacity(sr * sc * 4);
            let mut sc_f64 = vec![0.0f64; sr * sc];
            for br in 0..sr {
                for bc in 0..sc {
                    let sv = (1 + ((br * 3 + bc * 5 + seed) & 3)) as f32 * (1.0f32 / 256.0f32);
                    sc_bytes.extend_from_slice(&sv.to_le_bytes());
                    sc_f64[br * sc + bc] = sv as f64;
                }
            }
            let mut raw = vec![0u8; m * k];
            let mut w_f64 = vec![0.0f64; m * k];
            for r in 0..m {
                for c in 0..k {
                    // Span 8 normal E4M3 octaves (`exp = 4..=11`) with non-zero 3-bit mantissas
                    // and exact `+0.0` (`0x00`), so tiles exceed INT4/INT8 integer span while
                    // fitting cleanly inside `subformat 25` (`912 B < 1,024 B`, `0` NAT_CSR).
                    let b: u8 = if (r + c * 3 + seed) % 17 == 0 {
                        0x00u8
                    } else {
                        let exp: u8 = 4 + ((c as u8) & 7);
                        let mant: u8 = (((r * 5 + c * 3 + seed) as u8) & 0x7).max(1);
                        let sign: u8 = (((r ^ c ^ seed) as u8) & 1) << 7;
                        sign | (exp << 3) | mant
                    };
                    raw[r * k + c] = b;
                    let wv = FloatFormat::F8E4M3.raw_bits_to_f64(b as u32);
                    w_f64[r * k + c] = wv * sc_f64[(r / 128) * sc + (c / 128)];
                }
            }
            (raw, sc_bytes, w_f64)
        };

        let encode_fp8_v3 = |raw: &[u8], role: TensorRole, num_e: u32, m: u32, k: u32| {
            let enc = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    native_dtype: DtypeCode::F8E4M3,
                    role,
                    m_rows: m,
                    k_cols: k,
                    num_experts: num_e,
                    accuracy_mode: AccuracyMode::OutputReferred,
                    activation_dtype: LSI4_DTYPE_BF16,
                    disabled_dtypes: DisabledDtypesMask(0),
                    companion_flags: DESC_FLAG_HAS_WEIGHT_SCALE_INV,
                    ..Default::default()
                },
                raw,
            )
            .expect("encode_bitlock_v3 FP8 MoE failed");
            assert!(
                !enc.passthrough_preferred && enc.payload.len() < raw.len(),
                "expected compressed FP8 V3 payload ({} >= {})",
                enc.payload.len(),
                raw.len()
            );
            let subs = inspect_subfmt_ids(&enc.payload);
            assert!(
                subs.contains(&25),
                "expected FP8 subformat 25 in encoded payload, got {:?}",
                subs
            );
            enc
        };

        // 1a) `2D` per-expert `SwiGLU` `[E = 16, inter = 768, hid = 1536, top_k = 2]`.
        let num_e = 16usize;
        let inter_d = 768usize;
        let hid_d = 1536usize;
        let top_k = 2usize;
        let mut enc_gs = Vec::with_capacity(num_e);
        let mut enc_us = Vec::with_capacity(num_e);
        let mut enc_ds = Vec::with_capacity(num_e);
        let mut dev_gs = Vec::with_capacity(num_e);
        let mut dev_us = Vec::with_capacity(num_e);
        let mut dev_ds = Vec::with_capacity(num_e);
        let mut sc_gs = Vec::with_capacity(num_e);
        let mut sc_us = Vec::with_capacity(num_e);
        let mut sc_ds = Vec::with_capacity(num_e);
        let mut aux_gs = vec![Lsi4AuxTensors::default(); num_e];
        let mut aux_us = vec![Lsi4AuxTensors::default(); num_e];
        let mut aux_ds = vec![Lsi4AuxTensors::default(); num_e];

        for e in 0..num_e {
            let (rg, sg, _) = build_fp8_matrix(inter_d, hid_d, e * 13 + 1);
            let (ru, su, _) = build_fp8_matrix(inter_d, hid_d, e * 17 + 5);
            let (rd, sd, _) = build_fp8_matrix(hid_d, inter_d, e * 23 + 9);
            let eg = encode_fp8_v3(&rg, TensorRole::LinearWeight2D, 1, inter_d as u32, hid_d as u32);
            let eu = encode_fp8_v3(&ru, TensorRole::LinearWeight2D, 1, inter_d as u32, hid_d as u32);
            let ed = encode_fp8_v3(&rd, TensorRole::LinearWeight2D, 1, hid_d as u32, inter_d as u32);
            dev_gs.push(hip.upload_bytes(&eg.payload).unwrap());
            dev_us.push(hip.upload_bytes(&eu.payload).unwrap());
            dev_ds.push(hip.upload_bytes(&ed.payload).unwrap());
            let dsg = hip.upload_bytes(&sg).unwrap();
            let dsu = hip.upload_bytes(&su).unwrap();
            let dsd = hip.upload_bytes(&sd).unwrap();
            aux_gs[e].weight_scale_ptr = dsg.as_raw_ptr() as *const c_void;
            aux_gs[e].scale_dtype = LSI4_DTYPE_F32;
            aux_gs[e].scale_kind = LSI4_SCALE_BLOCK2D_INV;
            aux_gs[e].scale_rows = inter_d.div_ceil(128) as u32;
            aux_gs[e].scale_cols = hid_d.div_ceil(128) as u32;
            aux_gs[e].scale_inv_block_n = 128;
            aux_gs[e].scale_inv_block_k = 128;
            aux_gs[e].aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;

            aux_us[e] = aux_gs[e];
            aux_us[e].weight_scale_ptr = dsu.as_raw_ptr() as *const c_void;

            aux_ds[e].weight_scale_ptr = dsd.as_raw_ptr() as *const c_void;
            aux_ds[e].scale_dtype = LSI4_DTYPE_F32;
            aux_ds[e].scale_kind = LSI4_SCALE_BLOCK2D_INV;
            aux_ds[e].scale_rows = hid_d.div_ceil(128) as u32;
            aux_ds[e].scale_cols = inter_d.div_ceil(128) as u32;
            aux_ds[e].scale_inv_block_n = 128;
            aux_ds[e].scale_inv_block_k = 128;
            aux_ds[e].aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;

            sc_gs.push(dsg);
            sc_us.push(dsu);
            sc_ds.push(dsd);
            enc_gs.push(eg);
            enc_us.push(eu);
            enc_ds.push(ed);
        }

        let triplets: Vec<Lsi4MoeExpertTriplet<'_>> = (0..num_e)
            .map(|e| Lsi4MoeExpertTriplet {
                gate: Lsi4MoeProjInput {
                    desc: &enc_gs[e].desc,
                    planes_ptr: dev_gs[e].as_raw_ptr() as *const c_void,
                    planes_len: enc_gs[e].payload.len(),
                    aux: Some(&aux_gs[e]),
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
                up: Lsi4MoeProjInput {
                    desc: &enc_us[e].desc,
                    planes_ptr: dev_us[e].as_raw_ptr() as *const c_void,
                    planes_len: enc_us[e].payload.len(),
                    aux: Some(&aux_us[e]),
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
                down: Lsi4MoeProjInput {
                    desc: &enc_ds[e].desc,
                    planes_ptr: dev_ds[e].as_raw_ptr() as *const c_void,
                    planes_len: enc_ds[e].payload.len(),
                    aux: Some(&aux_ds[e]),
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
            })
            .collect();
        let plan_fp8_2d = rt.create_moe_experts_plan_per_expert(&triplets).unwrap();

        let (x_bf16, _) = make_bf16_vec(hid_d, 3);
        let eids_2d: [i32; 2] = [3, 11];
        let ews_2d: [f32; 2] = [0.625, 0.375];
        let d_x = hip.upload_bytes(&x_bf16).unwrap();
        let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids_2d)).unwrap();
        let d_ews = hip.upload_bytes(bytemuck::cast_slice(&ews_2d)).unwrap();
        let d_yv = hip.alloc_bytes(hid_d * 2).unwrap();
        let d_ym = hip.alloc_bytes(hid_d * 2).unwrap();

        hip.set_force_moe_int_wmma_for_test(false);
        for _ in 0..8 {
            rt.exec_moe_experts_plan(
                &plan_fp8_2d,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ews.as_raw_ptr() as *const c_void,
                d_yv.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                1,
                top_k as u32,
                LSI4_MEM_ALL_HIP_DEVICE,
                std::ptr::null_mut(),
            )
            .unwrap();
        }
        hip.device_synchronize().unwrap();

        hip.reset_telemetry();
        let batch_iters = 20usize;
        let n_batches = 3usize;
        let mut fp8_vdot_us = f64::INFINITY;
        for b in 0..n_batches {
            let t0_vdot = Instant::now();
            for _ in 0..batch_iters {
                rt.exec_moe_experts_plan(
                    &plan_fp8_2d,
                    d_x.as_raw_ptr() as *const c_void,
                    d_eids.as_raw_ptr() as *const c_void,
                    d_ews.as_raw_ptr() as *const c_void,
                    d_yv.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    1,
                    top_k as u32,
                    LSI4_MEM_ALL_HIP_DEVICE,
                    std::ptr::null_mut(),
                )
                .unwrap();
            }
            assert_eq!(hip.telemetry_scratch_unpack_launches.load(Relaxed), 0);
            assert_eq!(hip.telemetry_stream_sync_calls.load(Relaxed), b as u64);
            assert_eq!(hip.d2h_transfer_bytes(), 0);
            hip.device_synchronize().unwrap();
            fp8_vdot_us = fp8_vdot_us.min(t0_vdot.elapsed().as_secs_f64() * 1e6 / (batch_iters as f64));
        }
        assert_eq!(
            hip.telemetry_matrix_core_launches.load(Relaxed),
            (n_batches * batch_iters * 2) as u64
        );

        hip.set_force_moe_int_wmma_for_test(true);
        for _ in 0..8 {
            rt.exec_moe_experts_plan(
                &plan_fp8_2d,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ews.as_raw_ptr() as *const c_void,
                d_ym.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                1,
                top_k as u32,
                LSI4_MEM_ALL_HIP_DEVICE,
                std::ptr::null_mut(),
            )
            .unwrap();
        }
        hip.device_synchronize().unwrap();
        let mut fp8_mc_us = f64::INFINITY;
        for _ in 0..n_batches {
            let t0_mc = Instant::now();
            for _ in 0..batch_iters {
                rt.exec_moe_experts_plan(
                    &plan_fp8_2d,
                    d_x.as_raw_ptr() as *const c_void,
                    d_eids.as_raw_ptr() as *const c_void,
                    d_ews.as_raw_ptr() as *const c_void,
                    d_ym.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    1,
                    top_k as u32,
                    LSI4_MEM_ALL_HIP_DEVICE,
                    std::ptr::null_mut(),
                )
                .unwrap();
            }
            hip.device_synchronize().unwrap();
            fp8_mc_us = fp8_mc_us.min(t0_mc.elapsed().as_secs_f64() * 1e6 / (batch_iters as f64));
        }
        hip.set_force_moe_int_wmma_for_test(false);

        let mut bv = vec![0u8; hid_d * 2];
        let mut bm = vec![0u8; hid_d * 2];
        hip.download_bytes_async(&mut bv, d_yv.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.download_bytes_async(&mut bm, d_ym.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.device_synchronize().unwrap();
        for h in 0..hid_d {
            let uv = u16::from_le_bytes(bv[h * 2..h * 2 + 2].try_into().unwrap());
            let um = u16::from_le_bytes(bm[h * 2..h * 2 + 2].try_into().unwrap());
            assert_eq!(uv, um, "0-ULP mismatch on 2D FP8 subformat 25 col {}: {:#06x} vs {:#06x}", h, uv, um);
        }
        let fp8_speedup = fp8_mc_us / fp8_vdot_us;
        println!(
            "[phase65-moe-int-vdot] 2D FP8 subfmt25 [E=16, inter=768, hid=1536, top_k=2]: int_n1_vdot={:.2} us vs wmma_mc={:.2} us ({:.2}x speedup, 0-ULP exact)",
            fp8_vdot_us, fp8_mc_us, fp8_speedup
        );
        assert!(
            fp8_speedup >= 8.0,
            "expected >= 8.0x speedup on 2D FP8 MoE N=1 V_DOT, got {:.2}x ({:.2} us vs {:.2} us)",
            fp8_speedup,
            fp8_vdot_us,
            fp8_mc_us
        );

        // 1b) `3D` stacked `create_moe_grouped_plan` `[E = 4, M = 256, K = 256]`.
        let e3 = 4usize;
        let m3 = 256usize;
        let k3 = 256usize;
        let (raw3, sc3, w3_f64) = build_fp8_matrix(e3 * m3, k3, 41);
        let enc3 = encode_fp8_v3(&raw3, TensorRole::MoeExpert3D, e3 as u32, m3 as u32, k3 as u32);
        let d_p3 = hip.upload_bytes(&enc3.payload).unwrap();
        let d_sc3 = hip.upload_bytes(&sc3).unwrap();
        let mut aux3 = Lsi4AuxTensors::default();
        aux3.weight_scale_ptr = d_sc3.as_raw_ptr() as *const c_void;
        aux3.scale_dtype = LSI4_DTYPE_F32;
        aux3.scale_kind = LSI4_SCALE_BLOCK2D_INV;
        aux3.scale_rows = (e3 * m3).div_ceil(128) as u32;
        aux3.scale_cols = k3.div_ceil(128) as u32;
        aux3.scale_inv_block_n = 128;
        aux3.scale_inv_block_k = 128;
        aux3.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;
        let gplan3 = rt
            .create_moe_grouped_plan(
                &enc3.desc,
                d_p3.as_raw_ptr() as *const c_void,
                enc3.payload.len(),
                Some(&aux3),
                LSI4_MEM_HIP_DATA_HOST_DESC,
            )
            .unwrap();
        let (x3_bf16, x3_f64) = make_bf16_vec(k3, 19);
        let eids3: [i32; 2] = [1, 3];
        let ews3: [f32; 2] = [0.75, 0.25];
        let ref3 = eval_grouped_ref_f32(&x3_f64, &w3_f64, &eids3, &ews3, m3, k3);
        let dx3 = hip.upload_bytes(&x3_bf16).unwrap();
        let de3 = hip.upload_bytes(bytemuck::cast_slice(&eids3)).unwrap();
        let dw3 = hip.upload_bytes(bytemuck::cast_slice(&ews3)).unwrap();
        let dy3_v = hip.alloc_bytes(m3 * 2).unwrap();
        let dy3_m = hip.alloc_bytes(m3 * 2).unwrap();

        hip.set_force_moe_int_wmma_for_test(false);
        hip.reset_telemetry();
        rt.exec_moe_grouped_plan(
            &gplan3,
            dx3.as_raw_ptr() as *const c_void,
            de3.as_raw_ptr() as *const c_void,
            dw3.as_raw_ptr() as *const c_void,
            dy3_v.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        assert_eq!(hip.telemetry_matrix_core_launches.load(Relaxed), 1);
        hip.set_force_moe_int_wmma_for_test(true);
        rt.exec_moe_grouped_plan(
            &gplan3,
            dx3.as_raw_ptr() as *const c_void,
            de3.as_raw_ptr() as *const c_void,
            dw3.as_raw_ptr() as *const c_void,
            dy3_m.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.set_force_moe_int_wmma_for_test(false);
        hip.device_synchronize().unwrap();
        let mut b3v = vec![0u8; m3 * 2];
        let mut b3m = vec![0u8; m3 * 2];
        hip.download_bytes_async(&mut b3v, dy3_v.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.download_bytes_async(&mut b3m, dy3_m.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.device_synchronize().unwrap();
        for r in 0..m3 {
            let uv = u16::from_le_bytes(b3v[r * 2..r * 2 + 2].try_into().unwrap());
            let um = u16::from_le_bytes(b3m[r * 2..r * 2 + 2].try_into().unwrap());
            assert_eq!(uv, um, "0-ULP mismatch on 3D FP8 grouped row {}: {:#06x} vs {:#06x}", r, uv, um);
            let fv = f32::from_bits((uv as u32) << 16);
            assert!(
                (fv - ref3[r]).abs() <= 0.02 * ref3[r].abs().max(1.0),
                "BF16 ref mismatch on 3D FP8 grouped row {}: got={} exp={}",
                r,
                fv,
                ref3[r]
            );
        }

        keep_alive.push(Box::new((
            dev_gs, dev_us, dev_ds, sc_gs, sc_us, sc_ds, plan_fp8_2d, d_p3, d_sc3, gplan3,
        )));
    }

    // =========================================================================
    // 2) `NVFP4` (mixed `subformat 8` + `subformat 1` + `16`-col `UE4M3` + `weight_scale_2`):
    //    (a) `2D` per-expert `SwiGLU` `[E = 16, inter = 768, hid = 1536, top_k = 2]` (`>= 8x` speedup + `0`-ULP)
    //    (b) `3D` stacked `create_moe_grouped_plan` `[E = 4, M = 256, K = 256, top_k = 2]` (`0`-ULP + `FP64` ref)
    // =========================================================================
    {
        let nz_e2m1: [u8; 8] = [1, 2, 3, 4, 9, 10, 11, 12];
        let nv_s2 = 0.03125f32;
        let build_nvfp4_matrix = |m: usize, k: usize, seed: usize| -> (Vec<u8>, Vec<u8>, Vec<f64>) {
            let mut packed = vec![0u8; m * (k / 2)];
            let mut sc_bytes = vec![0u8; m * (k / 16)];
            let ws_vals = [0.25f32, 0.375f32, 0.5f32, 0.75f32];
            for r in 0..m {
                for b16 in 0..(k / 16) {
                    sc_bytes[r * (k / 16) + b16] = f32_to_e4m3_byte(ws_vals[(r + b16 + seed) & 3]);
                }
                let tm = r / 16;
                for q in 0..(k / 4) {
                    let b64 = q / 16;
                    // First 3 of every 4 `[16 x 64]` tiles are 2:4 sparse (`subformat 1`, 320 B);
                    // 4th tile is dense (`subformat 8`, 512 B) -> mixed `{1, 8}` strictly < 512 B/tile!
                    let is_sparse_tile = ((tm + b64) & 3) != 3;
                    let mut n = [0u8; 4];
                    if is_sparse_tile {
                        let l0 = (r + q + seed) & 1;
                        let l1 = 2 + ((r * 3 + q + seed) & 1);
                        n[l0] = nz_e2m1[(r * 5 + q + seed) & 7];
                        n[l1] = nz_e2m1[(r * 7 + q * 3 + seed) & 7];
                    } else {
                        for j in 0..4 {
                            n[j] = nz_e2m1[(r * 3 + q * 5 + j + seed) & 7];
                        }
                    }
                    packed[r * (k / 2) + q * 2 + 0] = n[0] | (n[1] << 4);
                    packed[r * (k / 2) + q * 2 + 1] = n[2] | (n[3] << 4);
                }
            }
            let mut w_f64 = vec![0.0f64; m * k];
            for r in 0..m {
                for c in 0..k {
                    let b = packed[r * (k / 2) + (c / 2)];
                    let nib = if (c & 1) == 0 { b & 0xF } else { b >> 4 };
                    let sb = sc_bytes[r * (k / 16) + (c / 16)];
                    let sc = FloatFormat::F8E4M3.raw_bits_to_f64(sb as u32);
                    w_f64[r * k + c] = (e2m1_nib_to_f32(nib) as f64) * sc * (nv_s2 as f64);
                }
            }
            (packed, sc_bytes, w_f64)
        };

        let encode_nvfp4_v3 = |raw: &[u8], role: TensorRole, num_e: u32, m: u32, k: u32| {
            let enc = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    native_dtype: DtypeCode::Nvfp4,
                    role,
                    m_rows: m,
                    k_cols: k,
                    num_experts: num_e,
                    accuracy_mode: AccuracyMode::OutputReferred,
                    activation_dtype: LSI4_DTYPE_BF16,
                    disabled_dtypes: DisabledDtypesMask(0),
                    tensor_scale_secondary: nv_s2,
                    companion_flags: DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_SCALE2,
                    ..Default::default()
                },
                raw,
            )
            .expect("encode_bitlock_v3 NVFP4 MoE failed");
            assert!(
                !enc.passthrough_preferred && enc.payload.len() < raw.len(),
                "expected compressed NVFP4 V3 payload ({} >= {})",
                enc.payload.len(),
                raw.len()
            );
            let subs = inspect_subfmt_ids(&enc.payload);
            assert!(
                subs.contains(&1) && subs.contains(&8),
                "expected mixed NVFP4 subformats 1 and 8, got {:?}",
                subs
            );
            enc
        };

        // 2a) `2D` per-expert `SwiGLU` `[E = 16, inter = 768, hid = 1536, top_k = 2]`.
        let num_e = 16usize;
        let inter_d = 768usize;
        let hid_d = 1536usize;
        let top_k = 2usize;
        let mut enc_gs = Vec::with_capacity(num_e);
        let mut enc_us = Vec::with_capacity(num_e);
        let mut enc_ds = Vec::with_capacity(num_e);
        let mut dev_gs = Vec::with_capacity(num_e);
        let mut dev_us = Vec::with_capacity(num_e);
        let mut dev_ds = Vec::with_capacity(num_e);
        let mut sc_gs = Vec::with_capacity(num_e);
        let mut sc_us = Vec::with_capacity(num_e);
        let mut sc_ds = Vec::with_capacity(num_e);
        let mut aux_gs = vec![Lsi4AuxTensors::default(); num_e];
        let mut aux_us = vec![Lsi4AuxTensors::default(); num_e];
        let mut aux_ds = vec![Lsi4AuxTensors::default(); num_e];

        for e in 0..num_e {
            let (rg, sg, _) = build_nvfp4_matrix(inter_d, hid_d, e * 11 + 2);
            let (ru, su, _) = build_nvfp4_matrix(inter_d, hid_d, e * 19 + 6);
            let (rd, sd, _) = build_nvfp4_matrix(hid_d, inter_d, e * 29 + 10);
            let eg = encode_nvfp4_v3(&rg, TensorRole::LinearWeight2D, 1, inter_d as u32, hid_d as u32);
            let eu = encode_nvfp4_v3(&ru, TensorRole::LinearWeight2D, 1, inter_d as u32, hid_d as u32);
            let ed = encode_nvfp4_v3(&rd, TensorRole::LinearWeight2D, 1, hid_d as u32, inter_d as u32);
            dev_gs.push(hip.upload_bytes(&eg.payload).unwrap());
            dev_us.push(hip.upload_bytes(&eu.payload).unwrap());
            dev_ds.push(hip.upload_bytes(&ed.payload).unwrap());
            let dsg = hip.upload_bytes(&sg).unwrap();
            let dsu = hip.upload_bytes(&su).unwrap();
            let dsd = hip.upload_bytes(&sd).unwrap();
            aux_gs[e].weight_scale_ptr = dsg.as_raw_ptr() as *const c_void;
            aux_gs[e].scale_dtype = LSI4_DTYPE_F8_E4M3;
            aux_gs[e].scale_kind = LSI4_SCALE_PER_BLK16;
            aux_gs[e].scale_rows = inter_d as u32;
            aux_gs[e].scale_cols = (hid_d / 16) as u32;
            aux_gs[e].group_size = 16;
            aux_gs[e].aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;

            aux_us[e] = aux_gs[e];
            aux_us[e].weight_scale_ptr = dsu.as_raw_ptr() as *const c_void;

            aux_ds[e].weight_scale_ptr = dsd.as_raw_ptr() as *const c_void;
            aux_ds[e].scale_dtype = LSI4_DTYPE_F8_E4M3;
            aux_ds[e].scale_kind = LSI4_SCALE_PER_BLK16;
            aux_ds[e].scale_rows = hid_d as u32;
            aux_ds[e].scale_cols = (inter_d / 16) as u32;
            aux_ds[e].group_size = 16;
            aux_ds[e].aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;

            sc_gs.push(dsg);
            sc_us.push(dsu);
            sc_ds.push(dsd);
            enc_gs.push(eg);
            enc_us.push(eu);
            enc_ds.push(ed);
        }

        let triplets: Vec<Lsi4MoeExpertTriplet<'_>> = (0..num_e)
            .map(|e| Lsi4MoeExpertTriplet {
                gate: Lsi4MoeProjInput {
                    desc: &enc_gs[e].desc,
                    planes_ptr: dev_gs[e].as_raw_ptr() as *const c_void,
                    planes_len: enc_gs[e].payload.len(),
                    aux: Some(&aux_gs[e]),
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
                up: Lsi4MoeProjInput {
                    desc: &enc_us[e].desc,
                    planes_ptr: dev_us[e].as_raw_ptr() as *const c_void,
                    planes_len: enc_us[e].payload.len(),
                    aux: Some(&aux_us[e]),
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
                down: Lsi4MoeProjInput {
                    desc: &enc_ds[e].desc,
                    planes_ptr: dev_ds[e].as_raw_ptr() as *const c_void,
                    planes_len: enc_ds[e].payload.len(),
                    aux: Some(&aux_ds[e]),
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
            })
            .collect();
        let plan_nv_2d = rt.create_moe_experts_plan_per_expert(&triplets).unwrap();

        let (x_bf16, _) = make_bf16_vec(hid_d, 7);
        let eids_2d: [i32; 2] = [2, 14];
        let ews_2d: [f32; 2] = [0.5, 0.5];
        let d_x = hip.upload_bytes(&x_bf16).unwrap();
        let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids_2d)).unwrap();
        let d_ews = hip.upload_bytes(bytemuck::cast_slice(&ews_2d)).unwrap();
        let d_yv = hip.alloc_bytes(hid_d * 2).unwrap();
        let d_ym = hip.alloc_bytes(hid_d * 2).unwrap();

        hip.set_force_moe_int_wmma_for_test(false);
        for _ in 0..8 {
            rt.exec_moe_experts_plan(
                &plan_nv_2d,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ews.as_raw_ptr() as *const c_void,
                d_yv.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                1,
                top_k as u32,
                LSI4_MEM_ALL_HIP_DEVICE,
                std::ptr::null_mut(),
            )
            .unwrap();
        }
        hip.device_synchronize().unwrap();

        hip.reset_telemetry();
        let batch_iters = 20usize;
        let n_batches = 3usize;
        let mut nv_vdot_us = f64::INFINITY;
        for b in 0..n_batches {
            let t0_vdot = Instant::now();
            for _ in 0..batch_iters {
                rt.exec_moe_experts_plan(
                    &plan_nv_2d,
                    d_x.as_raw_ptr() as *const c_void,
                    d_eids.as_raw_ptr() as *const c_void,
                    d_ews.as_raw_ptr() as *const c_void,
                    d_yv.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    1,
                    top_k as u32,
                    LSI4_MEM_ALL_HIP_DEVICE,
                    std::ptr::null_mut(),
                )
                .unwrap();
            }
            assert_eq!(hip.telemetry_scratch_unpack_launches.load(Relaxed), 0);
            assert_eq!(hip.telemetry_stream_sync_calls.load(Relaxed), b as u64);
            assert_eq!(hip.d2h_transfer_bytes(), 0);
            hip.device_synchronize().unwrap();
            nv_vdot_us = nv_vdot_us.min(t0_vdot.elapsed().as_secs_f64() * 1e6 / (batch_iters as f64));
        }
        assert_eq!(
            hip.telemetry_matrix_core_launches.load(Relaxed),
            (n_batches * batch_iters * 2) as u64
        );

        hip.set_force_moe_int_wmma_for_test(true);
        for _ in 0..8 {
            rt.exec_moe_experts_plan(
                &plan_nv_2d,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ews.as_raw_ptr() as *const c_void,
                d_ym.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                1,
                top_k as u32,
                LSI4_MEM_ALL_HIP_DEVICE,
                std::ptr::null_mut(),
            )
            .unwrap();
        }
        hip.device_synchronize().unwrap();
        let mut nv_mc_us = f64::INFINITY;
        for _ in 0..n_batches {
            let t0_mc = Instant::now();
            for _ in 0..batch_iters {
                rt.exec_moe_experts_plan(
                    &plan_nv_2d,
                    d_x.as_raw_ptr() as *const c_void,
                    d_eids.as_raw_ptr() as *const c_void,
                    d_ews.as_raw_ptr() as *const c_void,
                    d_ym.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    1,
                    top_k as u32,
                    LSI4_MEM_ALL_HIP_DEVICE,
                    std::ptr::null_mut(),
                )
                .unwrap();
            }
            hip.device_synchronize().unwrap();
            nv_mc_us = nv_mc_us.min(t0_mc.elapsed().as_secs_f64() * 1e6 / (batch_iters as f64));
        }
        hip.set_force_moe_int_wmma_for_test(false);

        let mut bv = vec![0u8; hid_d * 2];
        let mut bm = vec![0u8; hid_d * 2];
        hip.download_bytes_async(&mut bv, d_yv.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.download_bytes_async(&mut bm, d_ym.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.device_synchronize().unwrap();
        for h in 0..hid_d {
            let uv = u16::from_le_bytes(bv[h * 2..h * 2 + 2].try_into().unwrap());
            let um = u16::from_le_bytes(bm[h * 2..h * 2 + 2].try_into().unwrap());
            assert_eq!(uv, um, "0-ULP mismatch on 2D NVFP4 mixed subfmt 1+8 col {}: {:#06x} vs {:#06x}", h, uv, um);
        }
        let nv_speedup = nv_mc_us / nv_vdot_us;
        println!(
            "[phase65-moe-int-vdot] 2D NVFP4 subfmt1+8 [E=16, inter=768, hid=1536, top_k=2]: int_n1_vdot={:.2} us vs wmma_mc={:.2} us ({:.2}x speedup, 0-ULP exact)",
            nv_vdot_us, nv_mc_us, nv_speedup
        );
        assert!(
            nv_speedup >= 8.0,
            "expected >= 8.0x speedup on 2D NVFP4 MoE N=1 V_DOT, got {:.2}x ({:.2} us vs {:.2} us)",
            nv_speedup,
            nv_vdot_us,
            nv_mc_us
        );

        // 2b) `3D` stacked `create_moe_grouped_plan` `[E = 4, M = 256, K = 256]`.
        let e3 = 4usize;
        let m3 = 256usize;
        let k3 = 256usize;
        let (raw3, sc3, w3_f64) = build_nvfp4_matrix(e3 * m3, k3, 53);
        let enc3 = encode_nvfp4_v3(&raw3, TensorRole::MoeExpert3D, e3 as u32, m3 as u32, k3 as u32);
        let d_p3 = hip.upload_bytes(&enc3.payload).unwrap();
        let d_sc3 = hip.upload_bytes(&sc3).unwrap();
        let mut aux3 = Lsi4AuxTensors::default();
        aux3.weight_scale_ptr = d_sc3.as_raw_ptr() as *const c_void;
        aux3.scale_dtype = LSI4_DTYPE_F8_E4M3;
        aux3.scale_kind = LSI4_SCALE_PER_BLK16;
        aux3.scale_rows = (e3 * m3) as u32;
        aux3.scale_cols = (k3 / 16) as u32;
        aux3.group_size = 16;
        aux3.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;
        let gplan3 = rt
            .create_moe_grouped_plan(
                &enc3.desc,
                d_p3.as_raw_ptr() as *const c_void,
                enc3.payload.len(),
                Some(&aux3),
                LSI4_MEM_HIP_DATA_HOST_DESC,
            )
            .unwrap();
        let (x3_bf16, x3_f64) = make_bf16_vec(k3, 29);
        let eids3: [i32; 2] = [0, 2];
        let ews3: [f32; 2] = [0.25, 0.75];
        let ref3 = eval_grouped_ref_f32(&x3_f64, &w3_f64, &eids3, &ews3, m3, k3);
        let dx3 = hip.upload_bytes(&x3_bf16).unwrap();
        let de3 = hip.upload_bytes(bytemuck::cast_slice(&eids3)).unwrap();
        let dw3 = hip.upload_bytes(bytemuck::cast_slice(&ews3)).unwrap();
        let dy3_v = hip.alloc_bytes(m3 * 2).unwrap();
        let dy3_m = hip.alloc_bytes(m3 * 2).unwrap();

        hip.set_force_moe_int_wmma_for_test(false);
        hip.reset_telemetry();
        rt.exec_moe_grouped_plan(
            &gplan3,
            dx3.as_raw_ptr() as *const c_void,
            de3.as_raw_ptr() as *const c_void,
            dw3.as_raw_ptr() as *const c_void,
            dy3_v.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        assert_eq!(hip.telemetry_matrix_core_launches.load(Relaxed), 1);
        hip.set_force_moe_int_wmma_for_test(true);
        rt.exec_moe_grouped_plan(
            &gplan3,
            dx3.as_raw_ptr() as *const c_void,
            de3.as_raw_ptr() as *const c_void,
            dw3.as_raw_ptr() as *const c_void,
            dy3_m.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.set_force_moe_int_wmma_for_test(false);
        hip.device_synchronize().unwrap();
        let mut b3v = vec![0u8; m3 * 2];
        let mut b3m = vec![0u8; m3 * 2];
        hip.download_bytes_async(&mut b3v, dy3_v.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.download_bytes_async(&mut b3m, dy3_m.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.device_synchronize().unwrap();
        for r in 0..m3 {
            let uv = u16::from_le_bytes(b3v[r * 2..r * 2 + 2].try_into().unwrap());
            let um = u16::from_le_bytes(b3m[r * 2..r * 2 + 2].try_into().unwrap());
            assert_eq!(uv, um, "0-ULP mismatch on 3D NVFP4 grouped row {}: {:#06x} vs {:#06x}", r, uv, um);
            let fv = f32::from_bits((uv as u32) << 16);
            assert!(
                (fv - ref3[r]).abs() <= 0.02 * ref3[r].abs().max(1.0),
                "BF16 ref mismatch on 3D NVFP4 grouped row {}: got={} exp={}",
                r,
                fv,
                ref3[r]
            );
        }

        keep_alive.push(Box::new((
            dev_gs, dev_us, dev_ds, sc_gs, sc_us, sc_ds, plan_nv_2d, d_p3, d_sc3, gplan3,
        )));
    }

    // =========================================================================
    // 3) `INT8` (mixed `subformat 1, 2, 5, 7` + per-row `LSI4_SCALE_PER_ROW` `weight_scale`):
    //    `3D` fused `gate_up_proj` + `down_proj` (`create_moe_experts_plan_stacked`) AND `2D` per-expert
    // =========================================================================
    {
        let build_int8_mixed_matrix = |m: usize, k: usize, seed: usize| -> (Vec<u8>, Vec<u8>) {
            let mut raw = vec![0u8; m * k];
            let mut sc_bytes = Vec::with_capacity(m * 4);
            let sc_vals = [1.0f32 / 1024.0, 1.25f32 / 1024.0, 1.5f32 / 1024.0, 1.75f32 / 1024.0];
            for r in 0..m {
                sc_bytes.extend_from_slice(&sc_vals[(r + seed) & 3].to_le_bytes());
                let tm = r / 16;
                for q in 0..(k / 4) {
                    let b64 = q / 16;
                    let kind = (tm + b64) & 3;
                    let mut v = [0i8; 4];
                    match kind {
                        0 => {
                            // 2:4 sparse INT4 -> subformat 1
                            let l0 = (r + q + seed) & 1;
                            let l1 = 2 + ((r * 3 + q + seed) & 1);
                            v[l0] = ((1 + ((r + q + seed) % 6)) as i8) * if ((r + q) & 1) == 0 { 1 } else { -1 };
                            v[l1] = ((1 + ((r * 5 + q + seed) % 6)) as i8) * if ((r + q) & 2) == 0 { 1 } else { -1 };
                        }
                        1 => {
                            // Dense INT4 -> subformat 2
                            for j in 0..4 {
                                v[j] = ((1 + ((r * 3 + q + j + seed) % 7)) as i8)
                                    * if ((r + q + j) & 1) == 0 { 1 } else { -1 };
                            }
                        }
                        2 => {
                            // 2:4 sparse INT8 (|q| >= 16) -> subformat 5
                            let l0 = (r + q + seed) & 1;
                            let l1 = 2 + ((r * 3 + q + seed) & 1);
                            v[l0] = ((20 + ((r * 7 + q + seed) % 40)) as i8) * if ((r + q) & 1) == 0 { 1 } else { -1 };
                            v[l1] = ((20 + ((r * 3 + q * 5 + seed) % 40)) as i8)
                                * if ((r + q) & 2) == 0 { 1 } else { -1 };
                        }
                        _ => {
                            // Dense INT8 (|q| >= 16) -> subformat 7
                            for j in 0..4 {
                                v[j] = ((20 + ((r * 5 + q * 3 + j + seed) % 45)) as i8)
                                    * if ((r + q + j) & 1) == 0 { 1 } else { -1 };
                            }
                        }
                    }
                    for j in 0..4 {
                        raw[r * k + q * 4 + j] = v[j] as u8;
                    }
                }
            }
            (raw, sc_bytes)
        };

        let encode_int8_v3 = |raw: &[u8], role: TensorRole, num_e: u32, m: u32, k: u32| {
            let enc = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    native_dtype: DtypeCode::I8,
                    role,
                    m_rows: m,
                    k_cols: k,
                    num_experts: num_e,
                    accuracy_mode: AccuracyMode::OutputReferred,
                    activation_dtype: LSI4_DTYPE_BF16,
                    disabled_dtypes: DisabledDtypesMask(0),
                    companion_flags: DESC_FLAG_HAS_SCALE,
                    ..Default::default()
                },
                raw,
            )
            .expect("encode_bitlock_v3 INT8 MoE failed");
            assert!(
                !enc.passthrough_preferred && enc.payload.len() < raw.len(),
                "expected compressed INT8 V3 payload ({} >= {})",
                enc.payload.len(),
                raw.len()
            );
            let subs = inspect_subfmt_ids(&enc.payload);
            assert!(
                subs.contains(&1) && subs.contains(&2) && subs.contains(&5) && subs.contains(&7),
                "expected mixed INT8 subformats {{1, 2, 5, 7}}, got {:?}",
                subs
            );
            enc
        };

        let num_e = 4usize;
        let inter_d = 256usize;
        let hid_d = 256usize;

        // 3a) `3D` fused `gate_up_proj` + `down_proj` (`create_moe_experts_plan_stacked`).
        let (raw_gu, sc_gu) = build_int8_mixed_matrix(num_e * 2 * inter_d, hid_d, 13);
        let (raw_dn, sc_dn) = build_int8_mixed_matrix(num_e * hid_d, inter_d, 37);
        let enc_gu = encode_int8_v3(
            &raw_gu,
            TensorRole::MoeExpert3D,
            num_e as u32,
            (2 * inter_d) as u32,
            hid_d as u32,
        );
        let enc_dn = encode_int8_v3(
            &raw_dn,
            TensorRole::MoeExpert3D,
            num_e as u32,
            hid_d as u32,
            inter_d as u32,
        );
        let d_gu = hip.upload_bytes(&enc_gu.payload).unwrap();
        let d_dn = hip.upload_bytes(&enc_dn.payload).unwrap();
        let d_sc_gu = hip.upload_bytes(&sc_gu).unwrap();
        let d_sc_dn = hip.upload_bytes(&sc_dn).unwrap();
        let mut aux_gu = Lsi4AuxTensors::default();
        aux_gu.weight_scale_ptr = d_sc_gu.as_raw_ptr() as *const c_void;
        aux_gu.scale_dtype = LSI4_DTYPE_F32;
        aux_gu.scale_kind = LSI4_SCALE_PER_ROW;
        aux_gu.scale_rows = (num_e * 2 * inter_d) as u32;
        aux_gu.scale_cols = 1;
        aux_gu.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;
        let mut aux_dn = Lsi4AuxTensors::default();
        aux_dn.weight_scale_ptr = d_sc_dn.as_raw_ptr() as *const c_void;
        aux_dn.scale_dtype = LSI4_DTYPE_F32;
        aux_dn.scale_kind = LSI4_SCALE_PER_ROW;
        aux_dn.scale_rows = (num_e * hid_d) as u32;
        aux_dn.scale_cols = 1;
        aux_dn.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;

        let gu_in = Lsi4MoeProjInput {
            desc: &enc_gu.desc,
            planes_ptr: d_gu.as_raw_ptr() as *const c_void,
            planes_len: enc_gu.payload.len(),
            aux: Some(&aux_gu),
            mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
        };
        let dn_in = Lsi4MoeProjInput {
            desc: &enc_dn.desc,
            planes_ptr: d_dn.as_raw_ptr() as *const c_void,
            planes_len: enc_dn.payload.len(),
            aux: Some(&aux_dn),
            mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
        };
        let plan_i8_3d = rt.create_moe_experts_plan_stacked(gu_in, gu_in, dn_in).unwrap();

        let (x_bf16, _) = make_bf16_vec(hid_d, 23);
        let eids_i8: [i32; 2] = [0, 3];
        let ews_i8: [f32; 2] = [0.625, 0.375];
        let d_x = hip.upload_bytes(&x_bf16).unwrap();
        let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids_i8)).unwrap();
        let d_ews = hip.upload_bytes(bytemuck::cast_slice(&ews_i8)).unwrap();
        let d_yv = hip.alloc_bytes(hid_d * 2).unwrap();
        let d_ym = hip.alloc_bytes(hid_d * 2).unwrap();

        hip.set_force_moe_int_wmma_for_test(false);
        hip.reset_telemetry();
        rt.exec_moe_experts_plan(
            &plan_i8_3d,
            d_x.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ews.as_raw_ptr() as *const c_void,
            d_yv.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        assert_eq!(hip.telemetry_matrix_core_launches.load(Relaxed), 2);
        assert_eq!(hip.telemetry_scratch_unpack_launches.load(Relaxed), 0);
        assert_eq!(hip.telemetry_stream_sync_calls.load(Relaxed), 0);
        assert_eq!(hip.d2h_transfer_bytes(), 0);

        hip.set_force_moe_int_wmma_for_test(true);
        rt.exec_moe_experts_plan(
            &plan_i8_3d,
            d_x.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ews.as_raw_ptr() as *const c_void,
            d_ym.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.set_force_moe_int_wmma_for_test(false);
        hip.device_synchronize().unwrap();

        let mut bv = vec![0u8; hid_d * 2];
        let mut bm = vec![0u8; hid_d * 2];
        hip.download_bytes_async(&mut bv, d_yv.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.download_bytes_async(&mut bm, d_ym.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.device_synchronize().unwrap();
        for h in 0..hid_d {
            let uv = u16::from_le_bytes(bv[h * 2..h * 2 + 2].try_into().unwrap());
            let um = u16::from_le_bytes(bm[h * 2..h * 2 + 2].try_into().unwrap());
            assert_eq!(uv, um, "0-ULP mismatch on 3D INT8 mixed subfmt {{1,2,5,7}} col {}", h);
        }

        // 3b) `2D` per-expert `SwiGLU` (`create_moe_experts_plan_per_expert`).
        let mut enc_gs = Vec::with_capacity(num_e);
        let mut enc_us = Vec::with_capacity(num_e);
        let mut enc_ds = Vec::with_capacity(num_e);
        let mut dev_gs = Vec::with_capacity(num_e);
        let mut dev_us = Vec::with_capacity(num_e);
        let mut dev_ds = Vec::with_capacity(num_e);
        let mut sc_gs = Vec::with_capacity(num_e);
        let mut sc_us = Vec::with_capacity(num_e);
        let mut sc_ds = Vec::with_capacity(num_e);
        let mut aux_gs = vec![Lsi4AuxTensors::default(); num_e];
        let mut aux_us = vec![Lsi4AuxTensors::default(); num_e];
        let mut aux_ds = vec![Lsi4AuxTensors::default(); num_e];
        for e in 0..num_e {
            let (rg, sg) = build_int8_mixed_matrix(inter_d, hid_d, e * 7 + 3);
            let (ru, su) = build_int8_mixed_matrix(inter_d, hid_d, e * 11 + 5);
            let (rd, sd) = build_int8_mixed_matrix(hid_d, inter_d, e * 13 + 9);
            let eg = encode_int8_v3(&rg, TensorRole::LinearWeight2D, 1, inter_d as u32, hid_d as u32);
            let eu = encode_int8_v3(&ru, TensorRole::LinearWeight2D, 1, inter_d as u32, hid_d as u32);
            let ed = encode_int8_v3(&rd, TensorRole::LinearWeight2D, 1, hid_d as u32, inter_d as u32);
            dev_gs.push(hip.upload_bytes(&eg.payload).unwrap());
            dev_us.push(hip.upload_bytes(&eu.payload).unwrap());
            dev_ds.push(hip.upload_bytes(&ed.payload).unwrap());
            let dsg = hip.upload_bytes(&sg).unwrap();
            let dsu = hip.upload_bytes(&su).unwrap();
            let dsd = hip.upload_bytes(&sd).unwrap();
            aux_gs[e].weight_scale_ptr = dsg.as_raw_ptr() as *const c_void;
            aux_gs[e].scale_dtype = LSI4_DTYPE_F32;
            aux_gs[e].scale_kind = LSI4_SCALE_PER_ROW;
            aux_gs[e].scale_rows = inter_d as u32;
            aux_gs[e].scale_cols = 1;
            aux_gs[e].aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;
            aux_us[e] = aux_gs[e];
            aux_us[e].weight_scale_ptr = dsu.as_raw_ptr() as *const c_void;
            aux_ds[e] = aux_gs[e];
            aux_ds[e].weight_scale_ptr = dsd.as_raw_ptr() as *const c_void;
            aux_ds[e].scale_rows = hid_d as u32;
            sc_gs.push(dsg);
            sc_us.push(dsu);
            sc_ds.push(dsd);
            enc_gs.push(eg);
            enc_us.push(eu);
            enc_ds.push(ed);
        }
        let triplets_i8: Vec<Lsi4MoeExpertTriplet<'_>> = (0..num_e)
            .map(|e| Lsi4MoeExpertTriplet {
                gate: Lsi4MoeProjInput {
                    desc: &enc_gs[e].desc,
                    planes_ptr: dev_gs[e].as_raw_ptr() as *const c_void,
                    planes_len: enc_gs[e].payload.len(),
                    aux: Some(&aux_gs[e]),
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
                up: Lsi4MoeProjInput {
                    desc: &enc_us[e].desc,
                    planes_ptr: dev_us[e].as_raw_ptr() as *const c_void,
                    planes_len: enc_us[e].payload.len(),
                    aux: Some(&aux_us[e]),
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
                down: Lsi4MoeProjInput {
                    desc: &enc_ds[e].desc,
                    planes_ptr: dev_ds[e].as_raw_ptr() as *const c_void,
                    planes_len: enc_ds[e].payload.len(),
                    aux: Some(&aux_ds[e]),
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
            })
            .collect();
        let plan_i8_2d = rt.create_moe_experts_plan_per_expert(&triplets_i8).unwrap();
        let d_yv2 = hip.alloc_bytes(hid_d * 2).unwrap();
        let d_ym2 = hip.alloc_bytes(hid_d * 2).unwrap();
        hip.set_force_moe_int_wmma_for_test(false);
        hip.reset_telemetry();
        rt.exec_moe_experts_plan(
            &plan_i8_2d,
            d_x.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ews.as_raw_ptr() as *const c_void,
            d_yv2.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        assert_eq!(hip.telemetry_matrix_core_launches.load(Relaxed), 2);
        hip.set_force_moe_int_wmma_for_test(true);
        rt.exec_moe_experts_plan(
            &plan_i8_2d,
            d_x.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ews.as_raw_ptr() as *const c_void,
            d_ym2.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.set_force_moe_int_wmma_for_test(false);
        hip.device_synchronize().unwrap();
        hip.download_bytes_async(&mut bv, d_yv2.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.download_bytes_async(&mut bm, d_ym2.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.device_synchronize().unwrap();
        for h in 0..hid_d {
            let uv = u16::from_le_bytes(bv[h * 2..h * 2 + 2].try_into().unwrap());
            let um = u16::from_le_bytes(bm[h * 2..h * 2 + 2].try_into().unwrap());
            assert_eq!(uv, um, "0-ULP mismatch on 2D INT8 mixed subfmt {{1,2,5,7}} col {}", h);
        }

        keep_alive.push(Box::new((
            d_gu, d_dn, d_sc_gu, d_sc_dn, plan_i8_3d, dev_gs, dev_us, dev_ds, sc_gs, sc_us, sc_ds,
            plan_i8_2d,
        )));
    }

    // =========================================================================
    // 4) `GPTQ INT4` (`RAW` `k_major` `[K/8, M]` `qweight` + `128`-col `scales` + `qzeros`,
    //    exercising BOTH `is_raw_plan == true` `g_idx_per_g16` `FAM 0` AND canonical `subformat 14`):
    //    `2D` per-expert `SwiGLU` AND `3D` stacked `create_moe_grouped_plan`
    // =========================================================================
    for &use_raw_g16_perm in &[true, false] {
        let num_e = 4usize;
        let dim = 256usize;
        let group_size = 128usize;
        let n_groups = dim / group_size;

        let build_gptq_raw = |m_tot: usize, k: usize, seed: usize| -> (Vec<u32>, Vec<u32>, Vec<u8>, Vec<u32>, Vec<f64>) {
            let m8 = m_tot / 8;
            let mut qw = vec![0u32; (k / 8) * m_tot];
            let mut u4_grid = vec![0i32; m_tot * k];
            for r in 0..m_tot {
                for c in 0..k {
                    let q_s = (((r * 5 + c * 3 + seed) % 11) as i32) - 5;
                    let u4 = (q_s + 8) as u32;
                    u4_grid[r * k + c] = u4 as i32;
                    qw[(c / 8) * m_tot + r] |= (u4 & 0xF) << ((c & 7) * 4);
                }
            }
            let mut qz = vec![0u32; n_groups * m8];
            let mut zp_grid = vec![0i32; n_groups * m_tot];
            for g in 0..n_groups {
                for r in 0..m_tot {
                    let zp = 7 + ((g + r + seed) % 3) as i32; // asymmetric {7, 8, 9}; GPTQ stores zp - 1
                    zp_grid[g * m_tot + r] = zp;
                    qz[g * m8 + (r / 8)] |= (((zp - 1) as u32) & 0xF) << ((r & 7) * 4);
                }
            }
            let sc_choices = [1.0f32 / 256.0, 2.0f32 / 256.0, 3.0f32 / 256.0, 4.0f32 / 256.0];
            let mut sc_bytes =
                Vec::with_capacity(n_groups * m_tot * if use_raw_g16_perm { 4 } else { 2 });
            let mut sc_f64 = vec![0.0f64; n_groups * m_tot];
            for g in 0..n_groups {
                for r in 0..m_tot {
                    let sv = sc_choices[(g * 3 + r + seed) & 3];
                    if use_raw_g16_perm {
                        sc_bytes.extend_from_slice(&sv.to_le_bytes());
                        sc_f64[g * m_tot + r] = sv as f64;
                    } else {
                        let bits = f32_to_bf16_bits(sv);
                        sc_bytes.extend_from_slice(&bits.to_le_bytes());
                        sc_f64[g * m_tot + r] = f32::from_bits((bits as u32) << 16) as f64;
                    }
                }
            }
            let g_idx: Vec<u32> = (0..k)
                .map(|c| {
                    if use_raw_g16_perm {
                        (((c / 16) + 1) % n_groups) as u32
                    } else {
                        (c / group_size) as u32
                    }
                })
                .collect();
            let mut w_f64 = vec![0.0f64; m_tot * k];
            for r in 0..m_tot {
                for c in 0..k {
                    let g = g_idx[c] as usize;
                    w_f64[r * k + c] =
                        ((u4_grid[r * k + c] - zp_grid[g * m_tot + r]) as f64) * sc_f64[g * m_tot + r];
                }
            }
            (qw, qz, sc_bytes, g_idx, w_f64)
        };
        let gptq_sc_dt = if use_raw_g16_perm {
            LSI4_DTYPE_F32
        } else {
            LSI4_DTYPE_BF16
        };

        let make_gptq_desc = |role: TensorRole, num_exp: u32, m_per_e: u32, k: u32, byte_len: usize| -> RtDesc {
            let mut d = RtDesc::default();
            d.magic_ver = LSI4_DESC_MAGIC_V3;
            d.role = role as u8;
            d.native_dtype = LSI4_DTYPE_I32;
            d.accuracy_mode = 1;
            d.flags = DESC_FLAG_IS_PASSTHROUGH | DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_QZEROS;
            d.m_rows = m_per_e;
            d.k_cols = k;
            d.num_experts = num_exp;
            d.planes_byte_len = byte_len as u64;
            d.tensor_scale_secondary = 1.0;
            d.post_scale_f32 = 1.0;
            d.input_scale_f32 = 1.0;
            d
        };

        // 4a) `2D` per-expert `SwiGLU` (`create_moe_experts_plan_per_expert`).
        let mut descs_g = Vec::with_capacity(num_e);
        let mut descs_u = Vec::with_capacity(num_e);
        let mut descs_d = Vec::with_capacity(num_e);
        let mut qw_gs = Vec::with_capacity(num_e);
        let mut qw_us = Vec::with_capacity(num_e);
        let mut qw_ds = Vec::with_capacity(num_e);
        let mut aux_gs = vec![Lsi4AuxTensors::default(); num_e];
        let mut aux_us = vec![Lsi4AuxTensors::default(); num_e];
        let mut aux_ds = vec![Lsi4AuxTensors::default(); num_e];
        let mut aux_bufs = Vec::new();
        let mut wg_f64 = Vec::with_capacity(num_e * dim * dim);
        let mut wu_f64 = Vec::with_capacity(num_e * dim * dim);
        let mut wd_f64 = Vec::with_capacity(num_e * dim * dim);

        for e in 0..num_e {
            let (qwg, qzg, scg, gig, wgf) = build_gptq_raw(dim, dim, e * 11 + 1);
            let (qwu, qzu, scu, giu, wuf) = build_gptq_raw(dim, dim, e * 17 + 3);
            let (qwd, qzd, scd, gid, wdf) = build_gptq_raw(dim, dim, e * 23 + 7);
            wg_f64.extend_from_slice(&wgf);
            wu_f64.extend_from_slice(&wuf);
            wd_f64.extend_from_slice(&wdf);
            let blen = qwg.len() * 4;
            descs_g.push(make_gptq_desc(TensorRole::LinearWeight2D, 1, dim as u32, dim as u32, blen));
            descs_u.push(make_gptq_desc(TensorRole::LinearWeight2D, 1, dim as u32, dim as u32, blen));
            descs_d.push(make_gptq_desc(TensorRole::LinearWeight2D, 1, dim as u32, dim as u32, blen));

            qw_gs.push(hip.upload_bytes(bytemuck::cast_slice(&qwg)).unwrap());
            qw_us.push(hip.upload_bytes(bytemuck::cast_slice(&qwu)).unwrap());
            qw_ds.push(hip.upload_bytes(bytemuck::cast_slice(&qwd)).unwrap());

            for (dst_aux, qz, sc, gi) in [
                (&mut aux_gs[e], qzg, scg, gig),
                (&mut aux_us[e], qzu, scu, giu),
                (&mut aux_ds[e], qzd, scd, gid),
            ] {
                let d_sc = hip.upload_bytes(&sc).unwrap();
                let d_qz = hip.upload_bytes(bytemuck::cast_slice(&qz)).unwrap();
                let d_gi = hip.upload_bytes(bytemuck::cast_slice(&gi)).unwrap();
                dst_aux.weight_scale_ptr = d_sc.as_raw_ptr() as *const c_void;
                dst_aux.scale_dtype = gptq_sc_dt;
                dst_aux.scale_kind = LSI4_SCALE_GROUP_WISE;
                dst_aux.scale_rows = n_groups as u32;
                dst_aux.scale_cols = dim as u32;
                dst_aux.group_size = group_size as u32;
                dst_aux.qzeros_ptr = d_qz.as_raw_ptr() as *const c_void;
                dst_aux.zero_dtype = LSI4_DTYPE_I32;
                dst_aux.g_idx_ptr = d_gi.as_raw_ptr() as *const c_void;
                dst_aux.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;
                aux_bufs.push((d_sc, d_qz, d_gi));
            }
        }

        let triplets_gptq: Vec<Lsi4MoeExpertTriplet<'_>> = (0..num_e)
            .map(|e| Lsi4MoeExpertTriplet {
                gate: Lsi4MoeProjInput {
                    desc: &descs_g[e],
                    planes_ptr: qw_gs[e].as_raw_ptr() as *const c_void,
                    planes_len: descs_g[e].planes_byte_len as usize,
                    aux: Some(&aux_gs[e]),
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
                up: Lsi4MoeProjInput {
                    desc: &descs_u[e],
                    planes_ptr: qw_us[e].as_raw_ptr() as *const c_void,
                    planes_len: descs_u[e].planes_byte_len as usize,
                    aux: Some(&aux_us[e]),
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
                down: Lsi4MoeProjInput {
                    desc: &descs_d[e],
                    planes_ptr: qw_ds[e].as_raw_ptr() as *const c_void,
                    planes_len: descs_d[e].planes_byte_len as usize,
                    aux: Some(&aux_ds[e]),
                    mem_flags: LSI4_MEM_HIP_DATA_HOST_DESC,
                },
            })
            .collect();
        let plan_gptq_2d = rt.create_moe_experts_plan_per_expert(&triplets_gptq).unwrap();
        let (x_bf16, x_f64) = make_bf16_vec(dim, 31);
        let eids_g: [i32; 2] = [1, 2];
        let ews_g: [f32; 2] = [0.375, 0.625];
        let d_x = hip.upload_bytes(&x_bf16).unwrap();
        let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids_g)).unwrap();
        let d_ews = hip.upload_bytes(bytemuck::cast_slice(&ews_g)).unwrap();
        let d_yv = hip.alloc_bytes(dim * 2).unwrap();
        let d_ym = hip.alloc_bytes(dim * 2).unwrap();

        hip.set_force_moe_int_wmma_for_test(false);
        hip.reset_telemetry();
        rt.exec_moe_experts_plan(
            &plan_gptq_2d,
            d_x.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ews.as_raw_ptr() as *const c_void,
            d_yv.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        assert_eq!(hip.telemetry_matrix_core_launches.load(Relaxed), 2);
        assert_eq!(hip.telemetry_scratch_unpack_launches.load(Relaxed), 0);
        assert_eq!(hip.telemetry_stream_sync_calls.load(Relaxed), 0);
        assert_eq!(hip.d2h_transfer_bytes(), 0);

        hip.set_force_moe_int_wmma_for_test(true);
        rt.exec_moe_experts_plan(
            &plan_gptq_2d,
            d_x.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ews.as_raw_ptr() as *const c_void,
            d_ym.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.set_force_moe_int_wmma_for_test(false);
        hip.device_synchronize().unwrap();

        let mut bv = vec![0u8; dim * 2];
        let mut bm = vec![0u8; dim * 2];
        hip.download_bytes_async(&mut bv, d_yv.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.download_bytes_async(&mut bm, d_ym.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.device_synchronize().unwrap();
        let eval_swiglu_2d_ref = |x_tok: &[f64], eids: &[i32], ews: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f64; dim];
            for (slot, &eid_i32) in eids.iter().enumerate() {
                let eid = eid_i32 as usize;
                let ew = ews[slot] as f64;
                let base = eid * dim * dim;
                let mut inter = vec![0.0f32; dim];
                for m in 0..dim {
                    let mut gs = 0.0f64;
                    let mut us = 0.0f64;
                    for c in 0..dim {
                        let xv = x_tok[c];
                        gs += wg_f64[base + m * dim + c] * xv;
                        us += wu_f64[base + m * dim + c] * xv;
                    }
                    let gf = gs as f32;
                    let uf = us as f32;
                    inter[m] = (gf / (1.0f32 + (-gf).exp())) * uf;
                }
                for h in 0..dim {
                    let mut ds = 0.0f64;
                    for m in 0..dim {
                        ds += wd_f64[base + h * dim + m] * (inter[m] as f64);
                    }
                    out[h] += ew * ds;
                }
            }
            out.into_iter().map(|v| v as f32).collect()
        };

        let ref_n1 = eval_swiglu_2d_ref(&x_f64, &eids_g, &ews_g);
        let mut max_abs_n1 = 0.0f32;
        for h in 0..dim {
            let uv = u16::from_le_bytes(bv[h * 2..h * 2 + 2].try_into().unwrap());
            let um = u16::from_le_bytes(bm[h * 2..h * 2 + 2].try_into().unwrap());
            assert_eq!(
                uv, um,
                "0-ULP mismatch on 2D GPTQ (raw_g16={}) col {}: {:#06x} vs {:#06x}",
                use_raw_g16_perm, h, uv, um
            );
            let fv = f32::from_bits((uv as u32) << 16);
            max_abs_n1 = max_abs_n1.max(fv.abs());
            assert!(
                (fv - ref_n1[h]).abs() <= 0.03 * ref_n1[h].abs().max(0.05),
                "BF16 ref mismatch on 2D GPTQ N=1 (raw_g16={}) col {}: got={} exp={}",
                use_raw_g16_perm,
                h,
                fv,
                ref_n1[h]
            );
        }
        assert!(
            max_abs_n1 > 1e-4,
            "2D GPTQ N=1 output collapsed to zero (raw_g16={})",
            use_raw_g16_perm
        );

        // Regression check for `n_tokens = 4` (`WMMA` path) on `2D` per-expert `GPTQ` (`TensorRole::LinearWeight2D`).
        let n_tok4 = 4usize;
        let mut x4_bf16 = Vec::with_capacity(n_tok4 * dim * 2);
        let mut x4_f64_list = Vec::with_capacity(n_tok4);
        for t in 0..n_tok4 {
            let (xt_b, xt_f) = make_bf16_vec(dim, 31 + t * 7);
            x4_bf16.extend_from_slice(&xt_b);
            x4_f64_list.push(xt_f);
        }
        let eids4: [i32; 8] = [0, 1, 1, 2, 2, 3, 3, 0];
        let ews4: [f32; 8] = [0.375, 0.625, 0.25, 0.75, 0.5, 0.5, 0.625, 0.375];
        let d_x4 = hip.upload_bytes(&x4_bf16).unwrap();
        let d_eids4 = hip.upload_bytes(bytemuck::cast_slice(&eids4)).unwrap();
        let d_ews4 = hip.upload_bytes(bytemuck::cast_slice(&ews4)).unwrap();
        let d_y4_v = hip.alloc_bytes(n_tok4 * dim * 2).unwrap();
        let d_y4_m = hip.alloc_bytes(n_tok4 * dim * 2).unwrap();

        hip.set_force_moe_int_wmma_for_test(false);
        hip.reset_telemetry();
        rt.exec_moe_experts_plan(
            &plan_gptq_2d,
            d_x4.as_raw_ptr() as *const c_void,
            d_eids4.as_raw_ptr() as *const c_void,
            d_ews4.as_raw_ptr() as *const c_void,
            d_y4_v.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n_tok4 as u32,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        assert_eq!(hip.telemetry_scratch_unpack_launches.load(Relaxed), 0);
        assert_eq!(hip.telemetry_stream_sync_calls.load(Relaxed), 0);
        assert_eq!(hip.d2h_transfer_bytes(), 0);

        hip.set_force_moe_int_wmma_for_test(true);
        rt.exec_moe_experts_plan(
            &plan_gptq_2d,
            d_x4.as_raw_ptr() as *const c_void,
            d_eids4.as_raw_ptr() as *const c_void,
            d_ews4.as_raw_ptr() as *const c_void,
            d_y4_m.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n_tok4 as u32,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.set_force_moe_int_wmma_for_test(false);
        hip.device_synchronize().unwrap();

        let mut b4v = vec![0u8; n_tok4 * dim * 2];
        let mut b4m = vec![0u8; n_tok4 * dim * 2];
        hip.download_bytes_async(&mut b4v, d_y4_v.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.download_bytes_async(&mut b4m, d_y4_m.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.device_synchronize().unwrap();
        for t in 0..n_tok4 {
            let ref4 = eval_swiglu_2d_ref(&x4_f64_list[t], &eids4[t * 2..t * 2 + 2], &ews4[t * 2..t * 2 + 2]);
            let mut max_abs_t = 0.0f32;
            for h in 0..dim {
                let off = (t * dim + h) * 2;
                let uv = u16::from_le_bytes(b4v[off..off + 2].try_into().unwrap());
                let um = u16::from_le_bytes(b4m[off..off + 2].try_into().unwrap());
                assert_eq!(
                    uv, um,
                    "0-ULP mismatch on 2D GPTQ N=4 (raw_g16={}) tok={} col={}: {:#06x} vs {:#06x}",
                    use_raw_g16_perm, t, h, uv, um
                );
                let fv = f32::from_bits((uv as u32) << 16);
                max_abs_t = max_abs_t.max(fv.abs());
                assert!(
                    (fv - ref4[h]).abs() <= 0.03 * ref4[h].abs().max(0.05),
                    "BF16 ref mismatch on 2D GPTQ N=4 (raw_g16={}) tok={} col={}: got={} exp={}",
                    use_raw_g16_perm,
                    t,
                    h,
                    fv,
                    ref4[h]
                );
            }
            assert!(
                max_abs_t > 1e-4,
                "2D GPTQ N=4 tok={} output collapsed to zero (raw_g16={})",
                t,
                use_raw_g16_perm
            );
        }

        // 4b) `3D` stacked `create_moe_grouped_plan` `[E = 4, M = 256, K = 256]` (`RAW` `U4_PACKED`
        //     + `GROUP_ROWMAJ` `[E * M, n_groups]` scales + `U8` `qzeros` + `g_idx`).
        let m_tot3 = num_e * dim;
        let mut packed_u4_3 = vec![0u8; m_tot3 * (dim / 2)];
        let mut qz_u8_3 = vec![0u8; m_tot3 * n_groups];
        let mut sc3 = Vec::with_capacity(m_tot3 * n_groups * if use_raw_g16_perm { 4 } else { 2 });
        let mut sc3_f64 = vec![0.0f64; m_tot3 * n_groups];
        let sc_choices3 = [1.0f32 / 256.0, 2.0f32 / 256.0, 3.0f32 / 256.0, 4.0f32 / 256.0];
        for r in 0..m_tot3 {
            for g in 0..n_groups {
                qz_u8_3[r * n_groups + g] = (7 + ((r + g * 3 + 61) % 3)) as u8;
                let sv = sc_choices3[(r + g * 5 + 61) & 3];
                if use_raw_g16_perm {
                    sc3.extend_from_slice(&sv.to_le_bytes());
                    sc3_f64[r * n_groups + g] = sv as f64;
                } else {
                    let bits = f32_to_bf16_bits(sv);
                    sc3.extend_from_slice(&bits.to_le_bytes());
                    sc3_f64[r * n_groups + g] = f32::from_bits((bits as u32) << 16) as f64;
                }
            }
            for c in (0..dim).step_by(2) {
                let u0 = ((((r * 5 + c * 3 + 61) % 11) as i32 - 5) + 8) as u8;
                let u1 = ((((r * 5 + (c + 1) * 3 + 61) % 11) as i32 - 5) + 8) as u8;
                packed_u4_3[r * (dim / 2) + (c / 2)] = (u0 & 0xF) | ((u1 & 0xF) << 4);
            }
        }
        let gi3: Vec<u32> = (0..dim)
            .map(|c| {
                if use_raw_g16_perm {
                    (((c / 16) + 1) % n_groups) as u32
                } else {
                    (c / group_size) as u32
                }
            })
            .collect();
        let mut w3_f64 = vec![0.0f64; m_tot3 * dim];
        for r in 0..m_tot3 {
            for c in 0..dim {
                let b = packed_u4_3[r * (dim / 2) + (c / 2)];
                let u4 = if (c & 1) == 0 { b & 0xF } else { b >> 4 } as i32;
                let g = gi3[c] as usize;
                let zp = qz_u8_3[r * n_groups + g] as i32;
                w3_f64[r * dim + c] = ((u4 - zp) as f64) * sc3_f64[r * n_groups + g];
            }
        }
        let mut desc3 = make_gptq_desc(
            TensorRole::MoeExpert3D,
            num_e as u32,
            dim as u32,
            dim as u32,
            packed_u4_3.len(),
        );
        desc3.native_dtype = LSI4_DTYPE_U4_PACKED;
        let d_qw3 = hip.upload_bytes(&packed_u4_3).unwrap();
        let d_sc3 = hip.upload_bytes(&sc3).unwrap();
        let d_qz3 = hip.upload_bytes(&qz_u8_3).unwrap();
        let d_gi3 = hip.upload_bytes(bytemuck::cast_slice(&gi3)).unwrap();
        let mut aux3 = Lsi4AuxTensors::default();
        aux3.weight_scale_ptr = d_sc3.as_raw_ptr() as *const c_void;
        aux3.scale_dtype = gptq_sc_dt;
        aux3.scale_kind = LSI4_SCALE_GROUP_WISE;
        aux3.scale_rows = m_tot3 as u32;
        aux3.scale_cols = n_groups as u32;
        aux3.group_size = group_size as u32;
        aux3.qzeros_ptr = d_qz3.as_raw_ptr() as *const c_void;
        aux3.zero_dtype = LSI4_DTYPE_U8;
        aux3.g_idx_ptr = d_gi3.as_raw_ptr() as *const c_void;
        aux3.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;
        let gplan3 = rt
            .create_moe_grouped_plan(
                &desc3,
                d_qw3.as_raw_ptr() as *const c_void,
                packed_u4_3.len(),
                Some(&aux3),
                LSI4_MEM_HIP_DATA_HOST_DESC,
            )
            .unwrap();
        let ref3 = eval_grouped_ref_f32(&x_f64, &w3_f64, &eids_g, &ews_g, dim, dim);
        let dy3_v = hip.alloc_bytes(dim * 2).unwrap();
        let dy3_m = hip.alloc_bytes(dim * 2).unwrap();

        hip.set_force_moe_int_wmma_for_test(false);
        hip.reset_telemetry();
        rt.exec_moe_grouped_plan(
            &gplan3,
            d_x.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ews.as_raw_ptr() as *const c_void,
            dy3_v.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        assert_eq!(hip.telemetry_matrix_core_launches.load(Relaxed), 1);
        hip.set_force_moe_int_wmma_for_test(true);
        rt.exec_moe_grouped_plan(
            &gplan3,
            d_x.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ews.as_raw_ptr() as *const c_void,
            dy3_m.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            2,
            LSI4_MEM_ALL_HIP_DEVICE,
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.set_force_moe_int_wmma_for_test(false);
        hip.device_synchronize().unwrap();
        let mut b3v = vec![0u8; dim * 2];
        let mut b3m = vec![0u8; dim * 2];
        hip.download_bytes_async(&mut b3v, dy3_v.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.download_bytes_async(&mut b3m, dy3_m.as_raw_ptr() as *const c_void, std::ptr::null_mut()).unwrap();
        hip.device_synchronize().unwrap();
        for r in 0..dim {
            let uv = u16::from_le_bytes(b3v[r * 2..r * 2 + 2].try_into().unwrap());
            let um = u16::from_le_bytes(b3m[r * 2..r * 2 + 2].try_into().unwrap());
            assert_eq!(
                uv, um,
                "0-ULP mismatch on 3D GPTQ grouped (raw_g16={}) row {}: {:#06x} vs {:#06x}",
                use_raw_g16_perm,
                r,
                uv,
                um
            );
            let fv = f32::from_bits((uv as u32) << 16);
            assert!(
                (fv - ref3[r]).abs() <= 0.02 * ref3[r].abs().max(1.0),
                "BF16 ref mismatch on 3D GPTQ grouped (raw_g16={}) row {}: got={} exp={}",
                use_raw_g16_perm,
                r,
                fv,
                ref3[r]
            );
        }

        keep_alive.push(Box::new((
            qw_gs, qw_us, qw_ds, aux_bufs, plan_gptq_2d, d_qw3, d_sc3, d_qz3, d_gi3, gplan3,
        )));
    }
}
