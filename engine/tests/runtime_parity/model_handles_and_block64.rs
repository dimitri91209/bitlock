// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! `Lsi4ModelHandle` C Application Binary Interface (`C-ABI`) container tests across `.safetensors`
//! and `.lsi4` (versions 0.2 and 0.3), 4-bit group-quantized (`GPTQ`) and 4-bit micro-scaled float
//! (`NVFP4`) `model.lsi4.index.json` companion bindings, address-reuse (`ABA`) GPU cache safety,
//! and 64-element compact integer delta block execution.
//!
//! Used by: `crate::runtime_parity` (`cargo test --test runtime_kernel_parity`).
//! Calls: `crate::common::{EphemeralTestDir, GPU_TEST_MUTEX, decode_bytes_to_f64_vec,
//! encode_f32_to_bytes, f32_to_e4m3fn_signed_byte_rne, f32_to_e5m2_signed_byte_rne, gpu_is_idle,
//! pack_4bit, write_safetensors_borrowed}`, `lsi4::cpu_matmul`, `lsi4::runtime_exec`,
//! `lsi4::stream`, and `lsi4::codec`.

use crate::common::{
    decode_bytes_to_f64_vec, encode_f32_to_bytes, f32_to_e4m3fn_signed_byte_rne,
    f32_to_e5m2_signed_byte_rne, gpu_is_idle, pack_4bit, write_safetensors_borrowed,
    EphemeralTestDir, GPU_TEST_MUTEX,
};
use lsi4::cpu_matmul::{check_bh_new_7, cpu_fp64_reference_any_dtype_gemm, decode_float_elem_f32};
use lsi4::runtime_exec::{
    lsi4_dequant_tensor, lsi4_embed_gather, lsi4_last_error, lsi4_linear_exec_bf16,
    lsi4_linear_exec_f16, lsi4_linear_exec_f32, lsi4_lm_head_funnel, lsi4_model_close,
    lsi4_model_open, lsi4_tensor_lookup, Lsi4AuxTensors, Lsi4ModelHandle, Lsi4Runtime,
    Lsi4RuntimeOpts, LSI4_BACKEND_CPU, LSI4_BACKEND_HIP, LSI4_BACKEND_VULKAN, LSI4_DTYPE_BF16,
    LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F64, LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_F8_E5M2,
    LSI4_DTYPE_I32, LSI4_DTYPE_I64, LSI4_DTYPE_I8, LSI4_DTYPE_NVFP4, LSI4_DTYPE_U8,
    LSI4_MEM_ALL_HOST, LSI4_SCALE_PER_ROW,
};
use lsi4::stream::{
    quantize_safetensors_streaming, quantize_safetensors_streaming_v3, Lsi4V3StreamOpts,
};
use lsi4::codec::{
    encode_bitlock_v3, parse_v3_payload_directory, AccuracyMode, DtypeCode, BitLockV3EncodeSpec,
    TensorRole, TensorRuntimeDesc, DESC_FLAG_IS_PASSTHROUGH, ENC_COMPACT_DELTA_INT8,
    ENC_MULTI_SLICE_INT4, ENC_SWIZZLED_INT8,
};
use std::ffi::{c_void, CStr, CString};
use std::fs;

/// Verify `lsi4_model_open`, `lsi4_tensor_lookup`, `lsi4_linear_exec_bf16`, and `lsi4_dequant_tensor`
/// across both v0.3 (`LSI4v3`) and v0.2 (`LSI4v2`) `.lsi4` streaming containers with companion
/// per-row `weight_scale` and `bias` tensors.
///
/// Exactness: Both container versions bind companion `weight_scale` and `bias` automatically on
/// lookup and match the 64-bit floating-point (`f64`) reference.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `write_safetensors_borrowed`, `quantize_safetensors_streaming_v3`,
/// `quantize_safetensors_streaming`, `lsi4_model_open`, `lsi4_tensor_lookup`,
/// `lsi4_linear_exec_bf16`, `lsi4_dequant_tensor`, `lsi4_model_close`.
#[test]
fn test_lsi4_container_model_open_v3_and_v2_c_abi() {
    let tmp = EphemeralTestDir::new("lsi4_model_open");
    let st_path = tmp.join("src.safetensors");
    let lsi4_v3_path = tmp.join("model_v3.lsi4");
    let lsi4_v2_path = tmp.join("model_v2.lsi4");

    let m = 16usize;
    let n = 2usize;
    let k = 64usize;
    let w_vals: Vec<f32> = (0..(m * k))
        .map(|i| (((i * 7 + 3) % 15) as f32 - 7.0) * 0.25)
        .collect();
    let w_bf16 = encode_f32_to_bytes(&w_vals, LSI4_DTYPE_BF16);
    let row_scales: Vec<f32> = (0..m).map(|r| 0.5 + 0.1 * ((r % 4) as f32)).collect();
    let sc_bytes = encode_f32_to_bytes(&row_scales, LSI4_DTYPE_F32);
    let bias_vals: Vec<f32> = (0..m).map(|r| (r as f32 - 4.0) * 0.25).collect();
    let bias_bytes = encode_f32_to_bytes(&bias_vals, LSI4_DTYPE_F32);

    write_safetensors_borrowed(
        &st_path,
        None,
        &[
            ("proj.weight", "BF16", vec![m, k], &w_bf16),
            ("proj.weight_scale", "F32", vec![m, 1], &sc_bytes),
            ("proj.bias", "F32", vec![m], &bias_bytes),
        ],
    );

    quantize_safetensors_streaming_v3(
        st_path.to_str().unwrap(),
        lsi4_v3_path.to_str().unwrap(),
        &Lsi4V3StreamOpts::default(),
    )
    .unwrap();
    quantize_safetensors_streaming(
        st_path.to_str().unwrap(),
        lsi4_v2_path.to_str().unwrap(),
        false,
        512,
        None,
    )
    .unwrap();

    let x_vals: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.17).sin() * 1.5).collect();
    let x_bf16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);
    let ref_f64 = cpu_fp64_reference_any_dtype_gemm(
        &w_bf16,
        Some(&sc_bytes),
        None,
        None,
        Some(&bias_bytes),
        &x_bf16,
        1.0,
        1.0,
        m,
        n,
        k,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_F32,
        0,
        LSI4_DTYPE_F32,
        LSI4_SCALE_PER_ROW as u32,
        k,
        1,
        false,
        false,
    );

    for (tag, lpath) in [("v3", &lsi4_v3_path), ("v2", &lsi4_v2_path)] {
        unsafe {
            let c_path = CString::new(lpath.to_str().unwrap()).unwrap();
            let mut model = std::ptr::null_mut();
            let rc = lsi4_model_open(c_path.as_ptr(), std::ptr::null(), &mut model);
            assert_eq!(
                rc,
                0,
                "lsi4_model_open failed for {}: {:?}",
                tag,
                CStr::from_ptr(lsi4_last_error())
            );

            let c_tname = CString::new("proj.weight").unwrap();
            let mut th = std::ptr::null_mut();
            let mut out_desc = TensorRuntimeDesc::default();
            assert_eq!(
                lsi4_tensor_lookup(model, c_tname.as_ptr(), &mut th, &mut out_desc),
                0
            );
            assert_eq!(out_desc.m_rows, m as u32);
            assert_eq!(out_desc.k_cols, k as u32);

            let mut y_bf16 = vec![0u8; n * m * 2];
            assert_eq!(
                lsi4_linear_exec_bf16(
                    model,
                    th,
                    x_bf16.as_ptr() as *const c_void,
                    y_bf16.as_mut_ptr() as *mut c_void,
                    n as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut()
                ),
                0,
                "lsi4_linear_exec_bf16 failed for {}: {:?}",
                tag,
                CStr::from_ptr(lsi4_last_error())
            );
            let y_f64 = decode_bytes_to_f64_vec(&y_bf16, m * n, LSI4_DTYPE_BF16);
            let bh = check_bh_new_7(&y_f64, &ref_f64, LSI4_DTYPE_BF16, 1.5);
            assert!(bh.passed, ".lsi4 {} linear parity failed: {:?}", tag, bh);

            let mut deq_f32 = vec![0.0f32; m * k];
            assert_eq!(
                lsi4_dequant_tensor(
                    model,
                    th,
                    deq_f32.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut()
                ),
                0
            );
            for r in 0..m {
                for c in 0..k {
                    let exp =
                        decode_float_elem_f32(&w_bf16, r * k + c, LSI4_DTYPE_BF16) * row_scales[r];
                    assert!(
                        (deq_f32[r * k + c] - exp).abs() < 1e-5,
                        ".lsi4 {} dequant ({},{}) mismatch",
                        tag,
                        r,
                        c
                    );
                }
            }
            lsi4_model_close(model);
        }
    }
}

/// Verify `lsi4_model_open` across both single `.safetensors` and single `.lsi4` files with
/// `model.lsi4.index.json` `companion_bindings` for `GPTQ` `[K/8, M]` (`qweight` + `scales` +
/// `qzeros` + `bias`), square `GPTQ`, sparse V3-compressed `GPTQ`, raw `NVFP4`, and V3 `NVFP4`
/// with mirrored `tensor_scale_secondary` + `weight_scale_2` non-squaring.
///
/// Exactness: `GptqK8NI32` unpacks 8 4-bit nibbles per `I32` word along `K`, `U4_PACKED` scales
/// element counts by `2 * raw_byte_len`, and `weight_scale_2` is applied exactly once.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `write_safetensors_borrowed`, `quantize_safetensors_streaming_v3`, `lsi4_model_open`,
/// `lsi4_tensor_lookup`, `lsi4_linear_exec_bf16`, `lsi4_dequant_tensor`, `lsi4_model_close`.
#[test]
fn test_model_open_gptq_nvfp4_passthrough_and_lsi4_index_bindings() {
    let tmp = EphemeralTestDir::new("gptq_nvfp4_model_open");
    let st_path = tmp.join("model.safetensors");
    let lsi4_path = tmp.join("model.lsi4");
    let idx_path = tmp.join("model.lsi4.index.json");

    let m = 16usize;
    let k = 64usize;
    let gs = 32usize;
    let n_groups = k / gs;
    let mut qw_words = vec![0i32; (k / 8) * m];
    for kb in 0..(k / 8) {
        for col in 0..m {
            let mut w = 0u32;
            for sub in 0..8 {
                let nib = (((kb * 8 + sub) * 5 + col * 3 + 1) % 16) as u32;
                w |= nib << (sub * 4);
            }
            qw_words[kb * m + col] = w as i32;
        }
    }
    let qw_bytes: Vec<u8> = bytemuck::cast_slice(&qw_words).to_vec();

    let sc_vals: Vec<f32> = (0..(n_groups * m))
        .map(|i| 0.25 + 0.05 * ((i % 7) as f32))
        .collect();
    let sc_f16 = encode_f32_to_bytes(&sc_vals, LSI4_DTYPE_F16);

    let mut qz_words = vec![0i32; n_groups * (m / 8)];
    for g in 0..n_groups {
        for mb in 0..(m / 8) {
            let mut w = 0u32;
            for sub in 0..8 {
                let zp_minus_1 = ((g * 3 + sub) % 10) as u32;
                w |= zp_minus_1 << (sub * 4);
            }
            qz_words[g * (m / 8) + mb] = w as i32;
        }
    }
    let qz_bytes: Vec<u8> = bytemuck::cast_slice(&qz_words).to_vec();

    let bias_vals: Vec<f32> = (0..m).map(|r| (r as f32 - 5.0) * 0.125).collect();
    let bias_f16 = encode_f32_to_bytes(&bias_vals, LSI4_DTYPE_F16);

    // 2. Square GPTQ K-major tensor (`K/g == M == 16`, K=32, gs=2 -> sr == sc == m!)
    let sq_m = 16usize;
    let sq_k = 32usize;
    let sq_qw = vec![0x1234_5678u32 as i32; (sq_k / 8) * sq_m];
    let sq_qw_bytes: Vec<u8> = bytemuck::cast_slice(&sq_qw).to_vec();
    let sq_sc = encode_f32_to_bytes(&vec![0.5f32; sq_m * sq_m], LSI4_DTYPE_F16);
    let sq_qz = bytemuck::cast_slice(&vec![0x7777_7777i32; sq_m * (sq_m / 8)]).to_vec();

    // 2b. Sparse V3-compressible GPTQ K-major tensor `[K/8, M] I32`
    let mut sp_qw = vec![0i32; (k / 8) * m];
    for kb in 0..2 {
        for col in (0..m).step_by(4) {
            sp_qw[kb * m + col] = 0x0003_0005;
        }
    }
    let sp_qw_bytes: Vec<u8> = bytemuck::cast_slice(&sp_qw).to_vec();

    // 3. Raw NVFP4 [16, 32] U8 (`M=16, K=64`) + `weight_scale [16, 4]` F8_E4M3 + `weight_scale_2 [1]` F32
    let nv_nibs: Vec<u8> = (0..(m * k)).map(|i| ((i * 5 + 2) % 16) as u8).collect();
    let nv_u8 = pack_4bit(&nv_nibs);
    let nv_sc: Vec<u8> = (0..(m * (k / 16)))
        .map(|i| f32_to_e4m3fn_signed_byte_rne(0.5 + 0.25 * ((i % 4) as f32)))
        .collect();
    let nv_ws2: f32 = 0.625;
    let nv_ws2_bytes = nv_ws2.to_le_bytes().to_vec();

    // 4. V3 `.lsi4_desc` + `.lsi4_planes` with mirrored `tensor_scale_secondary` AND `weight_scale_2` companion
    let mut nv_spec = BitLockV3EncodeSpec {
        role: TensorRole::LinearWeight2D,
        native_dtype: DtypeCode::Nvfp4,
        m_rows: m as u32,
        k_cols: k as u32,
        num_experts: 1,
        accuracy_mode: AccuracyMode::StrictBitwise,
        ..Default::default()
    };
    nv_spec.tensor_scale_secondary = nv_ws2;
    let nv_enc = encode_bitlock_v3(&nv_spec, &nv_u8).unwrap();
    let nv_desc_bytes = bytemuck::bytes_of(&nv_enc.desc).to_vec();

    write_safetensors_borrowed(
        &st_path,
        None,
        &[
            ("gptq.qweight", "I32", vec![k / 8, m], &qw_bytes),
            ("gptq.scales", "F16", vec![n_groups, m], &sc_f16),
            ("gptq.qzeros", "I32", vec![n_groups, m / 8], &qz_bytes),
            ("gptq.bias", "F16", vec![m], &bias_f16),
            ("sp_gptq.qweight", "I32", vec![k / 8, m], &sp_qw_bytes),
            ("sp_gptq.scales", "F16", vec![n_groups, m], &sc_f16),
            ("sp_gptq.qzeros", "I32", vec![n_groups, m / 8], &qz_bytes),
            ("sq_gptq.qweight", "I32", vec![sq_k / 8, sq_m], &sq_qw_bytes),
            ("sq_gptq.scales", "F16", vec![sq_m, sq_m], &sq_sc),
            ("sq_gptq.qzeros", "I32", vec![sq_m, sq_m / 8], &sq_qz),
            ("nvfp4.weight", "U8", vec![m, k / 2], &nv_u8),
            ("nvfp4.weight_scale", "F8_E4M3", vec![m, k / 16], &nv_sc),
            ("nvfp4.weight_scale_2", "F32", vec![1], &nv_ws2_bytes),
            ("nvfp4_v3.weight.lsi4_desc", "U8", vec![64], &nv_desc_bytes),
            (
                "nvfp4_v3.weight.lsi4_planes",
                "U8",
                vec![nv_enc.payload.len()],
                &nv_enc.payload,
            ),
        ],
    );

    let idx_json = r#"{
  "companion_bindings": {
    "gptq": {
      "weight_scale": "gptq.scales",
      "qzeros": "gptq.qzeros",
      "bias": "gptq.bias",
      "group_size": 0,
      "pack_layout": "GptqK8NI32"
    },
    "nvfp4_v3.weight": {
      "weight_scale": "nvfp4.weight_scale",
      "weight_scale_2": "nvfp4.weight_scale_2"
    }
  }
}"#;
    fs::write(&idx_path, idx_json).unwrap();

    quantize_safetensors_streaming_v3(
        st_path.to_str().unwrap(),
        lsi4_path.to_str().unwrap(),
        &Lsi4V3StreamOpts::default(),
    )
    .unwrap();

    let n = 2usize;
    let x_vals: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.13).sin() * 1.4).collect();
    let x_bf16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);
    let x_sq_vals: Vec<f32> = (0..(n * sq_k)).map(|i| ((i as f32) * 0.17).cos()).collect();
    let x_sq_bf16 = encode_f32_to_bytes(&x_sq_vals, LSI4_DTYPE_BF16);

    let ref_gptq = cpu_fp64_reference_any_dtype_gemm(
        &qw_bytes,
        Some(&sc_f16),
        Some(&qz_bytes),
        None,
        Some(&bias_f16),
        &x_bf16,
        1.0,
        1.0,
        m,
        n,
        k,
        LSI4_DTYPE_I32,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_F16,
        LSI4_DTYPE_I32,
        LSI4_DTYPE_F16,
        10,
        gs,
        m,
        true,
        true,
    );
    let ref_nvfp4 = cpu_fp64_reference_any_dtype_gemm(
        &nv_u8,
        Some(&nv_sc),
        None,
        None,
        None,
        &x_bf16,
        nv_ws2 as f64,
        1.0,
        m,
        n,
        k,
        LSI4_DTYPE_NVFP4,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_F8_E4M3,
        0,
        0,
        3,
        16,
        k / 16,
        false,
        false,
    );

    for (tag, open_path, check_v3) in [
        ("safetensors_single", &st_path, true),
        ("lsi4_single", &lsi4_path, false),
    ] {
        unsafe {
            let c_path = CString::new(open_path.to_str().unwrap()).unwrap();
            let mut model = std::ptr::null_mut();
            assert_eq!(
                lsi4_model_open(c_path.as_ptr(), std::ptr::null(), &mut model),
                0,
                "open failed for {}",
                tag
            );

            let c_gptq = CString::new("gptq.qweight").unwrap();
            let mut th_gptq = std::ptr::null_mut();
            let mut d_gptq = TensorRuntimeDesc::default();
            assert_eq!(
                lsi4_tensor_lookup(model, c_gptq.as_ptr(), &mut th_gptq, &mut d_gptq),
                0
            );
            assert_eq!(d_gptq.m_rows, m as u32, "{} gptq m_rows mismatch", tag);
            assert_eq!(d_gptq.k_cols, k as u32, "{} gptq k_cols mismatch", tag);
            let mut y_gptq = vec![0u8; n * m * 2];
            assert_eq!(
                lsi4_linear_exec_bf16(
                    model,
                    th_gptq,
                    x_bf16.as_ptr() as *const c_void,
                    y_gptq.as_mut_ptr() as *mut c_void,
                    n as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut()
                ),
                0,
                "{} gptq exec failed: {:?}",
                tag,
                CStr::from_ptr(lsi4_last_error())
            );
            let y_gptq_f64 = decode_bytes_to_f64_vec(&y_gptq, m * n, LSI4_DTYPE_BF16);
            let bh_g = check_bh_new_7(&y_gptq_f64, &ref_gptq, LSI4_DTYPE_BF16, 1.5);
            assert!(bh_g.passed, "{} gptq parity failed: {:?}", tag, bh_g);

            let mut deq_gptq = vec![0.0f32; m * k];
            assert_eq!(
                lsi4_dequant_tensor(
                    model,
                    th_gptq,
                    deq_gptq.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut()
                ),
                0
            );
            assert!(deq_gptq.iter().all(|v| v.is_finite()));

            let c_sq = CString::new("sq_gptq.qweight").unwrap();
            let mut th_sq = std::ptr::null_mut();
            let mut d_sq = TensorRuntimeDesc::default();
            assert_eq!(
                lsi4_tensor_lookup(model, c_sq.as_ptr(), &mut th_sq, &mut d_sq),
                0
            );
            assert_eq!(d_sq.m_rows, sq_m as u32);
            assert_eq!(d_sq.k_cols, sq_k as u32);
            let mut y_sq = vec![0u8; n * sq_m * 2];
            assert_eq!(
                lsi4_linear_exec_bf16(
                    model,
                    th_sq,
                    x_sq_bf16.as_ptr() as *const c_void,
                    y_sq.as_mut_ptr() as *mut c_void,
                    n as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut()
                ),
                0
            );

            let c_nv = CString::new("nvfp4.weight").unwrap();
            let mut th_nv = std::ptr::null_mut();
            let mut d_nv = TensorRuntimeDesc::default();
            assert_eq!(
                lsi4_tensor_lookup(model, c_nv.as_ptr(), &mut th_nv, &mut d_nv),
                0
            );
            assert_eq!(d_nv.m_rows, m as u32);
            assert_eq!(d_nv.k_cols, k as u32);
            assert_eq!(d_nv.native_dtype, LSI4_DTYPE_NVFP4);
            let mut y_nv = vec![0u8; n * m * 2];
            assert_eq!(
                lsi4_linear_exec_bf16(
                    model,
                    th_nv,
                    x_bf16.as_ptr() as *const c_void,
                    y_nv.as_mut_ptr() as *mut c_void,
                    n as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut()
                ),
                0
            );
            let y_nv_f64 = decode_bytes_to_f64_vec(&y_nv, m * n, LSI4_DTYPE_BF16);
            let bh_nv = check_bh_new_7(&y_nv_f64, &ref_nvfp4, LSI4_DTYPE_BF16, 1.5);
            assert!(bh_nv.passed, "{} raw nvfp4 parity failed: {:?}", tag, bh_nv);

            if check_v3 {
                let c_v3 = CString::new("nvfp4_v3.weight").unwrap();
                let mut th_v3 = std::ptr::null_mut();
                assert_eq!(
                    lsi4_tensor_lookup(model, c_v3.as_ptr(), &mut th_v3, std::ptr::null_mut()),
                    0
                );
                let mut y_v3 = vec![0u8; n * m * 2];
                assert_eq!(
                    lsi4_linear_exec_bf16(
                        model,
                        th_v3,
                        x_bf16.as_ptr() as *const c_void,
                        y_v3.as_mut_ptr() as *mut c_void,
                        n as u32,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut()
                    ),
                    0
                );
                let y_v3_f64 = decode_bytes_to_f64_vec(&y_v3, m * n, LSI4_DTYPE_BF16);
                let bh_v3 = check_bh_new_7(&y_v3_f64, &ref_nvfp4, LSI4_DTYPE_BF16, 1.5);
                assert!(
                    bh_v3.passed,
                    "{} v3 nvfp4 weight_scale_2 non-squaring parity failed: {:?}",
                    tag, bh_v3
                );
            }

            let c_sp = CString::new("sp_gptq.qweight").unwrap();
            let mut th_sp = std::ptr::null_mut();
            assert_eq!(
                lsi4_tensor_lookup(model, c_sp.as_ptr(), &mut th_sp, std::ptr::null_mut()),
                0
            );
            let mut y_sp = vec![0u8; n * m * 2];
            assert_eq!(
                lsi4_linear_exec_bf16(
                    model,
                    th_sp,
                    x_bf16.as_ptr() as *const c_void,
                    y_sp.as_mut_ptr() as *mut c_void,
                    n as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut()
                ),
                0,
                "{} sparse V3 gptq exec failed: {:?}",
                tag,
                CStr::from_ptr(lsi4_last_error())
            );
            let ref_sp = cpu_fp64_reference_any_dtype_gemm(
                &sp_qw_bytes,
                Some(&sc_f16),
                Some(&qz_bytes),
                None,
                None,
                &x_bf16,
                1.0,
                1.0,
                m,
                n,
                k,
                LSI4_DTYPE_I32,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F16,
                LSI4_DTYPE_I32,
                0,
                10,
                gs,
                m,
                true,
                true,
            );
            let y_sp_f64 = decode_bytes_to_f64_vec(&y_sp, m * n, LSI4_DTYPE_BF16);
            let bh_sp = check_bh_new_7(&y_sp_f64, &ref_sp, LSI4_DTYPE_BF16, 2.5);
            assert!(
                bh_sp.passed,
                "{} sparse V3 gptq parity failed: {:?}",
                tag, bh_sp
            );

            lsi4_model_close(model);
        }
    }
}

/// Verify GPU upload cache invalidation when sequential layers overwrite a reused host buffer at
/// the identical memory address and byte length (`2,048` bytes across `F8_E4M3`, `F8_E5M2`, `I8`, `U8`).
///
/// Exactness: Keying or validating GPU weight caches by content/descriptor prevents stale address-reuse
/// (`ABA`) hits when temporary host buffers are recycled across layers.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `Lsi4Runtime::exec_linear_desc`, `cpu_fp64_reference_any_dtype_gemm`.
#[test]
fn test_gpu_cache_aba_same_size_sequential_layers() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_is_idle() {
        return;
    }
    let m = 32usize;
    let n = 2usize;
    let k = 64usize;
    let x_vals: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.17).sin() * 1.2).collect();
    let x_bf16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);

    let w_e4: Vec<u8> = (0..(m * k))
        .map(|i| f32_to_e4m3fn_signed_byte_rne((((i * 3) % 13) as f32 - 6.0) * 0.25))
        .collect();
    let w_e5: Vec<u8> = (0..(m * k))
        .map(|i| f32_to_e5m2_signed_byte_rne((((i * 5) % 15) as f32 - 7.0) * 0.25))
        .collect();
    let w_i8: Vec<u8> = (0..(m * k))
        .map(|i| ((((i * 7) % 21) as i32 - 10) as i8) as u8)
        .collect();
    let w_u8: Vec<u8> = (0..(m * k)).map(|i| ((i * 11 + 3) % 200) as u8).collect();

    let layers: [(u8, &[u8]); 4] = [
        (LSI4_DTYPE_F8_E4M3, &w_e4),
        (LSI4_DTYPE_F8_E5M2, &w_e5),
        (LSI4_DTYPE_I8, &w_i8),
        (LSI4_DTYPE_U8, &w_u8),
    ];

    for backend in [LSI4_BACKEND_HIP, LSI4_BACKEND_VULKAN] {
        let Ok(rt) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
            backend_pref: backend,
            ..Default::default()
        })) else {
            continue;
        };
        if rt.active_backend != backend {
            continue;
        }
        let mut reused_w_buf = vec![0u8; m * k];
        for (dt, raw) in &layers {
            reused_w_buf.copy_from_slice(raw);
            let mut desc = TensorRuntimeDesc::default();
            desc.native_dtype = *dt;
            desc.flags = DESC_FLAG_IS_PASSTHROUGH;
            desc.m_rows = m as u32;
            desc.k_cols = k as u32;

            let mut y_out = vec![0.0f32; m * n];
            rt.exec_linear_desc(
                &desc,
                reused_w_buf.as_ptr() as *const c_void,
                reused_w_buf.len(),
                None,
                x_bf16.as_ptr() as *const c_void,
                y_out.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();

            let ref_f64 = cpu_fp64_reference_any_dtype_gemm(
                raw, None, None, None, None, &x_bf16, 1.0, 1.0, m, n, k, *dt, LSI4_DTYPE_BF16, 0,
                0, 0, 0, 16, 1, false, false,
            );
            let max_abs = y_out
                .iter()
                .zip(ref_f64.iter())
                .map(|(&a, &b)| (a as f64 - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_abs <= 1e-3,
                "Backend {} dtype {} ABA gpu_cache mismatch max_abs={}",
                backend,
                dt,
                max_abs
            );
        }
    }
}

/// Verify narrow-span signed 8-bit integer (`I8`) 64-element blocks encode into compact delta /
/// multi-slice integer planes (`ENC_COMPACT_DELTA_INT8` / `ENC_MULTI_SLICE_INT4` / `ENC_SWIZZLED_INT8`)
/// and execute accurately with companion per-row `weight_scale`.
///
/// Exactness: A 64-element `I8` block whose `max - min < 16` is represented with zero integer
/// loss as `base_i8 + u4_delta`.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `encode_bitlock_v3`, `parse_v3_payload_directory`, `Lsi4Runtime::exec_linear_desc`,
/// `cpu_fp64_reference_any_dtype_gemm`.
#[test]
fn test_v3_compact_delta_int8_and_asym_affine_int4_block64() {
    let m = 16usize;
    let n = 2usize;
    let k = 64usize;

    let mut w_i8 = vec![0u8; m * k];
    for r in 0..m {
        let base = if r % 2 == 0 { -20i8 } else { 10i8 };
        for c in 0..k {
            w_i8[r * k + c] = (base + ((c * 3 + r) % 15) as i8) as u8;
        }
    }
    let spec = BitLockV3EncodeSpec {
        role: TensorRole::LinearWeight2D,
        native_dtype: DtypeCode::I8,
        m_rows: m as u32,
        k_cols: k as u32,
        num_experts: 1,
        accuracy_mode: AccuracyMode::OutputReferred,
        ..Default::default()
    };
    let enc = encode_bitlock_v3(&spec, &w_i8).unwrap();
    let (_, entries) = parse_v3_payload_directory(&enc.payload).unwrap();
    assert!(
        entries.iter().any(|e| {
            matches!(
                e.encoding,
                ENC_COMPACT_DELTA_INT8 | ENC_MULTI_SLICE_INT4 | ENC_SWIZZLED_INT8
            )
        }),
        "expected narrow-span I8 swizzled/compact plane, got {:?}",
        entries
            .iter()
            .map(|e| (e.tier_id, e.encoding))
            .collect::<Vec<_>>()
    );

    let sc_vals: Vec<f32> = (0..m).map(|r| 0.1 + 0.02 * (r as f32)).collect();
    let sc_bytes = encode_f32_to_bytes(&sc_vals, LSI4_DTYPE_F32);
    let x_vals: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.13).sin()).collect();
    let x_bf16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);

    let mut aux = Lsi4AuxTensors::default();
    aux.scale_dtype = LSI4_DTYPE_F32;
    aux.scale_kind = LSI4_SCALE_PER_ROW;
    aux.scale_rows = m as u32;
    aux.scale_cols = 1;
    aux.weight_scale_ptr = sc_bytes.as_ptr() as *const c_void;

    let rt = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let mut y_bf16 = vec![0u8; m * n * 2];
    rt.exec_linear_desc(
        &enc.desc,
        enc.payload.as_ptr() as *const c_void,
        enc.payload.len(),
        Some(&aux),
        x_bf16.as_ptr() as *const c_void,
        y_bf16.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        n as u32,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
    )
    .unwrap();

    let ref_f64 = cpu_fp64_reference_any_dtype_gemm(
        &w_i8,
        Some(&sc_bytes),
        None,
        None,
        None,
        &x_bf16,
        1.0,
        1.0,
        m,
        n,
        k,
        LSI4_DTYPE_I8,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_F32,
        0,
        0,
        LSI4_SCALE_PER_ROW as u32,
        k,
        1,
        false,
        false,
    );
    let y_f64 = decode_bytes_to_f64_vec(&y_bf16, m * n, LSI4_DTYPE_BF16);
    let bh = check_bh_new_7(&y_f64, &ref_f64, LSI4_DTYPE_BF16, 1.5);
    assert!(bh.passed, "V3 ENC_COMPACT_DELTA_INT8 parity failed: {:?}", bh);
}

/// Verify `Lsi4ModelHandle::open` caches `OwnedModelAux` once at open time (`0` post-open companion
/// `.safetensors` disk reads across `lsi4_linear_exec_bf16`, `lsi4_linear_exec_f16`,
/// `lsi4_linear_exec_f32`, `lsi4_embed_gather`, `lsi4_lm_head_funnel`, and `lsi4_dequant_tensor`,
/// even after deleting the companion `.safetensors` shard from disk) and preserves `64`-bit `F64`
/// `weight_scale_2` (`1.0 + 2^-40`) with `0` ULP loss.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `lsi4_model_open`, `Lsi4ModelHandle::{aux_disk_reads, reset_aux_disk_reads}`,
/// `lsi4_tensor_lookup`, `lsi4_linear_exec_bf16`, `lsi4_linear_exec_f16`, `lsi4_linear_exec_f32`,
/// `lsi4_embed_gather`, `lsi4_lm_head_funnel`, `lsi4_dequant_tensor`, `lsi4_model_close`.
#[test]
fn test_model_handle_caches_owned_aux_zero_per_call_disk_reads() {
    let dir = EphemeralTestDir::new("mh_aux_cache_zero_io");
    let m = 16usize;
    let k = 64usize;
    let w_f64: Vec<f64> = (0..(m * k))
        .map(|i| ((i % 9) as f64 - 4.0) * 0.25)
        .collect();
    let mut w_f64_bytes = Vec::with_capacity(m * k * 8);
    for &v in &w_f64 {
        w_f64_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let w_bf16_f32: Vec<f32> = w_f64.iter().map(|&v| v as f32).collect();
    let w_bf16_bytes = encode_f32_to_bytes(&w_bf16_f32, LSI4_DTYPE_BF16);

    let s2_exact_f64 = 1.0f64 + 2.0f64.powi(-40);
    let s2_f64_bytes = s2_exact_f64.to_le_bytes().to_vec();
    let scale_row_f32: Vec<f32> = (0..m).map(|r| 1.0 + (r as f32) * 0.0625).collect();
    let scale_row_bytes = encode_f32_to_bytes(&scale_row_f32, LSI4_DTYPE_F32);
    let bias_f32: Vec<f32> = (0..m).map(|r| (r as f32) * 0.03125).collect();
    let bias_bytes = encode_f32_to_bytes(&bias_f32, LSI4_DTYPE_F32);

    let weights_shard = dir.join("00001-weights.safetensors");
    let comp_shard = dir.join("00002-companions.safetensors");
    write_safetensors_borrowed(
        &weights_shard,
        None,
        &[
            ("proj.weight", "BF16", vec![m, k], &w_bf16_bytes),
            ("embed.weight", "BF16", vec![m, k], &w_bf16_bytes),
            ("lm_head.weight", "BF16", vec![m, k], &w_bf16_bytes),
            ("f64_exact.weight", "F64", vec![m, k], &w_f64_bytes),
        ],
    );
    write_safetensors_borrowed(
        &comp_shard,
        None,
        &[
            ("proj.weight_scale", "F32", vec![m, 1], &scale_row_bytes),
            ("proj.bias", "F32", vec![m], &bias_bytes),
            ("embed.weight_scale", "F32", vec![m, 1], &scale_row_bytes),
            ("lm_head.weight_scale", "F32", vec![m, 1], &scale_row_bytes),
            ("lm_head.bias", "F32", vec![m], &bias_bytes),
            ("f64_exact.weight_scale_2", "F64", vec![1], &s2_f64_bytes),
        ],
    );
    let idx_json = serde_json::json!({
        "companion_bindings": {
            "proj": { "weight_scale": "proj.weight_scale", "bias": "proj.bias" },
            "embed": { "weight_scale": "embed.weight_scale" },
            "lm_head": { "weight_scale": "lm_head.weight_scale", "bias": "lm_head.bias" },
            "f64_exact": { "weight_scale_2": "f64_exact.weight_scale_2" }
        }
    });
    fs::write(dir.join("model.lsi4.index.json"), idx_json.to_string()).unwrap();

    let opts = Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    };
    let c_dir = CString::new(dir.path.to_str().unwrap()).unwrap();
    unsafe {
        let mut mh: *mut Lsi4ModelHandle = std::ptr::null_mut();
        assert_eq!(lsi4_model_open(c_dir.as_ptr(), &opts, &mut mh), 0);
        assert!(!mh.is_null());
        assert!(
            (*mh).aux_disk_reads() >= 6,
            "expected companion disk reads during open, got {}",
            (*mh).aux_disk_reads()
        );
        (*mh).reset_aux_disk_reads();

        let mut th_proj = std::ptr::null_mut();
        let mut th_emb = std::ptr::null_mut();
        let mut th_head = std::ptr::null_mut();
        let mut th_f64 = std::ptr::null_mut();
        let c_proj = CString::new("proj.weight").unwrap();
        let c_emb = CString::new("embed.weight").unwrap();
        let c_head = CString::new("lm_head.weight").unwrap();
        let c_f64 = CString::new("f64_exact.weight").unwrap();
        assert_eq!(lsi4_tensor_lookup(mh, c_proj.as_ptr(), &mut th_proj, std::ptr::null_mut()), 0);
        assert_eq!(lsi4_tensor_lookup(mh, c_emb.as_ptr(), &mut th_emb, std::ptr::null_mut()), 0);
        assert_eq!(lsi4_tensor_lookup(mh, c_head.as_ptr(), &mut th_head, std::ptr::null_mut()), 0);
        assert_eq!(lsi4_tensor_lookup(mh, c_f64.as_ptr(), &mut th_f64, std::ptr::null_mut()), 0);

        let x_f32: Vec<f32> = (0..(2 * k)).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
        let x_bf16 = encode_f32_to_bytes(&x_f32, LSI4_DTYPE_BF16);
        let x_f16 = encode_f32_to_bytes(&x_f32, LSI4_DTYPE_F16);
        let x_f32_b = encode_f32_to_bytes(&x_f32, LSI4_DTYPE_F32);
        let mut y_bf16 = vec![0u8; 2 * m * 2];
        let mut y_f16 = vec![0u8; 2 * m * 2];
        let mut y_f32 = vec![0u8; 2 * m * 4];
        let mut y_head = vec![0u8; 2 * m * 2];
        let mut emb_out = vec![0u8; 2 * k * 2];
        let mut deq_f64 = vec![0u8; m * k * 8];
        let ids: [i64; 2] = [0, 7];

        // Warm cached weight planes once, then delete companion .safetensors shard completely!
        assert_eq!(
            lsi4_linear_exec_bf16(mh, th_proj, x_bf16.as_ptr() as *const c_void, y_bf16.as_mut_ptr() as *mut c_void, 2, LSI4_MEM_ALL_HOST, std::ptr::null_mut()),
            0
        );
        assert_eq!(
            lsi4_embed_gather(mh, th_emb, ids.as_ptr() as *const c_void, LSI4_DTYPE_I64, emb_out.as_mut_ptr() as *mut c_void, LSI4_DTYPE_BF16, 2, LSI4_MEM_ALL_HOST, std::ptr::null_mut()),
            0
        );
        assert_eq!(
            lsi4_lm_head_funnel(mh, th_head, x_bf16.as_ptr() as *const c_void, y_head.as_mut_ptr() as *mut c_void, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, 2, LSI4_MEM_ALL_HOST, std::ptr::null_mut(), std::ptr::null_mut()),
            0
        );
        assert_eq!(
            lsi4_dequant_tensor(mh, th_f64, deq_f64.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F64, LSI4_MEM_ALL_HOST, std::ptr::null_mut()),
            0
        );
        assert_eq!((*mh).aux_disk_reads(), 0);

        fs::remove_file(&comp_shard).unwrap();

        let y_bf16_first = y_bf16.clone();
        for _ in 0..3 {
            assert_eq!(
                lsi4_linear_exec_bf16(mh, th_proj, x_bf16.as_ptr() as *const c_void, y_bf16.as_mut_ptr() as *mut c_void, 2, LSI4_MEM_ALL_HOST, std::ptr::null_mut()),
                0
            );
            assert_eq!(
                lsi4_linear_exec_f16(mh, th_proj, x_f16.as_ptr() as *const c_void, y_f16.as_mut_ptr() as *mut c_void, 2, LSI4_MEM_ALL_HOST, std::ptr::null_mut()),
                0
            );
            assert_eq!(
                lsi4_linear_exec_f32(mh, th_proj, x_f32_b.as_ptr() as *const c_void, y_f32.as_mut_ptr() as *mut c_void, 2, LSI4_MEM_ALL_HOST, std::ptr::null_mut()),
                0
            );
            assert_eq!(
                lsi4_embed_gather(mh, th_emb, ids.as_ptr() as *const c_void, LSI4_DTYPE_I64, emb_out.as_mut_ptr() as *mut c_void, LSI4_DTYPE_BF16, 2, LSI4_MEM_ALL_HOST, std::ptr::null_mut()),
                0
            );
            assert_eq!(
                lsi4_lm_head_funnel(mh, th_head, x_bf16.as_ptr() as *const c_void, y_head.as_mut_ptr() as *mut c_void, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, 2, LSI4_MEM_ALL_HOST, std::ptr::null_mut(), std::ptr::null_mut()),
                0
            );
            assert_eq!(
                lsi4_dequant_tensor(mh, th_f64, deq_f64.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F64, LSI4_MEM_ALL_HOST, std::ptr::null_mut()),
                0
            );
        }
        assert_eq!((*mh).aux_disk_reads(), 0);
        assert_eq!(y_bf16, y_bf16_first);
        assert_eq!(y_head, y_bf16_first);

        for (i, &w) in w_f64.iter().enumerate() {
            let got = f64::from_le_bytes(deq_f64[i * 8..(i + 1) * 8].try_into().unwrap());
            let exp = w * s2_exact_f64;
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "F64 weight_scale_2 (1 + 2^-40) lost precision at idx {}: got={} exp={}",
                i,
                got,
                exp
            );
        }

        lsi4_model_close(mh);
    }
}
