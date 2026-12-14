// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Multi-backend parity tests across unaligned `(M, N, K)` shapes, all floating-point and
//! group-quantized data types, online 64-point Walsh-Hadamard (`H_64`) transforms, involutive
//! embedding row gathers, `ExactFunnel` Plane-B residual gating, and `--disable-*` filters.
//!
//! Used by: `crate::runtime_parity` (`cargo test --test runtime_kernel_parity`).
//! Calls: `crate::common::{GPU_TEST_MUTEX, decode_bytes_to_f64_vec, encode_f32_to_bytes,
//! gpu_is_idle, pack_4bit}`, `lsi4::common::binary_io::read_f32_le`, `lsi4::cpu_matmul`,
//! `lsi4::runtime_exec`, and `lsi4::codec`.

use crate::common::{
    decode_bytes_to_f64_vec, encode_f32_to_bytes, gpu_is_idle, pack_4bit, GPU_TEST_MUTEX,
};
use lsi4::common::binary_io::read_f32_le;
use lsi4::cpu_matmul::{
    check_bh_new_7, compute_clipped_logit_gap, cpu_fp64_reference_any_dtype_gemm,
    decode_float_elem_f32,
};
use lsi4::runtime_exec::{
    lsi4_exec_embed_desc, lsi4_last_error, lsi4_runtime_create, lsi4_runtime_destroy,
    Lsi4AuxTensors, Lsi4Runtime, Lsi4RuntimeOpts, LSI4_BACKEND_CPU, LSI4_BACKEND_HIP,
    LSI4_BACKEND_VULKAN, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F64,
    LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_F8_E5M2, LSI4_DTYPE_I32, LSI4_DTYPE_I64, LSI4_DTYPE_NVFP4,
    LSI4_DTYPE_U4_PACKED, LSI4_MEM_ALL_HOST, LSI4_SCALE_BLOCK2D_INV, LSI4_SCALE_GROUP_WISE,
    LSI4_SCALE_PER_ROW, LSI4_SCALE_SCALAR,
};
use lsi4::codec::{
    csr_patch_record_bytes, decode_bitlock_v3, encode_bitlock_v3, parse_v3_payload_directory,
    AccuracyMode, DisabledDtypesMask, DtypeCode, BitLockV3EncodeSpec, TensorRole, TensorRuntimeDesc,
    TransformKind, V3PayloadHeader, V3PlaneEntry, DESC_FLAG_IS_PASSTHROUGH, ENC_BLOCK_CSR_PATCH,
    ENC_PASSTHROUGH, LSI4_DESC_MAGIC_V3, PLANE_FLAG_CSR_PATCH, PLANE_FLAG_PLANE_B,
    PLANE_FLAG_SIDEBAND, PLANE_TIER_ROW_ENVELOPE,
};
use std::ffi::{c_void, CStr};

/// Verify unaligned `(M = 19, N = 3, K = 37)` linear execution across all 6 floating-point data
/// types (`F8_E4M3`, `F8_E5M2`, `BF16`, `F16`, `F32`, `F64`), `AutoGPTQ` v1 (`qzeros + 1` offset),
/// and two-dimensional inverse block-scaled `FP8` (`weight_scale_inv`) across CPU, Vulkan, and HIP.
///
/// Exactness: Unaligned shapes exercise tail-row and tail-column boundary guards against the exact
/// 64-bit floating-point (`f64`) oracle while verifying `input_scale_f32` is never spuriously
/// multiplied onto floating-point activations.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `Lsi4Runtime::exec_linear_desc`, `cpu_fp64_reference_any_dtype_gemm`,
/// `compute_clipped_logit_gap`, `check_bh_new_7`.
#[test]
fn test_arbitrary_mnk_all_dtypes_gptq_fp8_nvfp4_f64_multi_backend() {
    let m = 19usize;
    let n = 3usize;
    let k = 37usize;
    let x_f32: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.29).cos() * 1.5).collect();
    let x_f64_bytes = encode_f32_to_bytes(&x_f32, LSI4_DTYPE_F64);
    let x_f32_bytes = encode_f32_to_bytes(&x_f32, LSI4_DTYPE_F32);

    // 1. Test ALL float dtypes (F8_E4M3, F8_E5M2, BF16, F16, F32, F64)
    let w_f32_vals: Vec<f32> = (0..(m * k)).map(|i| ((i as f32) * 0.13).sin() * 1.25).collect();
    for dt in [
        LSI4_DTYPE_F8_E4M3,
        LSI4_DTYPE_F8_E5M2,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_F16,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_F64,
    ] {
        let w_bytes = encode_f32_to_bytes(&w_f32_vals, dt);
        let x_bytes = if dt == LSI4_DTYPE_F64 {
            &x_f64_bytes
        } else {
            &x_f32_bytes
        };
        let act_d = if dt == LSI4_DTYPE_F64 {
            LSI4_DTYPE_F64
        } else {
            LSI4_DTYPE_F32
        };
        let mut desc = TensorRuntimeDesc::default();
        desc.native_dtype = dt;
        desc.flags = DESC_FLAG_IS_PASSTHROUGH;
        desc.m_rows = m as u32;
        desc.k_cols = k as u32;
        desc.post_scale_f32 = 0.75;
        desc.input_scale_f32 = 9.0; // MUST NEVER be multiplied onto linear float X outputs!

        let ref_f64 = cpu_fp64_reference_any_dtype_gemm(
            &w_bytes, None, None, None, None, x_bytes, 1.0, 0.75, m, n, k, dt, act_d, 0, 0, 0, 0,
            16, 1, false, false,
        );

        let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
            backend_pref: LSI4_BACKEND_CPU,
            ..Default::default()
        }))
        .unwrap();
        let out_len = if act_d == LSI4_DTYPE_F64 {
            m * n * 8
        } else {
            m * n * 4
        };
        let mut out_cpu = vec![0u8; out_len];
        rt_cpu
            .exec_linear_desc(
                &desc,
                w_bytes.as_ptr() as *const c_void,
                w_bytes.len(),
                None,
                x_bytes.as_ptr() as *const c_void,
                out_cpu.as_mut_ptr() as *mut c_void,
                act_d,
                act_d,
                n as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        let cpu_f64 = decode_bytes_to_f64_vec(&out_cpu, m * n, act_d);
        let gap = compute_clipped_logit_gap(&cpu_f64, &ref_f64, m, 5.0);
        assert_eq!(gap.greedy_mismatches, 0, "dtype={} cpu greedy mismatch", dt);
        assert!(gap.mean_clipped_gap <= 1e-4, "dtype={} gap={:?}", dt, gap);
        if dt == LSI4_DTYPE_F64 {
            let bh = check_bh_new_7(&cpu_f64, &ref_f64, LSI4_DTYPE_F64, 16.0);
            assert!(bh.passed, "dtype={} cpu F64 BH-NEW-7 failed: {:?}", dt, bh);
        } else {
            let max_abs_cpu = cpu_f64
                .iter()
                .zip(ref_f64.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_abs_cpu <= 1e-4,
                "dtype={} cpu F32-out max_abs={}",
                dt,
                max_abs_cpu
            );
            let bh = check_bh_new_7(&cpu_f64, &ref_f64, dt.min(LSI4_DTYPE_BF16).max(dt), 0.5);
            if dt != LSI4_DTYPE_F32 {
                assert!(bh.passed, "dtype={} cpu BH-NEW-7 failed: {:?}", dt, bh);
            }
            let native_out_len = if matches!(dt, LSI4_DTYPE_F8_E4M3 | LSI4_DTYPE_F8_E5M2) {
                m * n
            } else {
                m * n * 2
            };
            if matches!(
                dt,
                LSI4_DTYPE_F8_E5M2 | LSI4_DTYPE_F8_E4M3 | LSI4_DTYPE_BF16 | LSI4_DTYPE_F16
            ) {
                let mut out_nat = vec![0u8; native_out_len];
                rt_cpu
                    .exec_linear_desc(
                        &desc,
                        w_bytes.as_ptr() as *const c_void,
                        w_bytes.len(),
                        None,
                        x_bytes.as_ptr() as *const c_void,
                        out_nat.as_mut_ptr() as *mut c_void,
                        act_d,
                        dt,
                        n as u32,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                let nat_f64 = decode_bytes_to_f64_vec(&out_nat, m * n, dt);
                let bh_nat = check_bh_new_7(&nat_f64, &ref_f64, dt, 0.55);
                assert!(
                    bh_nat.passed,
                    "dtype={} cpu native-out BH-NEW-7 failed: {:?}",
                    dt, bh_nat
                );
            }
        }

        if dt != LSI4_DTYPE_F64 {
            let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            if let Ok(rt_vk) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
                backend_pref: LSI4_BACKEND_VULKAN,
                ..Default::default()
            })) {
                let mut out_vk = vec![0u8; out_len];
                rt_vk
                    .exec_linear_desc(
                        &desc,
                        w_bytes.as_ptr() as *const c_void,
                        w_bytes.len(),
                        None,
                        x_bytes.as_ptr() as *const c_void,
                        out_vk.as_mut_ptr() as *mut c_void,
                        act_d,
                        act_d,
                        n as u32,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                let vk_f64 = decode_bytes_to_f64_vec(&out_vk, m * n, act_d);
                let max_abs_vk = vk_f64
                    .iter()
                    .zip(ref_f64.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(max_abs_vk <= 1e-4, "dtype={} vk max_abs={}", dt, max_abs_vk);
                if dt != LSI4_DTYPE_F32 {
                    let bh_vk = check_bh_new_7(&vk_f64, &ref_f64, dt, 0.5);
                    assert!(bh_vk.passed, "dtype={} vk BH-NEW-7 failed: {:?}", dt, bh_vk);
                }
            }
            if gpu_is_idle() {
                if let Ok(rt_hip) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
                    backend_pref: LSI4_BACKEND_HIP,
                    ..Default::default()
                })) {
                    if rt_hip.active_backend == LSI4_BACKEND_HIP {
                        let mut out_hip = vec![0u8; out_len];
                        rt_hip
                            .exec_linear_desc(
                                &desc,
                                w_bytes.as_ptr() as *const c_void,
                                w_bytes.len(),
                                None,
                                x_bytes.as_ptr() as *const c_void,
                                out_hip.as_mut_ptr() as *mut c_void,
                                act_d,
                                act_d,
                                n as u32,
                                LSI4_MEM_ALL_HOST,
                                std::ptr::null_mut(),
                            )
                            .unwrap();
                        let hip_f64 = decode_bytes_to_f64_vec(&out_hip, m * n, act_d);
                        let max_abs_hip = hip_f64
                            .iter()
                            .zip(ref_f64.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f64, f64::max);
                        assert!(
                            max_abs_hip <= 1e-4,
                            "dtype={} hip max_abs={}",
                            dt,
                            max_abs_hip
                        );
                        if dt != LSI4_DTYPE_F32 {
                            let bh_hip = check_bh_new_7(&hip_f64, &ref_f64, dt, 0.5);
                            assert!(
                                bh_hip.passed,
                                "dtype={} hip BH-NEW-7 failed: {:?}",
                                dt, bh_hip
                            );
                        }
                    }
                }
            }
        }
    }

    // 2. Test AutoGPTQ v1 (zp = nibble + 1 with 0x77777777 => zp = 8, K=32, M=16, gs=16)
    let gm = 16usize;
    let gk = 32usize;
    let gs = 16usize;
    let ng = gk / gs;
    let mut qw_nibs = vec![0u8; gm * gk];
    for i in 0..qw_nibs.len() {
        qw_nibs[i] = ((i * 5 + 3) % 16) as u8;
    }
    let qw_packed = pack_4bit(&qw_nibs);
    let qz_words = vec![0x7777_7777u32; ng * (gm / 8)];
    let qz_bytes: &[u8] = bytemuck::cast_slice(&qz_words);
    let g_scales_f16 = encode_f32_to_bytes(&vec![0.125f32; ng * gm], LSI4_DTYPE_F16);
    let gx = vec![1.0f32; 2 * gk];
    let gx_bytes = encode_f32_to_bytes(&gx, LSI4_DTYPE_F32);
    let mut aux_gptq = Lsi4AuxTensors::default();
    aux_gptq.scale_dtype = LSI4_DTYPE_F16;
    aux_gptq.scale_kind = LSI4_SCALE_GROUP_WISE;
    aux_gptq.zero_dtype = LSI4_DTYPE_I32;
    aux_gptq.group_size = gs as u32;
    aux_gptq.scale_rows = ng as u32;
    aux_gptq.scale_cols = gm as u32;
    aux_gptq.weight_scale_ptr = g_scales_f16.as_ptr() as *const c_void;
    aux_gptq.qzeros_ptr = qz_bytes.as_ptr() as *const c_void;
    let mut desc_gptq = TensorRuntimeDesc::default();
    desc_gptq.native_dtype = LSI4_DTYPE_U4_PACKED;
    desc_gptq.flags = DESC_FLAG_IS_PASSTHROUGH;
    desc_gptq.m_rows = gm as u32;
    desc_gptq.k_cols = gk as u32;
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let mut gy_bytes = vec![0u8; gm * 2 * 4];
    rt_cpu
        .exec_linear_desc(
            &desc_gptq,
            qw_packed.as_ptr() as *const c_void,
            qw_packed.len(),
            Some(&aux_gptq),
            gx_bytes.as_ptr() as *const c_void,
            gy_bytes.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            2,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    for r in 0..gm {
        let mut expected = 0.0f64;
        for kk in 0..gk {
            expected += ((qw_nibs[r * gk + kk] as f64) - 8.0) * 0.125;
        }
        assert!((read_f32_le(&gy_bytes, r) as f64 - expected).abs() < 1e-4);
    }

    // 3. Test Qwen3-4B-FP8 schema: F8_E4M3 [M, K] + BF16 weight_scale_inv [ceil(M/8), ceil(K/16)]
    let f8_m = 16usize;
    let f8_k = 32usize;
    let f8_w = encode_f32_to_bytes(&vec![1.5f32; f8_m * f8_k], LSI4_DTYPE_F8_E4M3);
    let inv_bf16 = encode_f32_to_bytes(&[0.5f32, 0.25, 0.125, 1.0], LSI4_DTYPE_BF16);
    let mut aux_f8 = Lsi4AuxTensors::default();
    aux_f8.scale_dtype = LSI4_DTYPE_BF16;
    aux_f8.scale_kind = LSI4_SCALE_BLOCK2D_INV;
    aux_f8.scale_rows = 2;
    aux_f8.scale_cols = 2;
    aux_f8.scale_inv_block_n = 8;
    aux_f8.scale_inv_block_k = 16;
    aux_f8.weight_scale_ptr = inv_bf16.as_ptr() as *const c_void;
    let mut desc_f8 = TensorRuntimeDesc::default();
    desc_f8.native_dtype = LSI4_DTYPE_F8_E4M3;
    desc_f8.flags = DESC_FLAG_IS_PASSTHROUGH;
    desc_f8.m_rows = f8_m as u32;
    desc_f8.k_cols = f8_k as u32;
    let f8_x = encode_f32_to_bytes(&vec![1.0f32; f8_k], LSI4_DTYPE_BF16);
    let mut f8_y = vec![0u8; f8_m * 2];
    rt_cpu
        .exec_linear_desc(
            &desc_f8,
            f8_w.as_ptr() as *const c_void,
            f8_w.len(),
            Some(&aux_f8),
            f8_x.as_ptr() as *const c_void,
            f8_y.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    // Row 0 in [0..8): 16 * (1.5 * 0.5) + 16 * (1.5 * 0.25) = 12 + 6 = 18.0
    assert!((decode_float_elem_f32(&f8_y, 0, LSI4_DTYPE_BF16) - 18.0).abs() < 1e-3);
    // Row 8 in [8..16): 16 * (1.5 * 0.125) + 16 * (1.5 * 1.0) = 3 + 24 = 27.0
    assert!((decode_float_elem_f32(&f8_y, 8, LSI4_DTYPE_BF16) - 27.0).abs() < 1e-3);
}

/// Verify online 64-point Walsh-Hadamard (`H_64`) linear projection, involutive embedding row
/// gather (`exec_embed_desc`), out-of-bounds negative token index rejection via C-ABI, and
/// `StrictBitwise` `ENC_TCAS_V2_COMPAT` parity.
///
/// Exactness: Because the normalized signed Walsh-Hadamard matrix `H_64 * D_s` is orthogonal and
/// symmetric up to diagonal sign `D_s`, `<H_64 D_s w, H_64 D_s x> = <w, x>` preserves exact inner
/// products without inverse-rotating weights on disk.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `encode_bitlock_v3`, `decode_bitlock_v3`, `Lsi4Runtime::exec_linear_desc`,
/// `Lsi4Runtime::exec_embed_desc`, `lsi4_exec_embed_desc`, `lsi4_last_error`.
#[test]
fn test_h64_online_transform_and_involutive_embed_gather() {
    let m = 16usize;
    let n = 3usize;
    let k = 64usize;
    let seed = 0xCAFE_BABE_1234_5678u64;
    let w_vals: Vec<f32> = (0..(m * k)).map(|i| ((i as f32) * 0.09).sin() * 2.0).collect();
    let w_bf16 = encode_f32_to_bytes(&w_vals, LSI4_DTYPE_BF16);
    let spec = BitLockV3EncodeSpec {
        role: TensorRole::LinearWeight2D,
        native_dtype: DtypeCode::BF16,
        transform_kind: Some(TransformKind::Wht64Dyadic),
        accuracy_mode: AccuracyMode::OutputReferred,
        m_rows: m as u32,
        k_cols: k as u32,
        num_experts: 1,
        disabled_dtypes: DisabledDtypesMask(0),
        sign_seed_u64: seed,
        tensor_scale_secondary: 1.0,
        post_scale_f32: 0.5,
        ..Default::default()
    };
    let enc = encode_bitlock_v3(&spec, &w_bf16).unwrap();
    let x_vals: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.23).cos() * 1.3).collect();
    let x_f32_bytes = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_F32);

    let ref_f64 = cpu_fp64_reference_any_dtype_gemm(
        &w_bf16, None, None, None, None, &x_f32_bytes, 1.0, 0.5, m, n, k, LSI4_DTYPE_BF16,
        LSI4_DTYPE_F32, 0, 0, 0, 0, 16, 1, false, false,
    );

    let rt = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let mut y_bytes = vec![0u8; n * m * 4];
    rt.exec_linear_desc(
        &enc.desc,
        enc.payload.as_ptr() as *const c_void,
        enc.payload.len(),
        None,
        x_f32_bytes.as_ptr() as *const c_void,
        y_bytes.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_F32,
        n as u32,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
    )
    .unwrap();
    let y_f64 = decode_bytes_to_f64_vec(&y_bytes, n * m, LSI4_DTYPE_F32);
    let gap = compute_clipped_logit_gap(&y_f64, &ref_f64, m, 5.0);
    assert_eq!(gap.greedy_mismatches, 0);
    assert!(
        gap.mean_clipped_gap <= 0.05,
        "H64 BH7 ClippedLogitGap too high: {:?}",
        gap
    );

    // Involutive embedding gather test on encoded V3 embedding table (`post_scale_f32 = 1.0`)
    let mut emb_desc = enc.desc;
    emb_desc.post_scale_f32 = 1.0;
    let tok_ids: [i64; 3] = [0, 15, 7];
    let mut emb_out = vec![0u8; 3 * k * 2];
    rt.exec_embed_desc(
        &emb_desc,
        enc.payload.as_ptr() as *const c_void,
        enc.payload.len(),
        None,
        tok_ids.as_ptr() as *const c_void,
        LSI4_DTYPE_I64,
        emb_out.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_BF16,
        3,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
    )
    .unwrap();
    let mut w_rec = Vec::new();
    decode_bitlock_v3(&enc.desc, &enc.payload, &mut w_rec).unwrap();
    for (ti, &rid) in tok_ids.iter().enumerate() {
        for kk in 0..k {
            let got = decode_float_elem_f32(&emb_out, ti * k + kk, LSI4_DTYPE_BF16);
            let exp = decode_float_elem_f32(&w_rec, (rid as usize) * k + kk, LSI4_DTYPE_BF16);
            assert!(
                (got - exp).abs() <= 1e-2,
                "embed mismatch at tok={} k={}: {} vs {}",
                rid,
                kk,
                got,
                exp
            );
        }
    }

    // Negative / out-of-bounds token ID error check via C-ABI
    let mut ctx: *mut Lsi4Runtime = std::ptr::null_mut();
    unsafe {
        assert_eq!(lsi4_runtime_create(std::ptr::null(), &mut ctx), 0);
        let bad_id: i64 = -3;
        let rc = lsi4_exec_embed_desc(
            ctx,
            &emb_desc,
            enc.payload.as_ptr() as *const c_void,
            enc.payload.len(),
            std::ptr::null(),
            &bad_id as *const i64 as *const c_void,
            LSI4_DTYPE_I64,
            emb_out.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            1,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        );
        assert_ne!(rc, 0);
        let err_s = CStr::from_ptr(lsi4_last_error()).to_string_lossy().into_owned();
        assert!(err_s.contains("out of range"), "unexpected err: {}", err_s);
        lsi4_runtime_destroy(ctx);
    }

    // StrictBitwise ENC_TCAS_V2_COMPAT regression test
    let sm = 32usize;
    let sk = 128usize;
    let sw_vals: Vec<f32> = (0..(sm * sk))
        .map(|i| (((i % 19) as f32) - 9.0) * 0.125)
        .collect();
    let sw_bf16 = encode_f32_to_bytes(&sw_vals, LSI4_DTYPE_BF16);
    let mut s_spec = BitLockV3EncodeSpec {
        role: TensorRole::LinearWeight2D,
        native_dtype: DtypeCode::BF16,
        accuracy_mode: AccuracyMode::StrictBitwise,
        bitwise_strict: true,
        m_rows: sm as u32,
        k_cols: sk as u32,
        num_experts: 1,
        disabled_dtypes: DisabledDtypesMask(0),
        ..Default::default()
    };
    let enc_strict = encode_bitlock_v3(&s_spec, &sw_bf16).unwrap();
    let sx_vals: Vec<f32> = (0..sk).map(|i| ((i % 7) as f32) * 0.25 - 0.5).collect();
    let sx_bf16 = encode_f32_to_bytes(&sx_vals, LSI4_DTYPE_BF16);
    let mut sy_bf16 = vec![0u8; sm * 2];
    rt.exec_linear_desc(
        &enc_strict.desc,
        enc_strict.payload.as_ptr() as *const c_void,
        enc_strict.payload.len(),
        None,
        sx_bf16.as_ptr() as *const c_void,
        sy_bf16.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        1,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
    )
    .unwrap();
    let strict_ref = cpu_fp64_reference_any_dtype_gemm(
        &sw_bf16, None, None, None, None, &sx_bf16, 1.0, 1.0, sm, 1, sk, LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16, 0, 0, 0, 0, 16, 1, false, false,
    );
    let sy_f64 = decode_bytes_to_f64_vec(&sy_bf16, sm, LSI4_DTYPE_BF16);
    let bh_s = check_bh_new_7(&sy_f64, &strict_ref, LSI4_DTYPE_BF16, 0.55);
    assert!(
        bh_s.passed,
        "StrictBitwise V2_COMPAT linear BH-NEW-7 failed: {:?}",
        bh_s
    );

    let tids_strict: [i64; 2] = [0, 31];
    let mut semb_out = vec![0u8; 2 * sk * 2];
    rt.exec_embed_desc(
        &enc_strict.desc,
        enc_strict.payload.as_ptr() as *const c_void,
        enc_strict.payload.len(),
        None,
        tids_strict.as_ptr() as *const c_void,
        LSI4_DTYPE_I64,
        semb_out.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_BF16,
        2,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
    )
    .unwrap();
    for (ti, &rid) in tids_strict.iter().enumerate() {
        for kk in 0..sk {
            let g = decode_float_elem_f32(&semb_out, ti * sk + kk, LSI4_DTYPE_BF16);
            let e = decode_float_elem_f32(&sw_bf16, (rid as usize) * sk + kk, LSI4_DTYPE_BF16);
            assert_eq!(
                g, e,
                "StrictBitwise V2_COMPAT embed mismatch at row={} k={}",
                rid, kk
            );
        }
    }
    let _ = &mut s_spec;
}

/// Verify post-dot-product `post_scale_f32` (`s_down`) scaling and Cauchy-Schwarz `ExactFunnel`
/// Plane-B Compressed Sparse Row (`CSR`) survivor pruning (`res_sq == 0` skips Plane-B completely;
/// pruned rows ignore poisoned Plane-B patches while surviving competitors receive exact patches).
///
/// Exactness: A vocabulary row `r` cannot overtake the best lower bound `L_max` whenever its
/// Plane-A score plus Cauchy-Schwarz upper bound `||r_B||_2 * ||x||_2` falls strictly below `L_max`.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `Lsi4Runtime::exec_lm_head_funnel_desc`.
#[test]
fn test_s_down_post_dot_and_exact_funnel_plane_b_gating() {
    let m = 4usize;
    let k = 64usize;
    let build_funnel_payload =
        |row_w0: [f32; 4], row_res_sq: [f32; 4], plane_b_patches: &[(u32, f32)]| -> (TensorRuntimeDesc, Vec<u8>) {
            let mut p_a = vec![0.0f32; m * k];
            for r in 0..m {
                p_a[r * k] = row_w0[r];
            }
            let pa_bytes: Vec<u8> = p_a.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut env_bytes = Vec::with_capacity(m * 16);
            for &rs in &row_res_sq {
                env_bytes.extend_from_slice(&1.0f32.to_le_bytes());
                env_bytes.extend_from_slice(&0.0f32.to_le_bytes());
                env_bytes.extend_from_slice(&0.0f32.to_le_bytes());
                env_bytes.extend_from_slice(&rs.to_le_bytes());
            }
            let mut pb_bytes = Vec::with_capacity(plane_b_patches.len() * 8);
            for &(idx, val) in plane_b_patches {
                pb_bytes.extend_from_slice(&idx.to_le_bytes());
                pb_bytes.extend_from_slice(&val.to_le_bytes());
            }

            let off0 = (8 + 3 * 16) as u32;
            let off1 = off0 + (((pa_bytes.len() + 7) / 8) * 8) as u32;
            let off2 = off1 + (((env_bytes.len() + 7) / 8) * 8) as u32;
            let total = off2 as usize + (((pb_bytes.len() + 7) / 8) * 8);

            let mut buf = vec![0u8; total];
            let hdr = V3PayloadHeader {
                num_planes: 3,
                block_size: 64,
                tag_fmt: 0,
            };
            buf[0..8].copy_from_slice(bytemuck::bytes_of(&hdr));
            let e0 = V3PlaneEntry {
                tier_id: 7,
                plane_flags: 0,
                elem_dtype: LSI4_DTYPE_F32,
                encoding: ENC_PASSTHROUGH,
                offset_u32: off0,
                byte_len_u32: pa_bytes.len() as u32,
                elem_count: (m * k) as u32,
            };
            let e1 = V3PlaneEntry {
                tier_id: PLANE_TIER_ROW_ENVELOPE,
                plane_flags: PLANE_FLAG_SIDEBAND,
                elem_dtype: LSI4_DTYPE_F32,
                encoding: 17,
                offset_u32: off1,
                byte_len_u32: env_bytes.len() as u32,
                elem_count: m as u32,
            };
            let e2 = V3PlaneEntry {
                tier_id: 6,
                plane_flags: PLANE_FLAG_PLANE_B | PLANE_FLAG_CSR_PATCH,
                elem_dtype: LSI4_DTYPE_F32,
                encoding: ENC_BLOCK_CSR_PATCH,
                offset_u32: off2,
                byte_len_u32: pb_bytes.len() as u32,
                elem_count: plane_b_patches.len() as u32,
            };
            buf[8..24].copy_from_slice(bytemuck::bytes_of(&e0));
            buf[24..40].copy_from_slice(bytemuck::bytes_of(&e1));
            buf[40..56].copy_from_slice(bytemuck::bytes_of(&e2));
            buf[off0 as usize..off0 as usize + pa_bytes.len()].copy_from_slice(&pa_bytes);
            buf[off1 as usize..off1 as usize + env_bytes.len()].copy_from_slice(&env_bytes);
            buf[off2 as usize..off2 as usize + pb_bytes.len()].copy_from_slice(&pb_bytes);

            let mut desc = TensorRuntimeDesc::default();
            desc.magic_ver = LSI4_DESC_MAGIC_V3;
            desc.native_dtype = LSI4_DTYPE_F32;
            desc.m_rows = m as u32;
            desc.k_cols = k as u32;
            desc.post_scale_f32 = 0.25;
            desc.planes_byte_len = buf.len() as u64;
            (desc, buf)
        };

    let rt = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let mut x = vec![0.0f32; k];
    x[0] = 2.0;
    let x_bytes = encode_f32_to_bytes(&x, LSI4_DTYPE_F32);

    // Case A: zero residual (`res_sq = 0`), Plane B MUST be completely skipped (poisoned +500.0 ignored!)
    let (desc_a, pl_a) = build_funnel_payload(
        [10.0, 2.0, -4.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        &[(0, 500.0), ((1 * k) as u32, 500.0)],
    );
    let mut y_a = [0.0f32; 4];
    let mut n_surv_a = 99u64;
    rt.exec_lm_head_funnel_desc(
        &desc_a,
        pl_a.as_ptr() as *const c_void,
        pl_a.len(),
        None,
        x_bytes.as_ptr() as *const c_void,
        y_a.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_F32,
        1,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
        Some(&mut n_surv_a),
    )
    .unwrap();
    assert_eq!(n_surv_a, 0);
    assert!((y_a[0] - 5.0).abs() < 1e-5, "got {:?}", y_a);

    // Case B: row 0 & row 1 within error margin, row 2 & row 3 pruned -> Plane B patches ONLY rows 0 & 1!
    let (desc_b, pl_b) = build_funnel_payload(
        [10.0, 9.6, -20.0, -30.0],
        [1.0, 1.0, 0.0, 0.0],
        &[((1 * k) as u32, 2.0), ((2 * k) as u32, 999.0)],
    );
    let mut y_b = [0.0f32; 4];
    let mut n_surv_b = 0u64;
    rt.exec_lm_head_funnel_desc(
        &desc_b,
        pl_b.as_ptr() as *const c_void,
        pl_b.len(),
        None,
        x_bytes.as_ptr() as *const c_void,
        y_b.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_F32,
        1,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
        Some(&mut n_surv_b),
    )
    .unwrap();
    assert_eq!(n_surv_b, 2);
    assert!((y_b[0] - 5.0).abs() < 1e-4);
    assert!((y_b[1] - 5.8).abs() < 1e-4);
    assert!((y_b[2] - (-10.0)).abs() < 1e-4);
}

/// Verify individual `DisabledDtypesMask` bit filters (`FP4`, `SPARSE_INT4`, `DENSE_INT4`, `FP8`,
/// `INT8`, `BF16`, `FP16`, `FP32`, `F64`) and 16-element indexed-plane odd-count 8-byte padding
/// across mixed 2-of-4 sparse and dense remainder blocks.
///
/// Exactness: Disabling any target tier routes ineligible blocks losslessly into permitted tiers
/// or native original-data-type passthrough remainders without altering mathematical values.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `encode_bitlock_v3`, `Lsi4Runtime::exec_linear_desc`, `cpu_fp64_reference_any_dtype_gemm`,
/// `check_bh_new_7`.
#[test]
fn test_disable_dtypes_filters_and_native_remainders() {
    let m = 4usize;
    let k = 64usize;
    let vals: Vec<f32> = (0..(m * k)).map(|i| ((i as f32) * 0.11).cos() * 3.0).collect();
    let raw_bf16 = encode_f32_to_bytes(&vals, LSI4_DTYPE_BF16);
    let x_vals: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.37).sin()).collect();
    let x_bytes = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);
    let ref_f64 = cpu_fp64_reference_any_dtype_gemm(
        &raw_bf16, None, None, None, None, &x_bytes, 1.0, 1.0, m, 1, k, LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16, 0, 0, 0, 0, 16, 1, false, false,
    );

    let all_filters = [
        DisabledDtypesMask::FP4,
        DisabledDtypesMask::SPARSE_INT4,
        DisabledDtypesMask::DENSE_INT4,
        DisabledDtypesMask::FP8,
        DisabledDtypesMask::INT8,
        DisabledDtypesMask::BF16,
        DisabledDtypesMask::FP16,
        DisabledDtypesMask::FP32,
        DisabledDtypesMask::F64,
    ];
    for &mask_bits in &all_filters {
        let spec = BitLockV3EncodeSpec {
            role: TensorRole::LinearWeight2D,
            native_dtype: DtypeCode::BF16,
            transform_kind: Some(TransformKind::Wht64Dyadic),
            accuracy_mode: AccuracyMode::StrictBitwise,
            m_rows: m as u32,
            k_cols: k as u32,
            num_experts: 1,
            disabled_dtypes: DisabledDtypesMask(mask_bits),
            ..Default::default()
        };
        let enc = encode_bitlock_v3(&spec, &raw_bf16).unwrap();
        let rt = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
            disabled_dtypes_mask: mask_bits,
            honor_env: 0,
            backend_pref: LSI4_BACKEND_CPU,
            ..Default::default()
        }))
        .unwrap();
        let mut out_bytes = vec![0u8; m * 2];
        rt.exec_linear_desc(
            &enc.desc,
            enc.payload.as_ptr() as *const c_void,
            enc.payload.len(),
            None,
            x_bytes.as_ptr() as *const c_void,
            out_bytes.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
        let got_f64 = decode_bytes_to_f64_vec(&out_bytes, m, LSI4_DTYPE_BF16);
        let bh = check_bh_new_7(&got_f64, &ref_f64, LSI4_DTYPE_BF16, 1.0);
        assert!(bh.passed, "filter 0x{:x} failed BH7: {:?}", mask_bits, bh);
    }

    // 1) Mixed Nvfp4 sparse 2:4 (odd number of blocks) + dense remainder (`blk_size == 16`)
    let bm = 16usize;
    let bk = 64usize;
    let mut fp4_nibs = vec![0u8; bm * bk];
    for r in 0..bm {
        for q in 0..(bk / 4) {
            if (r + q) % 3 != 0 {
                fp4_nibs[r * bk + q * 4] = 0x5;
                fp4_nibs[r * bk + q * 4 + 2] = 0x9;
            } else {
                fp4_nibs[r * bk + q * 4] = 0x2;
                fp4_nibs[r * bk + q * 4 + 1] = 0x3;
                fp4_nibs[r * bk + q * 4 + 2] = 0x4;
                fp4_nibs[r * bk + q * 4 + 3] = 0x5;
            }
        }
    }
    let fp4_packed = pack_4bit(&fp4_nibs);
    let fp4_spec = BitLockV3EncodeSpec {
        role: TensorRole::LinearWeight2D,
        native_dtype: DtypeCode::Nvfp4,
        accuracy_mode: AccuracyMode::StrictBitwise,
        bitwise_strict: true,
        m_rows: bm as u32,
        k_cols: bk as u32,
        num_experts: 1,
        disabled_dtypes: DisabledDtypesMask(0),
        ..Default::default()
    };
    let enc_fp4 = encode_bitlock_v3(&fp4_spec, &fp4_packed).unwrap();
    let x_b16_vals: Vec<f32> = (0..bk).map(|i| ((i % 9) as f32 - 4.0) * 0.25).collect();
    let x_b16_bytes = encode_f32_to_bytes(&x_b16_vals, LSI4_DTYPE_F32);
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let mut y_fp4 = vec![0.0f32; bm];
    rt_cpu
        .exec_linear_desc(
            &enc_fp4.desc,
            enc_fp4.payload.as_ptr() as *const c_void,
            enc_fp4.payload.len(),
            None,
            x_b16_bytes.as_ptr() as *const c_void,
            y_fp4.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            1,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    let ref_fp4 = cpu_fp64_reference_any_dtype_gemm(
        &fp4_packed, None, None, None, None, &x_b16_bytes, 1.0, 1.0, bm, 1, bk, LSI4_DTYPE_NVFP4,
        LSI4_DTYPE_F32, 0, 0, 0, 0, 16, 1, false, false,
    );
    for r in 0..bm {
        assert!(
            (y_fp4[r] as f64 - ref_fp4[r]).abs() < 1e-4,
            "blk16 Nvfp4 mismatch row={}: {} vs {}",
            r,
            y_fp4[r],
            ref_fp4[r]
        );
    }

    // 2) Float BF16 sparse-zero mixed with dense under `--disable-fp4 --disable-int8 --disable-fp8`
    let mut mix_bf16_vals = vec![0.0f32; bm * bk];
    for r in 0..bm {
        for q in 0..(bk / 16) {
            if (r + q) % 2 == 0 {
                mix_bf16_vals[r * bk + q * 16 + 1] = 1.5;
                mix_bf16_vals[r * bk + q * 16 + 5] = -2.0;
            } else if r % 3 == 0 {
                for j in 0..16 {
                    mix_bf16_vals[r * bk + q * 16 + j] = ((r + j) as f32) * 0.25 + 0.125;
                }
            }
        }
    }
    let mix_bf16_bytes = encode_f32_to_bytes(&mix_bf16_vals, LSI4_DTYPE_BF16);
    let mix_mask = DisabledDtypesMask::FP4 | DisabledDtypesMask::INT8 | DisabledDtypesMask::FP8;
    let mix_spec = BitLockV3EncodeSpec {
        role: TensorRole::LinearWeight2D,
        native_dtype: DtypeCode::BF16,
        accuracy_mode: AccuracyMode::StrictBitwise,
        bitwise_strict: true,
        m_rows: bm as u32,
        k_cols: bk as u32,
        num_experts: 1,
        disabled_dtypes: DisabledDtypesMask(mix_mask),
        ..Default::default()
    };
    let enc_mix = encode_bitlock_v3(&mix_spec, &mix_bf16_bytes).unwrap();
    let rt_mix = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        disabled_dtypes_mask: mix_mask,
        honor_env: 0,
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let mut y_mix = vec![0.0f32; bm];
    rt_mix
        .exec_linear_desc(
            &enc_mix.desc,
            enc_mix.payload.as_ptr() as *const c_void,
            enc_mix.payload.len(),
            None,
            x_b16_bytes.as_ptr() as *const c_void,
            y_mix.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            1,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    let ref_mix = cpu_fp64_reference_any_dtype_gemm(
        &mix_bf16_bytes, None, None, None, None, &x_b16_bytes, 1.0, 1.0, bm, 1, bk,
        LSI4_DTYPE_BF16, LSI4_DTYPE_F32, 0, 0, 0, 0, 16, 1, false, false,
    );
    for r in 0..bm {
        assert!(
            (y_mix[r] as f64 - ref_mix[r]).abs() < 1e-4,
            "blk16 BF16 mixed mismatch row={}: {} vs {}",
            r,
            y_mix[r],
            ref_mix[r]
        );
    }
}

/// Verify bit-exact `64`-bit float (`DtypeCode::F64`) `12`-byte Compressed Sparse Row (`ENC_BLOCK_CSR_PATCH`,
/// `elem_dtype == LSI4_DTYPE_F64`) outlier encoding/decoding and `F64` companion scales (`1.0 + 2^-40`)
/// achieve `0`-ULP exactness across `decode_bitlock_v3`, `dequant_desc`, `exec_linear_desc`, `exec_embed_desc`,
/// and `exec_lm_head_funnel_desc`.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `encode_bitlock_v3`, `parse_v3_payload_directory`, `decode_bitlock_v3`, `Lsi4Runtime::{dequant_desc,
/// exec_linear_desc, exec_embed_desc, exec_lm_head_funnel_desc}`, `cpu_fp64_reference_any_dtype_gemm`.
#[test]
fn test_f64_12byte_csr_outlier_and_companion_scale_zero_ulp_parity() {
    let m = 16usize;
    let k = 64usize;
    let n = 2usize;
    let outlier_a = 1.0f64 + 2.0f64.powi(-40);
    let outlier_b = -3.0f64 + 2.0f64.powi(-45);

    let mut w_f64 = vec![0.0f64; m * k];
    for r in 0..m {
        for c in 0..k {
            let idx = r * k + c;
            w_f64[idx] = if c == (r * 3 + 5) % k {
                if (r & 1) == 0 {
                    outlier_a + (r as f64) * 2.0f64.powi(-44)
                } else {
                    outlier_b - (r as f64) * 2.0f64.powi(-46)
                }
            } else if (r, c) == (7, 42) {
                -0.0f64
            } else {
                (((idx * 7 + 3) % 9) as f64 - 4.0) * 0.25
            };
        }
    }
    let mut raw_w_bytes = Vec::with_capacity(m * k * 8);
    for &v in &w_f64 {
        raw_w_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let enc = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::F64,
            role: TensorRole::LinearWeight2D,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &raw_w_bytes,
    )
    .unwrap();
    assert!(
        enc.payload.len() < raw_w_bytes.len(),
        "expected F64 swizzled + 12-byte CSR payload ({}) < native ({})",
        enc.payload.len(),
        raw_w_bytes.len()
    );

    let (_, entries) = parse_v3_payload_directory(&enc.payload).unwrap();
    let csr_entry = entries
        .iter()
        .find(|e| (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 && e.encoding == ENC_BLOCK_CSR_PATCH)
        .expect("expected 12-byte F64 CSR patch plane");
    assert_eq!(csr_entry.elem_dtype, LSI4_DTYPE_F64);
    assert_eq!(csr_patch_record_bytes(csr_entry.elem_dtype), 12);
    assert_eq!(csr_entry.byte_len_u32 % 12, 0);

    let mut decoded_raw = Vec::new();
    decode_bitlock_v3(&enc.desc, &enc.payload, &mut decoded_raw).unwrap();
    assert_eq!(decoded_raw, raw_w_bytes, "F64 12-byte CSR codec roundtrip must be 0-bit exact");

    let row_scales_f64: Vec<f64> = (0..m)
        .map(|r| (1.0f64 + 2.0f64.powi(-40)) + (r as f64) * 2.0f64.powi(-43))
        .collect();
    let mut row_scale_bytes = Vec::with_capacity(m * 8);
    for &s in &row_scales_f64 {
        row_scale_bytes.extend_from_slice(&s.to_le_bytes());
    }

    let mut aux = Lsi4AuxTensors::default();
    aux.scale_dtype = LSI4_DTYPE_F64;
    aux.scale_kind = LSI4_SCALE_PER_ROW;
    aux.scale_rows = m as u32;
    aux.scale_cols = 1;
    aux.weight_scale_ptr = row_scale_bytes.as_ptr() as *const c_void;

    let rt = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();

    // 1. Dequantize with F64 companion scale -> 0 ULP.
    let mut deq_bytes = vec![0u8; m * k * 8];
    rt.dequant_desc(
        &enc.desc,
        enc.payload.as_ptr() as *const c_void,
        enc.payload.len(),
        Some(&aux),
        deq_bytes.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_F64,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
    )
    .unwrap();
    for r in 0..m {
        for c in 0..k {
            let idx = r * k + c;
            let got = f64::from_le_bytes(deq_bytes[idx * 8..(idx + 1) * 8].try_into().unwrap());
            let exp = w_f64[idx] * row_scales_f64[r];
            assert_eq!(got.to_bits(), exp.to_bits(), "F64 dequant mismatch at ({}, {})", r, c);
        }
    }

    // 2. Linear + Funnel execution in F64 -> 0 ULP vs pure-scalar F64 oracle.
    let x_f64: Vec<f64> = (0..(n * k))
        .map(|i| ((i % 11) as f64 - 5.0) * 0.125 + 2.0f64.powi(-38))
        .collect();
    let mut x_bytes = Vec::with_capacity(n * k * 8);
    for &v in &x_f64 {
        x_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut y_lin = vec![0u8; n * m * 8];
    rt.exec_linear_desc(
        &enc.desc,
        enc.payload.as_ptr() as *const c_void,
        enc.payload.len(),
        Some(&aux),
        x_bytes.as_ptr() as *const c_void,
        y_lin.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_F64,
        LSI4_DTYPE_F64,
        n as u32,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
    )
    .unwrap();

    let ref_f64 = cpu_fp64_reference_any_dtype_gemm(
        &raw_w_bytes,
        Some(&row_scale_bytes),
        None,
        None,
        None,
        &x_bytes,
        1.0,
        1.0,
        m,
        n,
        k,
        LSI4_DTYPE_F64,
        LSI4_DTYPE_F64,
        LSI4_DTYPE_F64,
        0,
        0,
        LSI4_SCALE_PER_ROW as u32,
        k,
        1,
        false,
        false,
    );
    for i in 0..(n * m) {
        let got = f64::from_le_bytes(y_lin[i * 8..(i + 1) * 8].try_into().unwrap());
        assert_eq!(
            got.to_bits(),
            ref_f64[i].to_bits(),
            "F64 12-byte CSR linear 0-ULP mismatch at {}: got={} ref={}",
            i,
            got,
            ref_f64[i]
        );
    }

    // Two-Plane ExactFunnel F64 execution with F64 scalar companion scale -> 0 ULP.
    let enc_funnel = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::F64,
            role: TensorRole::EmbedOrTiedLmHead,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            tied_embed_lm_head: true,
            ..Default::default()
        },
        &raw_w_bytes,
    )
    .unwrap();
    let scalar_f64 = 1.0f64 + 2.0f64.powi(-40);
    let scalar_f64_b = scalar_f64.to_le_bytes();
    let mut aux_sc = Lsi4AuxTensors::default();
    aux_sc.scale_dtype = LSI4_DTYPE_F64;
    aux_sc.scale_kind = LSI4_SCALE_SCALAR;
    aux_sc.scale_rows = 1;
    aux_sc.scale_cols = 1;
    aux_sc.weight_scale_ptr = scalar_f64_b.as_ptr() as *const c_void;

    let mut y_fun = vec![0u8; n * m * 8];
    let mut surv = 0u64;
    rt.exec_lm_head_funnel_desc(
        &enc_funnel.desc,
        enc_funnel.payload.as_ptr() as *const c_void,
        enc_funnel.payload.len(),
        Some(&aux_sc),
        x_bytes.as_ptr() as *const c_void,
        y_fun.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_F64,
        LSI4_DTYPE_F64,
        n as u32,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
        Some(&mut surv),
    )
    .unwrap();
    let ref_fun = cpu_fp64_reference_any_dtype_gemm(
        &raw_w_bytes,
        None,
        None,
        None,
        None,
        &x_bytes,
        scalar_f64,
        1.0,
        m,
        n,
        k,
        LSI4_DTYPE_F64,
        LSI4_DTYPE_F64,
        0,
        0,
        0,
        0,
        k,
        1,
        false,
        false,
    );
    for col in 0..n {
        let mut best_r = 0usize;
        for r in 1..m {
            if ref_fun[col * m + r] > ref_fun[col * m + best_r] {
                best_r = r;
            }
        }
        let got_top = f64::from_le_bytes(
            y_fun[(col * m + best_r) * 8..(col * m + best_r + 1) * 8]
                .try_into()
                .unwrap(),
        );
        assert_eq!(
            got_top.to_bits(),
            ref_fun[col * m + best_r].to_bits(),
            "F64 ExactFunnel Top-1 logit must be 0-ULP exact with F64 scalar companion"
        );
    }

    // 3. Embed gather on 12-byte F64 CSR payload -> 0 ULP.
    let ids: [i64; 3] = [0, 3, 7];
    let mut emb_out = vec![0u8; ids.len() * k * 8];
    rt.exec_embed_desc(
        &enc.desc,
        enc.payload.as_ptr() as *const c_void,
        enc.payload.len(),
        Some(&aux),
        ids.as_ptr() as *const c_void,
        LSI4_DTYPE_I64,
        emb_out.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_F64,
        ids.len() as u32,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
    )
    .unwrap();
    for (ti, &rid) in ids.iter().enumerate() {
        let r = rid as usize;
        for c in 0..k {
            let got = f64::from_le_bytes(
                emb_out[(ti * k + c) * 8..(ti * k + c + 1) * 8]
                    .try_into()
                    .unwrap(),
            );
            let exp = w_f64[r * k + c] * row_scales_f64[r];
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "F64 12-byte CSR embed gather mismatch at tok={} col={}",
                ti,
                c
            );
        }
    }
}

/// Verify Phase 3C.1 live RDNA 4 (`gfx1201` `wave32`) pure-integer activation slicers and
/// pure-integer `i32` `H_64` (`exp_x -= 3`) / `K_16` (`C_4 x C_4`, `exp_x -= 2`) transforms:
///   1. `BFP16` `2`-limb slicing on `BF16` and `FP16` (including subnormals, `-0.0`, and all-ones
///      mantissa rounding guards) with `b0 == 0`, `n1 == 0`, `n0 == 0`, exact `i32` `sum_x16[0..3]`,
///      and exact signed `i16` `exp_x` in `FLAGS_WORD[31:16]`.
///   2. `BFP24` `3`-limb slicing exclusively on `FP32` (normals, subnormals `2^-149`, and `0x3FFFFFFF`
///      all-ones `23`-bit mantissa overflow guard) with exact `i32` `sum_x16[0..3]` and `i16` `exp_x`.
///   3. `1`-limb `i8` slicing on `W8A8` `INT8` (including `-128`) and `NVFP4` (`2 * E2M1` across all
///      `16` nibbles `0x0..=0xF`), plus pure-integer `FP8` (`E4M3`, `E5M2`) and `UE4M3` lifting.
///   4. `NaN` / `+-Inf` / `-0.0` sanitization (`FLAGS_WORD` nonfinite bit `2` set, finite lanes and
///      `sum_x16` uncorrupted, standalone `H_64` propagating quiet `NaN`).
///   5. Pure-integer `H_64` and `K_16` live `gfx1201` parity against the exact CPU rational / multi-
///      window oracle (`forward_h64_block_exact`, `kronecker16_c4xc4_forward_f64`), including a
///      `60`-octave top-window cancellation block (`+1.0, -1.0, +2^-60`) and `N = 1` / `N = 32`
///      end-to-end `GPTQ` + `NVFP4` Matrix-Core GEMM parity.
#[test]
fn test_phase_3c1_rdna4_pure_int_activation_slicers_and_h64_k16_parity() {
    use lsi4::codec::orthogonal_transforms::{
        block64_rademacher_signs, forward_h64_block_exact, kronecker16_c4xc4_forward_f64,
    };
    use lsi4::common::dtypes::{LSI4_DTYPE_I8, LSI4_DTYPE_UE4M3};
    use lsi4::common::float_formats::{
        bf16_to_f64, e2m1_nib_to_f32, f16_bits_to_f64, f32_to_bf16_bits_rne_nan_safe,
        f32_to_f16_bits_rne_safe, f8e4m3_to_f32, f8e5m2_to_f32, ue4m3_to_f32,
    };
    use lsi4::common::gpu_abi_layout::RuntimeIntPrecisionTier;
    use lsi4::gpu_hip::HipBackend;

    const ACT_QUANT_K16_ANCHOR_BIT: u32 = HipBackend::ACT_QUANT_K16_ANCHOR_BIT;
    const ACT_VIEW_BOTH: u8 = HipBackend::ACT_VIEW_BOTH;
    const RDNA4_ACT_TILE_STRIDE_WORDS: usize = HipBackend::RDNA4_ACT_TILE_STRIDE_WORDS;
    const RDNA4_ACT_IU8_B2_OFF: usize = HipBackend::RDNA4_ACT_IU8_B2_OFF;
    const RDNA4_ACT_IU8_B1_OFF: usize = HipBackend::RDNA4_ACT_IU8_B1_OFF;
    const RDNA4_ACT_IU8_B0_OFF: usize = HipBackend::RDNA4_ACT_IU8_B0_OFF;
    const RDNA4_ACT_IU4_N5_OFF: usize = HipBackend::RDNA4_ACT_IU4_N5_OFF;
    const RDNA4_ACT_IU4_N4_OFF: usize = HipBackend::RDNA4_ACT_IU4_N4_OFF;
    const RDNA4_ACT_IU4_N3_OFF: usize = HipBackend::RDNA4_ACT_IU4_N3_OFF;
    const RDNA4_ACT_IU4_N2_OFF: usize = HipBackend::RDNA4_ACT_IU4_N2_OFF;
    const RDNA4_ACT_IU4_N1_OFF: usize = HipBackend::RDNA4_ACT_IU4_N1_OFF;
    const RDNA4_ACT_IU4_N0_OFF: usize = HipBackend::RDNA4_ACT_IU4_N0_OFF;
    const RDNA4_ACT_SCALE_X24_WORD: usize = HipBackend::RDNA4_ACT_SCALE_X24_WORD;
    const RDNA4_ACT_SCALE_X16_WORD: usize = HipBackend::RDNA4_ACT_SCALE_X16_WORD;
    const RDNA4_ACT_MAX_ABS_BITS_WORD: usize = HipBackend::RDNA4_ACT_MAX_ABS_BITS_WORD;
    const RDNA4_ACT_FLAGS_WORD: usize = HipBackend::RDNA4_ACT_FLAGS_WORD;
    const RDNA4_ACT_SUM16_OFF: usize = HipBackend::RDNA4_ACT_SUM16_OFF;
    const RDNA4_ACT_GROUP_SCALE_X16_OFF: usize = HipBackend::RDNA4_ACT_GROUP_SCALE_X16_OFF;
    const TRANSFORM_FWHT64: u8 = TransformKind::Wht64Dyadic as u8;
    const TRANSFORM_KRONECKER16_C4X4: u8 = TransformKind::Kronecker16C4xC4 as u8;

    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let _ = gpu_is_idle();
    let hip = HipBackend::new().expect("HIP GPU backend must initialize on gfx1201 host");
    if !hip.is_rdna4() {
        return;
    }

    let run_slicer_1blk = |raw_x: &[u8], act_dtype: u8, tk_enc: u32, need_h64: bool, seed: u64| -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let d_x = hip.upload_bytes(raw_x).unwrap();
        let tile_bytes = RDNA4_ACT_TILE_STRIDE_WORDS * 4;
        let zeros_tile = vec![0u8; tile_bytes];
        let zeros_xf = vec![0u8; 64 * 4];
        let d_nat = hip.upload_bytes(&zeros_tile).unwrap();
        let d_h64 = hip.upload_bytes(&zeros_tile).unwrap();
        let d_xf32 = hip.upload_bytes(&zeros_xf).unwrap();

        hip.launch_h64_quant_act_tiles(
            d_x.as_raw_ptr() as *const c_void,
            std::ptr::null(),
            std::ptr::null(),
            seed,
            d_nat.as_raw_ptr(),
            if need_h64 { d_h64.as_raw_ptr() } else { std::ptr::null_mut() },
            if need_h64 { d_xf32.as_raw_ptr() } else { std::ptr::null_mut() },
            1.0,
            1,
            64,
            act_dtype as u32,
            tk_enc,
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.device_synchronize().unwrap();

        let mut nat_u32 = vec![0u32; RDNA4_ACT_TILE_STRIDE_WORDS];
        let mut h64_u32 = vec![0u32; RDNA4_ACT_TILE_STRIDE_WORDS];
        let mut xf_u32 = vec![0u32; 64];
        hip.download_bytes_async(
            bytemuck::cast_slice_mut(&mut nat_u32),
            d_nat.as_raw_ptr() as *const c_void,
            std::ptr::null_mut(),
        )
        .unwrap();
        if need_h64 {
            hip.download_bytes_async(
                bytemuck::cast_slice_mut(&mut h64_u32),
                d_h64.as_raw_ptr() as *const c_void,
                std::ptr::null_mut(),
            )
            .unwrap();
            hip.download_bytes_async(
                bytemuck::cast_slice_mut(&mut xf_u32),
                d_xf32.as_raw_ptr() as *const c_void,
                std::ptr::null_mut(),
            )
            .unwrap();
        }
        hip.device_synchronize().unwrap();
        (nat_u32, h64_u32, xf_u32)
    };

    let unpack_iu8_q24 = |rec: &[u32]| -> [i32; 64] {
        let mut out = [0i32; 64];
        for lane in 0..16usize {
            let b2w = rec[RDNA4_ACT_IU8_B2_OFF + lane];
            let b1w = rec[RDNA4_ACT_IU8_B1_OFF + lane];
            let b0w = rec[RDNA4_ACT_IU8_B0_OFF + lane];
            for j in 0..4usize {
                let sh = j * 8;
                let b2 = (((b2w >> sh) & 0xFF) as u8 as i8) as i32;
                let b1 = ((b1w >> sh) & 0xFF) as i32;
                let b0 = ((b0w >> sh) & 0xFF) as i32;
                out[lane * 4 + j] = (b2 << 16) | (b1 << 8) | b0;
            }
        }
        out
    };

    let unpack_iu4_q24 = |rec: &[u32]| -> [i32; 64] {
        let mut out = [0i32; 64];
        for lane in 0..8usize {
            let n5w = rec[RDNA4_ACT_IU4_N5_OFF + lane];
            let n4w = rec[RDNA4_ACT_IU4_N4_OFF + lane];
            let n3w = rec[RDNA4_ACT_IU4_N3_OFF + lane];
            let n2w = rec[RDNA4_ACT_IU4_N2_OFF + lane];
            let n1w = rec[RDNA4_ACT_IU4_N1_OFF + lane];
            let n0w = rec[RDNA4_ACT_IU4_N0_OFF + lane];
            for j in 0..8usize {
                let sh = j * 4;
                let n5_raw = ((n5w >> sh) & 0xF) as i32;
                let n5 = ((n5_raw ^ 8) - 8) as i32;
                let n4 = ((n4w >> sh) & 0xF) as i32;
                let n3 = ((n3w >> sh) & 0xF) as i32;
                let n2 = ((n2w >> sh) & 0xF) as i32;
                let n1 = ((n1w >> sh) & 0xF) as i32;
                let n0 = ((n0w >> sh) & 0xF) as i32;
                out[lane * 8 + j] = (n5 << 20) | (n4 << 16) | (n3 << 12) | (n2 << 8) | (n1 << 4) | n0;
            }
        }
        out
    };

    let tk_both_nat = ((ACT_VIEW_BOTH as u32) << 9) | ((ACT_VIEW_BOTH as u32) << 11);

    // -------------------------------------------------------------------------
    // 1. BFP16 (2-limb) on BF16 & FP16 (normals, subnormals, -0.0, all-ones guard)
    // -------------------------------------------------------------------------
    let mut bf16_bits = [0u16; 64];
    bf16_bits[0] = 0x3FC0; // +1.5
    bf16_bits[1] = 0xBF40; // -0.75
    bf16_bits[2] = 0x8000; // -0.0 -> canonicalized to 0
    bf16_bits[3] = 0x3FFF; // all-ones 7-bit mantissa 1.9921875
    for k in 4..64 {
        bf16_bits[k] = f32_to_bf16_bits_rne_nan_safe(((k as f32) - 32.0) * 0.03125);
    }
    let bf16_bytes: &[u8] = bytemuck::cast_slice(&bf16_bits);
    let (rec_bf16, _, _) = run_slicer_1blk(bf16_bytes, LSI4_DTYPE_BF16, tk_both_nat, false, 0);
    let flags_bf16 = rec_bf16[RDNA4_ACT_FLAGS_WORD];
    let tier_bf16 = (flags_bf16 >> 4) & 3;
    let exp_x_bf16 = (flags_bf16 as i32) >> 16;
    assert_eq!(
        tier_bf16,
        RuntimeIntPrecisionTier::Bfp24StickyInt128 as u32,
        "BF16 must select zero-tie 3-limb BFP24"
    );
    assert_eq!(
        f32::from_bits(rec_bf16[RDNA4_ACT_SCALE_X24_WORD]),
        2.0_f32.powi(exp_x_bf16),
        "SX24_WORD must match 2^exp_x"
    );
    assert_eq!(
        f32::from_bits(rec_bf16[RDNA4_ACT_SCALE_X16_WORD]),
        2.0_f32.powi(exp_x_bf16 + 8),
        "SX16_WORD must match 2^(exp_x + 8)"
    );
    let q24_bf16_iu8 = unpack_iu8_q24(&rec_bf16);
    let q24_bf16_iu4 = unpack_iu4_q24(&rec_bf16);
    assert_eq!(q24_bf16_iu8, q24_bf16_iu4, "BF16 BFP24 iu8 and iu4 limbs must match bit-for-bit");
    for k in 0..64 {
        assert!((-8_388_607..=8_388_607).contains(&q24_bf16_iu8[k]));
        let recon = (q24_bf16_iu8[k] as f64) * 2.0_f64.powi(exp_x_bf16);
        let orig = if bf16_bits[k] == 0x8000 { 0.0 } else { bf16_to_f64(bf16_bits[k]) };
        assert_eq!(recon, orig, "BF16 BFP24 exact reconstruction mismatch at k={}", k);
    }
    for g in 0..4 {
        let exp_sum: i32 = q24_bf16_iu8[g * 16..(g + 1) * 16].iter().sum();
        assert_eq!(rec_bf16[RDNA4_ACT_SUM16_OFF + g] as i32, exp_sum, "BF16 i32 sum_x16[{}] mismatch", g);
    }

    // Subnormal BF16 & FP16 blocks: exact 0.0 error without f32 scale underflow!
    let mut sub_bf16 = [0u16; 64];
    sub_bf16[0] = 0x0001; // 2^-133 smallest BF16 subnormal
    sub_bf16[1] = 0x807F; // negative max BF16 subnormal
    sub_bf16[17] = 0x0005;
    let (rec_sbf16, _, _) = run_slicer_1blk(bytemuck::cast_slice(&sub_bf16), LSI4_DTYPE_BF16, tk_both_nat, false, 0);
    let exp_sbf16 = (rec_sbf16[RDNA4_ACT_FLAGS_WORD] as i32) >> 16;
    let q_sbf16 = unpack_iu8_q24(&rec_sbf16);
    for k in 0..64 {
        assert_eq!((q_sbf16[k] as f64) * 2.0_f64.powi(exp_sbf16), bf16_to_f64(sub_bf16[k]));
    }

    let mut f16_bits = [0u16; 64];
    f16_bits[0] = 0x0001; // 2^-24 smallest FP16 subnormal
    f16_bits[1] = 0x03FF; // largest FP16 subnormal
    f16_bits[2] = 0x8000; // -0.0
    for k in 3..64 {
        f16_bits[k] = f32_to_f16_bits_rne_safe(((k as f32) - 20.0) * (1.0 / 1024.0));
    }
    let (rec_f16, _, _) = run_slicer_1blk(bytemuck::cast_slice(&f16_bits), LSI4_DTYPE_F16, tk_both_nat, false, 0);
    assert_eq!(
        (rec_f16[RDNA4_ACT_FLAGS_WORD] >> 4) & 3,
        RuntimeIntPrecisionTier::Bfp24StickyInt128 as u32,
        "FP16 (11-bit significand) must promote activation slicing to 3-limb BFP24"
    );
    let exp_f16 = (rec_f16[RDNA4_ACT_FLAGS_WORD] as i32) >> 16;
    let q_f16 = unpack_iu8_q24(&rec_f16);
    for k in 0..64 {
        let orig = if f16_bits[k] == 0x8000 { 0.0 } else { f16_bits_to_f64(f16_bits[k]) };
        assert_eq!((q_f16[k] as f64) * 2.0_f64.powi(exp_f16), orig, "FP16 exact BFP24 slice mismatch at k={}", k);
    }
    // Narrow-octave FP16 block must set b0_nz == 0 so the 3rd Matrix-Core limb is dynamically skipped:
    let narrow_f16: [u16; 64] = core::array::from_fn(|k| f32_to_f16_bits_rne_safe(0.5 + (k as f32) * 0.015625));
    let (rec_nf16, _, _) = run_slicer_1blk(bytemuck::cast_slice(&narrow_f16), LSI4_DTYPE_F16, tk_both_nat, false, 0);
    assert_eq!((rec_nf16[RDNA4_ACT_FLAGS_WORD] >> 8) & 0xF, 0, "Narrow FP16 block must set b0_nz == 0");
    assert_eq!(rec_nf16[RDNA4_ACT_FLAGS_WORD] & 1, 0, "Narrow FP16 block must set any_n10 == 0");

    // -------------------------------------------------------------------------
    // 2. BFP24 (3-limb) exclusively on FP32 (including 0x3FFFFFFF & 2^-149 subnormals)
    // -------------------------------------------------------------------------
    let mut f32_vals = [0.0f32; 64];
    f32_vals[0] = f32::from_bits(0x3FFF_FFFF); // all-ones 23-bit mantissa overflow guard!
    f32_vals[1] = -(1.0f32 + 2.0_f32.powi(-21));
    f32_vals[2] = -0.0f32;
    for k in 3..64 {
        f32_vals[k] = ((k as f32) - 31.0) * 0.015625 + (k as f32) * 2.0_f32.powi(-22);
    }
    let (rec_f32, _, _) = run_slicer_1blk(bytemuck::cast_slice(&f32_vals), LSI4_DTYPE_F32, tk_both_nat, false, 0);
    let flags_f32 = rec_f32[RDNA4_ACT_FLAGS_WORD];
    let exp_f32 = (flags_f32 as i32) >> 16;
    assert_eq!(exp_f32, -21, "0x3FFFFFFF all-ones mantissa must bump BFP24 exp_x to -21");
    assert_eq!((flags_f32 >> 4) & 3, RuntimeIntPrecisionTier::Bfp24StickyInt128 as u32, "FP32 must select 3-limb BFP24");
    let q24_f32 = unpack_iu8_q24(&rec_f32);
    assert_eq!(q24_f32, unpack_iu4_q24(&rec_f32));
    for k in 0..64 {
        assert!((-8_388_607..=8_388_607).contains(&q24_f32[k]), "BFP24 overflow at k={}: {}", k, q24_f32[k]);
        let recon = (q24_f32[k] as f64) * 2.0_f64.powi(exp_f32);
        let err_ulp = ((recon - (f32_vals[k] as f64)) / 2.0_f64.powi(exp_f32)).abs();
        assert!(err_ulp <= 0.5, "BFP24 RNE error > 0.5 quantum at k={}: {} ulp", k, err_ulp);
    }
    for g in 0..4 {
        let exp_sum: i32 = q24_f32[g * 16..(g + 1) * 16].iter().sum();
        assert_eq!(rec_f32[RDNA4_ACT_SUM16_OFF + g] as i32, exp_sum, "BFP24 i32 sum_x16[{}] mismatch", g);
    }

    // Subnormal FP32 (3 * 2^-149): exact without underflow!
    let mut sub_f32 = [0u32; 64];
    sub_f32[0] = 3u32; // 3 * 2^-149
    sub_f32[5] = 0x8000_0007u32; // -7 * 2^-149
    let (rec_sf32, _, _) = run_slicer_1blk(bytemuck::cast_slice(&sub_f32), LSI4_DTYPE_F32, tk_both_nat, false, 0);
    let exp_sf32 = (rec_sf32[RDNA4_ACT_FLAGS_WORD] as i32) >> 16;
    let q_sf32 = unpack_iu8_q24(&rec_sf32);
    assert_eq!(exp_sf32, -149);
    assert_eq!(q_sf32[0], 3);
    assert_eq!(q_sf32[5], -7);
    assert_eq!(rec_sf32[RDNA4_ACT_SCALE_X24_WORD], 1u32, "SX24_WORD must equal 2^-149 (0x00000001)");

    // -------------------------------------------------------------------------
    // 3. W8A8 1-limb i8 (INT8 & NVFP4) + Pure-Integer FP8 / UE4M3 Lifting
    // -------------------------------------------------------------------------
    let mut i8_vals = [0i8; 64];
    i8_vals[0] = -128;
    i8_vals[1] = 127;
    i8_vals[2] = -1;
    for k in 3..64 {
        i8_vals[k] = ((k as i32 * 5 - 90).clamp(-128, 127)) as i8;
    }
    let i8_u8: Vec<u8> = i8_vals.iter().map(|&v| v as u8).collect();
    let (rec_i8, _, _) = run_slicer_1blk(&i8_u8, LSI4_DTYPE_I8, tk_both_nat, false, 0);
    let flags_i8 = rec_i8[RDNA4_ACT_FLAGS_WORD];
    assert_eq!((flags_i8 >> 4) & 3, RuntimeIntPrecisionTier::W8A8Int32Int64 as u32);
    assert_eq!((flags_i8 >> 3) & 1, 1, "W8A8 INT8 must set is_single_i8 == 1");
    assert_eq!((flags_i8 as i32) >> 16, 0, "W8A8 INT8 exp_x must be 0");
    let q24_i8 = unpack_iu8_q24(&rec_i8);
    for k in 0..64 {
        assert_eq!(q24_i8[k] & 0xFFFF, 0, "W8A8 INT8 b1 and b0 must be 0");
        assert_eq!(q24_i8[k] >> 16, i8_vals[k] as i32);
    }
    for g in 0..4 {
        let s_ref: i32 = i8_vals[g * 16..(g + 1) * 16].iter().map(|&v| v as i32).sum();
        assert_eq!(rec_i8[RDNA4_ACT_SUM16_OFF + g] as i32, s_ref);
    }

    // NVFP4 (all 16 E2M1 nibbles 0x0..=0xF repeated x4)
    let nvfp4_nibs: Vec<u8> = (0..64u8).map(|k| k & 0xF).collect();
    let nvfp4_packed = pack_4bit(&nvfp4_nibs);
    let (rec_fp4, _, _) = run_slicer_1blk(&nvfp4_packed, LSI4_DTYPE_NVFP4, tk_both_nat, false, 0);
    assert_eq!((rec_fp4[RDNA4_ACT_FLAGS_WORD] >> 4) & 3, RuntimeIntPrecisionTier::W8A8Int32Int64 as u32);
    assert_eq!((rec_fp4[RDNA4_ACT_FLAGS_WORD] as i32) >> 16, -1, "NVFP4 exp_x must be -1 (2 * E2M1)");
    let q24_fp4 = unpack_iu8_q24(&rec_fp4);
    for k in 0..64 {
        let q8 = q24_fp4[k] >> 16;
        let expected_2w = (if nvfp4_nibs[k] == 0x8 { 0.0 } else { e2m1_nib_to_f32(nvfp4_nibs[k]) } * 2.0) as i32;
        assert_eq!(q8, expected_2w, "NVFP4 nibble 0x{:X} mismatch", nvfp4_nibs[k]);
    }

    // FP8_E4M3 (subnormals 1..7 + octave-15 448.0 = 0x7E) & UE4M3 & FP8_E5M2
    let mut f8_bytes = vec![0u8; 64];
    for k in 0..7 {
        f8_bytes[k] = (k + 1) as u8; // subnormals 1..7 * 2^-9
    }
    f8_bytes[7] = 0x80; // -0.0
    f8_bytes[8] = 0x7E; // +448.0
    f8_bytes[9] = 0xFE; // -448.0
    for k in 10..64 {
        f8_bytes[k] = 0x38; // 1.0
    }
    let mut f8_narrow = f8_bytes.clone();
    f8_narrow[8] = 0x40; // 2.0 (within 15 octaves of 2^-9 so BFP16 is 0-error across subnormals + normals!)
    f8_narrow[9] = 0xC4; // -3.0
    let (rec_f8, _, _) = run_slicer_1blk(&f8_narrow, LSI4_DTYPE_F8_E4M3, tk_both_nat, false, 0);
    let exp_f8 = (rec_f8[RDNA4_ACT_FLAGS_WORD] as i32) >> 16;
    let q24_f8 = unpack_iu8_q24(&rec_f8);
    for k in 0..64 {
        let q16 = q24_f8[k] >> 8;
        let orig = if f8_narrow[k] == 0x80 { 0.0 } else { f8e4m3_to_f32(f8_narrow[k]) as f64 };
        assert_eq!((q16 as f64) * 2.0_f64.powi(exp_f8), orig, "FP8_E4M3 exact lift mismatch at k={}", k);
    }

    let mut ue_bytes = vec![0u8; 64];
    ue_bytes[0] = 0x03; // subnormal 3 * 2^-9
    ue_bytes[1] = 0x40; // 2.0
    let (rec_ue, _, _) = run_slicer_1blk(&ue_bytes, LSI4_DTYPE_UE4M3, tk_both_nat, false, 0);
    let exp_ue = (rec_ue[RDNA4_ACT_FLAGS_WORD] as i32) >> 16;
    let q24_ue = unpack_iu8_q24(&rec_ue);
    for k in 0..64 {
        assert_eq!(((q24_ue[k] >> 8) as f64) * 2.0_f64.powi(exp_ue), ue4m3_to_f32(ue_bytes[k]) as f64);
    }

    let mut e5m2_bytes = vec![0u8; 64];
    e5m2_bytes[0] = 0x01; // 2^-16 subnormal
    e5m2_bytes[1] = 0x03; // 3 * 2^-16 subnormal
    e5m2_bytes[2] = 0xB4; // -0.25 (within 14 octaves of 2^-16 so BFP16 is 0.0-error exact!)
    let (rec_e5, _, _) = run_slicer_1blk(&e5m2_bytes, LSI4_DTYPE_F8_E5M2, tk_both_nat, false, 0);
    let exp_e5 = (rec_e5[RDNA4_ACT_FLAGS_WORD] as i32) >> 16;
    let q24_e5 = unpack_iu8_q24(&rec_e5);
    for k in 0..64 {
        let orig = f8e5m2_to_f32(e5m2_bytes[k]) as f64;
        assert_eq!(((q24_e5[k] >> 8) as f64) * 2.0_f64.powi(exp_e5), orig, "FP8_E5M2 exact lift mismatch at k={}", k);
    }

    // -------------------------------------------------------------------------
    // 4. NaN / +-Inf Sanitization (Mixed Finite+NaN & All-Zero+NaN)
    // -------------------------------------------------------------------------
    let mut nan_bf16 = [0u16; 64];
    nan_bf16[0] = 0x3F80; // +1.0
    nan_bf16[5] = 0x7FC1; // NaN -> sanitized to 0 integer contribution, nonfinite flag bit 2 set!
    nan_bf16[9] = 0xFF80; // -Inf -> sanitized to 0 integer contribution, nonfinite flag bit 2 set!
    let (rec_nan, _, xf_nan_h64) = run_slicer_1blk(
        bytemuck::cast_slice(&nan_bf16),
        LSI4_DTYPE_BF16,
        tk_both_nat | (TRANSFORM_FWHT64 as u32),
        true,
        0x1234_5678_9ABC_DEF0,
    );
    assert_ne!(rec_nan[RDNA4_ACT_FLAGS_WORD] & (1 << 2), 0, "NaN/Inf must set nonfinite bit 2");
    assert_eq!(rec_nan[RDNA4_ACT_MAX_ABS_BITS_WORD], 0x7F80_0000);
    let exp_nan = (rec_nan[RDNA4_ACT_FLAGS_WORD] as i32) >> 16;
    let q_nan = unpack_iu8_q24(&rec_nan);
    assert_eq!(
        (q_nan[0] as f64) * 2.0_f64.powi(exp_nan),
        1.0,
        "Finite lane 0 must remain uncorrupted"
    );
    assert_eq!(q_nan[5], 0, "NaN lane must be sanitized to 0 limb");
    assert_eq!(
        rec_nan[RDNA4_ACT_SUM16_OFF] as i32,
        q_nan[0],
        "sum_x16 must not be poisoned by NaN"
    );
    for &u in &xf_nan_h64 {
        assert!(f32::from_bits(u).is_nan(), "Rotated f32 output must propagate qNaN when block contains NaN");
    }

    let mut only_nan_f8 = vec![0u8; 64];
    only_nan_f8[33] = 0x7F; // OCP FP8_E4M3 NaN with all other lanes 0
    let (rec_only_nan, _, _) = run_slicer_1blk(&only_nan_f8, LSI4_DTYPE_F8_E4M3, tk_both_nat, false, 0);
    assert_ne!(rec_only_nan[RDNA4_ACT_FLAGS_WORD] & (1 << 2), 0, "FP8 0x7F NaN must set nonfinite bit 2");

    // -------------------------------------------------------------------------
    // 5. Pure-Integer H_64 (exp_x -= 3) & K_16 (exp_x -= 2) Parity + 60-Octave Cancellation!
    // -------------------------------------------------------------------------
    let seed = 0xCAFE_BABE_DEAD_BEEFu64;
    let sign_bits = block64_rademacher_signs(seed, 0);

    // 5a. 60-octave top-window cancellation in pure-integer H_64:
    // Choose x[0] and x[1] so after Rademacher signs D*x has (+1.0, -1.0, +2^-60, 0, ...),
    // which cancels 1.0 - 1.0 == 0 in lane 0 of H_64 while preserving 2^-60 * 2^-3 = 2^-63!
    let mut cancel_f32 = [0.0f32; 64];
    cancel_f32[0] = if (sign_bits & 1) != 0 { -1.0 } else { 1.0 };
    cancel_f32[1] = if ((sign_bits >> 1) & 1) != 0 { 1.0 } else { -1.0 };
    cancel_f32[2] = if ((sign_bits >> 2) & 1) != 0 { -2.0_f32.powi(-60) } else { 2.0_f32.powi(-60) };
    let mut raw_u64 = [0u64; 64];
    let mut vals_f64 = [0.0f64; 64];
    for k in 0..64 {
        raw_u64[k] = cancel_f32[k].to_bits() as u64;
        vals_f64[k] = cancel_f32[k] as f64;
    }
    let oracle_h64 = forward_h64_block_exact(DtypeCode::F32, &raw_u64, &vals_f64, sign_bits);
    let (_, rec_h64_cancel, xf_cancel) = run_slicer_1blk(
        bytemuck::cast_slice(&cancel_f32),
        LSI4_DTYPE_F32,
        tk_both_nat | (TRANSFORM_FWHT64 as u32),
        true,
        seed,
    );
    assert_eq!(
        xf_cancel[0],
        (oracle_h64[0] as f32).to_bits(),
        "60-octave cancellation lane 0 must preserve exact 2^-63 (got 0x{:08X}, expected 0x{:08X})",
        xf_cancel[0],
        (oracle_h64[0] as f32).to_bits()
    );
    assert_eq!(f32::from_bits(xf_cancel[0]), 2.0_f32.powi(-63));
    for k in 0..64 {
        assert_eq!(xf_cancel[k], (oracle_h64[k] as f32).to_bits(), "H_64 multi-window mismatch at k={}", k);
    }
    assert_eq!((rec_h64_cancel[RDNA4_ACT_FLAGS_WORD] >> 4) & 3, RuntimeIntPrecisionTier::Bfp24StickyInt128 as u32);

    // 5b. Pure-integer K_16 (C_4 x C_4, exp_x -= 2) live gfx1201 0-ULP parity on BF16:
    let mut k16_bf16 = [0u16; 64];
    let mut k16_oracle = [0.0f64; 64];
    for k in 0..64 {
        let v = (((k * 13 + 5) % 31) as f32 - 15.0) * 0.125;
        k16_bf16[k] = f32_to_bf16_bits_rne_nan_safe(v);
        let mut fv = bf16_to_f64(k16_bf16[k]);
        if ((sign_bits >> k) & 1) != 0 {
            fv = -fv;
        }
        k16_oracle[k] = fv;
    }
    for sub in 0..4 {
        let mut blk16 = [0.0f64; 16];
        blk16.copy_from_slice(&k16_oracle[sub * 16..(sub + 1) * 16]);
        kronecker16_c4xc4_forward_f64(&mut blk16);
        k16_oracle[sub * 16..(sub + 1) * 16].copy_from_slice(&blk16);
    }
    let (_, rec_k16, xf_k16) = run_slicer_1blk(
        bytemuck::cast_slice(&k16_bf16),
        LSI4_DTYPE_BF16,
        tk_both_nat | (TRANSFORM_KRONECKER16_C4X4 as u32),
        true,
        seed,
    );
    let exp_k16 = (rec_k16[RDNA4_ACT_FLAGS_WORD] as i32) >> 16;
    let q_k16 = unpack_iu8_q24(&rec_k16);
    for k in 0..64 {
        assert_eq!(xf_k16[k], (k16_oracle[k] as f32).to_bits(), "K_16 transform 0-ULP mismatch at k={}", k);
        assert_eq!(
            (q_k16[k] as f64) * 2.0_f64.powi(exp_k16),
            k16_oracle[k],
            "K_16 BFP24 slice mismatch at k={}",
            k
        );
    }

    // k16_anchor = 1 per-16 sub-block anchoring + explicit W8A8 1-limb i8 override on FP8_E4M3:
    let mut k16_anchor_bf16 = [0u16; 64];
    k16_anchor_bf16[0] = 0x3F80; // sub-block 0: 1.0
    k16_anchor_bf16[16] = f32_to_bf16_bits_rne_nan_safe(2.0_f32.powi(-20)); // sub-block 1: 2^-20 (20 octaves below sub-block 0!)
    let (rec_k16a, _, _) = run_slicer_1blk(
        bytemuck::cast_slice(&k16_anchor_bf16),
        LSI4_DTYPE_BF16,
        tk_both_nat | ACT_QUANT_K16_ANCHOR_BIT,
        false,
        0,
    );
    let q_k16a = unpack_iu8_q24(&rec_k16a);
    let sx16_g0 = f32::from_bits(rec_k16a[RDNA4_ACT_GROUP_SCALE_X16_OFF + 0]) as f64;
    let sx16_g1 = f32::from_bits(rec_k16a[RDNA4_ACT_GROUP_SCALE_X16_OFF + 1]) as f64;
    assert_eq!((q_k16a[0] as f64) * (sx16_g0 * (1.0 / 256.0)), 1.0);
    assert_eq!(
        (q_k16a[16] as f64) * (sx16_g1 * (1.0 / 256.0)),
        2.0_f64.powi(-20),
        "k16_anchor sub-block 1 must retain exact 2^-20 despite 20-octave gap from sub-block 0"
    );

    let (rec_f8_i8ov, _, _) = run_slicer_1blk(
        &f8_narrow,
        LSI4_DTYPE_F8_E4M3,
        tk_both_nat | HipBackend::ACT_QUANT_PREC_OVERRIDE_W8A8_I8,
        false,
        0,
    );
    assert_eq!((rec_f8_i8ov[RDNA4_ACT_FLAGS_WORD] >> 4) & 3, RuntimeIntPrecisionTier::W8A8Int32Int64 as u32);
    assert_eq!((rec_f8_i8ov[RDNA4_ACT_FLAGS_WORD] >> 3) & 1, 1);

    // -------------------------------------------------------------------------
    // 6. End-to-End Live gfx1201 Matrix-Core GEMM Parity (N=1 Decode & N=32 Prefill)
    //    exercising exact i32 sum_x16 zero-point compensation (GPTQ U4 + BF16 & NVFP4 + BF16)
    // -------------------------------------------------------------------------
    let rt_hip = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        disabled_dtypes_mask: 0,
        honor_env: 0,
        backend_pref: LSI4_BACKEND_HIP,
        ..Default::default()
    }))
    .unwrap();
    let gm = 32usize;
    let gk = 128usize;
    let u4_nibs: Vec<u8> = (0..(gm * gk)).map(|i| ((i * 7 + 3) & 0xF) as u8).collect();
    let u4_packed = pack_4bit(&u4_nibs);
    let sc_cols = gk / 16;
    let sc_bf16_u16: Vec<u16> = (0..(gm * sc_cols))
        .map(|i| f32_to_bf16_bits_rne_nan_safe(0.0625 * (((i % 7) + 1) as f32)))
        .collect();
    let qz_nibs: Vec<u8> = (0..(gm * sc_cols)).map(|i| ((i * 5 + 2) & 0xF) as u8).collect();
    let qz_packed = pack_4bit(&qz_nibs);

    let mut gptq_desc = TensorRuntimeDesc::default();
    gptq_desc.magic_ver = LSI4_DESC_MAGIC_V3;
    gptq_desc.flags = DESC_FLAG_IS_PASSTHROUGH;
    gptq_desc.native_dtype = LSI4_DTYPE_U4_PACKED;
    gptq_desc.m_rows = gm as u32;
    gptq_desc.k_cols = gk as u32;
    gptq_desc.post_scale_f32 = 1.0;
    gptq_desc.planes_byte_len = u4_packed.len() as u64;

    let mut gptq_aux = Lsi4AuxTensors::default();
    gptq_aux.scale_dtype = LSI4_DTYPE_BF16;
    gptq_aux.zero_dtype = LSI4_DTYPE_U4_PACKED;
    gptq_aux.scale_kind = LSI4_SCALE_GROUP_WISE;
    gptq_aux.group_size = 16;
    gptq_aux.scale_rows = gm as u32;
    gptq_aux.scale_cols = sc_cols as u32;
    gptq_aux.weight_scale_ptr = sc_bf16_u16.as_ptr() as *const c_void;
    gptq_aux.qzeros_ptr = qz_packed.as_ptr() as *const c_void;

    for &n_tok in &[1usize, 32usize] {
        let x_bf16_u16: Vec<u16> = (0..(n_tok * gk))
            .map(|i| f32_to_bf16_bits_rne_nan_safe((((i * 11 + 7) % 29) as f32 - 14.0) * 0.25))
            .collect();
        let x_bytes: &[u8] = bytemuck::cast_slice(&x_bf16_u16);
        let mut y_gpu = vec![0u8; n_tok * gm * 2];
        rt_hip
            .exec_linear_desc(
                &gptq_desc,
                u4_packed.as_ptr() as *const c_void,
                u4_packed.len(),
                Some(&gptq_aux),
                x_bytes.as_ptr() as *const c_void,
                y_gpu.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        let got_f64 = decode_bytes_to_f64_vec(&y_gpu, n_tok * gm, LSI4_DTYPE_BF16);
        for tok in 0..n_tok {
            for r in 0..gm {
                let mut acc = 0.0f64;
                for c in 0..gk {
                    let g = c / 16;
                    let w_u4 = u4_nibs[r * gk + c] as f64;
                    let zp_u4 = qz_nibs[r * sc_cols + g] as f64;
                    let sc = bf16_to_f64(sc_bf16_u16[r * sc_cols + g]);
                    let xv = bf16_to_f64(x_bf16_u16[tok * gk + c]);
                    acc += (w_u4 - zp_u4) * sc * xv;
                }
                let exp_bf16 = bf16_to_f64(f32_to_bf16_bits_rne_nan_safe(acc as f32));
                assert_eq!(
                    got_f64[tok * gm + r],
                    exp_bf16,
                    "GPTQ BFP16 i32 sum_x16 parity mismatch at n_tok={} tok={} row={}",
                    n_tok,
                    tok,
                    r
                );
            }
        }
    }

    // Also test W4A16 NVFP4 + BF16 end-to-end Matrix-Core parity across N=1 and N=32:
    let nvfp4_w_nibs: Vec<u8> = (0..(gm * gk)).map(|i| ((i * 3 + 1) & 0xF) as u8).collect();
    let nvfp4_w_packed = pack_4bit(&nvfp4_w_nibs);
    let nvfp4_sc_u8: Vec<u8> = (0..(gm * sc_cols)).map(|i| 0x30 + ((i % 9) as u8) * 2).collect();
    let mut nvfp4_desc = TensorRuntimeDesc::default();
    nvfp4_desc.magic_ver = LSI4_DESC_MAGIC_V3;
    nvfp4_desc.flags = DESC_FLAG_IS_PASSTHROUGH;
    nvfp4_desc.native_dtype = LSI4_DTYPE_NVFP4;
    nvfp4_desc.m_rows = gm as u32;
    nvfp4_desc.k_cols = gk as u32;
    nvfp4_desc.post_scale_f32 = 1.0;
    nvfp4_desc.planes_byte_len = nvfp4_w_packed.len() as u64;
    let mut nvfp4_aux = Lsi4AuxTensors::default();
    nvfp4_aux.scale_dtype = LSI4_DTYPE_UE4M3;
    nvfp4_aux.scale_kind = LSI4_SCALE_GROUP_WISE;
    nvfp4_aux.group_size = 16;
    nvfp4_aux.scale_rows = gm as u32;
    nvfp4_aux.scale_cols = sc_cols as u32;
    nvfp4_aux.weight_scale_ptr = nvfp4_sc_u8.as_ptr() as *const c_void;
    for &n_tok in &[1usize, 32usize] {
        let x_bf16_u16: Vec<u16> = (0..(n_tok * gk))
            .map(|i| f32_to_bf16_bits_rne_nan_safe((((i * 9 + 5) % 23) as f32 - 11.0) * 0.125))
            .collect();
        let x_bytes: &[u8] = bytemuck::cast_slice(&x_bf16_u16);
        let mut y_gpu = vec![0u8; n_tok * gm * 2];
        rt_hip
            .exec_linear_desc(
                &nvfp4_desc,
                nvfp4_w_packed.as_ptr() as *const c_void,
                nvfp4_w_packed.len(),
                Some(&nvfp4_aux),
                x_bytes.as_ptr() as *const c_void,
                y_gpu.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        let got_f64 = decode_bytes_to_f64_vec(&y_gpu, n_tok * gm, LSI4_DTYPE_BF16);
        for tok in 0..n_tok {
            for r in 0..gm {
                let mut acc = 0.0f64;
                for c in 0..gk {
                    let nib = nvfp4_w_nibs[r * gk + c];
                    let wv = if nib == 0x8 { 0.0 } else { e2m1_nib_to_f32(nib) as f64 };
                    let sc = ue4m3_to_f32(nvfp4_sc_u8[r * sc_cols + (c / 16)]) as f64;
                    let xv = bf16_to_f64(x_bf16_u16[tok * gk + c]);
                    acc += wv * sc * xv;
                }
                let exp_bf16 = bf16_to_f64(f32_to_bf16_bits_rne_nan_safe(acc as f32));
                assert_eq!(
                    got_f64[tok * gm + r],
                    exp_bf16,
                    "W4A16 NVFP4+BF16 parity mismatch at n_tok={} tok={} row={}",
                    n_tok,
                    tok,
                    r
                );
            }
        }
    }
}

/// Verify Phase 3C.2 RDNA 4 (`gfx1201`) dedicated `< 16`-KB pure-integer Matrix-Core Decode
/// (`N in {1, 8, 16}`) and Prefill (`N in {32, 64}`) kernels across all 21 swizzled subformats
/// (`1..=21`), native in-place `PLANE_ID_GPU_EXEC_META` binding of `subfmt 20` (`BF16` 8-octave
/// + fine-zero skip + `FP16` 5-octave) and `subfmt 21` (`e_top == 0`, `+0.0/-0.0`, `BF16`
/// subnormals `1 <= e_top <= 14`, and 15-octave normals), `FP32` `128`-bit (`2 x u64`)
/// superaccumulation (`subfmt 13, 15, 17, 18`), mixed multi-family single-tensor payloads,
/// unaligned `[16 x 64]` boundary tiles (`1x17`, `7x65`, `17x96`, `33x130`), and scaled native
/// float `hipBLASLt` routing against the `896`-bit Kulisch rational `Q -> RNE` CPU oracle.
#[test]
fn test_phase_3c2_rdna4_16kb_direct_dyadic_subfmt_1_to_21_and_boundary_tiles() {
    use lsi4::backends::cpu::rational_oracle::cpu_dyadic_rational_rne_gemm;
    use lsi4::common::dtypes::{LSI4_DTYPE_AUTO, LSI4_DTYPE_I8};
    use lsi4::common::float_formats::f32_to_bf16_bits_rne_nan_safe;
    use lsi4::common::gpu_abi_layout::{
        DESC_FLAG_USE_24BIT_ACT_LOW, ENC_SWIZZLED_INT8, LSI4_MEM_HIP_DATA_HOST_DESC,
        PLANE_FLAG_SWIZZLED_EVEN_ODD, PLANE_ID_GPU_EXEC_META, TILE_SCALE_BF16_16,
        TILE_SCALE_BF16_PAIR_16, TILE_SCALE_EXP8_16, TILE_SCALE_F32_16, TILE_SCALE_F32_AFFINE_16,
        TILE_SCALE_NONE, TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4, TILE_SUBFMT_DYADIC_EXPDELTA_INT8,
        TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4, TILE_SUBFMT_SPLIT4_28B_INT8_INT4, V3_TILE_PLANE_MAGIC,
    };
    use lsi4::codec::{
        parse_swizzled_tile_plane_header, v3_plane_slice, SwizzledTilePlaneHeader,
    };

    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        gpu_is_idle(),
        "GPU busy_percent > 20% — wait for queue idleness before live GPU test"
    );

    let rt_hip = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        disabled_dtypes_mask: 0,
        honor_env: 0,
        backend_pref: LSI4_BACKEND_HIP,
        ..Default::default()
    }))
    .unwrap();
    assert_eq!(rt_hip.active_backend, LSI4_BACKEND_HIP);
    let hip = rt_hip.hip.as_ref().unwrap();
    assert!(hip.is_rdna4());

    // Retain uploaded device weight buffers for the duration of the test (mirroring live model
    // residency) so ROCm's allocator never recycles a freed VRAM pointer into v3_hip_cache across
    // distinct equal-sized subformat test payloads.
    let keep_dev_payloads: std::cell::RefCell<Vec<_>> = std::cell::RefCell::new(Vec::new());

    // Helper verifying exact 0-ULP Kulisch Q -> RNE bit parity on live gfx1201 for
    // exec_linear_plan across requested token counts.
    let verify_kulisch_0ulp = |label: &str,
                               desc: &TensorRuntimeDesc,
                               payload: &[u8],
                               w_exact_bytes: &[u8],
                               w_exact_dt: u8,
                               cases: &[(u8, u8, &[usize])],
                               expect_in_place_meta: bool| {
        let m = desc.m_rows as usize;
        let k = desc.k_cols as usize;
        let d_pay = hip.upload_bytes(payload).unwrap();
        let d_pay_ptr = d_pay.as_raw_ptr();
        keep_dev_payloads.borrow_mut().push(d_pay);
        hip.device_synchronize().unwrap();
        rt_hip.reset_telemetry();

        let plan = rt_hip
            .create_linear_plan(
                desc,
                d_pay_ptr,
                payload.len(),
                None,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                0,
            )
            .unwrap();
        if expect_in_place_meta {
            assert!(
                rt_hip.exec_meta_in_place_binds() >= 1,
                "{}: expected in-place PLANE_ID_GPU_EXEC_META bind with 0 software transcode",
                label
            );
            assert_eq!(
                rt_hip.hip_malloc_calls(),
                0,
                "{}: in-place plan bind must perform 0 hipMalloc calls",
                label
            );
        }

        for &(act_dt, out_dt, token_counts) in cases {
            let act_elem_b = if act_dt == LSI4_DTYPE_F32 { 4usize } else { 2usize };
            let out_elem_b = if out_dt == LSI4_DTYPE_F32 { 4usize } else { 2usize };

            for &n_tok in token_counts {
                let x_f32: Vec<f32> = (0..(n_tok * k))
                    .map(|i| (((i * 13 + 5) % 17) as f32 - 8.0) * 0.125)
                    .collect();
                let x_bytes = encode_f32_to_bytes(&x_f32, act_dt);
                let ref_bits = cpu_dyadic_rational_rne_gemm(
                    w_exact_bytes,
                    &x_bytes,
                    None,
                    m,
                    n_tok,
                    k,
                    w_exact_dt,
                    act_dt,
                    LSI4_DTYPE_AUTO,
                    out_dt,
                );

                let d_x = hip.upload_bytes(&x_bytes).unwrap();
                let d_y = hip.alloc_bytes((n_tok * m * out_elem_b).max(4)).unwrap();
                rt_hip.reset_telemetry();
                rt_hip
                    .exec_linear_plan(
                        &plan,
                        d_x.as_raw_ptr(),
                        d_y.as_raw_ptr(),
                        act_dt,
                        out_dt,
                        n_tok as u32,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                let tel = rt_hip.get_telemetry();
                assert!(
                    tel.matrix_core_launches >= 1 && tel.scratch_unpack_launches == 0,
                    "{} (n={}): expected Matrix-Core launch with 0 scratch unpacks, got {:?}",
                    label,
                    n_tok,
                    tel
                );
                let mut y_hip = vec![0u8; n_tok * m * out_elem_b];
                hip.download_bytes_async(&mut y_hip, d_y.as_raw_ptr(), std::ptr::null_mut())
                    .unwrap();
                hip.device_synchronize().unwrap();

                for idx in 0..(n_tok * m) {
                    let got_u32 = if out_elem_b == 4 {
                        u32::from_le_bytes(y_hip[idx * 4..idx * 4 + 4].try_into().unwrap())
                    } else {
                        u16::from_le_bytes([y_hip[idx * 2], y_hip[idx * 2 + 1]]) as u32
                    };
                    let exp_u32 = ref_bits[idx];
                    let got_c =
                        if (got_u32 & (if out_elem_b == 4 { 0x7FFF_FFFF } else { 0x7FFF })) == 0 {
                            0
                        } else {
                            got_u32
                        };
                    let exp_c =
                        if (exp_u32 & (if out_elem_b == 4 { 0x7FFF_FFFF } else { 0x7FFF })) == 0 {
                            0
                        } else {
                            exp_u32
                        };
                    assert_eq!(
                        got_c, exp_c,
                        "{} (n={}, act={}, out={}) 0-ULP Q->RNE mismatch at idx={}: got 0x{:08X} vs exp 0x{:08X} (act_b={})",
                        label, n_tok, act_dt, out_dt, idx, got_u32, exp_u32, act_elem_b
                    );
                }
            }
        }
    };

    // -------------------------------------------------------------------------
    // 1. Subfmt 20 (BF16 8-octave + fine-zero skip + FP16 5-octave) & Subfmt 21
    //    (e_top == 0, +0.0/-0.0, BF16 subnormals 1 <= e_top <= 14, 15-octave normals)
    //    across Decode (N = 1, 8, 16) & Prefill (N = 32, 64) with in-place EXEC_META!
    // -------------------------------------------------------------------------
    let m64_s20 = 64usize;
    let m32 = 32usize;
    let k128 = 128usize;
    let k256 = 256usize;
    let mut bf16_s20 = Vec::with_capacity(m64_s20 * k256 * 2);
    for r in 0..m64_s20 {
        for c in 0..k256 {
            let bits: u16 = if r == 3 {
                0x0000 // e_top == 0 all-zero row
            } else if r >= 16 && r < 32 {
                // Entire [16 x 64] tile in top 4 octaves -> u_lo4 == 0 across all 32 lanes (fine-zero skip!)
                let de = (c % 4) as u16;
                let sgn = (((r + c) & 1) as u16) << 15;
                sgn | ((125u16 - de) << 7) | (((r * 11 + c * 3) & 0x7F) as u16)
            } else {
                let de = ((r * 5 + c * 3) % 8) as u16;
                let eff_de = if (c & 3) >= 2 && de >= 4 { de - 4 } else { de };
                let sgn = (((r + c) & 1) as u16) << 15;
                sgn | ((125u16 - eff_de) << 7) | (((r * 17 + c * 13 + 1) & 0x7F) as u16)
            };
            bf16_s20.extend_from_slice(&bits.to_le_bytes());
        }
    }
    let enc_s20 = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: m64_s20 as u32,
            k_cols: k256 as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &bf16_s20,
    )
    .unwrap();
    let (_, ents_s20) = parse_v3_payload_directory(&enc_s20.payload).unwrap();
    assert!(
        ents_s20.iter().any(|e| e.tier_id == PLANE_ID_GPU_EXEC_META),
        "subfmt 20 [64x256] payload must carry 256B-aligned PLANE_ID_GPU_EXEC_META"
    );
    let sh_s20 = parse_swizzled_tile_plane_header(
        v3_plane_slice(
            &enc_s20.payload,
            ents_s20
                .iter()
                .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
                .unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(sh_s20.subfmt, TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4);
    assert_eq!(sh_s20.scale_fmt, TILE_SCALE_EXP8_16);
    verify_kulisch_0ulp(
        "subfmt20_bf16_8oct",
        &enc_s20.desc,
        &enc_s20.payload,
        &bf16_s20,
        enc_s20.desc.native_dtype,
        &[
            (LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, &[1, 8, 16, 32, 64][..]),
            (LSI4_DTYPE_BF16, LSI4_DTYPE_F32, &[1, 32][..]),
        ],
        true,
    );

    // FP16 5-octave subfmt 20:
    let mut f16_s20 = Vec::with_capacity(m64_s20 * k256 * 2);
    for r in 0..m64_s20 {
        for c in 0..k256 {
            let de = ((c & 3) + 1).min(4) as u16;
            let exp = 15u16 - de;
            let mant: u16 = if (c & 3) < 2 {
                0x2B5 ^ (((r * 7 + c) as u16) & 0x3FF)
            } else {
                (0x2B0 ^ (((r * 5 + c) as u16) & 0x3F0)) & 0x3F0
            };
            let sgn = (((r + c) & 1) as u16) << 15;
            f16_s20.extend_from_slice(&(sgn | (exp << 10) | (mant & 0x3FF)).to_le_bytes());
        }
    }
    let enc_f16_s20 = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::F16,
            activation_dtype: LSI4_DTYPE_F16,
            role: TensorRole::LinearWeight2D,
            m_rows: m64_s20 as u32,
            k_cols: k256 as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &f16_s20,
    )
    .unwrap();
    verify_kulisch_0ulp(
        "subfmt20_f16_5oct",
        &enc_f16_s20.desc,
        &enc_f16_s20.payload,
        &f16_s20,
        enc_f16_s20.desc.native_dtype,
        &[(LSI4_DTYPE_F16, LSI4_DTYPE_F16, &[1, 16, 32][..])],
        true,
    );

    // Subfmt 21 with e_top == 0, +0.0 / -0.0, BF16 subnormals (1 <= e_top <= 14), and 15-octave normals:
    let mut bf16_s21 = Vec::with_capacity(m32 * k128 * 2);
    for r in 0..m32 {
        for c in 0..k128 {
            let bits: u16 = if r == 0 {
                if c == 5 { 0x8000 } else { 0x0000 } // e_top == 0 + signed zero -0.0
            } else if r == 1 {
                // Pure BF16 subnormals (e_top == 1, sh_nib == 2 > e_top)
                let sgn = (((c * 3) & 1) as u16) << 15;
                sgn | (((c * 5 + 1) % 128) as u16)
            } else if r == 2 {
                // Mixed BF16 subnormals + low normals (1 <= e_top <= 12, sh_nib == e_top + 1)
                let sgn = ((c & 1) as u16) << 15;
                if c % 3 == 0 {
                    sgn | (((c * 7 + 3) % 127 + 1) as u16)
                } else {
                    sgn | ((((c % 12) + 1) as u16) << 7) | (((c * 11) & 0x7F) as u16)
                }
            } else if c == 11 {
                0x8000 // -0.0 inside active normal row (sh_nib == 0)
            } else if c == 12 {
                0x0000 // +0.0 inside active normal row (sh_nib == 0)
            } else {
                let de = ((r * 3 + c * 5) % 15) as u16;
                let sgn = (((r + c) & 1) as u16) << 15;
                sgn | ((126u16 - de) << 7) | (((r * 19 + c * 7) & 0x7F) as u16)
            };
            bf16_s21.extend_from_slice(&bits.to_le_bytes());
        }
    }
    let enc_s21 = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: m32 as u32,
            k_cols: k128 as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            disabled_dtypes: DisabledDtypesMask(DisabledDtypesMask::INT4),
            ..Default::default()
        },
        &bf16_s21,
    )
    .unwrap();
    let (_, ents_s21) = parse_v3_payload_directory(&enc_s21.payload).unwrap();
    let sh_s21 = parse_swizzled_tile_plane_header(
        v3_plane_slice(
            &enc_s21.payload,
            ents_s21
                .iter()
                .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
                .unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(sh_s21.subfmt, TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4);
    verify_kulisch_0ulp(
        "subfmt21_bf16_subnormals_and_15oct",
        &enc_s21.desc,
        &enc_s21.payload,
        &bf16_s21,
        enc_s21.desc.native_dtype,
        &[(LSI4_DTYPE_BF16, LSI4_DTYPE_F32, &[1, 8, 16, 32, 64][..])],
        true,
    );

    // -------------------------------------------------------------------------
    // 2. FP32 128-Bit (2 x u64) StickySuperAccI128 Direct (subfmt 15, 13, 17)
    //    & 5-Limb Dyadic (subfmt 18) Parity Across Decode & Prefill
    // -------------------------------------------------------------------------
    let mut f32_s15 = Vec::with_capacity(m64_s20 * k256 * 4);
    for r in 0..m64_s20 {
        for c in 0..k256 {
            let de = ((r + c * 3) % 4) as u32;
            let exp = 126u32 - de;
            let mant = ((r as u32).wrapping_mul(0x13_579B) ^ (c as u32).wrapping_mul(0x24_68AC))
                & 0x7F_FFFF;
            let sgn = (((r + c) & 1) as u32) << 31;
            f32_s15.extend_from_slice(&(sgn | (exp << 23) | mant).to_le_bytes());
        }
    }
    let enc_s15 = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::F32,
            activation_dtype: LSI4_DTYPE_F32,
            role: TensorRole::LinearWeight2D,
            m_rows: m64_s20 as u32,
            k_cols: k256 as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &f32_s15,
    )
    .unwrap();
    let (_, ents_s15) = parse_v3_payload_directory(&enc_s15.payload).unwrap();
    let sh_s15 = parse_swizzled_tile_plane_header(
        v3_plane_slice(
            &enc_s15.payload,
            ents_s15
                .iter()
                .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
                .unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(sh_s15.subfmt, TILE_SUBFMT_SPLIT4_28B_INT8_INT4);
    verify_kulisch_0ulp(
        "subfmt15_fp32_u128",
        &enc_s15.desc,
        &enc_s15.payload,
        &f32_s15,
        enc_s15.desc.native_dtype,
        &[(LSI4_DTYPE_F32, LSI4_DTYPE_F32, &[1, 16, 32][..])],
        true,
    );

    // FP32 14-octave dyadic (subfmt = 16, va_slices = 14 -> runtime subfmt 18):
    let mut f32_s18 = Vec::with_capacity(m64_s20 * k256 * 4);
    for r in 0..m64_s20 {
        for c in 0..k256 {
            let de = ((r * 3 + c * 5) % 14) as u32;
            let exp = 126u32 - de;
            let mant = ((r as u32).wrapping_mul(0x31_4159) ^ (c as u32).wrapping_mul(0x27_1828))
                & 0x7F_FFFF;
            let sgn = (((r * 7 + c) & 1) as u32) << 31;
            f32_s18.extend_from_slice(&(sgn | (exp << 23) | mant).to_le_bytes());
        }
    }
    let enc_s18 = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::F32,
            activation_dtype: LSI4_DTYPE_F32,
            role: TensorRole::LinearWeight2D,
            m_rows: m64_s20 as u32,
            k_cols: k256 as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &f32_s18,
    )
    .unwrap();
    let (_, ents_s18) = parse_v3_payload_directory(&enc_s18.payload).unwrap();
    assert!(
        ents_s18.iter().any(|e| e.tier_id == PLANE_ID_GPU_EXEC_META),
        "subfmt 18 [64x256] payload must carry 256B-aligned PLANE_ID_GPU_EXEC_META"
    );
    let sh_s18 = parse_swizzled_tile_plane_header(
        v3_plane_slice(
            &enc_s18.payload,
            ents_s18
                .iter()
                .find(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
                .unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(sh_s18.subfmt, TILE_SUBFMT_DYADIC_EXPDELTA_INT8);
    assert_eq!(sh_s18.weight_slice_count, 14);
    verify_kulisch_0ulp(
        "subfmt18_fp32_dyadic_u128",
        &enc_s18.desc,
        &enc_s18.payload,
        &f32_s18,
        enc_s18.desc.native_dtype,
        &[(LSI4_DTYPE_F32, LSI4_DTYPE_F32, &[1, 16, 32][..])],
        true,
    );

    // -------------------------------------------------------------------------
    // 3. Exhaustive Subfmt 1..=21 Single-Tile [16 x 64] Live gfx1201 Decode & Prefill Sweep
    // -------------------------------------------------------------------------
    let build_single_tile_payload = |logical_id: u8| -> (TensorRuntimeDesc, Vec<u8>, Vec<u8>, u8, u8) {
        let (subfmt, scale_fmt, va_slices, aux_s64, nat_dt, elem_dt): (u8, u8, u8, u8, u8, u8) =
            match logical_id {
                1 => (1, TILE_SCALE_BF16_16, 1, 2, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
                2 => (2, TILE_SCALE_BF16_16, 2, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
                3 => (3, TILE_SCALE_BF16_16, 2, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
                4 => (4, TILE_SCALE_BF16_PAIR_16, 3, 2, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
                5 => (5, TILE_SCALE_BF16_16, 2, 2, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
                6 => (6, TILE_SCALE_BF16_16, 4, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
                7 => (7, TILE_SCALE_BF16_16, 4, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
                8 => (8, TILE_SCALE_NONE, 2, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_NVFP4),
                9 => (9, TILE_SCALE_BF16_16, 5, 2, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
                10 => (10, TILE_SCALE_BF16_16, 6, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
                11 => (11, TILE_SCALE_BF16_16, 6, 2, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
                12 => (12, TILE_SCALE_F32_16, 8, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
                13 => (13, TILE_SCALE_F32_16, 12, 0, LSI4_DTYPE_F32, LSI4_DTYPE_I8),
                14 => (14, TILE_SCALE_F32_AFFINE_16, 2, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
                15 => (15, TILE_SCALE_F32_16, 14, 0, LSI4_DTYPE_F32, LSI4_DTYPE_I8),
                16 => (16, TILE_SCALE_F32_16, 6, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
                17 => (17, TILE_SCALE_F32_16, 16, 0, LSI4_DTYPE_F32, LSI4_DTYPE_I8),
                18 => (16, TILE_SCALE_F32_16, 14, 0, LSI4_DTYPE_F32, LSI4_DTYPE_I8),
                19 => (16, TILE_SCALE_F32_16, 7, 2, LSI4_DTYPE_F16, LSI4_DTYPE_I8),
                20 => (20, TILE_SCALE_EXP8_16, 7, 2, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
                21 => (21, TILE_SCALE_EXP8_16, 6, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
                _ => unreachable!(),
            };
        let va_offset = 256usize;
        let va_len = (va_slices as usize) * 256;
        let aux_offset = va_offset + va_len;
        let aux_len = (aux_s64 as usize) * 64;
        let scale_offset = aux_offset + aux_len;
        let sc_len = match scale_fmt {
            TILE_SCALE_NONE => 0usize,
            TILE_SCALE_BF16_16 => 32usize,
            TILE_SCALE_F32_16 | TILE_SCALE_BF16_PAIR_16 => 64usize,
            TILE_SCALE_F32_AFFINE_16 => 128usize,
            TILE_SCALE_EXP8_16 => 16usize,
            _ => unreachable!(),
        };
        let shdr = SwizzledTilePlaneHeader {
            magic: V3_TILE_PLANE_MAGIC,
            subfmt,
            scale_fmt,
            weight_slice_count: va_slices,
            aux_stride_64: aux_s64,
            tile_count: 1,
            blocks_per_row: 1,
            weight_slice_offset: va_offset as u32,
            scale_offset: scale_offset as u32,
            aux_offset: aux_offset as u32,
            idx_offset: 0,
        };
        let mut pdata = vec![0u8; scale_offset + sc_len];
        pdata[..32].copy_from_slice(bytemuck::bytes_of(&shdr));

        // Populate deterministic exact dyadic payload bytes inside va, aux, and scale.
        let va = &mut pdata[va_offset..va_offset + va_len];
        if logical_id == 16 {
            for i in 0..1024 {
                let edp1 = ((i % 7) + 1) as u16;
                let mant = ((i * 5 + 3) & 0x7F) as u16;
                let sgn = ((i & 1) as u16) << 11;
                let code12 = sgn | (edp1 << 7) | mant;
                va[i] = (code12 & 0xFF) as u8;
                let g = i / 256;
                let rem = i % 256;
                let lane = rem / 8;
                let jb = rem % 8;
                let noff = 1024 + (g >> 1) * 256 + lane * 8 + (g & 1) * 4 + (jb >> 1);
                va[noff] |= (((code12 >> 8) & 0xF) as u8) << ((jb & 1) * 4);
            }
        } else if logical_id == 18 {
            for i in 0..1024 {
                let edp1 = ((i % 9) + 1) as u32;
                let mant = ((i as u32).wrapping_mul(0x12345) & 0x7F_FFFF) as u32;
                let sgn = ((i & 1) as u32) << 27;
                let c28 = sgn | (edp1 << 23) | mant;
                va[i] = (c28 & 0xFF) as u8;
                va[1024 + i] = ((c28 >> 8) & 0xFF) as u8;
                va[2048 + i] = ((c28 >> 16) & 0xFF) as u8;
                let g = i / 256;
                let rem = i % 256;
                let lane = rem / 8;
                let jb = rem % 8;
                let noff = 3072 + (g >> 1) * 256 + lane * 8 + (g & 1) * 4 + (jb >> 1);
                va[noff] |= (((c28 >> 24) & 0xF) as u8) << ((jb & 1) * 4);
            }
        } else if logical_id == 19 {
            for i in 0..1024 {
                let edp1 = ((i % 8) + 1) as u32;
                let mant = ((i * 11 + 7) & 0x3FF) as u32;
                let c14 = (edp1 << 10) | mant;
                va[i] = (c14 & 0xFF) as u8;
                let g = i / 256;
                let rem = i % 256;
                let lane = rem / 8;
                let jb = rem % 8;
                let noff = 1024 + (g >> 1) * 256 + lane * 8 + (g & 1) * 4 + (jb >> 1);
                va[noff] |= (((c14 >> 8) & 0xF) as u8) << ((jb & 1) * 4);
                let coff = 1536 + lane * 8 + (g >> 1) * 4 + ((g & 1) * 2 + (jb >> 2));
                va[coff] |= (((c14 >> 12) & 0x3) as u8) << ((jb & 3) * 2);
            }
        } else if logical_id == 21 {
            for i in 0..1024 {
                va[i] = (((i & 1) << 7) | ((i * 7 + 3) & 0x7F)) as u8;
                let g = i / 256;
                let rem = i % 256;
                let lane = rem / 8;
                let jb = rem % 8;
                let sh = ((i % 6) + 1) as u8;
                let noff = 1024 + (g >> 1) * 256 + lane * 8 + (g & 1) * 4 + (jb >> 1);
                va[noff] |= sh << ((jb & 1) * 4);
            }
        } else if logical_id == 13 || logical_id == 15 || logical_id == 17 {
            // Keep synthetic 24/28/32-bit multi-limb values within exact 24-bit binary32 precision
            // while exercising every byte/nibble limb (including limb 0 and limb 3).
            for i in 0..1024 {
                va[i] = (((i % 15) as i8) - 7) as u8;
            }
            for (i, b) in va[1024..].iter_mut().enumerate() {
                let mask = if logical_id == 17 && i >= 2048 {
                    0xF8usize
                } else {
                    0xFEusize
                };
                *b = ((i * 29 + 8) & mask) as u8;
            }
        } else {
            for (i, b) in va.iter_mut().enumerate() {
                *b = ((i * 37 + 13) & 0x77) as u8;
            }
        }

        const SEL6: [u32; 6] = [0x4, 0x8, 0xC, 0x9, 0xD, 0xE];
        if aux_len == 128 {
            let aux_s = &mut pdata[aux_offset..aux_offset + 128];
            if logical_id == 19 {
                for l in 0..32 {
                    let sgn_w: u32 = 0xA55A_3CC3u32.rotate_left((l % 13) as u32);
                    aux_s[l * 4..l * 4 + 4].copy_from_slice(&sgn_w.to_le_bytes());
                }
            } else if logical_id == 5 || logical_id == 11 {
                for w16 in 0..64 {
                    let mut v16 = 0u16;
                    for q in 0..4 {
                        v16 |= (SEL6[(w16 + q) % 6] as u16) << (q * 4);
                    }
                    aux_s[w16 * 2..w16 * 2 + 2].copy_from_slice(&v16.to_le_bytes());
                }
            } else {
                for l in 0..32 {
                    let mut v32 = 0u32;
                    for q in 0..8 {
                        v32 |= SEL6[(l + q) % 6] << (q * 4);
                    }
                    aux_s[l * 4..l * 4 + 4].copy_from_slice(&v32.to_le_bytes());
                }
            }
        }

        let sc_s = &mut pdata[scale_offset..scale_offset + sc_len];
        match scale_fmt {
            TILE_SCALE_NONE => {}
            TILE_SCALE_BF16_16 => {
                for r in 0..16 {
                    let bf = f32_to_bf16_bits_rne_nan_safe(2.0_f32.powi(-((r % 4) as i32)));
                    sc_s[2 * r..2 * r + 2].copy_from_slice(&bf.to_le_bytes());
                }
            }
            TILE_SCALE_BF16_PAIR_16 => {
                for r in 0..16 {
                    let bh = f32_to_bf16_bits_rne_nan_safe(0.5);
                    let bl = f32_to_bf16_bits_rne_nan_safe(0.0625);
                    sc_s[2 * r..2 * r + 2].copy_from_slice(&bh.to_le_bytes());
                    sc_s[32 + 2 * r..32 + 2 * r + 2].copy_from_slice(&bl.to_le_bytes());
                }
            }
            TILE_SCALE_F32_16 => {
                for r in 0..16 {
                    let bits = if logical_id == 16 {
                        (126u32 - 21u32) << 23
                    } else if logical_id == 18 {
                        (126u32 - 37u32) << 23
                    } else if logical_id == 19 {
                        (15u32 + 91u32) << 23
                    } else {
                        2.0_f32.powi(-16 - ((r % 3) as i32)).to_bits()
                    };
                    sc_s[4 * r..4 * r + 4].copy_from_slice(&bits.to_le_bytes());
                }
            }
            TILE_SCALE_F32_AFFINE_16 => {
                for r in 0..16 {
                    let sc_b = 0.25_f32.to_bits();
                    let zp_b = (((r as i32) - 8) as f32 * 0.125).to_bits();
                    sc_s[4 * r..4 * r + 4].copy_from_slice(&sc_b.to_le_bytes());
                    sc_s[64 + 4 * r..64 + 4 * r + 4].copy_from_slice(&zp_b.to_le_bytes());
                }
            }
            TILE_SCALE_EXP8_16 => {
                for r in 0..16 {
                    sc_s[r] = 126u8 - ((r % 4) as u8);
                }
            }
            _ => unreachable!(),
        }

        let vh = V3PayloadHeader {
            num_planes: 1,
            block_size: 64,
            tag_fmt: 0,
        };
        let ve = V3PlaneEntry {
            tier_id: 5,
            plane_flags: PLANE_FLAG_SWIZZLED_EVEN_ODD,
            elem_dtype: elem_dt,
            encoding: ENC_SWIZZLED_INT8,
            offset_u32: 256,
            byte_len_u32: pdata.len() as u32,
            elem_count: 16 * 64,
        };
        let mut payload = vec![0u8; 256 + pdata.len()];
        payload[0..8].copy_from_slice(bytemuck::bytes_of(&vh));
        payload[8..24].copy_from_slice(bytemuck::bytes_of(&ve));
        payload[256..].copy_from_slice(&pdata);
        let mut desc = TensorRuntimeDesc::default();
        desc.magic_ver = LSI4_DESC_MAGIC_V3;
        desc.native_dtype = nat_dt;
        desc.flags = if nat_dt == LSI4_DTYPE_F32 {
            DESC_FLAG_USE_24BIT_ACT_LOW
        } else {
            0
        };
        desc.m_rows = 16;
        desc.k_cols = 64;
        desc.post_scale_f32 = 1.0;
        desc.planes_byte_len = payload.len() as u64;

        let mut desc_exact = desc;
        desc_exact.native_dtype = LSI4_DTYPE_F32;
        let mut w_exact = Vec::new();
        decode_bitlock_v3(&desc_exact, &payload, &mut w_exact).unwrap();
        let act_dt = nat_dt;
        (desc, payload, w_exact, act_dt, LSI4_DTYPE_F32)
    };

    for logical_id in 1u8..=21u8 {
        let (desc, payload, w_exact, act_dt, out_dt) = build_single_tile_payload(logical_id);
        verify_kulisch_0ulp(
            &format!("exhaust_subfmt_{}", logical_id),
            &desc,
            &payload,
            &w_exact,
            LSI4_DTYPE_F32,
            &[(act_dt, out_dt, &[1, 16, 32][..])],
            false,
        );
    }

    // -------------------------------------------------------------------------
    // 4. Multi-Family Mixed-Bucket Single Tensor (subfmt 20 + subfmt 21 + subfmt 1 + T0 Zero)
    //    with Non-Unit Post-Scale & BF16 Output across Decode (N=1, 16) & Prefill (N=32)
    // -------------------------------------------------------------------------
    let m64 = 64usize;
    let mut mixed_bf16 = vec![0u8; m64 * k128 * 2];
    for r in 0..m64 {
        for c in 0..k128 {
            let bits: u16 = if r < 16 {
                // Rows 0..15: 2-of-4 small integer multiples -> sparse / low-bit tier
                if (c & 3) >= 2 {
                    0
                } else {
                    f32_to_bf16_bits_rne_nan_safe((((r + c) % 7) as f32 - 3.0) * 0.25)
                }
            } else if r < 32 {
                // Rows 16..31: 8-octave BF16 with <= 2 fine lanes/quad -> subfmt 20 (FAM_DIRECT)
                if (c & 3) >= 2 {
                    0
                } else {
                    let de = ((r + c * 3) % 8) as u16;
                    ((126u16 - de) << 7) | (((r * 13 + c * 5 + 1) & 0x7F) as u16)
                }
            } else if r < 48 {
                // Rows 32..47: 14-octave BF16 -> subfmt 21 (FAM_DYADIC)
                let de = ((r * 5 + c * 7) % 14) as u16;
                let sgn = (((r + c) & 1) as u16) << 15;
                sgn | ((126u16 - de) << 7) | (((r * 7 + c * 3) & 0x7F) as u16)
            } else {
                // Rows 48..63: All-zero T0 tiles!
                0
            };
            let o = (r * k128 + c) * 2;
            mixed_bf16[o..o + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    let enc_mixed = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: m64 as u32,
            k_cols: k128 as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &mixed_bf16,
    )
    .unwrap();
    let (_, m_ents) = parse_v3_payload_directory(&enc_mixed.payload).unwrap();
    let swiz_cnt = m_ents
        .iter()
        .filter(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0)
        .count();
    assert!(
        swiz_cnt >= 2,
        "expected >= 2 distinct swizzled subformat buckets in mixed tensor, got {}",
        swiz_cnt
    );
    verify_kulisch_0ulp(
        "mixed_multi_family_buckets",
        &enc_mixed.desc,
        &enc_mixed.payload,
        &mixed_bf16,
        enc_mixed.desc.native_dtype,
        &[(LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, &[1, 16, 32][..])],
        true,
    );

    // -------------------------------------------------------------------------
    // 5. Unaligned [16 x 64] Zero-Padded Boundary Shapes (1x17, 7x65, 17x96, 33x130, 65x260)
    //    + Scaled Speed-Losing Native Float Passthrough on hipBLASLt (0 VALU Fallbacks!)
    // -------------------------------------------------------------------------
    for &(ub_m, ub_k) in &[(1usize, 17usize), (7, 65), (17, 96), (33, 130), (65, 260)] {
        let mut ub_bf16 = Vec::with_capacity(ub_m * ub_k * 2);
        for r in 0..ub_m {
            for c in 0..ub_k {
                let bits: u16 = if (c & 3) >= 2 {
                    0
                } else {
                    let de = ((r * 3 + c * 5) % 6) as u16;
                    let sgn = (((r + c) & 1) as u16) << 15;
                    sgn | ((125u16 - de) << 7) | (((r * 11 + c * 7 + 1) & 0x7F) as u16)
                };
                ub_bf16.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let enc_ub = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: LSI4_DTYPE_BF16,
                role: TensorRole::LinearWeight2D,
                m_rows: ub_m as u32,
                k_cols: ub_k as u32,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                ..Default::default()
            },
            &ub_bf16,
        )
        .unwrap();
        if (enc_ub.desc.flags & DESC_FLAG_IS_PASSTHROUGH) == 0 {
            let (_, ub_ents) = parse_v3_payload_directory(&enc_ub.payload).unwrap();
            let has_meta = ub_ents.iter().any(|e| e.tier_id == PLANE_ID_GPU_EXEC_META);
            if ub_m >= 64 && ub_k >= 256 {
                assert!(has_meta, "boundary_{}x{} must carry PLANE_ID_GPU_EXEC_META", ub_m, ub_k);
            }
            verify_kulisch_0ulp(
                &format!("boundary_{}x{}", ub_m, ub_k),
                &enc_ub.desc,
                &enc_ub.payload,
                &ub_bf16,
                enc_ub.desc.native_dtype,
                &[(LSI4_DTYPE_BF16, LSI4_DTYPE_F32, &[1, 16, 32][..])],
                has_meta,
            );
        }
    }

    // Verify speed-losing native float passthrough with non-unit post_scale_f32 executes on hipBLASLt:
    let mut scaled_nat_desc = TensorRuntimeDesc::default();
    scaled_nat_desc.magic_ver = LSI4_DESC_MAGIC_V3;
    scaled_nat_desc.flags = DESC_FLAG_IS_PASSTHROUGH;
    scaled_nat_desc.native_dtype = LSI4_DTYPE_BF16;
    scaled_nat_desc.m_rows = m64_s20 as u32;
    scaled_nat_desc.k_cols = k256 as u32;
    scaled_nat_desc.post_scale_f32 = 0.375;
    scaled_nat_desc.planes_byte_len = bf16_s20.len() as u64;
    let d_snat = hip.upload_bytes(&bf16_s20).unwrap();
    let x_snat = encode_f32_to_bytes(
        &(0..(4 * k256))
            .map(|i| ((i % 9) as f32 - 4.0) * 0.25)
            .collect::<Vec<f32>>(),
        LSI4_DTYPE_BF16,
    );
    let d_xsnat = hip.upload_bytes(&x_snat).unwrap();
    let d_ysnat = hip.alloc_bytes(4 * m64_s20 * 2).unwrap();
    let plan_snat = rt_hip
        .create_linear_plan(
            &scaled_nat_desc,
            d_snat.as_raw_ptr(),
            bf16_s20.len(),
            None,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            0,
        )
        .unwrap();
    rt_hip.reset_telemetry();
    rt_hip
        .exec_linear_plan(
            &plan_snat,
            d_xsnat.as_raw_ptr(),
            d_ysnat.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            4,
            std::ptr::null_mut(),
        )
        .unwrap();
    let tel_snat = rt_hip.get_telemetry();
    assert!(
        tel_snat.hipblaslt_float_launches >= 1 && tel_snat.scratch_unpack_launches == 0,
        "scaled native float passthrough must execute via hipBLASLt, got {:?}",
        tel_snat
    );
}

/// Verify Phase 3C.3 RDNA 4 (`wave32`) associative dtype-matched sticky `Split-K` (`16`-byte `i64`
/// for `W8A8`/`BF16`/`FP16`/`NVFP4+BF16`/`GPTQ+BF16`; `32`-byte `u128` exclusively for `FP32`),
/// `GPTQ` column-permuted `g_idx` reduction-order parity, single-step `(sig32, exp2)` post-scale RNE
/// (`z = 16,973,823`, `0` double rounding vs `Kulisch896`, `NaN`/`+-Inf`/`-0.0`), and native strided
/// `(y_ptr, row_offset, total_rows)` output (`0` extra `D2D` copies).
#[test]
fn test_phase_3c3_rdna4_sticky_splitk_bit_identity_gptq_order_and_int_epilogue_strided() {
    use lsi4::common::dtypes::{LSI4_DTYPE_AUTO, LSI4_DTYPE_I8, LSI4_DTYPE_UE4M3};
    use lsi4::common::gpu_abi_layout::{
        DESC_FLAG_HAS_QZEROS, DESC_FLAG_HAS_SCALE, LSI4_AUX_MEM_HIP_DEVICE,
        LSI4_MEM_HIP_DATA_HOST_DESC, LSI4_SCALE_PER_BLK16,
    };
    use lsi4::cpu_matmul::cpu_dyadic_rational_rne_gemm;

    let make_linear_spec =
        |dt_code: DtypeCode, acc: AccuracyMode, rows: usize, cols: usize| BitLockV3EncodeSpec {
            role: TensorRole::LinearWeight2D,
            native_dtype: dt_code,
            accuracy_mode: acc,
            m_rows: rows as u32,
            k_cols: cols as u32,
            num_experts: 1,
            disabled_dtypes: DisabledDtypesMask(0),
            tensor_scale_secondary: 1.0,
            post_scale_f32: 1.0,
            ..Default::default()
        };

    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_is_idle() {
        return;
    }
    let Ok(rt_hip) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        disabled_dtypes_mask: 0,
        honor_env: 0,
        backend_pref: LSI4_BACKEND_HIP,
        ..Default::default()
    })) else {
        return;
    };
    let Some(ref hip) = rt_hip.hip else {
        return;
    };
    if !hip.is_rdna4() {
        return;
    }

    struct SplitKResetGuard;
    impl Drop for SplitKResetGuard {
        fn drop(&mut self) {
            Lsi4Runtime::set_test_mc_split_k_override(None);
        }
    }
    let _sk_guard = SplitKResetGuard;

    let split_ks: [u32; 5] = [1, 4, 8, 16, 256];

    let assert_splitk_bit_identical = |label: &str,
                                       desc: &TensorRuntimeDesc,
                                       planes: &[u8],
                                       aux_opt: Option<&Lsi4AuxTensors>,
                                       x_bytes: &[u8],
                                       act_dt: u8,
                                       out_dt: u8,
                                       n_tok: usize|
     -> Vec<u8> {
        let d_p = hip.upload_bytes(planes).unwrap();
        let d_x = hip.upload_bytes(x_bytes).unwrap();
        let elem_w = match out_dt {
            LSI4_DTYPE_F32 => 4usize,
            _ => 2usize,
        };
        let y_bytes = n_tok * (desc.m_rows as usize) * elem_w;
        let d_y = hip.alloc_bytes(y_bytes.max(4)).unwrap();

        let mut baseline: Option<Vec<u8>> = None;
        for &sk in &split_ks {
            Lsi4Runtime::set_test_mc_split_k_override(Some(sk));
            hip.memset_zero_async(d_y.as_raw_ptr(), y_bytes.max(4), std::ptr::null_mut())
                .unwrap();
            rt_hip.reset_telemetry();
            rt_hip
                .exec_linear_desc(
                    desc,
                    d_p.as_raw_ptr() as *const c_void,
                    planes.len(),
                    aux_opt,
                    d_x.as_raw_ptr() as *const c_void,
                    d_y.as_raw_ptr(),
                    act_dt,
                    out_dt,
                    n_tok as u32,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    std::ptr::null_mut(),
                )
                .unwrap();
            let tel = rt_hip.get_telemetry();
            assert!(
                tel.matrix_core_launches >= 1,
                "{} Split-K={} did not execute on Matrix Cores: {:?}",
                label,
                sk,
                tel
            );
            let mut got = vec![0u8; y_bytes];
            hip.download_bytes_async(&mut got, d_y.as_raw_ptr(), std::ptr::null_mut())
                .unwrap();
            hip.device_synchronize().unwrap();
            if let Some(ref base) = baseline {
                assert_eq!(
                    &got, base,
                    "{} Split-K={} output bits diverged from Split-K=1",
                    label, sk
                );
            } else {
                baseline = Some(got);
            }
        }
        Lsi4Runtime::set_test_mc_split_k_override(None);
        baseline.unwrap()
    };

    // -------------------------------------------------------------------------
    // 1. Associative Split-K ∈ {1, 4, 8, 16, 256} 0-Bit-Diff Bit-Identity
    //    across W8A8, BF16, FP16, NVFP4+BF16, GPTQ+BF16, and FP32 (u128)
    // -------------------------------------------------------------------------
    let m = 32usize;
    let k = 1024usize;
    for &n_tok in &[1usize, 17usize] {
        // 1a. W8A8 (INT8 weights + INT8 activations -> BF16 & F32)
        let w_i8: Vec<u8> = (0..(m * k))
            .map(|i| (((i * 13 + 5) % 251) as i32 - 125) as i8 as u8)
            .collect();
        let x_i8: Vec<u8> = (0..(n_tok * k))
            .map(|i| (((i * 17 + 3) % 241) as i32 - 120) as i8 as u8)
            .collect();
        let mut w8_desc = TensorRuntimeDesc::default();
        w8_desc.magic_ver = LSI4_DESC_MAGIC_V3;
        w8_desc.flags = DESC_FLAG_IS_PASSTHROUGH;
        w8_desc.native_dtype = LSI4_DTYPE_I8;
        w8_desc.m_rows = m as u32;
        w8_desc.k_cols = k as u32;
        w8_desc.tensor_scale_secondary = 1.0 / 512.0;
        w8_desc.post_scale_f32 = 0.75;
        w8_desc.planes_byte_len = w_i8.len() as u64;
        assert_splitk_bit_identical(
            "W8A8->BF16",
            &w8_desc,
            &w_i8,
            None,
            &x_i8,
            LSI4_DTYPE_I8,
            LSI4_DTYPE_BF16,
            n_tok,
        );
        assert_splitk_bit_identical(
            "W8A8->F32",
            &w8_desc,
            &w_i8,
            None,
            &x_i8,
            LSI4_DTYPE_I8,
            LSI4_DTYPE_F32,
            n_tok,
        );

        // 1b. BF16 & FP16 under multi-octave cancellation (+2^12 / -2^12 + 2^-7)
        let mut w_cancel_f32 = vec![0.0f32; m * k];
        for r in 0..m {
            for c in 0..k {
                let blk = c / 64;
                w_cancel_f32[r * k + c] = match blk % 4 {
                    0 => 4096.0 * (((r + c) % 3) as f32 - 1.0),
                    1 => -4096.0 * (((r + c) % 3) as f32 - 1.0),
                    2 => 0.0078125 * (((r * 5 + c) % 7) as f32 - 3.0),
                    _ => 0.125 * (((r * 3 + c * 7) % 11) as f32 - 5.0),
                };
            }
        }
        let x_cancel_f32: Vec<f32> = (0..(n_tok * k))
            .map(|i| {
                let c = i % k;
                if (c / 64) % 2 == 0 {
                    1.0 + ((c % 5) as f32) * 0.25
                } else {
                    1.0 + ((c % 5) as f32) * 0.25
                }
            })
            .collect();

        let w_bf16 = encode_f32_to_bytes(&w_cancel_f32, LSI4_DTYPE_BF16);
        let x_bf16 = encode_f32_to_bytes(&x_cancel_f32, LSI4_DTYPE_BF16);
        for (acc_mode, mode_lbl) in [
            (AccuracyMode::StrictBitwise, "Strict"),
            (AccuracyMode::OutputReferred, "Compact"),
        ] {
            let spec = make_linear_spec(DtypeCode::BF16, acc_mode, m, k);
            let enc_bf16 = encode_bitlock_v3(&spec, &w_bf16).unwrap();
            assert_splitk_bit_identical(
                &format!("BF16({})->BF16", mode_lbl),
                &enc_bf16.desc,
                &enc_bf16.payload,
                None,
                &x_bf16,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok,
            );
            assert_splitk_bit_identical(
                &format!("BF16({})->F32", mode_lbl),
                &enc_bf16.desc,
                &enc_bf16.payload,
                None,
                &x_bf16,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n_tok,
            );
        }

        let w_f16 = encode_f32_to_bytes(&w_cancel_f32, LSI4_DTYPE_F16);
        let x_f16 = encode_f32_to_bytes(&x_cancel_f32, LSI4_DTYPE_F16);
        let spec_f16 = make_linear_spec(DtypeCode::F16, AccuracyMode::StrictBitwise, m, k);
        let enc_f16 = encode_bitlock_v3(&spec_f16, &w_f16).unwrap();
        assert_splitk_bit_identical(
            "FP16->FP16",
            &enc_f16.desc,
            &enc_f16.payload,
            None,
            &x_f16,
            LSI4_DTYPE_F16,
            LSI4_DTYPE_F16,
            n_tok,
        );

        // 1c. W4A16 NVFP4 + BF16 (UE4M3 block-16 scales)
        let nv_nibs: Vec<u8> = (0..(m * k)).map(|i| ((i * 9 + 1) & 0xF) as u8).collect();
        let nv_packed = pack_4bit(&nv_nibs);
        let nv_sc_cols = k / 16;
        let nv_sc_ue4m3: Vec<u8> = (0..(m * nv_sc_cols))
            .map(|i| 0x30u8 + ((i * 3) % 16) as u8)
            .collect();
        let d_nv_sc = hip.upload_bytes(&nv_sc_ue4m3).unwrap();
        let mut nv_desc = TensorRuntimeDesc::default();
        nv_desc.magic_ver = LSI4_DESC_MAGIC_V3;
        nv_desc.flags = DESC_FLAG_IS_PASSTHROUGH | DESC_FLAG_HAS_SCALE;
        nv_desc.native_dtype = LSI4_DTYPE_NVFP4;
        nv_desc.m_rows = m as u32;
        nv_desc.k_cols = k as u32;
        nv_desc.tensor_scale_secondary = 0.5;
        nv_desc.post_scale_f32 = 1.25;
        nv_desc.planes_byte_len = nv_packed.len() as u64;
        let mut nv_aux = Lsi4AuxTensors::default();
        nv_aux.scale_dtype = LSI4_DTYPE_UE4M3;
        nv_aux.scale_kind = LSI4_SCALE_PER_BLK16;
        nv_aux.group_size = 16;
        nv_aux.scale_rows = m as u32;
        nv_aux.scale_cols = nv_sc_cols as u32;
        nv_aux.weight_scale_ptr = d_nv_sc.as_raw_ptr() as *const c_void;
        nv_aux.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;
        assert_splitk_bit_identical(
            "NVFP4+BF16",
            &nv_desc,
            &nv_packed,
            Some(&nv_aux),
            &x_bf16,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n_tok,
        );

        // 1d. FP32 (128-bit StickySplitKPartU128 under +2^28 / -2^28 + 2^-20 cancellation)
        let mut w_fp32 = vec![0.0f32; m * k];
        for r in 0..m {
            for c in 0..k {
                let blk = c / 64;
                w_fp32[r * k + c] = match blk % 4 {
                    0 => 268_435_456.0 * (((r + c) % 3) as f32 - 1.0),
                    1 => -268_435_456.0 * (((r + c) % 3) as f32 - 1.0),
                    _ => f32::from_bits(0x3580_0000 + (((r * 13 + c * 7) % 19) as u32) * 0x1111),
                };
            }
        }
        let w_fp32_bytes = encode_f32_to_bytes(&w_fp32, LSI4_DTYPE_F32);
        let x_fp32_bytes = encode_f32_to_bytes(&x_cancel_f32, LSI4_DTYPE_F32);
        let spec_fp32 = make_linear_spec(DtypeCode::F32, AccuracyMode::StrictBitwise, m, k);
        let enc_fp32 = encode_bitlock_v3(&spec_fp32, &w_fp32_bytes).unwrap();
        assert_splitk_bit_identical(
            "FP32(u128)->F32",
            &enc_fp32.desc,
            &enc_fp32.payload,
            None,
            &x_fp32_bytes,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            n_tok,
        );
    }

    // Also test full 256 non-empty K-blocks (K = 16,384, M = 16, N = 1) on BF16:
    {
        let m16 = 16usize;
        let k16k = 16_384usize;
        let mut w_16k = vec![0.0f32; m16 * k16k];
        for r in 0..m16 {
            for c in 0..k16k {
                let blk = c / 64;
                w_16k[r * k16k + c] = if blk < 128 {
                    8192.0
                } else if blk < 255 {
                    -8192.0
                } else {
                    -8192.0 + 0.00390625 * ((r + 1) as f32)
                };
            }
        }
        let x_16k = vec![1.0f32; k16k];
        let w_16k_b = encode_f32_to_bytes(&w_16k, LSI4_DTYPE_BF16);
        let x_16k_b = encode_f32_to_bytes(&x_16k, LSI4_DTYPE_BF16);
        let spec_16k = make_linear_spec(DtypeCode::BF16, AccuracyMode::StrictBitwise, m16, k16k);
        let enc_16k = encode_bitlock_v3(&spec_16k, &w_16k_b).unwrap();
        assert_splitk_bit_identical(
            "BF16(K=16384,256-blocks)",
            &enc_16k.desc,
            &enc_16k.payload,
            None,
            &x_16k_b,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            1,
        );
    }

    // -------------------------------------------------------------------------
    // 2. GPTQ Column-Permuted g_idx Reduction-Order Bit-Identity & Kulisch896 Parity
    // -------------------------------------------------------------------------
    {
        let gm = 32usize;
        let gk = 256usize;
        let gsz = 32usize;
        let n_grp = gk / gsz;
        let n_tok = 4usize;
        // Permute 16-col sub-blocks across non-sequential groups via g_idx:
        let g_idx: Vec<i32> = (0..gk)
            .map(|c| (((c / 16) * 5 + 3) % n_grp) as i32)
            .collect();
        let u4_nibs: Vec<u8> = (0..(gm * gk)).map(|i| ((i * 11 + 5) & 0xF) as u8).collect();
        let u4_packed = pack_4bit(&u4_nibs);
        let sc_f32: Vec<f32> = (0..(gm * n_grp))
            .map(|i| 0.03125 * (((i % 7) + 1) as f32))
            .collect();
        let sc_bf16 = encode_f32_to_bytes(&sc_f32, LSI4_DTYPE_BF16);
        let qz_nibs: Vec<u8> = (0..(gm * n_grp)).map(|i| ((i * 3 + 2) & 0xF) as u8).collect();
        let qz_packed = pack_4bit(&qz_nibs);

        let d_sc = hip.upload_bytes(&sc_bf16).unwrap();
        let d_qz = hip.upload_bytes(&qz_packed).unwrap();
        let d_gi = hip.upload_bytes(bytemuck::cast_slice(&g_idx)).unwrap();

        let mut g_desc = TensorRuntimeDesc::default();
        g_desc.magic_ver = LSI4_DESC_MAGIC_V3;
        g_desc.flags = DESC_FLAG_IS_PASSTHROUGH | DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_QZEROS;
        g_desc.native_dtype = LSI4_DTYPE_U4_PACKED;
        g_desc.m_rows = gm as u32;
        g_desc.k_cols = gk as u32;
        g_desc.post_scale_f32 = 1.0;
        g_desc.planes_byte_len = u4_packed.len() as u64;

        let mut g_aux = Lsi4AuxTensors::default();
        g_aux.scale_dtype = LSI4_DTYPE_BF16;
        g_aux.zero_dtype = LSI4_DTYPE_U4_PACKED;
        g_aux.scale_kind = LSI4_SCALE_GROUP_WISE;
        g_aux.group_size = gsz as u32;
        g_aux.scale_rows = gm as u32;
        g_aux.scale_cols = n_grp as u32;
        g_aux.weight_scale_ptr = d_sc.as_raw_ptr() as *const c_void;
        g_aux.qzeros_ptr = d_qz.as_raw_ptr() as *const c_void;
        g_aux.g_idx_ptr = d_gi.as_raw_ptr();
        g_aux.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;

        let x_f32: Vec<f32> = (0..(n_tok * gk))
            .map(|i| (((i * 7 + 3) % 17) as f32 - 8.0) * 0.25)
            .collect();
        let x_bf16 = encode_f32_to_bytes(&x_f32, LSI4_DTYPE_BF16);

        let got_gptq = assert_splitk_bit_identical(
            "GPTQ(g_idx)+BF16->F32",
            &g_desc,
            &u4_packed,
            Some(&g_aux),
            &x_bf16,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n_tok,
        );

        let mut w_deq_f32 = vec![0.0f32; gm * gk];
        for r in 0..gm {
            for c in 0..gk {
                let g = g_idx[c] as usize;
                let sc_u16 = u16::from_le_bytes([sc_bf16[(r * n_grp + g) * 2], sc_bf16[(r * n_grp + g) * 2 + 1]]);
                let sc = f32::from_bits((sc_u16 as u32) << 16);
                let w = u4_nibs[r * gk + c] as i32;
                let z = qz_nibs[r * n_grp + g] as i32;
                w_deq_f32[r * gk + c] = ((w - z) as f32) * sc;
            }
        }
        let w_deq_bytes = encode_f32_to_bytes(&w_deq_f32, LSI4_DTYPE_F32);
        let ref_gptq = cpu_dyadic_rational_rne_gemm(
            &w_deq_bytes,
            &x_bf16,
            None,
            gm,
            n_tok,
            gk,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_AUTO,
            LSI4_DTYPE_F32,
        );
        for idx in 0..(n_tok * gm) {
            let g_u = u32::from_le_bytes(got_gptq[idx * 4..idx * 4 + 4].try_into().unwrap());
            let r_u = ref_gptq[idx];
            let ulp = (g_u as i64 - r_u as i64).unsigned_abs();
            assert!(
                ulp <= 1,
                "GPTQ g_idx Kulisch896 mismatch at idx {}: got 0x{:08X} vs ref 0x{:08X} ({} ULP)",
                idx,
                g_u,
                r_u,
                ulp
            );
        }
    }

    // -------------------------------------------------------------------------
    // 3. Lean Single-Step (sig32, exp2) Post-Scale Witness z = 16,973,823 (0 Double Rounding),
    //    NaN / +-Inf / -0.0 Edge Cases, and Native Strided Output (row_offset = 0, 1, 3, 17)
    // -------------------------------------------------------------------------
    {
        // Construct exact dot product zWitness = 16,973,823 = 16,777,216 + 196,607 (row 0, Lean FP32->BF16 witness)
        // and zPost = 16,777,217 = 16,777,216 + 1 (row 3, post-scale FP32->FP32 witness):
        let mw = 16usize;
        let kw = 64usize;
        let mut w_wit = vec![0.0f32; mw * kw];
        w_wit[0] = 16_777_216.0;
        w_wit[1] = 196_607.0;
        w_wit[kw] = -8.0; // row 1 negative dot product for -0.0 / +-Inf sign checks
        w_wit[2 * kw] = 0.0; // row 2 exact zero dot product for 0 * Inf = NaN check
        w_wit[3 * kw] = 16_777_216.0;
        w_wit[3 * kw + 1] = 1.0;
        let x_wit = {
            let mut v = vec![0.0f32; kw];
            v[0] = 1.0;
            v[1] = 1.0;
            v
        };
        let w_wit_b = encode_f32_to_bytes(&w_wit, LSI4_DTYPE_F32);
        let x_wit_b = encode_f32_to_bytes(&x_wit, LSI4_DTYPE_F32);
        let spec_wit = make_linear_spec(DtypeCode::F32, AccuracyMode::StrictBitwise, mw, kw);
        let mut enc_wit = encode_bitlock_v3(&spec_wit, &w_wit_b).unwrap();

        let d_pw = hip.upload_bytes(&enc_wit.payload).unwrap();
        let d_xw = hip.upload_bytes(&x_wit_b).unwrap();
        let d_yw = hip.alloc_bytes(mw * 4).unwrap();

        // (a) Lean theorem witness zWitness = 16,973,823 -> BF16:
        //     FP32-first double rounding yields 0x4B82 (130 * 2^17); exact sticky RNE yields 0x4B81 (129 * 2^17).
        for &sk in &[1u32, 8u32] {
            Lsi4Runtime::set_test_mc_split_k_override(Some(sk));
            rt_hip
                .exec_linear_desc(
                    &enc_wit.desc,
                    d_pw.as_raw_ptr() as *const c_void,
                    enc_wit.payload.len(),
                    None,
                    d_xw.as_raw_ptr() as *const c_void,
                    d_yw.as_raw_ptr(),
                    LSI4_DTYPE_F32,
                    LSI4_DTYPE_BF16,
                    1,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    std::ptr::null_mut(),
                )
                .unwrap();
            let mut y_bf16 = vec![0u16; mw];
            hip.download_bytes_async(
                bytemuck::cast_slice_mut(&mut y_bf16),
                d_yw.as_raw_ptr(),
                std::ptr::null_mut(),
            )
            .unwrap();
            hip.device_synchronize().unwrap();
            assert_eq!(
                y_bf16[0], 0x4B81,
                "FP32->BF16 double-rounding on Lean zWitness=16,973,823 at Split-K={}: got 0x{:04X}",
                sk, y_bf16[0]
            );
        }

        // (b) Post-scale witness zPost = 16,777,217 * (1 + 2^-23) -> F32:
        //     Float-first double rounding yields 0x4B80_0001; exact integer (sig32, exp2) RNE yields 0x4B80_0002.
        let ps_witness = f32::from_bits(0x3F80_0001);
        assert_eq!(((16_777_216.0f32 + 1.0f32) * ps_witness).to_bits(), 0x4B80_0001);
        enc_wit.desc.post_scale_f32 = ps_witness;
        for &sk in &[1u32, 8u32] {
            Lsi4Runtime::set_test_mc_split_k_override(Some(sk));
            rt_hip
                .exec_linear_desc(
                    &enc_wit.desc,
                    d_pw.as_raw_ptr() as *const c_void,
                    enc_wit.payload.len(),
                    None,
                    d_xw.as_raw_ptr() as *const c_void,
                    d_yw.as_raw_ptr(),
                    LSI4_DTYPE_F32,
                    LSI4_DTYPE_F32,
                    1,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    std::ptr::null_mut(),
                )
                .unwrap();
            let mut y_host = vec![0u32; mw];
            hip.download_bytes_async(
                bytemuck::cast_slice_mut(&mut y_host),
                d_yw.as_raw_ptr(),
                std::ptr::null_mut(),
            )
            .unwrap();
            hip.device_synchronize().unwrap();
            assert_eq!(
                y_host[3], 0x4B80_0002,
                "post-scale double-rounding on z=16,777,217 at Split-K={}: got 0x{:08X}",
                sk, y_host[3]
            );
        }
        Lsi4Runtime::set_test_mc_split_k_override(None);

        // Edge cases: post_scale = -0.0, +Inf, -Inf, NaN
        for &(ps, exp_r0, exp_r1, check_r2_nan) in &[
            (-0.0f32, 0x8000_0000u32, 0x0000_0000u32, false),
            (f32::INFINITY, 0x7F80_0000u32, 0xFF80_0000u32, true),
            (f32::NEG_INFINITY, 0xFF80_0000u32, 0x7F80_0000u32, true),
            (f32::NAN, 0x7FC0_0000u32, 0x7FC0_0000u32, true),
        ] {
            let mut d_edge = enc_wit.desc;
            d_edge.post_scale_f32 = ps;
            rt_hip
                .exec_linear_desc(
                    &d_edge,
                    d_pw.as_raw_ptr() as *const c_void,
                    enc_wit.payload.len(),
                    None,
                    d_xw.as_raw_ptr() as *const c_void,
                    d_yw.as_raw_ptr(),
                    LSI4_DTYPE_F32,
                    LSI4_DTYPE_F32,
                    1,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    std::ptr::null_mut(),
                )
                .unwrap();
            let mut yh = vec![0u32; mw];
            hip.download_bytes_async(
                bytemuck::cast_slice_mut(&mut yh),
                d_yw.as_raw_ptr(),
                std::ptr::null_mut(),
            )
            .unwrap();
            hip.device_synchronize().unwrap();
            if ps.is_nan() {
                assert!(f32::from_bits(yh[0]).is_nan() && f32::from_bits(yh[1]).is_nan());
            } else {
                assert_eq!(yh[0], exp_r0, "edge ps={} row0 mismatch", ps);
                assert_eq!(yh[1], exp_r1, "edge ps={} row1 mismatch", ps);
            }
            if check_r2_nan {
                assert!(
                    f32::from_bits(yh[2]).is_nan(),
                    "expected 0 * Inf/NaN -> NaN on row 2 for ps={}, got 0x{:08X}",
                    ps,
                    yh[2]
                );
            }
        }

        // Native strided output across even & odd row_offset ∈ {0, 1, 3, 17} and odd total_rows = 67:
        let sm = 32usize;
        let sk_cols = 256usize;
        let sn = 5usize;
        let total_rows = 67usize;
        let w_s_f32: Vec<f32> = (0..(sm * sk_cols))
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.125)
            .collect();
        let x_s_f32: Vec<f32> = (0..(sn * sk_cols))
            .map(|i| (((i * 11 + 5) % 13) as f32 - 6.0) * 0.25)
            .collect();
        let w_s_bf16 = encode_f32_to_bytes(&w_s_f32, LSI4_DTYPE_BF16);
        let x_s_bf16 = encode_f32_to_bytes(&x_s_f32, LSI4_DTYPE_BF16);
        let spec_s = make_linear_spec(DtypeCode::BF16, AccuracyMode::StrictBitwise, sm, sk_cols);
        let enc_s = encode_bitlock_v3(&spec_s, &w_s_bf16).unwrap();
        let d_ps = hip.upload_bytes(&enc_s.payload).unwrap();
        let d_xs = hip.upload_bytes(&x_s_bf16).unwrap();

        for &out_dt in &[LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32] {
            let ew = if out_dt == LSI4_DTYPE_F32 { 4usize } else { 2usize };
            let d_ydense = hip.alloc_bytes(sn * sm * ew).unwrap();
            rt_hip
                .exec_linear_desc(
                    &enc_s.desc,
                    d_ps.as_raw_ptr() as *const c_void,
                    enc_s.payload.len(),
                    None,
                    d_xs.as_raw_ptr() as *const c_void,
                    d_ydense.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    out_dt,
                    sn as u32,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    std::ptr::null_mut(),
                )
                .unwrap();
            let mut y_dense = vec![0u8; sn * sm * ew];
            hip.download_bytes_async(&mut y_dense, d_ydense.as_raw_ptr(), std::ptr::null_mut())
                .unwrap();
            hip.device_synchronize().unwrap();

            for &roff in &[0u32, 1, 3, 17] {
                for &sk_ov in &[1u32, 4u32] {
                    Lsi4Runtime::set_test_mc_split_k_override(Some(sk_ov));
                    let sentinel = vec![0xA5u8; sn * total_rows * ew];
                    let d_ystr = hip.upload_bytes(&sentinel).unwrap();
                    rt_hip
                        .exec_linear_strided_desc(
                            &enc_s.desc,
                            d_ps.as_raw_ptr() as *const c_void,
                            enc_s.payload.len(),
                            None,
                            d_xs.as_raw_ptr() as *const c_void,
                            d_ystr.as_raw_ptr(),
                            roff,
                            total_rows as u32,
                            LSI4_DTYPE_BF16,
                            out_dt,
                            sn as u32,
                            LSI4_MEM_HIP_DATA_HOST_DESC,
                            std::ptr::null_mut(),
                        )
                        .unwrap();
                    let mut got_str = vec![0u8; sn * total_rows * ew];
                    hip.download_bytes_async(
                        &mut got_str,
                        d_ystr.as_raw_ptr(),
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                    hip.device_synchronize().unwrap();
                    let ro = roff as usize;
                    for tok in 0..sn {
                        let row_base = tok * total_rows * ew;
                        assert!(
                            got_str[row_base..row_base + ro * ew]
                                .iter()
                                .all(|&b| b == 0xA5),
                            "strided prefix sentinel clobbered (out_dt={}, roff={}, sk={})",
                            out_dt,
                            roff,
                            sk_ov
                        );
                        assert_eq!(
                            &got_str[row_base + ro * ew..row_base + (ro + sm) * ew],
                            &y_dense[tok * sm * ew..(tok + 1) * sm * ew],
                            "strided slice mismatch (out_dt={}, roff={}, sk={}, tok={})",
                            out_dt,
                            roff,
                            sk_ov,
                            tok
                        );
                        assert!(
                            got_str[row_base + (ro + sm) * ew..row_base + total_rows * ew]
                                .iter()
                                .all(|&b| b == 0xA5),
                            "strided suffix sentinel clobbered (out_dt={}, roff={}, sk={})",
                            out_dt,
                            roff,
                            sk_ov
                        );
                    }
                }
            }
            Lsi4Runtime::set_test_mc_split_k_override(None);
        }
    }
}
