// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Parallel 64-bit floating-point (`F64`) execution, `HipBlasLt` + multi-chunk (`L3MC`) GPU
//! linear and `ExactFunnel` parity, Wave Matrix Multiply-Accumulate (`WMMA`) native data-type
//! (`BF16`, `F16`, `F32`, `NVFP4`, `INT8`, `FP8`) and online 64-point Walsh-Hadamard (`H_64`)
//! parity, plus zero-host-synchronization sibling `Q/K/V` activation-cache telemetry.
//!
//! Used by: `crate::runtime_parity` (`cargo test --test runtime_kernel_parity`).
//! Calls: `crate::common::{GPU_TEST_MUTEX, decode_bytes_to_f64_vec, encode_f32_to_bytes,
//! f32_to_bf16_bits_rne_nan_safe, f32_to_e4m3fn_signed_byte_rne, gpu_is_idle, pack_4bit}`,
//! `lsi4::cpu_matmul`, `lsi4::gpu_hip`, `lsi4::runtime_exec`, and `lsi4::codec`.

use crate::common::{
    decode_bytes_to_f64_vec, encode_f32_to_bytes, f32_to_bf16_bits_rne_nan_safe,
    f32_to_e4m3fn_signed_byte_rne, gpu_is_idle, pack_4bit, GPU_TEST_MUTEX,
};
use lsi4::cpu_matmul::check_bh_new_7;
use lsi4::gpu_hip::HipBackend;
use lsi4::runtime_exec::{
    lsi4_embed_plan_create, lsi4_embed_plan_destroy, lsi4_exec_embed_desc, lsi4_exec_embed_plan,
    lsi4_exec_linear_desc, lsi4_exec_linear_plan, lsi4_linear_plan_create,
    lsi4_linear_plan_destroy, lsi4_runtime_create, lsi4_runtime_destroy,
    lsi4_runtime_get_telemetry, lsi4_runtime_reset_telemetry, Lsi4AuxTensors, Lsi4Runtime,
    Lsi4RuntimeOpts, Lsi4RuntimeTelemetry, LSI4_AUX_MEM_HIP_DEVICE, LSI4_AUX_MEM_HOST,
    LSI4_BACKEND_CPU, LSI4_BACKEND_HIP, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32,
    LSI4_DTYPE_F64, LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_I32, LSI4_DTYPE_I64, LSI4_DTYPE_I8,
    LSI4_DTYPE_NVFP4, LSI4_DTYPE_UE4M3, LSI4_MEM_ALL_HOST, LSI4_MEM_HIP_DATA_HOST_DESC,
    LSI4_SCALE_GROUP_WISE, LSI4_SCALE_PER_BLK16, LSI4_SCALE_PER_ROW, LSI4_SCALE_SCALAR,
};
use lsi4::codec::{
    block64_rademacher_signs, derive_sibling_sign_seed_u64, encode_bitlock_v3,
    f32_to_ue4m3_byte_exact, inverse_h64_block_exact, parse_v3_payload_directory, AccuracyMode,
    DtypeCode, BitLockV3EncodeSpec, TensorRole, TensorRuntimeDesc, TransformKind, DESC_FLAG_HAS_BIAS,
    DESC_FLAG_HAS_SCALE, DESC_FLAG_HAS_SCALE2, DESC_FLAG_IS_MULTI_CHUNK_PLANES,
    DESC_FLAG_IS_PASSTHROUGH, ENC_H64_SLICE1_INT4, ENC_MULTI_SLICE_INT4, LSI4_DESC_MAGIC_V3,
    LSI4_MULTI_CHUNK_MAGIC, PLANE_FLAG_H64,
};
use std::ffi::c_void;

/// Verify parallel 64-bit floating-point (`F64`) V3 linear and `ExactFunnel` zero unit-in-the-last-place
/// (`0.0-ULP`) parity on CPU, plus live HIP `HipBlasLt` `BF16` with bias, multi-chunk (`L3MC`) GPU
/// linear & `ExactFunnel` pruning, single-plane `lm_head` GPU delegation, pure compressed GEMM toggle,
/// and companion-scaled `GPTQ` `k_major` (`g_idx` + `qzeros + 1`) parity.
///
/// Exactness: Parallel `F64` row evaluation preserves deterministic per-row `0..K` summation order
/// (`0.0-ULP` match), and `L3MC` multi-chunk directories partition `M` across 16-row-aligned chunks
/// without losing cross-chunk `ExactFunnel` global maximum pruning.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `encode_bitlock_v3`, `Lsi4Runtime::exec_linear_desc`, `Lsi4Runtime::exec_lm_head_funnel_desc`,
/// `check_bh_new_7`.
#[test]
fn test_hipblaslt_bf16_companion_multichunk_gpu_and_parallel_f64() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        std::env::remove_var("BITLOCK_PURE_COMPRESSED_GEMM");
        std::env::remove_var("LSI4_PURE_COMPRESSED_GEMM");
    }
    let hip_ready = gpu_is_idle();
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let rt_hip = if hip_ready {
        Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
            backend_pref: LSI4_BACKEND_HIP,
            ..Default::default()
        }))
        .ok()
        .filter(|r| r.active_backend == LSI4_BACKEND_HIP)
    } else {
        None
    };

    // 1. Parallel F64 V3 block64 linear + Two-Plane F64 ExactFunnel (0.0-ULP Top-1 match!)
    {
        let m64 = 64usize;
        let n64 = 2usize;
        let k64 = 128usize;
        let mut w64 = vec![0.0f64; m64 * k64];
        let x64: Vec<f64> = (0..(n64 * k64))
            .map(|i| ((i as f64) * 0.13 + 0.1).sin())
            .collect();
        for i in 0..(m64 * k64) {
            let oct = ((i * 3 + 1) % 6) as i32;
            let s = if (i * 7) % 2 == 0 { 1.0f64 } else { -1.0f64 };
            let m_bits =
                (i.wrapping_mul(1_140_071_481_932_319_8485usize) as u64) & ((1u64 << 52) - 1);
            let base = f64::from_bits(((1020 - oct) as u64) << 52 | m_bits);
            w64[i] = s * base;
        }
        for kk in 0..k64 {
            w64[11 * k64 + kk] = x64[kk] * 0.75 + ((kk & 7) as f64) * 1e-4;
            w64[29 * k64 + kk] = x64[kk] * 0.75 + (((kk + 3) & 7) as f64) * 1e-4;
        }
        let raw_w64: Vec<u8> = w64.iter().flat_map(|v| v.to_le_bytes()).collect();
        let raw_x64: Vec<u8> = x64.iter().flat_map(|v| v.to_le_bytes()).collect();

        let spec_f64 = BitLockV3EncodeSpec {
            role: TensorRole::EmbedOrTiedLmHead,
            native_dtype: DtypeCode::F64,
            accuracy_mode: AccuracyMode::OutputReferred,
            m_rows: m64 as u32,
            k_cols: k64 as u32,
            num_experts: 1,
            enable_exact_funnel: true,
            ..Default::default()
        };
        let enc64 = encode_bitlock_v3(&spec_f64, &raw_w64).unwrap();
        let mut raw_d64 = enc64.desc;
        raw_d64.flags = DESC_FLAG_IS_PASSTHROUGH;
        raw_d64.planes_byte_len = raw_w64.len() as u64;

        let mut y_ref64 = vec![0.0f64; m64 * n64];
        rt_cpu
            .exec_linear_desc(
                &raw_d64,
                raw_w64.as_ptr() as *const c_void,
                raw_w64.len(),
                None,
                raw_x64.as_ptr() as *const c_void,
                y_ref64.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_F64,
                LSI4_DTYPE_F64,
                n64 as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();

        let mut y_lin64 = vec![0.0f64; m64 * n64];
        rt_cpu
            .exec_linear_desc(
                &enc64.desc,
                enc64.payload.as_ptr() as *const c_void,
                enc64.payload.len(),
                None,
                raw_x64.as_ptr() as *const c_void,
                y_lin64.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_F64,
                LSI4_DTYPE_F64,
                n64 as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        for i in 0..(m64 * n64) {
            assert_eq!(
                y_lin64[i].to_bits(),
                y_ref64[i].to_bits(),
                "Parallel F64 linear 0-ULP mismatch at {}",
                i
            );
        }

        let mut y_fun64 = vec![0.0f64; m64 * n64];
        let mut n_surv64 = 0u64;
        rt_cpu
            .exec_lm_head_funnel_desc(
                &enc64.desc,
                enc64.payload.as_ptr() as *const c_void,
                enc64.payload.len(),
                None,
                raw_x64.as_ptr() as *const c_void,
                y_fun64.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_F64,
                LSI4_DTYPE_F64,
                n64 as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
                Some(&mut n_surv64),
            )
            .unwrap();
        assert!(n_surv64 > 0 && n_surv64 < (m64 * n64) as u64);
        let top_ref0 = y_ref64[..m64]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let top_fun0 = y_fun64[..m64]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(top_fun0, top_ref0);
        assert_eq!(
            y_fun64[top_ref0].to_bits(),
            y_ref64[top_ref0].to_bits(),
            "F64 ExactFunnel Top-1 not 0-ULP exact"
        );
    }

    // 2. Live HIP: HipBlasLt BF16 + Multi-Chunk GPU Linear & Funnel + GPTQ k_major!
    if let Some(ref rt_h) = rt_hip {
        let hip = rt_h.hip.as_ref().unwrap();
        assert!(
            hip.has_hipblaslt(),
            "expected libhipblaslt.so.1 to load dynamically on ROCm host"
        );

        let m = 128usize;
        let n = 4usize;
        let k = 128usize;
        let mut w_f32 = vec![0.0f32; m * k];
        for i in 0..(m * k) {
            let oct = ((i * 3 + 1) % 6) as i32;
            let frac = 1.0f32 + (((i * 29 + 5) & 0x7F) as f32) / 128.0f32;
            let sign = if (i * 11) % 3 == 0 { -1.0f32 } else { 1.0f32 };
            w_f32[i] = sign * frac * (2.0f32).powi(-2 - oct);
        }
        let x_f32: Vec<f32> = (0..(n * k))
            .map(|i| ((i as f32) * 0.21 + 0.1).cos() * 0.9)
            .collect();
        for kk in 0..k {
            w_f32[19 * k + kk] = x_f32[kk] * 0.6 + ((kk & 7) as f32) * 1e-3;
            w_f32[83 * k + kk] = x_f32[kk] * 0.6 + (((kk + 2) & 7) as f32) * 1e-3;
        }
        let bias_f32: Vec<f32> = (0..m).map(|r| ((r as f32) - 64.0) * 0.015625).collect();

        let raw_w_bf16 = encode_f32_to_bytes(&w_f32, LSI4_DTYPE_BF16);
        let raw_x_bf16 = encode_f32_to_bytes(&x_f32, LSI4_DTYPE_BF16);
        let raw_b_bf16 = encode_f32_to_bytes(&bias_f32, LSI4_DTYPE_BF16);

        let spec_lin = BitLockV3EncodeSpec {
            role: TensorRole::LinearWeight2D,
            native_dtype: DtypeCode::BF16,
            accuracy_mode: AccuracyMode::OutputReferred,
            m_rows: m as u32,
            k_cols: k as u32,
            num_experts: 1,
            ..Default::default()
        };
        let enc_lin = encode_bitlock_v3(&spec_lin, &raw_w_bf16).unwrap();
        let mut raw_desc = enc_lin.desc;
        raw_desc.flags = DESC_FLAG_IS_PASSTHROUGH;
        raw_desc.planes_byte_len = raw_w_bf16.len() as u64;

        let d_raw_w = hip.upload_bytes(&raw_w_bf16).unwrap();
        let d_comp_w = hip.upload_bytes(&enc_lin.payload).unwrap();
        let d_x = hip.upload_bytes(&raw_x_bf16).unwrap();
        let d_bias = hip.upload_bytes(&raw_b_bf16).unwrap();
        let d_y_raw = hip.alloc_bytes(m * n * 2).unwrap();
        let d_y_comp = hip.alloc_bytes(m * n * 2).unwrap();

        let mut aux_b = Lsi4AuxTensors::default();
        aux_b.bias_dtype = LSI4_DTYPE_BF16;
        aux_b.bias_ptr = d_bias.as_raw_ptr() as *const c_void;
        aux_b.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;

        rt_h.exec_linear_desc(
            &raw_desc,
            d_raw_w.as_raw_ptr(),
            raw_w_bf16.len(),
            Some(&aux_b),
            d_x.as_raw_ptr(),
            d_y_raw.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n as u32,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            std::ptr::null_mut(),
        )
        .unwrap();
        rt_h.exec_linear_desc(
            &enc_lin.desc,
            d_comp_w.as_raw_ptr(),
            enc_lin.payload.len(),
            Some(&aux_b),
            d_x.as_raw_ptr(),
            d_y_comp.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n as u32,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            std::ptr::null_mut(),
        )
        .unwrap();
        let mut y_raw_bf16 = vec![0u8; m * n * 2];
        let mut y_comp_bf16 = vec![0u8; m * n * 2];
        hip.download_bytes_async(&mut y_raw_bf16, d_y_raw.as_raw_ptr(), std::ptr::null_mut())
            .unwrap();
        hip.download_bytes_async(&mut y_comp_bf16, d_y_comp.as_raw_ptr(), std::ptr::null_mut())
            .unwrap();
        hip.device_synchronize().unwrap();
        let ref_raw_f64 = decode_bytes_to_f64_vec(&y_raw_bf16, m * n, LSI4_DTYPE_BF16);
        let got_comp_f64 = decode_bytes_to_f64_vec(&y_comp_bf16, m * n, LSI4_DTYPE_BF16);
        let bh_comp = check_bh_new_7(&got_comp_f64, &ref_raw_f64, LSI4_DTYPE_BF16, 1.5);
        assert!(
            bh_comp.passed,
            "Matrix-Core BF16 compressed vs dense passthrough + bias BH-NEW-7 failed: {:?}",
            bh_comp
        );

        let half_m = 64usize;
        let half_bytes = half_m * k * 2;
        let spec_half = BitLockV3EncodeSpec {
            role: TensorRole::EmbedOrTiedLmHead,
            native_dtype: DtypeCode::BF16,
            accuracy_mode: AccuracyMode::OutputReferred,
            m_rows: half_m as u32,
            k_cols: k as u32,
            num_experts: 1,
            enable_exact_funnel: true,
            ..Default::default()
        };
        let enc_c0 = encode_bitlock_v3(&spec_half, &raw_w_bf16[..half_bytes]).unwrap();
        let enc_c1 = encode_bitlock_v3(&spec_half, &raw_w_bf16[half_bytes..]).unwrap();

        let dir_len = 8 + 2 * 16;
        let off0 = dir_len;
        let pad0 = (8 - (enc_c0.payload.len() & 7)) & 7;
        let off1 = off0 + enc_c0.payload.len() + pad0;
        let mut mc_payload = vec![0u8; off1 + enc_c1.payload.len()];
        mc_payload[0..4].copy_from_slice(&LSI4_MULTI_CHUNK_MAGIC.to_le_bytes());
        mc_payload[4..8].copy_from_slice(&2u32.to_le_bytes());
        mc_payload[8..16].copy_from_slice(&(off0 as u64).to_le_bytes());
        mc_payload[16..20].copy_from_slice(&(enc_c0.payload.len() as u32).to_le_bytes());
        mc_payload[20..24].copy_from_slice(&(half_m as u32).to_le_bytes());
        mc_payload[24..32].copy_from_slice(&(off1 as u64).to_le_bytes());
        mc_payload[32..36].copy_from_slice(&(enc_c1.payload.len() as u32).to_le_bytes());
        mc_payload[36..40].copy_from_slice(&(half_m as u32).to_le_bytes());
        mc_payload[off0..off0 + enc_c0.payload.len()].copy_from_slice(&enc_c0.payload);
        mc_payload[off1..off1 + enc_c1.payload.len()].copy_from_slice(&enc_c1.payload);

        let mut mc_desc = enc_c0.desc;
        mc_desc.m_rows = m as u32;
        mc_desc.flags |= DESC_FLAG_IS_MULTI_CHUNK_PLANES;
        mc_desc.planes_byte_len = mc_payload.len() as u64;

        let d_mc = hip.upload_bytes(&mc_payload).unwrap();
        let d_y_mc_lin = hip.alloc_bytes(m * n * 2).unwrap();
        rt_h.exec_linear_desc(
            &mc_desc,
            d_mc.as_raw_ptr(),
            mc_payload.len(),
            Some(&aux_b),
            d_x.as_raw_ptr(),
            d_y_mc_lin.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n as u32,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            std::ptr::null_mut(),
        )
        .unwrap();
        let mut y_mc_lin = vec![0u8; m * n * 2];
        hip.download_bytes_async(
            &mut y_mc_lin,
            d_y_mc_lin.as_raw_ptr(),
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.device_synchronize().unwrap();
        assert_eq!(
            y_mc_lin, y_raw_bf16,
            "Multi-chunk HipBlasLt BF16 linear 0-ULP mismatch"
        );

        let d_y_mc_fun = hip.alloc_bytes(m * n * 4).unwrap();
        let mut n_surv_mc = 0u64;
        rt_h.exec_lm_head_funnel_desc(
            &mc_desc,
            d_mc.as_raw_ptr(),
            mc_payload.len(),
            None,
            d_x.as_raw_ptr(),
            d_y_mc_fun.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n as u32,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            std::ptr::null_mut(),
            Some(&mut n_surv_mc),
        )
        .unwrap();
        let mut y_mc_fun = vec![0.0f32; m * n];
        hip.download_bytes_async(
            bytemuck::cast_slice_mut(&mut y_mc_fun),
            d_y_mc_fun.as_raw_ptr(),
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.device_synchronize().unwrap();
        assert!(
            n_surv_mc > 0 && n_surv_mc < (m * n) as u64,
            "expected multi-chunk GPU ExactFunnel pruning, got {}",
            n_surv_mc
        );

        let mut n_surv_delegated = 0u64;
        let d_y_del = hip.alloc_bytes(m * n * 2).unwrap();
        rt_h.exec_lm_head_funnel_desc(
            &enc_lin.desc,
            d_comp_w.as_raw_ptr(),
            enc_lin.payload.len(),
            Some(&aux_b),
            d_x.as_raw_ptr(),
            d_y_del.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n as u32,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            std::ptr::null_mut(),
            Some(&mut n_surv_delegated),
        )
        .unwrap();
        let mut y_del = vec![0u8; m * n * 2];
        hip.download_bytes_async(&mut y_del, d_y_del.as_raw_ptr(), std::ptr::null_mut())
            .unwrap();
        hip.device_synchronize().unwrap();
        assert_eq!(n_surv_delegated, (m * n) as u64);
        let got_del_f64 = decode_bytes_to_f64_vec(&y_del, m * n, LSI4_DTYPE_BF16);
        let bh_del = check_bh_new_7(&got_del_f64, &ref_raw_f64, LSI4_DTYPE_BF16, 1.5);
        assert!(
            bh_del.passed,
            "Item B1 lm_head GPU delegation BH-NEW-7 failed: {:?}",
            bh_del
        );

        unsafe {
            std::env::set_var("BITLOCK_PURE_COMPRESSED_GEMM", "1");
        }
        let d_y_pure = hip.alloc_bytes(m * n * 2).unwrap();
        rt_h.exec_linear_desc(
            &mc_desc,
            d_mc.as_raw_ptr(),
            mc_payload.len(),
            Some(&aux_b),
            d_x.as_raw_ptr(),
            d_y_pure.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n as u32,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            std::ptr::null_mut(),
        )
        .unwrap();
        unsafe {
            std::env::remove_var("BITLOCK_PURE_COMPRESSED_GEMM");
        }
        let mut y_pure = vec![0u8; m * n * 2];
        hip.download_bytes_async(&mut y_pure, d_y_pure.as_raw_ptr(), std::ptr::null_mut())
            .unwrap();
        hip.device_synchronize().unwrap();
        let got_pure = decode_bytes_to_f64_vec(&y_pure, m * n, LSI4_DTYPE_BF16);
        let ref_bf16 = decode_bytes_to_f64_vec(&y_raw_bf16, m * n, LSI4_DTYPE_BF16);
        let bh_pure = check_bh_new_7(&got_pure, &ref_bf16, LSI4_DTYPE_BF16, 1.5);
        assert!(
            bh_pure.passed,
            "Pure compressed multi-chunk GPU parity failed: {:?}",
            bh_pure
        );

        let mg = 32usize;
        let kg = 64usize;
        let ng = 2usize;
        let groups = 2usize;
        let mut qweight_u32 = vec![0u32; (kg / 8) * mg];
        for r in 0..mg {
            for kk in 0..kg {
                let nib = ((r * 5 + kk * 3 + 1) & 0xF) as u32;
                qweight_u32[(kk >> 3) * mg + r] |= nib << ((kk & 7) * 4);
            }
        }
        let mut qzeros_u32 = vec![0u32; groups * (mg / 8)];
        for g in 0..groups {
            for r in 0..mg {
                let znib = ((g * 3 + r + 5) & 7) as u32;
                qzeros_u32[g * (mg / 8) + (r >> 3)] |= znib << ((r & 7) * 4);
            }
        }
        let sc_f32: Vec<f32> = (0..(groups * mg))
            .map(|i| 0.03125 + ((i % 7) as f32) * 0.0078125)
            .collect();
        let sc_f16 = encode_f32_to_bytes(&sc_f32, LSI4_DTYPE_F16);
        let g_idx: Vec<u32> = (0..kg).map(|kk| ((kk * 3) % groups) as u32).collect();

        let mut g_desc = TensorRuntimeDesc::default();
        g_desc.magic_ver = LSI4_DESC_MAGIC_V3;
        g_desc.native_dtype = LSI4_DTYPE_I32;
        g_desc.flags = DESC_FLAG_IS_PASSTHROUGH;
        g_desc.m_rows = mg as u32;
        g_desc.k_cols = kg as u32;
        g_desc.planes_byte_len = (qweight_u32.len() * 4) as u64;

        let d_qw = hip.upload_bytes(bytemuck::cast_slice(&qweight_u32)).unwrap();
        let d_qz = hip.upload_bytes(bytemuck::cast_slice(&qzeros_u32)).unwrap();
        let d_sc = hip.upload_bytes(&sc_f16).unwrap();
        let d_gi = hip.upload_bytes(bytemuck::cast_slice(&g_idx)).unwrap();

        let mut g_aux = Lsi4AuxTensors::default();
        g_aux.scale_dtype = LSI4_DTYPE_F16;
        g_aux.scale_kind = LSI4_SCALE_GROUP_WISE;
        g_aux.scale_rows = groups as u32;
        g_aux.scale_cols = mg as u32;
        g_aux.group_size = (kg / groups) as u32;
        g_aux.zero_dtype = LSI4_DTYPE_I32;
        g_aux.weight_scale_ptr = d_sc.as_raw_ptr() as *const c_void;
        g_aux.qzeros_ptr = d_qz.as_raw_ptr() as *const c_void;
        g_aux.g_idx_ptr = d_gi.as_raw_ptr() as *const c_void;
        g_aux.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;

        let mut host_g_aux = g_aux;
        host_g_aux.weight_scale_ptr = sc_f16.as_ptr() as *const c_void;
        host_g_aux.qzeros_ptr = qzeros_u32.as_ptr() as *const c_void;
        host_g_aux.g_idx_ptr = g_idx.as_ptr() as *const c_void;
        host_g_aux.aux_mem_flags = LSI4_AUX_MEM_HOST;

        for &g_act_dt in &[LSI4_DTYPE_F16, LSI4_DTYPE_BF16] {
            let xg_vals: Vec<f32> = (0..(ng * kg)).map(|i| ((i as f32) * 0.17).sin()).collect();
            let xg_bytes = encode_f32_to_bytes(&xg_vals, g_act_dt);
            let d_xg = hip.upload_bytes(&xg_bytes).unwrap();
            let d_yg = hip.alloc_bytes(mg * ng * 2).unwrap();
            rt_h.exec_linear_desc(
                &g_desc,
                d_qw.as_raw_ptr(),
                qweight_u32.len() * 4,
                Some(&g_aux),
                d_xg.as_raw_ptr(),
                d_yg.as_raw_ptr(),
                g_act_dt,
                g_act_dt,
                ng as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                std::ptr::null_mut(),
            )
            .unwrap();
            let mut yg_hip = vec![0u8; mg * ng * 2];
            hip.download_bytes_async(&mut yg_hip, d_yg.as_raw_ptr(), std::ptr::null_mut())
                .unwrap();
            hip.device_synchronize().unwrap();

            let mut yg_cpu = vec![0u8; mg * ng * 2];
            rt_cpu
                .exec_linear_desc(
                    &g_desc,
                    qweight_u32.as_ptr() as *const c_void,
                    qweight_u32.len() * 4,
                    Some(&host_g_aux),
                    xg_bytes.as_ptr() as *const c_void,
                    yg_cpu.as_mut_ptr() as *mut c_void,
                    g_act_dt,
                    g_act_dt,
                    ng as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
            let got_g = decode_bytes_to_f64_vec(&yg_hip, mg * ng, g_act_dt);
            let ref_g = decode_bytes_to_f64_vec(&yg_cpu, mg * ng, g_act_dt);
            let bh_g = check_bh_new_7(&got_g, &ref_g, g_act_dt, 1.5);
            assert!(
                bh_g.passed,
                "GPTQ k_major HipBlasLt R_32F parity failed for act_dt={}: {:?}",
                g_act_dt, bh_g
            );
        }
    }
}

/// Verify live HIP Wave Matrix Multiply-Accumulate (`WMMA`) parity across native floating-point
/// data types (`BF16`, `F16`, `F32`) at batch `N = 16`, 4-bit micro-scaled float (`NVFP4` `W4A16`)
/// with `tensor_scale_secondary` + `bias`, native 8-bit integer (`W8A8 INT8`) and 8-bit float (`W8A8 FP8`),
/// and activation-only 64-point Walsh-Hadamard (`H_64`) execution (`N = 1` and `N = 16`).
///
/// Exactness: Activation-only `H_64` rotates input activations in integer butterfly registers on
/// GPU so pre-rotated weight slices execute directly on Matrix Cores without inverse weight rotation.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `HipBackend::new`, `encode_bitlock_v3`, `inverse_h64_block_exact`,
/// `Lsi4Runtime::exec_linear_desc`, `check_bh_new_7`.
#[test]
fn test_435_live_hip_wmma_native_dtypes_and_h64_parity() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        gpu_is_idle(),
        "GPU busy_percent > 20% — wait for queue idleness before live GPU test"
    );

    let hip = HipBackend::new().expect("HIP GPU backend must initialize on this host");
    let rt_hip = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_HIP,
        ..Default::default()
    }))
    .unwrap();
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();

    // 1) use_float_direct across all 3 native float dtypes (BF16, F16, F32) with V3 chunks & N=16
    {
        let m = 32usize;
        let k = 128usize;
        let n = 16usize;
        for &(dt_code, dt_u8) in &[
            (DtypeCode::BF16, LSI4_DTYPE_BF16),
            (DtypeCode::F16, LSI4_DTYPE_F16),
            (DtypeCode::F32, LSI4_DTYPE_F32),
        ] {
            let w_f32: Vec<f32> = (0..(m * k))
                .map(|i| (((i * 7) % 13) as f32 - 6.0) * 0.125)
                .collect();
            let w_raw = encode_f32_to_bytes(&w_f32, dt_u8);
            let enc = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    native_dtype: dt_code,
                    role: TensorRole::LinearWeight2D,
                    m_rows: m as u32,
                    k_cols: k as u32,
                    accuracy_mode: AccuracyMode::OutputReferred,
                    ..Default::default()
                },
                &w_raw,
            )
            .unwrap();
            let x_f32: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.13).sin()).collect();
            let x_raw = encode_f32_to_bytes(&x_f32, dt_u8);
            let elem_b = if dt_u8 == LSI4_DTYPE_F32 { 4 } else { 2 };

            let d_p = hip.upload_bytes(&enc.payload).unwrap();
            let d_x = hip.upload_bytes(&x_raw).unwrap();
            let d_y = hip.alloc_bytes(m * n * elem_b).unwrap();
            rt_hip
                .exec_linear_desc(
                    &enc.desc,
                    d_p.as_raw_ptr(),
                    enc.payload.len(),
                    None,
                    d_x.as_raw_ptr(),
                    d_y.as_raw_ptr(),
                    dt_u8,
                    dt_u8,
                    n as u32,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    std::ptr::null_mut(),
                )
                .unwrap();
            let mut y_hip = vec![0u8; m * n * elem_b];
            hip.download_bytes_async(&mut y_hip, d_y.as_raw_ptr(), std::ptr::null_mut())
                .unwrap();
            hip.device_synchronize().unwrap();

            let mut y_cpu = vec![0u8; m * n * elem_b];
            rt_cpu
                .exec_linear_desc(
                    &enc.desc,
                    enc.payload.as_ptr() as *const c_void,
                    enc.payload.len(),
                    None,
                    x_raw.as_ptr() as *const c_void,
                    y_cpu.as_mut_ptr() as *mut c_void,
                    dt_u8,
                    dt_u8,
                    n as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
            let got = decode_bytes_to_f64_vec(&y_hip, m * n, dt_u8);
            let ref_v = decode_bytes_to_f64_vec(&y_cpu, m * n, dt_u8);
            if dt_u8 == LSI4_DTYPE_F32 {
                let max_abs = got
                    .iter()
                    .zip(ref_v.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(max_abs <= 1e-4, "float_direct dt=F32 max_abs={}", max_abs);
            } else {
                let bh = check_bh_new_7(&got, &ref_v, dt_u8, 1.5);
                assert!(bh.passed, "float_direct dt={} failed: {:?}", dt_u8, bh);
            }
        }
    }

    // 2) NVFP4 W4A16 with tensor_scale_secondary + bias across F16 & BF16 WMMA fast path (N=16)
    {
        let m = 32usize;
        let k = 128usize;
        let n = 16usize;
        let nibs: Vec<u8> = (0..(m * k)).map(|i| ((i * 5 + 3) % 16) as u8).collect();
        let w_raw = pack_4bit(&nibs);
        let sc_bytes: Vec<u8> = (0..(m * (k / 16)))
            .map(|i| f32_to_ue4m3_byte_exact(0.5 + ((i % 4) as f32) * 0.25))
            .collect();
        let s2 = 0.25f32;
        let d_w = hip.upload_bytes(&w_raw).unwrap();
        let d_sc = hip.upload_bytes(&sc_bytes).unwrap();
        let d_s2 = hip.upload_bytes(&s2.to_le_bytes()).unwrap();

        for &act_dt in &[LSI4_DTYPE_F16, LSI4_DTYPE_BF16] {
            let bias_vals: Vec<f32> = (0..m).map(|i| ((i as f32) - 16.0) * 0.0625).collect();
            let bias_raw = encode_f32_to_bytes(&bias_vals, act_dt);
            let d_bias = hip.upload_bytes(&bias_raw).unwrap();

            let mut desc = TensorRuntimeDesc::default();
            desc.magic_ver = LSI4_DESC_MAGIC_V3;
            desc.role = TensorRole::LinearWeight2D as u8;
            desc.native_dtype = LSI4_DTYPE_NVFP4;
            desc.m_rows = m as u32;
            desc.k_cols = k as u32;
            desc.flags = DESC_FLAG_IS_PASSTHROUGH
                | DESC_FLAG_HAS_SCALE
                | DESC_FLAG_HAS_SCALE2
                | DESC_FLAG_HAS_BIAS;
            desc.tensor_scale_secondary = s2;

            let mut aux = Lsi4AuxTensors::default();
            aux.scale_dtype = LSI4_DTYPE_UE4M3;
            aux.scale_kind = LSI4_SCALE_PER_BLK16;
            aux.bias_dtype = act_dt;
            aux.scale_rows = m as u32;
            aux.scale_cols = (k / 16) as u32;
            aux.group_size = 16;
            aux.weight_scale_ptr = d_sc.as_raw_ptr() as *const c_void;
            aux.weight_scale_2_ptr = d_s2.as_raw_ptr() as *const c_void;
            aux.bias_ptr = d_bias.as_raw_ptr() as *const c_void;
            aux.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;

            let mut host_aux = aux;
            host_aux.weight_scale_ptr = sc_bytes.as_ptr() as *const c_void;
            host_aux.weight_scale_2_ptr = &s2 as *const f32 as *const c_void;
            host_aux.bias_ptr = bias_raw.as_ptr() as *const c_void;
            host_aux.aux_mem_flags = LSI4_AUX_MEM_HOST;

            let x_vals: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.19).cos()).collect();
            let x_raw = encode_f32_to_bytes(&x_vals, act_dt);
            let d_x = hip.upload_bytes(&x_raw).unwrap();
            let d_y = hip.alloc_bytes(m * n * 2).unwrap();
            rt_hip
                .exec_linear_desc(
                    &desc,
                    d_w.as_raw_ptr(),
                    w_raw.len(),
                    Some(&aux),
                    d_x.as_raw_ptr(),
                    d_y.as_raw_ptr(),
                    act_dt,
                    act_dt,
                    n as u32,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    std::ptr::null_mut(),
                )
                .unwrap();
            let mut y_hip = vec![0u8; m * n * 2];
            hip.download_bytes_async(&mut y_hip, d_y.as_raw_ptr(), std::ptr::null_mut())
                .unwrap();
            hip.device_synchronize().unwrap();

            let mut y_cpu = vec![0u8; m * n * 2];
            rt_cpu
                .exec_linear_desc(
                    &desc,
                    w_raw.as_ptr() as *const c_void,
                    w_raw.len(),
                    Some(&host_aux),
                    x_raw.as_ptr() as *const c_void,
                    y_cpu.as_mut_ptr() as *mut c_void,
                    act_dt,
                    act_dt,
                    n as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
            let got = decode_bytes_to_f64_vec(&y_hip, m * n, act_dt);
            let ref_v = decode_bytes_to_f64_vec(&y_cpu, m * n, act_dt);
            let bh = check_bh_new_7(&got, &ref_v, act_dt, 1.5);
            assert!(bh.passed, "NVFP4 WMMA act_dt={} failed: {:?}", act_dt, bh);
        }
    }

    // 3) Native W8A8 INT8 & Native W8A8 FP8
    {
        let m = 32usize;
        let k = 128usize;
        let n = 16usize;

        let w_i8: Vec<u8> = (0..(m * k)).map(|i| (((i % 15) as i8) - 7) as u8).collect();
        let x_i8: Vec<u8> = (0..(n * k)).map(|i| (((i % 11) as i8) - 5) as u8).collect();
        let mut desc_i8 = TensorRuntimeDesc::default();
        desc_i8.magic_ver = LSI4_DESC_MAGIC_V3;
        desc_i8.role = TensorRole::LinearWeight2D as u8;
        desc_i8.native_dtype = LSI4_DTYPE_I8;
        desc_i8.m_rows = m as u32;
        desc_i8.k_cols = k as u32;
        desc_i8.flags = DESC_FLAG_IS_PASSTHROUGH;

        let d_wi8 = hip.upload_bytes(&w_i8).unwrap();
        let d_xi8 = hip.upload_bytes(&x_i8).unwrap();
        let d_yi8 = hip.alloc_bytes(m * n * 2).unwrap();
        rt_hip
            .exec_linear_desc(
                &desc_i8,
                d_wi8.as_raw_ptr(),
                w_i8.len(),
                None,
                d_xi8.as_raw_ptr(),
                d_yi8.as_raw_ptr(),
                LSI4_DTYPE_I8,
                LSI4_DTYPE_BF16,
                n as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                std::ptr::null_mut(),
            )
            .unwrap();
        let mut y_i8_hip = vec![0u8; m * n * 2];
        hip.download_bytes_async(&mut y_i8_hip, d_yi8.as_raw_ptr(), std::ptr::null_mut())
            .unwrap();
        hip.device_synchronize().unwrap();
        let mut y_i8_cpu = vec![0u8; m * n * 2];
        rt_cpu
            .exec_linear_desc(
                &desc_i8,
                w_i8.as_ptr() as *const c_void,
                w_i8.len(),
                None,
                x_i8.as_ptr() as *const c_void,
                y_i8_cpu.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_I8,
                LSI4_DTYPE_BF16,
                n as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        let got_i8 = decode_bytes_to_f64_vec(&y_i8_hip, m * n, LSI4_DTYPE_BF16);
        let ref_i8 = decode_bytes_to_f64_vec(&y_i8_cpu, m * n, LSI4_DTYPE_BF16);
        let bh_i8 = check_bh_new_7(&got_i8, &ref_i8, LSI4_DTYPE_BF16, 1.5);
        assert!(bh_i8.passed, "W8A8 INT8 HIP parity failed: {:?}", bh_i8);

        let w_f8: Vec<u8> = (0..(m * k))
            .map(|i| f32_to_e4m3fn_signed_byte_rne((((i % 13) as f32) - 6.0) * 0.25))
            .collect();
        let x_f8: Vec<u8> = (0..(n * k))
            .map(|i| f32_to_e4m3fn_signed_byte_rne((((i % 9) as f32) - 4.0) * 0.25))
            .collect();
        let mut desc_f8 = TensorRuntimeDesc::default();
        desc_f8.magic_ver = LSI4_DESC_MAGIC_V3;
        desc_f8.role = TensorRole::LinearWeight2D as u8;
        desc_f8.native_dtype = LSI4_DTYPE_F8_E4M3;
        desc_f8.m_rows = m as u32;
        desc_f8.k_cols = k as u32;
        desc_f8.flags = DESC_FLAG_IS_PASSTHROUGH;

        let d_wf8 = hip.upload_bytes(&w_f8).unwrap();
        let d_xf8 = hip.upload_bytes(&x_f8).unwrap();
        let d_yf8 = hip.alloc_bytes(m * n * 2).unwrap();
        rt_hip
            .exec_linear_desc(
                &desc_f8,
                d_wf8.as_raw_ptr(),
                w_f8.len(),
                None,
                d_xf8.as_raw_ptr(),
                d_yf8.as_raw_ptr(),
                LSI4_DTYPE_F8_E4M3,
                LSI4_DTYPE_BF16,
                n as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                std::ptr::null_mut(),
            )
            .unwrap();
        let mut y_f8_hip = vec![0u8; m * n * 2];
        hip.download_bytes_async(&mut y_f8_hip, d_yf8.as_raw_ptr(), std::ptr::null_mut())
            .unwrap();
        hip.device_synchronize().unwrap();
        let mut y_f8_cpu = vec![0u8; m * n * 2];
        rt_cpu
            .exec_linear_desc(
                &desc_f8,
                w_f8.as_ptr() as *const c_void,
                w_f8.len(),
                None,
                x_f8.as_ptr() as *const c_void,
                y_f8_cpu.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_F8_E4M3,
                LSI4_DTYPE_BF16,
                n as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        let got_f8 = decode_bytes_to_f64_vec(&y_f8_hip, m * n, LSI4_DTYPE_BF16);
        let ref_f8 = decode_bytes_to_f64_vec(&y_f8_cpu, m * n, LSI4_DTYPE_BF16);
        let bh_f8 = check_bh_new_7(&got_f8, &ref_f8, LSI4_DTYPE_BF16, 1.5);
        assert!(bh_f8.passed, "W8A8 FP8 HIP parity failed: {:?}", bh_f8);
    }

    // 4) Activation-only H_64 execution on HIP for N=1 and N=16
    {
        let m = 32usize;
        let k = 128usize;
        let seed = 0x55AA_1234_9988_7766u64;
        let mut w_raw = Vec::with_capacity(m * k * 2);
        for r in 0..m {
            for blk in 0..(k / 64) {
                let signs = block64_rademacher_signs(seed, blk as u64);
                let mut h_in = [0.0f64; 64];
                for j in 0..20 {
                    h_in[j] = 7.0;
                }
                h_in[20] = if (r % 2) == 0 { 1.0 } else { -1.0 };
                let w_blk = inverse_h64_block_exact(&h_in, signs);
                for &v in &w_blk {
                    w_raw.extend_from_slice(&f32_to_bf16_bits_rne_nan_safe(v as f32).to_le_bytes());
                }
            }
        }
        let enc_h64 = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                role: TensorRole::LinearWeight2D,
                m_rows: m as u32,
                k_cols: k as u32,
                accuracy_mode: AccuracyMode::OutputReferred,
                transform_kind: Some(TransformKind::Wht64Dyadic),
                sign_seed_u64: seed,
                ..Default::default()
            },
            &w_raw,
        )
        .unwrap();
        let (_, entries) = parse_v3_payload_directory(&enc_h64.payload).unwrap();
        assert!(entries.iter().any(|e| {
            (e.plane_flags & PLANE_FLAG_H64) != 0
                && matches!(e.encoding, ENC_H64_SLICE1_INT4 | ENC_MULTI_SLICE_INT4)
        }));
        let d_ph = hip.upload_bytes(&enc_h64.payload).unwrap();

        for &nh in &[1usize, 16usize] {
            let x_vals: Vec<f32> = (0..(nh * k)).map(|i| ((i as f32) * 0.21).sin() * 1.5).collect();
            let x_raw = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);
            let d_xh = hip.upload_bytes(&x_raw).unwrap();
            let d_yh = hip.alloc_bytes(m * nh * 2).unwrap();
            rt_hip
                .exec_linear_desc(
                    &enc_h64.desc,
                    d_ph.as_raw_ptr(),
                    enc_h64.payload.len(),
                    None,
                    d_xh.as_raw_ptr(),
                    d_yh.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    nh as u32,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    std::ptr::null_mut(),
                )
                .unwrap();
            let mut yh_hip = vec![0u8; m * nh * 2];
            hip.download_bytes_async(&mut yh_hip, d_yh.as_raw_ptr(), std::ptr::null_mut())
                .unwrap();
            hip.device_synchronize().unwrap();

            let mut yh_cpu = vec![0u8; m * nh * 2];
            rt_cpu
                .exec_linear_desc(
                    &enc_h64.desc,
                    enc_h64.payload.as_ptr() as *const c_void,
                    enc_h64.payload.len(),
                    None,
                    x_raw.as_ptr() as *const c_void,
                    yh_cpu.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    nh as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
            let got = decode_bytes_to_f64_vec(&yh_hip, m * nh, LSI4_DTYPE_BF16);
            let ref_v = decode_bytes_to_f64_vec(&yh_cpu, m * nh, LSI4_DTYPE_BF16);
            let bh = check_bh_new_7(&got, &ref_v, LSI4_DTYPE_BF16, 1.5);
            assert!(
                bh.passed,
                "Activation-only H64 HIP parity failed for N={}: {:?}",
                nh, bh
            );
        }
    }
}

/// Verify compiled C-ABI linear plans (`lsi4_linear_plan_create` / `lsi4_exec_linear_plan`),
/// sibling `Q/K/V` sign-seed sharing (`derive_sibling_sign_seed_u64`), quantized input-activation
/// cache hits (`act_cache_hits >= 4`), in-place activation mutation invalidation (`seen_slots_mask`
/// slot-0 re-entry), GPU `embed_tokens` gather (`embed_gpu_launches >= 1`), `0` scratch unpack
/// launches, and `0` host stream synchronizations during device-to-device decode.
///
/// Exactness: Sibling `q_proj`, `k_proj`, and `v_proj` layers share an identical Rademacher sign
/// seed so quantized `H_64` input activations computed for `q_proj` are reused verbatim by `k_proj`
/// and `v_proj`, while re-entering slot `0` invalidates the cached activation buffer when `d_x` is
/// mutated in place.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `derive_sibling_sign_seed_u64`, `lsi4_runtime_create`, `lsi4_linear_plan_create`,
/// `lsi4_runtime_reset_telemetry`, `lsi4_exec_embed_desc`, `lsi4_exec_linear_plan`,
/// `lsi4_runtime_get_telemetry`, `lsi4_linear_plan_destroy`, `lsi4_runtime_destroy`.
#[test]
fn test_matrix_core_plan_act_cache_and_zero_unpack_telemetry() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        gpu_is_idle(),
        "GPU busy_percent > 20% — wait for queue idleness before live GPU test"
    );

    let hip = HipBackend::new().expect("HIP GPU backend must initialize on this host");
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();

    let mut opts = Lsi4RuntimeOpts::default();
    opts.backend_pref = LSI4_BACKEND_HIP;
    let mut ctx: *mut Lsi4Runtime = std::ptr::null_mut();
    let rc_create = unsafe { lsi4_runtime_create(&opts, &mut ctx) };
    assert_eq!(rc_create, 0);
    assert!(!ctx.is_null());

    let m = 48usize;
    let k = 128usize;
    let n = 4usize;

    let q_seed = derive_sibling_sign_seed_u64(
        "model.layers.0.self_attn.q_proj.weight",
        TensorRole::LinearWeight2D,
        k as u32,
    );
    let k_seed = derive_sibling_sign_seed_u64(
        "model.layers.0.self_attn.k_proj.weight",
        TensorRole::LinearWeight2D,
        k as u32,
    );
    let v_seed = derive_sibling_sign_seed_u64(
        "model.layers.0.self_attn.v_proj.weight",
        TensorRole::LinearWeight2D,
        k as u32,
    );
    let o_seed = derive_sibling_sign_seed_u64(
        "model.layers.0.self_attn.o_proj.weight",
        TensorRole::LinearWeight2D,
        k as u32,
    );
    assert_eq!(q_seed, k_seed);
    assert_eq!(q_seed, v_seed);

    let make_layer = |salt: usize, seed: u64| {
        let w_f32: Vec<f32> = (0..(m * k))
            .map(|i| (((i * (3 + salt) + salt * 11) % 29) as f32 - 14.0) * 0.0625)
            .collect();
        let w_raw = encode_f32_to_bytes(&w_f32, LSI4_DTYPE_BF16);
        let enc = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                role: TensorRole::LinearWeight2D,
                m_rows: m as u32,
                k_cols: k as u32,
                accuracy_mode: AccuracyMode::OutputReferred,
                transform_kind: Some(TransformKind::Wht64Dyadic),
                sign_seed_u64: seed,
                ..Default::default()
            },
            &w_raw,
        )
        .unwrap();
        let d_p = hip.upload_bytes(&enc.payload).unwrap();
        (enc, d_p)
    };

    let (enc_q, d_pq) = make_layer(1, q_seed);
    let (enc_k, d_pk) = make_layer(2, k_seed);
    let (enc_v, d_pv) = make_layer(3, v_seed);
    let (enc_o, d_po) = make_layer(4, o_seed);

    let v_vocab = 64usize;
    let emb_f32: Vec<f32> = (0..(v_vocab * k))
        .map(|i| (((i * 13 + 5) % 31) as f32 - 15.0) * 0.03125)
        .collect();
    let emb_raw = encode_f32_to_bytes(&emb_f32, LSI4_DTYPE_BF16);
    let enc_emb = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            role: TensorRole::EmbedOrTiedLmHead,
            m_rows: v_vocab as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            transform_kind: Some(TransformKind::Wht64Dyadic),
            sign_seed_u64: derive_sibling_sign_seed_u64(
                "model.embed_tokens.weight",
                TensorRole::EmbedOrTiedLmHead,
                k as u32,
            ),
            ..Default::default()
        },
        &emb_raw,
    )
    .unwrap();
    let d_pemb = hip.upload_bytes(&enc_emb.payload).unwrap();

    let plan_q = unsafe {
        lsi4_linear_plan_create(
            ctx,
            &enc_q.desc,
            d_pq.as_raw_ptr() as *const c_void,
            enc_q.payload.len(),
            std::ptr::null(),
            LSI4_MEM_HIP_DATA_HOST_DESC,
            (1u32 << 4) | 0,
        )
    };
    let plan_k = unsafe {
        lsi4_linear_plan_create(
            ctx,
            &enc_k.desc,
            d_pk.as_raw_ptr() as *const c_void,
            enc_k.payload.len(),
            std::ptr::null(),
            LSI4_MEM_HIP_DATA_HOST_DESC,
            (1u32 << 4) | 1,
        )
    };
    let plan_v = unsafe {
        lsi4_linear_plan_create(
            ctx,
            &enc_v.desc,
            d_pv.as_raw_ptr() as *const c_void,
            enc_v.payload.len(),
            std::ptr::null(),
            LSI4_MEM_HIP_DATA_HOST_DESC,
            (1u32 << 4) | 2,
        )
    };
    let plan_o = unsafe {
        lsi4_linear_plan_create(
            ctx,
            &enc_o.desc,
            d_po.as_raw_ptr() as *const c_void,
            enc_o.payload.len(),
            std::ptr::null(),
            LSI4_MEM_HIP_DATA_HOST_DESC,
            0,
        )
    };
    assert!(!plan_q.is_null() && !plan_k.is_null() && !plan_v.is_null() && !plan_o.is_null());

    let ids_step1: Vec<i64> = vec![3, 17, 42, 63];
    let d_ids = hip.upload_bytes(bytemuck::cast_slice(&ids_step1)).unwrap();
    let d_emb_out = hip.alloc_bytes(n * k * 2).unwrap();
    let rc_e0 = unsafe {
        lsi4_exec_embed_desc(
            ctx,
            &enc_emb.desc,
            d_pemb.as_raw_ptr() as *const c_void,
            enc_emb.payload.len(),
            std::ptr::null(),
            d_ids.as_raw_ptr() as *const c_void,
            LSI4_DTYPE_I64,
            d_emb_out.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            n as u32,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(rc_e0, 0);

    let x1_vals: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.17).sin()).collect();
    let x1_raw = encode_f32_to_bytes(&x1_vals, LSI4_DTYPE_BF16);
    let x2_vals: Vec<f32> = (0..(n * k))
        .map(|i| ((i as f32) * 0.31).cos() * 1.25)
        .collect();
    let x2_raw = encode_f32_to_bytes(&x2_vals, LSI4_DTYPE_BF16);

    let d_x = hip.upload_bytes(&x1_raw).unwrap();
    let d_yq1 = hip.alloc_bytes(m * n * 2).unwrap();
    let d_yk1 = hip.alloc_bytes(m * n * 2).unwrap();
    let d_yv1 = hip.alloc_bytes(m * n * 2).unwrap();
    let d_yo1 = hip.alloc_bytes(m * n * 2).unwrap();
    let d_yq2 = hip.alloc_bytes(m * n * 2).unwrap();
    let d_yk2 = hip.alloc_bytes(m * n * 2).unwrap();
    let d_yv2 = hip.alloc_bytes(m * n * 2).unwrap();
    hip.device_synchronize().unwrap();

    assert_eq!(unsafe { lsi4_runtime_reset_telemetry(ctx) }, 0);

    assert_eq!(
        unsafe {
            lsi4_exec_embed_desc(
                ctx,
                &enc_emb.desc,
                d_pemb.as_raw_ptr() as *const c_void,
                enc_emb.payload.len(),
                std::ptr::null(),
                d_ids.as_raw_ptr() as *const c_void,
                LSI4_DTYPE_I64,
                d_emb_out.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                n as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                std::ptr::null_mut(),
            )
        },
        0
    );

    for &(pl, out_b) in &[(plan_q, &d_yq1), (plan_k, &d_yk1), (plan_v, &d_yv1)] {
        assert_eq!(
            unsafe {
                lsi4_exec_linear_plan(
                    ctx,
                    pl,
                    d_x.as_raw_ptr() as *const c_void,
                    out_b.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n as u32,
                    std::ptr::null_mut(),
                )
            },
            0
        );
    }

    hip.upload_bytes_async(d_x.as_raw_ptr(), &x2_raw, std::ptr::null_mut())
        .unwrap();

    for &(pl, out_b) in &[
        (plan_q, &d_yq2),
        (plan_k, &d_yk2),
        (plan_v, &d_yv2),
        (plan_o, &d_yo1),
    ] {
        assert_eq!(
            unsafe {
                lsi4_exec_linear_plan(
                    ctx,
                    pl,
                    d_x.as_raw_ptr() as *const c_void,
                    out_b.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n as u32,
                    std::ptr::null_mut(),
                )
            },
            0
        );
    }

    let mut tel = Lsi4RuntimeTelemetry::default();
    assert_eq!(unsafe { lsi4_runtime_get_telemetry(ctx, &mut tel) }, 0);
    assert!(
        tel.matrix_core_launches >= 7,
        "expected >= 7 matrix_core_launches, got {:?}",
        tel
    );
    assert!(
        tel.act_cache_hits >= 4,
        "expected >= 4 act_cache_hits across Q/K/V, got {:?}",
        tel
    );
    assert!(
        tel.embed_gpu_launches >= 1,
        "expected >= 1 embed_gpu_launches, got {:?}",
        tel
    );
    assert_eq!(
        tel.scratch_unpack_launches, 0,
        "expected 0 scratch_unpack_launches, got {:?}",
        tel
    );
    assert_eq!(
        tel.stream_sync_calls, 0,
        "expected 0 stream_sync_calls during device-to-device decode, got {:?}",
        tel
    );

    let mut yk1_h = vec![0u8; m * n * 2];
    let mut yk2_h = vec![0u8; m * n * 2];
    let mut emb_h = vec![0u8; n * k * 2];
    hip.download_bytes_async(&mut yk1_h, d_yk1.as_raw_ptr(), std::ptr::null_mut())
        .unwrap();
    hip.download_bytes_async(&mut yk2_h, d_yk2.as_raw_ptr(), std::ptr::null_mut())
        .unwrap();
    hip.download_bytes_async(&mut emb_h, d_emb_out.as_raw_ptr(), std::ptr::null_mut())
        .unwrap();
    hip.device_synchronize().unwrap();

    let mut yk1_cpu = vec![0u8; m * n * 2];
    let mut yk2_cpu = vec![0u8; m * n * 2];
    rt_cpu
        .exec_linear_desc(
            &enc_k.desc,
            enc_k.payload.as_ptr() as *const c_void,
            enc_k.payload.len(),
            None,
            x1_raw.as_ptr() as *const c_void,
            yk1_cpu.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n as u32,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    rt_cpu
        .exec_linear_desc(
            &enc_k.desc,
            enc_k.payload.as_ptr() as *const c_void,
            enc_k.payload.len(),
            None,
            x2_raw.as_ptr() as *const c_void,
            yk2_cpu.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n as u32,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();

    let bh1 = check_bh_new_7(
        &decode_bytes_to_f64_vec(&yk1_h, m * n, LSI4_DTYPE_BF16),
        &decode_bytes_to_f64_vec(&yk1_cpu, m * n, LSI4_DTYPE_BF16),
        LSI4_DTYPE_BF16,
        1.5,
    );
    let bh2 = check_bh_new_7(
        &decode_bytes_to_f64_vec(&yk2_h, m * n, LSI4_DTYPE_BF16),
        &decode_bytes_to_f64_vec(&yk2_cpu, m * n, LSI4_DTYPE_BF16),
        LSI4_DTYPE_BF16,
        1.5,
    );
    assert!(
        bh1.passed,
        "Step 1 K-proj cached activation parity failed: {:?}",
        bh1
    );
    assert!(
        bh2.passed,
        "Step 2 K-proj mutated in-place activation parity failed: {:?}",
        bh2
    );

    let mut emb_cpu = vec![0u8; n * k * 2];
    rt_cpu
        .exec_embed_desc(
            &enc_emb.desc,
            enc_emb.payload.as_ptr() as *const c_void,
            enc_emb.payload.len(),
            None,
            ids_step1.as_ptr() as *const c_void,
            LSI4_DTYPE_I64,
            emb_cpu.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            n as u32,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    let bh_emb = check_bh_new_7(
        &decode_bytes_to_f64_vec(&emb_h, n * k, LSI4_DTYPE_BF16),
        &decode_bytes_to_f64_vec(&emb_cpu, n * k, LSI4_DTYPE_BF16),
        LSI4_DTYPE_BF16,
        1.5,
    );
    assert!(
        bh_emb.passed,
        "GPU v3_embed_gather_gpu parity failed: {:?}",
        bh_emb
    );

    unsafe {
        lsi4_linear_plan_destroy(plan_q);
        lsi4_linear_plan_destroy(plan_k);
        lsi4_linear_plan_destroy(plan_v);
        lsi4_linear_plan_destroy(plan_o);
        lsi4_runtime_destroy(ctx);
    }
}

/// Verify (1) `LSI4_MEM_HIP_DATA_HOST_DESC` + `LSI4_AUX_MEM_HIP_DEVICE` honors explicit pointer
/// residency in `O(1)` (`pointer_query_calls() == 0` and `telemetry.stream_sync_calls == 0` across
/// steady-state descriptor and plan calls with device scalar `weight_scale_2_ptr` / `weight_scale_ptr`),
/// and (2) concurrent multi-stream `HipBlasLtState` execution across 2 non-blocking HIP streams orders
/// shared `ws_buf` and `shared_c_scratch` via non-blocking HIP events (`hipStreamWaitEvent`,
/// `telemetry.stream_sync_calls == 0`, `0` cross-stream data races).
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `lsi4_exec_linear_desc`, `lsi4_linear_plan_create`, `lsi4_exec_linear_plan`,
/// `lsi4_embed_plan_create`, `lsi4_exec_embed_plan`, `Lsi4Runtime::pointer_query_calls`,
/// `lsi4_runtime_get_telemetry`.
#[test]
fn test_hip_data_host_desc_zero_pointer_queries_and_multistream_hipblaslt_events() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_is_idle() {
        eprintln!("Skipping HIP zero-pointer-query / multi-stream HipBlasLt test: GPU busy or absent.");
        return;
    }

    let hip_opts = Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_HIP,
        flags: 1,
        ..Default::default()
    };
    let mut ctx: *mut Lsi4Runtime = std::ptr::null_mut();
    if unsafe { lsi4_runtime_create(&hip_opts, &mut ctx) } != 0 || ctx.is_null() {
        return;
    }
    let rt_hip = unsafe { &*ctx };
    if rt_hip.active_backend != LSI4_BACKEND_HIP {
        unsafe { lsi4_runtime_destroy(ctx) };
        return;
    }
    let hip = rt_hip.hip.as_ref().unwrap();
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();

    // Part A: `LSI4_MEM_HIP_DATA_HOST_DESC` + `LSI4_AUX_MEM_HIP_DEVICE` -> 0 pointer queries & 0 syncs.
    let m = 64usize;
    let k = 64usize;
    let n = 4usize;
    let w_i8: Vec<u8> = (0..(m * k)).map(|i| (((i * 7 + 3) % 15) as i8 - 7) as u8).collect();
    let enc_w = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::I8,
            role: TensorRole::LinearWeight2D,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &w_i8,
    )
    .unwrap();
    let d_planes = hip.upload_bytes(&enc_w.payload).unwrap();
    let s2_val = 0.25f32;
    let sc_scalar = 0.5f32;
    let d_s2 = hip.upload_bytes(&s2_val.to_le_bytes()).unwrap();
    let d_sc = hip.upload_bytes(&sc_scalar.to_le_bytes()).unwrap();
    let row_sc: Vec<f32> = (0..m).map(|r| 1.0 + (r as f32) * 0.015625).collect();
    let row_sc_bytes = encode_f32_to_bytes(&row_sc, LSI4_DTYPE_F32);
    let d_row_sc = hip.upload_bytes(&row_sc_bytes).unwrap();

    let mut aux_scalar_dev = Lsi4AuxTensors::default();
    aux_scalar_dev.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;
    aux_scalar_dev.scale_dtype = LSI4_DTYPE_F32;
    aux_scalar_dev.scale_kind = LSI4_SCALE_SCALAR;
    aux_scalar_dev.scale_rows = 1;
    aux_scalar_dev.scale_cols = 1;
    aux_scalar_dev.weight_scale_ptr = d_sc.as_raw_ptr() as *const c_void;
    aux_scalar_dev.weight_scale_2_ptr = d_s2.as_raw_ptr() as *const c_void;

    let mut aux_row_dev = Lsi4AuxTensors::default();
    aux_row_dev.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;
    aux_row_dev.scale_dtype = LSI4_DTYPE_F32;
    aux_row_dev.scale_kind = LSI4_SCALE_PER_ROW;
    aux_row_dev.scale_rows = m as u32;
    aux_row_dev.scale_cols = 1;
    aux_row_dev.weight_scale_ptr = d_row_sc.as_raw_ptr() as *const c_void;
    aux_row_dev.weight_scale_2_ptr = d_s2.as_raw_ptr() as *const c_void;

    let x_f32: Vec<f32> = (0..(n * k)).map(|i| (((i * 5 + 1) % 17) as f32 - 8.0) * 0.125).collect();
    let x_bf16 = encode_f32_to_bytes(&x_f32, LSI4_DTYPE_BF16);
    let d_x = hip.upload_bytes(&x_bf16).unwrap();
    let d_y = hip.alloc_bytes(n * m * 4).unwrap();
    let ids: [i64; 4] = [0, 3, 19, 63];
    let d_ids = hip.upload_bytes(bytemuck::cast_slice(&ids)).unwrap();
    let d_emb = hip.alloc_bytes(ids.len() * k * 2).unwrap();

    let s1 = hip.stream_create_nonblocking().unwrap();
    let s2 = hip.stream_create_nonblocking().unwrap();

    unsafe {
        // Warm scalar_f64_cache & v3_hip_cache once, then reset telemetry and verify 0 queries + 0 syncs!
        assert_eq!(
            lsi4_exec_linear_desc(
                ctx,
                &enc_w.desc,
                d_planes.as_raw_ptr() as *const c_void,
                enc_w.payload.len(),
                &aux_scalar_dev,
                d_x.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                s1,
            ),
            0
        );
        let lplan = lsi4_linear_plan_create(
            ctx,
            &enc_w.desc,
            d_planes.as_raw_ptr() as *const c_void,
            enc_w.payload.len(),
            &aux_row_dev,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            0,
        );
        let eplan = lsi4_embed_plan_create(
            ctx,
            &enc_w.desc,
            d_planes.as_raw_ptr() as *const c_void,
            enc_w.payload.len(),
            &aux_scalar_dev,
            LSI4_MEM_HIP_DATA_HOST_DESC,
        );
        assert!(!lplan.is_null() && !eplan.is_null());
        assert_eq!(
            lsi4_exec_linear_plan(
                ctx,
                lplan,
                d_x.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n as u32,
                s1,
            ),
            0
        );
        assert_eq!(
            lsi4_exec_embed_plan(
                ctx,
                eplan,
                d_ids.as_raw_ptr() as *const c_void,
                LSI4_DTYPE_I64,
                d_emb.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                ids.len() as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                s1,
            ),
            0
        );
        hip.stream_synchronize(s1).unwrap();
        assert_eq!(lsi4_runtime_reset_telemetry(ctx), 0);
        assert_eq!(rt_hip.pointer_query_calls(), 0);

        for _ in 0..4 {
            assert_eq!(
                lsi4_exec_linear_desc(
                    ctx,
                    &enc_w.desc,
                    d_planes.as_raw_ptr() as *const c_void,
                    enc_w.payload.len(),
                    &aux_scalar_dev,
                    d_x.as_raw_ptr() as *const c_void,
                    d_y.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_F32,
                    n as u32,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    s1,
                ),
                0
            );
            assert_eq!(
                lsi4_exec_linear_plan(
                    ctx,
                    lplan,
                    d_x.as_raw_ptr() as *const c_void,
                    d_y.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_F32,
                    n as u32,
                    s1,
                ),
                0
            );
            assert_eq!(
                lsi4_exec_embed_plan(
                    ctx,
                    eplan,
                    d_ids.as_raw_ptr() as *const c_void,
                    LSI4_DTYPE_I64,
                    d_emb.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    ids.len() as u32,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    s1,
                ),
                0
            );
        }

        let mut tel = Lsi4RuntimeTelemetry::default();
        assert_eq!(lsi4_runtime_get_telemetry(ctx, &mut tel), 0);
        assert_eq!(
            rt_hip.pointer_query_calls(),
            0,
            "LSI4_MEM_HIP_DATA_HOST_DESC + LSI4_AUX_MEM_HIP_DEVICE must incur 0 hipPointerGetAttributes calls"
        );
        assert_eq!(
            tel.stream_sync_calls, 0,
            "steady-state scalar-cached desc + plans must incur 0 stream_sync_calls"
        );

        lsi4_linear_plan_destroy(lplan);
        lsi4_embed_plan_destroy(eplan);
    }

    // Part B: Multi-stream concurrent HipBlasLt execution across `s1` and `s2` with shared workspace/scratch.
    if hip.has_hipblaslt() {
        let mh = 128usize;
        let kh = 128usize;
        let nh = 8usize;
        let w1_f32: Vec<f32> = (0..(mh * kh)).map(|i| (((i * 3 + 1) % 19) as f32 - 9.0) * 0.0625).collect();
        let w2_f32: Vec<f32> = (0..(mh * kh)).map(|i| (((i * 11 + 7) % 23) as f32 - 11.0) * 0.0625).collect();
        let w1_bf16 = encode_f32_to_bytes(&w1_f32, LSI4_DTYPE_BF16);
        let w2_bf16 = encode_f32_to_bytes(&w2_f32, LSI4_DTYPE_BF16);
        let xh_f32: Vec<f32> = (0..(nh * kh)).map(|i| (((i * 5 + 2) % 13) as f32 - 6.0) * 0.125).collect();
        let xh_bf16 = encode_f32_to_bytes(&xh_f32, LSI4_DTYPE_BF16);

        let d_w1 = hip.upload_bytes(&w1_bf16).unwrap();
        let d_w2 = hip.upload_bytes(&w2_bf16).unwrap();
        let d_xh = hip.upload_bytes(&xh_bf16).unwrap();
        let d_y1 = hip.alloc_bytes(nh * mh * 4).unwrap();
        let d_y2 = hip.alloc_bytes(nh * mh * 4).unwrap();

        let mut desc_raw = TensorRuntimeDesc::default();
        desc_raw.magic_ver = LSI4_DESC_MAGIC_V3;
        desc_raw.native_dtype = LSI4_DTYPE_BF16;
        desc_raw.flags = DESC_FLAG_IS_PASSTHROUGH;
        desc_raw.m_rows = mh as u32;
        desc_raw.k_cols = kh as u32;
        desc_raw.planes_byte_len = w1_bf16.len() as u64;

        unsafe {
            let p1 = lsi4_linear_plan_create(
                ctx,
                &desc_raw,
                d_w1.as_raw_ptr() as *const c_void,
                w1_bf16.len(),
                std::ptr::null(),
                LSI4_MEM_HIP_DATA_HOST_DESC,
                0,
            );
            let p2 = lsi4_linear_plan_create(
                ctx,
                &desc_raw,
                d_w2.as_raw_ptr() as *const c_void,
                w2_bf16.len(),
                std::ptr::null(),
                LSI4_MEM_HIP_DATA_HOST_DESC,
                0,
            );
            assert!(!p1.is_null() && !p2.is_null());

            // Warm heuristic/descriptor caches on both streams first, then reset telemetry.
            assert_eq!(
                lsi4_exec_linear_plan(
                    ctx,
                    p1,
                    d_xh.as_raw_ptr() as *const c_void,
                    d_y1.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_F32,
                    nh as u32,
                    s1,
                ),
                0
            );
            assert_eq!(
                lsi4_exec_linear_plan(
                    ctx,
                    p2,
                    d_xh.as_raw_ptr() as *const c_void,
                    d_y2.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_F32,
                    nh as u32,
                    s2,
                ),
                0
            );
            hip.stream_synchronize(s1).unwrap();
            hip.stream_synchronize(s2).unwrap();
            assert_eq!(lsi4_runtime_reset_telemetry(ctx), 0);

            // Alternate `s1` and `s2` rapidly without host syncs: `ws_ready_event` + `scratch_ready_event`
            // order shared `ws_buf` and `shared_c_scratch` on the GPU command processor (`0` host syncs).
            for _ in 0..6 {
                assert_eq!(
                    lsi4_exec_linear_plan(
                        ctx,
                        p1,
                        d_xh.as_raw_ptr() as *const c_void,
                        d_y1.as_raw_ptr(),
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_F32,
                        nh as u32,
                        s1,
                    ),
                    0
                );
                assert_eq!(
                    lsi4_exec_linear_plan(
                        ctx,
                        p2,
                        d_xh.as_raw_ptr() as *const c_void,
                        d_y2.as_raw_ptr(),
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_F32,
                        nh as u32,
                        s2,
                    ),
                    0
                );
            }

            let mut tel_ms = Lsi4RuntimeTelemetry::default();
            assert_eq!(lsi4_runtime_get_telemetry(ctx, &mut tel_ms), 0);
            assert_eq!(
                tel_ms.stream_sync_calls, 0,
                "multi-stream HipBlasLt ordering must use hipStreamWaitEvent with 0 host stream_sync_calls"
            );
            assert_eq!(rt_hip.pointer_query_calls(), 0);

            let mut y1_h = vec![0u8; nh * mh * 4];
            let mut y2_h = vec![0u8; nh * mh * 4];
            hip.download_bytes_async(&mut y1_h, d_y1.as_raw_ptr(), s1).unwrap();
            hip.download_bytes_async(&mut y2_h, d_y2.as_raw_ptr(), s2).unwrap();
            hip.stream_synchronize(s1).unwrap();
            hip.stream_synchronize(s2).unwrap();

            let mut y1_cpu = vec![0u8; nh * mh * 4];
            let mut y2_cpu = vec![0u8; nh * mh * 4];
            rt_cpu
                .exec_linear_desc(
                    &desc_raw,
                    w1_bf16.as_ptr() as *const c_void,
                    w1_bf16.len(),
                    None,
                    xh_bf16.as_ptr() as *const c_void,
                    y1_cpu.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_F32,
                    nh as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
            rt_cpu
                .exec_linear_desc(
                    &desc_raw,
                    w2_bf16.as_ptr() as *const c_void,
                    w2_bf16.len(),
                    None,
                    xh_bf16.as_ptr() as *const c_void,
                    y2_cpu.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_F32,
                    nh as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();

            let bh1 = check_bh_new_7(
                &decode_bytes_to_f64_vec(&y1_h, nh * mh, LSI4_DTYPE_F32),
                &decode_bytes_to_f64_vec(&y1_cpu, nh * mh, LSI4_DTYPE_F32),
                LSI4_DTYPE_BF16,
                1.5,
            );
            let bh2 = check_bh_new_7(
                &decode_bytes_to_f64_vec(&y2_h, nh * mh, LSI4_DTYPE_F32),
                &decode_bytes_to_f64_vec(&y2_cpu, nh * mh, LSI4_DTYPE_F32),
                LSI4_DTYPE_BF16,
                1.5,
            );
            assert!(bh1.passed, "stream 1 HipBlasLt parity failed: {:?}", bh1);
            assert!(bh2.passed, "stream 2 HipBlasLt parity failed: {:?}", bh2);

            lsi4_linear_plan_destroy(p1);
            lsi4_linear_plan_destroy(p2);
        }
    }

    hip.stream_destroy(s1).unwrap();
    hip.stream_destroy(s2).unwrap();
    unsafe { lsi4_runtime_destroy(ctx) };
}

#[test]
fn test_phase3b3_gpu_exec_meta_zero_d2h_zero_hipmalloc_and_dyadic_strips_hip() {
    use lsi4::codec::{
        decode_bitlock_v3, encode_canonical_gptq_awq_matrix_core, encode_canonical_int8_matrix_core,
        parse_gpu_exec_meta_from_payload, DisabledDtypesMask, LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS,
        LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS, PLANE_FLAG_CSR_PATCH,
    };

    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        gpu_is_idle(),
        "GPU busy_percent > 20% — wait for queue idleness before live GPU test"
    );

    let hip = HipBackend::new().expect("HIP GPU backend must initialize on this host");
    let rt_hip = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_HIP,
        ..Default::default()
    }))
    .unwrap();
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();

    // 1) Zero-weight-D2H & zero-hipMalloc in-place binding on HipDevice for Matrix-Core (subfmt 14 GPTQ & H_64) + ExactFunnel.
    let m = 64usize;
    let k = 256usize;
    let gs = 64usize;
    let ng = k / gs;
    let mut qw_u8 = vec![0u8; m * (k / 2)];
    for rg in 0..m {
        for kg in 0..k {
            let nib = ((rg * 5 + kg * 3) & 0xF) as u8;
            qw_u8[rg * (k / 2) + (kg / 2)] |= nib << ((kg & 1) * 4);
        }
    }
    let mut qz = vec![0u32; ng * (m / 8)];
    for g in 0..ng {
        for rg in 0..m {
            qz[g * (m / 8) + (rg / 8)] |= (((g + rg) % 6) as u32) << ((rg & 7) * 4);
        }
    }
    let mut sc_bf16 = Vec::with_capacity(ng * m * 2);
    for g in 0..ng {
        for rg in 0..m {
            let s = 0.0625f32 * (1.0 + ((g + rg) % 3) as f32 * 0.5);
            sc_bf16.extend_from_slice(&f32_to_bf16_bits_rne_nan_safe(s).to_le_bytes());
        }
    }
    let enc_gptq = encode_canonical_gptq_awq_matrix_core(
        &qw_u8,
        &sc_bf16,
        DtypeCode::BF16,
        Some(bytemuck::cast_slice(&qz)),
        true,
        None,
        gs,
        m,
        k,
        true,
        DisabledDtypesMask(0),
        1.0,
    )
    .unwrap();
    assert!(!enc_gptq.passthrough_preferred);
    let (_, meta_g, msl_g) = parse_gpu_exec_meta_from_payload(&enc_gptq.payload)
        .unwrap()
        .expect("GPTQ subfmt 14 must carry 256B-aligned PLANE_ID_GPU_EXEC_META");
    assert_eq!(meta_g.mc_num_buckets_u32, 1);

    let funnel_f32: Vec<f32> = (0..(m * k))
        .map(|i| (((i * 17 + 5) % 63) as f32 - 31.0) * (1.0 / 256.0))
        .collect();
    let funnel_bf16 = encode_f32_to_bytes(&funnel_f32, LSI4_DTYPE_BF16);
    let enc_funnel = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::EmbedOrTiedLmHead,
            enable_exact_funnel: true,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            ..Default::default()
        },
        &funnel_bf16,
    )
    .unwrap();
    let (_, meta_f, msl_f) = parse_gpu_exec_meta_from_payload(&enc_funnel.payload)
        .unwrap()
        .expect("ExactFunnel must carry 256B-aligned PLANE_ID_GPU_EXEC_META");
    assert_eq!(meta_f.row_err_count_u32 as usize, m);

    let d_gptq = hip.upload_bytes(&enc_gptq.payload).unwrap();
    let d_funnel = hip.upload_bytes(&enc_funnel.payload).unwrap();
    let n_tok = 4usize;
    let x_vals: Vec<f32> = (0..(n_tok * k))
        .map(|i| ((i as f32) * 0.13).sin() * 1.25)
        .collect();
    let x_bf16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);
    let d_x = hip.upload_bytes(&x_bf16).unwrap();
    let d_yg = hip.alloc_bytes(n_tok * m * 4).unwrap();
    let d_yf = hip.alloc_bytes(n_tok * m * 4).unwrap();

    // Warm stream workspace scratch once so steady-state & plan-bind hipMalloc count is strictly 0.
    rt_hip
        .exec_linear_desc(
            &enc_gptq.desc,
            d_gptq.as_raw_ptr(),
            enc_gptq.payload.len(),
            None,
            d_x.as_raw_ptr(),
            d_yg.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n_tok as u32,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            std::ptr::null_mut(),
        )
        .unwrap();
    let mut dummy_surv = 0u64;
    rt_hip
        .exec_lm_head_funnel_desc(
            &enc_funnel.desc,
            d_funnel.as_raw_ptr(),
            enc_funnel.payload.len(),
            None,
            d_x.as_raw_ptr(),
            d_yf.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n_tok as u32,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            std::ptr::null_mut(),
            Some(&mut dummy_surv),
        )
        .unwrap();

    // Upload fresh device copies at distinct VRAM addresses to exercise cold first-forward plan binding!
    let d_gptq2 = hip.upload_bytes(&enc_gptq.payload).unwrap();
    let d_funnel2 = hip.upload_bytes(&enc_funnel.payload).unwrap();
    hip.device_synchronize().unwrap();
    rt_hip.reset_telemetry();

    let plan_g = rt_hip
        .create_linear_plan(
            &enc_gptq.desc,
            d_gptq2.as_raw_ptr(),
            enc_gptq.payload.len(),
            None,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            0,
        )
        .unwrap();
    let plan_f = rt_hip
        .create_linear_plan(
            &enc_funnel.desc,
            d_funnel2.as_raw_ptr(),
            enc_funnel.payload.len(),
            None,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            0,
        )
        .unwrap();
    rt_hip
        .exec_linear_plan(
            &plan_g,
            d_x.as_raw_ptr(),
            d_yg.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n_tok as u32,
            std::ptr::null_mut(),
        )
        .unwrap();
    rt_hip
        .exec_lm_head_funnel_plan(
            &plan_f,
            d_x.as_raw_ptr(),
            d_yf.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n_tok as u32,
            std::ptr::null_mut(),
            None,
        )
        .unwrap();
    hip.device_synchronize().unwrap();

    assert_eq!(
        rt_hip.hip_malloc_calls(),
        0,
        "first-forward plan bind + execution with PLANE_ID_GPU_EXEC_META must perform 0 hipMalloc calls"
    );
    assert!(
        rt_hip.exec_meta_in_place_binds() >= 2,
        "expected >= 2 in-place PLANE_ID_GPU_EXEC_META binds, got {}",
        rt_hip.exec_meta_in_place_binds()
    );
    let max_expected_meta_d2h = (1024 + msl_g.len() + msl_f.len()) as u64;
    assert!(
        rt_hip.d2h_transfer_bytes() <= max_expected_meta_d2h,
        "D2H bytes {} exceeded compact header+meta ceiling {} (weight planes must NEVER be downloaded)",
        rt_hip.d2h_transfer_bytes(),
        max_expected_meta_d2h
    );

    // Steady-state forward must incur 0 D2H bytes and 0 hipMalloc calls.
    rt_hip.reset_telemetry();
    rt_hip
        .exec_linear_plan(
            &plan_g,
            d_x.as_raw_ptr(),
            d_yg.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n_tok as u32,
            std::ptr::null_mut(),
        )
        .unwrap();
    let tel_g = rt_hip.get_telemetry();
    assert_eq!(rt_hip.hip_malloc_calls(), 0);
    assert_eq!(rt_hip.d2h_transfer_bytes(), 0);
    assert!(tel_g.matrix_core_launches >= 1 && tel_g.scratch_unpack_launches == 0);

    let mut yg_hip = vec![0u8; n_tok * m * 4];
    let mut yf_hip = vec![0u8; n_tok * m * 4];
    hip.download_bytes_async(&mut yg_hip, d_yg.as_raw_ptr(), std::ptr::null_mut())
        .unwrap();
    hip.download_bytes_async(&mut yf_hip, d_yf.as_raw_ptr(), std::ptr::null_mut())
        .unwrap();
    hip.device_synchronize().unwrap();

    let mut yg_cpu = vec![0u8; n_tok * m * 4];
    let mut yf_cpu = vec![0u8; n_tok * m * 4];
    rt_cpu
        .exec_linear_desc(
            &enc_gptq.desc,
            enc_gptq.payload.as_ptr() as *const c_void,
            enc_gptq.payload.len(),
            None,
            x_bf16.as_ptr() as *const c_void,
            yg_cpu.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n_tok as u32,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    rt_cpu
        .exec_lm_head_funnel_desc(
            &enc_funnel.desc,
            enc_funnel.payload.as_ptr() as *const c_void,
            enc_funnel.payload.len(),
            None,
            x_bf16.as_ptr() as *const c_void,
            yf_cpu.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n_tok as u32,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
            None,
        )
        .unwrap();
    assert!(
        check_bh_new_7(
            &decode_bytes_to_f64_vec(&yg_hip, n_tok * m, LSI4_DTYPE_F32),
            &decode_bytes_to_f64_vec(&yg_cpu, n_tok * m, LSI4_DTYPE_F32),
            LSI4_DTYPE_BF16,
            1.5,
        )
        .passed
    );
    assert!(
        check_bh_new_7(
            &decode_bytes_to_f64_vec(&yf_hip, n_tok * m, LSI4_DTYPE_F32),
            &decode_bytes_to_f64_vec(&yf_cpu, n_tok * m, LSI4_DTYPE_F32),
            LSI4_DTYPE_BF16,
            1.5,
        )
        .passed
    );

    // 2) 32-lane 4-byte dyadic outlier strips (0 F64 GPU CSR) + speed-losing outlier routing to hipBLASLt.
    let m_out = 32usize;
    let k_out = 128usize;
    let mut sparse_outlier_bf16 = vec![0u8; m_out * k_out * 2];
    for r in 0..m_out {
        for c in 0..k_out {
            let idx = r * k_out + c;
            let bits: u16 = if c == 3 && r == 1 {
                0x0005u16 // BF16 subnormal + tiny exponent outlier vs 2^20 row
            } else if c == 0 && r == 1 {
                f32_to_bf16_bits_rne_nan_safe(1_048_576.0f32)
            } else if (c % 4) == 0 {
                f32_to_bf16_bits_rne_nan_safe(((r as f32) - 8.0) * 0.25)
            } else {
                0u16
            };
            sparse_outlier_bf16[idx * 2..idx * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    let enc_strip = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: m_out as u32,
            k_cols: k_out as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &sparse_outlier_bf16,
    )
    .unwrap();
    let (_, s_ents) = parse_v3_payload_directory(&enc_strip.payload).unwrap();
    assert!(
        !s_ents
            .iter()
            .any(|e| (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0),
        "GPU payload must emit 0 F64 CSR patch planes"
    );
    let (_, smeta, _) = parse_gpu_exec_meta_from_payload(&enc_strip.payload)
        .unwrap()
        .expect("sparse outlier tensor must carry PLANE_ID_GPU_EXEC_META");
    assert_ne!(
        smeta.meta_flags_u32
            & (LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS | LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS),
        0
    );
    let mut recon_strip = Vec::new();
    decode_bitlock_v3(&enc_strip.desc, &enc_strip.payload, &mut recon_strip).unwrap();
    assert_eq!(recon_strip, sparse_outlier_bf16, "dyadic strip round-trip must be bit-exact");

    let x_so = encode_f32_to_bytes(
        &(0..k_out).map(|i| ((i % 9) as f32 - 4.0) * 0.5).collect::<Vec<f32>>(),
        LSI4_DTYPE_BF16,
    );
    let d_strip = hip.upload_bytes(&enc_strip.payload).unwrap();
    let d_xso = hip.upload_bytes(&x_so).unwrap();
    let d_yso = hip.alloc_bytes(m_out * 4).unwrap();
    rt_hip
        .exec_linear_desc(
            &enc_strip.desc,
            d_strip.as_raw_ptr(),
            enc_strip.payload.len(),
            None,
            d_xso.as_raw_ptr(),
            d_yso.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            1,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            std::ptr::null_mut(),
        )
        .unwrap();
    let mut yso_hip = vec![0u8; m_out * 4];
    hip.download_bytes_async(&mut yso_hip, d_yso.as_raw_ptr(), std::ptr::null_mut())
        .unwrap();
    hip.device_synchronize().unwrap();
    let mut yso_cpu = vec![0u8; m_out * 4];
    rt_cpu
        .exec_linear_desc(
            &enc_strip.desc,
            enc_strip.payload.as_ptr() as *const c_void,
            enc_strip.payload.len(),
            None,
            x_so.as_ptr() as *const c_void,
            yso_cpu.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            1,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    assert!(
        check_bh_new_7(
            &decode_bytes_to_f64_vec(&yso_hip, m_out, LSI4_DTYPE_F32),
            &decode_bytes_to_f64_vec(&yso_cpu, m_out, LSI4_DTYPE_F32),
            LSI4_DTYPE_BF16,
            1.5,
        )
        .passed
    );

    // Speed-losing dense extreme-exponent tensor must route cleanly back to native hipBLASLt passthrough.
    let mut unquant_bf16 = Vec::with_capacity(m_out * k_out * 2);
    for r in 0..m_out {
        for c in 0..k_out {
            let exp8 = (1u16 + ((r * 37 + c * 53) % 240) as u16) << 7;
            let mant = ((r * 13 + c * 7 + 1) & 0x7F) as u16;
            unquant_bf16.extend_from_slice(&(exp8 | mant).to_le_bytes());
        }
    }
    let enc_unq = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: m_out as u32,
            k_cols: k_out as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &unquant_bf16,
    )
    .unwrap();
    assert_ne!(
        enc_unq.desc.flags & DESC_FLAG_IS_PASSTHROUGH,
        0,
        "speed-losing dense outliers must route to native passthrough"
    );
    let d_unq = hip.upload_bytes(&enc_unq.payload).unwrap();
    rt_hip.reset_telemetry();
    rt_hip
        .exec_linear_desc(
            &enc_unq.desc,
            d_unq.as_raw_ptr(),
            enc_unq.payload.len(),
            None,
            d_xso.as_raw_ptr(),
            d_yso.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            1,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            std::ptr::null_mut(),
        )
        .unwrap();
    let tel_unq = rt_hip.get_telemetry();
    assert!(
        tel_unq.hipblaslt_float_launches >= 1 && tel_unq.scratch_unpack_launches == 0,
        "passthrough native weights must execute on hipBLASLt (got {:?})",
        tel_unq
    );

    // 3) Live GPU Matrix-Core execution of canonical pre-swizzled INT8 (`subfmt 4`/`7`).
    let int8_w: Vec<u8> = (0..(m_out * k_out))
        .map(|i| if i % 2 == 0 { 0u8 } else { (((i % 11) as i8) - 5) as u8 })
        .collect();
    let enc_i8 = encode_canonical_int8_matrix_core(
        &int8_w,
        None,
        m_out,
        k_out,
        DisabledDtypesMask(0),
        1.0,
    )
    .unwrap();
    assert!(!enc_i8.passthrough_preferred);
    let d_i8 = hip.upload_bytes(&enc_i8.payload).unwrap();
    rt_hip.reset_telemetry();
    rt_hip
        .exec_linear_desc(
            &enc_i8.desc,
            d_i8.as_raw_ptr(),
            enc_i8.payload.len(),
            None,
            d_xso.as_raw_ptr(),
            d_yso.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            1,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            std::ptr::null_mut(),
        )
        .unwrap();
    assert!(rt_hip.get_telemetry().matrix_core_launches >= 1);
}

#[test]
fn test_phase3b3_mem_max_8m_strided_multichunk_streaming_hip_and_cpu() {
    use lsi4::packaging::memory_budget::MemBudget;
    use lsi4::runtime_exec::lsi4_exec_linear_strided_desc;

    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        gpu_is_idle(),
        "GPU busy_percent > 20% — wait for queue idleness before live GPU test"
    );

    let budget_8m = MemBudget::resolve("8M").unwrap();
    assert_eq!(budget_8m.limit_bytes, 8 * 1024 * 1024);
    assert!(budget_8m.target_chunk_bytes <= 2 * 1024 * 1024);

    let hip = HipBackend::new().expect("HIP GPU backend must initialize on this host");
    let mut opts_hip = Lsi4RuntimeOpts::default();
    opts_hip.backend_pref = LSI4_BACKEND_HIP;
    opts_hip.mem_max_bytes = 8 * 1024 * 1024;
    let mut ctx_hip: *mut Lsi4Runtime = std::ptr::null_mut();
    assert_eq!(unsafe { lsi4_runtime_create(&opts_hip, &mut ctx_hip) }, 0);
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        mem_max_bytes: 8 * 1024 * 1024,
        ..Default::default()
    }))
    .unwrap();

    let total_rows = 192usize;
    let chunk_rows = 64usize;
    let k = 256usize;
    let full_f32: Vec<f32> = (0..(total_rows * k))
        .map(|i| {
            if i % 3 == 0 {
                0.0
            } else {
                (((i * 7 + 3) % 15) as f32 - 7.0) * 0.125
            }
        })
        .collect();
    let full_bf16 = encode_f32_to_bytes(&full_f32, LSI4_DTYPE_BF16);
    let enc_full = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: total_rows as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            disabled_dtypes: lsi4::codec::DisabledDtypesMask(1 << 4), // keep subfmt 4/7/12 direct on 3A hsaco
            ..Default::default()
        },
        &full_bf16,
    )
    .unwrap();

    let mut chunk_encs = Vec::new();
    let mut chunk_devs = Vec::new();
    for ci in 0..3usize {
        let r0 = ci * chunk_rows;
        let sl = &full_bf16[r0 * k * 2..(r0 + chunk_rows) * k * 2];
        let enc_c = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: LSI4_DTYPE_BF16,
                role: TensorRole::LinearWeight2D,
                m_rows: chunk_rows as u32,
                k_cols: k as u32,
                accuracy_mode: AccuracyMode::OutputReferred,
                disabled_dtypes: lsi4::codec::DisabledDtypesMask(1 << 4),
                ..Default::default()
            },
            sl,
        )
        .unwrap();
        let d_c = hip.upload_bytes(&enc_c.payload).unwrap();
        chunk_devs.push(d_c);
        chunk_encs.push((r0, enc_c));
    }

    for &n_tok in &[1usize, 8usize] {
        let x_f32: Vec<f32> = (0..(n_tok * k))
            .map(|i| ((i as f32) * 0.19).cos() * 1.125)
            .collect();
        let x_bf16 = encode_f32_to_bytes(&x_f32, LSI4_DTYPE_BF16);
        let d_x = hip.upload_bytes(&x_bf16).unwrap();
        let d_y = hip.alloc_bytes(n_tok * total_rows * 4).unwrap();

        // Warm once, then verify 0 hipMalloc & 0 D2H storms on strided multi-chunk execution!
        for (ci, (r0, enc_c)) in chunk_encs.iter().enumerate() {
            let rc = unsafe {
                lsi4_exec_linear_strided_desc(
                    ctx_hip,
                    &enc_c.desc,
                    chunk_devs[ci].as_raw_ptr() as *const c_void,
                    enc_c.payload.len(),
                    std::ptr::null(),
                    d_x.as_raw_ptr() as *const c_void,
                    d_y.as_raw_ptr(),
                    *r0 as u32,
                    total_rows as u32,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_F32,
                    n_tok as u32,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(rc, 0);
        }
        hip.device_synchronize().unwrap();
        assert_eq!(unsafe { lsi4_runtime_reset_telemetry(ctx_hip) }, 0);

        for (ci, (r0, enc_c)) in chunk_encs.iter().enumerate() {
            let rc = unsafe {
                lsi4_exec_linear_strided_desc(
                    ctx_hip,
                    &enc_c.desc,
                    chunk_devs[ci].as_raw_ptr() as *const c_void,
                    enc_c.payload.len(),
                    std::ptr::null(),
                    d_x.as_raw_ptr() as *const c_void,
                    d_y.as_raw_ptr(),
                    *r0 as u32,
                    total_rows as u32,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_F32,
                    n_tok as u32,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(rc, 0);
        }
        let rt_ref = unsafe { &*ctx_hip };
        assert_eq!(rt_ref.hip_malloc_calls(), 0, "0 hipMalloc calls in steady-state strided chunks");
        assert_eq!(rt_ref.d2h_transfer_bytes(), 0, "0 D2H bytes in steady-state strided chunks");

        let mut y_hip_bytes = vec![0u8; n_tok * total_rows * 4];
        hip.download_bytes_async(&mut y_hip_bytes, d_y.as_raw_ptr(), std::ptr::null_mut())
            .unwrap();
        hip.device_synchronize().unwrap();

        let mut y_cpu_strided = vec![0u8; n_tok * total_rows * 4];
        for (r0, enc_c) in &chunk_encs {
            rt_cpu
                .exec_linear_strided_desc(
                    &enc_c.desc,
                    enc_c.payload.as_ptr() as *const c_void,
                    enc_c.payload.len(),
                    None,
                    x_bf16.as_ptr() as *const c_void,
                    y_cpu_strided.as_mut_ptr() as *mut c_void,
                    *r0 as u32,
                    total_rows as u32,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_F32,
                    n_tok as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
        }

        let mut y_cpu_full = vec![0u8; n_tok * total_rows * 4];
        rt_cpu
            .exec_linear_desc(
                &enc_full.desc,
                enc_full.payload.as_ptr() as *const c_void,
                enc_full.payload.len(),
                None,
                x_bf16.as_ptr() as *const c_void,
                y_cpu_full.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n_tok as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();

        assert_eq!(
            y_cpu_strided, y_cpu_full,
            "CPU strided multi-chunk output must match full matmul bit-for-bit for N={}",
            n_tok
        );
        assert!(
            check_bh_new_7(
                &decode_bytes_to_f64_vec(&y_hip_bytes, n_tok * total_rows, LSI4_DTYPE_F32),
                &decode_bytes_to_f64_vec(&y_cpu_full, n_tok * total_rows, LSI4_DTYPE_F32),
                LSI4_DTYPE_BF16,
                1.5,
            )
            .passed,
            "HIP strided multi-chunk output failed parity for N={}",
            n_tok
        );
    }

    unsafe { lsi4_runtime_destroy(ctx_hip) };
}
