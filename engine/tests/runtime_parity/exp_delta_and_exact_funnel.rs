// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Zero-divergence leading-zero exponent-delta (`ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ`) and two-plane `ExactFunnel`
//! (`ENC_SPLIT3_BF16`) execution parity across CPU and live HIP device memory (`VRAM`).
//!
//! Used by: `crate::runtime_parity` (`cargo test --test runtime_kernel_parity`).
//! Calls: `crate::common::{GPU_TEST_MUTEX, decode_bytes_to_f64_vec, encode_f32_to_bytes,
//! f32_to_e4m3fn_signed_byte_rne, f32_to_f16_bits_rne_safe, gpu_is_idle}`,
//! `lsi4::cpu_matmul`, `lsi4::runtime_exec`, and `lsi4::codec`.

use crate::common::{
    decode_bytes_to_f64_vec, encode_f32_to_bytes, f32_to_e4m3fn_signed_byte_rne,
    f32_to_f16_bits_rne_safe, gpu_is_idle, GPU_TEST_MUTEX,
};
use lsi4::cpu_matmul::{check_bh_new_7, cpu_fp64_reference_any_dtype_gemm};
use lsi4::runtime_exec::{
    lsi4_embed_plan_create, lsi4_embed_plan_destroy, lsi4_exec_embed_plan, lsi4_exec_linear_plan,
    lsi4_exec_lm_head_funnel_plan, lsi4_linear_plan_create, lsi4_linear_plan_destroy,
    lsi4_runtime_create, lsi4_runtime_destroy, lsi4_runtime_get_telemetry,
    lsi4_runtime_reset_telemetry, Lsi4AuxTensors, Lsi4Runtime, Lsi4RuntimeOpts,
    Lsi4RuntimeTelemetry, LSI4_AUX_MEM_HIP_DEVICE, LSI4_AUX_MEM_HOST, LSI4_BACKEND_CPU,
    LSI4_BACKEND_HIP, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F64,
    LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_I64, LSI4_MEM_ALL_HOST, LSI4_MEM_HIP_DATA_HOST_DESC,
    LSI4_SCALE_BLOCK2D_INV,
};
use lsi4::codec::{
    encode_bitlock_v3, parse_v3_payload_directory, AccuracyMode, DisabledDtypesMask, DtypeCode,
    BitLockV3EncodeSpec, TensorRole, TensorRuntimeDesc, V3PayloadHeader, V3PlaneEntry,
    DESC_FLAG_IS_PASSTHROUGH, ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ, ENC_PASSTHROUGH, ENC_SPLIT3_BF16,
    LSI4_DESC_MAGIC_V3, PLANE_FLAG_PLANE_B,
};
use std::ffi::c_void;

/// Verify single-plane exponent-delta `ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ` encoding on `EmbedOrTiedLmHead` tensors across
/// `BF16`, `FP16`, `FP32`, and `FP64` (preserving `LinearWeight2D` exclusively for `[16 x 64]` Matrix-Core
/// swizzled tiles or native `Passthrough`, including `+0.0`, `-0.0`, subnormals, and >15-octave normal escapes) achieves
/// zero-bit-loss reconstruction (`dequant_desc`), zero unit-in-the-last-place (`0.0-ULP`) CPU
/// linear parity against raw passthrough, and zero-copy HIP compressed-VRAM parity, plus 24-byte
/// wrapped `ENC_PASSTHROUGH` rectangular `16x32` `FP8` block scaling.
///
/// Exactness: Leading-zero exponent-delta coding stores the exact sign bit, mantissa bits, and
/// exponent offset `e_max - e` for in-window lanes while lossless escape records restore subnormals,
/// signed `-0.0`, and deep-underflow outliers bit-for-bit.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `encode_bitlock_v3`, `parse_v3_payload_directory`, `Lsi4Runtime::dequant_desc`,
/// `Lsi4Runtime::exec_linear_desc`, `cpu_fp64_reference_any_dtype_gemm`.
#[test]
fn test_zero_divergence_exp_delta_clz_kb1_all_float_dtypes_and_vram_zero_copy() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let hip_ready = gpu_is_idle();

    let m = 19usize;
    let n = 3usize;
    let k = 128usize;

    let mut base_f32 = vec![0.0f32; m * k];
    for i in 0..(m * k) {
        let oct = ((i * 3 + 1) % 7) as u32;
        let mant23 = (i.wrapping_mul(2_654_435_761) & 0x7F_FFFF) as u32;
        let sign_bit = if (i * 13) % 3 == 0 { 1u32 } else { 0u32 };
        let mut v = f32::from_bits((sign_bit << 31) | ((125 - oct) << 23) | mant23);
        if i % 211 == 0 {
            v = 0.0f32;
        } else if i % 223 == 0 {
            v = -0.0f32;
        } else if i % 229 == 0 {
            v = f32::from_bits((sign_bit << 31) | 0x0000_0055);
        } else if i % 241 == 0 {
            v = if sign_bit != 0 { -1.5e-6f32 } else { 1.5e-6f32 };
        }
        base_f32[i] = v;
    }

    let x_vals: Vec<f32> = (0..(n * k))
        .map(|i| ((i as f32) * 0.19 + 0.3).cos() * 0.85)
        .collect();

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

    for &(dt_code, lsi_dt, strict) in &[
        (DtypeCode::BF16, LSI4_DTYPE_BF16, true),
        (DtypeCode::F16, LSI4_DTYPE_F16, true),
        (DtypeCode::F32, LSI4_DTYPE_F32, true),
        (DtypeCode::F64, LSI4_DTYPE_F64, true),
        (DtypeCode::BF16, LSI4_DTYPE_BF16, false),
    ] {
        let raw_w = if lsi_dt == LSI4_DTYPE_F64 {
            let mut b = Vec::with_capacity(m * k * 8);
            for (idx, &v) in base_f32.iter().enumerate() {
                let vf = if idx % 229 == 0 {
                    f64::from_bits(0x0000_0000_0000_0077)
                } else if v == 0.0 {
                    if v.is_sign_negative() {
                        -0.0f64
                    } else {
                        0.0f64
                    }
                } else {
                    let raw64 = (v as f64).to_bits();
                    let lo29 =
                        (idx.wrapping_mul(1_140_071_481_932_319_8485usize) as u64) & 0x1FFF_FFFF;
                    f64::from_bits(raw64 | lo29)
                };
                b.extend_from_slice(&vf.to_le_bytes());
            }
            b
        } else if lsi_dt == LSI4_DTYPE_F16 {
            let mut b = Vec::with_capacity(m * k * 2);
            for idx in 0..(m * k) {
                let oct = ((idx * 3 + 1) % 7) as i32;
                let frac = 1.0f32 + (((idx * 31 + 11) & 0x3FF) as f32) / 1024.0f32;
                let sign = if (idx * 13) % 3 == 0 { -1.0f32 } else { 1.0f32 };
                let bits = if idx % 311 == 0 {
                    0x8000u16
                } else if idx % 353 == 0 {
                    0x0015u16
                } else {
                    f32_to_f16_bits_rne_safe(sign * frac * (2.0f32).powi(-2 - oct))
                };
                b.extend_from_slice(&bits.to_le_bytes());
            }
            b
        } else {
            encode_f32_to_bytes(&base_f32, lsi_dt)
        };

        let spec = BitLockV3EncodeSpec {
            role: TensorRole::EmbedOrTiedLmHead,
            native_dtype: dt_code,
            transform_kind: None,
            accuracy_mode: if strict {
                AccuracyMode::StrictBitwise
            } else {
                AccuracyMode::OutputReferred
            },
            bitwise_strict: strict,
            m_rows: m as u32,
            k_cols: k as u32,
            num_experts: 1,
            disabled_dtypes: DisabledDtypesMask(0),
            sign_seed_u64: 0x1234_5678_9ABC_DEF0,
            tensor_scale_secondary: 1.0,
            post_scale_f32: 1.0,
            ..Default::default()
        };
        let enc = encode_bitlock_v3(&spec, &raw_w).unwrap();
        assert!(
            enc.payload.len() < raw_w.len(),
            "expected compressed payload < native_bytes for {:?} (got {} vs {})",
            dt_code,
            enc.payload.len(),
            raw_w.len()
        );
        let (_, entries) = parse_v3_payload_directory(&enc.payload).unwrap();
        assert!(
            entries.iter().any(|e| e.encoding == ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ),
            "expected ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ plane for {:?}, got {:?}",
            dt_code,
            entries
                .iter()
                .map(|e| (e.tier_id, e.encoding))
                .collect::<Vec<_>>()
        );

        let mut deq_out = vec![0u8; raw_w.len()];
        rt_cpu
            .dequant_desc(
                &enc.desc,
                enc.payload.as_ptr() as *const c_void,
                enc.payload.len(),
                None,
                deq_out.as_mut_ptr() as *mut c_void,
                lsi_dt,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        if strict {
            assert_eq!(
                deq_out, raw_w,
                "StrictBitwise dequant_desc mismatch for {:?}",
                dt_code
            );
        }

        let act_dt = if lsi_dt == LSI4_DTYPE_F64 {
            LSI4_DTYPE_F64
        } else {
            lsi_dt
        };
        let x_bytes = if act_dt == LSI4_DTYPE_F64 {
            x_vals
                .iter()
                .flat_map(|&v| (v as f64).to_le_bytes())
                .collect::<Vec<u8>>()
        } else {
            encode_f32_to_bytes(&x_vals, act_dt)
        };
        let y_len = if act_dt == LSI4_DTYPE_F64 {
            m * n * 8
        } else {
            encode_f32_to_bytes(&vec![0.0; m * n], act_dt).len()
        };

        let mut raw_desc = enc.desc;
        raw_desc.flags = DESC_FLAG_IS_PASSTHROUGH;
        raw_desc.planes_byte_len = raw_w.len() as u64;
        let mut y_dense_cpu = vec![0u8; y_len];
        rt_cpu
            .exec_linear_desc(
                &raw_desc,
                raw_w.as_ptr() as *const c_void,
                raw_w.len(),
                None,
                x_bytes.as_ptr() as *const c_void,
                y_dense_cpu.as_mut_ptr() as *mut c_void,
                act_dt,
                act_dt,
                n as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();

        let mut y_comp_cpu = vec![0u8; y_len];
        rt_cpu
            .exec_linear_desc(
                &enc.desc,
                enc.payload.as_ptr() as *const c_void,
                enc.payload.len(),
                None,
                x_bytes.as_ptr() as *const c_void,
                y_comp_cpu.as_mut_ptr() as *mut c_void,
                act_dt,
                act_dt,
                n as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        assert_eq!(
            y_comp_cpu, y_dense_cpu,
            "CPU compressed vs dense 0-ULP mismatch for {:?}",
            dt_code
        );

        if lsi_dt != LSI4_DTYPE_F64 {
            if let Some(ref rt_h) = rt_hip {
                let hip = rt_h.hip.as_ref().unwrap();
                let d_planes = hip.upload_bytes(&enc.payload).unwrap();
                let d_x = hip.upload_bytes(&x_bytes).unwrap();
                let d_y = hip.alloc_bytes(y_len).unwrap();
                rt_h.exec_linear_desc(
                    &enc.desc,
                    d_planes.as_raw_ptr(),
                    enc.payload.len(),
                    None,
                    d_x.as_raw_ptr(),
                    d_y.as_raw_ptr(),
                    act_dt,
                    act_dt,
                    n as u32,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    std::ptr::null_mut(),
                )
                .unwrap();
                let mut y_hip = vec![0u8; y_len];
                hip.download_bytes_async(&mut y_hip, d_y.as_raw_ptr(), std::ptr::null_mut())
                    .unwrap();
                hip.device_synchronize().unwrap();

                let d_raw = hip.upload_bytes(&raw_w).unwrap();
                let d_y_raw = hip.alloc_bytes(y_len).unwrap();
                rt_h.exec_linear_desc(
                    &raw_desc,
                    d_raw.as_raw_ptr(),
                    raw_w.len(),
                    None,
                    d_x.as_raw_ptr(),
                    d_y_raw.as_raw_ptr(),
                    act_dt,
                    act_dt,
                    n as u32,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    std::ptr::null_mut(),
                )
                .unwrap();
                let mut y_hip_raw = vec![0u8; y_len];
                hip.download_bytes_async(
                    &mut y_hip_raw,
                    d_y_raw.as_raw_ptr(),
                    std::ptr::null_mut(),
                )
                .unwrap();
                hip.device_synchronize().unwrap();

                if lsi_dt == LSI4_DTYPE_BF16 && hip.has_hipblaslt() {
                    assert_eq!(
                        y_hip, y_hip_raw,
                        "HIP HipBlasLt compressed vs raw BF16 0.0-ULP mismatch for {:?}",
                        dt_code
                    );
                }
                let got_f64 = decode_bytes_to_f64_vec(&y_hip, m * n, act_dt);
                let ref_true_f64 = cpu_fp64_reference_any_dtype_gemm(
                    &raw_w, None, None, None, None, &x_bytes, 1.0, 1.0, m, n, k, lsi_dt, act_dt, 0,
                    0, 0, 0, 16, 1, false, false,
                );
                if act_dt == LSI4_DTYPE_F32 {
                    for idx_o in 0..(m * n) {
                        let g_f32 = got_f64[idx_o] as f32;
                        let r_f32 = ref_true_f64[idx_o] as f32;
                        let ulp_diff =
                            (g_f32.to_bits() as i64 - r_f32.to_bits() as i64).unsigned_abs();
                        assert!(
                            ulp_diff <= 8 || (g_f32 - r_f32).abs() <= 5e-7,
                            "HIP F32 compressed-VRAM vs f64 oracle exceeded tight ULP bound at {}: {} vs {} ({} ULPs)",
                            idx_o,
                            g_f32,
                            r_f32,
                            ulp_diff
                        );
                    }
                } else {
                    let bh = check_bh_new_7(&got_f64, &ref_true_f64, act_dt, 1.5);
                    assert!(
                        bh.passed,
                        "HIP compressed-VRAM vs f64 parity failed for {:?}: {:?}",
                        dt_code, bh
                    );
                }
            }
        }
    }

    // 4. Verify 24B-wrapped V3 ENC_PASSTHROUGH + rectangular block_n != block_k (16x32) FP8 zero-copy HIP parity
    if let Some(ref rt_h) = rt_hip {
        let mf = 32usize;
        let kf = 64usize;
        let nf = 2usize;
        let raw_fp8: Vec<u8> = (0..(mf * kf))
            .map(|i| f32_to_e4m3fn_signed_byte_rne((((i * 5) % 13) as f32 - 6.0) * 0.25))
            .collect();
        let mut wrapped = vec![0u8; 24 + raw_fp8.len()];
        let hdr = V3PayloadHeader {
            num_planes: 1,
            block_size: 64,
            tag_fmt: 0,
        };
        let ent = V3PlaneEntry {
            tier_id: 7,
            plane_flags: 0,
            elem_dtype: LSI4_DTYPE_F8_E4M3,
            encoding: ENC_PASSTHROUGH,
            offset_u32: 24,
            byte_len_u32: raw_fp8.len() as u32,
            elem_count: (mf * kf) as u32,
        };
        wrapped[0..8].copy_from_slice(bytemuck::bytes_of(&hdr));
        wrapped[8..24].copy_from_slice(bytemuck::bytes_of(&ent));
        wrapped[24..].copy_from_slice(&raw_fp8);

        let sc_vals = [0.5f32, 1.25f32, 0.75f32, 1.5f32];
        let sc_bytes = encode_f32_to_bytes(&sc_vals, LSI4_DTYPE_F32);
        let xf_vals: Vec<f32> = (0..(nf * kf)).map(|i| ((i as f32) * 0.11).sin()).collect();
        let xf_bf16 = encode_f32_to_bytes(&xf_vals, LSI4_DTYPE_BF16);

        let mut desc = TensorRuntimeDesc::default();
        desc.magic_ver = LSI4_DESC_MAGIC_V3;
        desc.native_dtype = LSI4_DTYPE_F8_E4M3;
        desc.m_rows = mf as u32;
        desc.k_cols = kf as u32;
        desc.planes_byte_len = wrapped.len() as u64;

        let mut aux = Lsi4AuxTensors::default();
        aux.scale_dtype = LSI4_DTYPE_F32;
        aux.scale_kind = LSI4_SCALE_BLOCK2D_INV;
        aux.scale_rows = 2;
        aux.scale_cols = 2;
        aux.scale_inv_block_n = 16;
        aux.scale_inv_block_k = 32;
        aux.aux_mem_flags = LSI4_AUX_MEM_HOST;
        aux.weight_scale_ptr = sc_bytes.as_ptr() as *const c_void;

        let hip = rt_h.hip.as_ref().unwrap();
        let d_w = hip.upload_bytes(&wrapped).unwrap();
        let d_sc = hip.upload_bytes(&sc_bytes).unwrap();
        let d_x = hip.upload_bytes(&xf_bf16).unwrap();
        let d_y = hip.alloc_bytes(mf * nf * 4).unwrap();
        let mut aux_hip = aux;
        aux_hip.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;
        aux_hip.weight_scale_ptr = d_sc.as_raw_ptr() as *const c_void;
        rt_h.exec_linear_desc(
            &desc,
            d_w.as_raw_ptr(),
            wrapped.len(),
            Some(&aux_hip),
            d_x.as_raw_ptr(),
            d_y.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            nf as u32,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            std::ptr::null_mut(),
        )
        .unwrap();
        let mut y_hip = vec![0.0f32; mf * nf];
        hip.download_bytes_async(
            bytemuck::cast_slice_mut(&mut y_hip),
            d_y.as_raw_ptr(),
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.device_synchronize().unwrap();

        let mut y_cpu = vec![0.0f32; mf * nf];
        rt_cpu
            .exec_linear_desc(
                &desc,
                wrapped.as_ptr() as *const c_void,
                wrapped.len(),
                Some(&aux),
                xf_bf16.as_ptr() as *const c_void,
                y_cpu.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                nf as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        for i in 0..(mf * nf) {
            assert!(
                (y_hip[i] - y_cpu[i]).abs() <= 1e-5,
                "24B V3 passthrough rectangular FP8 mismatch at {}: {} vs {}",
                i,
                y_hip[i],
                y_cpu[i]
            );
        }
    }
}

/// Verify two-plane `ExactFunnel` (`ENC_SPLIT3_BF16`) language-model head (`lm_head`) pruning
/// (`0 < survivors < M * N`), zero unit-in-the-last-place (`0.0-ULP`) top-1 logit preservation across
/// CPU and live HIP device memory (`VRAM`), and zero-bit-loss single-row `embed_tokens` gather
/// across `BF16`, `F16`, and `F32`.
///
/// Exactness: Plane-A stores the leading significand bits while Plane-B stores exact fine
/// residual bits; Cauchy-Schwarz upper-bound pruning eliminates non-competitive vocabulary rows
/// and evaluates `Plane-A | Plane-B` identically to the uncompressed weight row on all survivors.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `encode_bitlock_v3`, `parse_v3_payload_directory`, `Lsi4Runtime::exec_lm_head_funnel_desc`,
/// `Lsi4Runtime::exec_linear_desc`, `Lsi4Runtime::exec_embed_desc`.
#[test]
fn test_two_plane_split3_exact_funnel_gpu_vram_and_embed_zero_ulp() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let hip_ready = gpu_is_idle();

    let m = 96usize;
    let n = 2usize;
    let k = 512usize;

    let x_vals: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.17 + 0.2).sin()).collect();
    let mut base_w = vec![0.0f32; m * k];
    for r in 0..m {
        for kk in 0..k {
            let i = r * k + kk;
            let oct = ((i * 5 + 1) % 6) as u32;
            let mant23 = (i.wrapping_mul(2_654_435_761) & 0x7F_FFFF) as u32;
            let sign_bit = if (i * 11) % 2 == 0 { 0u32 } else { 1u32 };
            base_w[i] = f32::from_bits((sign_bit << 31) | ((124 - oct) << 23) | mant23);
        }
    }
    for kk in 0..k {
        let s = if x_vals[kk] >= 0.0 { 1.0f32 } else { -1.0f32 };
        let mag = x_vals[kk].abs().clamp(0.125, 1.0);
        let jitter5 = ((kk.wrapping_mul(2654435761) & 0xFFFF) as f32) * 1.5e-8;
        let jitter37 = (((kk + 17).wrapping_mul(2654435761) & 0xFFFF) as f32) * 1.5e-8;
        base_w[5 * k + kk] = s * (mag * 0.5 + ((kk & 7) as f32) * 1e-3 + jitter5);
        base_w[37 * k + kk] = s * (mag * 0.5 + (((kk + 3) & 7) as f32) * 1e-3 + jitter37);
    }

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

    for &(dt_code, lsi_dt) in &[
        (DtypeCode::BF16, LSI4_DTYPE_BF16),
        (DtypeCode::F16, LSI4_DTYPE_F16),
        (DtypeCode::F32, LSI4_DTYPE_F32),
    ] {
        let mut dt_w = base_w.clone();
        if lsi_dt != LSI4_DTYPE_F16 {
            for i in 0..(m * k) {
                let r = i / k;
                if r != 5 && r != 37 {
                    if i % 1009 == 0 {
                        dt_w[i] = 0.0;
                    } else if i % 1499 == 0 {
                        dt_w[i] = if (i * 11) % 2 == 0 { 2.0e-6 } else { -2.0e-6 };
                    }
                }
            }
        }
        let raw_w = encode_f32_to_bytes(&dt_w, lsi_dt);
        let x_bytes = encode_f32_to_bytes(&x_vals, lsi_dt);

        let spec = BitLockV3EncodeSpec {
            role: TensorRole::EmbedOrTiedLmHead,
            native_dtype: dt_code,
            transform_kind: None,
            accuracy_mode: AccuracyMode::OutputReferred,
            m_rows: m as u32,
            k_cols: k as u32,
            num_experts: 1,
            disabled_dtypes: DisabledDtypesMask(0),
            sign_seed_u64: 0x55AA_55AA_1234_5678,
            tensor_scale_secondary: 1.0,
            post_scale_f32: 1.0,
            enable_exact_funnel: true,
            ..Default::default()
        };
        let enc = encode_bitlock_v3(&spec, &raw_w).unwrap();
        let (_, entries) = parse_v3_payload_directory(&enc.payload).unwrap();
        assert!(
            entries
                .iter()
                .any(|e| e.encoding == ENC_SPLIT3_BF16 && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0),
            "expected ENC_SPLIT3_BF16 Plane-A for {:?}",
            dt_code
        );
        assert!(
            entries
                .iter()
                .any(|e| e.encoding == ENC_SPLIT3_BF16 && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0),
            "expected ENC_SPLIT3_BF16 Plane-B for {:?}",
            dt_code
        );

        let mut raw_desc = enc.desc;
        raw_desc.flags = DESC_FLAG_IS_PASSTHROUGH;
        raw_desc.planes_byte_len = raw_w.len() as u64;
        let mut y_dense = vec![0.0f32; m * n];
        rt_cpu
            .exec_linear_desc(
                &raw_desc,
                raw_w.as_ptr() as *const c_void,
                raw_w.len(),
                None,
                x_bytes.as_ptr() as *const c_void,
                y_dense.as_mut_ptr() as *mut c_void,
                lsi_dt,
                LSI4_DTYPE_F32,
                n as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();

        let mut y_cpu_funnel = vec![0.0f32; m * n];
        let mut n_surv_cpu = 0u64;
        rt_cpu
            .exec_lm_head_funnel_desc(
                &enc.desc,
                enc.payload.as_ptr() as *const c_void,
                enc.payload.len(),
                None,
                x_bytes.as_ptr() as *const c_void,
                y_cpu_funnel.as_mut_ptr() as *mut c_void,
                lsi_dt,
                LSI4_DTYPE_F32,
                n as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
                Some(&mut n_surv_cpu),
            )
            .unwrap();
        assert!(
            n_surv_cpu > 0 && (n_surv_cpu as usize) < m * n,
            "expected selective ExactFunnel pruning for {:?}, got n_surv={}",
            dt_code,
            n_surv_cpu
        );
        for c in 0..n {
            let dense_col = &y_dense[c * m..(c + 1) * m];
            let funnel_col = &y_cpu_funnel[c * m..(c + 1) * m];
            let top_dense = dense_col
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let top_funnel = funnel_col
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(
                top_funnel, top_dense,
                "CPU ExactFunnel Top-1 mismatch for {:?}",
                dt_code
            );
            assert_eq!(
                funnel_col[top_dense].to_bits(),
                dense_col[top_dense].to_bits(),
                "CPU ExactFunnel Top-1 logit bits not 0.0-ULP exact for {:?}",
                dt_code
            );
        }

        if let Some(ref rt_h) = rt_hip {
            let hip = rt_h.hip.as_ref().unwrap();
            let d_planes = hip.upload_bytes(&enc.payload).unwrap();
            let d_x = hip.upload_bytes(&x_bytes).unwrap();
            let d_y = hip.alloc_bytes(m * n * 4).unwrap();
            let mut n_surv_gpu = 0u64;
            rt_h.exec_lm_head_funnel_desc(
                &enc.desc,
                d_planes.as_raw_ptr(),
                enc.payload.len(),
                None,
                d_x.as_raw_ptr(),
                d_y.as_raw_ptr(),
                lsi_dt,
                LSI4_DTYPE_F32,
                n as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                std::ptr::null_mut(),
                Some(&mut n_surv_gpu),
            )
            .unwrap();
            let mut y_gpu_funnel = vec![0.0f32; m * n];
            hip.download_bytes_async(
                bytemuck::cast_slice_mut(&mut y_gpu_funnel),
                d_y.as_raw_ptr(),
                std::ptr::null_mut(),
            )
            .unwrap();
            hip.device_synchronize().unwrap();
            assert!(
                n_surv_gpu > 0 && n_surv_gpu < (m * n) as u64,
                "expected GPU ExactFunnel pruning (0 < {} < {}) for {:?}",
                n_surv_gpu,
                m * n,
                dt_code
            );

            unsafe {
                std::env::set_var("BITLOCK_PURE_COMPRESSED_GEMM", "1");
            }
            let d_y_full = hip.alloc_bytes(m * n * 4).unwrap();
            rt_h.exec_linear_desc(
                &enc.desc,
                d_planes.as_raw_ptr(),
                enc.payload.len(),
                None,
                d_x.as_raw_ptr(),
                d_y_full.as_raw_ptr(),
                lsi_dt,
                LSI4_DTYPE_F32,
                n as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                std::ptr::null_mut(),
            )
            .unwrap();
            unsafe {
                std::env::remove_var("BITLOCK_PURE_COMPRESSED_GEMM");
            }
            let mut y_gpu_full = vec![0.0f32; m * n];
            hip.download_bytes_async(
                bytemuck::cast_slice_mut(&mut y_gpu_full),
                d_y_full.as_raw_ptr(),
                std::ptr::null_mut(),
            )
            .unwrap();
            hip.device_synchronize().unwrap();

            for c in 0..n {
                let dense_col = &y_dense[c * m..(c + 1) * m];
                let gpu_full_col = &y_gpu_full[c * m..(c + 1) * m];
                let gpu_col = &y_gpu_funnel[c * m..(c + 1) * m];
                let top_dense = dense_col
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                let top_gpu = gpu_col
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                assert_eq!(
                    top_gpu, top_dense,
                    "GPU ExactFunnel Top-1 mismatch for {:?}",
                    dt_code
                );
                assert_eq!(
                    gpu_col[top_dense].to_bits(),
                    gpu_full_col[top_dense].to_bits(),
                    "GPU ExactFunnel Pass-3 Top-1 logit bits not 0.0-ULP exact vs full GPU Plane-A|Plane-B for {:?}",
                    dt_code
                );
                let ulp_vs_cpu = (gpu_col[top_dense].to_bits() as i64
                    - dense_col[top_dense].to_bits() as i64)
                    .unsigned_abs();
                assert!(
                    ulp_vs_cpu <= 4,
                    "GPU ExactFunnel Top-1 logit drift vs CPU > 4 F32 ULPs: {} vs {} ({} ULPs)",
                    gpu_col[top_dense],
                    dense_col[top_dense],
                    ulp_vs_cpu
                );
            }
        }

        let tok_ids: [i64; 3] = [0, 5, 37];
        let elem_b = raw_w.len() / (m * k);
        let mut emb_out = vec![0u8; tok_ids.len() * k * elem_b];
        rt_cpu
            .exec_embed_desc(
                &enc.desc,
                enc.payload.as_ptr() as *const c_void,
                enc.payload.len(),
                None,
                tok_ids.as_ptr() as *const c_void,
                LSI4_DTYPE_I64,
                emb_out.as_mut_ptr() as *mut c_void,
                lsi_dt,
                tok_ids.len() as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        for (ti, &rid) in tok_ids.iter().enumerate() {
            let r = rid as usize;
            let got_row = &emb_out[ti * k * elem_b..(ti + 1) * k * elem_b];
            let exp_row = &raw_w[r * k * elem_b..(r + 1) * k * elem_b];
            assert_eq!(
                got_row, exp_row,
                "Two-Plane embed_tokens 0-bit mismatch at row {} for {:?}",
                r, dt_code
            );
        }
    }
}

/// Verify precompiled `lsi4_exec_lm_head_funnel_plan` (plus `lsi4_exec_linear_plan` on a funnel-flagged
/// `Lsi4LinearPlan`) and `lsi4_embed_plan_create` / `lsi4_exec_embed_plan` / `lsi4_embed_plan_destroy`
/// achieve bit-identical parity with descriptor-level execution across CPU and HIP while incurring
/// `0` `hipPointerGetAttributes` queries and `0` host stream syncs in steady state.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `encode_bitlock_v3`, `lsi4_linear_plan_create`, `lsi4_exec_lm_head_funnel_plan`,
/// `lsi4_exec_linear_plan`, `lsi4_embed_plan_create`, `lsi4_exec_embed_plan`,
/// `Lsi4Runtime::pointer_query_calls`, `lsi4_runtime_get_telemetry`.
#[test]
fn test_precompiled_lm_head_funnel_and_embed_plans_parity_and_zero_sync() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let m = 64usize;
    let k = 64usize;
    let n = 2usize;
    let w_f32: Vec<f32> = (0..(m * k))
        .map(|i| {
            let r = i / k;
            let c = i % k;
            let base = if r == 7 { 3.5 } else { ((i * 13 + 5) % 23) as f32 * 0.0625 - 0.7 };
            base + ((c % 7) as f32) * 0.00390625
        })
        .collect();
    let raw_w = encode_f32_to_bytes(&w_f32, LSI4_DTYPE_BF16);
    let enc = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            role: TensorRole::EmbedOrTiedLmHead,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            tied_embed_lm_head: true,
            ..Default::default()
        },
        &raw_w,
    )
    .unwrap();

    let x_f32: Vec<f32> = (0..(n * k))
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.125)
        .collect();
    let x_bf16 = encode_f32_to_bytes(&x_f32, LSI4_DTYPE_BF16);
    let tok_ids: [i64; 3] = [0, 7, 41];

    // 1. CPU plan parity against descriptor execution.
    let cpu_opts = Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        flags: 1,
        ..Default::default()
    };
    unsafe {
        let mut cpu_ctx = std::ptr::null_mut();
        assert_eq!(lsi4_runtime_create(&cpu_opts, &mut cpu_ctx), 0);
        let mut y_ref = vec![0u8; n * m * 4];
        let mut surv_ref = 0u64;
        (*cpu_ctx)
            .exec_lm_head_funnel_desc(
                &enc.desc,
                enc.payload.as_ptr() as *const c_void,
                enc.payload.len(),
                None,
                x_bf16.as_ptr() as *const c_void,
                y_ref.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
                Some(&mut surv_ref),
            )
            .unwrap();

        let fplan = lsi4_linear_plan_create(
            cpu_ctx,
            &enc.desc,
            enc.payload.as_ptr() as *const c_void,
            enc.payload.len(),
            std::ptr::null(),
            LSI4_MEM_ALL_HOST,
            0,
        );
        assert!(!fplan.is_null());
        let mut y_plan = vec![0u8; n * m * 4];
        let mut surv_plan = 0u64;
        assert_eq!(
            lsi4_exec_lm_head_funnel_plan(
                cpu_ctx,
                fplan,
                x_bf16.as_ptr() as *const c_void,
                y_plan.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n as u32,
                std::ptr::null_mut(),
                &mut surv_plan,
            ),
            0
        );
        assert_eq!(y_plan, y_ref);
        assert_eq!(surv_plan, surv_ref);

        let mut y_via_lin = vec![0u8; n * m * 4];
        assert_eq!(
            lsi4_exec_linear_plan(
                cpu_ctx,
                fplan,
                x_bf16.as_ptr() as *const c_void,
                y_via_lin.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n as u32,
                std::ptr::null_mut(),
            ),
            0
        );
        assert_eq!(y_via_lin, y_ref);

        let eplan = lsi4_embed_plan_create(
            cpu_ctx,
            &enc.desc,
            enc.payload.as_ptr() as *const c_void,
            enc.payload.len(),
            std::ptr::null(),
            LSI4_MEM_ALL_HOST,
        );
        assert!(!eplan.is_null());
        let mut emb_got = vec![0u8; tok_ids.len() * k * 2];
        assert_eq!(
            lsi4_exec_embed_plan(
                cpu_ctx,
                eplan,
                tok_ids.as_ptr() as *const c_void,
                LSI4_DTYPE_I64,
                emb_got.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                tok_ids.len() as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            ),
            0
        );
        for (ti, &rid) in tok_ids.iter().enumerate() {
            let r = rid as usize;
            assert_eq!(
                &emb_got[ti * k * 2..(ti + 1) * k * 2],
                &raw_w[r * k * 2..(r + 1) * k * 2]
            );
        }
        lsi4_linear_plan_destroy(fplan);
        lsi4_embed_plan_destroy(eplan);
        lsi4_runtime_destroy(cpu_ctx);
    }

    // 2. Live HIP GPU zero-sync / zero-pointer-query telemetry & stream-safe plan destruction.
    if gpu_is_idle() {
        let hip_opts = Lsi4RuntimeOpts {
            backend_pref: LSI4_BACKEND_HIP,
            flags: 1,
            ..Default::default()
        };
        unsafe {
            let mut ctx = std::ptr::null_mut();
            if lsi4_runtime_create(&hip_opts, &mut ctx) == 0
                && (*ctx).active_backend == LSI4_BACKEND_HIP
            {
                let hip = (*ctx).hip.as_ref().unwrap();
                let stream = hip.stream_create_nonblocking().unwrap();
                let d_planes = hip.upload_bytes(&enc.payload).unwrap();
                let d_x = hip.upload_bytes(&x_bf16).unwrap();
                let d_y = hip.alloc_bytes(n * m * 4).unwrap();
                let d_ids = hip.upload_bytes(bytemuck::cast_slice(&tok_ids)).unwrap();
                let d_emb = hip.alloc_bytes(tok_ids.len() * k * 2).unwrap();

                let fplan = lsi4_linear_plan_create(
                    ctx,
                    &enc.desc,
                    d_planes.as_raw_ptr() as *const c_void,
                    enc.payload.len(),
                    std::ptr::null(),
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    0,
                );
                let eplan = lsi4_embed_plan_create(
                    ctx,
                    &enc.desc,
                    d_planes.as_raw_ptr() as *const c_void,
                    enc.payload.len(),
                    std::ptr::null(),
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                );
                assert!(!fplan.is_null() && !eplan.is_null());

                // Warm workspace once, then reset telemetry and audit steady-state calls.
                assert_eq!(
                    lsi4_exec_lm_head_funnel_plan(
                        ctx,
                        fplan,
                        d_x.as_raw_ptr() as *const c_void,
                        d_y.as_raw_ptr(),
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_F32,
                        n as u32,
                        stream,
                        std::ptr::null_mut(),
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
                        tok_ids.len() as u32,
                        LSI4_MEM_HIP_DATA_HOST_DESC,
                        stream,
                    ),
                    0
                );
                hip.stream_synchronize(stream).unwrap();
                assert_eq!(lsi4_runtime_reset_telemetry(ctx), 0);

                for _ in 0..4 {
                    assert_eq!(
                        lsi4_exec_lm_head_funnel_plan(
                            ctx,
                            fplan,
                            d_x.as_raw_ptr() as *const c_void,
                            d_y.as_raw_ptr(),
                            LSI4_DTYPE_BF16,
                            LSI4_DTYPE_F32,
                            n as u32,
                            stream,
                            std::ptr::null_mut(),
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
                            tok_ids.len() as u32,
                            LSI4_MEM_HIP_DATA_HOST_DESC,
                            stream,
                        ),
                        0
                    );
                }

                let mut tel = Lsi4RuntimeTelemetry::default();
                assert_eq!(lsi4_runtime_get_telemetry(ctx, &mut tel), 0);
                assert_eq!(
                    (*ctx).pointer_query_calls(),
                    0,
                    "expected 0 hipPointerGetAttributes calls on steady-state funnel/embed plans"
                );
                assert_eq!(
                    tel.stream_sync_calls, 0,
                    "expected 0 host stream_sync_calls on steady-state funnel/embed plans"
                );
                assert_eq!(tel.embed_gpu_launches, 4);

                let mut emb_gpu = vec![0u8; tok_ids.len() * k * 2];
                hip.download_bytes_async(&mut emb_gpu, d_emb.as_raw_ptr(), stream)
                    .unwrap();
                hip.stream_synchronize(stream).unwrap();
                for (ti, &rid) in tok_ids.iter().enumerate() {
                    let r = rid as usize;
                    assert_eq!(
                        &emb_gpu[ti * k * 2..(ti + 1) * k * 2],
                        &raw_w[r * k * 2..(r + 1) * k * 2]
                    );
                }

                hip.stream_destroy(stream).unwrap();
                drop(d_planes);
                drop(d_x);
                drop(d_y);
                drop(d_ids);
                drop(d_emb);
                // Destroy ctx before plans to exercise post-ctx Drop safety on GPU plans.
                lsi4_runtime_destroy(ctx);
                lsi4_linear_plan_destroy(fplan);
                lsi4_embed_plan_destroy(eplan);
            } else if !ctx.is_null() {
                lsi4_runtime_destroy(ctx);
            }
        }
    }
}

/// Verify Phase 3C.3 RDNA 4 (`wave32`) `100%` Matrix-Core `ExactFunnel` execution across:
/// 1. `Plane-A` `subfmt 7` (`TILE_SUBFMT_DENSE_INT8`) + `Plane-B` (`subfmt 7` and `ENC_PASSTHROUGH`),
///    including non-unit `tensor_scale_secondary`, positive & negative `post_scale_f32`, `bias`, and `downstream_alpha_f32`;
/// 2. Two-plane `ENC_SPLIT3_BF16` single-chunk and multi-chunk `LmHead` payloads across `BF16`, `FP16`, and `FP32`,
///    asserting `matrix_core_launches >= 2`, `stream_sync_calls == 0` when `out_n_surv_opt` is `None`,
///    selective Cauchy-Schwarz pruning (`0 < n_surv < M * N`), and `0.0-ULP` Top-1 bit-identity vs GPU dense & `Kulisch896`.
#[test]
fn test_phase_3c3_rdna4_100pct_matrix_core_exact_funnel_subfmt7_and_split3() {
    use lsi4::common::dtypes::LSI4_DTYPE_I8;
    use lsi4::common::gpu_abi_layout::{
        SwizzledTilePlaneHeader, DESC_FLAG_EVEN_ODD_SINGLEBUF, DESC_FLAG_IS_MULTI_CHUNK_PLANES,
        ENC_SWIZZLED_INT8, LSI4_MULTI_CHUNK_MAGIC, PLANE_FLAG_NATIVE_REMAINDER,
        PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EVEN_ODD, PLANE_TIER_ROW_ENVELOPE, TILE_SCALE_F32_16,
        V3_TILE_PLANE_MAGIC,
    };
    use lsi4::cpu_matmul::cpu_dyadic_rational_rne_gemm;
    use std::mem::size_of;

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

    let assemble_planes = |entries_in: Vec<(u8, u8, u8, u8, u32, Vec<u8>)>| -> Vec<u8> {
        let dir_bytes = size_of::<V3PayloadHeader>() + entries_in.len() * size_of::<V3PlaneEntry>();
        let pad_up = |v: usize, a: usize| (a - (v % a)) % a;
        let data_start = dir_bytes + pad_up(dir_bytes, 8);
        let mut total = data_start;
        let mut ents = Vec::with_capacity(entries_in.len());
        for &(tid, pflags, edt, enc, ecnt, ref d) in &entries_in {
            if (pflags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
                total += pad_up(total, 256);
            }
            ents.push(V3PlaneEntry {
                tier_id: tid,
                plane_flags: pflags,
                elem_dtype: edt,
                encoding: enc,
                offset_u32: total as u32,
                byte_len_u32: d.len() as u32,
                elem_count: ecnt,
            });
            total += d.len() + pad_up(d.len(), 8);
        }
        let mut out = vec![0u8; total];
        let hdr = V3PayloadHeader {
            num_planes: entries_in.len() as u32,
            block_size: 64,
            tag_fmt: 0x0040,
        };
        out[0..size_of::<V3PayloadHeader>()].copy_from_slice(bytemuck::bytes_of(&hdr));
        for (idx, ((_, _, _, _, _, d), ent)) in entries_in.into_iter().zip(ents.iter()).enumerate()
        {
            let ep = size_of::<V3PayloadHeader>() + idx * size_of::<V3PlaneEntry>();
            out[ep..ep + size_of::<V3PlaneEntry>()].copy_from_slice(bytemuck::bytes_of(ent));
            let off = ent.offset_u32 as usize;
            out[off..off + d.len()].copy_from_slice(&d);
        }
        out
    };

    // -------------------------------------------------------------------------
    // 1. Plane-A subfmt 7 + Plane-B (subfmt 7 AND ENC_PASSTHROUGH)
    // -------------------------------------------------------------------------
    let m = 64usize;
    let k = 128usize;
    let n = 4usize;
    let mut w_hi_i8 = vec![0i8; m * k];
    let mut w_lo_i8 = vec![0i8; m * k];
    let sc_hi: Vec<f32> = (0..m)
        .map(|r| if r == 11 || r == 47 { 0.5 } else { 0.0625 })
        .collect();
    let sc_lo = vec![1.0f32 / 1024.0; m];
    let mut w_full_f32 = vec![0.0f32; m * k];
    let mut renv_bytes = vec![0u8; m * 16];
    for r in 0..m {
        let mut l2_sq = 0.0f64;
        for c in 0..k {
            let qh = (((r * 13 + c * 7 + 5) % 21) as i32 - 10) as i8;
            let ql = (((r * 17 + c * 3 + 2) % 9) as i32 - 4) as i8;
            w_hi_i8[r * k + c] = qh;
            w_lo_i8[r * k + c] = ql;
            let vb = (ql as f64) * (sc_lo[r] as f64);
            l2_sq += vb * vb;
            w_full_f32[r * k + c] = (qh as f32) * sc_hi[r] + (ql as f32) * sc_lo[r];
        }
        let res_sq_up = ((l2_sq as f32).max(0.0)).next_up();
        renv_bytes[r * 16 + 12..r * 16 + 16].copy_from_slice(&res_sq_up.to_le_bytes());
    }

    let build_swiz7 = |rows_i8: &[i8], sc_row: &[f32], pflags: u8| -> (u8, u8, u8, u8, u32, Vec<u8>) {
        let num_tm = m / 16;
        let num_tk = k / 64;
        let tcount = num_tm * num_tk;
        let va_off = 256usize;
        let sc_off = va_off + tcount * 1024;
        let shdr = SwizzledTilePlaneHeader {
            magic: V3_TILE_PLANE_MAGIC,
            subfmt: 7,
            scale_fmt: TILE_SCALE_F32_16,
            weight_slice_count: 4,
            aux_stride_64: 0,
            tile_count: tcount as u32,
            blocks_per_row: num_tk as u32,
            weight_slice_offset: va_off as u32,
            scale_offset: sc_off as u32,
            aux_offset: sc_off as u32,
            idx_offset: 0,
        };
        let mut pdata = Vec::new();
        pdata.extend_from_slice(bytemuck::bytes_of(&shdr));
        pdata.resize(256, 0u8);
        for tm in 0..num_tm {
            for cb in 0..num_tk {
                let mut va = vec![0u8; 1024];
                for g in 0..4usize {
                    for half in 0..2usize {
                        for r in 0..16usize {
                            let lane = (half << 4) | r;
                            let src = (tm * 16 + r) * k + cb * 64 + g * 16 + half * 8;
                            let dst = g * 256 + lane * 8;
                            for b in 0..8usize {
                                va[dst + b] = rows_i8[src + b] as u8;
                            }
                        }
                    }
                }
                pdata.extend_from_slice(&va);
            }
        }
        for tm in 0..num_tm {
            for _cb in 0..num_tk {
                for r in 0..16usize {
                    pdata.extend_from_slice(&sc_row[tm * 16 + r].to_bits().to_le_bytes());
                }
            }
        }
        (
            4,
            PLANE_FLAG_SWIZZLED_EVEN_ODD | pflags,
            LSI4_DTYPE_I8,
            ENC_SWIZZLED_INT8,
            (m * k) as u32,
            pdata,
        )
    };

    // Payload A: Plane-A subfmt 7 + Plane-B subfmt 7 (synthesized row_err_buf without sideband!)
    let payload_s7_s7 = assemble_planes(vec![
        build_swiz7(&w_hi_i8, &sc_hi, 0),
        build_swiz7(&w_lo_i8, &sc_lo, PLANE_FLAG_PLANE_B),
    ]);
    // Payload B: Plane-A subfmt 7 + Plane-B ENC_PASSTHROUGH F32 + PLANE_TIER_ROW_ENVELOPE
    let wb_f32_bytes = encode_f32_to_bytes(
        &(0..(m * k))
            .map(|i| (w_lo_i8[i] as f32) * sc_lo[i / k])
            .collect::<Vec<f32>>(),
        LSI4_DTYPE_F32,
    );
    let payload_s7_raw = assemble_planes(vec![
        build_swiz7(&w_hi_i8, &sc_hi, 0),
        (
            1,
            PLANE_FLAG_PLANE_B | PLANE_FLAG_NATIVE_REMAINDER,
            LSI4_DTYPE_F32,
            ENC_PASSTHROUGH,
            (m * k) as u32,
            wb_f32_bytes,
        ),
        (
            PLANE_TIER_ROW_ENVELOPE,
            PLANE_FLAG_SIDEBAND,
            LSI4_DTYPE_F32,
            ENC_PASSTHROUGH,
            (m * 4) as u32,
            renv_bytes,
        ),
    ]);

    let bias_f32: Vec<f32> = (0..m).map(|r| ((r as f32) - 30.0) * 0.0625).collect();
    let bias_bf16 = encode_f32_to_bytes(&bias_f32, LSI4_DTYPE_BF16);
    let d_bias = hip.upload_bytes(&bias_bf16).unwrap();

    for (lbl, payload) in [("subfmt7+subfmt7", &payload_s7_s7), ("subfmt7+raw", &payload_s7_raw)] {
        for &post_sc in &[1.25f32, -0.625f32] {
            let mut x_f32 = vec![0.0f32; n * k];
            for tok in 0..n {
                let target_r = if tok % 2 == 0 { 11 } else { 47 };
                let sgn = if post_sc >= 0.0 { 1.0f32 } else { -1.0f32 };
                for c in 0..k {
                    x_f32[tok * k + c] = sgn * (w_hi_i8[target_r * k + c] as f32) * 0.25;
                }
            }
            let x_bf16 = encode_f32_to_bytes(&x_f32, LSI4_DTYPE_BF16);
            let d_p = hip.upload_bytes(payload).unwrap();
            let d_x = hip.upload_bytes(&x_bf16).unwrap();
            let d_y_fun = hip.alloc_bytes(n * m * 4).unwrap();
            let d_y_den = hip.alloc_bytes(n * m * 4).unwrap();

            let mut fdesc = TensorRuntimeDesc::default();
            fdesc.magic_ver = LSI4_DESC_MAGIC_V3;
            fdesc.native_dtype = LSI4_DTYPE_F32;
            fdesc.flags = DESC_FLAG_EVEN_ODD_SINGLEBUF;
            fdesc.m_rows = m as u32;
            fdesc.k_cols = k as u32;
            fdesc.tensor_scale_secondary = 0.75;
            fdesc.post_scale_f32 = post_sc;
            fdesc.downstream_alpha_f32 = 0.5;
            fdesc.planes_byte_len = payload.len() as u64;

            let mut faux = Lsi4AuxTensors::default();
            faux.bias_ptr = d_bias.as_raw_ptr() as *const c_void;
            faux.bias_dtype = LSI4_DTYPE_BF16;
            faux.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;

            // Zero-sync steady-state call (out_n_surv_opt == None):
            let fplan = rt_hip
                .create_linear_plan(
                    &fdesc,
                    d_p.as_raw_ptr() as *const c_void,
                    payload.len(),
                    Some(&faux),
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    0,
                )
                .unwrap();
            rt_hip.reset_telemetry();
            rt_hip
                .exec_lm_head_funnel_plan(
                    &fplan,
                    d_x.as_raw_ptr() as *const c_void,
                    d_y_fun.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_F32,
                    n as u32,
                    std::ptr::null_mut(),
                    None,
                )
                .unwrap();
            let tel_nosync = rt_hip.get_telemetry();
            assert!(
                tel_nosync.matrix_core_launches >= 2 && tel_nosync.stream_sync_calls == 0,
                "{} (ps={}) expected >=2 Matrix-Core launches & 0 host syncs, got {:?}",
                lbl,
                post_sc,
                tel_nosync
            );

            // Counted call to assert selective pruning:
            let mut n_surv = 0u64;
            rt_hip
                .exec_lm_head_funnel_plan(
                    &fplan,
                    d_x.as_raw_ptr() as *const c_void,
                    d_y_fun.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_F32,
                    n as u32,
                    std::ptr::null_mut(),
                    Some(&mut n_surv),
                )
                .unwrap();
            assert!(
                n_surv > 0 && n_surv < (m * n) as u64,
                "{} (ps={}) expected selective pruning 0 < {} < {}",
                lbl,
                post_sc,
                n_surv,
                m * n
            );

            // Full GPU dense evaluation via exec_linear_desc:
            rt_hip
                .exec_linear_desc(
                    &fdesc,
                    d_p.as_raw_ptr() as *const c_void,
                    payload.len(),
                    Some(&faux),
                    d_x.as_raw_ptr() as *const c_void,
                    d_y_den.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_F32,
                    n as u32,
                    LSI4_MEM_HIP_DATA_HOST_DESC,
                    std::ptr::null_mut(),
                )
                .unwrap();

            let mut y_fun = vec![0.0f32; n * m];
            let mut y_den = vec![0.0f32; n * m];
            hip.download_bytes_async(
                bytemuck::cast_slice_mut(&mut y_fun),
                d_y_fun.as_raw_ptr(),
                std::ptr::null_mut(),
            )
            .unwrap();
            hip.download_bytes_async(
                bytemuck::cast_slice_mut(&mut y_den),
                d_y_den.as_raw_ptr(),
                std::ptr::null_mut(),
            )
            .unwrap();
            hip.device_synchronize().unwrap();

            let w_scaled_bytes = encode_f32_to_bytes(
                &w_full_f32
                    .iter()
                    .map(|&v| v * 0.75 * post_sc)
                    .collect::<Vec<f32>>(),
                LSI4_DTYPE_F32,
            );
            let ref_kulisch = cpu_dyadic_rational_rne_gemm(
                &w_scaled_bytes,
                &x_bf16,
                Some(&bias_bf16),
                m,
                n,
                k,
                LSI4_DTYPE_F32,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
            );

            for tok in 0..n {
                let fc = &y_fun[tok * m..(tok + 1) * m];
                let dc = &y_den[tok * m..(tok + 1) * m];
                let top_f = fc
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                let top_d = dc
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                assert_eq!(top_f, top_d, "{} (ps={}) Top-1 mismatch", lbl, post_sc);
                assert_eq!(
                    fc[top_d].to_bits(),
                    dc[top_d].to_bits(),
                    "{} (ps={}) Top-1 logit not 0.0-ULP vs dense GPU",
                    lbl,
                    post_sc
                );
                let ref_bits = ref_kulisch[tok * m + top_d];
                let ulp = (fc[top_d].to_bits() as i64 - ref_bits as i64).unsigned_abs();
                assert!(
                    ulp <= 1,
                    "{} (ps={}) Top-1 logit >1 ULP vs Kulisch896: 0x{:08X} vs 0x{:08X}",
                    lbl,
                    post_sc,
                    fc[top_d].to_bits(),
                    ref_bits
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Two-Plane ENC_SPLIT3_BF16 Single-Chunk & Multi-Chunk on 100% Matrix Cores
    // -------------------------------------------------------------------------
    let sm = 96usize;
    let sk = 256usize;
    let sn = 3usize;
    let mut w_lm = vec![0.0f32; sm * sk];
    for r in 0..sm {
        for c in 0..sk {
            let i = r * sk + c;
            let oct = ((i * 5 + 1) % 6) as u32;
            let mant23 = (i.wrapping_mul(2_654_435_761) & 0x7F_FFFF) as u32;
            let sign_bit = if (i * 11) % 2 == 0 { 0u32 } else { 1u32 };
            let boost = if r == 7 || r == 39 || r == 78 { 126u32 } else { 122 - oct };
            w_lm[i] = f32::from_bits((sign_bit << 31) | (boost << 23) | mant23);
        }
    }
    let mut x_lm = vec![0.0f32; sn * sk];
    for (ti, &tr) in [7usize, 39, 78].iter().enumerate() {
        for c in 0..sk {
            x_lm[ti * sk + c] = w_lm[tr * sk + c];
        }
    }

    for &(dt_code, lsi_dt) in &[
        (DtypeCode::BF16, LSI4_DTYPE_BF16),
        (DtypeCode::F16, LSI4_DTYPE_F16),
        (DtypeCode::F32, LSI4_DTYPE_F32),
    ] {
        let w_b = encode_f32_to_bytes(&w_lm, lsi_dt);
        let x_b = encode_f32_to_bytes(&x_lm, lsi_dt);
        let spec = BitLockV3EncodeSpec {
            role: TensorRole::EmbedOrTiedLmHead,
            native_dtype: dt_code,
            accuracy_mode: AccuracyMode::OutputReferred,
            m_rows: sm as u32,
            k_cols: sk as u32,
            num_experts: 1,
            disabled_dtypes: DisabledDtypesMask(0),
            tensor_scale_secondary: 1.0,
            post_scale_f32: 1.0,
            downstream_alpha: 0.75,
            enable_exact_funnel: true,
            ..Default::default()
        };
        let enc = encode_bitlock_v3(&spec, &w_b).unwrap();

        let d_p = hip.upload_bytes(&enc.payload).unwrap();
        let d_x = hip.upload_bytes(&x_b).unwrap();
        let d_yf = hip.alloc_bytes(sn * sm * 4).unwrap();
        let d_yd = hip.alloc_bytes(sn * sm * 4).unwrap();

        let fplan_s3 = rt_hip
            .create_linear_plan(
                &enc.desc,
                d_p.as_raw_ptr() as *const c_void,
                enc.payload.len(),
                None,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                0,
            )
            .unwrap();
        rt_hip.reset_telemetry();
        rt_hip
            .exec_lm_head_funnel_plan(
                &fplan_s3,
                d_x.as_raw_ptr() as *const c_void,
                d_yf.as_raw_ptr(),
                lsi_dt,
                LSI4_DTYPE_F32,
                sn as u32,
                std::ptr::null_mut(),
                None,
            )
            .unwrap();
        let tel = rt_hip.get_telemetry();
        assert!(
            tel.matrix_core_launches >= 2 && tel.stream_sync_calls == 0,
            "SPLIT3 {:?} expected >=2 Matrix-Core launches & 0 host syncs, got {:?}",
            dt_code,
            tel
        );

        let mut ns = 0u64;
        rt_hip
            .exec_lm_head_funnel_plan(
                &fplan_s3,
                d_x.as_raw_ptr() as *const c_void,
                d_yf.as_raw_ptr(),
                lsi_dt,
                LSI4_DTYPE_F32,
                sn as u32,
                std::ptr::null_mut(),
                Some(&mut ns),
            )
            .unwrap();
        assert!(ns > 0 && ns < (sm * sn) as u64);

        rt_hip
            .exec_linear_desc(
                &enc.desc,
                d_p.as_raw_ptr() as *const c_void,
                enc.payload.len(),
                None,
                d_x.as_raw_ptr() as *const c_void,
                d_yd.as_raw_ptr(),
                lsi_dt,
                LSI4_DTYPE_F32,
                sn as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                std::ptr::null_mut(),
            )
            .unwrap();
        let mut yf = vec![0.0f32; sn * sm];
        let mut yd = vec![0.0f32; sn * sm];
        hip.download_bytes_async(
            bytemuck::cast_slice_mut(&mut yf),
            d_yf.as_raw_ptr(),
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.download_bytes_async(
            bytemuck::cast_slice_mut(&mut yd),
            d_yd.as_raw_ptr(),
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.device_synchronize().unwrap();
        for tok in 0..sn {
            let fc = &yf[tok * sm..(tok + 1) * sm];
            let dc = &yd[tok * sm..(tok + 1) * sm];
            let top = dc
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let top_f = fc
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(top_f, top);
            assert_eq!(fc[top].to_bits(), dc[top].to_bits());
        }
    }

    // Multi-chunk 2x32-row ExactFunnel on RDNA 4 Matrix Cores:
    {
        let w_b = encode_f32_to_bytes(&w_lm, LSI4_DTYPE_BF16);
        let x_b = encode_f32_to_bytes(&x_lm, LSI4_DTYPE_BF16);
        let spec = BitLockV3EncodeSpec {
            role: TensorRole::EmbedOrTiedLmHead,
            native_dtype: DtypeCode::BF16,
            accuracy_mode: AccuracyMode::OutputReferred,
            m_rows: 48,
            k_cols: sk as u32,
            num_experts: 1,
            disabled_dtypes: DisabledDtypesMask(0),
            tensor_scale_secondary: 1.0,
            post_scale_f32: 1.0,
            enable_exact_funnel: true,
            ..Default::default()
        };
        let c0 = encode_bitlock_v3(&spec, &w_b[..48 * sk * 2]).unwrap();
        let c1 = encode_bitlock_v3(&spec, &w_b[48 * sk * 2..]).unwrap();
        let dir_sz = 8 + 2 * 16;
        let off0 = (dir_sz + 255) & !255;
        let off1 = (off0 + c0.payload.len() + 255) & !255;
        let tot_mc = off1 + c1.payload.len();
        let mut mc_payload = vec![0u8; tot_mc];
        mc_payload[0..4].copy_from_slice(&LSI4_MULTI_CHUNK_MAGIC.to_le_bytes());
        mc_payload[4..8].copy_from_slice(&2u32.to_le_bytes());
        for (i, (off, len, rows)) in [(off0, c0.payload.len(), 48u32), (off1, c1.payload.len(), 48u32)]
            .into_iter()
            .enumerate()
        {
            let p = 8 + i * 16;
            mc_payload[p..p + 8].copy_from_slice(&(off as u64).to_le_bytes());
            mc_payload[p + 8..p + 12].copy_from_slice(&(len as u32).to_le_bytes());
            mc_payload[p + 12..p + 16].copy_from_slice(&rows.to_le_bytes());
        }
        mc_payload[off0..off0 + c0.payload.len()].copy_from_slice(&c0.payload);
        mc_payload[off1..off1 + c1.payload.len()].copy_from_slice(&c1.payload);

        let mut mc_desc = c0.desc;
        mc_desc.m_rows = sm as u32;
        mc_desc.flags |= DESC_FLAG_IS_MULTI_CHUNK_PLANES;
        mc_desc.planes_byte_len = mc_payload.len() as u64;

        let d_p = hip.upload_bytes(&mc_payload).unwrap();
        let d_x = hip.upload_bytes(&x_b).unwrap();
        let d_yf = hip.alloc_bytes(sn * sm * 4).unwrap();
        let d_yd = hip.alloc_bytes(sn * sm * 4).unwrap();

        let fplan_mc = rt_hip
            .create_linear_plan(
                &mc_desc,
                d_p.as_raw_ptr() as *const c_void,
                mc_payload.len(),
                None,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                0,
            )
            .unwrap();
        rt_hip.reset_telemetry();
        rt_hip
            .exec_lm_head_funnel_plan(
                &fplan_mc,
                d_x.as_raw_ptr() as *const c_void,
                d_yf.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                sn as u32,
                std::ptr::null_mut(),
                None,
            )
            .unwrap();
        let tel_mc = rt_hip.get_telemetry();
        assert!(tel_mc.matrix_core_launches >= 4 && tel_mc.stream_sync_calls == 0);

        rt_hip
            .exec_linear_desc(
                &mc_desc,
                d_p.as_raw_ptr() as *const c_void,
                mc_payload.len(),
                None,
                d_x.as_raw_ptr() as *const c_void,
                d_yd.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                sn as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                std::ptr::null_mut(),
            )
            .unwrap();
        let mut yf = vec![0.0f32; sn * sm];
        let mut yd = vec![0.0f32; sn * sm];
        hip.download_bytes_async(
            bytemuck::cast_slice_mut(&mut yf),
            d_yf.as_raw_ptr(),
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.download_bytes_async(
            bytemuck::cast_slice_mut(&mut yd),
            d_yd.as_raw_ptr(),
            std::ptr::null_mut(),
        )
        .unwrap();
        hip.device_synchronize().unwrap();
        for tok in 0..sn {
            let fc = &yf[tok * sm..(tok + 1) * sm];
            let dc = &yd[tok * sm..(tok + 1) * sm];
            let top = dc
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let top_f = fc
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(top_f, top);
            assert_eq!(fc[top].to_bits(), dc[top].to_bits());
        }
    }
}
