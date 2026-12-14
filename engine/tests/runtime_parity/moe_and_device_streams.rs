// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Grouped Mixture-of-Experts (`MoE`) routing, GPU video memory (`VRAM`) chunk streaming,
//! live HIP device-pointer zero-copy, companion scale/zero-point/bias parity, multi-token V3
//! device-plane caching, asynchronous non-blocking HIP stream execution, `RLIMIT_NOFILE >= 4096`
//! auto-raising, stream-ordered `keepalive_ring` reclamation, persistent tagged `ColdStagingSlot`
//! reuse, and monotonic `ActCacheState::step_seq` address-reuse (`ABA`) safety tests.
//!
//! Used by: `crate::runtime_parity` (`cargo test --test runtime_kernel_parity`).
//! Calls: `crate::common::{EphemeralTestDir, GPU_TEST_MUTEX, decode_bytes_to_f64_vec,
//! encode_f32_to_bytes, gpu_is_idle, pack_4bit, write_safetensors_borrowed}`,
//! `lsi4::codec`, `lsi4::common::binary_io::read_f32_le`, `lsi4::cpu_matmul`, `lsi4::gpu_hip`,
//! `lsi4::runtime_exec`, `lsi4::codec`, and `libc::getrlimit`.

use crate::common::{
    decode_bytes_to_f64_vec, encode_f32_to_bytes, gpu_is_idle, pack_4bit,
    write_safetensors_borrowed, EphemeralTestDir, GPU_TEST_MUTEX,
};
use lsi4::codec::{encode_cascade_chunk, FloatFormat, CascadeInputFormat};
use lsi4::common::binary_io::read_f32_le;
use lsi4::cpu_matmul::{check_bh_new_7, cpu_fp64_reference_any_dtype_gemm, decode_float_elem_f32};
use lsi4::gpu_hip::HipBackend;
use lsi4::runtime_exec::{
    detect_mem_max_bytes, lsi4_dequant_tensor, lsi4_effective_disabled_dtypes,
    lsi4_linear_exec_bf16, lsi4_linear_exec_f16, lsi4_linear_exec_f32, lsi4_model_close,
    lsi4_model_open, lsi4_tensor_lookup, Lsi4AuxTensors, Lsi4Runtime, Lsi4RuntimeOpts,
    LSI4_AUX_MEM_HIP_DEVICE, LSI4_AUX_MEM_HOST, LSI4_BACKEND_CPU, LSI4_BACKEND_HIP,
    LSI4_BACKEND_VULKAN, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F64,
    LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_F8_E5M2, LSI4_DTYPE_I64, LSI4_DTYPE_NVFP4, LSI4_DTYPE_U8,
    LSI4_DTYPE_UE4M3, LSI4_MEM_ALL_HOST, LSI4_MEM_AUTO, LSI4_MEM_HIP_DATA_HOST_DESC,
    LSI4_SCALE_PER_BLK16, LSI4_SCALE_PER_ROW,
};
use lsi4::codec::{
    e2m1_nib_to_f32, encode_bitlock_v3, f32_to_ue4m3_byte_exact, AccuracyMode, DisabledDtypesMask,
    DtypeCode, BitLockV3EncodeSpec, TensorRole, TensorRuntimeDesc, V3PayloadHeader, V3PlaneEntry,
    DESC_FLAG_IS_PASSTHROUGH, ENC_LEGACY_CASCADE_V2_COMPAT,
};
use std::ffi::{c_void, CString};

/// Verify grouped Mixture-of-Experts (`MoE`) top-`k` weighted linear execution (`E = 4, top_k = 2`),
/// `Lsi4ModelHandle` C-ABI `.safetensors` open/lookup/linear/dequantize calls, and tight `64 KiB`
/// `--vram-max` chunked GPU streaming over a `128 KiB` matrix.
///
/// Exactness: Each token's output row sums `sum_{slot=0..top_k-1} weight[slot] * (W[expert[slot]] * x)`
/// against a 64-bit floating-point (`f64`) reference loop, and dequantization restores exact `BF16` values.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `Lsi4Runtime::exec_moe_grouped_desc`, `write_safetensors_borrowed`, `lsi4_model_open`,
/// `lsi4_tensor_lookup`, `lsi4_linear_exec_bf16`, `lsi4_linear_exec_f16`, `lsi4_linear_exec_f32`,
/// `lsi4_dequant_tensor`, `lsi4_model_close`.
#[test]
fn test_moe_grouped_and_vram_chunk_streaming_and_model_handle() {
    let e = 4usize;
    let m = 12usize;
    let k = 16usize;
    let n_tok = 3usize;
    let top_k = 2usize;
    let w_vals: Vec<f32> = (0..(e * m * k)).map(|i| ((i as f32) * 0.07).sin()).collect();
    let w_bytes = encode_f32_to_bytes(&w_vals, LSI4_DTYPE_F32);
    let x_vals: Vec<f32> = (0..(n_tok * k)).map(|i| ((i as f32) * 0.19).cos()).collect();
    let x_bytes = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_F32);
    let expert_ids: [i32; 6] = [1, 3, 0, 1, 2, 0];
    let expert_weights: [f32; 6] = [0.7, 0.3, 0.5, 0.5, 0.25, 0.75];

    let mut desc_moe = TensorRuntimeDesc::default();
    desc_moe.native_dtype = LSI4_DTYPE_F32;
    desc_moe.flags = DESC_FLAG_IS_PASSTHROUGH;
    desc_moe.m_rows = m as u32;
    desc_moe.k_cols = k as u32;
    desc_moe.num_experts = e as u32;

    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let mut y_moe = vec![0.0f32; n_tok * m];
    rt_cpu
        .exec_moe_grouped_desc(
            &desc_moe,
            w_bytes.as_ptr() as *const c_void,
            w_bytes.len(),
            None,
            x_bytes.as_ptr() as *const c_void,
            expert_ids.as_ptr() as *const c_void,
            expert_weights.as_ptr() as *const c_void,
            y_moe.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    for tok in 0..n_tok {
        for rm in 0..m {
            let mut exp = 0.0f64;
            for slot in 0..top_k {
                let eid = expert_ids[tok * top_k + slot] as usize;
                let ew = expert_weights[tok * top_k + slot] as f64;
                let mut dot = 0.0f64;
                for kk in 0..k {
                    dot += (w_vals[(eid * m + rm) * k + kk] as f64) * (x_vals[tok * k + kk] as f64);
                }
                exp += dot * ew;
            }
            assert!((y_moe[tok * m + rm] as f64 - exp).abs() < 1e-4);
        }
    }

    // 2. Test Lsi4ModelHandle open/lookup/linear_exec_bf16/f16/f32/dequant on real safetensors file
    let tmp = EphemeralTestDir::new("model_handle");
    let st_path = tmp.join("tiny.safetensors");
    let mw_vals: Vec<f32> = (0..(16 * 32)).map(|i| (i % 13) as f32 * 0.25 - 1.5).collect();
    let mw_bf16 = encode_f32_to_bytes(&mw_vals, LSI4_DTYPE_BF16);
    write_safetensors_borrowed(
        &st_path,
        None,
        &[("proj.weight", "BF16", vec![16, 32], &mw_bf16)],
    );

    unsafe {
        let c_path = CString::new(st_path.to_str().unwrap()).unwrap();
        let mut model = std::ptr::null_mut();
        assert_eq!(lsi4_model_open(c_path.as_ptr(), std::ptr::null(), &mut model), 0);
        let c_tname = CString::new("proj.weight").unwrap();
        let mut th = std::ptr::null_mut();
        let mut out_desc = TensorRuntimeDesc::default();
        assert_eq!(
            lsi4_tensor_lookup(model, c_tname.as_ptr(), &mut th, &mut out_desc),
            0
        );
        assert_eq!(out_desc.m_rows, 16);
        assert_eq!(out_desc.k_cols, 32);

        let mx = encode_f32_to_bytes(&vec![1.0f32; 32], LSI4_DTYPE_BF16);
        let mut my_bf16 = vec![0u8; 32];
        assert_eq!(
            lsi4_linear_exec_bf16(
                model,
                th,
                mx.as_ptr() as *const c_void,
                my_bf16.as_mut_ptr() as *mut c_void,
                1,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut()
            ),
            0
        );
        let mx_f16 = encode_f32_to_bytes(&vec![1.0f32; 32], LSI4_DTYPE_F16);
        let mut my_f16 = vec![0u8; 32];
        assert_eq!(
            lsi4_linear_exec_f16(
                model,
                th,
                mx_f16.as_ptr() as *const c_void,
                my_f16.as_mut_ptr() as *mut c_void,
                1,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut()
            ),
            0
        );
        let mx_f32 = encode_f32_to_bytes(&vec![1.0f32; 32], LSI4_DTYPE_F32);
        let mut my_f32 = vec![0u8; 64];
        assert_eq!(
            lsi4_linear_exec_f32(
                model,
                th,
                mx_f32.as_ptr() as *const c_void,
                my_f32.as_mut_ptr() as *mut c_void,
                1,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut()
            ),
            0
        );
        let mut deq_f32 = vec![0.0f32; 16 * 32];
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
        for i in 0..16 * 32 {
            assert_eq!(deq_f32[i], decode_float_elem_f32(&mw_bf16, i, LSI4_DTYPE_BF16));
        }
        lsi4_model_close(model);
    }

    // 3. Tight `--vram-max` chunked streaming check (64 KiB budget over >128 KiB matrix on HIP!)
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if gpu_is_idle() {
        if let Ok(rt_stream) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
            backend_pref: LSI4_BACKEND_HIP,
            vram_max_bytes: 64 * 1024,
            ..Default::default()
        })) {
            if rt_stream.active_backend == LSI4_BACKEND_HIP {
                let cm = 128usize;
                let ck = 512usize;
                let cw: Vec<f32> = (0..(cm * ck)).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
                let cw_bf16 = encode_f32_to_bytes(&cw, LSI4_DTYPE_BF16);
                let cx = encode_f32_to_bytes(&vec![1.0f32; ck], LSI4_DTYPE_BF16);
                let mut desc_c = TensorRuntimeDesc::default();
                desc_c.native_dtype = LSI4_DTYPE_BF16;
                desc_c.flags = DESC_FLAG_IS_PASSTHROUGH;
                desc_c.m_rows = cm as u32;
                desc_c.k_cols = ck as u32;
                let mut cy = vec![0u8; cm * 2];
                rt_stream
                    .exec_linear_desc(
                        &desc_c,
                        cw_bf16.as_ptr() as *const c_void,
                        cw_bf16.len(),
                        None,
                        cx.as_ptr() as *const c_void,
                        cy.as_mut_ptr() as *mut c_void,
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        1,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                let ref_row0: f32 = (0..ck).map(|j| cw[j]).sum();
                assert!((decode_float_elem_f32(&cy, 0, LSI4_DTYPE_BF16) - ref_row0).abs() <= 4.0);
            }
        }
    }
}

/// Verify live HIP device-pointer zero-copy linear and dequantization execution with mixed
/// device/host companion pointers (`weight_scale` on GPU, `weight_scale_2` on host) and AMD
/// Instinct CDNA kernel symbol resolution.
///
/// Exactness: `NVFP4` two-level micro-scaled weights (`E2M1 * UE4M3 * weight_scale_2 * post_scale`)
/// match the 64-bit floating-point (`f64`) oracle across both `LSI4_AUX_MEM_HIP_DEVICE` and
/// `LSI4_AUX_MEM_HOST` placement modes.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `HipBackend::new`, `HipBackend::has_v03_general_kernels`, `HipBackend::has_cdna_gemm_symbols`,
/// `Lsi4Runtime::exec_linear_desc`, `Lsi4Runtime::dequant_desc`.
#[test]
fn test_live_hip_device_pointers_cdna_audit_and_vulkan_parity() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        gpu_is_idle(),
        "GPU busy_percent > 20% — wait for queue idleness before live GPU test"
    );

    let hip = HipBackend::new().expect("HIP GPU backend must initialize on this host");
    assert!(
        hip.has_v03_general_kernels(),
        "all v0.3 RDNA4/CDNA HIP kernels must resolve"
    );
    assert!(
        hip.has_cdna_gemm_symbols(),
        "CDNA gemm symbol support must not return None"
    );

    let m = 19usize;
    let n = 3usize;
    let k = 32usize;
    let w_nibs: Vec<u8> = (0..(m * k)).map(|i| ((i * 3 + 1) % 16) as u8).collect();
    let w_bytes = pack_4bit(&w_nibs);
    let sc_bytes: Vec<u8> = (0..(m * (k / 16)))
        .map(|i| f32_to_ue4m3_byte_exact(0.5 + 0.25 * ((i % 3) as f32)))
        .collect();
    let ws2_host = 0.75f32;
    let x_vals: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.17).sin() * 2.0).collect();
    let x_bytes = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);

    let d_w = hip.upload_bytes(&w_bytes).unwrap();
    let d_sc = hip.upload_bytes(&sc_bytes).unwrap();
    let d_x = hip.upload_bytes(&x_bytes).unwrap();
    let d_y = hip.alloc_bytes(m * n * 4).unwrap();

    let mut desc = TensorRuntimeDesc::default();
    desc.native_dtype = LSI4_DTYPE_NVFP4;
    desc.flags = DESC_FLAG_IS_PASSTHROUGH;
    desc.m_rows = m as u32;
    desc.k_cols = k as u32;
    desc.post_scale_f32 = 1.25;

    let mut aux = Lsi4AuxTensors::default();
    aux.scale_dtype = LSI4_DTYPE_UE4M3;
    aux.scale_kind = LSI4_SCALE_PER_BLK16;
    aux.group_size = 16;
    aux.scale_rows = m as u32;
    aux.scale_cols = (k / 16) as u32;
    aux.aux_mem_flags = LSI4_AUX_MEM_HIP_DEVICE;
    aux.weight_scale_ptr = d_sc.as_raw_ptr() as *const c_void;
    aux.weight_scale_2_ptr = (&ws2_host as *const f32) as *const c_void;

    let rt_hip = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_HIP,
        ..Default::default()
    }))
    .unwrap();

    rt_hip
        .exec_linear_desc(
            &desc,
            d_w.as_raw_ptr() as *const c_void,
            w_bytes.len(),
            Some(&aux),
            d_x.as_raw_ptr() as *const c_void,
            d_y.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n as u32,
            LSI4_MEM_AUTO,
            std::ptr::null_mut(),
        )
        .unwrap();
    let mut y_hip_bytes = vec![0u8; m * n * 4];
    d_y.download(&mut y_hip_bytes).unwrap();
    let y_hip_f64 = decode_bytes_to_f64_vec(&y_hip_bytes, m * n, LSI4_DTYPE_F32);

    let d_deq = hip.alloc_bytes(m * k * 4).unwrap();
    let mut desc_deq = desc;
    desc_deq.post_scale_f32 = 1.0;
    rt_hip
        .dequant_desc(
            &desc_deq,
            d_w.as_raw_ptr() as *const c_void,
            w_bytes.len(),
            Some(&aux),
            d_deq.as_raw_ptr(),
            LSI4_DTYPE_F32,
            LSI4_MEM_HIP_DATA_HOST_DESC,
            std::ptr::null_mut(),
        )
        .unwrap();
    let mut deq_host = vec![0u8; m * k * 4];
    d_deq.download(&mut deq_host).unwrap();
    assert!(
        (read_f32_le(&deq_host, 0) - e2m1_nib_to_f32(w_nibs[0]) * 0.5 * ws2_host).abs() < 1e-4
    );

    aux.aux_mem_flags = LSI4_AUX_MEM_HOST;
    aux.weight_scale_ptr = sc_bytes.as_ptr() as *const c_void;
    let mut y_mixed = vec![0u8; m * n * 4];
    rt_hip
        .exec_linear_desc(
            &desc,
            d_w.as_raw_ptr() as *const c_void,
            w_bytes.len(),
            Some(&aux),
            d_x.as_raw_ptr() as *const c_void,
            y_mixed.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n as u32,
            LSI4_MEM_AUTO,
            std::ptr::null_mut(),
        )
        .unwrap();
    let y_mixed_f64 = decode_bytes_to_f64_vec(&y_mixed, m * n, LSI4_DTYPE_F32);
    let ref_f64 = cpu_fp64_reference_any_dtype_gemm(
        &w_bytes,
        Some(&sc_bytes),
        None,
        None,
        None,
        &x_bytes,
        ws2_host as f64,
        1.25,
        m,
        n,
        k,
        LSI4_DTYPE_NVFP4,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_UE4M3,
        0,
        0,
        3,
        16,
        k / 16,
        false,
        false,
    );
    let bh = check_bh_new_7(&y_hip_f64, &ref_f64, LSI4_DTYPE_F32, 2.0);
    assert!(
        bh.passed,
        "HIP device zero-copy NVFP4 vs FP64 oracle failed: {:?}",
        bh
    );
    let bh2 = check_bh_new_7(&y_mixed_f64, &ref_f64, LSI4_DTYPE_F32, 2.0);
    assert!(
        bh2.passed,
        "HIP mixed aux host scale vs FP64 oracle failed: {:?}",
        bh2
    );
}

/// Verify V3-compressed `F8_E5M2` and `U8` tensors paired with companion `weight_scale`,
/// `weight_scale_2` (ensuring `tensor_scale_secondary` is never squared when `weight_scale_2_ptr` is
/// supplied), `qzeros` (including all-zero `T0` row `0` with non-zero `qzeros[0]`), and `bias`
/// across linear (`F32` and `F64`), embedding gather, and dequantization.
///
/// Exactness: An all-zero quantized row `w_u8[0, :] == 0` with non-zero zero-point `qz_u8[0]`
/// evaluates to `(-qz_u8[0]) * row_scale[0] * post_scale` rather than zero.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `encode_bitlock_v3`, `Lsi4Runtime::exec_linear_desc`, `Lsi4Runtime::exec_embed_desc`,
/// `Lsi4Runtime::dequant_desc`, `cpu_fp64_reference_any_dtype_gemm`.
#[test]
fn test_v3_companion_scales_qzeros_and_embed_dequant_parity() {
    let m = 16usize;
    let n = 3usize;
    let k = 64usize;
    let rt = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();

    // 1. V3-compressed F8_E5M2 + companion per-row weight_scale + weight_scale_2 + post_scale
    let w_vals: Vec<f32> = (0..(m * k))
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.25)
        .collect();
    let w_f8 = encode_f32_to_bytes(&w_vals, LSI4_DTYPE_F8_E5M2);
    let mut spec_f8 = BitLockV3EncodeSpec {
        role: TensorRole::LinearWeight2D,
        native_dtype: DtypeCode::F8E5M2,
        m_rows: m as u32,
        k_cols: k as u32,
        num_experts: 1,
        accuracy_mode: AccuracyMode::StrictBitwise,
        ..Default::default()
    };
    spec_f8.tensor_scale_secondary = 0.75;
    spec_f8.post_scale_f32 = 1.25;
    let enc_f8 = encode_bitlock_v3(&spec_f8, &w_f8).unwrap();

    let row_scales: Vec<f32> = (0..m).map(|r| 0.5 + 0.1 * ((r % 5) as f32)).collect();
    let sc_bytes = encode_f32_to_bytes(&row_scales, LSI4_DTYPE_F32);
    let ws2 = 0.75f32;
    let x_vals: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.13).sin() * 1.7).collect();
    let x_bf16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);

    let mut aux_f8 = Lsi4AuxTensors::default();
    aux_f8.scale_dtype = LSI4_DTYPE_F32;
    aux_f8.scale_kind = LSI4_SCALE_PER_ROW;
    aux_f8.scale_rows = m as u32;
    aux_f8.scale_cols = 1;
    aux_f8.weight_scale_ptr = sc_bytes.as_ptr() as *const c_void;
    aux_f8.weight_scale_2_ptr = (&ws2 as *const f32) as *const c_void;

    let mut y_f8_bytes = vec![0u8; n * m * 4];
    rt.exec_linear_desc(
        &enc_f8.desc,
        enc_f8.payload.as_ptr() as *const c_void,
        enc_f8.payload.len(),
        Some(&aux_f8),
        x_bf16.as_ptr() as *const c_void,
        y_f8_bytes.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_F32,
        n as u32,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
    )
    .unwrap();
    let y_f8_f64 = decode_bytes_to_f64_vec(&y_f8_bytes, m * n, LSI4_DTYPE_F32);
    let ref_f8 = cpu_fp64_reference_any_dtype_gemm(
        &w_f8,
        Some(&sc_bytes),
        None,
        None,
        None,
        &x_bf16,
        ws2 as f64,
        1.25,
        m,
        n,
        k,
        LSI4_DTYPE_F8_E5M2,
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
    let max_abs_f8 = y_f8_f64
        .iter()
        .zip(ref_f8.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_abs_f8 <= 1e-4,
        "V3 F8_E5M2 + companion scales max_abs={}",
        max_abs_f8
    );
    let bh = check_bh_new_7(&y_f8_f64, &ref_f8, LSI4_DTYPE_F8_E5M2, 0.5);
    assert!(
        bh.passed,
        "V3 F8_E5M2 + companion scales parity failed: {:?}",
        bh
    );

    // 2. V3 U8 with exact zero row 0 (T0 Zero) + non-zero qzeros[0] + bias
    let mut w_u8 = vec![0u8; m * k];
    for r in 1..m {
        for c in 0..k {
            w_u8[r * k + c] = (((r * 17 + c * 5) % 240) + 8) as u8;
        }
    }
    let qz_u8: Vec<u8> = (0..m).map(|r| 100 + (r as u8) * 5).collect();
    let bias_vals: Vec<f32> = (0..m).map(|r| (r as f32 - 7.5) * 0.25).collect();
    let bias_bytes = encode_f32_to_bytes(&bias_vals, LSI4_DTYPE_F32);

    let mut spec_u8 = BitLockV3EncodeSpec {
        role: TensorRole::LinearWeight2D,
        native_dtype: DtypeCode::U8,
        m_rows: m as u32,
        k_cols: k as u32,
        num_experts: 1,
        accuracy_mode: AccuracyMode::StrictBitwise,
        ..Default::default()
    };
    spec_u8.post_scale_f32 = 0.5;
    let enc_u8 = encode_bitlock_v3(&spec_u8, &w_u8).unwrap();

    let mut aux_u8 = Lsi4AuxTensors::default();
    aux_u8.scale_dtype = LSI4_DTYPE_F32;
    aux_u8.zero_dtype = LSI4_DTYPE_U8;
    aux_u8.bias_dtype = LSI4_DTYPE_F32;
    aux_u8.scale_kind = LSI4_SCALE_PER_ROW;
    aux_u8.scale_rows = m as u32;
    aux_u8.scale_cols = 1;
    aux_u8.group_size = k as u32;
    aux_u8.weight_scale_ptr = sc_bytes.as_ptr() as *const c_void;
    aux_u8.qzeros_ptr = qz_u8.as_ptr() as *const c_void;
    aux_u8.bias_ptr = bias_bytes.as_ptr() as *const c_void;

    let x_f32_bytes = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_F32);
    let x_f64_bytes = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_F64);
    let mut y_u8_f32 = vec![0.0f32; m * n];
    rt.exec_linear_desc(
        &enc_u8.desc,
        enc_u8.payload.as_ptr() as *const c_void,
        enc_u8.payload.len(),
        Some(&aux_u8),
        x_f32_bytes.as_ptr() as *const c_void,
        y_u8_f32.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_F32,
        n as u32,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
    )
    .unwrap();
    let mut y_u8_f64 = vec![0.0f64; m * n];
    rt.exec_linear_desc(
        &enc_u8.desc,
        enc_u8.payload.as_ptr() as *const c_void,
        enc_u8.payload.len(),
        Some(&aux_u8),
        x_f64_bytes.as_ptr() as *const c_void,
        y_u8_f64.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_F64,
        LSI4_DTYPE_F64,
        n as u32,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
    )
    .unwrap();

    let ref_u8 = cpu_fp64_reference_any_dtype_gemm(
        &w_u8,
        Some(&sc_bytes),
        Some(&qz_u8),
        None,
        Some(&bias_bytes),
        &x_f64_bytes,
        1.0,
        0.5,
        m,
        n,
        k,
        LSI4_DTYPE_U8,
        LSI4_DTYPE_F64,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_U8,
        LSI4_DTYPE_F32,
        LSI4_SCALE_PER_ROW as u32,
        k,
        1,
        false,
        false,
    );
    for idx in 0..(m * n) {
        assert!(
            (y_u8_f64[idx] - ref_u8[idx]).abs() < 1e-10,
            "V3 U8 F64 linear mismatch at {}: {} vs {}",
            idx,
            y_u8_f64[idx],
            ref_u8[idx]
        );
        assert!(
            ((y_u8_f32[idx] as f64) - ref_u8[idx]).abs() < 1e-3,
            "V3 U8 F32 linear mismatch at {}: {} vs {}",
            idx,
            y_u8_f32[idx],
            ref_u8[idx]
        );
    }

    let tids: [i64; 3] = [0, 5, 15];
    let mut emb_out = vec![0.0f32; 3 * k];
    rt.exec_embed_desc(
        &enc_u8.desc,
        enc_u8.payload.as_ptr() as *const c_void,
        enc_u8.payload.len(),
        Some(&aux_u8),
        tids.as_ptr() as *const c_void,
        LSI4_DTYPE_I64,
        emb_out.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_F32,
        3,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
    )
    .unwrap();
    for (ti, &r) in tids.iter().enumerate() {
        let rr = r as usize;
        for c in 0..k {
            let expected =
                ((w_u8[rr * k + c] as f64 - qz_u8[rr] as f64) * (row_scales[rr] as f64) * 0.5)
                    as f32;
            assert!(
                (emb_out[ti * k + c] - expected).abs() < 1e-5,
                "V3 embed row {} col {} mismatch",
                rr,
                c
            );
        }
    }

    let mut deq_out = vec![0.0f32; m * k];
    rt.dequant_desc(
        &enc_u8.desc,
        enc_u8.payload.as_ptr() as *const c_void,
        enc_u8.payload.len(),
        Some(&aux_u8),
        deq_out.as_mut_ptr() as *mut c_void,
        LSI4_DTYPE_F32,
        LSI4_MEM_ALL_HOST,
        std::ptr::null_mut(),
    )
    .unwrap();
    for r in 0..m {
        for c in 0..k {
            let expected =
                ((w_u8[r * k + c] as f64 - qz_u8[r] as f64) * (row_scales[r] as f64) * 0.5) as f32;
            assert!(
                (deq_out[r * k + c] - expected).abs() < 1e-5,
                "V3 dequant ({},{}) mismatch",
                r,
                c
            );
        }
    }
}

/// Verify per-row `U8` `qzeros` indexing (`LSI4_SCALE_PER_ROW`) when `aux.group_size < K` across
/// CPU, HIP, and Vulkan backends so per-row zero-points never index out-of-bounds by group.
///
/// Exactness: Under `LSI4_SCALE_PER_ROW`, row `r` uses `qzeros[r]` and `weight_scale[r]` across
/// all `K` columns regardless of `aux.group_size`.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `Lsi4Runtime::exec_linear_desc`, `Lsi4Runtime::dequant_desc`, `cpu_fp64_reference_any_dtype_gemm`.
#[test]
fn test_live_gpu_per_row_qzeros_u8_hip_vulkan_cpu_parity() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let m = 16usize;
    let n = 4usize;
    let k = 64usize;

    let w_u8: Vec<u8> = (0..(m * k)).map(|i| ((i * 29 + 7) % 256) as u8).collect();
    let row_scales: Vec<f32> = (0..m).map(|r| 0.25 + 0.05 * (r as f32)).collect();
    let sc_bytes = encode_f32_to_bytes(&row_scales, LSI4_DTYPE_F32);
    let qz_u8: Vec<u8> = (0..m).map(|r| 90 + (r as u8) * 7).collect();
    let x_vals: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.19).cos() * 1.4).collect();
    let x_bf16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);

    let mut desc = TensorRuntimeDesc::default();
    desc.native_dtype = LSI4_DTYPE_U8;
    desc.flags = DESC_FLAG_IS_PASSTHROUGH;
    desc.m_rows = m as u32;
    desc.k_cols = k as u32;

    let mut aux = Lsi4AuxTensors::default();
    aux.scale_dtype = LSI4_DTYPE_F32;
    aux.zero_dtype = LSI4_DTYPE_U8;
    aux.scale_kind = LSI4_SCALE_PER_ROW;
    aux.scale_rows = m as u32;
    aux.scale_cols = 1;
    aux.group_size = 16;
    aux.weight_scale_ptr = sc_bytes.as_ptr() as *const c_void;
    aux.qzeros_ptr = qz_u8.as_ptr() as *const c_void;

    let ref_f64 = cpu_fp64_reference_any_dtype_gemm(
        &w_u8,
        Some(&sc_bytes),
        Some(&qz_u8),
        None,
        None,
        &x_bf16,
        1.0,
        1.0,
        m,
        n,
        k,
        LSI4_DTYPE_U8,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_U8,
        0,
        LSI4_SCALE_PER_ROW as u32,
        16,
        1,
        false,
        false,
    );

    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let mut y_cpu = vec![0.0f32; m * n];
    rt_cpu
        .exec_linear_desc(
            &desc,
            w_u8.as_ptr() as *const c_void,
            w_u8.len(),
            Some(&aux),
            x_bf16.as_ptr() as *const c_void,
            y_cpu.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n as u32,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    for i in 0..(m * n) {
        assert!(
            (y_cpu[i] as f64 - ref_f64[i]).abs() < 1e-2,
            "CPU per-row qzeros mismatch at {}",
            i
        );
    }

    let mut deq_cpu = vec![0.0f32; m * k];
    rt_cpu
        .dequant_desc(
            &desc,
            w_u8.as_ptr() as *const c_void,
            w_u8.len(),
            Some(&aux),
            deq_cpu.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_F32,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    for r in 0..m {
        for c in 0..k {
            let exp = ((w_u8[r * k + c] as f64 - qz_u8[r] as f64) * (row_scales[r] as f64)) as f32;
            assert!((deq_cpu[r * k + c] - exp).abs() < 1e-5);
        }
    }

    if !gpu_is_idle() {
        return;
    }

    for backend in [LSI4_BACKEND_HIP, LSI4_BACKEND_VULKAN] {
        let Ok(rt_gpu) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
            backend_pref: backend,
            ..Default::default()
        })) else {
            continue;
        };
        if rt_gpu.active_backend != backend {
            continue;
        }
        let mut y_gpu = vec![0.0f32; m * n];
        rt_gpu
            .exec_linear_desc(
                &desc,
                w_u8.as_ptr() as *const c_void,
                w_u8.len(),
                Some(&aux),
                x_bf16.as_ptr() as *const c_void,
                y_gpu.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
        let y_gpu_f64: Vec<f64> = y_gpu.iter().map(|&v| v as f64).collect();
        let max_abs = y_gpu_f64
            .iter()
            .zip(ref_f64.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_abs <= 5e-4,
            "GPU backend {} per-row qzeros U8 max_abs={}",
            backend,
            max_abs
        );
        let bh = check_bh_new_7(&y_gpu_f64, &ref_f64, LSI4_DTYPE_BF16, 0.5);
        assert!(
            bh.passed,
            "GPU backend {} per-row qzeros U8 failed: {:?}",
            backend, bh
        );
    }
}

/// Verify V3-compressed planes residing in HIP device memory across multi-token invocations
/// (`N = 2` and `N = 3`) plus streaming block-by-block `ENC_LEGACY_CASCADE_V2_COMPAT` linear and single-row
/// embedding gather execution.
///
/// Exactness: Cached device planes and streaming `ENC_LEGACY_CASCADE_V2_COMPAT` 16-element blocks reconstruct
/// exact weight elements before inner-product accumulation.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `HipBackend::upload_bytes`, `encode_bitlock_v3`, `encode_cascade_chunk`,
/// `Lsi4Runtime::exec_linear_desc`, `Lsi4Runtime::exec_embed_desc`.
#[test]
fn test_hip_device_v3_planes_multi_token_cache_and_tcas_v2_streaming() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let m = 16usize;
    let k = 64usize;

    if gpu_is_idle() {
        if let Ok(hip) = HipBackend::new() {
            let rt_hip = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
                backend_pref: LSI4_BACKEND_HIP,
                ..Default::default()
            }))
            .unwrap();
            if rt_hip.active_backend == LSI4_BACKEND_HIP {
                let w_vals: Vec<f32> = (0..(m * k))
                    .map(|i| (((i * 11 + 5) % 15) as f32 - 7.0) * 0.25)
                    .collect();
                let w_f8 = encode_f32_to_bytes(&w_vals, LSI4_DTYPE_F8_E5M2);
                let spec = BitLockV3EncodeSpec {
                    role: TensorRole::LinearWeight2D,
                    native_dtype: DtypeCode::F8E5M2,
                    m_rows: m as u32,
                    k_cols: k as u32,
                    num_experts: 1,
                    accuracy_mode: AccuracyMode::StrictBitwise,
                    ..Default::default()
                };
                let enc = encode_bitlock_v3(&spec, &w_f8).unwrap();
                let d_planes = hip.upload_bytes(&enc.payload).unwrap();

                for n_tok in [2usize, 3usize] {
                    let x_vals: Vec<f32> = (0..(n_tok * k))
                        .map(|i| ((i as f32) * 0.21 + n_tok as f32).sin())
                        .collect();
                    let x_bf16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);
                    let mut y_out = vec![0.0f32; m * n_tok];
                    rt_hip
                        .exec_linear_desc(
                            &enc.desc,
                            d_planes.as_raw_ptr() as *const c_void,
                            enc.payload.len(),
                            None,
                            x_bf16.as_ptr() as *const c_void,
                            y_out.as_mut_ptr() as *mut c_void,
                            LSI4_DTYPE_BF16,
                            LSI4_DTYPE_F32,
                            n_tok as u32,
                            LSI4_MEM_AUTO,
                            std::ptr::null_mut(),
                        )
                        .unwrap();
                    let ref_f64 = cpu_fp64_reference_any_dtype_gemm(
                        &w_f8, None, None, None, None, &x_bf16, 1.0, 1.0, m, n_tok, k,
                        LSI4_DTYPE_F8_E5M2, LSI4_DTYPE_BF16, 0, 0, 0, 0, 16, 1, false, false,
                    );
                    let y_f64: Vec<f64> = y_out.iter().map(|&v| v as f64).collect();
                    let bh = check_bh_new_7(&y_f64, &ref_f64, LSI4_DTYPE_F32, 1.5);
                    assert!(
                        bh.passed,
                        "HIP device V3 planes token={} parity failed: {:?}",
                        n_tok, bh
                    );
                }
            }
        }
    }

    // 2. Streaming block-by-block `ENC_LEGACY_CASCADE_V2_COMPAT` linear + single-row embed gather
    let w_f16_vals: Vec<f32> = (0..(m * k))
        .map(|i| ((i % 23) as f32 - 11.0) * 0.125)
        .collect();
    let w_f16 = encode_f32_to_bytes(&w_f16_vals, LSI4_DTYPE_F16);
    let tcas_enc = encode_cascade_chunk(
        CascadeInputFormat::Float(FloatFormat::F16),
        &w_f16,
        None,
        false,
    );
    let tcas_payload = tcas_enc.payload;
    let hdr = V3PayloadHeader {
        num_planes: 1,
        block_size: 16,
        tag_fmt: 0,
    };
    let entry = V3PlaneEntry {
        tier_id: 5,
        plane_flags: 0,
        elem_dtype: LSI4_DTYPE_F16,
        encoding: ENC_LEGACY_CASCADE_V2_COMPAT,
        offset_u32: 24,
        byte_len_u32: tcas_payload.len() as u32,
        elem_count: (m * k) as u32,
    };
    let mut v3_wrapped = Vec::with_capacity(24 + tcas_payload.len());
    v3_wrapped.extend_from_slice(bytemuck::bytes_of(&hdr));
    v3_wrapped.extend_from_slice(bytemuck::bytes_of(&entry));
    v3_wrapped.extend_from_slice(&tcas_payload);

    let mut desc = TensorRuntimeDesc::default();
    desc.native_dtype = LSI4_DTYPE_F16;
    desc.m_rows = m as u32;
    desc.k_cols = k as u32;
    desc.planes_byte_len = v3_wrapped.len() as u64;

    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let x_vals: Vec<f32> = (0..(2 * k)).map(|i| ((i as f32) * 0.11).sin()).collect();
    let x_f16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_F16);
    let mut y_f32 = vec![0.0f32; m * 2];
    rt_cpu
        .exec_linear_desc(
            &desc,
            v3_wrapped.as_ptr() as *const c_void,
            v3_wrapped.len(),
            None,
            x_f16.as_ptr() as *const c_void,
            y_f32.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_F16,
            LSI4_DTYPE_F32,
            2,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    let ref_f16 = cpu_fp64_reference_any_dtype_gemm(
        &w_f16, None, None, None, None, &x_f16, 1.0, 1.0, m, 2, k, LSI4_DTYPE_F16, LSI4_DTYPE_F16,
        0, 0, 0, 0, 16, 1, false, false,
    );
    let y_f64: Vec<f64> = y_f32.iter().map(|&v| v as f64).collect();
    let bh = check_bh_new_7(&y_f64, &ref_f16, LSI4_DTYPE_F32, 1.5);
    assert!(
        bh.passed,
        "ENC_LEGACY_CASCADE_V2_COMPAT linear parity failed: {:?}",
        bh
    );

    let tids: [i64; 2] = [0, 11];
    let mut emb = vec![0.0f32; 2 * k];
    rt_cpu
        .exec_embed_desc(
            &desc,
            v3_wrapped.as_ptr() as *const c_void,
            v3_wrapped.len(),
            None,
            tids.as_ptr() as *const c_void,
            LSI4_DTYPE_I64,
            emb.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_F32,
            2,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    for (ti, &rr) in tids.iter().enumerate() {
        let r = rr as usize;
        for c in 0..k {
            assert_eq!(
                emb[ti * k + c],
                decode_float_elem_f32(&w_f16, r * k + c, LSI4_DTYPE_F16)
            );
        }
    }
}

/// Verify asynchronous non-blocking HIP stream (`hipStreamNonBlocking`) zero-copy execution
/// across device-resident and host-resident output buffers without premature buffer deallocation.
///
/// Exactness: Stream-ordered uploads, kernel launches, and downloads on an explicit HIP stream
/// produce outputs matching the 64-bit floating-point (`f64`) oracle within `1e-4`.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `HipBackend::stream_create_nonblocking`, `HipBackend::stream_destroy`,
/// `Lsi4Runtime::exec_linear_desc`.
#[test]
fn test_async_nonblocking_hip_stream_zero_copy() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_is_idle() {
        return;
    }
    let Ok(hip) = HipBackend::new() else {
        return;
    };
    let rt_hip = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_HIP,
        ..Default::default()
    }))
    .unwrap();
    if rt_hip.active_backend != LSI4_BACKEND_HIP {
        return;
    }

    let m = 24usize;
    let n = 3usize;
    let k = 48usize;
    let stream = hip.stream_create_nonblocking().unwrap();

    let w_vals: Vec<f32> = (0..(m * k))
        .map(|i| (((i * 5 + 1) % 13) as f32 - 6.0) * 0.25)
        .collect();
    let x_vals: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.15).cos() * 1.3).collect();
    let sc_vals: Vec<f32> = (0..m).map(|r| 0.5 + 0.05 * (r as f32)).collect();
    let ref_bytes_w;
    let ref_bytes_x;
    let ref_bytes_sc;

    let mut y_host = vec![0.0f32; m * n];
    {
        let w_bf16 = encode_f32_to_bytes(&w_vals, LSI4_DTYPE_BF16);
        let x_bf16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);
        let sc_f32 = encode_f32_to_bytes(&sc_vals, LSI4_DTYPE_F32);
        ref_bytes_w = w_bf16.clone();
        ref_bytes_x = x_bf16.clone();
        ref_bytes_sc = sc_f32.clone();

        let mut desc = TensorRuntimeDesc::default();
        desc.native_dtype = LSI4_DTYPE_BF16;
        desc.flags = DESC_FLAG_IS_PASSTHROUGH;
        desc.m_rows = m as u32;
        desc.k_cols = k as u32;
        desc.post_scale_f32 = 1.1;

        let mut aux = Lsi4AuxTensors::default();
        aux.scale_dtype = LSI4_DTYPE_F32;
        aux.scale_kind = LSI4_SCALE_PER_ROW;
        aux.scale_rows = m as u32;
        aux.scale_cols = 1;
        aux.weight_scale_ptr = sc_f32.as_ptr() as *const c_void;

        let d_w = hip.upload_bytes(&w_bf16).unwrap();
        let d_x = hip.upload_bytes(&x_bf16).unwrap();
        let d_y = hip.alloc_bytes(m * n * 4).unwrap();
        aux.aux_mem_flags = LSI4_AUX_MEM_HOST;
        rt_hip
            .exec_linear_desc(
                &desc,
                d_w.as_raw_ptr() as *const c_void,
                w_bf16.len(),
                Some(&aux),
                d_x.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n as u32,
                LSI4_MEM_AUTO,
                stream,
            )
            .unwrap();
        d_y.download(bytemuck::cast_slice_mut(&mut y_host)).unwrap();

        let mut y_host2 = vec![0.0f32; m * n];
        rt_hip
            .exec_linear_desc(
                &desc,
                d_w.as_raw_ptr() as *const c_void,
                w_bf16.len(),
                Some(&aux),
                x_bf16.as_ptr() as *const c_void,
                y_host2.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n as u32,
                LSI4_MEM_AUTO,
                stream,
            )
            .unwrap();
        for i in 0..(m * n) {
            assert!((y_host[i] - y_host2[i]).abs() < 1e-4);
        }
    }
    hip.stream_destroy(stream).unwrap();

    let ref_f64 = cpu_fp64_reference_any_dtype_gemm(
        &ref_bytes_w,
        Some(&ref_bytes_sc),
        None,
        None,
        None,
        &ref_bytes_x,
        1.0,
        1.1,
        m,
        n,
        k,
        LSI4_DTYPE_BF16,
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
    let y_f64: Vec<f64> = y_host.iter().map(|&v| v as f64).collect();
    let max_abs = y_f64
        .iter()
        .zip(ref_f64.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_abs <= 1e-4,
        "Async nonblocking HIP stream max_abs={}",
        max_abs
    );
    let bh = check_bh_new_7(&y_f64, &ref_f64, LSI4_DTYPE_BF16, 0.5);
    assert!(
        bh.passed,
        "Async nonblocking HIP stream parity failed: {:?}",
        bh
    );
}

/// Verify runtime `disabled_dtypes_mask` (`DisabledDtypesMask::FP8`) GPU passthrough execution
/// across HIP and Vulkan backends plus `detect_mem_max_bytes` memory budget clamping.
///
/// Exactness: Even when `FP8` compression is disabled at runtime, native `FP8` passthrough tensors
/// still execute accurately against the 64-bit floating-point (`f64`) oracle.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `Lsi4Runtime::exec_linear_desc`, `lsi4_effective_disabled_dtypes`, `detect_mem_max_bytes`.
#[test]
fn test_runtime_disable_dtypes_gpu_passthrough() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let m = 16usize;
    let n = 2usize;
    let k = 32usize;
    let w_vals: Vec<f32> = (0..(m * k))
        .map(|i| (((i * 3 + 2) % 17) as f32 - 8.0) * 0.25)
        .collect();
    let w_fp8 = encode_f32_to_bytes(&w_vals, LSI4_DTYPE_F8_E4M3);
    let x_vals: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.27).sin()).collect();
    let x_bf16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);

    let mut desc = TensorRuntimeDesc::default();
    desc.native_dtype = LSI4_DTYPE_F8_E4M3;
    desc.flags = DESC_FLAG_IS_PASSTHROUGH;
    desc.m_rows = m as u32;
    desc.k_cols = k as u32;

    let ref_f64 = cpu_fp64_reference_any_dtype_gemm(
        &w_fp8, None, None, None, None, &x_bf16, 1.0, 1.0, m, n, k, LSI4_DTYPE_F8_E4M3,
        LSI4_DTYPE_BF16, 0, 0, 0, 0, 16, 1, false, false,
    );

    if gpu_is_idle() {
        for backend in [LSI4_BACKEND_HIP, LSI4_BACKEND_VULKAN] {
            let Ok(rt) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
                backend_pref: backend,
                disabled_dtypes_mask: DisabledDtypesMask::FP8,
                honor_env: 0,
                ..Default::default()
            })) else {
                continue;
            };
            if rt.active_backend != backend {
                continue;
            }
            let mut y_f32 = vec![0.0f32; m * n];
            rt.exec_linear_desc(
                &desc,
                w_fp8.as_ptr() as *const c_void,
                w_fp8.len(),
                None,
                x_bf16.as_ptr() as *const c_void,
                y_f32.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
            let y_f64: Vec<f64> = y_f32.iter().map(|&v| v as f64).collect();
            let bh = check_bh_new_7(&y_f64, &ref_f64, LSI4_DTYPE_F32, 1.5);
            assert!(
                bh.passed,
                "Backend {} with DisabledDtypesMask::FP8 failed: {:?}",
                backend, bh
            );
        }
    }

    assert_eq!(
        lsi4_effective_disabled_dtypes(DisabledDtypesMask::FP8, 0),
        DisabledDtypesMask::FP8
    );
    let gib = 1024u64 * 1024 * 1024;
    let mib = 1024u64 * 1024;
    let auto_mem = detect_mem_max_bytes(0);
    assert!(
        auto_mem >= 64 * mib && auto_mem <= 12 * gib,
        "auto mem budget out of [64MiB, 12GiB]: {}",
        auto_mem
    );
    assert_eq!(detect_mem_max_bytes(10 * gib), 10 * gib);
}

/// Verify that initializing `Lsi4Runtime::new` automatically raises the process open file-descriptor
/// soft limit (`RLIMIT_NOFILE`) to at least `4096` (clamped by the operating-system hard limit `rlim_max`).
///
/// Exactness: Prevents `EMFILE` (`Too many open files`) failures when opening multi-shard `.safetensors`
/// checkpoints via Python `liblsi4.so` bindings or the command-line interface without manual `ulimit -n`.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `Lsi4Runtime::new` and `libc::getrlimit`.
#[test]
fn test_rlimit_nofile_auto_raised_at_runtime_init() {
    let _rt = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();

    #[cfg(unix)]
    unsafe {
        let mut rlim = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        let rc = libc::getrlimit(libc::RLIMIT_NOFILE, &mut rlim);
        assert_eq!(rc, 0, "getrlimit(RLIMIT_NOFILE) failed");
        let expected_min = (4096 as libc::rlim_t).min(rlim.rlim_max);
        assert!(
            rlim.rlim_cur >= expected_min,
            "expected RLIMIT_NOFILE rlim_cur >= {}, got {}",
            expected_min,
            rlim.rlim_cur
        );
    }
}

/// Verify stream-ordered GPU scratch-buffer growth (`ensure_act_nat` / `ensure_act_h64`) and uncached
/// execution-plan (`flags == 0`, `Arc::strong_count == 1`) retention on a non-blocking HIP stream
/// (`hipStreamNonBlocking`) without premature `hipFree` corruption or host stalls.
///
/// Lifetime & math exactness: Enqueues escalating batch sizes (`N = 1, 4, 24, 64`) back-to-back on
/// one asynchronous stream so each resized activation buffer and each uncached `V3HipPlan` retires
/// into `HipStreamExecWorkspace::keepalive_ring`, then verifies non-blocking `hipEventQuery` draining
/// recycles pooled `HipEvent` handles and every output matches the 64-bit floating-point (`f64`) oracle.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `Lsi4Runtime::new`, `HipBackend::stream_create_nonblocking`, `Lsi4Runtime::exec_linear_desc`,
/// `HipStreamExecWorkspace::drain_completed_keepalive`, and `HipBackend::stream_destroy`.
#[test]
fn test_async_stream_scratch_growth_and_uncached_plan_keepalive() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_is_idle() {
        return;
    }
    let Ok(rt_uncached) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_HIP,
        flags: 0,
        ..Default::default()
    })) else {
        return;
    };
    if rt_uncached.active_backend != LSI4_BACKEND_HIP {
        return;
    }
    let hip = rt_uncached.hip.as_ref().unwrap();
    let stream = hip.stream_create_nonblocking().unwrap();

    let m = 32usize;
    let k = 128usize;
    let w_vals: Vec<f32> = (0..(m * k))
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.125)
        .collect();
    let w_bf16 = encode_f32_to_bytes(&w_vals, LSI4_DTYPE_BF16);
    let spec = BitLockV3EncodeSpec {
        role: TensorRole::LinearWeight2D,
        native_dtype: DtypeCode::BF16,
        m_rows: m as u32,
        k_cols: k as u32,
        num_experts: 1,
        accuracy_mode: AccuracyMode::StrictBitwise,
        ..Default::default()
    };
    let enc = encode_bitlock_v3(&spec, &w_bf16).unwrap();
    let d_planes = hip.upload_bytes(&enc.payload).unwrap();

    let batch_sizes = [1usize, 4, 24, 64];
    let mut queued = Vec::new();
    for &n_tok in &batch_sizes {
        let x_vals: Vec<f32> = (0..(n_tok * k))
            .map(|i| ((i as f32) * 0.13 + (n_tok as f32) * 0.3).sin())
            .collect();
        let x_bf16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);
        let d_x = hip.upload_bytes(&x_bf16).unwrap();
        let d_y = hip.alloc_bytes(m * n_tok * 4).unwrap();
        rt_uncached
            .exec_linear_desc(
                &enc.desc,
                d_planes.as_raw_ptr() as *const c_void,
                enc.payload.len(),
                None,
                d_x.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n_tok as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                stream,
            )
            .unwrap();
        queued.push((n_tok, x_bf16, d_x, d_y));
    }

    hip.stream_synchronize(stream).unwrap();
    let (enq_tot, rem_len, pooled_evs) = hip.with_stream_workspace(stream, |ws| {
        ws.drain_completed_keepalive();
        (
            ws.keepalive_enqueued_total,
            ws.keepalive_len(),
            ws.free_keepalive_event_count(),
        )
    });
    assert!(
        enq_tot >= batch_sizes.len() as u64,
        "expected uncached plans + resized scratch buffers in keepalive_ring, got enqueued={}",
        enq_tot
    );
    assert_eq!(rem_len, 0, "expected keepalive_ring empty after stream sync + query drain");
    assert!(pooled_evs >= 1, "expected recycled non-timing HipEvent in pool");

    for (n_tok, x_bf16, _d_x, d_y) in queued {
        let mut y_f32 = vec![0.0f32; m * n_tok];
        d_y.download(bytemuck::cast_slice_mut(&mut y_f32)).unwrap();
        let ref_f64 = cpu_fp64_reference_any_dtype_gemm(
            &w_bf16, None, None, None, None, &x_bf16, 1.0, 1.0, m, n_tok, k, LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16, 0, 0, 0, 0, 16, 1, false, false,
        );
        let y_f64: Vec<f64> = y_f32.iter().map(|&v| v as f64).collect();
        let bh = check_bh_new_7(&y_f64, &ref_f64, LSI4_DTYPE_F32, 1.5);
        assert!(
            bh.passed,
            "async scratch growth + uncached keepalive failed for n_tok={}: {:?}",
            n_tok, bh
        );
    }

    hip.stream_destroy(stream).unwrap();
}

/// Verify persistent tagged `ColdStagingSlot` reuse (`(tensor_unique_id, expert_index, stream_sequence)`)
/// across hybrid `--vram-max` host-resident cold experts and grouped Mixture-of-Experts execution on GPU:
/// same-step repeats hit with `0` duplicate Host-to-Device uploads, and subsequent steps reuse persistent
/// staging capacity with `0` additional `hipMalloc` calls.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `Lsi4Runtime::exec_linear_cold_expert_desc`, `Lsi4Runtime::exec_moe_grouped_desc`,
/// `HipBackend::with_stream_workspace`, and `cpu_fp64_reference_any_dtype_gemm`.
#[test]
fn test_cold_expert_staging_tag_hit_and_cross_step_buffer_reuse_gpu() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_is_idle() {
        return;
    }
    let Ok(rt_cold) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_HIP,
        vram_max_bytes: 96 * 1024,
        flags: 0,
        ..Default::default()
    })) else {
        return;
    };
    if rt_cold.active_backend != LSI4_BACKEND_HIP {
        return;
    }
    let hip = rt_cold.hip.as_ref().unwrap();
    let stream = hip.stream_create_nonblocking().unwrap();

    let m = 32usize;
    let k = 128usize;
    let n_tok = 2usize;
    let mut experts_enc = Vec::new();
    let mut experts_raw = Vec::new();
    for eid in 0..3usize {
        let w_vals: Vec<f32> = (0..(m * k))
            .map(|i| (((i * 5 + eid * 11) % 17) as f32 - 8.0) * 0.125)
            .collect();
        let w_bf16 = encode_f32_to_bytes(&w_vals, LSI4_DTYPE_BF16);
        let spec = BitLockV3EncodeSpec {
            role: TensorRole::LinearWeight2D,
            native_dtype: DtypeCode::BF16,
            m_rows: m as u32,
            k_cols: k as u32,
            num_experts: 1,
            accuracy_mode: AccuracyMode::StrictBitwise,
            ..Default::default()
        };
        experts_enc.push(encode_bitlock_v3(&spec, &w_bf16).unwrap());
        experts_raw.push(w_bf16);
    }

    let x1_vals: Vec<f32> = (0..(n_tok * k)).map(|i| ((i as f32) * 0.19).cos()).collect();
    let x1_bf16 = encode_f32_to_bytes(&x1_vals, LSI4_DTYPE_BF16);
    let d_x1 = hip.upload_bytes(&x1_bf16).unwrap();
    let d_y = hip.alloc_bytes(m * n_tok * 4).unwrap();

    // Step 10: Stage cold expert 2 twice with identical (tensor_uid, expert_idx=2, step_seq=10).
    rt_cold
        .exec_linear_cold_expert_desc(
            &experts_enc[2].desc,
            experts_enc[2].payload.as_ptr() as *const c_void,
            experts_enc[2].payload.len(),
            None,
            d_x1.as_raw_ptr() as *const c_void,
            d_y.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n_tok as u32,
            LSI4_MEM_AUTO,
            2,
            Some(10),
            stream,
        )
        .unwrap();
    let (hits_after_1, uploads_after_1, allocs_after_1) = hip.with_stream_workspace(stream, |ws| {
        (ws.cold_staging_hits, ws.cold_staging_uploads, ws.cold_staging_allocs)
    });
    assert_eq!(allocs_after_1, 1);
    assert_eq!(uploads_after_1, 1);
    assert_eq!(hits_after_1, 0);

    rt_cold
        .exec_linear_cold_expert_desc(
            &experts_enc[2].desc,
            experts_enc[2].payload.as_ptr() as *const c_void,
            experts_enc[2].payload.len(),
            None,
            d_x1.as_raw_ptr() as *const c_void,
            d_y.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n_tok as u32,
            LSI4_MEM_AUTO,
            2,
            Some(10),
            stream,
        )
        .unwrap();
    let (hits_after_2, uploads_after_2, allocs_after_2) = hip.with_stream_workspace(stream, |ws| {
        (ws.cold_staging_hits, ws.cold_staging_uploads, ws.cold_staging_allocs)
    });
    assert_eq!(
        hits_after_2, 1,
        "same-step repeat on (tensor_uid, expert_idx=2, step_seq=10) must hit without H2D upload"
    );
    assert_eq!(uploads_after_2, 1);
    assert_eq!(allocs_after_2, 1);

    // Warm up expert 1 in step 10 (allocates slot 1), then run steps 11..=14 across experts 0, 1, 2
    // verifying persistent slot reuse (`0` additional allocations after the 2 active per-step slots warm up!).
    rt_cold
        .exec_linear_cold_expert_desc(
            &experts_enc[1].desc,
            experts_enc[1].payload.as_ptr() as *const c_void,
            experts_enc[1].payload.len(),
            None,
            d_x1.as_raw_ptr() as *const c_void,
            d_y.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n_tok as u32,
            LSI4_MEM_AUTO,
            1,
            Some(10),
            stream,
        )
        .unwrap();
    let allocs_warm = hip.with_stream_workspace(stream, |ws| ws.cold_staging_allocs);
    assert_eq!(allocs_warm, 2);

    for step in 11u64..=14u64 {
        let eid = (step as usize) % 3;
        rt_cold
            .exec_linear_cold_expert_desc(
                &experts_enc[eid].desc,
                experts_enc[eid].payload.as_ptr() as *const c_void,
                experts_enc[eid].payload.len(),
                None,
                d_x1.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n_tok as u32,
                LSI4_MEM_AUTO,
                eid as u32,
                Some(step),
                stream,
            )
            .unwrap();
    }
    hip.stream_synchronize(stream).unwrap();
    let allocs_after_steps = hip.with_stream_workspace(stream, |ws| ws.cold_staging_allocs);
    assert_eq!(
        allocs_after_steps, allocs_warm,
        "subsequent steps must reuse persistent ColdStagingSlot capacity with 0 hipMalloc churn"
    );

    // Verify numerical parity of the final step (`step = 14`, `eid = 2`).
    let mut y_f32 = vec![0.0f32; m * n_tok];
    d_y.download(bytemuck::cast_slice_mut(&mut y_f32)).unwrap();
    let ref_e2 = cpu_fp64_reference_any_dtype_gemm(
        &experts_raw[2],
        None,
        None,
        None,
        None,
        &x1_bf16,
        1.0,
        1.0,
        m,
        n_tok,
        k,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        0,
        0,
        0,
        0,
        16,
        1,
        false,
        false,
    );
    let y_f64: Vec<f64> = y_f32.iter().map(|&v| v as f64).collect();
    let bh = check_bh_new_7(&y_f64, &ref_e2, LSI4_DTYPE_F32, 1.5);
    assert!(bh.passed, "cold-expert GPU parity failed: {:?}", bh);

    // Also verify `exec_moe_grouped_desc` on HIP staging raw host cold experts cleanly.
    let mut all_moe_bf16 = Vec::new();
    for raw in &experts_raw {
        all_moe_bf16.extend_from_slice(raw);
    }
    let mut desc_moe = TensorRuntimeDesc::default();
    desc_moe.native_dtype = LSI4_DTYPE_BF16;
    desc_moe.flags = DESC_FLAG_IS_PASSTHROUGH;
    desc_moe.m_rows = m as u32;
    desc_moe.k_cols = k as u32;
    desc_moe.num_experts = 3;
    let eids: [i32; 4] = [0, 2, 1, 2];
    let eweights: [f32; 4] = [0.6, 0.4, 0.25, 0.75];
    let mut y_moe_hip = vec![0.0f32; n_tok * m];
    rt_cold
        .exec_moe_grouped_desc(
            &desc_moe,
            all_moe_bf16.as_ptr() as *const c_void,
            all_moe_bf16.len(),
            None,
            x1_bf16.as_ptr() as *const c_void,
            eids.as_ptr() as *const c_void,
            eweights.as_ptr() as *const c_void,
            y_moe_hip.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n_tok as u32,
            2,
            LSI4_MEM_ALL_HOST,
            stream,
        )
        .unwrap();
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let mut y_moe_cpu = vec![0.0f32; n_tok * m];
    rt_cpu
        .exec_moe_grouped_desc(
            &desc_moe,
            all_moe_bf16.as_ptr() as *const c_void,
            all_moe_bf16.len(),
            None,
            x1_bf16.as_ptr() as *const c_void,
            eids.as_ptr() as *const c_void,
            eweights.as_ptr() as *const c_void,
            y_moe_cpu.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            n_tok as u32,
            2,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    for i in 0..(n_tok * m) {
        assert!(
            (y_moe_hip[i] - y_moe_cpu[i]).abs() < 2e-2,
            "HIP cold-staged MoE vs CPU mismatch at {}: {} vs {}",
            i,
            y_moe_hip[i],
            y_moe_cpu[i]
        );
    }

    hip.stream_destroy(stream).unwrap();
}

/// Verify multi-step `ABA` `x_ptr` activation-cache correctness on GPU: sibling `Q`/`K`/`V` projections
/// sharing `d_x` within Step 1 share a single quantized activation launch and `step_seq`, while overwriting
/// the identical `d_x` virtual address in place on Step 2 advances `ActCacheState::step_seq` monotonically
/// and re-slices fresh activations without stale-cache corruption.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `Lsi4Runtime::create_linear_plan`, `Lsi4Runtime::exec_linear_plan`,
/// `Lsi4Runtime::{reset_telemetry, get_telemetry}`, and `HipBackend::with_stream_workspace`.
#[test]
fn test_act_cache_monotonic_step_seq_aba_x_ptr_reuse_gpu() {
    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_is_idle() {
        return;
    }
    let Ok(rt_hip) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_HIP,
        ..Default::default()
    })) else {
        return;
    };
    if rt_hip.active_backend != LSI4_BACKEND_HIP {
        return;
    }
    let hip = rt_hip.hip.as_ref().unwrap();
    if !hip.has_matrix_core_kernels() {
        return;
    }
    let stream = hip.stream_create_nonblocking().unwrap();

    let m = 32usize;
    let k = 128usize;
    let n_tok = 4usize;
    let group_id = 9u32;

    let mut d_weights = Vec::new();
    let mut raw_weights = Vec::new();
    let mut plans = Vec::new();
    for slot in 0..3u32 {
        let w_vals: Vec<f32> = (0..(m * k))
            .map(|i| (((i * 3 + (slot as usize) * 7) % 15) as f32 - 7.0) * 0.125)
            .collect();
        let w_bf16 = encode_f32_to_bytes(&w_vals, LSI4_DTYPE_BF16);
        let spec = BitLockV3EncodeSpec {
            role: TensorRole::LinearWeight2D,
            native_dtype: DtypeCode::BF16,
            m_rows: m as u32,
            k_cols: k as u32,
            num_experts: 1,
            accuracy_mode: AccuracyMode::StrictBitwise,
            ..Default::default()
        };
        let enc = encode_bitlock_v3(&spec, &w_bf16).unwrap();
        let dw = hip.upload_bytes(&enc.payload).unwrap();
        let sibling_tag = (group_id << 4) | slot;
        let plan = rt_hip
            .create_linear_plan(
                &enc.desc,
                dw.as_raw_ptr() as *const c_void,
                enc.payload.len(),
                None,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                sibling_tag,
            )
            .unwrap();
        d_weights.push(dw);
        raw_weights.push(w_bf16);
        plans.push(plan);
    }

    // Single reusable `d_x` device buffer -> identical `x_ptr` address across Step 1 and Step 2 (`ABA`)!
    let x_step1: Vec<f32> = (0..(n_tok * k)).map(|i| ((i as f32) * 0.17).sin() * 1.5).collect();
    let x_step1_bf16 = encode_f32_to_bytes(&x_step1, LSI4_DTYPE_BF16);
    let x_step2: Vec<f32> = (0..(n_tok * k)).map(|i| -((i as f32) * 0.23).cos() * 2.25).collect();
    let x_step2_bf16 = encode_f32_to_bytes(&x_step2, LSI4_DTYPE_BF16);

    let d_x = hip.upload_bytes(&x_step1_bf16).unwrap();
    let d_y_s1: Vec<_> = (0..3).map(|_| hip.alloc_bytes(m * n_tok * 4).unwrap()).collect();
    let d_y_s2: Vec<_> = (0..3).map(|_| hip.alloc_bytes(m * n_tok * 4).unwrap()).collect();

    rt_hip.reset_telemetry();
    for s in 0..3 {
        rt_hip
            .exec_linear_plan(
                &plans[s],
                d_x.as_raw_ptr() as *const c_void,
                d_y_s1[s].as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n_tok as u32,
                stream,
            )
            .unwrap();
    }
    let tel1 = rt_hip.get_telemetry();
    let seq1 = hip.with_stream_workspace(stream, |ws| ws.act_cache.step_seq);
    assert!(seq1 >= 1, "expected non-zero step_seq in Step 1");
    assert!(
        tel1.act_cache_hits >= 2,
        "expected K and V to reuse Q's quantized activations in Step 1, got hits={}",
        tel1.act_cache_hits
    );

    // Overwrite `d_x` IN PLACE on `stream` (`ABA`: `d_x.as_raw_ptr()` is unchanged!) and run Step 2.
    hip.upload_bytes_async(d_x.as_raw_ptr(), &x_step2_bf16, stream)
        .unwrap();
    for s in 0..3 {
        rt_hip
            .exec_linear_plan(
                &plans[s],
                d_x.as_raw_ptr() as *const c_void,
                d_y_s2[s].as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_F32,
                n_tok as u32,
                stream,
            )
            .unwrap();
    }
    let seq2 = hip.with_stream_workspace(stream, |ws| ws.act_cache.step_seq);
    assert!(
        seq2 > seq1,
        "Step 2 repeating Q slot on identical x_ptr must advance step_seq monotonically ({} -> {})",
        seq1,
        seq2
    );

    hip.stream_synchronize(stream).unwrap();

    for (step_label, x_bf16_ref, d_ys) in [
        ("step1", &x_step1_bf16, &d_y_s1),
        ("step2_aba", &x_step2_bf16, &d_y_s2),
    ] {
        for s in 0..3 {
            let mut y_f32 = vec![0.0f32; m * n_tok];
            d_ys[s].download(bytemuck::cast_slice_mut(&mut y_f32)).unwrap();
            let ref_f64 = cpu_fp64_reference_any_dtype_gemm(
                &raw_weights[s],
                None,
                None,
                None,
                None,
                x_bf16_ref,
                1.0,
                1.0,
                m,
                n_tok,
                k,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                0,
                0,
                0,
                0,
                16,
                1,
                false,
                false,
            );
            let y_f64: Vec<f64> = y_f32.iter().map(|&v| v as f64).collect();
            let bh = check_bh_new_7(&y_f64, &ref_f64, LSI4_DTYPE_F32, 1.5);
            assert!(
                bh.passed,
                "{} slot {} ABA activation-cache GPU parity failed: {:?}",
                step_label, s, bh
            );
        }
    }

    drop(plans);
    drop(d_weights);
    hip.stream_destroy(stream).unwrap();
}

/// Phase 3D.1a verification gate 1:
/// - `128`-byte `Lsi4MoeExpertPtrs` / `40`-byte `Lsi4MoeProjDesc` / `16`-byte `Lsi4MoeTileWorkItem` C-ABI layout
/// - Pre-built device-resident `Lsi4MoeExpertsPlan` (`gate + up + SwiGLU + down + combine`) executing
///   in 4 GPU launches (`1` Launch-1 bucket+slice + `2` Matrix-Core launches + `1` Launch-4 combine)
///   with `0` `stream_sync_calls`, `0` `d2h_transfer_bytes`, `0` `hipMalloc` calls, and `0` pointer queries
/// - Exact `0x0000` positive-zero output on unrouted / zero-weight tokens (`ew == +-0.0`)
/// - Deterministic smallest-expert-index `(expert_id, slot)` tie-breaking on unordered & duplicate `expert_ids`
#[test]
fn test_phase_3d1a_rdna4_device_expert_ptrs_4launch_grouped_moe_zero_sync_and_tiebreak() {
    use lsi4::common::gpu_abi_layout::{
        Lsi4MoeExpertPtrs, Lsi4MoeProjDesc, Lsi4MoeTileWorkItem, LSI4_MEM_ALL_HIP_DEVICE,
    };
    use lsi4::runtime::moe_executor::Lsi4MoeProjInput;

    assert_eq!(std::mem::size_of::<Lsi4MoeProjDesc>(), 40);
    assert_eq!(std::mem::size_of::<Lsi4MoeExpertPtrs>(), 128);
    assert_eq!(std::mem::size_of::<Lsi4MoeTileWorkItem>(), 16);

    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_is_idle() {
        return;
    }

    let num_experts = 8usize;
    let inter_dim = 128usize;
    let hidden_dim = 128usize;
    let n_tok = 24usize;
    let top_k = 4usize;

    let gen_w = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let vals: Vec<f32> = (0..(rows * cols))
            .map(|i| {
                let s = if ((i * 7 + seed) % 3) == 0 { -1.0f32 } else { 1.0f32 };
                let oct = ((i * 5 + seed) % 5) as i32;
                let frac = 1.0f32 + (((i * 29 + seed * 13) & 0x7F) as f32) / 128.0f32;
                s * frac * (2.0f32).powi(-3 - oct)
            })
            .collect();
        encode_f32_to_bytes(&vals, LSI4_DTYPE_BF16)
    };

    let raw_gate = gen_w(num_experts * inter_dim, hidden_dim, 11);
    let raw_up = gen_w(num_experts * inter_dim, hidden_dim, 23);
    let raw_down = gen_w(num_experts * hidden_dim, inter_dim, 37);

    let enc_proj = |raw: &[u8], m_per_e: usize, k_cols: usize, acc: AccuracyMode| {
        let mut enc = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                role: TensorRole::LinearWeight2D,
                native_dtype: DtypeCode::BF16,
                accuracy_mode: acc,
                bitwise_strict: acc == AccuracyMode::StrictBitwise,
                m_rows: (num_experts * m_per_e) as u32,
                k_cols: k_cols as u32,
                num_experts: 1,
                ..Default::default()
            },
            raw,
        )
        .unwrap();
        enc.desc.m_rows = m_per_e as u32;
        enc.desc.num_experts = num_experts as u32;
        enc
    };

    let enc_g = enc_proj(&raw_gate, inter_dim, hidden_dim, AccuracyMode::StrictBitwise);
    let enc_u = enc_proj(&raw_up, inter_dim, hidden_dim, AccuracyMode::StrictBitwise);
    let enc_d = enc_proj(&raw_down, hidden_dim, inter_dim, AccuracyMode::StrictBitwise);

    let x_vals: Vec<f32> = (0..(n_tok * hidden_dim))
        .map(|i| (((i * 17 + 3) as f32) * 0.13).cos() * 0.75)
        .collect();
    let x_bf16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);

    // Unordered + duplicate `expert_ids` (expert 6 intentionally unrouted; token 7 all zero weights).
    let active_pool = [5i32, 1, 7, 0, 4, 2, 3];
    let mut eids = vec![0i32; n_tok * top_k];
    let mut eweights = vec![0.0f32; n_tok * top_k];
    for tok in 0..n_tok {
        if tok == 7 {
            eids[tok * top_k..tok * top_k + 4].copy_from_slice(&[3, 1, 5, 0]);
            eweights[tok * top_k..tok * top_k + 4].copy_from_slice(&[0.0, -0.0, 0.0, -0.0]);
        } else if tok % 5 == 0 {
            // Duplicate expert 5 in slots 0 and 2, unordered [5, 1, 5, 0]
            eids[tok * top_k..tok * top_k + 4].copy_from_slice(&[5, 1, 5, 0]);
            eweights[tok * top_k..tok * top_k + 4].copy_from_slice(&[0.35, 0.25, 0.15, 0.25]);
        } else {
            for s in 0..top_k {
                eids[tok * top_k + s] = active_pool[(tok * 3 + (3 - s) * 2) % active_pool.len()];
                eweights[tok * top_k + s] = 0.1f32 * ((s + 1) as f32);
            }
        }
    }

    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let plan_cpu = rt_cpu
        .create_moe_experts_plan_stacked(
            Lsi4MoeProjInput {
                desc: &enc_g.desc,
                planes_ptr: enc_g.payload.as_ptr() as *const c_void,
                planes_len: enc_g.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            Lsi4MoeProjInput {
                desc: &enc_u.desc,
                planes_ptr: enc_u.payload.as_ptr() as *const c_void,
                planes_len: enc_u.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            Lsi4MoeProjInput {
                desc: &enc_d.desc,
                planes_ptr: enc_d.payload.as_ptr() as *const c_void,
                planes_len: enc_d.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
        )
        .unwrap();
    let mut y_cpu_bf16 = vec![0xFFu8; n_tok * hidden_dim * 2];
    rt_cpu
        .exec_moe_experts_plan(
            &plan_cpu,
            x_bf16.as_ptr() as *const c_void,
            eids.as_ptr() as *const c_void,
            eweights.as_ptr() as *const c_void,
            y_cpu_bf16.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();

    let Ok(rt_hip) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_HIP,
        ..Default::default()
    })) else {
        return;
    };
    if rt_hip.active_backend != LSI4_BACKEND_HIP {
        return;
    }
    let hip = rt_hip.hip.as_ref().unwrap();
    if !hip.is_rdna4() {
        return;
    }

    let plan_hip = rt_hip
        .create_moe_experts_plan_stacked(
            Lsi4MoeProjInput {
                desc: &enc_g.desc,
                planes_ptr: enc_g.payload.as_ptr() as *const c_void,
                planes_len: enc_g.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            Lsi4MoeProjInput {
                desc: &enc_u.desc,
                planes_ptr: enc_u.payload.as_ptr() as *const c_void,
                planes_len: enc_u.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            Lsi4MoeProjInput {
                desc: &enc_d.desc,
                planes_ptr: enc_d.payload.as_ptr() as *const c_void,
                planes_len: enc_d.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
        )
        .unwrap();
    assert!(
        !plan_hip.device_expert_table_ptr().is_null(),
        "Lsi4MoeExpertPtrs table must be pre-uploaded to VRAM at plan build time"
    );

    let stream = hip.stream_create_nonblocking().unwrap();
    let d_x = hip.upload_bytes(&x_bf16).unwrap();
    let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids)).unwrap();
    let d_ew = hip.upload_bytes(bytemuck::cast_slice(&eweights)).unwrap();
    let d_y = hip.alloc_bytes(n_tok * hidden_dim * 2).unwrap();
    // Fill output with non-zero sentinel bytes to prove Launch 4 overwrites unrouted tokens with 0x0000.
    hip.memset_d32_async(d_y.as_raw_ptr(), 0x7FC0_7FC0, (n_tok * hidden_dim) / 2, stream)
        .unwrap();

    // Warmup 1 step to initialize per-stream scratchpad, then audit 8 steady-state steps.
    rt_hip
        .exec_moe_experts_plan(
            &plan_hip,
            d_x.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ew.as_raw_ptr() as *const c_void,
            d_y.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .unwrap();
    hip.stream_synchronize(stream).unwrap();

    hip.reset_telemetry();
    let steps = 8u64;
    for _ in 0..steps {
        rt_hip
            .exec_moe_experts_plan(
                &plan_hip,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ew.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HIP_DEVICE,
                stream,
            )
            .unwrap();
    }

    let tel = rt_hip.get_telemetry();
    assert_eq!(tel.stream_sync_calls, 0, "expected 0 host syncs during grouped GPU MoE");
    assert_eq!(hip.d2h_transfer_bytes(), 0, "expected 0 D2H bytes (.nonzero/.item eliminated)");
    assert_eq!(hip.hip_malloc_calls(), 0, "expected 0 steady-state hipMalloc calls");
    assert_eq!(hip.pointer_query_calls(), 0, "expected 0 hipPointerGetAttributes queries");
    assert_eq!(tel.hipblaslt_float_launches, 0, "quantized MoE must run 100% on integer Matrix Cores");
    assert_eq!(tel.h64_act_quant_launches, steps, "expected exactly 1 shared input slice launch per step");
    assert_eq!(
        tel.matrix_core_launches,
        steps * 2,
        "expected exactly 2 grouped Matrix-Core launches (gate+up+SwiGLU and down) per step"
    );

    hip.stream_synchronize(stream).unwrap();
    let mut y_hip_bf16 = vec![0u8; n_tok * hidden_dim * 2];
    d_y.download(&mut y_hip_bf16).unwrap();

    // Token 7 had `ew == +-0.0` across all slots: output must be exact `0x0000` positive zero.
    let tok7_bytes = &y_hip_bf16[7 * hidden_dim * 2..8 * hidden_dim * 2];
    assert!(
        tok7_bytes.iter().all(|&b| b == 0),
        "unrouted / zero-weight token 7 must be exact 0x0000 zero-filled"
    );
    assert_eq!(
        tok7_bytes,
        &y_cpu_bf16[7 * hidden_dim * 2..8 * hidden_dim * 2]
    );

    let got_f64 = decode_bytes_to_f64_vec(&y_hip_bf16, n_tok * hidden_dim, LSI4_DTYPE_BF16);
    let ref_f64 = decode_bytes_to_f64_vec(&y_cpu_bf16, n_tok * hidden_dim, LSI4_DTYPE_BF16);
    let bh = check_bh_new_7(&got_f64, &ref_f64, LSI4_DTYPE_BF16, 1.5);
    assert!(
        bh.passed,
        "Phase 3D.1a 4-launch RDNA 4 grouped MoE vs CPU VNNI parity failed: {:?}",
        bh
    );

    // Also verify multi-family + H_64 `down_proj` sticky-SwiGLU path (`lsi4_rdna4_moe_swiglu_slice_from_sticky`)
    // with `0` host syncs and exact parity vs CPU VNNI:
    let enc_g_m = enc_proj(&raw_gate, inter_dim, hidden_dim, AccuracyMode::OutputReferred);
    let enc_u_m = enc_proj(&raw_up, inter_dim, hidden_dim, AccuracyMode::OutputReferred);
    let enc_d_m = enc_proj(&raw_down, hidden_dim, inter_dim, AccuracyMode::OutputReferred);
    let plan_cpu_m = rt_cpu
        .create_moe_experts_plan_stacked(
            Lsi4MoeProjInput {
                desc: &enc_g_m.desc,
                planes_ptr: enc_g_m.payload.as_ptr() as *const c_void,
                planes_len: enc_g_m.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            Lsi4MoeProjInput {
                desc: &enc_u_m.desc,
                planes_ptr: enc_u_m.payload.as_ptr() as *const c_void,
                planes_len: enc_u_m.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            Lsi4MoeProjInput {
                desc: &enc_d_m.desc,
                planes_ptr: enc_d_m.payload.as_ptr() as *const c_void,
                planes_len: enc_d_m.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
        )
        .unwrap();
    let mut y_cpu_m = vec![0u8; n_tok * hidden_dim * 2];
    rt_cpu
        .exec_moe_experts_plan(
            &plan_cpu_m,
            x_bf16.as_ptr() as *const c_void,
            eids.as_ptr() as *const c_void,
            eweights.as_ptr() as *const c_void,
            y_cpu_m.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    let plan_hip_m = rt_hip
        .create_moe_experts_plan_stacked(
            Lsi4MoeProjInput {
                desc: &enc_g_m.desc,
                planes_ptr: enc_g_m.payload.as_ptr() as *const c_void,
                planes_len: enc_g_m.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            Lsi4MoeProjInput {
                desc: &enc_u_m.desc,
                planes_ptr: enc_u_m.payload.as_ptr() as *const c_void,
                planes_len: enc_u_m.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            Lsi4MoeProjInput {
                desc: &enc_d_m.desc,
                planes_ptr: enc_d_m.payload.as_ptr() as *const c_void,
                planes_len: enc_d_m.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
        )
        .unwrap();
    rt_hip
        .exec_moe_experts_plan(
            &plan_hip_m,
            d_x.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ew.as_raw_ptr() as *const c_void,
            d_y.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .unwrap();
    hip.stream_synchronize(stream).unwrap();
    hip.reset_telemetry();
    rt_hip
        .exec_moe_experts_plan(
            &plan_hip_m,
            d_x.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ew.as_raw_ptr() as *const c_void,
            d_y.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .unwrap();
    let tel_m = rt_hip.get_telemetry();
    assert_eq!(tel_m.stream_sync_calls, 0);
    assert_eq!(hip.d2h_transfer_bytes(), 0);
    assert_eq!(hip.hip_malloc_calls(), 0);
    hip.stream_synchronize(stream).unwrap();
    let mut y_hip_m = vec![0u8; n_tok * hidden_dim * 2];
    d_y.download(&mut y_hip_m).unwrap();
    let bh_m = check_bh_new_7(
        &decode_bytes_to_f64_vec(&y_hip_m, n_tok * hidden_dim, LSI4_DTYPE_BF16),
        &decode_bytes_to_f64_vec(&y_cpu_m, n_tok * hidden_dim, LSI4_DTYPE_BF16),
        LSI4_DTYPE_BF16,
        1.5,
    );
    assert!(bh_m.passed, "multi-family H_64 MoE parity failed: {:?}", bh_m);

    drop(plan_hip_m);
    drop(plan_hip);
    hip.stream_destroy(stream).unwrap();
}

/// Phase 3D.1a verification gate 2:
/// - `FP32` `StickySuperAccI128` (`subfmt 15/17`) + `H_64` online integer Walsh-Hadamard grouped MoE
/// - Native `BF16` passthrough MoE routed to normal `hipBLASLt` (`0` host syncs, `0` VALU GEMM)
/// - `Lsi4ModelHandle` load-time `prebuild_all_moe_plans()` + `exec_moe_layer` on per-expert `.safetensors`
///   (`0` post-open `aux_disk_reads`, `0` steady-state `hipMalloc`, `0` host syncs)
#[test]
fn test_phase_3d1a_moe_fp32_u128_h64_native_hipblaslt_and_model_handle_prebuild() {
    use lsi4::common::gpu_abi_layout::LSI4_MEM_ALL_HIP_DEVICE;
    use lsi4::runtime::Lsi4ModelHandle;
    use lsi4::codec::TransformKind;

    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_is_idle() {
        return;
    }
    let Ok(rt_hip) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_HIP,
        ..Default::default()
    })) else {
        return;
    };
    if rt_hip.active_backend != LSI4_BACKEND_HIP {
        return;
    }
    let hip = rt_hip.hip.as_ref().unwrap();
    if !hip.is_rdna4() {
        return;
    }
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let stream = hip.stream_create_nonblocking().unwrap();

    // 1a. FP32 `subfmt 15` (`StickySuperAccI128`, 0 host syncs, <= 1.5 FP32 ULP vs CPU VNNI).
    {
        let e = 4usize;
        let m = 64usize;
        let k = 64usize;
        let n_tok = 6usize;
        let top_k = 2usize;
        let mut w_bytes = Vec::with_capacity(e * m * k * 4);
        for r in 0..(e * m) {
            for c in 0..k {
                let de15 = ((r + c * 3) % 4) as u32;
                let mant = ((r as u32).wrapping_mul(0x13_579B) ^ (c as u32).wrapping_mul(0x24_68AC))
                    & 0x7F_FFFF;
                let sgn = (((r + c) & 1) as u32) << 31;
                w_bytes.extend_from_slice(&(sgn | ((126u32 - de15) << 23) | mant).to_le_bytes());
            }
        }
        let mut enc_fp32 = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                role: TensorRole::LinearWeight2D,
                native_dtype: DtypeCode::F32,
                activation_dtype: LSI4_DTYPE_F32,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                m_rows: (e * m) as u32,
                k_cols: k as u32,
                num_experts: 1,
                ..Default::default()
            },
            &w_bytes,
        )
        .unwrap();
        assert!(
            !enc_fp32.passthrough_preferred,
            "4-octave FP32 weights must compress into subfmt 15"
        );
        enc_fp32.desc.m_rows = m as u32;
        enc_fp32.desc.num_experts = e as u32;

        let mut x_bytes = Vec::with_capacity(n_tok * k * 4);
        for i in 0..(n_tok * k) {
            let mant = ((i as u32).wrapping_mul(0x5BD1_E995) ^ 0x1234_5678) & 0x7F_FFFF;
            let sgn = (((i * 3 + 1) & 1) as u32) << 31;
            x_bytes.extend_from_slice(&(sgn | (126u32 << 23) | mant).to_le_bytes());
        }
        let eids: [i32; 12] = [3, 0, 2, 1, 1, 3, 0, 2, 2, 2, 3, 1];
        let ews: [f32; 12] = [0.6, 0.4, 0.7, 0.3, 0.5, 0.5, 0.25, 0.75, 0.4, 0.6, 0.8, 0.2];

        let mut y_cpu = vec![0.0f32; n_tok * m];
        rt_cpu
            .exec_moe_grouped_desc(
                &enc_fp32.desc,
                enc_fp32.payload.as_ptr() as *const c_void,
                enc_fp32.payload.len(),
                None,
                x_bytes.as_ptr() as *const c_void,
                eids.as_ptr() as *const c_void,
                ews.as_ptr() as *const c_void,
                y_cpu.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();

        let d_planes = hip.upload_bytes(&enc_fp32.payload).unwrap();
        let d_x = hip.upload_bytes(&x_bytes).unwrap();
        let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids)).unwrap();
        let d_ew = hip.upload_bytes(bytemuck::cast_slice(&ews)).unwrap();
        let d_y = hip.alloc_bytes(n_tok * m * 4).unwrap();

        rt_hip
            .exec_moe_grouped_desc(
                &enc_fp32.desc,
                d_planes.as_raw_ptr() as *const c_void,
                enc_fp32.payload.len(),
                None,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ew.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                stream,
            )
            .unwrap();
        hip.stream_synchronize(stream).unwrap();
        hip.reset_telemetry();
        rt_hip
            .exec_moe_grouped_desc(
                &enc_fp32.desc,
                d_planes.as_raw_ptr() as *const c_void,
                enc_fp32.payload.len(),
                None,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ew.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                stream,
            )
            .unwrap();
        let tel = rt_hip.get_telemetry();
        assert_eq!(tel.stream_sync_calls, 0);
        assert_eq!(hip.hip_malloc_calls(), 0);
        assert!(tel.matrix_core_launches >= 1);
        hip.stream_synchronize(stream).unwrap();

        let mut y_hip = vec![0.0f32; n_tok * m];
        d_y.download(bytemuck::cast_slice_mut(&mut y_hip)).unwrap();
        let got_f64: Vec<f64> = y_hip.iter().map(|&v| v as f64).collect();
        let ref_f64: Vec<f64> = y_cpu.iter().map(|&v| v as f64).collect();
        let bh = check_bh_new_7(&got_f64, &ref_f64, LSI4_DTYPE_F32, 1.5);
        assert!(bh.passed, "FP32 subfmt 15 grouped MoE GPU vs CPU VNNI parity failed: {:?}", bh);
    }

    // 1b. BF16 + H_64 online integer Walsh-Hadamard grouped MoE (`0` host syncs, `0` hipMalloc).
    {
        let e = 4usize;
        let m = 64usize;
        let k = 64usize;
        let n_tok = 6usize;
        let top_k = 2usize;
        let w_bf16 = encode_f32_to_bytes(
            &(0..(e * m * k))
                .map(|i| (((i * 11 + 5) as f32) * 0.09).sin() * 0.5)
                .collect::<Vec<f32>>(),
            LSI4_DTYPE_BF16,
        );
        let mut enc_h64 = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                role: TensorRole::LinearWeight2D,
                native_dtype: DtypeCode::BF16,
                accuracy_mode: AccuracyMode::OutputReferred,
                transform_kind: Some(TransformKind::Wht64Dyadic),
                sign_seed_u64: 0xDEAD_BEEF_CAFE_1234,
                m_rows: (e * m) as u32,
                k_cols: k as u32,
                num_experts: 1,
                ..Default::default()
            },
            &w_bf16,
        )
        .unwrap();
        enc_h64.desc.m_rows = m as u32;
        enc_h64.desc.num_experts = e as u32;

        let x_bf16 = encode_f32_to_bytes(
            &(0..(n_tok * k))
                .map(|i| (((i * 7 + 1) as f32) * 0.17).cos() * 0.8)
                .collect::<Vec<f32>>(),
            LSI4_DTYPE_BF16,
        );
        let eids: [i32; 12] = [3, 0, 2, 1, 1, 3, 0, 2, 2, 2, 3, 1];
        let ews: [f32; 12] = [0.6, 0.4, 0.7, 0.3, 0.5, 0.5, 0.25, 0.75, 0.4, 0.6, 0.8, 0.2];

        let mut y_cpu = vec![0u8; n_tok * m * 2];
        rt_cpu
            .exec_moe_grouped_desc(
                &enc_h64.desc,
                enc_h64.payload.as_ptr() as *const c_void,
                enc_h64.payload.len(),
                None,
                x_bf16.as_ptr() as *const c_void,
                eids.as_ptr() as *const c_void,
                ews.as_ptr() as *const c_void,
                y_cpu.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();

        let d_planes = hip.upload_bytes(&enc_h64.payload).unwrap();
        let d_x = hip.upload_bytes(&x_bf16).unwrap();
        let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids)).unwrap();
        let d_ew = hip.upload_bytes(bytemuck::cast_slice(&ews)).unwrap();
        let d_y = hip.alloc_bytes(n_tok * m * 2).unwrap();

        rt_hip
            .exec_moe_grouped_desc(
                &enc_h64.desc,
                d_planes.as_raw_ptr() as *const c_void,
                enc_h64.payload.len(),
                None,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ew.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                stream,
            )
            .unwrap();
        hip.stream_synchronize(stream).unwrap();
        hip.reset_telemetry();
        rt_hip
            .exec_moe_grouped_desc(
                &enc_h64.desc,
                d_planes.as_raw_ptr() as *const c_void,
                enc_h64.payload.len(),
                None,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ew.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                stream,
            )
            .unwrap();
        let tel = rt_hip.get_telemetry();
        assert_eq!(tel.stream_sync_calls, 0);
        assert_eq!(hip.hip_malloc_calls(), 0);
        hip.stream_synchronize(stream).unwrap();

        let mut y_hip = vec![0u8; n_tok * m * 2];
        d_y.download(&mut y_hip).unwrap();
        let bh = check_bh_new_7(
            &decode_bytes_to_f64_vec(&y_hip, n_tok * m, LSI4_DTYPE_BF16),
            &decode_bytes_to_f64_vec(&y_cpu, n_tok * m, LSI4_DTYPE_BF16),
            LSI4_DTYPE_BF16,
            1.5,
        );
        assert!(bh.passed, "BF16 H_64 grouped MoE GPU vs CPU VNNI parity failed: {:?}", bh);
    }

    // 2. Native BF16 passthrough MoE routed cleanly to normal `hipBLASLt` (`0` host syncs on device pointers).
    {
        let e = 3usize;
        let m = 64usize;
        let k = 64usize;
        let n_tok = 4usize;
        let top_k = 2usize;
        let w_bf16 = encode_f32_to_bytes(
            &(0..(e * m * k))
                .map(|i| (((i * 5 + 2) as f32) * 0.11).sin() * 0.5)
                .collect::<Vec<f32>>(),
            LSI4_DTYPE_BF16,
        );
        let x_bf16 = encode_f32_to_bytes(
            &(0..(n_tok * k))
                .map(|i| (((i * 3 + 1) as f32) * 0.15).cos() * 0.5)
                .collect::<Vec<f32>>(),
            LSI4_DTYPE_BF16,
        );
        let eids: [i32; 8] = [2, 0, 1, 2, 0, 1, 2, 1];
        let ews: [f32; 8] = [0.5, 0.5, 0.3, 0.7, 0.6, 0.4, 0.8, 0.2];
        let mut desc_nat = TensorRuntimeDesc::default();
        desc_nat.native_dtype = LSI4_DTYPE_BF16;
        desc_nat.flags = DESC_FLAG_IS_PASSTHROUGH;
        desc_nat.m_rows = m as u32;
        desc_nat.k_cols = k as u32;
        desc_nat.num_experts = e as u32;

        let mut y_cpu = vec![0u8; n_tok * m * 2];
        rt_cpu
            .exec_moe_grouped_desc(
                &desc_nat,
                w_bf16.as_ptr() as *const c_void,
                w_bf16.len(),
                None,
                x_bf16.as_ptr() as *const c_void,
                eids.as_ptr() as *const c_void,
                ews.as_ptr() as *const c_void,
                y_cpu.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();

        let d_w = hip.upload_bytes(&w_bf16).unwrap();
        let d_x = hip.upload_bytes(&x_bf16).unwrap();
        let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids)).unwrap();
        let d_ew = hip.upload_bytes(bytemuck::cast_slice(&ews)).unwrap();
        let d_y = hip.alloc_bytes(n_tok * m * 2).unwrap();

        rt_hip
            .exec_moe_grouped_desc(
                &desc_nat,
                d_w.as_raw_ptr() as *const c_void,
                w_bf16.len(),
                None,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ew.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                stream,
            )
            .unwrap();
        hip.stream_synchronize(stream).unwrap();
        hip.reset_telemetry();
        rt_hip
            .exec_moe_grouped_desc(
                &desc_nat,
                d_w.as_raw_ptr() as *const c_void,
                w_bf16.len(),
                None,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ew.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_HIP_DATA_HOST_DESC,
                stream,
            )
            .unwrap();
        let tel = rt_hip.get_telemetry();
        assert_eq!(tel.stream_sync_calls, 0, "native BF16 hipBLASLt MoE must incur 0 host syncs");
        assert!(
            tel.hipblaslt_float_launches >= e as u64,
            "native BF16 MoE must route through normal hipBLASLt"
        );
        hip.stream_synchronize(stream).unwrap();

        let mut y_hip = vec![0u8; n_tok * m * 2];
        d_y.download(&mut y_hip).unwrap();
        let got_f64 = decode_bytes_to_f64_vec(&y_hip, n_tok * m, LSI4_DTYPE_BF16);
        let ref_f64 = decode_bytes_to_f64_vec(&y_cpu, n_tok * m, LSI4_DTYPE_BF16);
        let bh = check_bh_new_7(&got_f64, &ref_f64, LSI4_DTYPE_BF16, 1.5);
        assert!(bh.passed, "native BF16 hipBLASLt MoE parity failed: {:?}", bh);
    }

    // 3. `Lsi4ModelHandle` load-time `prebuild_all_moe_plans` + `exec_moe_layer` on per-expert checkpoint.
    {
        let shm_dir = EphemeralTestDir::new("gpu_3d1a_mh_moe");
        let st_path = shm_dir.join("model.safetensors");
        let e = 4usize;
        let inter = 64usize;
        let hid = 64usize;
        let mut names_and_bufs: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for eid in 0..e {
            for (proj, rows, cols, seed) in [
                ("gate_proj", inter, hid, 10 + eid),
                ("up_proj", inter, hid, 30 + eid),
                ("down_proj", hid, inter, 50 + eid),
            ] {
                let b = encode_f32_to_bytes(
                    &(0..(rows * cols))
                        .map(|i| (((i * 13 + seed) as f32) * 0.07).sin() * 0.5)
                        .collect::<Vec<f32>>(),
                    LSI4_DTYPE_BF16,
                );
                names_and_bufs.push((
                    format!("model.layers.0.mlp.experts.{}.{}.weight", eid, proj),
                    vec![rows, cols],
                    b,
                ));
            }
        }
        let borrowed: Vec<(&str, &str, Vec<usize>, &[u8])> = names_and_bufs
            .iter()
            .map(|(n, sh, b)| (n.as_str(), "BF16", sh.clone(), b.as_slice()))
            .collect();
        write_safetensors_borrowed(&st_path, None, &borrowed);

        let mh_hip = Lsi4ModelHandle::open(
            shm_dir.to_str().unwrap(),
            Some(&Lsi4RuntimeOpts {
                backend_pref: LSI4_BACKEND_HIP,
                ..Default::default()
            }),
        )
        .unwrap();
        let mh_cpu = Lsi4ModelHandle::open(
            shm_dir.to_str().unwrap(),
            Some(&Lsi4RuntimeOpts {
                backend_pref: LSI4_BACKEND_CPU,
                ..Default::default()
            }),
        )
        .unwrap();
        mh_hip.reset_aux_disk_reads();
        assert_eq!(mh_hip.prebuild_all_moe_plans().unwrap(), 1);
        assert_eq!(mh_hip.aux_disk_reads(), 0);

        let n_tok = 5usize;
        let top_k = 2usize;
        let x_bf16 = encode_f32_to_bytes(
            &(0..(n_tok * hid))
                .map(|i| (((i * 9 + 4) as f32) * 0.12).cos() * 0.6)
                .collect::<Vec<f32>>(),
            LSI4_DTYPE_BF16,
        );
        let eids: [i32; 10] = [3, 1, 0, 2, 2, 0, 1, 3, 3, 2];
        let ews: [f32; 10] = [0.7, 0.3, 0.4, 0.6, 0.5, 0.5, 0.2, 0.8, 0.6, 0.4];

        let mut y_cpu = vec![0u8; n_tok * hid * 2];
        mh_cpu
            .exec_moe_layer(
                "model.layers.0.mlp.experts",
                x_bf16.as_ptr() as *const c_void,
                eids.as_ptr() as *const c_void,
                ews.as_ptr() as *const c_void,
                y_cpu.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();

        let mh_hip_dev = mh_hip.runtime.hip.as_ref().unwrap();
        let mh_stream = mh_hip_dev.stream_create_nonblocking().unwrap();
        let d_x = mh_hip_dev.upload_bytes(&x_bf16).unwrap();
        let d_eids = mh_hip_dev.upload_bytes(bytemuck::cast_slice(&eids)).unwrap();
        let d_ew = mh_hip_dev.upload_bytes(bytemuck::cast_slice(&ews)).unwrap();
        let d_y = mh_hip_dev.alloc_bytes(n_tok * hid * 2).unwrap();

        mh_hip
            .exec_moe_layer(
                "model.layers.0.mlp.experts",
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ew.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HIP_DEVICE,
                mh_stream,
            )
            .unwrap();
        mh_hip_dev.stream_synchronize(mh_stream).unwrap();
        mh_hip_dev.reset_telemetry();
        mh_hip
            .exec_moe_layer(
                "model.layers.0.mlp.experts",
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ew.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HIP_DEVICE,
                mh_stream,
            )
            .unwrap();
        assert_eq!(mh_hip.runtime.get_telemetry().stream_sync_calls, 0);
        assert_eq!(mh_hip_dev.hip_malloc_calls(), 0);
        assert_eq!(mh_hip.aux_disk_reads(), 0);
        mh_hip_dev.stream_synchronize(mh_stream).unwrap();

        let mut y_hip = vec![0u8; n_tok * hid * 2];
        d_y.download(&mut y_hip).unwrap();
        let got_f64 = decode_bytes_to_f64_vec(&y_hip, n_tok * hid, LSI4_DTYPE_BF16);
        let ref_f64 = decode_bytes_to_f64_vec(&y_cpu, n_tok * hid, LSI4_DTYPE_BF16);
        let bh = check_bh_new_7(&got_f64, &ref_f64, LSI4_DTYPE_BF16, 1.5);
        assert!(bh.passed, "Lsi4ModelHandle per-expert MoE GPU vs CPU parity failed: {:?}", bh);
        mh_hip_dev.stream_destroy(mh_stream).unwrap();
    }

    hip.stream_destroy(stream).unwrap();
}


/// Phase 3D.1b mandatory `0`-ULP bit-exact (`got_bytes == ref_bytes`) live GPU verification gate:
/// - **(a) Non-zero `bias` on `gate`, `up`, and `down`**, including exact `25`-bit `K = 128` halfway
///   rounding witnesses (`dot = 1.0 - 2^-25` + `bias = 0x4B81_7FFF` on `BF16` `StickyAccI64`, and
///   `dot = 1.0 + 2^-25` + `bias = 2^-24` on `FP32` `StickySuperAccI128`) where double-rounding
///   would flip 1 ULP (`0x4202`/`0x3F82`/`0x4B82` or `0x3F80_0000`) while single-rounding inside
///   `StickyAccI64` / `StickySuperAccI128` yields `0x4201`/`0x3F81`/`0x4B81` and `0x3F80_0001`.
/// - **(b) Non-unit `down_input_scale_inv`** (`0.75` and `1.375`) across both fused Launch 2
///   (`lsi4_*_moe_gate_up_swiglu_*_mc`) and sticky Launch 2b (`lsi4_*_moe_swiglu_slice_from_sticky`).
/// - **(c) IEEE-754 `FP16` subnormals** (`[2^-24, 2^-14)` including exact ties-to-even `0.5 * 2^-24`,
///   `1.5 * 2^-24`, `2.5 * 2^-24`, `-3.5 * 2^-24`, and subnormal-to-normal `1023.5 * 2^-24 -> 2^-14`).
#[test]
fn test_phase_3d1b_moe_zero_ulp_bias_down_scale_inv_and_fp16_subnormals() {
    use lsi4::common::gpu_abi_layout::LSI4_MEM_ALL_HIP_DEVICE;
    use lsi4::runtime::{Lsi4MoeExpertTriplet, Lsi4MoeProjInput};
    use lsi4::codec::TransformKind;

    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_is_idle() {
        return;
    }
    let Ok(rt_hip) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_HIP,
        ..Default::default()
    })) else {
        return;
    };
    if rt_hip.active_backend != LSI4_BACKEND_HIP {
        return;
    }
    let hip = rt_hip.hip.as_ref().unwrap();
    if !hip.has_grouped_moe_kernels() {
        return;
    }
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let stream = hip.stream_create_nonblocking().unwrap();

    // (a1) BF16 StickyAccI64 non-zero bias on gate, up, and down + halfway single-rounding canary
    // across BOTH fused Launch 2 (can_use_fused_gate_up == true) and sticky Launch 2b (H_64 down).
    {
        let e = 2usize;
        let inter = 128usize;
        let hid = 128usize;
        let n_tok = 2usize;
        let top_k = 2usize;

        let mut g_vals = vec![0.0f32; e * inter * hid];
        let mut u_vals = vec![0.0f32; e * inter * hid];
        let mut d_vals = vec![0.0f32; e * hid * inter];
        let mut g_bias_f32 = vec![0.0f32; e * inter];
        let mut u_bias_f32 = vec![0.0f32; e * inter];
        let mut d_bias_f32 = vec![0.0f32; e * hid];

        // Expert 0 halfway single-rounding witnesses across 2 K-blocks (blk64=0: 2^0, blk64=1: 2^-12):
        // - col 0: gate = 16 + 16 = 32 (silu(32) == 32), up = (1 - 2^-25) + 0x4B81_7FFF -> BF16 0x4B81,
        //          down[0, 0] = 2^-24 -> 32 * 0x4B81 * 2^-24 = 32.25 (BF16 0x4201; double-round -> 0x4202).
        g_vals[0] = 16.0;
        g_bias_f32[0] = 16.0;
        u_vals[0] = 1.0;
        u_vals[64] = -f32::from_bits(0x3980_0000); // -2^-12
        u_bias_f32[0] = f32::from_bits(0x4B81_7FFF);
        d_vals[0] = f32::from_bits(0x3380_0000); // 2^-24

        // - col 1: gate = (1 - 2^-25) + 0x4B81_7FFF >= 18 -> silu(g) = g, up = 0 + 2^-24 -> SwiGLU = 0x3F81,
        //          down[1, 1] = 1.0 -> BF16 0x3F81 (double-round -> 0x3F82).
        g_vals[hid] = 1.0;
        g_vals[hid + 64] = -f32::from_bits(0x3980_0000); // -2^-12
        g_bias_f32[1] = f32::from_bits(0x4B81_7FFF);
        u_bias_f32[1] = f32::from_bits(0x3380_0000); // 2^-24
        d_vals[inter + 1] = 1.0;

        // - row 2 of down: col 2 SwiGLU = 1.0 (gate=32, up=2^-5), col 66 SwiGLU = 2^-13 (gate=32, up=2^-18),
        //                  down[2] * swiglu = 1.0 - 2^-25, down_bias[2] = 0x4B81_7FFF -> BF16 0x4B81 (double-round -> 0x4B82).
        g_vals[2 * hid] = 16.0;
        g_bias_f32[2] = 16.0;
        u_vals[2 * hid] = 0.015625; // 2^-6
        u_bias_f32[2] = 0.015625; // sum = 2^-5 -> 32 * 2^-5 = 1.0
        g_vals[66 * hid] = 16.0;
        g_bias_f32[66] = 16.0;
        u_vals[66 * hid] = f32::from_bits(0x3600_0000); // 2^-19
        u_bias_f32[66] = f32::from_bits(0x3600_0000); // sum = 2^-18 -> 32 * 2^-18 = 2^-13
        d_vals[2 * inter + 2] = 1.0;
        d_vals[2 * inter + 66] = -f32::from_bits(0x3980_0000); // -2^-12
        d_bias_f32[2] = f32::from_bits(0x4B81_7FFF);

        // Populate Expert 1 and remaining rows with exact dyadic BF16 weights and non-zero biases.
        for r in 3..inter {
            g_vals[(inter + r) * hid + (r % 8)] = 8.0;
            g_bias_f32[inter + r] = 16.0;
            u_vals[(inter + r) * hid + (r % 8)] = if (r & 1) == 0 { 0.25 } else { -0.5 };
            u_bias_f32[inter + r] = if (r & 2) == 0 { 0.125 } else { -0.25 };
        }
        for r in 3..hid {
            d_vals[(hid + r) * inter + (r % 8)] = if (r & 1) == 0 { 0.5 } else { -0.25 };
            d_bias_f32[r] = ((r as i32 - 32) as f32) * 0.0625;
            d_bias_f32[hid + r] = ((16 - r as i32) as f32) * 0.125;
        }

        let encode_bf16_mc = |vals: &[f32], rows: usize, cols: usize, use_h64: bool| {
            let raw = encode_f32_to_bytes(vals, LSI4_DTYPE_BF16);
            let mut enc = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    role: TensorRole::LinearWeight2D,
                    native_dtype: DtypeCode::BF16,
                    accuracy_mode: AccuracyMode::StrictBitwise,
                    bitwise_strict: true,
                    transform_kind: if use_h64 {
                        Some(TransformKind::Wht64Dyadic)
                    } else {
                        None
                    },
                    sign_seed_u64: if use_h64 { 0x5152_5354_5556_5758 } else { 0 },
                    m_rows: (e * rows) as u32,
                    k_cols: cols as u32,
                    num_experts: 1,
                    ..Default::default()
                },
                &raw,
            )
            .unwrap();
            assert!(
                !enc.passthrough_preferred,
                "witness BF16 MoE weights must compress into integer Matrix-Core tiles"
            );
            enc.desc.m_rows = rows as u32;
            enc.desc.num_experts = e as u32;
            enc
        };

        let enc_g = encode_bf16_mc(&g_vals, inter, hid, false);
        let enc_u = encode_bf16_mc(&u_vals, inter, hid, false);
        let enc_d_fused = encode_bf16_mc(&d_vals, hid, inter, false);
        let g_bias_bytes = bytemuck::cast_slice::<f32, u8>(&g_bias_f32).to_vec();
        let u_bias_bytes = bytemuck::cast_slice::<f32, u8>(&u_bias_f32).to_vec();
        let d_bias_bytes = bytemuck::cast_slice::<f32, u8>(&d_bias_f32).to_vec();

        let mut x_vals = vec![0.0f32; n_tok * hid];
        x_vals[0] = 1.0;
        x_vals[64] = f32::from_bits(0x3900_0000); // 2^-13
        for j in 0..8 {
            x_vals[hid + j] = 0.5 + (j as f32) * 0.125;
            x_vals[hid + 64 + j] = f32::from_bits(0x3900_0000) * ((j + 1) as f32);
        }
        let x_bf16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);
        let eids: [i32; 4] = [0, 1, 1, 0];
        let ews: [f32; 4] = [1.0, 0.0, 0.75, 0.25];

        let d_x = hip.upload_bytes(&x_bf16).unwrap();
        let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids)).unwrap();
        let d_ew = hip.upload_bytes(bytemuck::cast_slice(&ews)).unwrap();
        let d_y = hip.alloc_bytes(n_tok * hid * 2).unwrap();

        for use_h64_down in [false, true] {
            let enc_d = if use_h64_down {
                encode_bf16_mc(&d_vals, hid, inter, true)
            } else {
                enc_d_fused.clone()
            };
            let g_aux = Lsi4AuxTensors {
                bias_ptr: g_bias_bytes.as_ptr() as *const c_void,
                bias_dtype: LSI4_DTYPE_F32,
                aux_mem_flags: LSI4_AUX_MEM_HOST,
                ..Default::default()
            };
            let u_aux = Lsi4AuxTensors {
                bias_ptr: u_bias_bytes.as_ptr() as *const c_void,
                bias_dtype: LSI4_DTYPE_F32,
                aux_mem_flags: LSI4_AUX_MEM_HOST,
                ..Default::default()
            };
            let d_aux = Lsi4AuxTensors {
                bias_ptr: d_bias_bytes.as_ptr() as *const c_void,
                bias_dtype: LSI4_DTYPE_F32,
                aux_mem_flags: LSI4_AUX_MEM_HOST,
                ..Default::default()
            };
            fn mk_in<'a>(
                enc: &'a lsi4::codec::BitLockV3Encoded,
                aux: &'a Lsi4AuxTensors,
            ) -> Lsi4MoeProjInput<'a> {
                Lsi4MoeProjInput {
                    desc: &enc.desc,
                    planes_ptr: enc.payload.as_ptr() as *const c_void,
                    planes_len: enc.payload.len(),
                    aux: Some(aux),
                    mem_flags: LSI4_MEM_ALL_HOST,
                }
            }
            let plan_cpu = rt_cpu
                .create_moe_experts_plan_stacked(
                    mk_in(&enc_g, &g_aux),
                    mk_in(&enc_u, &u_aux),
                    mk_in(&enc_d, &d_aux),
                )
                .unwrap();
            let plan_hip = rt_hip
                .create_moe_experts_plan_stacked(
                    mk_in(&enc_g, &g_aux),
                    mk_in(&enc_u, &u_aux),
                    mk_in(&enc_d, &d_aux),
                )
                .unwrap();

            let mut y_cpu = vec![0u8; n_tok * hid * 2];
            rt_cpu
                .exec_moe_experts_plan(
                    &plan_cpu,
                    x_bf16.as_ptr() as *const c_void,
                    eids.as_ptr() as *const c_void,
                    ews.as_ptr() as *const c_void,
                    y_cpu.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();

            rt_hip
                .exec_moe_experts_plan(
                    &plan_hip,
                    d_x.as_raw_ptr() as *const c_void,
                    d_eids.as_raw_ptr() as *const c_void,
                    d_ew.as_raw_ptr() as *const c_void,
                    d_y.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HIP_DEVICE,
                    stream,
                )
                .unwrap();
            hip.stream_synchronize(stream).unwrap();
            let mut y_hip = vec![0u8; n_tok * hid * 2];
            d_y.download(&mut y_hip).unwrap();

            assert_eq!(
                y_hip, y_cpu,
                "0-ULP BF16 single-rounding bias parity failed (use_h64_down={})",
                use_h64_down
            );
            if !use_h64_down {
                let words: &[u16] = bytemuck::cast_slice(&y_hip);
                assert_eq!(words[0], 0x4201, "up_bias halfway witness double-rounded");
                assert_eq!(words[1], 0x3F81, "gate_bias halfway witness double-rounded");
                assert_eq!(words[2], 0x4B81, "down_bias halfway witness double-rounded");
            }
        }
    }

    // (a2) FP32 StickySuperAccI128 non-zero bias on gate, up, and down + halfway single-rounding canary.
    {
        let e = 2usize;
        let inter = 128usize;
        let hid = 128usize;
        let n_tok = 2usize;
        let top_k = 1usize;

        let mut g_vals = vec![0.0f32; e * inter * hid];
        let mut u_vals = vec![0.0f32; e * inter * hid];
        let mut d_vals = vec![0.0f32; e * hid * inter];
        let mut g_bias = vec![0.0f32; e * inter];
        let mut u_bias = vec![0.0f32; e * inter];
        let mut d_bias = vec![0.0f32; e * hid];

        g_vals[0] = 16.0;
        g_bias[0] = 16.0;
        u_vals[0] = 1.0;
        u_vals[64] = f32::from_bits(0x3980_0000); // +2^-12
        u_bias[0] = f32::from_bits(0x3380_0000); // +2^-24 -> up = 0x3F80_0001
        d_vals[0] = 0.03125; // 1/32 -> out[0] = 0x3F80_0001

        g_vals[hid] = 16.0;
        g_bias[1] = 16.0;
        u_vals[hid] = 0.03125; // SwiGLU[1] = 1.0
        g_vals[65 * hid] = 16.0;
        g_bias[65] = 16.0;
        u_vals[65 * hid] = f32::from_bits(0x3680_0000); // 2^-18 -> SwiGLU[65] = 2^-13
        d_vals[inter + 1] = 1.0;
        d_vals[inter + 65] = f32::from_bits(0x3980_0000); // +2^-12
        d_bias[1] = f32::from_bits(0x3380_0000); // +2^-24

        for r in 0..8 {
            g_vals[(inter + r) * hid + r] = 20.0;
            g_bias[inter + r] = 4.0;
            u_vals[(inter + r) * hid + r] = 0.5 + (r as f32) * 0.0625;
            u_bias[inter + r] = -0.125 * (r as f32);
            d_vals[(hid + r) * inter + r] = 0.25;
            d_bias[hid + r] = 0.03125 * ((r + 1) as f32);
        }

        let encode_fp32_mc = |vals: &[f32], rows: usize, cols: usize| {
            let raw = bytemuck::cast_slice::<f32, u8>(vals).to_vec();
            let mut enc = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    role: TensorRole::LinearWeight2D,
                    native_dtype: DtypeCode::F32,
                    activation_dtype: LSI4_DTYPE_F32,
                    accuracy_mode: AccuracyMode::StrictBitwise,
                    bitwise_strict: true,
                    m_rows: (e * rows) as u32,
                    k_cols: cols as u32,
                    num_experts: 1,
                    ..Default::default()
                },
                &raw,
            )
            .unwrap();
            assert!(
                !enc.passthrough_preferred,
                "witness FP32 MoE weights must compress into subfmt 15/17"
            );
            enc.desc.m_rows = rows as u32;
            enc.desc.num_experts = e as u32;
            enc
        };

        let enc_g = encode_fp32_mc(&g_vals, inter, hid);
        let enc_u = encode_fp32_mc(&u_vals, inter, hid);
        let enc_d = encode_fp32_mc(&d_vals, hid, inter);
        let gb_b = bytemuck::cast_slice::<f32, u8>(&g_bias).to_vec();
        let ub_b = bytemuck::cast_slice::<f32, u8>(&u_bias).to_vec();
        let db_b = bytemuck::cast_slice::<f32, u8>(&d_bias).to_vec();

        let g_aux = Lsi4AuxTensors {
            bias_ptr: gb_b.as_ptr() as *const c_void,
            bias_dtype: LSI4_DTYPE_F32,
            aux_mem_flags: LSI4_AUX_MEM_HOST,
            ..Default::default()
        };
        let u_aux = Lsi4AuxTensors {
            bias_ptr: ub_b.as_ptr() as *const c_void,
            bias_dtype: LSI4_DTYPE_F32,
            aux_mem_flags: LSI4_AUX_MEM_HOST,
            ..Default::default()
        };
        let d_aux = Lsi4AuxTensors {
            bias_ptr: db_b.as_ptr() as *const c_void,
            bias_dtype: LSI4_DTYPE_F32,
            aux_mem_flags: LSI4_AUX_MEM_HOST,
            ..Default::default()
        };
        fn mk_in<'a>(
            enc: &'a lsi4::codec::BitLockV3Encoded,
            aux: &'a Lsi4AuxTensors,
        ) -> Lsi4MoeProjInput<'a> {
            Lsi4MoeProjInput {
                desc: &enc.desc,
                planes_ptr: enc.payload.as_ptr() as *const c_void,
                planes_len: enc.payload.len(),
                aux: Some(aux),
                mem_flags: LSI4_MEM_ALL_HOST,
            }
        }

        let mut x_vals = vec![0.0f32; n_tok * hid];
        x_vals[0] = 1.0;
        x_vals[64] = f32::from_bits(0x3900_0000); // 2^-13
        for j in 0..8 {
            x_vals[hid + j] = 1.0 + (j as f32) * 0.25;
        }
        let x_bytes = bytemuck::cast_slice::<f32, u8>(&x_vals).to_vec();
        let eids: [i32; 2] = [0, 1];
        let ews: [f32; 2] = [1.0, 1.0];

        let plan_cpu = rt_cpu
            .create_moe_experts_plan_stacked(
                mk_in(&enc_g, &g_aux),
                mk_in(&enc_u, &u_aux),
                mk_in(&enc_d, &d_aux),
            )
            .unwrap();
        let plan_hip = rt_hip
            .create_moe_experts_plan_stacked(
                mk_in(&enc_g, &g_aux),
                mk_in(&enc_u, &u_aux),
                mk_in(&enc_d, &d_aux),
            )
            .unwrap();

        let mut y_cpu = vec![0u8; n_tok * hid * 4];
        rt_cpu
            .exec_moe_experts_plan(
                &plan_cpu,
                x_bytes.as_ptr() as *const c_void,
                eids.as_ptr() as *const c_void,
                ews.as_ptr() as *const c_void,
                y_cpu.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();

        let d_x = hip.upload_bytes(&x_bytes).unwrap();
        let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids)).unwrap();
        let d_ew = hip.upload_bytes(bytemuck::cast_slice(&ews)).unwrap();
        let d_y = hip.alloc_bytes(n_tok * hid * 4).unwrap();
        rt_hip
            .exec_moe_experts_plan(
                &plan_hip,
                d_x.as_raw_ptr() as *const c_void,
                d_eids.as_raw_ptr() as *const c_void,
                d_ew.as_raw_ptr() as *const c_void,
                d_y.as_raw_ptr(),
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                n_tok as u32,
                top_k as u32,
                LSI4_MEM_ALL_HIP_DEVICE,
                stream,
            )
            .unwrap();
        hip.stream_synchronize(stream).unwrap();
        let mut y_hip = vec![0u8; n_tok * hid * 4];
        d_y.download(&mut y_hip).unwrap();

        assert_eq!(y_hip, y_cpu, "0-ULP FP32 StickySuperAccI128 single-rounding bias parity failed");
        let y_u32: &[u32] = bytemuck::cast_slice(&y_hip);
        assert_eq!(y_u32[0], 0x3F80_0001, "FP32 up_bias halfway witness double-rounded");
        assert_eq!(y_u32[1], 0x3F80_0001, "FP32 down_bias halfway witness double-rounded");
    }

    // (b) Non-unit `down_input_scale_inv` (`0.75` and `1.375`) across both fused Launch 2 and
    // sticky Launch 2b (`H_64` `down_proj`), verified at strict `0`-ULP bit-identity (`y_hip == y_cpu`).
    {
        let e = 2usize;
        let inter = 64usize;
        let hid = 64usize;
        let n_tok = 3usize;
        let top_k = 2usize;

        let mut g_vals = vec![0.0f32; e * inter * hid];
        let mut u_vals = vec![0.0f32; e * inter * hid];
        let mut d_vals = vec![0.0f32; e * hid * inter];
        for eid in 0..e {
            for r in 0..inter {
                g_vals[(eid * inter + r) * hid + (r % 4)] = 32.0;
                let sgn = if ((eid + r) & 1) == 0 { 1.0 } else { -1.0 };
                u_vals[(eid * inter + r) * hid + ((r + 1) % 4)] = sgn * (0.03125 + ((r % 4) as f32) * 0.015625);
            }
            for r in 0..hid {
                for c in 0..4 {
                    let sgn = if ((eid + r + c) & 1) == 0 { 1.0 } else { -1.0 };
                    d_vals[(eid * hid + r) * inter + ((r * 3 + c) % inter)] = sgn * (0.25 + (c as f32) * 0.125);
                }
            }
        }

        let enc_bf16 = |vals: &[f32], rows: usize, cols: usize, use_h64: bool| {
            let raw = encode_f32_to_bytes(vals, LSI4_DTYPE_BF16);
            let mut enc = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    role: TensorRole::LinearWeight2D,
                    native_dtype: DtypeCode::BF16,
                    accuracy_mode: AccuracyMode::StrictBitwise,
                    bitwise_strict: true,
                    transform_kind: if use_h64 {
                        Some(TransformKind::Wht64Dyadic)
                    } else {
                        None
                    },
                    sign_seed_u64: if use_h64 { 0xCAFE_BABE_1234_5678 } else { 0 },
                    m_rows: (e * rows) as u32,
                    k_cols: cols as u32,
                    num_experts: 1,
                    ..Default::default()
                },
                &raw,
            )
            .unwrap();
            assert!(!enc.passthrough_preferred);
            enc.desc.m_rows = rows as u32;
            enc.desc.num_experts = e as u32;
            enc
        };

        let enc_g = enc_bf16(&g_vals, inter, hid, false);
        let enc_u = enc_bf16(&u_vals, inter, hid, false);
        let mut x_vals = vec![0.0f32; n_tok * hid];
        for t in 0..n_tok {
            for j in 0..4 {
                x_vals[t * hid + j] = 1.0 + ((t + j) as f32) * 0.25;
            }
        }
        let x_bf16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);
        let eids: [i32; 6] = [1, 0, 0, 1, 1, 0];
        let ews: [f32; 6] = [0.75, 0.25, 0.5, 0.5, 0.625, 0.375];

        let d_x = hip.upload_bytes(&x_bf16).unwrap();
        let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids)).unwrap();
        let d_ew = hip.upload_bytes(bytemuck::cast_slice(&ews)).unwrap();
        let d_y = hip.alloc_bytes(n_tok * hid * 2).unwrap();

        for use_h64_down in [false, true] {
            let enc_d = enc_bf16(&d_vals, hid, inter, use_h64_down);
            fn mk_in<'a>(enc: &'a lsi4::codec::BitLockV3Encoded) -> Lsi4MoeProjInput<'a> {
                Lsi4MoeProjInput {
                    desc: &enc.desc,
                    planes_ptr: enc.payload.as_ptr() as *const c_void,
                    planes_len: enc.payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                }
            }
            let mut plan_hip_unit = rt_hip
                .create_moe_experts_plan_stacked(mk_in(&enc_g), mk_in(&enc_u), mk_in(&enc_d))
                .unwrap();
            plan_hip_unit.set_down_input_scale_inv(1.0);
            rt_hip
                .exec_moe_experts_plan(
                    &plan_hip_unit,
                    d_x.as_raw_ptr() as *const c_void,
                    d_eids.as_raw_ptr() as *const c_void,
                    d_ew.as_raw_ptr() as *const c_void,
                    d_y.as_raw_ptr(),
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HIP_DEVICE,
                    stream,
                )
                .unwrap();
            hip.stream_synchronize(stream).unwrap();
            let mut y_unit = vec![0u8; n_tok * hid * 2];
            d_y.download(&mut y_unit).unwrap();

            for scale_inv in [0.75f32, 1.375f32] {
                let mut plan_cpu = rt_cpu
                    .create_moe_experts_plan_stacked(mk_in(&enc_g), mk_in(&enc_u), mk_in(&enc_d))
                    .unwrap();
                let mut plan_hip = rt_hip
                    .create_moe_experts_plan_stacked(mk_in(&enc_g), mk_in(&enc_u), mk_in(&enc_d))
                    .unwrap();
                plan_cpu.set_down_input_scale_inv(scale_inv);
                plan_hip.set_down_input_scale_inv(scale_inv);

                let mut y_cpu = vec![0u8; n_tok * hid * 2];
                rt_cpu
                    .exec_moe_experts_plan(
                        &plan_cpu,
                        x_bf16.as_ptr() as *const c_void,
                        eids.as_ptr() as *const c_void,
                        ews.as_ptr() as *const c_void,
                        y_cpu.as_mut_ptr() as *mut c_void,
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        n_tok as u32,
                        top_k as u32,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut(),
                    )
                    .unwrap();

                rt_hip
                    .exec_moe_experts_plan(
                        &plan_hip,
                        d_x.as_raw_ptr() as *const c_void,
                        d_eids.as_raw_ptr() as *const c_void,
                        d_ew.as_raw_ptr() as *const c_void,
                        d_y.as_raw_ptr(),
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        n_tok as u32,
                        top_k as u32,
                        LSI4_MEM_ALL_HIP_DEVICE,
                        stream,
                    )
                    .unwrap();
                hip.stream_synchronize(stream).unwrap();
                let mut y_hip = vec![0u8; n_tok * hid * 2];
                d_y.download(&mut y_hip).unwrap();

                assert_ne!(
                    y_hip, y_unit,
                    "non-unit down_input_scale_inv={} must scale intermediate activations",
                    scale_inv
                );
                assert_eq!(
                    y_hip, y_cpu,
                    "0-ULP non-unit down_input_scale_inv={} parity failed (use_h64_down={})",
                    scale_inv, use_h64_down
                );
            }
        }
    }

    // (c) IEEE-754 `FP16` subnormals (`[2^-24, 2^-14)` including exact ties-to-even `0.5 * 2^-24`,
    // `1.5 * 2^-24`, `2.5 * 2^-24`, `-3.5 * 2^-24`, and `1023.5 * 2^-24 -> 2^-14`) across both
    // fused Launch 2 and sticky Launch 2b (`H_64` `down_proj`).
    {
        let inter = 64usize;
        let hid = 64usize;
        let n_tok = 1usize;
        let top_k = 1usize;
        let f16_sub_ulp = 2.0f32.powi(-24);

        let target_swiglu_prods: [(usize, f32, u16); 7] = [
            (0, 0.5 * f16_sub_ulp, 0x0000),
            (1, 1.5 * f16_sub_ulp, 0x0002),
            (2, 2.5 * f16_sub_ulp, 0x0002),
            (3, -3.5 * f16_sub_ulp, 0x8004),
            (4, 1023.5 * f16_sub_ulp, 0x0400),
            (5, 37.25 * f16_sub_ulp, 0x0025),
            (6, -513.75 * f16_sub_ulp, 0x8202),
        ];

        let mut g_vals = vec![0.0f32; inter * hid];
        let mut u_vals = vec![0.0f32; inter * hid];
        let mut d_vals = vec![0.0f32; hid * inter];
        let mut u_bias = vec![0.0f32; inter];
        for r in 0..inter {
            g_vals[r * hid] = 32.0;
            u_vals[r * hid + 1] = 0.000_244_140_62;
            d_vals[r * inter + r] = 1.0;
        }
        for &(col, prod, _exp_bits) in &target_swiglu_prods {
            u_bias[col] = prod / 32.0;
        }
        for (col, slot) in u_bias.iter_mut().enumerate().skip(7) {
            *slot = (((col as i32) - 32) as f32) * f16_sub_ulp / 32.0;
        }

        let enc_f16 = |vals: &[f32], rows: usize, cols: usize, use_h64: bool| {
            let raw = encode_f32_to_bytes(vals, LSI4_DTYPE_F16);
            let enc = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    role: TensorRole::LinearWeight2D,
                    native_dtype: DtypeCode::F16,
                    activation_dtype: LSI4_DTYPE_F16,
                    accuracy_mode: AccuracyMode::StrictBitwise,
                    bitwise_strict: true,
                    transform_kind: if use_h64 {
                        Some(TransformKind::Wht64Dyadic)
                    } else {
                        None
                    },
                    sign_seed_u64: if use_h64 { 0x1122_3344_5566_7788 } else { 0 },
                    m_rows: rows as u32,
                    k_cols: cols as u32,
                    num_experts: 1,
                    ..Default::default()
                },
                &raw,
            )
            .unwrap();
            assert!(!enc.passthrough_preferred, "FP16 subnormal witness weights must use Matrix Cores");
            enc
        };

        let enc_g = enc_f16(&g_vals, inter, hid, false);
        let enc_u = enc_f16(&u_vals, inter, hid, false);
        let ub_bytes = bytemuck::cast_slice::<f32, u8>(&u_bias).to_vec();
        let u_aux = Lsi4AuxTensors {
            bias_ptr: ub_bytes.as_ptr() as *const c_void,
            bias_dtype: LSI4_DTYPE_F32,
            aux_mem_flags: LSI4_AUX_MEM_HOST,
            ..Default::default()
        };

        let mut x_vals = vec![0.0f32; hid];
        x_vals[0] = 1.0;
        let x_f16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_F16);
        let eids: [i32; 1] = [0];
        let ews: [f32; 1] = [1.0];

        let d_x = hip.upload_bytes(&x_f16).unwrap();
        let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids)).unwrap();
        let d_ew = hip.upload_bytes(bytemuck::cast_slice(&ews)).unwrap();
        let d_y = hip.alloc_bytes(hid * 2).unwrap();

        for use_sticky_slicer in [false, true] {
            let enc_d = enc_f16(&d_vals, hid, inter, use_sticky_slicer);
            let triplet = [Lsi4MoeExpertTriplet {
                gate: Lsi4MoeProjInput {
                    desc: &enc_g.desc,
                    planes_ptr: enc_g.payload.as_ptr() as *const c_void,
                    planes_len: enc_g.payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
                up: Lsi4MoeProjInput {
                    desc: &enc_u.desc,
                    planes_ptr: enc_u.payload.as_ptr() as *const c_void,
                    planes_len: enc_u.payload.len(),
                    aux: Some(&u_aux),
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
                down: Lsi4MoeProjInput {
                    desc: &enc_d.desc,
                    planes_ptr: enc_d.payload.as_ptr() as *const c_void,
                    planes_len: enc_d.payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
            }];

            let plan_cpu = rt_cpu.create_moe_experts_plan_per_expert(&triplet).unwrap();
            let plan_hip = rt_hip.create_moe_experts_plan_per_expert(&triplet).unwrap();

            let mut y_cpu = vec![0u8; hid * 2];
            rt_cpu
                .exec_moe_experts_plan(
                    &plan_cpu,
                    x_f16.as_ptr() as *const c_void,
                    eids.as_ptr() as *const c_void,
                    ews.as_ptr() as *const c_void,
                    y_cpu.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F16,
                    LSI4_DTYPE_F16,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();

            rt_hip
                .exec_moe_experts_plan(
                    &plan_hip,
                    d_x.as_raw_ptr() as *const c_void,
                    d_eids.as_raw_ptr() as *const c_void,
                    d_ew.as_raw_ptr() as *const c_void,
                    d_y.as_raw_ptr(),
                    LSI4_DTYPE_F16,
                    LSI4_DTYPE_F16,
                    n_tok as u32,
                    top_k as u32,
                    LSI4_MEM_ALL_HIP_DEVICE,
                    stream,
                )
                .unwrap();
            hip.stream_synchronize(stream).unwrap();
            let mut y_hip = vec![0u8; hid * 2];
            d_y.download(&mut y_hip).unwrap();

            assert_eq!(
                y_hip, y_cpu,
                "0-ULP FP16 subnormal MoE parity failed (use_sticky_slicer={})",
                use_sticky_slicer
            );
            let f16_words: &[u16] = bytemuck::cast_slice(&y_hip);
            for &(col, _prod, exp_f16_bits) in &target_swiglu_prods {
                assert_eq!(
                    f16_words[col], exp_f16_bits,
                    "FP16 subnormal RNE witness col {} mismatch (got=0x{:04X}, expected=0x{:04X}, sticky={})",
                    col, f16_words[col], exp_f16_bits, use_sticky_slicer
                );
            }
        }
    }

    hip.stream_destroy(stream).unwrap();
}

/// Live GPU + CPU Mixture-of-Experts (`MoE`) parity and zero-sync verification for wide `> 24`-octave
/// `BF16` weights (`2^-2` alongside `2^-28`) stored losslessly via `Lsi4DyadicOutlierStrip32`
/// (`LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS` -> `LSI4_MC_STATIC_HAS_NAT_CSR` on `gate`, `up`, and `down`)
/// across `create_moe_experts_plan_per_expert` (`2D` per-expert `OLMoE`/`Qwen3-30B-A3B` layout),
/// `create_moe_experts_plan_stacked` (`3D` stacked layout), and `create_moe_grouped_plan`.
///
/// Used by: `cargo test --test runtime_kernel_parity`.
/// Calls: `encode_bitlock_v3`, `parse_gpu_exec_meta_from_payload`,
/// `Lsi4Runtime::{create_moe_experts_plan_per_expert, create_moe_experts_plan_stacked, create_moe_grouped_plan}`,
/// `Lsi4Runtime::{exec_moe_experts_plan, exec_moe_grouped_plan}`, `cpu_vnni_moe_experts_swiglu_exec`,
/// and `cpu_vnni_moe_grouped_linear_exec`.
#[test]
fn test_moe_inline_nat_csr_dyadic_outliers_gpu_zero_sync_and_cpu_parity() {
    use lsi4::backends::cpu::{cpu_vnni_moe_experts_swiglu_exec, cpu_vnni_moe_grouped_linear_exec};
    use lsi4::codec::descriptor_types::{
        LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS, LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS,
    };
    use lsi4::codec::gpu_execution_metadata::parse_gpu_exec_meta_from_payload;
    use lsi4::common::gpu_abi_layout::LSI4_MEM_ALL_HIP_DEVICE;
    use lsi4::runtime::{Lsi4MoeExpertTriplet, Lsi4MoeProjInput};

    let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_is_idle() {
        return;
    }
    let Ok(rt_hip) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_HIP,
        ..Default::default()
    })) else {
        return;
    };
    if rt_hip.active_backend != LSI4_BACKEND_HIP {
        return;
    }
    let hip = rt_hip.hip.as_ref().unwrap();
    if !hip.has_grouped_moe_kernels() {
        return;
    }
    let rt_cpu = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    }))
    .unwrap();
    let stream = hip.stream_create_nonblocking().unwrap();

    let e = 4usize;
    let inter = 128usize;
    let hid = 128usize;
    let n_tok = 5usize;
    let top_k = 3usize; // non-power-of-two top_k exercising shift-subtract tok = r_slot / top_k

    let build_wide_vals = |rows: usize, cols: usize, seed: usize, zero_rows_from: usize| -> Vec<f32> {
        let mut vals = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                if c >= 65 {
                    // Anchor `blk64 = 1` (`cols 64..127`) at `2^-2 = 0.25` (where `x`/`swiglu` is `0.0`)
                    // so `col 64`'s `2^-28` weight (`26` octaves below `0.25`) is guaranteed `NAT_CSR`.
                    vals[r * cols + c] = 0.25;
                } else if c == 64 {
                    if r < zero_rows_from {
                        vals[r * cols + 64] = if (r + seed) % 2 == 0 {
                            f32::from_bits(0x3180_0000) // +2^-28 (`NAT_CSR` dyadic outlier)
                        } else {
                            f32::from_bits(0xB1C0_0000) // -1.5 * 2^-28 (`NAT_CSR` dyadic outlier)
                        };
                    }
                } else if c >= 16 {
                    vals[r * cols + c] = 0.25;
                } else if r < zero_rows_from {
                    let mag = (1 + ((r * 5 + c * 3 + seed) % 4)) as f32 * 0.125;
                    let sgn = if ((r + c + seed) & 1) == 0 { 1.0 } else { -1.0 };
                    vals[r * cols + c] = sgn * mag;
                }
            }
        }
        vals
    };

    let encode_wide_bf16 = |vals: &[f32], rows: usize, cols: usize, role: TensorRole| {
        let raw = encode_f32_to_bytes(vals, LSI4_DTYPE_BF16);
        let enc = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                role,
                native_dtype: DtypeCode::BF16,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                m_rows: rows as u32,
                k_cols: cols as u32,
                num_experts: 1,
                ..Default::default()
            },
            &raw,
        )
        .expect("encode_bitlock_v3 wide BF16");
        assert!(
            !enc.passthrough_preferred,
            "wide >24-octave BF16 MoE weights must quantize into subfmt 21 + Lsi4DyadicOutlierStrip32"
        );
        let (_, meta, _) = parse_gpu_exec_meta_from_payload(&enc.payload)
            .unwrap()
            .expect("PLANE_ID_GPU_EXEC_META must be present");
        assert_ne!(
            meta.meta_flags_u32
                & (LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS | LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS),
            0,
            "encoded MoE payload must carry dyadic strips or flat outliers"
        );
        enc
    };

    // Construct `x_vals` so:
    // - `col 0` = `128.0` (`gate >= 24.0` when `g_vals[:, 0] = 0.25`, making `silu(g) == g` exact on GPU & CPU),
    // - `cols 1..15` = integer `[-2.0, +2.0]` (so per-expert `down_proj` exact sum fits in `<= 23` `FP32` fraction
    //   bits, eliminating CPU's per-expert `FP32` intermediate rounding before `top_k = 3` `StickySuperAccI128` combine),
    // - `cols 16..63` = `0.0`,
    // - `col 64` = `2^28 * (1 + 0.25 * (t % 4))` (exact in `BF16` & `FP32`, turning `col 64` `2^-28` `NAT_CSR`
    //   outliers into `O(1.0)` output terms!), `cols 65..127` = `0.0`.
    let mut x_vals = vec![0.0f32; n_tok * hid];
    for t in 0..n_tok {
        x_vals[t * hid] = 96.0 + (t as f32) * 8.0;
        for c in 1..4 {
            let v = ((t * 7 + c * 3) % 5) as f32 - 2.0;
            x_vals[t * hid + c] = if v == 0.0 { 1.0 } else { v };
        }
        x_vals[t * hid + 64] = 2.0f32.powi(28) * (1.0 + ((t % 4) as f32) * 0.25);
    }
    let x_bf16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_BF16);
    let x_f32_bytes = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_F32);
    let eids: [i32; 15] = [3, 0, 2, 1, 3, 0, 2, 1, 3, 0, 2, 1, 3, 1, 2];
    let ews: [f32; 15] = [
        0.5, 0.25, 0.25, 0.0, 0.75, 0.25, 0.375, 0.625, 0.0, 0.5, 0.25, 0.25, 0.5, 0.25, 0.25,
    ];

    let d_x_bf16 = hip.upload_bytes(&x_bf16).unwrap();
    let d_x_f32 = hip.upload_bytes(&x_f32_bytes).unwrap();
    let d_eids = hip.upload_bytes(bytemuck::cast_slice(&eids)).unwrap();
    let d_ew = hip.upload_bytes(bytemuck::cast_slice(&ews)).unwrap();
    let d_y_bf16 = hip.alloc_bytes(n_tok * hid * 2).unwrap();
    let d_y_f32 = hip.alloc_bytes(n_tok * hid * 4).unwrap();

    let build_gate_vals = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        let mut v = build_wide_vals(rows, cols, seed, 65);
        for r in 0..65.min(rows) {
            v[r * cols] = 0.25; // `0.25 * 128.0 >= 32.0` -> `silu(g) == g`
        }
        v
    };
    let build_up_vals = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        let mut v = build_wide_vals(rows, cols, seed, 64);
        if rows > 64 {
            // Row 64 produces `up[64] = 1_048_576.0 * x[0] ~ 2^27` so `swiglu[64] ~ 2^31`,
            // while rows `65..127` produce `0.0`, isolating `swiglu[64]` inside `blk64 = 1`
            // to amplify `down`'s `col 64` `2^-28` `NAT_CSR` outliers to `O(8.0)` (`>= 2^-11` quantum)!
            for c in 0..16 {
                v[64 * cols + c] = 0.0;
            }
            v[64 * cols] = 1_048_576.0;
            v[64 * cols + 64] = 0.0;
        }
        v
    };

    // 1. 2D Per-Expert `create_moe_experts_plan_per_expert` (`OLMoE-1B-7B` & `Qwen3-30B-A3B` layout):
    let mut g_encs = Vec::with_capacity(e);
    let mut u_encs = Vec::with_capacity(e);
    let mut d_encs = Vec::with_capacity(e);
    for eid in 0..e {
        g_encs.push(encode_wide_bf16(
            &build_gate_vals(inter, hid, 10 + eid),
            inter,
            hid,
            TensorRole::LinearWeight2D,
        ));
        u_encs.push(encode_wide_bf16(
            &build_up_vals(inter, hid, 30 + eid),
            inter,
            hid,
            TensorRole::LinearWeight2D,
        ));
        d_encs.push(encode_wide_bf16(
            &build_wide_vals(hid, inter, 50 + eid, hid),
            hid,
            inter,
            TensorRole::LinearWeight2D,
        ));
    }
    let triplets: Vec<Lsi4MoeExpertTriplet<'_>> = (0..e)
        .map(|eid| Lsi4MoeExpertTriplet {
            gate: Lsi4MoeProjInput {
                desc: &g_encs[eid].desc,
                planes_ptr: g_encs[eid].payload.as_ptr() as *const c_void,
                planes_len: g_encs[eid].payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            up: Lsi4MoeProjInput {
                desc: &u_encs[eid].desc,
                planes_ptr: u_encs[eid].payload.as_ptr() as *const c_void,
                planes_len: u_encs[eid].payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            down: Lsi4MoeProjInput {
                desc: &d_encs[eid].desc,
                planes_ptr: d_encs[eid].payload.as_ptr() as *const c_void,
                planes_len: d_encs[eid].payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
        })
        .collect();

    let mut plan_pe_hip = rt_hip.create_moe_experts_plan_per_expert(&triplets).unwrap();
    let mut plan_pe_cpu = rt_cpu.create_moe_experts_plan_per_expert(&triplets).unwrap();
    assert!(
        !plan_pe_hip.device_expert_table_ptr().is_null(),
        "per-expert MoE plan with NAT_CSR must bind onto GPU (d_expert_table.is_some()), never CPU fallback"
    );

    // Warmup + steady-state zero-sync / zero-unpack / zero-hipblaslt check on device pointers:
    rt_hip
        .exec_moe_experts_plan(
            &plan_pe_hip,
            d_x_bf16.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ew.as_raw_ptr() as *const c_void,
            d_y_bf16.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .unwrap();
    hip.stream_synchronize(stream).unwrap();
    hip.reset_telemetry();

    rt_hip
        .exec_moe_experts_plan(
            &plan_pe_hip,
            d_x_bf16.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ew.as_raw_ptr() as *const c_void,
            d_y_bf16.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .unwrap();
    let tel_pe = rt_hip.get_telemetry();
    assert_eq!(tel_pe.stream_sync_calls, 0, "per-expert NAT_CSR MoE must incur 0 stream_sync_calls");
    assert_eq!(hip.hip_malloc_calls(), 0, "per-expert NAT_CSR MoE must incur 0 steady-state hipMalloc");
    assert_eq!(tel_pe.scratch_unpack_launches, 0, "per-expert NAT_CSR MoE must incur 0 scratch_unpack_launches");
    assert_eq!(tel_pe.hipblaslt_float_launches, 0, "per-expert NAT_CSR MoE must incur 0 hipblaslt_float_launches");
    hip.stream_synchronize(stream).unwrap();

    let mut y_pe_hip = vec![0u8; n_tok * hid * 2];
    d_y_bf16.download(&mut y_pe_hip).unwrap();
    let mut y_pe_cpu = vec![0u8; n_tok * hid * 2];
    rt_cpu
        .exec_moe_experts_plan(
            &plan_pe_cpu,
            x_bf16.as_ptr() as *const c_void,
            eids.as_ptr() as *const c_void,
            ews.as_ptr() as *const c_void,
            y_pe_cpu.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    assert_eq!(y_pe_hip, y_pe_cpu, "0-ULP per-expert BF16 NAT_CSR MoE GPU != CPU VNNI");

    // Also verify `FP32` (`gu_u128=true, down_u128=true, act_elem_stride=8`) + non-unit `down_input_scale_inv = 0.75`:
    plan_pe_hip.set_down_input_scale_inv(0.75);
    plan_pe_cpu.set_down_input_scale_inv(0.75);
    rt_hip
        .exec_moe_experts_plan(
            &plan_pe_hip,
            d_x_f32.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ew.as_raw_ptr() as *const c_void,
            d_y_f32.as_raw_ptr(),
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .unwrap();
    hip.stream_synchronize(stream).unwrap();
    let mut y_pe_f32_hip = vec![0u8; n_tok * hid * 4];
    d_y_f32.download(&mut y_pe_f32_hip).unwrap();
    let mut y_pe_f32_cpu = vec![0u8; n_tok * hid * 4];
    rt_cpu
        .exec_moe_experts_plan(
            &plan_pe_cpu,
            x_f32_bytes.as_ptr() as *const c_void,
            eids.as_ptr() as *const c_void,
            ews.as_ptr() as *const c_void,
            y_pe_f32_cpu.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    assert_eq!(
        y_pe_f32_hip, y_pe_f32_cpu,
        "0-ULP per-expert FP32 u128 + down_input_scale_inv=0.75 NAT_CSR MoE GPU != CPU"
    );

    // Control check: zeroing `x[:, 64]` (where `gate`/`up` `2^-28` `NAT_CSR` outliers live) must
    // materially alter the GPU output, proving `NAT_CSR` dyadic strips actively contribute:
    let mut x_no_out = x_vals.clone();
    for t in 0..n_tok {
        x_no_out[t * hid + 64] = 0.0;
    }
    let d_x_no_out = hip
        .upload_bytes(&encode_f32_to_bytes(&x_no_out, LSI4_DTYPE_F32))
        .unwrap();
    let d_y_no_out = hip.alloc_bytes(n_tok * hid * 4).unwrap();
    rt_hip
        .exec_moe_experts_plan(
            &plan_pe_hip,
            d_x_no_out.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ew.as_raw_ptr() as *const c_void,
            d_y_no_out.as_raw_ptr(),
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .unwrap();
    hip.stream_synchronize(stream).unwrap();
    let mut y_no_out_hip = vec![0u8; n_tok * hid * 4];
    d_y_no_out.download(&mut y_no_out_hip).unwrap();
    assert_ne!(
        y_pe_f32_hip, y_no_out_hip,
        "NAT_CSR dyadic outliers on gate/up must materially contribute to MoE GPU output"
    );

    // Unconstrained dense fractional `FP32` inputs (`gate < 18`, smooth `O(1)` `SwiGLU` + `down_input_scale_inv = 0.75`)
    // on realistic `O(0.25) + 2^-28` `NAT_CSR` per-expert weights:
    let mut g_real = Vec::with_capacity(e);
    let mut u_real = Vec::with_capacity(e);
    let mut d_real = Vec::with_capacity(e);
    for eid in 0..e {
        g_real.push(encode_wide_bf16(
            &build_wide_vals(inter, hid, 110 + eid, inter),
            inter,
            hid,
            TensorRole::LinearWeight2D,
        ));
        u_real.push(encode_wide_bf16(
            &build_wide_vals(inter, hid, 130 + eid, inter),
            inter,
            hid,
            TensorRole::LinearWeight2D,
        ));
        d_real.push(encode_wide_bf16(
            &build_wide_vals(hid, inter, 150 + eid, hid),
            hid,
            inter,
            TensorRole::LinearWeight2D,
        ));
    }
    let real_triplets: Vec<Lsi4MoeExpertTriplet<'_>> = (0..e)
        .map(|eid| Lsi4MoeExpertTriplet {
            gate: Lsi4MoeProjInput {
                desc: &g_real[eid].desc,
                planes_ptr: g_real[eid].payload.as_ptr() as *const c_void,
                planes_len: g_real[eid].payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            up: Lsi4MoeProjInput {
                desc: &u_real[eid].desc,
                planes_ptr: u_real[eid].payload.as_ptr() as *const c_void,
                planes_len: u_real[eid].payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            down: Lsi4MoeProjInput {
                desc: &d_real[eid].desc,
                planes_ptr: d_real[eid].payload.as_ptr() as *const c_void,
                planes_len: d_real[eid].payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
        })
        .collect();
    let mut plan_real_hip = rt_hip.create_moe_experts_plan_per_expert(&real_triplets).unwrap();
    let mut plan_real_cpu = rt_cpu.create_moe_experts_plan_per_expert(&real_triplets).unwrap();
    plan_real_hip.set_down_input_scale_inv(0.75);
    plan_real_cpu.set_down_input_scale_inv(0.75);

    let x_dense_f32: Vec<f32> = (0..(n_tok * hid))
        .map(|i| 1.25 + (((i * 11 + 3) as f32) * 0.13).sin() * 0.5)
        .collect();
    let x_dense_bytes = encode_f32_to_bytes(&x_dense_f32, LSI4_DTYPE_F32);
    let d_x_dense = hip.upload_bytes(&x_dense_bytes).unwrap();
    rt_hip
        .exec_moe_experts_plan(
            &plan_real_hip,
            d_x_dense.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ew.as_raw_ptr() as *const c_void,
            d_y_f32.as_raw_ptr(),
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .unwrap();
    hip.stream_synchronize(stream).unwrap();
    let mut y_dense_hip = vec![0u8; n_tok * hid * 4];
    d_y_f32.download(&mut y_dense_hip).unwrap();
    let mut y_dense_cpu = vec![0u8; n_tok * hid * 4];
    rt_cpu
        .exec_moe_experts_plan(
            &plan_real_cpu,
            x_dense_bytes.as_ptr() as *const c_void,
            eids.as_ptr() as *const c_void,
            ews.as_ptr() as *const c_void,
            y_dense_cpu.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .unwrap();
    let bh_dense = check_bh_new_7(
        &decode_bytes_to_f64_vec(&y_dense_hip, n_tok * hid, LSI4_DTYPE_F32),
        &decode_bytes_to_f64_vec(&y_dense_cpu, n_tok * hid, LSI4_DTYPE_F32),
        LSI4_DTYPE_F32,
        4.0,
    );
    assert!(
        bh_dense.passed,
        "dense fractional FP32 NAT_CSR MoE parity failed: {:?}",
        bh_dense
    );

    // 2. Stacked 3D `create_moe_experts_plan_stacked` + direct `cpu_vnni_moe_experts_swiglu_exec` comparison,
    //    plus `create_moe_grouped_plan` + direct `cpu_vnni_moe_grouped_linear_exec` comparison:
    let g_st_vals: Vec<f32> = (0..e)
        .flat_map(|eid| build_gate_vals(inter, hid, 71 + eid))
        .collect();
    let u_st_vals: Vec<f32> = (0..e)
        .flat_map(|eid| build_up_vals(inter, hid, 83 + eid))
        .collect();
    let d_st_vals: Vec<f32> = (0..e)
        .flat_map(|eid| build_wide_vals(hid, inter, 97 + eid, hid))
        .collect();
    let mut g_st = encode_wide_bf16(&g_st_vals, e * inter, hid, TensorRole::MoeExpert3D);
    let mut u_st = encode_wide_bf16(&u_st_vals, e * inter, hid, TensorRole::MoeExpert3D);
    let mut d_st = encode_wide_bf16(&d_st_vals, e * hid, inter, TensorRole::MoeExpert3D);
    g_st.desc.m_rows = inter as u32;
    g_st.desc.num_experts = e as u32;
    u_st.desc.m_rows = inter as u32;
    u_st.desc.num_experts = e as u32;
    d_st.desc.m_rows = hid as u32;
    d_st.desc.num_experts = e as u32;

    let plan_st_hip = rt_hip
        .create_moe_experts_plan_stacked(
            Lsi4MoeProjInput {
                desc: &g_st.desc,
                planes_ptr: g_st.payload.as_ptr() as *const c_void,
                planes_len: g_st.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            Lsi4MoeProjInput {
                desc: &u_st.desc,
                planes_ptr: u_st.payload.as_ptr() as *const c_void,
                planes_len: u_st.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            Lsi4MoeProjInput {
                desc: &d_st.desc,
                planes_ptr: d_st.payload.as_ptr() as *const c_void,
                planes_len: d_st.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            },
        )
        .unwrap();
    assert!(
        !plan_st_hip.device_expert_table_ptr().is_null(),
        "stacked MoE plan with NAT_CSR must bind onto GPU (d_expert_table.is_some())"
    );

    rt_hip
        .exec_moe_experts_plan(
            &plan_st_hip,
            d_x_bf16.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ew.as_raw_ptr() as *const c_void,
            d_y_bf16.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .unwrap();
    hip.stream_synchronize(stream).unwrap();
    hip.reset_telemetry();
    rt_hip
        .exec_moe_experts_plan(
            &plan_st_hip,
            d_x_bf16.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ew.as_raw_ptr() as *const c_void,
            d_y_bf16.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .unwrap();
    let tel_st = rt_hip.get_telemetry();
    assert_eq!(tel_st.stream_sync_calls, 0);
    assert_eq!(tel_st.scratch_unpack_launches, 0);
    assert_eq!(tel_st.hipblaslt_float_launches, 0);
    hip.stream_synchronize(stream).unwrap();

    let mut y_st_hip = vec![0u8; n_tok * hid * 2];
    d_y_bf16.download(&mut y_st_hip).unwrap();
    let mut y_st_vnni = vec![0u8; n_tok * hid * 2];
    cpu_vnni_moe_experts_swiglu_exec(
        &g_st.desc,
        &g_st.payload,
        &u_st.desc,
        &u_st.payload,
        &d_st.desc,
        &d_st.payload,
        &x_bf16,
        &eids,
        Some(&ews),
        &mut y_st_vnni,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        n_tok,
        top_k,
    )
    .unwrap();
    assert_eq!(
        y_st_hip, y_st_vnni,
        "0-ULP stacked BF16 NAT_CSR MoE GPU != cpu_vnni_moe_experts_swiglu_exec"
    );

    // 3. Single-projection `create_moe_grouped_plan` with `NAT_CSR`:
    let plan_grp_hip = rt_hip
        .create_moe_grouped_plan(
            &g_st.desc,
            g_st.payload.as_ptr() as *const c_void,
            g_st.payload.len(),
            None,
            LSI4_MEM_ALL_HOST,
        )
        .unwrap();
    assert!(
        !plan_grp_hip.device_expert_table_ptr().is_null(),
        "grouped MoE plan with NAT_CSR must bind onto GPU (d_expert_table.is_some())"
    );
    let d_y_grp = hip.alloc_bytes(n_tok * inter * 2).unwrap();
    rt_hip
        .exec_moe_grouped_plan(
            &plan_grp_hip,
            d_x_bf16.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ew.as_raw_ptr() as *const c_void,
            d_y_grp.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .unwrap();
    hip.stream_synchronize(stream).unwrap();
    hip.reset_telemetry();
    rt_hip
        .exec_moe_grouped_plan(
            &plan_grp_hip,
            d_x_bf16.as_raw_ptr() as *const c_void,
            d_eids.as_raw_ptr() as *const c_void,
            d_ew.as_raw_ptr() as *const c_void,
            d_y_grp.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            n_tok as u32,
            top_k as u32,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .unwrap();
    let tel_grp = rt_hip.get_telemetry();
    assert_eq!(tel_grp.stream_sync_calls, 0);
    assert_eq!(tel_grp.scratch_unpack_launches, 0);
    assert_eq!(tel_grp.hipblaslt_float_launches, 0);
    hip.stream_synchronize(stream).unwrap();

    let mut y_grp_hip = vec![0u8; n_tok * inter * 2];
    d_y_grp.download(&mut y_grp_hip).unwrap();
    let mut y_grp_vnni = vec![0u8; n_tok * inter * 2];
    cpu_vnni_moe_grouped_linear_exec(
        &g_st.desc,
        &g_st.payload,
        &x_bf16,
        &eids,
        Some(&ews),
        &mut y_grp_vnni,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        n_tok,
        top_k,
    )
    .unwrap();
    assert_eq!(
        y_grp_hip, y_grp_vnni,
        "0-ULP grouped BF16 NAT_CSR MoE GPU != cpu_vnni_moe_grouped_linear_exec"
    );

    hip.stream_destroy(stream).unwrap();
}
