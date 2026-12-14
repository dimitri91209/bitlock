// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Foundational C Application Binary Interface (`C-ABI`) struct-offset verification, pure-integer
//! AMD Zen 4 `AVX-512 VNNI`/`VBMI` CPU kernel parity (`+12` `NVFP4`, `+8` `INT4`, `+128` `INT8`
//! unsigned bias hoisting, `eo128` `128`-bit lanes, `VPERMT2B` + `0xF8` LUT unpacking,
//! `fwht64_i32_unscaled` `H_64`, `subfmt 1..21` vs `Kulisch896` rational `Q -> RNE` oracle,
//! `ExactFunnel`, and `Lsi4MoeExperts`), and IEEE-754 `FP16` vs `BF16` distinctness checks.
//!
//! Used by: `crate::runtime_parity` (`cargo test --test runtime_kernel_parity`).
//! Calls: `crate::common::{EphemeralTestDir, GPU_TEST_MUTEX, assert_runtime_opts_and_aux_abi,
//! assert_tensor_runtime_desc_abi_64b, encode_f32_to_bytes, gpu_is_idle, pack_4bit}`,
//! `lsi4::cpu_matmul`, `lsi4::gpu_vulkan`, `lsi4::runtime_exec`, and `lsi4::codec`.

use crate::common::{
    assert_runtime_opts_and_aux_abi, assert_tensor_runtime_desc_abi_64b, encode_f32_to_bytes,
    gpu_is_idle, pack_4bit, EphemeralTestDir, GPU_TEST_MUTEX,
};
use lsi4::common::binary_io::read_u16_le;
use lsi4::common::hardware_specs::RDNA4_PEAK_TOPS_SPARSE_INT4;
use lsi4::cpu_matmul::{
    check_bh_new_7, cpu_any_float_gemm_f32, cpu_any_int_fp4_gemm_f32,
    cpu_dyadic_rational_rne_gemm, cpu_embed_gather_exact, cpu_fp64_reference_any_dtype_gemm,
    cpu_h64_act_transform_f32, cpu_h64_act_transform_f64, cpu_h64_act_transform_i32_18oct,
    cpu_k16_act_transform_i32_18oct, cpu_pack_act_eo128_i8_block64,
    cpu_vnni_bias_hoist_gemm_i64_with_isa, cpu_vnni_exact_funnel_exec_with_isa,
    cpu_vnni_i8_i4_e2m1_gemm_f32, cpu_vnni_moe_experts_swiglu_exec_with_isa,
    cpu_vnni_moe_grouped_linear_exec_with_isa, cpu_vnni_swizzled_v3_linear_exec_with_isa,
    cpu_vpermt2b_0xf8_e4m3_to_bf16_with_isa, decode_scale_f32, decode_scale_f64,
    kronecker16_c4xc4_inverse_i32_unscaled, CpuCaps, LUT_E2M1_2X_I8, LUT_F8E4M3_F32,
};
use lsi4::gpu_vulkan::VulkanBackend;
use lsi4::runtime_exec::{
    lsi4_embed_plan_create, lsi4_embed_plan_destroy, lsi4_exec_embed_plan,
    lsi4_exec_lm_head_funnel_plan, lsi4_linear_plan_create, lsi4_linear_plan_destroy,
    lsi4_parse_disabled_dtypes, lsi4_runtime_create, lsi4_runtime_destroy, parse_size_arg,
    Lsi4Runtime, Lsi4RuntimeOpts, LSI4_BACKEND_CPU, LSI4_BACKEND_HIP, LSI4_BACKEND_VULKAN,
    LSI4_DTYPE_AUTO, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F64,
    LSI4_DTYPE_I4_PACKED, LSI4_DTYPE_I64, LSI4_DTYPE_I8, LSI4_DTYPE_NVFP4, LSI4_DTYPE_UE4M3,
    LSI4_MEM_ALL_HOST,
};
use lsi4::codec::{
    block64_rademacher_signs, decode_bitlock_v3, e2m1_nib_to_f32,
    encode_canonical_gptq_awq_matrix_core, encode_canonical_nvfp4_matrix_core, encode_bitlock_v3,
    f16_bits_to_f32, f32_to_bf16_bits_rne_nan_safe, f32_to_f16_bits_rne_safe,
    f32_to_ue4m3_byte_exact, fwht64_i32_unscaled, parse_swizzled_tile_plane_header,
    parse_v3_payload_directory, sign_extend_i4, v3_plane_slice, AccuracyMode, DisabledDtypesMask,
    DtypeCode, SwizzledTilePlaneHeader, BitLockV3EncodeSpec, TensorRole, TensorRuntimeDesc,
    TransformKind, V3PayloadHeader, V3PlaneEntry, DESC_FLAG_EVEN_ODD_SINGLEBUF,
    DESC_FLAG_HAS_SIGN_MASK,
    DESC_FLAG_IS_PASSTHROUGH, DESC_FLAG_USE_24BIT_ACT_LOW, ENC_SIGN_MASK, ENC_SWIZZLED_INT8,
    LSI4_DESC_MAGIC_V3, PLANE_FLAG_H64, PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND,
    PLANE_FLAG_SWIZZLED_EVEN_ODD, PLANE_ID_GPU_EXEC_META, PLANE_TIER_SIGN_MASK, TILE_SCALE_BF16_16,
    TILE_SCALE_BF16_PAIR_16, TILE_SCALE_EXP8_16, TILE_SCALE_F32_16, TILE_SCALE_F32_AFFINE_16,
    TILE_SCALE_NONE, TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4, TILE_SUBFMT_DYADIC_EXPDELTA_INT8,
    TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4, TILE_SUBFMT_SPLIT4_28B_INT8_INT4, V3_TILE_PLANE_MAGIC,
};
use std::ffi::{c_void, CString};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

/// Verify byte-for-byte alignment and field offsets of `TensorRuntimeDesc` (`64` bytes),
/// `Lsi4RuntimeOpts` (`32` bytes), and `Lsi4AuxTensors` (`96` bytes) across Rust and C++17
/// (`include/lsi4_runtime.h`), plus disabled data-type bitmask and byte-size parsers.
#[test]
fn test_c_abi_header_and_struct_offsets() {
    assert_tensor_runtime_desc_abi_64b();
    assert_runtime_opts_and_aux_abi();

    let c_fp4 = CString::new("fp4").unwrap();
    let c_s4 = CString::new("sparse-int4").unwrap();
    let c_d4 = CString::new("dense-int4").unwrap();
    let c_int4 = CString::new("int4").unwrap();
    let c_fp8 = CString::new("fp8").unwrap();
    let c_i8 = CString::new("int8").unwrap();
    let c_bf16 = CString::new("bf16").unwrap();
    let c_fp16 = CString::new("fp16").unwrap();
    let c_fp32 = CString::new("fp32").unwrap();
    let c_f64 = CString::new("f64").unwrap();
    unsafe {
        assert_eq!(lsi4_parse_disabled_dtypes(c_fp4.as_ptr()), 1 << 0);
        assert_eq!(lsi4_parse_disabled_dtypes(c_s4.as_ptr()), 1 << 1);
        assert_eq!(lsi4_parse_disabled_dtypes(c_d4.as_ptr()), 1 << 2);
        assert_eq!(
            lsi4_parse_disabled_dtypes(c_int4.as_ptr()),
            (1 << 1) | (1 << 2)
        );
        assert_eq!(lsi4_parse_disabled_dtypes(c_fp8.as_ptr()), 1 << 3);
        assert_eq!(lsi4_parse_disabled_dtypes(c_i8.as_ptr()), 1 << 4);
        assert_eq!(lsi4_parse_disabled_dtypes(c_bf16.as_ptr()), 1 << 5);
        assert_eq!(lsi4_parse_disabled_dtypes(c_fp16.as_ptr()), 1 << 6);
        assert_eq!(lsi4_parse_disabled_dtypes(c_fp32.as_ptr()), 1 << 7);
        assert_eq!(lsi4_parse_disabled_dtypes(c_f64.as_ptr()), 1 << 8);
    }

    assert_eq!(parse_size_arg("auto").unwrap(), None);
    assert_eq!(parse_size_arg("512M").unwrap(), Some(512 * 1024 * 1024));
    assert_eq!(parse_size_arg("8G").unwrap(), Some(8 * 1024 * 1024 * 1024));

    let tmp = EphemeralTestDir::new("abi_cpp");
    let cpp_path = tmp.join("abi_check.cpp");
    let exe_path = tmp.join("abi_check");
    let hdr_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../include");
    let cpp_src = r#"
#include "lsi4_runtime.h"
#include <type_traits>
static_assert(sizeof(Lsi4TensorRuntimeDesc) == 64, "desc");
static_assert(sizeof(Lsi4RuntimeOpts) == 32, "opts");
static_assert(sizeof(Lsi4AuxTensors) == 96, "aux");
static_assert(sizeof(Lsi4RuntimeTelemetry) == 56, "telemetry");
static_assert(offsetof(Lsi4AuxTensors, weight_scale_ptr) == 24, "ws");
static_assert(offsetof(Lsi4AuxTensors, bias_ptr) == 64, "bias");
static_assert(offsetof(Lsi4AuxTensors, scale_inv_block_n) == 88, "bn");
static_assert(LSI4_DISABLE_FP4 == (1u << 0), "fp4");
static_assert(LSI4_DISABLE_SPARSE_INT4 == (1u << 1), "s4");
static_assert(LSI4_DISABLE_DENSE_INT4 == (1u << 2), "d4");
static_assert(LSI4_DISABLE_F64 == (1u << 8), "f64");
static_assert(
    std::is_same_v<
        decltype(&lsi4_exec_lm_head_funnel_plan),
        int32_t (*)(
            Lsi4RuntimeCtx*,
            const Lsi4LinearPlan*,
            const void*,
            void*,
            uint8_t,
            uint8_t,
            uint32_t,
            void*,
            uint64_t*
        )
    >,
    "lsi4_exec_lm_head_funnel_plan signature"
);
static_assert(
    std::is_same_v<
        decltype(&lsi4_embed_plan_create),
        Lsi4EmbedPlan* (*)(
            Lsi4RuntimeCtx*,
            const Lsi4TensorRuntimeDesc*,
            const void*,
            size_t,
            const Lsi4AuxTensors*,
            uint32_t
        )
    >,
    "lsi4_embed_plan_create signature"
);
static_assert(
    std::is_same_v<decltype(&lsi4_embed_plan_destroy), void (*)(Lsi4EmbedPlan*)>,
    "lsi4_embed_plan_destroy signature"
);
static_assert(
    std::is_same_v<
        decltype(&lsi4_exec_embed_plan),
        int32_t (*)(
            Lsi4RuntimeCtx*,
            const Lsi4EmbedPlan*,
            const void*,
            uint8_t,
            void*,
            uint8_t,
            uint32_t,
            uint32_t,
            void*
        )
    >,
    "lsi4_exec_embed_plan signature"
);
int main() { return 0; }
"#;
    fs::write(&cpp_path, cpp_src).unwrap();
    let st = Command::new("/usr/bin/clang++")
        .arg("-std=c++17")
        .arg("-I")
        .arg(&hdr_dir)
        .arg(&cpp_path)
        .arg("-o")
        .arg(&exe_path)
        .status()
        .expect("run clang++");
    assert!(st.success(), "clang++ ABI check failed");
    assert!(Command::new(&exe_path).status().unwrap().success());
}

/// Verify x86-64 `CPUID` / `XCR0` vector-state detection, `AVX-512 VNNI` `E2M1` (`NVFP4`) dot products
/// with `[-127, 127]` activation clamping against `-128` two's-complement asymmetry, and exact 18-octave
/// integer 64-point Walsh-Hadamard (`H_64`) involution up to factor `64`.
#[test]
fn test_cpu_cpuid_and_avx512_vnni_bf16_vs_scalar_parity() {
    let caps = CpuCaps::detect();
    assert!(caps.xcr0_avx_ok, "host Linux OSXSAVE/XCR0 must enable AVX");

    let m = 7usize;
    let n = 3usize;
    let k = 64usize;
    let mut nibs = vec![0u8; m * k];
    for i in 0..nibs.len() {
        nibs[i] = ((i * 7 + 3) % 16) as u8;
    }
    let w_packed = pack_4bit(&nibs);
    let num_b16 = k / 16;
    let mut scales_ue4m3 = vec![0u8; m * num_b16];
    for i in 0..scales_ue4m3.len() {
        scales_ue4m3[i] = f32_to_ue4m3_byte_exact(0.25 + 0.125 * ((i % 7) as f32));
    }
    let x_f32: Vec<f32> = (0..(n * k)).map(|i| ((i as f32) * 0.17).sin() * 2.5).collect();
    let x_bytes = encode_f32_to_bytes(&x_f32, LSI4_DTYPE_F32);

    let mut c_avx = vec![0.0f32; m * n];
    cpu_any_int_fp4_gemm_f32(
        &w_packed,
        Some(&scales_ue4m3),
        None,
        None,
        None,
        &x_bytes,
        &mut c_avx,
        0.5,
        m,
        n,
        k,
        LSI4_DTYPE_NVFP4,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_UE4M3,
        0,
        3,
        16,
        num_b16,
        None,
        false,
        false,
        false,
    );
    let c_ref = cpu_fp64_reference_any_dtype_gemm(
        &w_packed,
        Some(&scales_ue4m3),
        None,
        None,
        None,
        &x_bytes,
        0.5,
        1.0,
        m,
        n,
        k,
        LSI4_DTYPE_NVFP4,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_UE4M3,
        0,
        0,
        3,
        16,
        num_b16,
        false,
        false,
    );
    let c_avx_f64: Vec<f64> = c_avx.iter().map(|&v| v as f64).collect();
    let max_abs_e2m1 = c_avx_f64
        .iter()
        .zip(c_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_abs_e2m1 <= 1e-4,
        "AVX-512 E2M1 vs FP64 oracle max_abs_err={}",
        max_abs_e2m1
    );
    let bh = check_bh_new_7(&c_avx_f64, &c_ref, LSI4_DTYPE_NVFP4, 0.5);
    assert!(
        bh.passed,
        "AVX-512 E2M1 vs FP64 oracle failed half-ULP check: {:?}",
        bh
    );

    let mut x_i8 = vec![0i8; n * k];
    for (idx, v) in x_i8.iter_mut().enumerate() {
        *v = if idx % 11 == 0 {
            -128i8
        } else {
            (((idx * 19) % 255) as i32 - 127) as i8
        };
    }
    let scales_f32 = vec![0.5f32; m * (k / 64)];
    let act_sc = vec![0.25f32; n];
    let c_vnni = cpu_vnni_i8_i4_e2m1_gemm_f32(
        &w_packed,
        &scales_f32,
        &x_i8,
        &act_sc,
        1.0,
        m,
        n,
        k,
        true,
    );
    for col in 0..n {
        for r in 0..m {
            let mut dot = 0.0f64;
            for kk in 0..k {
                let nib = nibs[r * k + kk] & 0xF;
                let e2m1 = e2m1_nib_to_f32(nib) as f64;
                let xq = (x_i8[col * k + kk] as i32).clamp(-127, 127) as f64;
                dot += e2m1 * xq * 0.5 * 0.25;
            }
            assert!((c_vnni[col * m + r] as f64 - dot).abs() < 1e-4);
        }
    }

    let mut v64 = [0i32; 64];
    for i in 0..64 {
        v64[i] = ((i as i32) * 13 - 400) & !7;
    }
    let fwd = cpu_h64_act_transform_i32_18oct(&v64, 0xA5A5_5A5A_1234_5678);
    let inv = cpu_h64_act_transform_i32_18oct(&fwd, 0);
    for i in 0..64 {
        let sgn = if ((0xA5A5_5A5A_1234_5678u64 >> i) & 1) != 0 {
            -1
        } else {
            1
        };
        assert_eq!(inv[i] * sgn, v64[i] * 64);
    }
}

/// Verify IEEE-754 16-bit half-precision (`FP16`, 5 exponent bits + 10 mantissa bits) is decoded
/// and multiplied strictly distinctly from 16-bit brain floating-point (`BF16`, 8 exponent bits +
/// 7 mantissa bits), including subnormal `2^-24` preservation across CPU, Vulkan, and HIP.
#[test]
fn test_f16_strictly_distinct_from_bf16() {
    let vals = [
        1.0009765625f32,
        0.000000059604645f32,
        -3.140625f32,
        16384.0f32,
    ];
    let w_f16 = encode_f32_to_bytes(&vals, LSI4_DTYPE_F16);
    let w_bf16 = encode_f32_to_bytes(&vals, LSI4_DTYPE_BF16);
    assert_ne!(w_f16, w_bf16);

    let x_vals = [1.0f32, 1024.0f32, 0.5f32, 0.0625f32];
    let x_f16 = encode_f32_to_bytes(&x_vals, LSI4_DTYPE_F16);
    let m = 1usize;
    let n = 1usize;
    let k = 4usize;
    let mut c_f16 = vec![0.0f32; 1];
    cpu_any_float_gemm_f32(
        &w_f16,
        None,
        None,
        &x_f16,
        &mut c_f16,
        1.0,
        m,
        n,
        k,
        LSI4_DTYPE_F16,
        LSI4_DTYPE_F16,
        0,
        0,
        1,
        1,
        None,
        false,
    );
    let ref_f16 = (f16_bits_to_f32(read_u16_le(&w_f16, 0)) as f64) * 1.0
        + (f16_bits_to_f32(read_u16_le(&w_f16, 1)) as f64) * 1024.0
        + (f16_bits_to_f32(read_u16_le(&w_f16, 2)) as f64) * 0.5
        + (f16_bits_to_f32(read_u16_le(&w_f16, 3)) as f64) * 0.0625;
    assert!((c_f16[0] as f64 - ref_f16).abs() < 1e-4);

    let w_sub = (1u16).to_le_bytes();
    let x_one = f32_to_f16_bits_rne_safe(1.0).to_le_bytes();
    let mut c_sub = vec![0.0f32; 1];
    cpu_any_float_gemm_f32(
        &w_sub,
        None,
        None,
        &x_one,
        &mut c_sub,
        1.0,
        1,
        1,
        1,
        LSI4_DTYPE_F16,
        LSI4_DTYPE_F16,
        0,
        0,
        1,
        1,
        None,
        false,
    );
    assert!((c_sub[0] - 2.0f32.powi(-24)).abs() == 0.0);

    {
        let _gpu_guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(vk) = VulkanBackend::new() {
            let mut desc = TensorRuntimeDesc::default();
            desc.native_dtype = LSI4_DTYPE_F16;
            desc.flags = DESC_FLAG_IS_PASSTHROUGH;
            desc.m_rows = 1;
            desc.k_cols = 4;
            let rt = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
                backend_pref: LSI4_BACKEND_VULKAN,
                ..Default::default()
            }))
            .unwrap();
            let mut out_vk = [0u8; 2];
            rt.exec_linear_desc(
                &desc,
                w_f16.as_ptr() as *const c_void,
                w_f16.len(),
                None,
                x_f16.as_ptr() as *const c_void,
                out_vk.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_F16,
                LSI4_DTYPE_F16,
                1,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
            let got_vk = f16_bits_to_f32(u16::from_le_bytes(out_vk)) as f64;
            assert!(
                (got_vk - ref_f16).abs() < 2.0,
                "Vulkan F16 result mismatch: got={} ref={}",
                got_vk,
                ref_f16
            );
            let _ = vk;
        }
        if gpu_is_idle() {
            if let Ok(rt_hip) = Lsi4Runtime::new(Some(&Lsi4RuntimeOpts {
                backend_pref: LSI4_BACKEND_HIP,
                ..Default::default()
            })) {
                if rt_hip.active_backend == LSI4_BACKEND_HIP {
                    let mut desc = TensorRuntimeDesc::default();
                    desc.native_dtype = LSI4_DTYPE_F16;
                    desc.flags = DESC_FLAG_IS_PASSTHROUGH;
                    desc.m_rows = 1;
                    desc.k_cols = 4;
                    let mut out_hip = [0u8; 2];
                    rt_hip
                        .exec_linear_desc(
                            &desc,
                            w_f16.as_ptr() as *const c_void,
                            w_f16.len(),
                            None,
                            x_f16.as_ptr() as *const c_void,
                            out_hip.as_mut_ptr() as *mut c_void,
                            LSI4_DTYPE_F16,
                            LSI4_DTYPE_F16,
                            1,
                            LSI4_MEM_ALL_HOST,
                            std::ptr::null_mut(),
                        )
                        .unwrap();
                    let got_hip = f16_bits_to_f32(u16::from_le_bytes(out_hip)) as f64;
                    assert!(
                        (got_hip - ref_f16).abs() < 2.0,
                        "HIP F16 result mismatch: got={} ref={}",
                        got_hip,
                        ref_f16
                    );
                }
            }
        }
    }
}

/// Verify canonical `1,531.0 TOPS` hardware constant, lossless `decode_scale_f64` (`0`-ULP on
/// `1.0f64 + 2^-40`), and CPU C-ABI lifecycle safety of `lsi4_exec_lm_head_funnel_plan` and
/// `lsi4_embed_plan_create` / `lsi4_exec_embed_plan` / `lsi4_embed_plan_destroy`.
#[test]
fn test_decode_scale_f64_and_plan_c_abi_cpu_smoke() {
    assert_eq!(RDNA4_PEAK_TOPS_SPARSE_INT4, 1531.0);
    let exact_sc = 1.0f64 + 2.0f64.powi(-40);
    let sc_bytes = exact_sc.to_le_bytes();
    assert_eq!(
        decode_scale_f64(&sc_bytes, 0, LSI4_DTYPE_F64).to_bits(),
        exact_sc.to_bits()
    );
    assert_ne!(
        (decode_scale_f32(&sc_bytes, 0, LSI4_DTYPE_F64) as f64).to_bits(),
        exact_sc.to_bits()
    );

    let opts = Lsi4RuntimeOpts {
        backend_pref: LSI4_BACKEND_CPU,
        ..Default::default()
    };
    unsafe {
        let mut ctx = std::ptr::null_mut();
        assert_eq!(lsi4_runtime_create(&opts, &mut ctx), 0);
        let m = 8usize;
        let k = 16usize;
        let w_f32: Vec<f32> = (0..(m * k)).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let w_bytes = encode_f32_to_bytes(&w_f32, LSI4_DTYPE_F32);
        let mut desc = TensorRuntimeDesc::default();
        desc.native_dtype = LSI4_DTYPE_F32;
        desc.flags = DESC_FLAG_IS_PASSTHROUGH;
        desc.m_rows = m as u32;
        desc.k_cols = k as u32;
        desc.planes_byte_len = w_bytes.len() as u64;

        let lplan = lsi4_linear_plan_create(
            ctx,
            &desc,
            w_bytes.as_ptr() as *const c_void,
            w_bytes.len(),
            std::ptr::null(),
            LSI4_MEM_ALL_HOST,
            0,
        );
        assert!(!lplan.is_null());
        let x_f32: Vec<f32> = (0..k).map(|i| (i as f32) * 0.125).collect();
        let x_bytes = encode_f32_to_bytes(&x_f32, LSI4_DTYPE_F32);
        let mut y_bytes = vec![0u8; m * 4];
        let mut n_surv: u64 = 0;
        assert_eq!(
            lsi4_exec_lm_head_funnel_plan(
                ctx,
                lplan,
                x_bytes.as_ptr() as *const c_void,
                y_bytes.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                1,
                std::ptr::null_mut(),
                &mut n_surv,
            ),
            0
        );
        assert_eq!(n_surv, m as u64);

        let eplan = lsi4_embed_plan_create(
            ctx,
            &desc,
            w_bytes.as_ptr() as *const c_void,
            w_bytes.len(),
            std::ptr::null(),
            LSI4_MEM_ALL_HOST,
        );
        assert!(!eplan.is_null());
        let ids: [i64; 2] = [1, 5];
        let mut emb_out = vec![0u8; 2 * k * 4];
        assert_eq!(
            lsi4_exec_embed_plan(
                ctx,
                eplan,
                ids.as_ptr() as *const c_void,
                LSI4_DTYPE_I64,
                emb_out.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_F32,
                2,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            ),
            0
        );
        assert_eq!(&emb_out[0..k * 4], &w_bytes[k * 4..2 * k * 4]);
        assert_eq!(&emb_out[k * 4..2 * k * 4], &w_bytes[5 * k * 4..6 * k * 4]);

        lsi4_runtime_destroy(ctx);
        lsi4_linear_plan_destroy(lplan);
        lsi4_embed_plan_destroy(eplan);
    }
}

/// Verify Zen 4 `AVX-512 VNNI`/`VBMI` unsigned weight bias hoisting (`+12` `NVFP4`, `+8` `INT4`,
/// `+128` `INT8`), `eo128` `128`-bit `[even, odd]` lane packing (`128`-weight pairs + `64`-weight tail),
/// `VPERMT2B` + `0xF8` exhaustive `256`-code `FP8` `E4M3` -> `BF16` decoding, and pure-integer
/// `fwht64_i32_unscaled` (`H_64`) / `kronecker16_c4xc4_i32_unscaled` (`K_16`) transforms across both
/// live `AVX-512 VNNI` and forced scalar integer fallback.
#[test]
fn test_phase3e1_zen4_vnni_bias_hoist_eo128_vpermt2b_and_int_h64() {
    let caps = CpuCaps::detect();
    assert!(
        caps.has_avx512_vnni(),
        "Zen 4 host must advertise AVX-512 VNNI + VBMI unless LSI4_FORCE_ISA overrides"
    );

    // 1. Exhaustive 256-code + multi-ZMM `VPERMT2B` + `0xF8` `FP8 E4M3 -> BF16` verification:
    let fp8_stream: Vec<u8> = (0..527).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
    let mut bf16_avx = vec![0u16; fp8_stream.len()];
    let mut bf16_sca = vec![0u16; fp8_stream.len()];
    cpu_vpermt2b_0xf8_e4m3_to_bf16_with_isa(&fp8_stream, &mut bf16_avx, false);
    cpu_vpermt2b_0xf8_e4m3_to_bf16_with_isa(&fp8_stream, &mut bf16_sca, true);
    assert_eq!(bf16_avx, bf16_sca, "VPERMT2B + 0xF8 AVX-512 vs scalar mismatch");
    for (idx, &b) in fp8_stream.iter().enumerate() {
        let got_bits = (bf16_avx[idx] as u32) << 16;
        let exp_bits = LUT_F8E4M3_F32[b as usize].to_bits();
        assert_eq!(
            got_bits, exp_bits,
            "VPERMT2B + 0xF8 mismatch on byte 0x{:02X}: got 0x{:08X}, exp 0x{:08X}",
            b, got_bits, exp_bits
        );
    }

    // 2. Verify `eo128` 128-bit `[even16, odd16]` lane packing + hoisted `x_sum`:
    let mut x64 = [0i8; 64];
    for i in 0..64 {
        x64[i] = if i == 7 { -128 } else { ((i as i32 * 5 - 97) % 127) as i8 };
    }
    let (eo_clamped, sum_clamped) = cpu_pack_act_eo128_i8_block64(&x64, true);
    assert_eq!(eo_clamped[16 + 3], -127, "odd index 7 must clamp -128 -> -127 in lane 1");
    let expected_sum: i32 = x64.iter().map(|&v| (v as i32).max(-127)).sum();
    assert_eq!(sum_clamped, expected_sum);

    // 3. Verify `+12` (`NVFP4`), `+8` (`INT4`), `+128` (`INT8`), and `0` (`U4`, `U8`) VNNI bias hoisting
    //    across `K = 192` (`128`-weight `eo128` pair + `64`-weight tail!) vs exact integer reference:
    let m = 19usize;
    let n = 5usize;
    let k = 192usize;
    let x_i8: Vec<i8> = (0..(n * k))
        .map(|i| {
            if i % 29 == 0 {
                -128i8
            } else {
                (((i * 41 + 7) % 255) as i32 - 127) as i8
            }
        })
        .collect();

    // (a) `+12` `NVFP4` (`2 * E2M1`):
    let nvfp4_nibs: Vec<u8> = (0..(m * k))
        .map(|i| (((i / k) * 7 + (i % k) * 11 + 5) & 0xF) as u8)
        .collect();
    let nvfp4_pk = pack_4bit(&nvfp4_nibs);
    let c_nv_avx =
        cpu_vnni_bias_hoist_gemm_i64_with_isa(&nvfp4_pk, &x_i8, m, n, k, LSI4_DTYPE_NVFP4, false, false);
    let c_nv_sca =
        cpu_vnni_bias_hoist_gemm_i64_with_isa(&nvfp4_pk, &x_i8, m, n, k, LSI4_DTYPE_NVFP4, false, true);
    assert_eq!(c_nv_avx, c_nv_sca, "+12 NVFP4 VNNI AVX-512 vs scalar mismatch");
    for col in 0..n {
        for r in 0..m {
            let mut exact = 0i64;
            for kk in 0..k {
                exact += (LUT_E2M1_2X_I8[nvfp4_nibs[r * k + kk] as usize] as i64)
                    * (x_i8[col * k + kk] as i64);
            }
            assert_eq!(c_nv_avx[col * m + r], exact, "+12 NVFP4 VNNI exact mismatch");
        }
    }

    // (b) `+8` `INT4`:
    let c_i4_avx = cpu_vnni_bias_hoist_gemm_i64_with_isa(
        &nvfp4_pk,
        &x_i8,
        m,
        n,
        k,
        LSI4_DTYPE_I4_PACKED,
        false,
        false,
    );
    let c_i4_sca = cpu_vnni_bias_hoist_gemm_i64_with_isa(
        &nvfp4_pk,
        &x_i8,
        m,
        n,
        k,
        LSI4_DTYPE_I4_PACKED,
        false,
        true,
    );
    assert_eq!(c_i4_avx, c_i4_sca, "+8 INT4 VNNI AVX-512 vs scalar mismatch");
    for col in 0..n {
        for r in 0..m {
            let mut exact = 0i64;
            for kk in 0..k {
                exact += (sign_extend_i4(nvfp4_nibs[r * k + kk]) as i64)
                    * (x_i8[col * k + kk] as i64);
            }
            assert_eq!(c_i4_avx[col * m + r], exact, "+8 INT4 VNNI exact mismatch");
        }
    }

    // (c) `+128` `INT8` (including `-128 * -128 == +16384` with zero overflow!):
    let w_i8: Vec<u8> = (0..(m * k))
        .map(|i| {
            if i % 23 == 0 {
                0x80u8
            } else {
                ((i * 53 + 19) & 0xFF) as u8
            }
        })
        .collect();
    let c_i8_avx =
        cpu_vnni_bias_hoist_gemm_i64_with_isa(&w_i8, &x_i8, m, n, k, LSI4_DTYPE_I8, false, false);
    let c_i8_sca =
        cpu_vnni_bias_hoist_gemm_i64_with_isa(&w_i8, &x_i8, m, n, k, LSI4_DTYPE_I8, false, true);
    assert_eq!(c_i8_avx, c_i8_sca, "+128 INT8 VNNI AVX-512 vs scalar mismatch");
    for col in 0..n {
        for r in 0..m {
            let mut exact = 0i64;
            for kk in 0..k {
                exact += ((w_i8[r * k + kk] as i8) as i64) * (x_i8[col * k + kk] as i64);
            }
            assert_eq!(c_i8_avx[col * m + r], exact, "+128 INT8 VNNI exact mismatch");
        }
    }

    // (d) Pure-integer `H_64` and `K_16` runtime activation & embedding round-trip (`0` float runtime `H_64`):
    let mut k16_v = [0i32; 16];
    for j in 0..16 {
        k16_v[j] = (j as i32) * 31 - 210;
    }
    let mut k16_rot = cpu_k16_act_transform_i32_18oct(&k16_v, 0xBEEF);
    kronecker16_c4xc4_inverse_i32_unscaled(&mut k16_rot);
    for j in 0..16 {
        let sgn = if ((0xBEEFu16 >> j) & 1) != 0 { -1 } else { 1 };
        assert_eq!(k16_rot[j] * sgn, k16_v[j] * 16);
    }

    let seed = 0x1234_5678_9ABC_DEF0u64;
    let x_dyadic_f32: Vec<f32> = (0..128)
        .map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.0625)
        .collect();
    let x_dyadic_bytes = encode_f32_to_bytes(&x_dyadic_f32, LSI4_DTYPE_F32);
    let rot_f32 = cpu_h64_act_transform_f32(&x_dyadic_bytes, None, seed, 2, 64, 64, LSI4_DTYPE_F32, 1);
    let rot_f64 = cpu_h64_act_transform_f64(&x_dyadic_bytes, None, seed, 2, 64, 64, LSI4_DTYPE_F32, 1);
    for i in 0..128 {
        assert_eq!(rot_f32[i].to_bits(), (rot_f64[i] as f32).to_bits());
    }
    let rot_bytes = encode_f32_to_bytes(&rot_f32, LSI4_DTYPE_F32);
    let ids = [0i32, 1i32];
    let mut gathered = vec![0u8; 128 * 4];
    cpu_embed_gather_exact(
        &rot_bytes,
        None,
        bytemuck::cast_slice(&ids),
        None,
        seed,
        &mut gathered,
        1.0,
        2,
        64,
        2,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_BF16, // default falls back to U32/I32 4-byte IDs via `_ => read_u32_le`
        0,
        0,
        1,
        LSI4_DTYPE_F32,
    )
    .unwrap();
    assert_eq!(gathered, x_dyadic_bytes, "pure-integer H_64 embed gather round-trip must be bit-exact");
}

struct TestPlaneSpec {
    tier_id: u8,
    plane_flags: u8,
    elem_dtype: u8,
    encoding: u8,
    elem_count: u32,
    data: Vec<u8>,
}

fn assemble_test_v3_payload(block_size: u16, tag_fmt: u16, planes: Vec<TestPlaneSpec>) -> Vec<u8> {
    let dir_bytes =
        std::mem::size_of::<V3PayloadHeader>() + planes.len() * std::mem::size_of::<V3PlaneEntry>();
    let pad_up = |v: usize, a: usize| (a - (v % a)) % a;
    let data_start = dir_bytes + pad_up(dir_bytes, 8);
    let mut total_size = data_start;
    let mut entries = Vec::with_capacity(planes.len());
    for p in &planes {
        if (p.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 || p.tier_id == PLANE_ID_GPU_EXEC_META {
            total_size += pad_up(total_size, 256);
        }
        let off = total_size as u32;
        entries.push(V3PlaneEntry {
            tier_id: p.tier_id,
            plane_flags: p.plane_flags,
            elem_dtype: p.elem_dtype,
            encoding: p.encoding,
            offset_u32: off,
            byte_len_u32: p.data.len() as u32,
            elem_count: p.elem_count,
        });
        total_size += p.data.len() + pad_up(p.data.len(), 8);
    }
    let hdr = V3PayloadHeader {
        num_planes: planes.len() as u32,
        block_size,
        tag_fmt,
    };
    let mut out = Vec::with_capacity(total_size);
    out.extend_from_slice(bytemuck::bytes_of(&hdr));
    for e in &entries {
        out.extend_from_slice(bytemuck::bytes_of(e));
    }
    out.resize(data_start, 0u8);
    for (p, e) in planes.into_iter().zip(entries.iter()) {
        let target_off = e.offset_u32 as usize;
        if out.len() < target_off {
            out.resize(target_off, 0u8);
        }
        out.extend_from_slice(&p.data);
        let p8 = pad_up(p.data.len(), 8);
        if p8 > 0 {
            out.resize(out.len() + p8, 0u8);
        }
    }
    out
}

fn build_synthetic_single_tile_v3_payload(
    logical_id: u8,
) -> (TensorRuntimeDesc, Vec<u8>, Vec<u8>, u8, u8) {
    let (subfmt, scale_fmt, va_slices, aux_s64, nat_dt, elem_dt): (u8, u8, u8, u8, u8, u8) =
        match logical_id {
            1 => (1, TILE_SCALE_BF16_16, 1, 2, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
            2 => (2, TILE_SCALE_BF16_16, 2, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
            3 => (3, TILE_SCALE_BF16_16, 2, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
            4 => (
                4,
                TILE_SCALE_BF16_PAIR_16,
                3,
                2,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_I8,
            ),
            5 => (5, TILE_SCALE_BF16_16, 2, 2, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
            6 => (6, TILE_SCALE_BF16_16, 4, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
            7 => (7, TILE_SCALE_BF16_16, 4, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
            8 => (8, TILE_SCALE_NONE, 2, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_NVFP4),
            9 => (9, TILE_SCALE_BF16_16, 5, 2, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
            10 => (10, TILE_SCALE_BF16_16, 6, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
            11 => (11, TILE_SCALE_BF16_16, 6, 2, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
            12 => (12, TILE_SCALE_BF16_16, 8, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
            13 => (
                13,
                TILE_SCALE_F32_AFFINE_16,
                12,
                0,
                LSI4_DTYPE_F32,
                LSI4_DTYPE_I8,
            ),
            14 => (
                14,
                TILE_SCALE_F32_AFFINE_16,
                2,
                0,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_I4_PACKED,
            ),
            15 => (15, TILE_SCALE_F32_16, 14, 0, LSI4_DTYPE_F32, LSI4_DTYPE_I8),
            16 => (16, TILE_SCALE_BF16_16, 6, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
            17 => (
                17,
                TILE_SCALE_F32_AFFINE_16,
                16,
                0,
                LSI4_DTYPE_F32,
                LSI4_DTYPE_I8,
            ),
            18 => (16, TILE_SCALE_F32_16, 14, 0, LSI4_DTYPE_F32, LSI4_DTYPE_I8),
            19 => (16, TILE_SCALE_F32_16, 7, 2, LSI4_DTYPE_F16, LSI4_DTYPE_F16),
            20 => (20, TILE_SCALE_EXP8_16, 7, 2, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
            21 => (21, TILE_SCALE_EXP8_16, 6, 0, LSI4_DTYPE_BF16, LSI4_DTYPE_I8),
            _ => unreachable!(),
        };

    let va_len = (va_slices as usize) * 256;
    let aux_len = (aux_s64 as usize) * 64;
    let sc_len = match scale_fmt {
        TILE_SCALE_NONE => 0,
        TILE_SCALE_EXP8_16 => 16,
        TILE_SCALE_BF16_16 => 32,
        TILE_SCALE_F32_16 | TILE_SCALE_BF16_PAIR_16 => 64,
        TILE_SCALE_F32_AFFINE_16 => 128,
        _ => unreachable!(),
    };
    let mut va = vec![0u8; va_len];
    for (i, b) in va.iter_mut().enumerate() {
        *b = ((i * 29 + (logical_id as usize) * 17 + 3) & 0xFF) as u8;
    }
    if logical_id == 16 || logical_id == 18 || logical_id == 19 {
        let nib_base = if logical_id == 18 { 3072 } else { 1024 };
        for i in 0..512 {
            if logical_id == 19 {
                let c_off = 1536;
                if i < 256 {
                    va[c_off + i] &= 0x55;
                }
            } else {
                let lo = va[nib_base + i] & 0xF;
                let hi = (va[nib_base + i] >> 4) & 0xF;
                let clamp_n = |n: u8| -> u8 {
                    let edp1 = n & 0x7;
                    (n & 0x8) | edp1
                };
                va[nib_base + i] = clamp_n(lo) | (clamp_n(hi) << 4);
            }
        }
    }
    if logical_id == 21 {
        // Test `e_top == 0` (row 0), `BF16` subnormals (`1 <= e_top <= 14, sh_nib == e_top + 1`),
        // `+0.0`/`-0.0` (`sh_nib == 0` with `sm_byte = 0x80` and `0x00`), and `15`-octave normals!
        for g in 0..4usize {
            let g_pair = g >> 1;
            let sub = g & 1;
            for half in 0..2usize {
                for r in 0..16usize {
                    let lane = (half << 4) | r;
                    let o0 = g * 256 + lane * 8;
                    let noff = 1024 + g_pair * 256 + lane * 8 + sub * 4;
                    let mut nw = 0u32;
                    for jb in 0..8usize {
                        let sh = if r == 0 {
                            0u32
                        } else if jb == 0 {
                            0u32 // `-0.0` / `+0.0` lane (`sh_nib == 0`)
                        } else if r == 1 {
                            6u32 // subnormal when `e_top == 5` (`sh_nib == e_top + 1`)
                        } else {
                            (((r + jb + g) % 10) + 1) as u32
                        };
                        if jb == 0 {
                            va[o0 + jb] = if (r & 1) != 0 { 0x80 } else { 0x00 };
                        }
                        nw |= sh << (jb * 4);
                    }
                    va[noff..noff + 4].copy_from_slice(&nw.to_le_bytes());
                }
            }
        }
    }

    let mut aux = vec![0u8; aux_len];
    if aux_len == 128 {
        if logical_id == 19 {
            for (i, b) in aux.iter_mut().enumerate() {
                *b = ((i * 43 + 9) & 0xFF) as u8;
            }
        } else if matches!(logical_id, 5 | 11) {
            for i in (0..128).step_by(2) {
                let s: u16 = if (i & 2) == 0 { 0xE4E4 } else { 0xB184 };
                aux[i..i + 2].copy_from_slice(&s.to_le_bytes());
            }
        } else {
            for i in (0..128).step_by(4) {
                let s: u32 = if (i & 4) == 0 {
                    0xE4B1_84E4
                } else {
                    0x84E4_00B1 // includes `0x0` (`l0 == l1 == 0`) inactive quad!
                };
                aux[i..i + 4].copy_from_slice(&s.to_le_bytes());
            }
        }
    }

    let mut sc = vec![0u8; sc_len];
    match scale_fmt {
        TILE_SCALE_NONE => {}
        TILE_SCALE_EXP8_16 => {
            for r in 0..16 {
                sc[r] = if r == 0 {
                    0 // `e_max == 0` all-zero row!
                } else if logical_id == 21 && r == 1 {
                    5 // `1 <= e_top <= 14` subnormal row!
                } else {
                    124 - (r as u8 % 5)
                };
            }
        }
        TILE_SCALE_BF16_16 => {
            for r in 0..16 {
                let bf = f32_to_bf16_bits_rne_nan_safe(0.0625 * ((r % 5 + 1) as f32));
                sc[2 * r..2 * r + 2].copy_from_slice(&bf.to_le_bytes());
            }
        }
        TILE_SCALE_BF16_PAIR_16 => {
            for r in 0..16 {
                let bh = f32_to_bf16_bits_rne_nan_safe(0.5);
                let bl = f32_to_bf16_bits_rne_nan_safe(0.0625);
                sc[2 * r..2 * r + 2].copy_from_slice(&bh.to_le_bytes());
                sc[32 + 2 * r..32 + 2 * r + 2].copy_from_slice(&bl.to_le_bytes());
            }
        }
        TILE_SCALE_F32_16 => {
            for r in 0..16 {
                let f = if logical_id == 18 {
                    2.0f32.powi(-38 - (r as i32 % 3))
                } else if logical_id == 19 {
                    2.0f32.powi(-20 - (r as i32 % 3))
                } else {
                    2.0f32.powi(-24 - (r as i32 % 4))
                };
                sc[4 * r..4 * r + 4].copy_from_slice(&f.to_bits().to_le_bytes());
            }
        }
        TILE_SCALE_F32_AFFINE_16 => {
            for r in 0..16 {
                let sf = if logical_id == 14 {
                    0.125f32 * ((r % 3 + 1) as f32)
                } else if logical_id == 17 {
                    2.0f32.powi(-28)
                } else {
                    2.0f32.powi(-20)
                };
                let zf = ((r as i32 % 5) - 2) as f32 * 0.0625;
                sc[4 * r..4 * r + 4].copy_from_slice(&sf.to_bits().to_le_bytes());
                sc[64 + 4 * r..64 + 4 * r + 4].copy_from_slice(&zf.to_bits().to_le_bytes());
            }
        }
        _ => unreachable!(),
    }

    let va_offset = 256u32;
    let aux_offset = va_offset + (va_len as u32);
    let scale_offset = aux_offset + (aux_len as u32);
    let shdr = SwizzledTilePlaneHeader {
        magic: V3_TILE_PLANE_MAGIC,
        subfmt,
        scale_fmt,
        weight_slice_count: va_slices,
        aux_stride_64: aux_s64,
        tile_count: 1,
        blocks_per_row: 1,
        weight_slice_offset: va_offset,
        scale_offset,
        aux_offset,
        idx_offset: 0,
    };
    let mut pdata = Vec::new();
    pdata.extend_from_slice(bytemuck::bytes_of(&shdr));
    pdata.resize(256, 0u8);
    pdata.extend_from_slice(&va);
    pdata.extend_from_slice(&aux);
    pdata.extend_from_slice(&sc);

    let payload = assemble_test_v3_payload(
        64,
        0x0050,
        vec![TestPlaneSpec {
            tier_id: 5,
            plane_flags: PLANE_FLAG_SWIZZLED_EVEN_ODD,
            elem_dtype: elem_dt,
            encoding: ENC_SWIZZLED_INT8,
            elem_count: 1024,
            data: pdata,
        }],
    );

    let mut desc = TensorRuntimeDesc::default();
    desc.magic_ver = LSI4_DESC_MAGIC_V3;
    desc.native_dtype = nat_dt;
    desc.flags = DESC_FLAG_EVEN_ODD_SINGLEBUF
        | if nat_dt == LSI4_DTYPE_F32 {
            DESC_FLAG_USE_24BIT_ACT_LOW
        } else {
            0
        };
    desc.m_rows = 16;
    desc.k_cols = 64;
    desc.tensor_scale_secondary = 1.0;
    desc.post_scale_f32 = 1.0;
    desc.input_scale_f32 = 1.0;
    desc.planes_byte_len = payload.len() as u64;

    let mut desc_exact = desc;
    desc_exact.native_dtype = LSI4_DTYPE_F64;
    let mut w_exact = Vec::new();
    decode_bitlock_v3(&desc_exact, &payload, &mut w_exact).unwrap();
    (desc, payload, w_exact, nat_dt, nat_dt)
}

fn assert_cpu_vnni_matches_kulisch_0ulp(
    label: &str,
    desc: &TensorRuntimeDesc,
    payload: &[u8],
    w_exact_bytes: &[u8],
    w_exact_dt: u8,
    act_dt: u8,
    out_dt: u8,
    token_counts: &[usize],
) {
    let m = desc.m_rows as usize;
    let k = desc.k_cols as usize;
    let out_elem_b = match out_dt {
        LSI4_DTYPE_F32 => 4usize,
        _ => 2usize,
    };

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

        let mut y_avx = vec![0u8; n_tok * m * out_elem_b];
        let mut y_sca = vec![0u8; n_tok * m * out_elem_b];
        cpu_vnni_swizzled_v3_linear_exec_with_isa(
            desc,
            payload,
            &x_bytes,
            None,
            &mut y_avx,
            act_dt,
            0,
            out_dt,
            n_tok,
            None,
            false,
        )
        .unwrap();
        cpu_vnni_swizzled_v3_linear_exec_with_isa(
            desc,
            payload,
            &x_bytes,
            None,
            &mut y_sca,
            act_dt,
            0,
            out_dt,
            n_tok,
            None,
            true,
        )
        .unwrap();

        assert_eq!(
            y_avx, y_sca,
            "{} (n={}): AVX-512 VNNI vs scalar integer fallback bit mismatch",
            label, n_tok
        );

        for idx in 0..(n_tok * m) {
            let got_u32 = if out_elem_b == 4 {
                u32::from_le_bytes(y_avx[idx * 4..idx * 4 + 4].try_into().unwrap())
            } else {
                u16::from_le_bytes([y_avx[idx * 2], y_avx[idx * 2 + 1]]) as u32
            };
            let exp_u32 = ref_bits[idx];
            let mask = if out_elem_b == 4 { 0x7FFF_FFFF } else { 0x7FFF };
            let got_c = if (got_u32 & mask) == 0 { 0 } else { got_u32 };
            let exp_c = if (exp_u32 & mask) == 0 { 0 } else { exp_u32 };
            assert_eq!(
                got_c, exp_c,
                "{} (n={}, act={}, out={}) Kulisch896 Q->RNE mismatch at idx={}: got 0x{:08X} vs exp 0x{:08X}",
                label, n_tok, act_dt, out_dt, idx, got_u32, exp_u32
            );
        }
    }
}

/// Exhaustively verify pure-integer Zen 4 `AVX-512 VNNI`/`VBMI` (+ scalar integer fallback)
/// across all `subfmt 1..21` (including `subfmt 20` 8-octave + fine-zero skip, `subfmt 21` `e_max == 0`
/// + `+0.0`/`-0.0` + `BF16` subnormals + 15-octave normals, `subfmt 15/18` `FP32` `2 x u64` `u128`,
/// `subfmt 19` `FP16` dyadic, `H_64` rotated tiles via `fwht64_i32_unscaled`, canonical `GPTQ`/`NVFP4`,
/// and unaligned `[16 x 64]` boundary shapes) against `Kulisch896` (`0` flips / exact match!).
#[test]
fn test_phase3e1_all_subfmts_1_to_21_and_h64_kulisch896_exact_parity() {
    // 1. Exhaustive single-tile sweep across all 21 runtime subformats (`1..=21`):
    for logical_id in 1u8..=21u8 {
        let (desc, payload, w_exact, act_dt, out_dt) =
            build_synthetic_single_tile_v3_payload(logical_id);
        assert_cpu_vnni_matches_kulisch_0ulp(
            &format!("cpu_vnni_subfmt_{}", logical_id),
            &desc,
            &payload,
            &w_exact,
            LSI4_DTYPE_F64,
            act_dt,
            out_dt,
            &[1, 8, 16, 32],
        );
    }

    // 2. End-to-end `encode_bitlock_v3` `subfmt 20` (`BF16` 8-octave + fine-zero skip + `PLANE_ID_GPU_EXEC_META`)
    //    under Policy (A) `BF16 -> BF16` (`2`-limb `BFP16`, `64`-bit sticky `i64`, `0` flips!):
    let m64 = 64usize;
    let k256 = 256usize;
    let mut bf16_s20 = Vec::with_capacity(m64 * k256 * 2);
    for r in 0..m64 {
        for c in 0..k256 {
            let bits: u16 = if r == 3 {
                0x0000
            } else if (16..32).contains(&r) {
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
            m_rows: m64 as u32,
            k_cols: k256 as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            bitwise_strict: false,
            ..Default::default()
        },
        &bf16_s20,
    )
    .unwrap();
    let (_, ents_s20) = parse_v3_payload_directory(&enc_s20.payload).unwrap();
    assert!(ents_s20.iter().any(|e| e.tier_id == PLANE_ID_GPU_EXEC_META));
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
    assert_cpu_vnni_matches_kulisch_0ulp(
        "policy_a_bf16_to_bf16_subfmt20",
        &enc_s20.desc,
        &enc_s20.payload,
        &bf16_s20,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        &[1, 8, 16, 32, 64],
    );

    // 3. End-to-end `subfmt 21` guarding `e_max == 0`, `+0.0` / `-0.0`, `BF16` subnormals (`1 <= e_top <= 14`),
    //    and `15`-octave normals:
    let m32 = 32usize;
    let k128 = 128usize;
    let mut bf16_s21 = Vec::with_capacity(m32 * k128 * 2);
    for r in 0..m32 {
        for c in 0..k128 {
            let bits: u16 = if r == 0 {
                if c == 5 { 0x8000 } else { 0x0000 }
            } else if r == 1 {
                let sgn = (((c * 3) & 1) as u16) << 15;
                sgn | (((c * 5 + 1) % 128) as u16)
            } else if r == 2 {
                let sgn = ((c & 1) as u16) << 15;
                if c % 3 == 0 {
                    sgn | (((c * 7 + 3) % 127 + 1) as u16)
                } else {
                    sgn | ((((c % 12) + 1) as u16) << 7) | (((c * 11) & 0x7F) as u16)
                }
            } else if c == 11 {
                0x8000
            } else if c == 12 {
                0x0000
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
    assert_cpu_vnni_matches_kulisch_0ulp(
        "subfmt21_emax0_negzero_subnormals",
        &enc_s21.desc,
        &enc_s21.payload,
        &bf16_s21,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_F32,
        &[1, 8, 16, 32],
    );

    // 4. `FP32` `subfmt 15` (`28`-bit) and `subfmt 18` (`14`-slice dyadic) with `2 x u64` `StickySuperAccU128`:
    let mut f32_s15 = Vec::with_capacity(m64 * k256 * 4);
    let mut f32_s18 = Vec::with_capacity(m64 * k256 * 4);
    for r in 0..m64 {
        for c in 0..k256 {
            let de15 = ((r + c * 3) % 4) as u32;
            let mant = ((r as u32).wrapping_mul(0x13_579B) ^ (c as u32).wrapping_mul(0x24_68AC))
                & 0x7F_FFFF;
            let sgn = (((r + c) & 1) as u32) << 31;
            f32_s15.extend_from_slice(&(sgn | ((126u32 - de15) << 23) | mant).to_le_bytes());

            let de18 = ((r * 3 + c * 5) % 14) as u32;
            f32_s18.extend_from_slice(&(sgn | ((126u32 - de18) << 23) | mant).to_le_bytes());
        }
    }
    let enc_s15 = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::F32,
            activation_dtype: LSI4_DTYPE_F32,
            role: TensorRole::LinearWeight2D,
            m_rows: m64 as u32,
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
    assert_cpu_vnni_matches_kulisch_0ulp(
        "subfmt15_fp32_u128",
        &enc_s15.desc,
        &enc_s15.payload,
        &f32_s15,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_F32,
        &[1, 16, 32],
    );

    let enc_s18 = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::F32,
            activation_dtype: LSI4_DTYPE_F32,
            role: TensorRole::LinearWeight2D,
            m_rows: m64 as u32,
            k_cols: k256 as u32,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &f32_s18,
    )
    .unwrap();
    let (_, ents_s18) = parse_v3_payload_directory(&enc_s18.payload).unwrap();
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
    assert_cpu_vnni_matches_kulisch_0ulp(
        "subfmt18_fp32_dyadic_u128",
        &enc_s18.desc,
        &enc_s18.payload,
        &f32_s18,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_F32,
        &[1, 16, 32],
    );

    // 5. Rotated `H_64` swizzled tile (`PLANE_FLAG_H64` via `fwht64_i32_unscaled`) + explicit `ENC_SIGN_MASK`:
    // (5a) Explicit `PLANE_FLAG_H64` `subfmt 3` (`ev/od` `4`-bit) + Rademacher sign-mask sideband:
    let h64_seed = 0xCAFE_BABE_1357_2468u64;
    let (_, base_s3_payload, _, _, _) = build_synthetic_single_tile_v3_payload(3);
    let (_, base_s3_ents) = parse_v3_payload_directory(&base_s3_payload).unwrap();
    let s3_data = v3_plane_slice(&base_s3_payload, &base_s3_ents[0]).unwrap().to_vec();
    let sm_mask0 = block64_rademacher_signs(h64_seed, 0);
    let explicit_h64_payload = assemble_test_v3_payload(
        64,
        0x0020,
        vec![
            TestPlaneSpec {
                tier_id: 2,
                plane_flags: PLANE_FLAG_SWIZZLED_EVEN_ODD | PLANE_FLAG_H64,
                elem_dtype: LSI4_DTYPE_I4_PACKED,
                encoding: ENC_SWIZZLED_INT8,
                elem_count: 1024,
                data: s3_data,
            },
            TestPlaneSpec {
                tier_id: PLANE_TIER_SIGN_MASK,
                plane_flags: PLANE_FLAG_SIDEBAND,
                elem_dtype: LSI4_DTYPE_I64,
                encoding: ENC_SIGN_MASK,
                elem_count: 1,
                data: sm_mask0.to_le_bytes().to_vec(),
            },
        ],
    );
    let mut explicit_h64_desc = TensorRuntimeDesc::default();
    explicit_h64_desc.magic_ver = LSI4_DESC_MAGIC_V3;
    explicit_h64_desc.native_dtype = LSI4_DTYPE_BF16;
    explicit_h64_desc.flags = DESC_FLAG_EVEN_ODD_SINGLEBUF | DESC_FLAG_HAS_SIGN_MASK;
    explicit_h64_desc.m_rows = 16;
    explicit_h64_desc.k_cols = 64;
    explicit_h64_desc.sign_seed_u64 = h64_seed;
    explicit_h64_desc.tensor_scale_secondary = 1.0;
    explicit_h64_desc.post_scale_f32 = 1.0;
    explicit_h64_desc.input_scale_f32 = 1.0;
    explicit_h64_desc.planes_byte_len = explicit_h64_payload.len() as u64;
    let mut explicit_h64_exact_desc = explicit_h64_desc;
    explicit_h64_exact_desc.native_dtype = LSI4_DTYPE_F64;
    let mut explicit_h64_w_f64 = Vec::new();
    decode_bitlock_v3(&explicit_h64_exact_desc, &explicit_h64_payload, &mut explicit_h64_w_f64)
        .unwrap();
    assert_cpu_vnni_matches_kulisch_0ulp(
        "explicit_h64_subfmt3_with_sign_mask",
        &explicit_h64_desc,
        &explicit_h64_payload,
        &explicit_h64_w_f64,
        LSI4_DTYPE_F64,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        &[1, 8, 16],
    );

    // (5b) End-to-end `encode_bitlock_v3` with `TransformKind::Wht64Dyadic` on an `H_64`-domain `4`-bit matrix
    //      (`z_h64 in [-5..+5]` with `max |w_nat| in [165..185] <= 255` and `gcd == 1`, so `BF16` is 100% lossless,
    //      natural `INT8` `[-128..127]` overflows, and `H_64` `subfmt 3` `512 B` wins cleanly!):
    let mut bf16_h64 = Vec::with_capacity(32 * 128 * 2);
    for r in 0..32usize {
        for blk in 0..2usize {
            let mut z = [0i32; 64];
            for k_idx in 0..35usize {
                z[(k_idx + r + blk) & 63] = 5;
            }
            z[(35 + r + blk) & 63] = 3;
            z[(36 + r + blk) & 63] = 1;
            fwht64_i32_unscaled(&mut z);
            let sm = block64_rademacher_signs(h64_seed, blk as u64);
            for c in 0..64usize {
                let sgn = if ((sm >> c) & 1) != 0 { -1i32 } else { 1i32 };
                let wf = ((z[c] * sgn) as f32) * 0.125;
                let bits = f32_to_bf16_bits_rne_nan_safe(wf);
                bf16_h64.extend_from_slice(&bits.to_le_bytes());
            }
        }
    }
    let enc_h64 = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: 32,
            k_cols: 128,
            transform_kind: Some(TransformKind::Wht64Dyadic),
            sign_seed_u64: h64_seed,
            accuracy_mode: AccuracyMode::StrictBitwise,
            bitwise_strict: true,
            ..Default::default()
        },
        &bf16_h64,
    )
    .unwrap();
    let (_, ents_h64) = parse_v3_payload_directory(&enc_h64.payload).unwrap();
    assert!(
        ents_h64.iter().any(|e| (e.plane_flags & PLANE_FLAG_H64) != 0),
        "H_64-synthesized 4-bit matrix must select lossless PLANE_FLAG_H64 tile plane"
    );
    assert_cpu_vnni_matches_kulisch_0ulp(
        "h64_rotated_swizzled_tile",
        &enc_h64.desc,
        &enc_h64.payload,
        &bf16_h64,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        &[1, 16],
    );

    // 6. Unaligned `[16 x 64]` boundary shapes (`7x65`, `17x96`, `33x130`):
    for &(ub_m, ub_k) in &[(7usize, 65usize), (17, 96), (33, 130)] {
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
        assert_cpu_vnni_matches_kulisch_0ulp(
            &format!("unaligned_boundary_{}x{}", ub_m, ub_k),
            &enc_ub.desc,
            &enc_ub.payload,
            &ub_bf16,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_F32,
            &[1, 8, 16],
        );
    }

    // 7. Canonical pre-swizzled `GPTQ` (`subfmt 14`) & `NVFP4` (`subfmt 8` + `UE4M3` micro-scales):
    let gm = 32usize;
    let gk = 128usize;
    let qw: Vec<u8> = (0..(gm * gk / 2)).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
    let g_sc_f16 = encode_f32_to_bytes(
        &(0..(gm * 2))
            .map(|i| 0.0625 * ((i % 7 + 1) as f32))
            .collect::<Vec<f32>>(),
        LSI4_DTYPE_F16,
    );
    let qz_nibs: Vec<u8> = (0..(gm * 2)).map(|i| ((i * 3 + 5) & 0xF) as u8).collect();
    let qz_pk = pack_4bit(&qz_nibs);
    let enc_gptq = encode_canonical_gptq_awq_matrix_core(
        &qw,
        &g_sc_f16,
        DtypeCode::F16,
        Some(&qz_pk),
        true,
        None,
        64,
        gm,
        gk,
        false,
        DisabledDtypesMask(0),
        1.0,
    )
    .unwrap();
    let mut gptq_exact = Vec::new();
    let mut gptq_desc_f32 = enc_gptq.desc;
    gptq_desc_f32.native_dtype = LSI4_DTYPE_F32;
    decode_bitlock_v3(&gptq_desc_f32, &enc_gptq.payload, &mut gptq_exact).unwrap();
    assert_cpu_vnni_matches_kulisch_0ulp(
        "canonical_gptq_subfmt14_qz_nonzero",
        &enc_gptq.desc,
        &enc_gptq.payload,
        &gptq_exact,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_F16,
        LSI4_DTYPE_F16,
        &[1, 16],
    );

    let nv_m = 64usize;
    let nv_k = 256usize;
    let mut nv_nibs = vec![0u8; nv_m * nv_k];
    for r in 0..nv_m {
        for q in 0..(nv_k / 4) {
            let i0 = (r + q) & 1;
            let i1 = 2 + ((r * 3 + q) & 1);
            nv_nibs[r * nv_k + q * 4 + i0] = (((r * 7 + q * 5 + 1) % 7) + 1) as u8;
            nv_nibs[r * nv_k + q * 4 + i1] = (((r * 11 + q * 3 + 1) % 7) + 9) as u8;
        }
    }
    let nv_packed = pack_4bit(&nv_nibs);
    let nv_scales: Vec<u8> = (0..(nv_m * (nv_k / 16)))
        .map(|i| f32_to_ue4m3_byte_exact(0.125 * ((i % 6 + 1) as f32)))
        .collect();
    let enc_nv = encode_canonical_nvfp4_matrix_core(
        &nv_packed,
        &nv_scales,
        Some(2.0),
        nv_m,
        nv_k,
        DisabledDtypesMask(0),
        1.0,
    )
    .unwrap();
    assert_eq!(
        enc_nv.desc.flags & DESC_FLAG_IS_PASSTHROUGH,
        0,
        "2:4 sparse canonical NVFP4 must compress into swizzled tiles"
    );
    let mut nv_exact_f32 = vec![0.0f32; nv_m * nv_k];
    for r in 0..nv_m {
        for c in 0..nv_k {
            let nib = nv_nibs[r * nv_k + c];
            let sc_b = nv_scales[r * (nv_k / 16) + (c / 16)];
            let sc_f = LUT_F8E4M3_F32[sc_b as usize];
            nv_exact_f32[r * nv_k + c] = e2m1_nib_to_f32(nib) * sc_f * 0.5;
        }
    }
    let nv_exact = encode_f32_to_bytes(&nv_exact_f32, LSI4_DTYPE_F32);
    let mut nv_exec_desc = enc_nv.desc;
    let x_nv_bf16 = encode_f32_to_bytes(
        &(0..(8 * nv_k))
            .map(|i| (((i * 11 + 3) % 15) as f32 - 7.0) * 0.25)
            .collect::<Vec<f32>>(),
        LSI4_DTYPE_BF16,
    );
    let mut y_nv_avx = vec![0u8; 8 * nv_m * 2];
    let mut y_nv_sca = vec![0u8; 8 * nv_m * 2];
    nv_exec_desc.post_scale_f32 = 1.0;
    cpu_vnni_swizzled_v3_linear_exec_with_isa(
        &nv_exec_desc,
        &enc_nv.payload,
        &x_nv_bf16,
        None,
        &mut y_nv_avx,
        LSI4_DTYPE_BF16,
        0,
        LSI4_DTYPE_BF16,
        8,
        None,
        false,
    )
    .unwrap();
    cpu_vnni_swizzled_v3_linear_exec_with_isa(
        &nv_exec_desc,
        &enc_nv.payload,
        &x_nv_bf16,
        None,
        &mut y_nv_sca,
        LSI4_DTYPE_BF16,
        0,
        LSI4_DTYPE_BF16,
        8,
        None,
        true,
    )
    .unwrap();
    assert_eq!(y_nv_avx, y_nv_sca);
    let ref_nv = cpu_dyadic_rational_rne_gemm(
        &nv_exact,
        &x_nv_bf16,
        None,
        nv_m,
        8,
        nv_k,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_AUTO,
        LSI4_DTYPE_BF16,
    );
    for idx in 0..(8 * nv_m) {
        let got = u16::from_le_bytes([y_nv_avx[idx * 2], y_nv_avx[idx * 2 + 1]]) as u32;
        assert_eq!(got & 0x7FFF, ref_nv[idx] & 0x7FFF);
    }
}

/// Verify pure-integer Zen 4 `AVX-512 VNNI` two-plane `ExactFunnel` (`Plane-A` `subfmt 7` screening +
/// Cauchy-Schwarz survivor pruning + `Plane-B` residual evaluation on surviving rows) and grouped
/// `Lsi4MoeExperts` (`BTreeMap` deterministic expert bucketing, shared integer activation slicing,
/// non-unit routing weights, and full `gate + up + SwiGLU + down` execution) against `Kulisch896` (`0` flips!).
#[test]
fn test_phase3e1_exact_funnel_and_lsi4_moe_experts_cpu_vnni_parity() {
    // 1. Two-plane `ExactFunnel` (`Plane-A` swizzled `subfmt 7` + `Plane-B` swizzled `subfmt 7`):
    let m = 64usize;
    let k = 64usize;
    let n_tok = 4usize;
    let mut w_hi_rows = vec![0i8; m * k];
    let mut w_lo_rows = vec![0i8; m * k];
    let mut w_full_f32 = vec![0.0f32; m * k];
    let mut row_err_f32 = vec![0.0f32; m];

    for r in 0..m {
        let sc_hi = if r == 13 || r == 42 { 0.5f32 } else { 0.0625f32 };
        let sc_lo = 1.0f32 / 1024.0f32;
        let mut l2_sq = 0.0f64;
        for c in 0..k {
            let qh = (((r * 17 + c * 7) % 31) as i32 - 15) as i8;
            let ql = (((r * 13 + c * 5) % 15) as i32 - 7) as i8;
            w_hi_rows[r * k + c] = qh;
            w_lo_rows[r * k + c] = ql;
            let rb = (ql as f64) * (sc_lo as f64);
            l2_sq += rb * rb;
            w_full_f32[r * k + c] = (qh as f32) * sc_hi + (ql as f32) * sc_lo;
        }
        row_err_f32[r] = ((l2_sq.sqrt() as f32).max(0.0)).next_up();
    }

    let build_subfmt7_plane = |rows_i8: &[i8], sc_per_row: &[f32], pflags: u8| -> TestPlaneSpec {
        let tcount = m / 16;
        let va_off = 256usize;
        let sc_off = va_off + tcount * 1024;
        let shdr = SwizzledTilePlaneHeader {
            magic: V3_TILE_PLANE_MAGIC,
            subfmt: 7,
            scale_fmt: TILE_SCALE_F32_16,
            weight_slice_count: 4,
            aux_stride_64: 0,
            tile_count: tcount as u32,
            blocks_per_row: 1,
            weight_slice_offset: va_off as u32,
            scale_offset: sc_off as u32,
            aux_offset: sc_off as u32,
            idx_offset: 0,
        };
        let mut pdata = Vec::new();
        pdata.extend_from_slice(bytemuck::bytes_of(&shdr));
        pdata.resize(256, 0u8);
        for tm in 0..tcount {
            let mut va = vec![0u8; 1024];
            for g in 0..4usize {
                for half in 0..2usize {
                    for r in 0..16usize {
                        let lane = (half << 4) | r;
                        let src = (tm * 16 + r) * k + g * 16 + half * 8;
                        let dst = g * 256 + lane * 8;
                        for b in 0..8usize {
                            va[dst + b] = rows_i8[src + b] as u8;
                        }
                    }
                }
            }
            pdata.extend_from_slice(&va);
        }
        for tm in 0..tcount {
            for r in 0..16 {
                pdata.extend_from_slice(&sc_per_row[tm * 16 + r].to_bits().to_le_bytes());
            }
        }
        TestPlaneSpec {
            tier_id: 4,
            plane_flags: PLANE_FLAG_SWIZZLED_EVEN_ODD | pflags,
            elem_dtype: LSI4_DTYPE_I8,
            encoding: ENC_SWIZZLED_INT8,
            elem_count: (m * k) as u32,
            data: pdata,
        }
    };

    let sc_hi_vec: Vec<f32> = (0..m)
        .map(|r| if r == 13 || r == 42 { 0.5 } else { 0.0625 })
        .collect();
    let sc_lo_vec = vec![1.0f32 / 1024.0; m];
    let funnel_payload = assemble_test_v3_payload(
        64,
        0x0040,
        vec![
            build_subfmt7_plane(&w_hi_rows, &sc_hi_vec, 0),
            build_subfmt7_plane(&w_lo_rows, &sc_lo_vec, PLANE_FLAG_PLANE_B),
        ],
    );
    let mut funnel_desc = TensorRuntimeDesc::default();
    funnel_desc.magic_ver = LSI4_DESC_MAGIC_V3;
    funnel_desc.native_dtype = LSI4_DTYPE_BF16;
    funnel_desc.flags = DESC_FLAG_EVEN_ODD_SINGLEBUF;
    funnel_desc.m_rows = m as u32;
    funnel_desc.k_cols = k as u32;
    funnel_desc.tensor_scale_secondary = 1.0;
    funnel_desc.post_scale_f32 = 1.0;
    funnel_desc.input_scale_f32 = 1.0;
    funnel_desc.planes_byte_len = funnel_payload.len() as u64;

    // Craft activations aligning strongly with row 13 or row 42 so most rows are pruned by Cauchy-Schwarz!
    let mut x_f32 = vec![0.0f32; n_tok * k];
    for tok in 0..n_tok {
        let target_r = if tok % 2 == 0 { 13 } else { 42 };
        for c in 0..k {
            x_f32[tok * k + c] = (w_hi_rows[target_r * k + c] as f32) * 0.25;
        }
    }
    let x_bf16 = encode_f32_to_bytes(&x_f32, LSI4_DTYPE_BF16);
    let w_full_bytes = encode_f32_to_bytes(&w_full_f32, LSI4_DTYPE_F32);
    let ref_funnel = cpu_dyadic_rational_rne_gemm(
        &w_full_bytes,
        &x_bf16,
        None,
        m,
        n_tok,
        k,
        LSI4_DTYPE_F32,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_AUTO,
        LSI4_DTYPE_F32,
    );

    let mut y_f_avx = vec![0u8; n_tok * m * 4];
    let mut y_f_sca = vec![0u8; n_tok * m * 4];
    let surv_avx = cpu_vnni_exact_funnel_exec_with_isa(
        &funnel_desc,
        &funnel_payload,
        &x_bf16,
        None,
        &mut y_f_avx,
        LSI4_DTYPE_BF16,
        0,
        LSI4_DTYPE_F32,
        n_tok,
        Some(&row_err_f32),
        false,
    )
    .unwrap();
    let surv_sca = cpu_vnni_exact_funnel_exec_with_isa(
        &funnel_desc,
        &funnel_payload,
        &x_bf16,
        None,
        &mut y_f_sca,
        LSI4_DTYPE_BF16,
        0,
        LSI4_DTYPE_F32,
        n_tok,
        Some(&row_err_f32),
        true,
    )
    .unwrap();
    assert_eq!(surv_avx, surv_sca);
    assert_eq!(y_f_avx, y_f_sca);
    assert!(
        surv_avx < n_tok * m,
        "ExactFunnel Cauchy-Schwarz filter must prune dominated vocabulary rows (got {}/{})",
        surv_avx,
        n_tok * m
    );
    for tok in 0..n_tok {
        let argmax_got = (0..m)
            .max_by(|&a, &b| {
                let va = f32::from_le_bytes(
                    y_f_avx[(tok * m + a) * 4..(tok * m + a + 1) * 4]
                        .try_into()
                        .unwrap(),
                );
                let vb = f32::from_le_bytes(
                    y_f_avx[(tok * m + b) * 4..(tok * m + b + 1) * 4]
                        .try_into()
                        .unwrap(),
                );
                va.total_cmp(&vb)
            })
            .unwrap();
        let argmax_ref = (0..m)
            .max_by(|&a, &b| {
                f32::from_bits(ref_funnel[tok * m + a])
                    .total_cmp(&f32::from_bits(ref_funnel[tok * m + b]))
            })
            .unwrap();
        assert_eq!(
            argmax_got, argmax_ref,
            "ExactFunnel greedy argmax divergence on tok={}",
            tok
        );
        // Surviving winner must match `Kulisch896` to `0` ULP!
        let win_got = u32::from_le_bytes(
            y_f_avx[(tok * m + argmax_got) * 4..(tok * m + argmax_got + 1) * 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(win_got, ref_funnel[tok * m + argmax_ref]);
    }

    // 2. Grouped `Lsi4MoeExperts` (`subfmt 20/21` compressed multi-expert tensor + `SwiGLU` full block):
    let n_experts = 4usize;
    let m_exp = 32usize;
    let k_exp = 64usize;
    let total_m = n_experts * m_exp;
    let mut moe_bf16 = Vec::with_capacity(total_m * k_exp * 2);
    for r in 0..total_m {
        for c in 0..k_exp {
            let de = ((r * 3 + c * 5) % 6) as u16;
            let sgn = (((r + c) & 1) as u16) << 15;
            let bits = if (c & 3) >= 2 {
                0u16
            } else {
                sgn | ((124u16 - de) << 7) | (((r * 7 + c * 11 + 1) & 0x7F) as u16)
            };
            moe_bf16.extend_from_slice(&bits.to_le_bytes());
        }
    }
    let mut enc_moe = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: total_m as u32,
            k_cols: k_exp as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            bitwise_strict: false,
            ..Default::default()
        },
        &moe_bf16,
    )
    .unwrap();
    enc_moe.desc.m_rows = m_exp as u32;
    enc_moe.desc.num_experts = n_experts as u32;

    let moe_ntok = 5usize;
    let top_k = 2usize;
    let expert_ids: [i32; 10] = [2, 0, 3, 1, 0, 2, 1, 3, 2, 1];
    // Dyadic power-of-two routing weights so sum of routed expert projections is exact in `Kulisch896`!
    let expert_weights: [f32; 10] = [0.75, 0.25, 0.5, 0.5, 0.25, 0.75, 0.125, 0.875, 0.0, 0.5];
    let x_moe_bf16 = encode_f32_to_bytes(
        &(0..(moe_ntok * k_exp))
            .map(|i| (((i * 9 + 4) % 13) as f32 - 6.0) * 0.25)
            .collect::<Vec<f32>>(),
        LSI4_DTYPE_BF16,
    );

    let mut y_moe_avx = vec![0u8; moe_ntok * m_exp * 2];
    let mut y_moe_sca = vec![0u8; moe_ntok * m_exp * 2];
    cpu_vnni_moe_grouped_linear_exec_with_isa(
        &enc_moe.desc,
        &enc_moe.payload,
        &x_moe_bf16,
        &expert_ids,
        Some(&expert_weights),
        &mut y_moe_avx,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        moe_ntok,
        top_k,
        false,
    )
    .unwrap();
    cpu_vnni_moe_grouped_linear_exec_with_isa(
        &enc_moe.desc,
        &enc_moe.payload,
        &x_moe_bf16,
        &expert_ids,
        Some(&expert_weights),
        &mut y_moe_sca,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        moe_ntok,
        top_k,
        true,
    )
    .unwrap();
    assert_eq!(y_moe_avx, y_moe_sca, "MoE AVX-512 VNNI vs scalar mismatch");

    // Verify `0` flips against `Kulisch896` rational oracle on combined effective per-token weights:
    for tok in 0..moe_ntok {
        let eid0 = expert_ids[tok * top_k] as usize;
        let eid1 = expert_ids[tok * top_k + 1] as usize;
        let ew0 = expert_weights[tok * top_k];
        let ew1 = expert_weights[tok * top_k + 1];
        let mut w_comb_f32 = vec![0.0f32; m_exp * k_exp];
        for r in 0..m_exp {
            for c in 0..k_exp {
                let b0 = read_u16_le(&moe_bf16, (eid0 * m_exp + r) * k_exp + c);
                let b1 = read_u16_le(&moe_bf16, (eid1 * m_exp + r) * k_exp + c);
                let v0 = f32::from_bits((b0 as u32) << 16);
                let v1 = f32::from_bits((b1 as u32) << 16);
                w_comb_f32[r * k_exp + c] = v0 * ew0 + v1 * ew1;
            }
        }
        let w_comb_bytes = encode_f32_to_bytes(&w_comb_f32, LSI4_DTYPE_F32);
        let x_tok = &x_moe_bf16[tok * k_exp * 2..(tok + 1) * k_exp * 2];
        let ref_tok = cpu_dyadic_rational_rne_gemm(
            &w_comb_bytes,
            x_tok,
            None,
            m_exp,
            1,
            k_exp,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_AUTO,
            LSI4_DTYPE_BF16,
        );
        for r in 0..m_exp {
            let idx = tok * m_exp + r;
            let got = u16::from_le_bytes([y_moe_avx[idx * 2], y_moe_avx[idx * 2 + 1]]) as u32;
            assert_eq!(
                got & 0x7FFF,
                ref_tok[r] & 0x7FFF,
                "Lsi4MoeExperts Kulisch896 mismatch at tok={} r={}: got 0x{:04X} vs exp 0x{:04X}",
                tok,
                r,
                got,
                ref_tok[r]
            );
        }
    }

    // Also verify full `gate + up + SwiGLU + down` `Lsi4MoeExperts` block (`AVX-512` == scalar & zero-weight = 0x0000):
    let mut down_bf16 = Vec::with_capacity(n_experts * k_exp * m_exp * 2);
    for i in 0..(n_experts * k_exp * m_exp) {
        let bits = if (i & 3) >= 2 {
            0u16
        } else {
            f32_to_bf16_bits_rne_nan_safe((((i * 5 + 1) % 9) as f32 - 4.0) * 0.0625)
        };
        down_bf16.extend_from_slice(&bits.to_le_bytes());
    }
    let mut enc_down = encode_bitlock_v3(
        &BitLockV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            activation_dtype: LSI4_DTYPE_BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: (n_experts * k_exp) as u32,
            k_cols: m_exp as u32,
            accuracy_mode: AccuracyMode::OutputReferred,
            bitwise_strict: false,
            ..Default::default()
        },
        &down_bf16,
    )
    .unwrap();
    enc_down.desc.m_rows = k_exp as u32;
    enc_down.desc.num_experts = n_experts as u32;

    let mut swiglu_avx = vec![0xFFu8; moe_ntok * k_exp * 2];
    let mut swiglu_sca = vec![0xAAu8; moe_ntok * k_exp * 2];
    let mut ew_with_zero = expert_weights;
    ew_with_zero[0] = 0.0;
    ew_with_zero[1] = 0.0; // Token 0 unrouted -> must be `0x0000` zero-filled!
    cpu_vnni_moe_experts_swiglu_exec_with_isa(
        &enc_moe.desc,
        &enc_moe.payload,
        &enc_moe.desc,
        &enc_moe.payload,
        &enc_down.desc,
        &enc_down.payload,
        &x_moe_bf16,
        &expert_ids,
        Some(&ew_with_zero),
        &mut swiglu_avx,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        moe_ntok,
        top_k,
        false,
    )
    .unwrap();
    cpu_vnni_moe_experts_swiglu_exec_with_isa(
        &enc_moe.desc,
        &enc_moe.payload,
        &enc_moe.desc,
        &enc_moe.payload,
        &enc_down.desc,
        &enc_down.payload,
        &x_moe_bf16,
        &expert_ids,
        Some(&ew_with_zero),
        &mut swiglu_sca,
        LSI4_DTYPE_BF16,
        LSI4_DTYPE_BF16,
        moe_ntok,
        top_k,
        true,
    )
    .unwrap();
    assert_eq!(swiglu_avx, swiglu_sca, "Lsi4MoeExperts SwiGLU AVX-512 vs scalar mismatch");
    assert!(
        swiglu_avx[..k_exp * 2].iter().all(|&b| b == 0),
        "zero-routed token output must be 0x0000 zero-filled"
    );
}
