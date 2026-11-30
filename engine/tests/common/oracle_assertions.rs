// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Shared double-precision (`f64`) matrix-multiplication oracle and C-ABI struct offset assertions.
//!
//! Centralizes exact `f64` dot-product evaluation (`Y = X * W^T`) and byte-for-byte ABI layout checks
//! across `TensorRuntimeDesc` (`64 B`), `Lsi4RuntimeOpts` (`32 B`), `Lsi4AuxTensors` (`96 B`),
//! `V3PayloadHeader` (`8 B`), and `V3PlaneEntry` (`16 B`).
//!
//! Used by: `cli_and_abi_integration.rs`, `tcas_v3_codec_parity.rs`, and `runtime_parity/abi_and_cpu_vnni.rs`.
//! Calls: `std::mem::{align_of, offset_of, size_of}`, `lsi4::tops_cascade`, and `lsi4::runtime_exec`.

use lsi4::runtime_exec::{Lsi4AuxTensors, Lsi4RuntimeOpts};
use lsi4::tops_cascade::{
    TensorRuntimeDesc, V3PayloadHeader, V3PlaneEntry, LSI4_DESC_MAGIC_V3,
};
use std::mem::{align_of, offset_of, size_of};

/// Compute exact double-precision linear projection `Y[b, m] = sum_{c=0..k-1} X[b, c] * W[m, c]`
/// for row-major `x` (`[b, k]`) and row-major `w` (`[m, k]`).
///
/// Used by: `tcas_v3_codec_parity.rs` and `runtime_parity/*` output-referred accuracy gates.
/// Calls: None (exact sequential `f64` inner product).
pub fn matmul_f64_oracle(x: &[f64], w: &[f64], b: usize, m: usize, k: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; b * m];
    for row_x in 0..b {
        for row_w in 0..m {
            let mut acc = 0.0f64;
            for c in 0..k {
                acc += x[row_x * k + c] * w[row_w * k + c];
            }
            y[row_x * m + row_w] = acc;
        }
    }
    y
}

/// Assert all 20 field offsets, 8-byte alignment, and 64-byte size of `TensorRuntimeDesc`
/// matching `include/lsi4_runtime.h::Lsi4TensorRuntimeDesc` and `lsi4::common::gpu_abi_layout::TensorRuntimeDesc`.
///
/// Used by: `cli_and_abi_integration.rs`, `tcas_v3_codec_parity.rs`, and `runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `size_of`, `align_of`, `offset_of!`, `TensorRuntimeDesc::default`.
pub fn assert_tensor_runtime_desc_abi_64b() {
    assert_eq!(size_of::<TensorRuntimeDesc>(), 64);
    assert_eq!(align_of::<TensorRuntimeDesc>(), 8);
    assert_eq!(size_of::<lsi4::common::gpu_abi_layout::TensorRuntimeDesc>(), 64);
    assert_eq!(align_of::<lsi4::common::gpu_abi_layout::TensorRuntimeDesc>(), 8);
    assert_eq!(size_of::<V3PayloadHeader>(), 8);
    assert_eq!(size_of::<V3PlaneEntry>(), 16);

    assert_eq!(offset_of!(TensorRuntimeDesc, magic_ver), 0);
    assert_eq!(offset_of!(TensorRuntimeDesc, role), 4);
    assert_eq!(offset_of!(TensorRuntimeDesc, native_dtype), 5);
    assert_eq!(offset_of!(TensorRuntimeDesc, transform_kind), 6);
    assert_eq!(offset_of!(TensorRuntimeDesc, encoding_variant), 7);
    assert_eq!(offset_of!(TensorRuntimeDesc, accuracy_mode), 8);
    assert_eq!(offset_of!(TensorRuntimeDesc, residency_hint), 9);
    assert_eq!(offset_of!(TensorRuntimeDesc, flags), 10);
    assert_eq!(offset_of!(TensorRuntimeDesc, tier_mask), 12);
    assert_eq!(offset_of!(TensorRuntimeDesc, basis_flags), 13);
    assert_eq!(offset_of!(TensorRuntimeDesc, dispersion_mod_b), 14);
    assert_eq!(offset_of!(TensorRuntimeDesc, m_rows), 16);
    assert_eq!(offset_of!(TensorRuntimeDesc, k_cols), 20);
    assert_eq!(offset_of!(TensorRuntimeDesc, num_experts), 24);
    assert_eq!(offset_of!(TensorRuntimeDesc, disabled_dtypes_mask), 28);
    assert_eq!(offset_of!(TensorRuntimeDesc, sign_seed_u64), 32);
    assert_eq!(offset_of!(TensorRuntimeDesc, tensor_scale_s2), 40);
    assert_eq!(offset_of!(TensorRuntimeDesc, post_scale_f32), 44);
    assert_eq!(offset_of!(TensorRuntimeDesc, input_scale_f32), 48);
    assert_eq!(offset_of!(TensorRuntimeDesc, downstream_alpha_f32), 52);
    assert_eq!(offset_of!(TensorRuntimeDesc, planes_byte_len), 56);

    let d = TensorRuntimeDesc::default();
    assert_eq!(d.magic_ver, LSI4_DESC_MAGIC_V3);
}

/// Assert sizes and critical field offsets of `Lsi4RuntimeOpts` (`32 B`) and `Lsi4AuxTensors` (`96 B`).
///
/// Used by: `runtime_parity/abi_and_cpu_vnni.rs`.
/// Calls: `size_of`, `offset_of!`.
pub fn assert_runtime_opts_and_aux_abi() {
    assert_eq!(size_of::<Lsi4RuntimeOpts>(), 32);
    assert_eq!(size_of::<Lsi4AuxTensors>(), 96);
    assert_eq!(offset_of!(Lsi4AuxTensors, weight_scale_ptr), 24);
    assert_eq!(offset_of!(Lsi4AuxTensors, bias_ptr), 64);
    assert_eq!(offset_of!(Lsi4AuxTensors, scale_inv_block_n), 88);
}
