// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Modular runtime-kernel parity test suite (`engine/tests/runtime_parity/`) organized in
//! top-to-bottom chronological execution order from foundational C Application Binary Interface
//! (`C-ABI`) layout checks through multi-backend linear, embedding, Mixture-of-Experts, and
//! device-to-device Matrix-Core execution telemetry.
//!
//! Submodules (in execution order):
//! 1. `abi_and_cpu_vnni`: 64/32/96-byte C Application Binary Interface (`C-ABI`) struct layouts,
//!    512-bit Advanced Vector Extensions Vector Neural Network Instructions (`AVX-512 VNNI`) CPU
//!    dot-product parity, and IEEE-754 16-bit half-precision (`F16`) vs 16-bit brain floating-point
//!    (`BF16`) non-aliasing.
//! 2. `multi_dtype_and_h64`: Arbitrary unaligned `(M, N, K)` shapes across all floating-point and
//!    group-quantized formats, 64-point Walsh-Hadamard (`H_64`) online activation transforms,
//!    `ExactFunnel` Plane-B residual gating, and per-type `--disable-*` fallback filters.
//! 3. `moe_and_device_streams`: Mixture-of-Experts (`MoE`) grouped execution, GPU video memory
//!    (`VRAM`) chunk streaming, live HIP device-pointer zero-copy, companion scales/zero-points,
//!    and asynchronous non-blocking HIP streams.
//! 4. `model_handles_and_block64`: `Lsi4ModelHandle` C-ABI loading across `.safetensors` and
//!    `.lsi4` (versions 0.2 and 0.3), 4-bit group-quantized (`GPTQ`) and 4-bit micro-scaled float
//!    (`NVFP4`) companion bindings, address-reuse (`ABA`) GPU cache invalidation, and 64-element
//!    compact integer delta blocks.
//! 5. `exp_delta_and_exact_funnel`: Zero-divergence leading-zero exponent-delta (`ENC_BAOST4_CLZ_KB1`)
//!    and two-plane `ExactFunnel` (`ENC_SPLIT3_BF16`) execution across CPU and GPU video memory
//!    with zero unit-in-the-last-place (`0.0-ULP`) top-1 logit preservation.
//! 6. `hipblaslt_wmma_and_telemetry`: Parallel 64-bit floating-point (`F64`) execution, multi-chunk
//!    GPU `ExactFunnel`, Wave Matrix Multiply-Accumulate (`WMMA`) native data-type fast paths,
//!    and zero-host-synchronization activation-cache telemetry.
//!
//! Used by: `engine/tests/runtime_kernel_parity.rs` (Cargo integration test target `runtime_kernel_parity`).
//! Calls: Declares submodules `abi_and_cpu_vnni`, `multi_dtype_and_h64`, `moe_and_device_streams`,
//! `model_handles_and_block64`, `exp_delta_and_exact_funnel`, and `hipblaslt_wmma_and_telemetry`.

pub mod abi_and_cpu_vnni;
pub mod multi_dtype_and_h64;
pub mod moe_and_device_streams;
pub mod model_handles_and_block64;
pub mod exp_delta_and_exact_funnel;
pub mod hipblaslt_wmma_and_telemetry;
