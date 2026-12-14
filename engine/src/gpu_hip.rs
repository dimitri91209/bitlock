// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Backward-compatible legacy import shim for the AMD ROCm Heterogeneous-Compute Interface for
//! Portability (`HIP`) GPU backend (`engine/src/gpu_hip.rs`).
//!
//! All driver Foreign Function Interface (`FFI`) bindings, embedded `.hsaco` binaries, device
//! buffers, stream-ordered scratchpads, `hipBLASLt` bridges, Matrix-Core kernel launchers, and
//! `GpuVerifyBackend` trait implementations live in `crate::backends::hip` and `crate::backends::traits`.
//!
//! Used by: `crate::lib`, `crate::runtime_exec`, `crate::runtime`, and `engine/tests/`.
//! Calls: Re-exports canonical `pub` and `pub(crate)` items from `crate::backends::hip`.

#[allow(unused_imports)]
pub(crate) use crate::backends::hip::HipApi;
pub use crate::backends::hip::{
    pure_compressed_gemm_enabled, ActCacheState, GpuLaunchTiming, GpuVerifyBackend,
    GpuWeightHandle, HipBackend, HipBlasLtAlgoKey, HipBlasLtApi, HipBlasLtCachedDescs,
    HipBlasLtMatmulAlgo, HipBlasLtMatmulHeuristicResult, HipBlasLtState, HipBuffer,
    HipLaunchTiming, HipMappedHostBuffer, HipMoeStreamWorkspace, HipNativeBf16Weights,
    HipNvfp4Weights, HipPointerAttributes, HipPtrKind, HipStreamExecWorkspace,
    HipFullBf16Weights, HipFunnelPlaneAWeights, HipWorkspace, FUNNEL_CALL_FILTER_ROW_RANGE,
    FUNNEL_CALL_INCLUDE_PLANE_B, FUNNEL_PASS2_N1_MAX_WGS, FUNNEL_PASS2_N1_ROWS_PER_WG,
    FUNNEL_PASS2_N1_WG_THREADS, FUNNEL_PASS3_N1_MAX_GRID_Y, HIPBLASLT_EPILOGUE_BIAS,
    HIPBLASLT_EPILOGUE_DEFAULT, HIPBLAS_COMPUTE_32F, HIPBLAS_COMPUTE_32I, HIPBLAS_OP_N,
    HIPBLAS_OP_T, HIPBLAS_STATUS_SUCCESS, HIP_R_16BF, HIP_R_16F, HIP_R_32F, HIP_R_32I,
    HIP_R_8F_E4M3, HIP_R_8F_E5M2, HIP_R_8I, HSACO_GFX1200, HSACO_GFX1201, HSACO_GFX942,
    HSACO_GFX950, MC_CALL_FAM_DIRECT, MC_CALL_FAM_DIRECT_FP32, MC_CALL_FAM_DYADIC,
    MC_CALL_FAM_DYADIC_FP32, MC_CALL_FAM_MASK, MC_CALL_FAM_SPARSE, MC_CALL_FAM_SPARSE_INT8,
    MC_CALL_FAM_SUB64_COMP, MC_CALL_FAM_SUB64_CSP, MC_CALL_FLAG_RAW_MODE,
    MC_CALL_NONTEMPORAL_WEIGHTS, MC_CALL_SPLITK_U128, MC_CALL_WRITE_SPLITK_PART,
    MOE_BUCKET_SKIP_NATIVE_HIPBLASLT, MOE_BUCKET_SLICE_INPUT_ACTS, MOE_DOWN_ACCUMULATE_PARTIAL,
    MOE_DOWN_ACT_INDEXED_BY_TOKEN, MOE_DOWN_PROJ_SEL_SHIFT, MOE_FAM_IDX_BF16_FAST,
    MOE_FAM_IDX_FP16_FAST, MOE_FAST_INLINE_NAT_CSR, ResidentWeightGuard,
};
