// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! AMD ROCm Heterogeneous-Compute Interface for Portability (`HIP`) GPU execution backend
//! (`engine/src/backends/hip/`).
//!
//! Submodules are arranged in strict chronological execution order:
//! 1. `driver_ffi`: Dynamic `libamdhip64.so` Foreign Function Interface (`FFI`), embedded `.hsaco`
//!    ELF binaries (`gfx1201`, `gfx1200`, `gfx942`, `gfx950`), KFD discovery, and hardware `HipEvent`s.
//! 2. `device_buffer`: Persistent typed Video Random-Access Memory (`VRAM`) `HipBuffer<T>` and
//!    uploaded weight handles implementing `crate::backends::traits::GpuWeightHandle`.
//! 3. `stream_workspace`: Reusable benchmark `HipWorkspace` and per-`hipStream_t` `HipStreamExecWorkspace`
//!    + `ActCacheState` scratchpads.
//! 4. `hipblaslt_bridge`: Dynamic `libhipblaslt.so.1` FFI, Tensile algorithm heuristic cache, and
//!    `HipBlasLtState`.
//! 5. `kernel_launchers`: `HipBackend` initialization, asynchronous stream/memory helpers, RDNA 4 and
//!    CDNA Matrix-Core kernel launchers, and `GpuVerifyBackend` trait implementation.
//!
//! Used by: `crate::backends`, `crate::runtime`, `crate::verification`, and `crate::gpu_hip`.
//! Calls: Re-exports canonical items from `driver_ffi`, `device_buffer`, `stream_workspace`,
//! `hipblaslt_bridge`, `kernel_launchers`, and `crate::backends::traits`.

pub mod driver_ffi;
pub mod device_buffer;
pub mod stream_workspace;
pub mod hipblaslt_bridge;
pub mod kernel_launchers;

pub use crate::backends::traits::{
    BackboneBufSlice, GpuBackboneBackend, GpuLaunchTiming, GpuVerifyBackend, GpuWeightHandle,
};
pub use device_buffer::{
    HipBuffer, HipMappedHostBuffer, HipNativeBf16Weights, HipNvfp4Weights,
    HipFullBf16Weights, HipFunnelPlaneAWeights,
};
#[allow(unused_imports)]
pub(crate) use driver_ffi::HipApi;
pub use driver_ffi::{
    HipBackboneRecorder, HipCapturedGraph, HipPointerAttributes, HipPtrKind,
    FUNNEL_CALL_FILTER_ROW_RANGE, FUNNEL_CALL_INCLUDE_PLANE_B,
    FUNNEL_PASS2_N1_MAX_WGS, FUNNEL_PASS2_N1_ROWS_PER_WG, FUNNEL_PASS2_N1_WG_THREADS,
    FUNNEL_PASS3_N1_MAX_GRID_Y, HSACO_GFX1200, HSACO_GFX1201, HSACO_GFX942, HSACO_GFX950,
    MC_CALL_FAM_DIRECT, MC_CALL_FAM_DIRECT_FP32, MC_CALL_FAM_DYADIC, MC_CALL_FAM_DYADIC_FP32,
    MC_CALL_FAM_MASK, MC_CALL_FAM_SPARSE, MC_CALL_FAM_SPARSE_INT8, MC_CALL_FAM_SUB64_COMP,
    MC_CALL_FAM_SUB64_CSP, MC_CALL_FLAG_RAW_MODE, MC_CALL_NONTEMPORAL_WEIGHTS,
    MC_CALL_SPLITK_U128, MC_CALL_WRITE_SPLITK_PART, MOE_BUCKET_SKIP_NATIVE_HIPBLASLT,
    MOE_BUCKET_SLICE_INPUT_ACTS, MOE_DOWN_ACCUMULATE_PARTIAL, MOE_DOWN_ACT_INDEXED_BY_TOKEN,
    MOE_DOWN_PROJ_SEL_SHIFT, MOE_FAM_IDX_BF16_FAST, MOE_FAM_IDX_FP16_FAST,
    MOE_FAST_INLINE_NAT_CSR,
};
pub use hipblaslt_bridge::{
    pure_compressed_gemm_enabled, HipBlasLtAlgoKey, HipBlasLtApi, HipBlasLtCachedDescs,
    HipBlasLtMatmulAlgo, HipBlasLtMatmulHeuristicResult, HipBlasLtState, HIPBLASLT_EPILOGUE_BIAS,
    HIPBLASLT_EPILOGUE_DEFAULT, HIPBLAS_COMPUTE_32F, HIPBLAS_COMPUTE_32I, HIPBLAS_OP_N,
    HIPBLAS_OP_T, HIPBLAS_STATUS_SUCCESS, HIP_R_16BF, HIP_R_16F, HIP_R_32F, HIP_R_32I,
    HIP_R_8F_E4M3, HIP_R_8F_E5M2, HIP_R_8I,
};
pub use kernel_launchers::{HipBackend, HipMoeStreamWorkspace, ResidentWeightGuard};
pub use stream_workspace::{ActCacheState, HipLaunchTiming, HipStreamExecWorkspace, HipWorkspace};
