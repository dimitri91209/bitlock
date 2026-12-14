// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Shared GPU backend upload, kernel-execution, dimension-validation, and benchmark-timing traits
//! (`engine/src/backends/traits.rs`).
//!
//! Centralizes the stage-timing record (`GpuLaunchTiming`), persistent device weight-buffer query
//! (`GpuWeightHandle`), matrix dimension/slice bounds validators (`validate_*_upload_dims`), and
//! generic verification/benchmark interface (`GpuVerifyBackend`) so AMD ROCm Heterogeneous-Compute
//! Interface for Portability (`HIP`, `backends::hip`) and vendor-neutral Vulkan `1.3+` / SPIR-V
//! `1.6` (`backends::vulkan`) share one canonical implementation of all 18 single-shot,
//! workspace-managed, and paired `GEMV`/`GEMM` benchmark wrappers without copy-paste duplication.
//!
//! Used by: `crate::backends`, `crate::backends::hip`, `crate::backends::vulkan`,
//! `crate::gpu_hip`, `crate::gpu_vulkan`, and `crate::verification`.
//! Calls: Imports packed CPU-prepared buffer containers from `crate::codec`.

use crate::codec::{
    DirectNvfp4Matrix, GpuDequantBuffersBf16, GpuDequantBuffersF32, GpuGemmBuffers,
    FullBf16GpuBuffers, ExactFunnelMatrix,
};

/// Host-to-Device (`H2D`) transfer, GPU kernel execution, and Device-to-Host (`D2H`) readback
/// elapsed durations measured in milliseconds.
///
/// Exactness: Stores IEEE-754 64-bit floating-point millisecond durations directly from hardware
/// event timers (`hipEventElapsedTime` on AMD HIP) or calibrated GPU hardware timestamp queries
/// (`VkQueryPool` `VK_QUERY_TYPE_TIMESTAMP` on Vulkan) with zero intermediate rounding.
///
/// Used by: `GpuVerifyBackend`, `HipBackend`, `VulkanBackend`, and `crate::verification`.
/// Calls: None (plain value struct).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GpuLaunchTiming {
    /// Host-to-Device (`H2D`) Direct Memory Access (`DMA`) upload duration in milliseconds.
    pub h2d_ms: f64,
    /// Mean single-iteration GPU compute kernel execution duration in milliseconds.
    pub kernel_ms: f64,
    /// Device-to-Host (`D2H`) Direct Memory Access (`DMA`) readback duration in milliseconds.
    pub d2h_ms: f64,
}

/// Common metadata accessor implemented by persistent GPU weight-buffer handles on both HIP and Vulkan.
///
/// Exactness: Reports the exact Video Random-Access Memory (`VRAM`) byte footprint of all device
/// buffers owned by the weight handle so compression ratios and effective memory-bandwidth metrics
/// (`effective_gbps`) never drift from actual device allocations.
///
/// Used by: `GpuVerifyBackend` default paired benchmark methods and `crate::verification`.
/// Calls: Concrete field accessors on `Hip*Weights` and `Vulkan*Weights`.
pub trait GpuWeightHandle {
    /// Return total Video Random-Access Memory (`VRAM`) bytes occupied by this uploaded weight set.
    ///
    /// Used by: `GpuVerifyBackend::bench_nvfp4_pair` and `GpuVerifyBackend::bench_full_bf16`.
    /// Calls: None.
    fn vram_bytes(&self) -> usize;

    /// Return the initial Host-to-Device (`H2D`) upload duration in milliseconds.
    ///
    /// Used by: Callers inspecting one-time weight upload cost.
    /// Calls: None.
    fn h2d_ms(&self) -> f64;
}

/// Validate matrix dimensions and packed buffer lengths before uploading 4-bit micro-scaled
/// floating-point (`NVFP4`) weights and unsigned 8-bit (`UE4M3`) block scales to a GPU backend.
///
/// Exactness: Requires `m > 0`, `k > 0`, and `k % 16 == 0` because every `NVFP4` micro-block spans
/// 16 contiguous reduction-axis elements (`2` `u32` words of 8 nibbles each + `1` `UE4M3` byte).
///
/// Used by: `HipBackend::upload_nvfp4_weights` and `VulkanBackend::upload_nvfp4_weights`.
/// Calls: Standard integer arithmetic (`div_ceil`).
pub fn validate_nvfp4_upload_dims(
    w_nvfp4_u32: &[u32],
    w_scale_e4m3_pk: &[u32],
    m: usize,
    k: usize,
) -> Result<(), String> {
    if m == 0 || k == 0 || k % 16 != 0 {
        return Err(format!(
            "nvfp4 requires non-zero M and K divisible by 16 (got {}x{})",
            m, k
        ));
    }
    if w_nvfp4_u32.len() < m * (k / 8) {
        return Err("w_nvfp4_u32 buffer too small for M * (K / 8) words".to_string());
    }
    if w_scale_e4m3_pk.len() < (m * (k / 16)).div_ceil(4) {
        return Err("w_scale_e4m3_pk buffer too small for packed UE4M3 block scales".to_string());
    }
    Ok(())
}

/// Validate matrix dimensions and packed buffer lengths before uploading Two-Plane `ExactFunnel`
/// Plane-A (`8.50` bits/weight: signed 8-bit `q_hi8` + shared 16-element `e_max`) weights to GPU.
///
/// Exactness: Requires `m > 0`, `k > 0`, and `k % 16 == 0` so every 16-element block maps to
/// 4 `u32` words of signed 8-bit significands and 1 shared biased-exponent byte in `plane_a_exp_max_packed`.
///
/// Used by: `HipBackend::upload_funnel_plane_a_weights` and `VulkanBackend::upload_funnel_plane_a_weights`.
/// Calls: Standard integer arithmetic (`div_ceil`).
pub fn validate_funnel_plane_a_upload_dims(
    plane_a_i8_packed: &[u32],
    plane_a_exp_max_packed: &[u32],
    m: usize,
    k: usize,
) -> Result<(), String> {
    if m == 0 || k == 0 || k % 16 != 0 {
        return Err(format!(
            "funnel_plane_a requires non-zero M and K divisible by 16 (got {}x{})",
            m, k
        ));
    }
    if plane_a_i8_packed.len() < m * (k / 4) {
        return Err("plane_a_i8_packed buffer too small for M * (K / 4) words".to_string());
    }
    if plane_a_exp_max_packed.len() < (m * (k / 16)).div_ceil(4) {
        return Err("plane_a_exp_max_packed buffer too small for packed block exponents".to_string());
    }
    Ok(())
}

/// Validate matrix dimensions, dense plane slices, and Compressed Sparse Row (`CSR`) tail/escape
/// sidebands before uploading full-cascade 16-bit brain-float (`BF16`) weights to GPU.
///
/// Exactness: Verifies `m > 0`, `k > 0`, `k % 16 == 0`, dense `q_hi8` (`m * k / 4` words),
/// dense `u_lo4` (`m * k / 8` words), `e_max` (`ceil(m * k / 64)` words), and `m + 1` row-pointer
/// bounds on both the sub-octave tail CSR table and the raw-bit escape CSR table.
///
/// Used by: `HipBackend::upload_full_bf16_weights` and `VulkanBackend::upload_full_bf16_weights`.
/// Calls: Standard integer arithmetic (`div_ceil`).
#[allow(clippy::too_many_arguments)]
pub fn validate_full_bf16_upload_dims(
    plane_a_i8_packed: &[u32],
    w_ulo4_u32: &[u32],
    plane_a_exp_max_packed: &[u32],
    row_tail_offsets: &[u32],
    tail_k_indices: &[u32],
    tail_sm8_meta: &[u32],
    row_esc_offsets: &[u32],
    esc_k_indices: &[u32],
    esc_raw_hi16: &[u32],
    m: usize,
    k: usize,
) -> Result<(), String> {
    if m == 0 || k == 0 || k % 16 != 0 {
        return Err(format!(
            "full_bf16 requires non-zero M and K divisible by 16 (got {}x{})",
            m, k
        ));
    }
    if plane_a_i8_packed.len() < m * (k / 4) || w_ulo4_u32.len() < m * (k / 8) {
        return Err("full_bf16 dense plane buffer too small".to_string());
    }
    if plane_a_exp_max_packed.len() < (m * (k / 16)).div_ceil(4) {
        return Err("tcas_full_bf16 plane_a_exp_max_packed buffer too small".to_string());
    }
    if row_tail_offsets.len() != m + 1 || row_esc_offsets.len() != m + 1 {
        return Err("full_bf16 CSR row-offset table length must equal M + 1".to_string());
    }
    if tail_k_indices.len() != tail_sm8_meta.len() || esc_k_indices.len() != esc_raw_hi16.len() {
        return Err("full_bf16 CSR column-index and value slice length mismatch".to_string());
    }
    Ok(())
}

/// Validate matrix dimensions and packed `u32` pair count before uploading native 16-bit
/// brain-float (`BF16`) baseline weights to GPU.
///
/// Exactness: Requires `m > 0`, `k > 0`, `k % 16 == 0`, and at least `m * (k / 2)` packed `u32`
/// words (two `BF16` elements per 32-bit word).
///
/// Used by: `HipBackend::upload_native_bf16_weights` and `VulkanBackend::upload_native_bf16_weights`.
/// Calls: None.
pub fn validate_native_bf16_upload_dims(
    w_bf16_pairs: &[u32],
    m: usize,
    k: usize,
) -> Result<(), String> {
    if m == 0 || k == 0 || k % 16 != 0 {
        return Err(format!(
            "native_bf16 requires non-zero M and K divisible by 16 (got {}x{})",
            m, k
        ));
    }
    if w_bf16_pairs.len() < m * (k / 2) {
        return Err("w_bf16_pairs buffer too small for M * (K / 2) packed pairs".to_string());
    }
    Ok(())
}

/// Unified GPU verification, weight-upload, and kernel-benchmarking trait shared across AMD HIP
/// (`HipBackend`) and Vulkan (`VulkanBackend`).
///
/// Exactness: Concrete backends implement only their hardware-specific device upload and
/// workspace-parameterized kernel launch primitives; all 18 workspace-allocating, single-shot,
/// and paired `GEMV` + `GEMM` verification wrappers are provided once here as default trait methods
/// so HIP and Vulkan execute identical verification sequences without duplicated wrapper code.
///
/// Used by: `crate::verification::backend_bench_runner::run_single_backend_verification`,
/// `crate::verification::gpu_verify_suite::run_gpu_verify_suite`, `HipBackend`, and `VulkanBackend`.
/// Calls: Concrete `HipBackend` and `VulkanBackend` upload and benchmark primitives.
pub trait GpuVerifyBackend {
    /// Reusable scratchpad workspace type (`HipWorkspace` on HIP, `()` on Vulkan).
    type Workspace;
    /// Persistent GPU weight handle for `NVFP4` (`4.50` bits/weight).
    type Nvfp4Weights: GpuWeightHandle;
    /// Persistent GPU weight handle for `ExactFunnel` Plane-A (`8.50` bits/weight).
    type FunnelPlaneAWeights: GpuWeightHandle;
    /// Persistent GPU weight handle for full-cascade lossless `BF16` (`q_hi8` + `u_lo4` + CSR).
    type FullBf16Weights: GpuWeightHandle;
    /// Persistent GPU weight handle for native `BF16` (`16.00` bits/weight) baseline comparisons.
    type NativeBf16Weights: GpuWeightHandle;

    /// Return the canonical lowercase backend identifier (`"hip"` or `"vulkan"`).
    ///
    /// Used by: `run_single_backend_verification`.
    /// Calls: None.
    fn backend_id(&self) -> &'static str;

    /// Return the human-readable GPU device or adapter name reported by the driver.
    ///
    /// Used by: `run_single_backend_verification`.
    /// Calls: String clone on the backend handle.
    fn device_label(&self) -> String;

    /// Return driver or loaded instruction-set architecture provenance text.
    ///
    /// Used by: `run_single_backend_verification`.
    /// Calls: Backend string formatter.
    fn driver_or_arch_info(&self) -> String;

    /// Allocate a reusable benchmark scratch workspace for repeated zero-reallocation launches.
    ///
    /// Used by: `run_single_backend_verification` and the default `bench_*_f32` trait methods.
    /// Calls: `HipBackend::create_workspace` on HIP; no-op `Ok(())` on Vulkan.
    fn create_bench_workspace(&self) -> Result<Self::Workspace, String>;

    /// Execute lossless count-leading-zeros (`CLZ`) `BF16` octave dequantization on GPU and return
    /// `(decoded_bf16_u16_words, kernel_ms)`.
    ///
    /// Used by: `run_single_backend_verification`.
    /// Calls: `HipBackend::dequant_bf16` or `VulkanBackend::dequant_bf16`.
    fn dequant_bf16_verify(&self, bufs: &GpuDequantBuffersBf16) -> Result<(Vec<u16>, f64), String>;

    /// Execute lossless count-leading-zeros (`CLZ`) `F32` octave dequantization on GPU and return
    /// `(decoded_f32_u32_words, kernel_ms)`.
    ///
    /// Used by: `run_single_backend_verification`.
    /// Calls: `HipBackend::dequant_f32` or `VulkanBackend::dequant_f32`.
    fn dequant_f32_verify(&self, bufs: &GpuDequantBuffersF32) -> Result<(Vec<u32>, f64), String>;

    /// Execute tiled block-exponent 2-of-4 sparse signed 4-bit (`INT4`) general matrix-matrix
    /// multiplication (`GEMM`) on GPU and return `(row_major_f32_output, kernel_ms)`.
    ///
    /// Used by: `run_single_backend_verification`.
    /// Calls: `HipBackend::gemm_octave_2of4_clz_f32` or `VulkanBackend::gemm_octave_2of4_clz_f32`.
    fn gemm_octave_2of4_clz_verify(
        &self,
        bufs: &GpuGemmBuffers,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
    ) -> Result<(Vec<f32>, f64), String>;

    /// Upload packed `NVFP4` nibbles and `UE4M3` block scales to persistent GPU memory.
    ///
    /// Used by: `bench_nvfp4_pair`, `nvfp4_inreg_gemm_f32`, and `nvfp4_inreg_gemv_f32`.
    /// Calls: `HipBackend::upload_nvfp4_weights` or `VulkanBackend::upload_nvfp4_weights`.
    fn upload_nvfp4(
        &self,
        w_nvfp4_u32: &[u32],
        w_scale_e4m3_pk: &[u32],
        tensor_scale_secondary: f32,
        m: usize,
        k: usize,
    ) -> Result<Self::Nvfp4Weights, String>;

    /// Upload `ExactFunnel` Plane-A signed 8-bit weights and shared block exponents to GPU memory.
    ///
    /// Used by: `bench_funnel_plane_a_pair`, `funnel_plane_a_gemm_f32`, and `funnel_gemv_f32`.
    /// Calls: `HipBackend::upload_funnel_plane_a_weights` or `VulkanBackend::upload_funnel_plane_a_weights`.
    fn upload_funnel_plane_a(
        &self,
        plane_a_i8_packed: &[u32],
        plane_a_exp_max_packed: &[u32],
        m: usize,
        k: usize,
    ) -> Result<Self::FunnelPlaneAWeights, String>;

    /// Upload full-cascade lossless `BF16` dense planes and Compressed Sparse Row (`CSR`) sidebands.
    ///
    /// Used by: `bench_full_bf16` and `full_bf16_gemm_f32`.
    /// Calls: `HipBackend::upload_full_bf16_weights` or `VulkanBackend::upload_full_bf16_weights`.
    #[allow(clippy::too_many_arguments)]
    fn upload_full_bf16(
        &self,
        plane_a_i8_packed: &[u32],
        w_ulo4_u32: &[u32],
        plane_a_exp_max_packed: &[u32],
        row_tail_offsets: &[u32],
        tail_k_indices: &[u32],
        tail_sm8_meta: &[u32],
        row_esc_offsets: &[u32],
        esc_k_indices: &[u32],
        esc_raw_hi16: &[u32],
        m: usize,
        k: usize,
    ) -> Result<Self::FullBf16Weights, String>;

    /// Upload packed native `BF16` weight pairs to persistent GPU memory.
    ///
    /// Used by: `bench_native_bf16_pair`, `native_bf16_gemv_f32`, and `native_bf16_gemm_f32`.
    /// Calls: `HipBackend::upload_native_bf16_weights` or `VulkanBackend::upload_native_bf16_weights`.
    fn upload_native_bf16(
        &self,
        w_bf16_pairs: &[u32],
        m: usize,
        k: usize,
    ) -> Result<Self::NativeBf16Weights, String>;

    /// Benchmark in-register `NVFP4` `GEMM` using reusable `ws` (`warmup` untimed + `iters` timed).
    ///
    /// Used by: `bench_nvfp4_pair` and `bench_nvfp4_inreg_gemm_f32`.
    /// Calls: Backend `NVFP4` `GEMM` kernel launcher.
    #[allow(clippy::too_many_arguments)]
    fn bench_nvfp4_inreg_gemm_with_ws(
        &self,
        ws: &mut Self::Workspace,
        w: &Self::Nvfp4Weights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String>;

    /// Benchmark in-register `NVFP4` single-token `GEMV` using reusable `ws`.
    ///
    /// Used by: `bench_nvfp4_pair` and `bench_nvfp4_inreg_gemv_f32`.
    /// Calls: Backend `NVFP4` `GEMV` kernel launcher.
    fn bench_nvfp4_inreg_gemv_with_ws(
        &self,
        ws: &mut Self::Workspace,
        w: &Self::Nvfp4Weights,
        x_f32: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String>;

    /// Benchmark `ExactFunnel` Plane-A multi-token `GEMM` using reusable `ws`.
    ///
    /// Used by: `bench_funnel_plane_a_pair` and `bench_funnel_plane_a_gemm_f32`.
    /// Calls: Backend Plane-A `GEMM` kernel launcher.
    #[allow(clippy::too_many_arguments)]
    fn bench_funnel_plane_a_gemm_with_ws(
        &self,
        ws: &mut Self::Workspace,
        w: &Self::FunnelPlaneAWeights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String>;

    /// Benchmark `ExactFunnel` Plane-A single-token decode `GEMV` using reusable `ws`.
    ///
    /// Used by: `bench_funnel_plane_a_pair` and `bench_funnel_gemv_f32`.
    /// Calls: Backend Plane-A `GEMV` kernel launcher.
    fn bench_funnel_gemv_with_ws(
        &self,
        ws: &mut Self::Workspace,
        w: &Self::FunnelPlaneAWeights,
        x_f32: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String>;

    /// Benchmark full-cascade lossless `BF16` `GEMM` using reusable `ws`.
    ///
    /// Used by: `bench_full_bf16` and `bench_full_bf16_gemm_f32`.
    /// Calls: Backend full-cascade `BF16` `GEMM` kernel launcher.
    #[allow(clippy::too_many_arguments)]
    fn bench_full_bf16_gemm_with_ws(
        &self,
        ws: &mut Self::Workspace,
        w: &Self::FullBf16Weights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String>;

    /// Benchmark native `BF16` single-token decode `GEMV` baseline using reusable `ws`.
    ///
    /// Used by: `bench_native_bf16_pair` and `bench_native_bf16_gemv_f32`.
    /// Calls: Backend native `BF16` `GEMV` kernel launcher.
    fn bench_native_bf16_gemv_with_ws(
        &self,
        ws: &mut Self::Workspace,
        w: &Self::NativeBf16Weights,
        x_f32: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String>;

    /// Benchmark native `BF16` multi-token `GEMM` baseline using reusable `ws`.
    ///
    /// Used by: `bench_native_bf16_pair` and `bench_native_bf16_gemm_f32`.
    /// Calls: Backend native `BF16` `GEMM` kernel launcher.
    #[allow(clippy::too_many_arguments)]
    fn bench_native_bf16_gemm_with_ws(
        &self,
        ws: &mut Self::Workspace,
        w: &Self::NativeBf16Weights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String>;

    // =========================================================================
    // Default Shared Wrappers (Eliminating the 18 Duplicated HIP/Vulkan Methods)
    // =========================================================================

    /// Allocate a temporary workspace and benchmark `NVFP4` `GEMM` over `warmup` + `iters` launches.
    ///
    /// Used by: `nvfp4_inreg_gemm_f32` and standalone callers without an existing workspace.
    /// Calls: `Self::create_bench_workspace` and `Self::bench_nvfp4_inreg_gemm_with_ws`.
    fn bench_nvfp4_inreg_gemm_f32(
        &self,
        w: &Self::Nvfp4Weights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        let mut ws = self.create_bench_workspace()?;
        self.bench_nvfp4_inreg_gemm_with_ws(&mut ws, w, x_packed_colmajor, n, act_scale_exp, warmup, iters)
    }

    /// Allocate a temporary workspace and benchmark `NVFP4` `GEMV` over `warmup` + `iters` launches.
    ///
    /// Used by: `nvfp4_inreg_gemv_f32` and standalone callers without an existing workspace.
    /// Calls: `Self::create_bench_workspace` and `Self::bench_nvfp4_inreg_gemv_with_ws`.
    fn bench_nvfp4_inreg_gemv_f32(
        &self,
        w: &Self::Nvfp4Weights,
        x_f32: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        let mut ws = self.create_bench_workspace()?;
        self.bench_nvfp4_inreg_gemv_with_ws(&mut ws, w, x_f32, warmup, iters)
    }

    /// Allocate a temporary workspace and benchmark `ExactFunnel` Plane-A `GEMM`.
    ///
    /// Used by: `funnel_plane_a_gemm_f32` and standalone callers without an existing workspace.
    /// Calls: `Self::create_bench_workspace` and `Self::bench_funnel_plane_a_gemm_with_ws`.
    fn bench_funnel_plane_a_gemm_f32(
        &self,
        w: &Self::FunnelPlaneAWeights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        let mut ws = self.create_bench_workspace()?;
        self.bench_funnel_plane_a_gemm_with_ws(&mut ws, w, x_packed_colmajor, n, act_scale_exp, warmup, iters)
    }

    /// Allocate a temporary workspace and benchmark `ExactFunnel` Plane-A decode `GEMV`.
    ///
    /// Used by: `funnel_gemv_f32` and standalone callers without an existing workspace.
    /// Calls: `Self::create_bench_workspace` and `Self::bench_funnel_gemv_with_ws`.
    fn bench_funnel_gemv_f32(
        &self,
        w: &Self::FunnelPlaneAWeights,
        x_f32: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        let mut ws = self.create_bench_workspace()?;
        self.bench_funnel_gemv_with_ws(&mut ws, w, x_f32, warmup, iters)
    }

    /// Allocate a temporary workspace and benchmark full-cascade lossless `BF16` `GEMM`.
    ///
    /// Used by: `full_bf16_gemm_f32` and standalone callers without an existing workspace.
    /// Calls: `Self::create_bench_workspace` and `Self::bench_full_bf16_gemm_with_ws`.
    fn bench_full_bf16_gemm_f32(
        &self,
        w: &Self::FullBf16Weights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        let mut ws = self.create_bench_workspace()?;
        self.bench_full_bf16_gemm_with_ws(&mut ws, w, x_packed_colmajor, n, act_scale_exp, warmup, iters)
    }

    /// Allocate a temporary workspace and benchmark native `BF16` decode `GEMV`.
    ///
    /// Used by: `native_bf16_gemv_f32` and standalone callers without an existing workspace.
    /// Calls: `Self::create_bench_workspace` and `Self::bench_native_bf16_gemv_with_ws`.
    fn bench_native_bf16_gemv_f32(
        &self,
        w: &Self::NativeBf16Weights,
        x_f32: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        let mut ws = self.create_bench_workspace()?;
        self.bench_native_bf16_gemv_with_ws(&mut ws, w, x_f32, warmup, iters)
    }

    /// Allocate a temporary workspace and benchmark native `BF16` `GEMM`.
    ///
    /// Used by: `native_bf16_gemm_f32` and standalone callers without an existing workspace.
    /// Calls: `Self::create_bench_workspace` and `Self::bench_native_bf16_gemm_with_ws`.
    fn bench_native_bf16_gemm_f32(
        &self,
        w: &Self::NativeBf16Weights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        let mut ws = self.create_bench_workspace()?;
        self.bench_native_bf16_gemm_with_ws(&mut ws, w, x_packed_colmajor, n, act_scale_exp, warmup, iters)
    }

    /// One-shot `NVFP4` `GEMM` convenience helper: upload weights, run 1 iteration, and return `(out, kernel_ms)`.
    ///
    /// Used by: Direct single-call `NVFP4` `GEMM` parity checks.
    /// Calls: `Self::upload_nvfp4` and `Self::bench_nvfp4_inreg_gemm_f32`.
    #[allow(clippy::too_many_arguments)]
    fn nvfp4_inreg_gemm_f32(
        &self,
        w_nvfp4_u32: &[u32],
        w_scale_e4m3_pk: &[u32],
        tensor_scale_secondary: f32,
        x_packed_colmajor: &[u32],
        m: usize,
        n: usize,
        k: usize,
        act_scale_exp: i32,
    ) -> Result<(Vec<f32>, f64), String> {
        let w = self.upload_nvfp4(w_nvfp4_u32, w_scale_e4m3_pk, tensor_scale_secondary, m, k)?;
        let (out, t) = self.bench_nvfp4_inreg_gemm_f32(&w, x_packed_colmajor, n, act_scale_exp, 0, 1)?;
        Ok((out, t.kernel_ms))
    }

    /// One-shot `NVFP4` `GEMV` convenience helper: upload weights, run 1 iteration, and return `(out, kernel_ms)`.
    ///
    /// Used by: Direct single-call `NVFP4` `GEMV` parity checks.
    /// Calls: `Self::upload_nvfp4` and `Self::bench_nvfp4_inreg_gemv_f32`.
    fn nvfp4_inreg_gemv_f32(
        &self,
        w_nvfp4_u32: &[u32],
        w_scale_e4m3_pk: &[u32],
        tensor_scale_secondary: f32,
        x_f32: &[f32],
        m: usize,
        k: usize,
    ) -> Result<(Vec<f32>, f64), String> {
        let w = self.upload_nvfp4(w_nvfp4_u32, w_scale_e4m3_pk, tensor_scale_secondary, m, k)?;
        let (out, t) = self.bench_nvfp4_inreg_gemv_f32(&w, x_f32, 0, 1)?;
        Ok((out, t.kernel_ms))
    }

    /// One-shot `ExactFunnel` Plane-A `GEMM` helper: upload weights, run 1 iteration, and return `(out, kernel_ms)`.
    ///
    /// Used by: Direct single-call Plane-A `GEMM` parity checks.
    /// Calls: `Self::upload_funnel_plane_a` and `Self::bench_funnel_plane_a_gemm_f32`.
    #[allow(clippy::too_many_arguments)]
    fn funnel_plane_a_gemm_f32(
        &self,
        plane_a_i8_packed: &[u32],
        plane_a_exp_max_packed: &[u32],
        x_packed_colmajor: &[u32],
        m: usize,
        n: usize,
        k: usize,
        act_scale_exp: i32,
    ) -> Result<(Vec<f32>, f64), String> {
        let w = self.upload_funnel_plane_a(plane_a_i8_packed, plane_a_exp_max_packed, m, k)?;
        let (out, t) = self.bench_funnel_plane_a_gemm_f32(&w, x_packed_colmajor, n, act_scale_exp, 0, 1)?;
        Ok((out, t.kernel_ms))
    }

    /// One-shot `ExactFunnel` Plane-A `GEMV` helper: upload weights, run 1 iteration, and return `(out, kernel_ms)`.
    ///
    /// Used by: Direct single-call Plane-A `GEMV` parity checks.
    /// Calls: `Self::upload_funnel_plane_a` and `Self::bench_funnel_gemv_f32`.
    fn funnel_gemv_f32(
        &self,
        plane_a_i8_packed: &[u32],
        plane_a_exp_max_packed: &[u32],
        x_f32: &[f32],
        m: usize,
        k: usize,
    ) -> Result<(Vec<f32>, f64), String> {
        let w = self.upload_funnel_plane_a(plane_a_i8_packed, plane_a_exp_max_packed, m, k)?;
        let (out, t) = self.bench_funnel_gemv_f32(&w, x_f32, 0, 1)?;
        Ok((out, t.kernel_ms))
    }

    /// One-shot full-cascade lossless `BF16` `GEMM` helper: upload weights, run 1 iteration, and return `(out, kernel_ms)`.
    ///
    /// Used by: Direct single-call full-cascade `BF16` `GEMM` parity checks.
    /// Calls: `Self::upload_full_bf16` and `Self::bench_full_bf16_gemm_f32`.
    #[allow(clippy::too_many_arguments)]
    fn full_bf16_gemm_f32(
        &self,
        plane_a_i8_packed: &[u32],
        w_ulo4_u32: &[u32],
        plane_a_exp_max_packed: &[u32],
        x_packed_colmajor: &[u32],
        row_tail_offsets: &[u32],
        tail_k_indices: &[u32],
        tail_sm8_meta: &[u32],
        row_esc_offsets: &[u32],
        esc_k_indices: &[u32],
        esc_raw_hi16: &[u32],
        m: usize,
        n: usize,
        k: usize,
        act_scale_exp: i32,
    ) -> Result<(Vec<f32>, f64), String> {
        let w = self.upload_full_bf16(
            plane_a_i8_packed,
            w_ulo4_u32,
            plane_a_exp_max_packed,
            row_tail_offsets,
            tail_k_indices,
            tail_sm8_meta,
            row_esc_offsets,
            esc_k_indices,
            esc_raw_hi16,
            m,
            k,
        )?;
        let (out, t) =
            self.bench_full_bf16_gemm_f32(&w, x_packed_colmajor, n, act_scale_exp, 0, 1)?;
        Ok((out, t.kernel_ms))
    }

    /// One-shot native `BF16` `GEMV` helper: upload weights, run 1 iteration, and return `(out, kernel_ms)`.
    ///
    /// Used by: Direct single-call native `BF16` `GEMV` baseline checks.
    /// Calls: `Self::upload_native_bf16` and `Self::bench_native_bf16_gemv_f32`.
    fn native_bf16_gemv_f32(
        &self,
        w_bf16_pairs: &[u32],
        x_f32: &[f32],
        m: usize,
        k: usize,
    ) -> Result<(Vec<f32>, f64), String> {
        let w = self.upload_native_bf16(w_bf16_pairs, m, k)?;
        let (out, t) = self.bench_native_bf16_gemv_f32(&w, x_f32, 0, 1)?;
        Ok((out, t.kernel_ms))
    }

    /// One-shot native `BF16` `GEMM` helper: upload weights, run 1 iteration, and return `(out, kernel_ms)`.
    ///
    /// Used by: Direct single-call native `BF16` `GEMM` baseline checks.
    /// Calls: `Self::upload_native_bf16` and `Self::bench_native_bf16_gemm_f32`.
    fn native_bf16_gemm_f32(
        &self,
        w_bf16_pairs: &[u32],
        x_packed_colmajor: &[u32],
        m: usize,
        n: usize,
        k: usize,
        act_scale_exp: i32,
    ) -> Result<(Vec<f32>, f64), String> {
        let w = self.upload_native_bf16(w_bf16_pairs, m, k)?;
        let (out, t) = self.bench_native_bf16_gemm_f32(&w, x_packed_colmajor, n, act_scale_exp, 0, 1)?;
        Ok((out, t.kernel_ms))
    }

    /// Upload native `BF16` weight pairs once and benchmark both decode `GEMV` (`N = 1`) and prefill `GEMM` (`N > 1`).
    ///
    /// Used by: `crate::verification::backend_bench_runner::run_single_backend_verification`.
    /// Calls: `Self::upload_native_bf16`, `Self::bench_native_bf16_gemv_with_ws`, `Self::bench_native_bf16_gemm_with_ws`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn bench_native_bf16_pair(
        &self,
        ws: &mut Self::Workspace,
        pairs: &[u32],
        x0_f32: &[f32],
        x_col: &[u32],
        m: usize,
        n: usize,
        k: usize,
        act_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<((Vec<f32>, GpuLaunchTiming), (Vec<f32>, GpuLaunchTiming)), String> {
        let w = self.upload_native_bf16(pairs, m, k)?;
        let gemv = self.bench_native_bf16_gemv_with_ws(ws, &w, x0_f32, warmup, iters)?;
        let gemm = self.bench_native_bf16_gemm_with_ws(ws, &w, x_col, n, act_exp, warmup, iters)?;
        Ok((gemv, gemm))
    }

    /// Upload `ExactFunnel` Plane-A weights once and benchmark both decode `GEMV` (`N = 1`) and prefill `GEMM` (`N > 1`).
    ///
    /// Used by: `crate::verification::backend_bench_runner::run_single_backend_verification`.
    /// Calls: `Self::upload_funnel_plane_a`, `Self::bench_funnel_gemv_with_ws`, `Self::bench_funnel_plane_a_gemm_with_ws`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn bench_funnel_plane_a_pair(
        &self,
        ws: &mut Self::Workspace,
        funnel: &ExactFunnelMatrix,
        x0_f32: &[f32],
        x_col: &[u32],
        m: usize,
        n: usize,
        k: usize,
        act_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<((Vec<f32>, GpuLaunchTiming), (Vec<f32>, GpuLaunchTiming)), String> {
        let w = self.upload_funnel_plane_a(&funnel.plane_a_i8_packed, &funnel.plane_a_exp_max_packed, m, k)?;
        let gemv = self.bench_funnel_gemv_with_ws(ws, &w, x0_f32, warmup, iters)?;
        let gemm = self.bench_funnel_plane_a_gemm_with_ws(ws, &w, x_col, n, act_exp, warmup, iters)?;
        Ok((gemv, gemm))
    }

    /// Upload `NVFP4` weights + `UE4M3` scales once and benchmark both decode `GEMV` and prefill `GEMM`,
    /// returning `((gemv_out, gemv_timing), (gemm_out, gemm_timing), vram_bytes)`.
    ///
    /// Used by: `crate::verification::backend_bench_runner::run_single_backend_verification`.
    /// Calls: `Self::upload_nvfp4`, `Self::bench_nvfp4_inreg_gemv_with_ws`, `Self::bench_nvfp4_inreg_gemm_with_ws`,
    /// and `GpuWeightHandle::vram_bytes`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn bench_nvfp4_pair(
        &self,
        ws: &mut Self::Workspace,
        nvfp4: &DirectNvfp4Matrix,
        x0_f32: &[f32],
        x_col: &[u32],
        m: usize,
        n: usize,
        k: usize,
        act_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<
        (
            (Vec<f32>, GpuLaunchTiming),
            (Vec<f32>, GpuLaunchTiming),
            usize,
        ),
        String,
    > {
        let w = self.upload_nvfp4(
            &nvfp4.w_nvfp4_u32,
            &nvfp4.w_scale_e4m3_pk,
            nvfp4.tensor_scale_secondary,
            m,
            k,
        )?;
        let vram_bytes = w.vram_bytes();
        let gemv = self.bench_nvfp4_inreg_gemv_with_ws(ws, &w, x0_f32, warmup, iters)?;
        let gemm = self.bench_nvfp4_inreg_gemm_with_ws(ws, &w, x_col, n, act_exp, warmup, iters)?;
        Ok((gemv, gemm, vram_bytes))
    }

    /// Upload full-cascade lossless `BF16` weights + CSR sidebands once and benchmark `GEMM`,
    /// returning `(gemm_out, gemm_timing, vram_bytes)`.
    ///
    /// Used by: `crate::verification::backend_bench_runner::run_single_backend_verification`.
    /// Calls: `Self::upload_full_bf16`, `Self::bench_full_bf16_gemm_with_ws`, and `GpuWeightHandle::vram_bytes`.
    #[allow(clippy::too_many_arguments)]
    fn bench_full_bf16(
        &self,
        ws: &mut Self::Workspace,
        full: &FullBf16GpuBuffers,
        x_col: &[u32],
        m: usize,
        n: usize,
        k: usize,
        act_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming, usize), String> {
        let w = self.upload_full_bf16(
            &full.plane_a_i8_packed,
            &full.w_ulo4_u32,
            &full.plane_a_exp_max_packed,
            &full.row_tail_offsets,
            &full.tail_k_indices,
            &full.tail_sm8_meta,
            &full.row_esc_offsets,
            &full.esc_k_indices,
            &full.esc_raw_hi16,
            m,
            k,
        )?;
        let vram_bytes = w.vram_bytes();
        let (gemm, tm) =
            self.bench_full_bf16_gemm_with_ws(ws, &w, x_col, n, act_exp, warmup, iters)?;
        Ok((gemm, tm, vram_bytes))
    }
}

// =============================================================================
// Shared Backend-Agnostic Transformer / MoE / Multimodal Backbone Trait
// (Implemented by Both VulkanBackend and HipBackend for model_runner.rs)
// =============================================================================

/// Backend-agnostic device buffer slice handle (`(raw_handle, byte_offset, byte_len)`) bound
/// into `GpuBackboneBackend` compute dispatches on Vulkan (`VkBuffer`) or AMD HIP (`hipDeviceptr_t`).
///
/// Exactness: Preserves exact 64-bit device handle / address and byte-range bounds without
/// copying or host staging.
///
/// Used by: `GpuBackboneBackend`, `crate::backends::vulkan`, `crate::backends::hip`, and
/// `crate::runtime::model_runner`.
/// Calls: None (plain value struct).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackboneBufSlice {
    /// Raw backend buffer handle (`VkBuffer` on Vulkan; base device pointer as `u64` on HIP).
    pub raw_handle: u64,
    /// Byte offset inside `raw_handle`.
    pub byte_offset: u64,
    /// Valid byte length of this slice.
    pub byte_len: u64,
}

impl BackboneBufSlice {
    /// Return the effective GPU virtual address (`raw_handle + byte_offset`, used by HIP kernels).
    #[inline]
    pub fn device_ptr_u64(&self) -> u64 {
        self.raw_handle.wrapping_add(self.byte_offset)
    }

    /// Return a subslice `[rel_offset .. rel_offset + len)` inside this slice.
    #[inline]
    pub fn subslice(&self, rel_offset: u64, len: u64) -> Self {
        Self {
            raw_handle: self.raw_handle,
            byte_offset: self.byte_offset.saturating_add(rel_offset),
            byte_len: len,
        }
    }
}

/// Shared backend-agnostic Transformer, Mixture-of-Experts, and Multimodal backbone execution
/// interface implemented by both `VulkanBackend` (`gpu_vulkan/backbone/*.comp` + reusable
/// `VkCommandBuffer` + `VK_KHR_timeline_semaphore`) and `HipBackend` (`gpu_amd/rdna4/backbone/*.hpp`
/// + `hipStream_t` + `hipGraph_t`).
///
/// Exactness: Every method maps 1:1 to the ten certified backbone kernels on both Vulkan and
/// RDNA 4, executing complete forward passes and graph-captured decode loops with zero PyTorch
/// GPU loops and zero intra-layer host synchronizations.
///
/// Used by: `crate::runtime::model_runner`, `crate::backends::vulkan::VulkanBackend`, and
/// `crate::backends::hip::HipBackend`.
/// Calls: Backend-specific buffer allocation, kernel recording/launch, and graph replay helpers.
pub trait GpuBackboneBackend {
    /// Owned persistent GPU device buffer type (`VulkanDeviceBuffer` on Vulkan, `HipBuffer<u8>` on HIP).
    type Buffer;
    /// Active command-recording / stream submission handle (`VulkanCommandGraph` on Vulkan, HIP stream wrapper on HIP).
    type Recorder;
    /// Captured reusable single-submission decode graph (`VulkanCommandGraph` on Vulkan, `HipCapturedGraph` on HIP).
    type Graph;

    /// Return the canonical C-ABI backend code (`LSI4_BACKEND_HIP = 2` or `LSI4_BACKEND_VULKAN = 3`).
    fn backbone_backend_code(&self) -> u32;

    /// Allocate a zero-initialized read/write GPU buffer of `bytes` bytes (rounded up cleanly).
    fn alloc_zero_buf(&self, label: &str, bytes: usize) -> Result<Self::Buffer, String>;

    /// Upload `data` bytes into a persistent GPU buffer.
    fn upload_bytes_buf(&self, label: &str, data: &[u8]) -> Result<Self::Buffer, String>;

    /// Overwrite `[byte_offset .. byte_offset + data.len())` inside an existing GPU buffer from host bytes.
    fn write_buf(&self, dst: &Self::Buffer, byte_offset: u64, data: &[u8]) -> Result<(), String>;

    /// Read `[byte_offset .. byte_offset + dst.len())` from a GPU buffer into host memory.
    fn read_buf(&self, src: &Self::Buffer, byte_offset: u64, dst: &mut [u8]) -> Result<(), String>;

    /// Return a `BackboneBufSlice` referencing the entire owned GPU buffer.
    fn buf_slice(&self, buf: &Self::Buffer) -> BackboneBufSlice;

    /// Record a device-to-device buffer copy inside `rec`.
    fn record_copy_buf(
        &self,
        rec: &mut Self::Recorder,
        src: BackboneBufSlice,
        dst: BackboneBufSlice,
        bytes: u64,
    ) -> Result<(), String>;

    /// Insert a compute-write -> compute-read/write dependency barrier inside `rec`
    /// (`vkCmdPipelineBarrier2` on Vulkan; no-op on in-order HIP stream).
    fn record_barrier(&self, rec: &mut Self::Recorder);

    /// Begin a single-submission eager forward/decode recording.
    fn begin_eager(&self) -> Result<Self::Recorder, String>;

    /// Submit an eager recording and wait once for completion (`0` intra-layer syncs).
    fn submit_eager_and_wait(&self, rec: Self::Recorder) -> Result<(), String>;

    /// Begin capturing a reusable single-token decode graph.
    fn begin_graph_capture(&self) -> Result<Self::Recorder, String>;

    /// Finalize a captured decode graph for zero-re-record replay.
    fn end_graph_capture(&self, rec: Self::Recorder) -> Result<Self::Graph, String>;

    /// Replay a captured decode graph `steps` times back-to-back on GPU and wait strictly once
    /// after the final step (`0` inter-token host syncs).
    fn replay_graph_steps(&self, graph: &Self::Graph, steps: u32) -> Result<(), String>;

    /// Replay a sequence of per-step decode graph chunks `steps` times back-to-back on GPU and
    /// wait strictly once after the final step (`0` inter-chunk/inter-token host syncs).
    fn replay_graph_chunks(&self, graphs: &[Self::Graph], steps: u32) -> Result<(), String> {
        for _ in 0..steps {
            for g in graphs {
                self.replay_graph_steps(g, 1)?;
            }
        }
        Ok(())
    }

    /// Record `RMSNorm([n_rows, d_cols])` (`flags`: bit 0 = Gemma `+1`, bit 1 = cast-before-weight).
    #[allow(clippy::too_many_arguments)]
    fn record_rmsnorm(
        &self,
        rec: &mut Self::Recorder,
        x: BackboneBufSlice,
        w: BackboneBufSlice,
        out: BackboneBufSlice,
        n_rows: u32,
        d_cols: u32,
        in_dtype: u8,
        w_dtype: u8,
        out_dtype: u8,
        flags: u32,
        eps: f32,
        row_stride: u32,
    ) -> Result<(), String>;

    /// Record `LayerNorm([n_rows, d_cols])` with weight and optional bias.
    #[allow(clippy::too_many_arguments)]
    fn record_layernorm(
        &self,
        rec: &mut Self::Recorder,
        x: BackboneBufSlice,
        w: BackboneBufSlice,
        bias: Option<BackboneBufSlice>,
        out: BackboneBufSlice,
        n_rows: u32,
        d_cols: u32,
        in_dtype: u8,
        w_dtype: u8,
        out_dtype: u8,
        bias_dtype: u8,
        eps: f32,
        row_stride: u32,
    ) -> Result<(), String>;

    /// Record split-Q/K/V half-rotation RoPE and StaticCache K/V update.
    #[allow(clippy::too_many_arguments)]
    fn record_rope_split_qkv_cache(
        &self,
        rec: &mut Self::Recorder,
        q_in: BackboneBufSlice,
        k_in: BackboneBufSlice,
        v_in: BackboneBufSlice,
        seq_pos: BackboneBufSlice,
        q_out: BackboneBufSlice,
        k_cache: BackboneBufSlice,
        v_cache: BackboneBufSlice,
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        max_seq_len: u32,
        in_dtype: u8,
        out_dtype: u8,
        flags: u32,
        rope_theta: f32,
        freq_scale: f32,
        pos_override: u32,
    ) -> Result<(), String>;

    /// Record fused GPTNeoX interleaved QKV partial RoPE and StaticCache K/V update.
    #[allow(clippy::too_many_arguments)]
    fn record_rope_gptneox_qkv_cache(
        &self,
        rec: &mut Self::Recorder,
        qkv_in: BackboneBufSlice,
        seq_pos: BackboneBufSlice,
        q_out: BackboneBufSlice,
        k_cache: BackboneBufSlice,
        v_cache: BackboneBufSlice,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        max_seq_len: u32,
        in_dtype: u8,
        out_dtype: u8,
        flags: u32,
        rope_theta: f32,
        freq_scale: f32,
        pos_override: u32,
    ) -> Result<(), String>;

    /// Record single-token (`N = 1`) online-softmax GQA/MHA decode attention over StaticCache.
    #[allow(clippy::too_many_arguments)]
    fn record_attn_decode_n1_gqa(
        &self,
        rec: &mut Self::Recorder,
        q: BackboneBufSlice,
        k_cache: BackboneBufSlice,
        v_cache: BackboneBufSlice,
        seq_pos: BackboneBufSlice,
        out: BackboneBufSlice,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        q_dtype: u8,
        kv_dtype: u8,
        out_dtype: u8,
        flags: u32,
        scale: f32,
        kv_len_override: u32,
    ) -> Result<(), String>;

    /// Record batched causal prefill or bidirectional (`is_causal = 0`) online-softmax attention.
    #[allow(clippy::too_many_arguments)]
    fn record_attn_batched(
        &self,
        rec: &mut Self::Recorder,
        q: BackboneBufSlice,
        k: BackboneBufSlice,
        v: BackboneBufSlice,
        seq_pos: BackboneBufSlice,
        out: BackboneBufSlice,
        n_q: u32,
        n_kv: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        q_dtype: u8,
        kv_dtype: u8,
        out_dtype: u8,
        flags: u32,
        scale: f32,
        pos_override: u32,
    ) -> Result<(), String>;

    /// Record `SwiGLU` / `SiLU` / `mul_sigmoid_row` (`flags`: bit 0 = shared_gate, bit 1 = silu_only, bit 2 = mul_sigmoid_only).
    #[allow(clippy::too_many_arguments)]
    fn record_elem_swiglu_mul(
        &self,
        rec: &mut Self::Recorder,
        gate: BackboneBufSlice,
        up: BackboneBufSlice,
        shared_gate: Option<BackboneBufSlice>,
        out: BackboneBufSlice,
        total_elems: u32,
        row_width: u32,
        in_dtype: u8,
        out_dtype: u8,
        shared_gate_dtype: u8,
        flags: u32,
    ) -> Result<(), String>;

    /// Record exact erf (`tanh_approx = false`) or tanh (`tanh_approx = true`) GELU activation.
    #[allow(clippy::too_many_arguments)]
    fn record_elem_gelu(
        &self,
        rec: &mut Self::Recorder,
        x: BackboneBufSlice,
        out: BackboneBufSlice,
        total_elems: u32,
        in_dtype: u8,
        out_dtype: u8,
        tanh_approx: bool,
    ) -> Result<(), String>;

    /// Record elementwise residual/multimodal fusion (`op_kind`: 0=add2, 1=add3, 2=scale_add,
    /// 3=mean_pool_seq, 4=cls_pos_embed, 5=depthwise_conv1d).
    #[allow(clippy::too_many_arguments)]
    fn record_elem_residual_and_fusion(
        &self,
        rec: &mut Self::Recorder,
        a: BackboneBufSlice,
        b: Option<BackboneBufSlice>,
        c: Option<BackboneBufSlice>,
        out: BackboneBufSlice,
        op_kind: u32,
        count: u32,
        dim0: u32,
        dim1: u32,
        dim2: u32,
        dtypes_packed: u32,
        flags: u32,
        param0: u32,
        param1: u32,
        alpha: f32,
        beta: f32,
    ) -> Result<(), String>;

    /// Record deterministic `(max_val, min_idx)` MoE top-k router (`op_kind = 0`) or zero-CPU
    /// decode argmax step (`op_kind = 1`).
    #[allow(clippy::too_many_arguments)]
    fn record_moe_router_or_argmax(
        &self,
        rec: &mut Self::Recorder,
        logits: BackboneBufSlice,
        out_ids: BackboneBufSlice,
        out_vals_or_gen: BackboneBufSlice,
        state: BackboneBufSlice,
        op_kind: u32,
        n_or_pos_inc: u32,
        dim: u32,
        top_k: u32,
        logits_dtype: u8,
        flags: u32,
        logits_offset_elems: u32,
        max_gen_tokens: u32,
    ) -> Result<(), String>;
}
