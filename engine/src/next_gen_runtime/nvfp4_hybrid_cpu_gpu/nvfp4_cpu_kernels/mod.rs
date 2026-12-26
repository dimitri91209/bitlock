// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Distinct single-purpose pure-integer CPU expert kernels for ModelOpt NVFP4 (`E2M1` + `F8_E4M3FN`).
//!
//! Ported from `01_deepseek_strata_nvfp4/src/kernels/cpu/nvfp4_modelopt_{avx2,avx512}.cpp` with
//! **zero float accumulators** (`Core Rule 14`):
//! - Portable scalar baseline (`block16_biased_dot_scalar`, `nvfp4_row_dot_scalar`) on every CPU/OS.
//! - Runtime-dispatched `x86_64` `AVX2` and `AVX-512 VNNI + VBMI` integer dot products,
//!   honoring `BITLOCK_FORCE_ISA=scalar` for deterministic fallback parity checks.
//! - Exact `StickyAccI64` cross-block merges (bit-exact across `scalar`, `avx2`, and `avx512`)
//!   and isolated `StickySuperAccI128` for `FP32`-output paths (`ACCUMULATOR_WIDTH_REFERENCE.md`).
//! - Separate single-purpose tile kernels (`gu_tile_bf16`, `down_tile_bf16`, `down_tile_decode_sticky_i64`)
//!   and GPU-matching exact BF16 sliced kernels (`ExactMoEAcc`).
//!
//! Used by: hybrid CPU/GPU MoE worker pool, scheduler, and parity tests.
//! Calls: `scalar_and_lut`, `simd_kernels`, `tile_projection`, `exact_bf16_scalar`, `exact_bf16_avx512`,
//! `super::cpu_caps`, `super::nvfp4_cpu_math`, `super::nvfp4_cpu_quant`.

mod exact_bf16_avx512;
mod exact_bf16_scalar;
mod scalar_and_lut;
mod simd_kernels;
mod tile_projection;
#[cfg(test)]
mod tests;

#[cfg(target_arch = "x86_64")]
pub use exact_bf16_avx512::nvfp4_8row_dot_bf16_exact_avx512_vnni;
pub use exact_bf16_scalar::{
    down_tile_bf16_exact_into_slice, gu_tile_bf16_exact_into_raw,
    nvfp4_row_dot_bf16_exact_scalar, ExactMoEAcc,
};
pub use scalar_and_lut::{
    apply_f32_scale_sticky_i64, block16_biased_dot_scalar, nvfp4_row_dot_dispatch,
    nvfp4_row_dot_for_isa, nvfp4_row_dot_fp32_exact, nvfp4_row_dot_scalar,
};
#[cfg(target_arch = "x86_64")]
pub use simd_kernels::{
    nvfp4_8row_dot_prepared_avx512_vnni, nvfp4_row_dot_avx2, nvfp4_row_dot_avx512_vnni,
};
pub use simd_kernels::PreparedActAvx512;
pub use tile_projection::{
    down_tile_bf16, down_tile_bf16_into_slice, down_tile_bf16_into_slice_prepared,
    down_tile_bf16_into_slice_raw_prepared, down_tile_decode_sticky_i64, gu_tile_bf16,
    gu_tile_bf16_into_raw, gu_tile_bf16_into_raw_prepared,
};

use super::cpu_caps::{Nvfp4CpuCaps, Nvfp4CpuIsa};

/// Per-projection global `FP32` scale bits (`ModelOpt` `weight_scale_2`) for one NVFP4 expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertGlobalScales {
    pub gate_s2_f32_bits: u32,
    pub up_s2_f32_bits: u32,
    pub down_s2_f32_bits: u32,
}

/// Read-only view of one contiguous ModelOpt NVFP4 expert's weight and scale slices.
#[derive(Clone, Copy, Debug)]
pub struct Nvfp4ExpertSlices<'a> {
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub gate_packed_w: &'a [u8],
    pub gate_scales_e4m3: &'a [u8],
    pub up_packed_w: &'a [u8],
    pub up_scales_e4m3: &'a [u8],
    pub down_packed_w: &'a [u8],
    pub down_scales_e4m3: &'a [u8],
    pub scales: ExpertGlobalScales,
}

/// Return the active runtime-detected CPU ISA tier via `super::cpu_caps::Nvfp4CpuCaps`.
/// Cached once in release/non-test builds so hot row-dot loops never call `std::env::var` per row.
#[inline]
pub fn active_cpu_isa() -> Nvfp4CpuIsa {
    #[cfg(not(test))]
    {
        static CACHED_ISA: std::sync::OnceLock<Nvfp4CpuIsa> = std::sync::OnceLock::new();
        *CACHED_ISA.get_or_init(|| Nvfp4CpuCaps::detect().selected_isa)
    }
    #[cfg(test)]
    {
        Nvfp4CpuCaps::detect().selected_isa
    }
}
