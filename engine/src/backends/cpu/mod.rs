// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! CPU reference and pure-integer Zen 4 `AVX-512 VNNI`/`VBMI` execution backend (`engine/src/backends/cpu/`).
//!
//! Submodules are arranged top-to-bottom in strict chronological execution order:
//! 1. `cpuid_caps`: Runtime `CPUID` and Operating System `XCR0` vector-state detection (`CpuCaps`).
//! 2. `avx512_kernels`: Compile-time lookup tables, pure-integer IEEE-754 bit-bijections, dtype-matched
//!    `64`-bit (`i64`) and `128`-bit (`2 x u64`, `FP32`-only) sticky-LSB accumulators, barrel-shift
//!    `BFP16`/`BFP24` activation slicers, pure-integer `H_64` / `K_16` activation transforms,
//!    register-resident `AVX-512 VNNI`/`VBMI` (`+12`/`+8`/`+128` unsigned bias hoisting, `eo128`
//!    `128`-bit lanes, `VPERMT2B` + `0xF8` LUT unpacking) microkernels, matrix multiplications,
//!    epilogues, and embedding gathers.
//! 3. `swizzled_tile_cpu`: Register-resident pure-integer `AVX-512 VNNI`/`VBMI` Wave32 swizzled-tile
//!    evaluators across `subfmt 1..21`, two-plane Cauchy-Schwarz `ExactFunnel` Plane-A / Plane-B
//!    evaluators, grouped `BitLockMoeExperts` routed Mixture-of-Experts evaluators, and GPU-verification
//!    tile-matching reference kernels.
//! 4. `rational_oracle`: Independent pure-scalar `f64` and `896`-bit `Kulisch896` rational reference oracles.
//! 5. `parity_metrics`: Unit-in-the-last-place (`ULP`), half-ULP native-precision, and `ClippedLogitGap`
//!    numerical parity verifiers.
//!
//! Used by: `crate::backends`, `crate::runtime`, `crate::verification`, `crate::cli`, `crate::cpu_matmul`,
//! and integration tests in `engine/tests/`.
//! Calls: Re-exports canonical items from `cpuid_caps`, `avx512_kernels`, `swizzled_tile_cpu`,
//! `rational_oracle`, `parity_metrics`, and shared `crate::common` binary/float primitives.

pub mod cpuid_caps;
pub mod avx512_kernels;
pub mod swizzled_tile_cpu;
pub mod rational_oracle;
pub mod parity_metrics;

pub use avx512_kernels::*;
pub use cpuid_caps::*;
pub use parity_metrics::*;
pub use rational_oracle::*;
pub use swizzled_tile_cpu::*;

// Re-export shared little-endian slice readers and `ldexp_f32` from `crate::common` so external
// verification suites importing via `backends::cpu` or `cpu_matmul` resolve without duplication.
pub use crate::common::binary_io::{read_f32_le, read_f64_le, read_u16_le, read_u32_le};
pub use crate::common::float_formats::ldexp_f32;
