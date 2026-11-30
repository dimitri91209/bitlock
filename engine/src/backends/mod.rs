// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Hardware execution backends (`engine/src/backends/`) uniting shared upload/benchmark traits
//! (`traits`) with AMD ROCm/HIP (`hip`), zero-ROCm Vulkan/WGSL (`vulkan`), and x86-64/ARM64 CPU
//! (`cpu`) execution engines.
//!
//! Used by: `crate::lib` (`lsi4::backends`), `crate::runtime`, `crate::verification`,
//! `crate::gpu_hip`, `crate::gpu_vulkan`, and `crate::cpu_matmul`.
//! Calls: Declares submodules `traits`, `hip`, `vulkan`, and `cpu`.

pub mod traits;
pub mod hip;
pub mod vulkan;
pub mod cpu;
