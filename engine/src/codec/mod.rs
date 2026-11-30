// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Offline quantization codecs (`engine/src/codec/`) ordered chronologically from descriptor types
//! and dyadic bit-bijections through orthogonal Walsh-Hadamard and Kronecker transforms, pre-swizzled
//! Wave32 Matrix-Core tiles, two-plane `ExactFunnel` vocabulary layouts, GPU execution buffer packers,
//! and multi-tier cascade selectors.
//!
//! Used by: `crate::lib` (`lsi4::codec`), `crate::packaging`, `crate::backends`, `crate::runtime`,
//! `crate::verification`, `crate::baost4`, `crate::tops_cascade`, and integration tests in `engine/tests/`.
//! Calls: Shared foundational primitives in `crate::common` (`binary_io`, `disable_flags`, `dtypes`,
//! `float_formats`, `gpu_abi_layout`, `hardware_specs`, and `prng`).

pub mod descriptor_types;
pub mod dyadic_bijections;
pub mod orthogonal_transforms;
pub mod swizzled_matrix_tiles;
pub mod exact_funnel_planes;
pub mod gpu_execution_metadata;
pub mod cascade_selector;

pub use descriptor_types::*;
pub use dyadic_bijections::*;
pub use orthogonal_transforms::*;
pub use swizzled_matrix_tiles::*;
pub use exact_funnel_planes::*;
pub use gpu_execution_metadata::*;
pub use cascade_selector::*;

pub(crate) use swizzled_matrix_tiles::{pack_f32_16_scales, pack_va_wmma_iu8_dense_tile};
