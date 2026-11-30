// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Backward-compatible module shim re-exporting version 0.3 multi-plane `CODEC_TCAS_V3` descriptors,
//! orthogonal Walsh-Hadamard (`H_64`) and Kronecker (`K_16`) transforms, Wave32 Structure-of-Arrays
//! Matrix-Core tile packers, and cascade selectors from `crate::codec` and `crate::common`.
//!
//! Used by: Legacy `crate::tops_cascade` / `lsi4::tops_cascade` callers across `crate::packaging`,
//! `crate::backends`, `crate::runtime`, `crate::verification`, `crate::cli`, and `engine/tests/`.
//! Calls: Re-exports canonical items from `crate::codec`, `crate::common::binary_io`, and `crate::common::checksum`.

pub use crate::codec::*;
pub use crate::common::binary_io::{pad256, pad8};
pub use crate::common::checksum::crc32c;

#[allow(unused_imports)]
pub(crate) use crate::codec::{pack_f32_16_scales, pack_va_wmma_iu8_dense_tile};
