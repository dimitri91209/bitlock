// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Backward-compatible module shim re-exporting block-aligned octave-sliced 2-of-4 sparse 4-bit
//! integer (`BAOST-4`), dual-4-bit `NVFP4`, version 0.2 `CODEC_TCAS`, two-plane `ExactFunnel`, and
//! `32`-bit GPU buffer packers from `crate::codec`.
//!
//! Used by: Legacy `crate::baost4` / `lsi4::baost4` callers across `crate::packaging`,
//! `crate::backends`, `crate::runtime`, `crate::verification`, and `engine/tests/`.
//! Calls: Re-exports canonical codec definitions from `crate::codec`.

pub use crate::codec::*;
