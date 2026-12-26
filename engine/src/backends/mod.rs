// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Hardware execution backend (`engine/src/backends/`) exposing the vendor-neutral Vulkan `1.3+`
//! compute backend (`vulkan`).
//!
//! Used by: `crate::lib` (`bitlock::backends`), `crate::next_gen_runtime`, and `crate::cli`.
//! Calls: Declares submodule `vulkan`.

pub mod vulkan;
