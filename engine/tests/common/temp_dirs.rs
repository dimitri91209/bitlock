// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Re-export of the canonical automatic-cleanup ephemeral test directory guard (`EphemeralTestDir`)
//! defined in `bitlock::common::binary_io`.
//!
//! Used by: `cli_and_abi_integration.rs`, `exhaustive_parity.rs`, `v03_streaming_packager.rs`,
//! and `runtime_parity/*`.
//! Calls: Re-exports `bitlock::common::EphemeralTestDir`.

pub use bitlock::common::EphemeralTestDir;
