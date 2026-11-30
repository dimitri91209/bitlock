// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Streaming container and `.safetensors` checkpoint packager (`engine/src/packaging/`) ordered
//! chronologically from host/control-group memory-budget detection (`memory_budget`) and canonical
//! multimodal/Mixture-of-Experts tensor-role policy (`tensor_role_policy`) through streaming
//! `.safetensors` shard reading/writing (`safetensors_io`), `.lsi4` containers (`lsi4_container`),
//! and out-of-core multi-shard checkpoint packaging (`checkpoint_packager`).
//!
//! Used by: `crate::lib` (`lsi4::packaging`), `crate::cli`, `crate::stream`, `crate::model_packager`,
//! `crate::runtime_exec`, and integration tests in `engine/tests/`.
//! Calls: Re-exports canonical public items from `memory_budget`, `tensor_role_policy`, `safetensors_io`,
//! `lsi4_container`, and `checkpoint_packager` (which import `crate::common` and `crate::codec`).

pub mod memory_budget;
pub mod tensor_role_policy;
pub mod safetensors_io;
pub mod lsi4_container;
pub mod checkpoint_packager;

pub use checkpoint_packager::*;
pub use lsi4_container::*;
pub use memory_budget::*;
pub use safetensors_io::*;
#[allow(unused_imports)]
pub use tensor_role_policy::*;
