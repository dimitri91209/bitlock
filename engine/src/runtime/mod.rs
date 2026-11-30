// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Post-quantization model execution runtime (`engine/src/runtime/`) ordered chronologically from
//! pointer/companion resolution and load-time plan binding through linear, embedding, `ExactFunnel`
//! language-model head, grouped Mixture-of-Experts, model-handle, and C Application Binary Interface
//! (`C-ABI`) execution entrypoints.
//!
//! Submodules execute in strict lifecycle order:
//! `pointer_and_aux` -> `plan_binder` -> `linear_executor` -> `embedding_executor` ->
//! `funnel_executor` -> `moe_executor` -> `model_handle` -> `c_abi_exports`.
//!
//! Used by: `crate::lib` (`lsi4::runtime`), `crate::runtime_exec`, `liblsi4.so` C/Python callers,
//! `crate::cli`, `crate::verification`, and integration tests in `engine/tests/`.
//! Calls: Re-exports canonical runtime symbols from `crate::common` and `pointer_and_aux`,
//! `plan_binder`, `moe_executor`, `model_handle`, and `c_abi_exports`.

pub mod pointer_and_aux;
pub mod plan_binder;
pub mod linear_executor;
pub mod embedding_executor;
pub mod funnel_executor;
pub mod moe_executor;
pub mod conv_executor;
pub mod model_handle;
pub mod model_runner;
pub mod c_abi_exports;

pub use crate::common::disable_flags::{
    effective_disabled_dtypes_mask, parse_disabled_dtypes_csv_lossy as parse_disabled_dtypes_csv,
};
pub use crate::common::dtypes::{
    LSI4_DTYPE_AUTO, LSI4_DTYPE_BF16, LSI4_DTYPE_BOOL, LSI4_DTYPE_E8M0, LSI4_DTYPE_F16,
    LSI4_DTYPE_F32, LSI4_DTYPE_F64, LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_F8_E5M2, LSI4_DTYPE_I16,
    LSI4_DTYPE_I32, LSI4_DTYPE_I4_PACKED, LSI4_DTYPE_I64, LSI4_DTYPE_I8, LSI4_DTYPE_NF4,
    LSI4_DTYPE_NVFP4, LSI4_DTYPE_OTHER, LSI4_DTYPE_U16, LSI4_DTYPE_U32, LSI4_DTYPE_U4_PACKED,
    LSI4_DTYPE_U64, LSI4_DTYPE_U8, LSI4_DTYPE_UE4M3,
};
pub use crate::common::gpu_abi_layout::{
    Lsi4AuxTensors, Lsi4Conv3dParams, Lsi4Conv3dShapeC, Lsi4ConvTransposeParams, Lsi4RuntimeOpts,
    LSI4_AUX_MEM_HIP_DEVICE, LSI4_AUX_MEM_HOST, LSI4_AUX_MEM_INHERIT, LSI4_BACKEND_AUTO,
    LSI4_BACKEND_CPU, LSI4_BACKEND_HIP, LSI4_BACKEND_VULKAN, LSI4_CONV3D_SHAPE_SIZE,
    LSI4_CONV_PAD_ZERO, LSI4_MEM_ALL_HIP_DEVICE, LSI4_MEM_ALL_HOST, LSI4_MEM_AUTO,
    LSI4_MEM_FLAG_MOE_TORCH_STAGE_RNE, LSI4_MEM_HIP_DATA_HOST_DESC, LSI4_SCALE_BLOCK2D_INV,
    LSI4_SCALE_GROUP_WISE, LSI4_SCALE_NONE, LSI4_SCALE_PER_BLK16, LSI4_SCALE_PER_COL,
    LSI4_SCALE_PER_ROW, LSI4_SCALE_SCALAR,
};
pub use crate::common::size_parser::{detect_mem_max_bytes, parse_size_arg};

pub use c_abi_exports::*;
pub use conv_executor::Lsi4ConvPlan;
pub use model_handle::{Lsi4ModelHandle, Lsi4TensorHandle};
pub use model_runner::{Lsi4ModelRunner, Lsi4ModelRunnerInfo, ModelBenchResult, ModelGenerateResult};
pub use moe_executor::{
    Lsi4MoeExpertTriplet, Lsi4MoeExpertsPlan, Lsi4MoeGroupedPlan, Lsi4MoeProjInput,
};
pub use plan_binder::{Lsi4EmbedPlan, Lsi4LinearPlan, Lsi4Runtime, Lsi4RuntimeTelemetry};
pub use pointer_and_aux::{detect_vram_max_bytes, madvise_dontneed_slice};
