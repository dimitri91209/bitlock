// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Clean-sheet next-generation Vulkan `1.3+` lossless runtime (`engine/src/next_gen_runtime/`).
//!
//! Built directly on `NEXT_GEN_LOSSLESS_IMPLEMENTATION_PLAN.md` (`SpecId 0..5`, `Layouts A–D`,
//! `112 B` `MatrixPushConstants`, `64 B` `Buffer1Header`, `16 B` `Buffer2Header`, `R_WG = 16`
//! `Split-K`, `4`-graph self-speculative burst loop, `3D` MoE slabs, and multimodal `vlm`/`audio`
//! `Conv1d/2d/3d` lowering), reusing only low-level Vulkan device/allocator/pipeline/command-graph
//! primitives from `crate::backends::vulkan`.

pub mod abi;
pub mod backbone_ops;
pub mod buffer_arena;
pub mod c_abi;
pub mod dispatch_matrix;
pub mod embed_and_lm_head;
pub mod oracle_tests;
pub mod speculative_burst;
pub mod splitk_planner;
pub mod subtractive_seven_octave;
pub mod transformer_runner;
pub mod vulkan_context;
