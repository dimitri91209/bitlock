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
pub mod attention;
pub mod backbone_ops;
pub mod buffer_arena;
pub mod c_abi;
pub mod conv_dispatch;
pub mod dispatch_matrix;
pub mod embed_and_lm_head;
pub mod fp8_seven_octave;
pub mod gptq_int4_split_three_bit_core;
pub mod int8_split_draft;
pub mod kv_cache;
pub mod model_families;
pub mod multimodal_audio;
pub mod multimodal_vlm;
pub mod nvfp4_e2m1_delta4_scales;
pub mod nvfp4_hybrid_cpu_gpu;
pub mod oracle_tests;
pub mod ple_reader;
pub mod prefill_arena;
pub mod qwen4_config;
pub mod qwen4_gdn_hc_ple_ops;
pub mod qwen4_hybrid_moe;
pub mod qwen4_layer_dispatch;
pub mod qwen4_qsa_ops;
pub mod qwen4_spec_decode;
pub mod qwen4_vision;
pub mod seven_octave_split_draft_fp32;
pub mod speculative_burst;
pub mod splitk_planner;
pub mod stochastic_sampling;
pub mod subtractive_seven_octave;
pub mod transformer_runner;
pub mod vulkan_context;

#[cfg(test)]
mod moe_families_tests;
#[cfg(test)]
mod multimodal_tests;
