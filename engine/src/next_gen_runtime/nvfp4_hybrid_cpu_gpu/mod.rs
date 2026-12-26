// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Argon Strata `NVFP4` CPU + GPU hybrid execution runtime
//! (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/`).
//!
//! Organized into small, single-purpose, OS-agnostic (`std`-only) pure-integer modules
//! (`Core Rules 2, 4, 14, 16`), reusing existing `crate::next_gen_codec::nvfp4_e2m1_delta4_scales`,
//! `crate::next_gen_runtime::nvfp4_e2m1_delta4_scales`, `crate::next_gen_runtime::oracle_tests`,
//! and `crate::backends::cpu::cpuid_caps` with zero duplicated encoders, decoders, or shaders:
//!
//! - **CPU ISA, Pool & Pure-Integer Kernels:** `cpu_caps`, `cpu_thread_pool`, `nvfp4_cpu_math`,
//!   `nvfp4_cpu_quant`, `nvfp4_cpu_kernels`.
//! - **Memory, Cache, Profiles & Layout:** `expert_layout`, `expert_profile`, `expert_cache`,
//!   `memory_planner`, `host_memory_guard`, `cache_complement`.
//! - **DMA, Rotation, Prefetch & Regimes:** `dma_regime_planner`, `dma_batch`, `bounce_ring`,
//!   `exchange_rotation`, `foresight_swap`, `kv_prefetch_scheduler`.
//! - **MoE Routing, Sorting, Combine & Hybrid Dispatch:** `moe_topk`, `moe_align`,
//!   `resident_sort`, `moe_combine_exact`, `doorbell`, `hybrid_moe_dispatch`, `gpu_nvfp4_adapter`.
//! - **Speculative Decoding & Verification:** `spec_tree`, `draft_policy`, `ngram_drafter`,
//!   `integer_oracle`.
//!
//! Note: `expert_layout::Nvfp4ExpertSlices` and `nvfp4_cpu_kernels::Nvfp4ExpertSlices` remain
//! module-qualified to avoid ambiguous flat re-exports.

pub mod bounce_ring;
pub mod cache_complement;
pub mod cpu_caps;
pub mod cpu_thread_pool;
pub mod dma_batch;
pub mod disk_expert_source;
pub mod dma_regime_planner;
pub mod doorbell;
pub mod draft_policy;
pub mod exchange_rotation;
pub mod expert_cache;
pub mod expert_layout;
pub mod expert_profile;
pub mod foresight_swap;
pub mod gpu_nvfp4_adapter;
pub mod host_memory_guard;
pub mod hybrid_moe_dispatch;
pub mod integer_oracle;
pub mod kv_prefetch_scheduler;
pub mod memory_planner;
pub mod moe_align;
pub mod moe_combine_exact;
pub mod moe_topk;
pub mod ngram_drafter;
pub mod nvfp4_cpu_kernels;
pub mod nvfp4_cpu_math;
pub mod nvfp4_cpu_quant;
pub mod nvfp4_kv_cache;
pub mod resident_sort;
pub mod runner_integration;
pub mod spec_tree;
