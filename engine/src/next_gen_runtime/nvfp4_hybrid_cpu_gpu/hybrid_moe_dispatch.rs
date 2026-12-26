// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Decoupled CPU + GPU hybrid Mixture-of-Experts (`MoE`) layer coordinator
//! (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/hybrid_moe_dispatch.rs`).
//!
//! Coordinates the three-tier NVFP4 execution model ported from
//! `01_deepseek_strata_nvfp4/dma_moe_simulator.py` and `Strata-orig/docs/DISJOINT_EXPERT_CACHE.md`:
//! 1. **Partition** unique routed experts for a layer into:
//!    - `gpu_hot_experts`: resident in GPU VRAM (and not owned by another peer card),
//!    - `gpu_cold_sdma_experts`: cold subset streamed over PCIe/DMA to GPU (0 when `M <= 4`,
//!      `floor(cold / 3)` for `M == 1` or `5 <= M <= 16`, all cold for `M > 16`),
//!    - `cpu_cold_experts`: remaining cold experts executed on the portable CPU worker pool.
//! 2. **Dispatch** `gpu_hot`, `gpu_cold_sdma`, and `cpu_cold` slices through small composable
//!    traits (`GpuHotExecutor`, `GpuColdSdmaExecutor`, `CpuColdExecutor`), allowing real
//!    Vulkan `1.3+`, pure-CPU fallback, and deterministic mock testing without duplicate code.
//! 3. **Combine** partial expert outputs strictly in exact integer/dyadic arithmetic using
//!    `moe_combine_exact::combine_moe_fp32_bits_superacc_i128` (`FP32` partials) or
//!    `combine_moe_bf16_sticky_i64` (`BF16` outputs), guaranteeing bit-exact order-independence
//!    across arbitrary CPU/GPU partition splits (`Core Rule 14`).
//!
//! Used by: `hybrid_parity_tests`, top-level `nvfp4_hybrid_cpu_gpu` runtime.
//! Calls: `super::moe_combine_exact`, `super::moe_topk::MoERoutePair`.

use std::collections::BTreeSet;

use super::moe_combine_exact::{combine_moe_bf16_sticky_i64, combine_moe_fp32_bits_superacc_i128};
use super::moe_topk::MoERoutePair;

/// Target execution tier for a single routed `(token, slot, expert)` pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertPlacement {
    /// Expert is resident in primary GPU VRAM (`Tier 1`).
    GpuHot,
    /// Expert is cold on host and scheduled for PCIe/DMA streaming to GPU (`Tier 2`).
    GpuColdSdma,
    /// Expert is cold on host and executed on the CPU worker pool (`Tier 3`).
    CpuCold,
}

/// Layer routing partition across GPU-hot, GPU-cold-SDMA, and CPU-cold execution tiers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerRoutePartition {
    /// Distinct expert IDs resident in primary GPU VRAM.
    pub gpu_hot_experts: Vec<u32>,
    /// Distinct cold expert IDs streamed to GPU via DMA/SDMA.
    pub gpu_cold_sdma_experts: Vec<u32>,
    /// Distinct cold expert IDs executed on the CPU thread pool.
    pub cpu_cold_experts: Vec<u32>,
    /// Per-pair placement corresponding 1-to-1 with the input `routes` slice.
    pub pair_placements: Vec<ExpertPlacement>,
}

impl LayerRoutePartition {
    /// Return flat pair indices assigned to `target`.
    pub fn pair_indices_for(&self, target: ExpertPlacement) -> Vec<usize> {
        self.pair_placements
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| (p == target).then_some(i))
            .collect()
    }
}

/// Configuration controlling how cold experts are split between GPU SDMA and CPU execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridColdSplitPolicy {
    /// Maximum batch token count `M` where cold SDMA is suppressed (`0` in Regime B `M <= 4`).
    pub suppress_sdma_max_tokens: usize,
    /// Prefill threshold `M` above which DMA owns **all** cold experts (`M > 16` -> `cpu = 0`).
    pub prefill_all_dma_min_tokens: usize,
    /// Numerator / denominator fraction of cold experts assigned to GPU SDMA (`1 / 3` default).
    pub sdma_cold_numerator: usize,
    pub sdma_cold_denominator: usize,
    /// When `false`, forces all cold experts onto CPU (pure CPU cold fallback).
    pub enable_gpu_cold_sdma: bool,
}

impl Default for HybridColdSplitPolicy {
    fn default() -> Self {
        Self {
            suppress_sdma_max_tokens: 4,
            prefill_all_dma_min_tokens: 17,
            sdma_cold_numerator: 1,
            sdma_cold_denominator: 3,
            enable_gpu_cold_sdma: true,
        }
    }
}

impl HybridColdSplitPolicy {
    /// Compute the exact integer target count of cold experts assigned to GPU SDMA.
    #[inline]
    pub fn target_sdma_cold_count(&self, num_tokens: usize, num_cold_unique: usize) -> usize {
        if !self.enable_gpu_cold_sdma || num_cold_unique == 0 {
            return 0;
        }
        if num_tokens >= self.prefill_all_dma_min_tokens {
            return num_cold_unique;
        }
        if num_tokens >= 2 && num_tokens <= self.suppress_sdma_max_tokens {
            return 0;
        }
        if self.sdma_cold_denominator == 0 {
            return 0;
        }
        num_cold_unique
            .saturating_mul(self.sdma_cold_numerator)
            / self.sdma_cold_denominator
    }
}

/// Pure deterministic partitioner dividing routed pairs across `GpuHot`, `GpuColdSdma`, and `CpuCold`.
///
/// Uses `BTreeSet` so distinct expert ordering is strictly deterministic across OSes and runs.
/// `is_gpu_resident(expert_id)` identifies VRAM-resident experts; `is_peer_owned(expert_id)`
/// optionally excludes experts owned by a helper peer card from primary GPU cold promotion.
pub fn partition_layer_routes(
    routes: &[MoERoutePair],
    num_tokens: usize,
    policy: HybridColdSplitPolicy,
    is_gpu_resident: &dyn Fn(u32) -> bool,
    is_peer_owned: Option<&dyn Fn(u32) -> bool>,
) -> LayerRoutePartition {
    let mut gpu_hot_set = BTreeSet::new();
    let mut cold_candidates = BTreeSet::new();

    for r in routes {
        if is_gpu_resident(r.expert_id) {
            gpu_hot_set.insert(r.expert_id);
        } else {
            cold_candidates.insert(r.expert_id);
        }
    }

    let cold_total = cold_candidates.len();
    let sdma_budget = policy.target_sdma_cold_count(num_tokens, cold_total);

    let mut gpu_cold_sdma_set = BTreeSet::new();
    let mut cpu_cold_set = BTreeSet::new();

    for eid in cold_candidates {
        let owned_by_peer = is_peer_owned.map_or(false, |f| f(eid));
        if !owned_by_peer && gpu_cold_sdma_set.len() < sdma_budget {
            gpu_cold_sdma_set.insert(eid);
        } else {
            cpu_cold_set.insert(eid);
        }
    }

    let pair_placements = routes
        .iter()
        .map(|r| {
            if gpu_hot_set.contains(&r.expert_id) {
                ExpertPlacement::GpuHot
            } else if gpu_cold_sdma_set.contains(&r.expert_id) {
                ExpertPlacement::GpuColdSdma
            } else {
                ExpertPlacement::CpuCold
            }
        })
        .collect();

    LayerRoutePartition {
        gpu_hot_experts: gpu_hot_set.into_iter().collect(),
        gpu_cold_sdma_experts: gpu_cold_sdma_set.into_iter().collect(),
        cpu_cold_experts: cpu_cold_set.into_iter().collect(),
        pair_placements,
    }
}

/// Trait implemented by the GPU hot-expert execution path (e.g. Vulkan `1.3+` `nvfp4_e2m1_delta4_scales`).
pub trait GpuHotExecutor {
    /// Execute routed pairs placed on `GpuHot` and write raw `BF16` outputs for each pair index
    /// into `pair_outputs_bf16[pair_idx][0..hidden_dim]`.
    fn execute_gpu_hot_bf16(
        &mut self,
        layer_index: usize,
        routes: &[MoERoutePair],
        pair_indices: &[usize],
        hidden_dim: usize,
        pair_outputs_bf16: &mut [Vec<u16>],
    ) -> Result<(), String>;
}

/// Trait implemented by the GPU cold-expert PCIe/DMA streaming path.
pub trait GpuColdSdmaExecutor {
    /// Stream cold experts on demand, execute routed pairs placed on `GpuColdSdma`, and write
    /// raw `BF16` outputs into `pair_outputs_bf16[pair_idx][0..hidden_dim]`.
    fn execute_gpu_cold_sdma_bf16(
        &mut self,
        layer_index: usize,
        routes: &[MoERoutePair],
        pair_indices: &[usize],
        cold_expert_ids: &[u32],
        hidden_dim: usize,
        pair_outputs_bf16: &mut [Vec<u16>],
    ) -> Result<(), String>;
}

/// Trait implemented by the portable pure-integer CPU expert worker pool.
pub trait CpuColdExecutor {
    /// Execute routed pairs placed on `CpuCold` and write raw `BF16` outputs into
    /// `pair_outputs_bf16[pair_idx][0..hidden_dim]`.
    fn execute_cpu_cold_bf16(
        &mut self,
        layer_index: usize,
        routes: &[MoERoutePair],
        pair_indices: &[usize],
        hidden_dim: usize,
        pair_outputs_bf16: &mut [Vec<u16>],
    ) -> Result<(), String>;
}

/// Execute one hybrid MoE layer for `BF16` expert outputs and combine deterministically via
/// `StickyAccI64` (`single final IEEE-754 RNE cast`, `0` float accumulators).
///
/// The resulting `out_tokens_bf16` (`[num_tokens * hidden_dim]`) is bit-for-bit identical
/// regardless of which subset of experts ran on GPU-hot, GPU-cold-SDMA, or CPU-cold, provided
/// each executor produces identical per-pair `BF16` outputs.
#[allow(clippy::too_many_arguments)]
pub fn run_hybrid_moe_layer_bf16(
    layer_index: usize,
    num_tokens: usize,
    top_k: usize,
    hidden_dim: usize,
    routes: &[MoERoutePair],
    route_weights_f32_bits: &[u32],
    shared_per_token: Option<(&[u16], &[u32])>,
    partition: &LayerRoutePartition,
    gpu_hot: &mut dyn GpuHotExecutor,
    gpu_cold_sdma: &mut dyn GpuColdSdmaExecutor,
    cpu_cold: &mut dyn CpuColdExecutor,
    out_tokens_bf16: &mut [u16],
) -> Result<(), String> {
    let expected_pairs = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| "run_hybrid_moe_layer_bf16: num_tokens * top_k overflow".to_string())?;
    if routes.len() != expected_pairs || route_weights_f32_bits.len() != expected_pairs {
        return Err(format!(
            "run_hybrid_moe_layer_bf16: expected {expected_pairs} pairs, got routes={} weights={}",
            routes.len(),
            route_weights_f32_bits.len()
        ));
    }
    if partition.pair_placements.len() != expected_pairs {
        return Err(format!(
            "run_hybrid_moe_layer_bf16: partition length ({}) != expected_pairs ({expected_pairs})",
            partition.pair_placements.len()
        ));
    }
    let expected_out = num_tokens
        .checked_mul(hidden_dim)
        .ok_or_else(|| "run_hybrid_moe_layer_bf16: output buffer overflow".to_string())?;
    if out_tokens_bf16.len() < expected_out {
        return Err(format!(
            "run_hybrid_moe_layer_bf16: out_tokens_bf16 too short ({} < {expected_out})",
            out_tokens_bf16.len()
        ));
    }
    if let Some((sh, sg)) = shared_per_token {
        if sh.len() < expected_out || sg.len() < num_tokens {
            return Err("run_hybrid_moe_layer_bf16: shared expert buffer too short".to_string());
        }
    }

    let mut pair_outputs_bf16: Vec<Vec<u16>> = (0..expected_pairs)
        .map(|_| vec![0u16; hidden_dim])
        .collect();

    let hot_indices = partition.pair_indices_for(ExpertPlacement::GpuHot);
    let sdma_indices = partition.pair_indices_for(ExpertPlacement::GpuColdSdma);
    let cpu_indices = partition.pair_indices_for(ExpertPlacement::CpuCold);

    if !hot_indices.is_empty() {
        gpu_hot.execute_gpu_hot_bf16(
            layer_index,
            routes,
            &hot_indices,
            hidden_dim,
            &mut pair_outputs_bf16,
        )?;
    }
    if !sdma_indices.is_empty() {
        gpu_cold_sdma.execute_gpu_cold_sdma_bf16(
            layer_index,
            routes,
            &sdma_indices,
            &partition.gpu_cold_sdma_experts,
            hidden_dim,
            &mut pair_outputs_bf16,
        )?;
    }
    if !cpu_indices.is_empty() {
        cpu_cold.execute_cpu_cold_bf16(
            layer_index,
            routes,
            &cpu_indices,
            hidden_dim,
            &mut pair_outputs_bf16,
        )?;
    }

    let mut row_refs: Vec<&[u16]> = Vec::with_capacity(top_k);
    for tok in 0..num_tokens {
        let base = tok * top_k;
        row_refs.clear();
        for slot in 0..top_k {
            row_refs.push(&pair_outputs_bf16[base + slot]);
        }
        let shared = shared_per_token.map(|(sh, sg)| {
            let s_off = tok * hidden_dim;
            (&sh[s_off..s_off + hidden_dim], sg[tok])
        });
        let o_off = tok * hidden_dim;
        combine_moe_bf16_sticky_i64(
            &row_refs,
            &route_weights_f32_bits[base..base + top_k],
            shared,
            hidden_dim,
            &mut out_tokens_bf16[o_off..o_off + hidden_dim],
        )?;
    }

    Ok(())
}

/// Merge GPU and CPU pre-accumulated `FP32`-bit partial sums for a single token deterministically
/// via isolated `StickySuperAccI128` (`Core Rule 14`, §3.4 — e.g. doorbell `y_f32` + GPU partial).
#[inline]
pub fn merge_hybrid_fp32_partials_superacc_i128(
    gpu_partial_f32_bits: &[u32],
    cpu_partial_f32_bits: &[u32],
    hidden_dim: usize,
    out_f32_bits: &mut [u32],
) -> Result<(), String> {
    combine_moe_fp32_bits_superacc_i128(
        &[gpu_partial_f32_bits, cpu_partial_f32_bits],
        None,
        None,
        hidden_dim,
        out_f32_bits,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockExecutor {
        scale_tag: u16,
    }

    impl MockExecutor {
        fn fill_pair(&self, expert_id: u32, hidden_dim: usize, dst: &mut [u16]) {
            // Exact small BF16 integers encoding expert_id + col so partition invariance is verifiable.
            for (c, slot) in dst.iter_mut().take(hidden_dim).enumerate() {
                let val = (expert_id + 1) * 2 + (c as u32);
                // Convert small integer (1..=64) to BF16 bits via pure integer bit math.
                let msb = 31 - val.leading_zeros();
                let biased_exp = 127 + msb;
                let mant = (val << (7 - msb)) & 0x7F;
                *slot = ((biased_exp as u16) << 7) | (mant as u16);
                let _ = self.scale_tag;
            }
        }
    }

    impl GpuHotExecutor for MockExecutor {
        fn execute_gpu_hot_bf16(
            &mut self,
            _layer_index: usize,
            routes: &[MoERoutePair],
            pair_indices: &[usize],
            hidden_dim: usize,
            pair_outputs_bf16: &mut [Vec<u16>],
        ) -> Result<(), String> {
            for &idx in pair_indices {
                self.fill_pair(routes[idx].expert_id, hidden_dim, &mut pair_outputs_bf16[idx]);
            }
            Ok(())
        }
    }

    impl GpuColdSdmaExecutor for MockExecutor {
        fn execute_gpu_cold_sdma_bf16(
            &mut self,
            _layer_index: usize,
            routes: &[MoERoutePair],
            pair_indices: &[usize],
            _cold_expert_ids: &[u32],
            hidden_dim: usize,
            pair_outputs_bf16: &mut [Vec<u16>],
        ) -> Result<(), String> {
            for &idx in pair_indices {
                self.fill_pair(routes[idx].expert_id, hidden_dim, &mut pair_outputs_bf16[idx]);
            }
            Ok(())
        }
    }

    impl CpuColdExecutor for MockExecutor {
        fn execute_cpu_cold_bf16(
            &mut self,
            _layer_index: usize,
            routes: &[MoERoutePair],
            pair_indices: &[usize],
            hidden_dim: usize,
            pair_outputs_bf16: &mut [Vec<u16>],
        ) -> Result<(), String> {
            for &idx in pair_indices {
                self.fill_pair(routes[idx].expert_id, hidden_dim, &mut pair_outputs_bf16[idx]);
            }
            Ok(())
        }
    }

    #[test]
    fn test_cold_split_policy_three_regimes() {
        let p = HybridColdSplitPolicy::default();
        assert_eq!(p.target_sdma_cold_count(1, 10), 3); // Regime A: floor(10/3)
        assert_eq!(p.target_sdma_cold_count(2, 10), 0); // Regime B M<=4: suppressed
        assert_eq!(p.target_sdma_cold_count(4, 10), 0);
        assert_eq!(p.target_sdma_cold_count(8, 10), 3); // Regime B M=5..16: 1/3
        assert_eq!(p.target_sdma_cold_count(17, 10), 10); // Regime C M>16: all cold DMA
    }

    #[test]
    fn test_partition_respects_peer_ownership_and_is_bit_exact_invariant() {
        let routes: Vec<MoERoutePair> = [0u32, 1, 2, 3, 4, 5, 6, 7]
            .iter()
            .enumerate()
            .map(|(slot, &eid)| MoERoutePair {
                token_index: 0,
                route_slot: slot as u32,
                expert_id: eid,
                logit_bf16_bits: 0x3F80,
            })
            .collect();
        let weights = [0x3F80_0000u32; 8];
        let policy = HybridColdSplitPolicy::default();

        // Partition A: 0,1 hot; expert 2 owned by peer -> forced to CPU; remaining cold split 1/3 SDMA.
        let part_a = partition_layer_routes(
            &routes,
            1,
            policy,
            &|e| e < 2,
            Some(&|e| e == 2),
        );
        assert_eq!(part_a.gpu_hot_experts, vec![0, 1]);
        assert!(part_a.cpu_cold_experts.contains(&2));
        assert_eq!(part_a.gpu_cold_sdma_experts.len(), 2); // floor(6/3) = 2
        assert_eq!(part_a.cpu_cold_experts.len(), 4);

        // Partition B: all cold on CPU.
        let part_b = partition_layer_routes(&routes, 1, policy, &|_| false, None);

        let mut out_a = [0u16; 4];
        let mut out_b = [0u16; 4];
        let mut gpu_h = MockExecutor { scale_tag: 1 };
        let mut gpu_c = MockExecutor { scale_tag: 2 };
        let mut cpu_c = MockExecutor { scale_tag: 3 };

        run_hybrid_moe_layer_bf16(
            0,
            1,
            8,
            4,
            &routes,
            &weights,
            None,
            &part_a,
            &mut gpu_h,
            &mut gpu_c,
            &mut cpu_c,
            &mut out_a,
        )
        .unwrap();
        run_hybrid_moe_layer_bf16(
            0,
            1,
            8,
            4,
            &routes,
            &weights,
            None,
            &part_b,
            &mut gpu_h,
            &mut gpu_c,
            &mut cpu_c,
            &mut out_b,
        )
        .unwrap();
        assert_eq!(out_a, out_b);
    }
}
