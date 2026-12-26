// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-integer three-regime DMA / CPU MoE split planner for hybrid `NVFP4` execution
//! (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/dma_regime_planner.rs`).
//!
//! Ported from `01_deepseek_strata_nvfp4/dma_moe_simulator.py` and `expert_pcie_share` in
//! `Strata-orig/src/core/expert_source.cpp`, replacing all Python/C++ floating-point arithmetic
//! with exact `u64` / `u128` fixed-point and nanosecond integer math (`0` `f32`/`f64`).
//!
//! Regimes:
//! - `DecodeZeroCopy` (`M = 1`): coalesced decode with zero-copy CPU combine and doorbell sync.
//! - `BatchDedupVnni` (`2..=16`): batched deduplication with PCIe contention cap (`sdma = 0` for `M <= 4`).
//! - `PrefillSdma` (`M > 16`): `16`-row tiled prefill where async DMA streams all cold experts (`cpu = 0`).
//!
//! Used by: hybrid CPU+GPU MoE scheduler and roofline telemetry in `nvfp4_hybrid_cpu_gpu`.
//! Calls: Rust `std` only.

/// Default PCIe cold-expert numerator in `Q8` (`64 / 256 = 1/4 = 25%`) for `NVFP4` blobs
/// (`Strata-orig/docs/NVFP4.md`).
pub const PCIE_SHARE_NVFP4_Q8: u32 = 64;

/// Default maximum batch size for the `BatchDedupVnni` regime.
pub const BATCH_REGIME_MAX_TOKENS: u32 = 16;

/// Maximum batch size for which PCIe cold-expert streaming stays disabled to avoid contention.
pub const PCIE_CAP_DISABLE_MAX_TOKENS: u32 = 4;

const ONE_Q62: u128 = 1u128 << 62;
const HALF_Q62: u128 = 1u128 << 61;
const NANOS_PER_SECOND: u128 = 1_000_000_000;

/// Active MoE execution regime selected by token batch size `M`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridMoeRegime {
    /// `M = 1`: coalesced decode with zero-copy CPU combine and doorbell handoff.
    DecodeZeroCopy,
    /// `2 <= M <= 16`: deduplicated matrix-core hot experts + CPU/DMA cold split.
    BatchDedupVnni,
    /// `M > 16`: `16`-row matrix-core prefill tiles + double-buffered DMA for all cold experts.
    PrefillSdma,
}

/// Pure-integer hardware and model geometry parameters for the 3-regime split planner.
///
/// Defaults match the `R9700 gfx1201 + 16-core CPU + 48L x 512E NVFP4 Top-10` reference calibration
/// from `01_deepseek_strata_nvfp4/dma_moe_simulator.py`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridMoeCostParams {
    pub num_layers: u64,
    pub num_routed_experts: u32,
    pub top_k: u32,
    pub expert_bytes: u64,
    pub vram_total_bytes: u64,
    pub vram_reserve_bytes: u64,
    pub hot_experts_total: u32,
    /// Expected VRAM hit mass in basis points (`7_200 = 72.00%`).
    pub hot_hit_rate_bps: u32,
    pub vram_bw_bytes_per_sec: u64,
    pub pcie_bw_bytes_per_sec: u64,
    pub cpu_aggregate_bw_bytes_per_sec: u64,
    pub cpu_per_core_bw_bytes_per_sec: u64,
    pub cpu_cores: u32,
    pub cpu_batch_tokens_per_pass: u32,
    pub gpu_launch_ns: u64,
    pub doorbell_ns: u64,
    pub combine_ns: u64,
    /// Peak matrix-core throughput in FLOPs per nanosecond (`60 TFLOPS = 60_000 FLOP/ns`).
    pub peak_matrix_core_flops_per_ns: u64,
    /// Exact FLOPs for one token routed through one expert (`gate + up + down`).
    pub flops_per_row_expert: u64,
    pub row_compute_ns: u64,
    pub task_setup_ns: u64,
}

impl Default for HybridMoeCostParams {
    fn default() -> Self {
        Self {
            num_layers: 48,
            num_routed_experts: 512,
            top_k: 10,
            expert_bytes: 2_768_896,
            vram_total_bytes: 32_768 * 1_048_576,
            vram_reserve_bytes: 1_536 * 1_048_576,
            hot_experts_total: 7_700,
            hot_hit_rate_bps: 7_200,
            vram_bw_bytes_per_sec: 640_000_000_000,
            pcie_bw_bytes_per_sec: 52_000_000_000,
            cpu_aggregate_bw_bytes_per_sec: 112_000_000_000,
            cpu_per_core_bw_bytes_per_sec: 11_200_000_000,
            cpu_cores: 16,
            cpu_batch_tokens_per_pass: 4,
            gpu_launch_ns: 110_000,
            doorbell_ns: 360_000,
            combine_ns: 120_000,
            peak_matrix_core_flops_per_ns: 60_000,
            flops_per_row_expert: 3 * 640 * 2_560 * 2,
            row_compute_ns: 6_000,
            task_setup_ns: 8_000,
        }
    }
}

/// Deterministic integer step breakdown returned by `plan_hybrid_moe_step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridMoeStepPlan {
    pub batch_tokens: u32,
    pub regime: HybridMoeRegime,
    pub unique_experts_per_layer: u32,
    pub hot_experts: u32,
    pub cold_experts: u32,
    pub sdma_experts: u32,
    pub cpu_experts: u32,
    pub m16_tiles: u32,
    pub gpu_ns: u64,
    pub cpu_ns: u64,
    pub total_step_ns: u64,
}

impl HybridMoeStepPlan {
    /// Integer nanoseconds per token (rounded up so latency is never understated).
    #[inline]
    pub fn ns_per_token(&self) -> u64 {
        if self.batch_tokens == 0 {
            return 0;
        }
        div_ceil_u128(self.total_step_ns as u128, self.batch_tokens as u128) as u64
    }

    /// Integer throughput in hundredths of tokens per second (`3422 == 34.22 tok/s`).
    #[inline]
    pub fn tokens_per_sec_x100(&self) -> u64 {
        if self.total_step_ns == 0 {
            return 0;
        }
        let num = (self.batch_tokens as u128) * NANOS_PER_SECOND * 100;
        ((num + (self.total_step_ns as u128) / 2) / (self.total_step_ns as u128)) as u64
    }
}

/// Compute how many missed experts go to PCIe/DMA using exact `Q8` fixed-point scaling,
/// matching `Strata-orig/src/core/expert_source.cpp::expert_pcie_share`.
///
/// When `min_one_for_multi_miss` is `true` and `n_miss >= 2`, rounds a zero share up to `1`.
#[inline]
pub fn expert_pcie_share(n_miss: u32, pcie_num_q8: u32, min_one_for_multi_miss: bool) -> u32 {
    if n_miss == 0 || pcie_num_q8 == 0 {
        return 0;
    }
    let mut share = (((n_miss as u64) * (pcie_num_q8 as u64)) >> 8) as u32;
    if min_one_for_multi_miss && share == 0 && n_miss >= 2 {
        share = 1;
    }
    share.min(n_miss)
}

/// Default `g_target` cold-expert DMA split (`n_cold / 3`) from `dma_moe_simulator.py`.
#[inline]
pub fn default_dma_cold_target(n_cold: u32) -> u32 {
    n_cold / 3
}

/// Estimate expected distinct experts hit in one layer by `batch_tokens` tokens using exact
/// `Q62` `u128` exponentiation by squaring (`0` floating-point ops):
/// `round(N * (1 - (1 - K / N)^M))`, clamped to `min(M * K, N)`.
pub fn estimate_unique_experts(batch_tokens: u32, num_routed: u32, top_k: u32) -> u32 {
    if batch_tokens == 0 || num_routed == 0 || top_k == 0 {
        return 0;
    }
    if top_k >= num_routed {
        return num_routed;
    }
    let max_possible = (batch_tokens as u64)
        .saturating_mul(top_k as u64)
        .min(num_routed as u64) as u32;
    let den = num_routed as u128;
    let num = (num_routed - top_k) as u128;
    let base_q62 = ((num << 62) + (den / 2)) / den;
    let surv_q62 = pow_q62(base_q62, batch_tokens);
    let miss_q62 = ONE_Q62.saturating_sub(surv_q62);
    let rounded = (((num_routed as u128) * miss_q62) + HALF_Q62) >> 62;
    (rounded as u32).min(max_possible)
}

/// Compute the deterministic integer 3-regime execution plan for `batch_tokens`.
/// Note: `batch_tokens == 0` is clamped to `1` to match `dma_moe_simulator.py` and keep
/// `ns_per_token()` division well-defined.
pub fn plan_hybrid_moe_step(params: &HybridMoeCostParams, batch_tokens: u32) -> HybridMoeStepPlan {
    let m = batch_tokens.max(1);
    let hot_per_layer = if params.num_layers == 0 {
        0
    } else {
        (params.hot_experts_total as u64 / params.num_layers) as u32
    };
    let uniq = estimate_unique_experts(m, params.num_routed_experts, params.top_k);
    let hot_est = (((uniq as u64) * (params.hot_hit_rate_bps as u64)) + 5_000) / 10_000;
    let hot = (hot_est as u32).min(hot_per_layer).min(uniq);
    let cold = uniq - hot;

    if m == 1 {
        let sdma = default_dma_cold_target(cold);
        let cpu_e = cold - sdma;
        let gpu_layer_ns = params
            .gpu_launch_ns
            .saturating_add(transfer_ns(
                (hot as u64).saturating_mul(params.expert_bytes),
                params.vram_bw_bytes_per_sec,
            ));
        let cpu_bw = effective_cpu_bw_bytes_per_sec(params, cpu_e.saturating_mul(2));
        let cpu_stream_ns = transfer_ns(
            (cpu_e as u64).saturating_mul(params.expert_bytes),
            cpu_bw,
        );
        let cpu_setup_ns = (cpu_e as u64)
            .saturating_mul(2)
            .saturating_mul(params.task_setup_ns);
        let cpu_layer_ns = cpu_stream_ns.max(cpu_setup_ns);
        let gpu_ns = params.num_layers.saturating_mul(gpu_layer_ns);
        let cpu_ns = params.num_layers.saturating_mul(cpu_layer_ns);
        let doorbell_total = params.num_layers.saturating_mul(params.doorbell_ns);
        return HybridMoeStepPlan {
            batch_tokens: m,
            regime: HybridMoeRegime::DecodeZeroCopy,
            unique_experts_per_layer: uniq,
            hot_experts: hot,
            cold_experts: cold,
            sdma_experts: sdma,
            cpu_experts: cpu_e,
            m16_tiles: 1,
            gpu_ns,
            cpu_ns,
            total_step_ns: gpu_ns.saturating_add(doorbell_total).saturating_add(cpu_ns),
        };
    }

    let tiles = if m <= BATCH_REGIME_MAX_TOKENS {
        1
    } else {
        m.div_ceil(16)
    };
    let vram_bw_ns = transfer_ns(
        (hot as u64).saturating_mul(params.expert_bytes),
        params.vram_bw_bytes_per_sec,
    );
    let hot_compute_ns = if params.peak_matrix_core_flops_per_ns == 0 {
        0
    } else {
        let rows_factor = if m <= BATCH_REGIME_MAX_TOKENS {
            m as u128
        } else {
            tiles as u128
        };
        let total_flops = (hot as u128) * rows_factor * (params.flops_per_row_expert as u128);
        div_ceil_u128(total_flops, params.peak_matrix_core_flops_per_ns as u128) as u64
    };
    let vram_layer_ns = vram_bw_ns.max(hot_compute_ns);

    if m <= BATCH_REGIME_MAX_TOKENS {
        let sdma = if m <= PCIE_CAP_DISABLE_MAX_TOKENS {
            0
        } else {
            default_dma_cold_target(cold)
        };
        let cpu_e = cold - sdma;
        let passes = m.div_ceil(params.cpu_batch_tokens_per_pass.max(1)) as u64;
        let cpu_tasks = cpu_e.saturating_mul(2);
        let cpu_bw = effective_cpu_bw_bytes_per_sec(params, cpu_tasks);
        let cpu_stream_ns = transfer_ns(
            (cpu_e as u64).saturating_mul(params.expert_bytes),
            cpu_bw,
        );
        let cpu_compute_ns = (cpu_e as u64)
            .saturating_mul(params.row_compute_ns)
            .saturating_mul(passes);
        let cpu_setup_total_ns = (cpu_tasks as u64).saturating_mul(params.task_setup_ns);
        let cores = params.cpu_cores.max(1);
        let cpu_wave_setup_ns =
            (cpu_tasks.div_ceil(cores) as u64).saturating_mul(params.task_setup_ns);
        let cpu_layer_ns = cpu_stream_ns
            .max(cpu_compute_ns)
            .max(cpu_setup_total_ns)
            .max(cpu_wave_setup_ns);
        let sdma_layer_ns = transfer_ns(
            (sdma as u64).saturating_mul(params.expert_bytes),
            params.pcie_bw_bytes_per_sec,
        );
        let gpu_layer_body_ns = vram_layer_ns.max(sdma_layer_ns);
        let gpu_ns = params
            .num_layers
            .saturating_mul(params.gpu_launch_ns.saturating_add(gpu_layer_body_ns));
        let cpu_ns = params.num_layers.saturating_mul(cpu_layer_ns);
        let overhead_ns = params
            .num_layers
            .saturating_mul(params.gpu_launch_ns.saturating_add(params.combine_ns));
        let overlapped_ns = params.num_layers.saturating_mul(gpu_layer_body_ns.max(cpu_layer_ns));
        return HybridMoeStepPlan {
            batch_tokens: m,
            regime: HybridMoeRegime::BatchDedupVnni,
            unique_experts_per_layer: uniq,
            hot_experts: hot,
            cold_experts: cold,
            sdma_experts: sdma,
            cpu_experts: cpu_e,
            m16_tiles: 1,
            gpu_ns,
            cpu_ns,
            total_step_ns: overhead_ns.saturating_add(overlapped_ns),
        };
    }

    let sdma = cold;
    let load_layer_ns = transfer_ns(
        (sdma as u64).saturating_mul(params.expert_bytes),
        params.pcie_bw_bytes_per_sec,
    );
    let exposed_ns = load_layer_ns.saturating_sub(vram_layer_ns);
    let gpu_layer_body_ns = vram_layer_ns.saturating_add(exposed_ns);
    let gpu_ns = params
        .num_layers
        .saturating_mul(params.gpu_launch_ns.saturating_add(gpu_layer_body_ns));
    let overhead_ns = params
        .num_layers
        .saturating_mul(params.gpu_launch_ns.saturating_add(params.combine_ns));
    let body_total_ns = params.num_layers.saturating_mul(gpu_layer_body_ns);
    HybridMoeStepPlan {
        batch_tokens: m,
        regime: HybridMoeRegime::PrefillSdma,
        unique_experts_per_layer: uniq,
        hot_experts: hot,
        cold_experts: cold,
        sdma_experts: sdma,
        cpu_experts: 0,
        m16_tiles: tiles,
        gpu_ns,
        cpu_ns: 0,
        total_step_ns: overhead_ns.saturating_add(body_total_ns),
    }
}

#[inline]
fn effective_cpu_bw_bytes_per_sec(params: &HybridMoeCostParams, n_tasks: u32) -> u64 {
    let tasks = n_tasks.max(1) as u64;
    let cores = params.cpu_cores.max(1) as u64;
    params
        .cpu_aggregate_bw_bytes_per_sec
        .min(cores.saturating_mul(params.cpu_per_core_bw_bytes_per_sec))
        .min(tasks.saturating_mul(params.cpu_per_core_bw_bytes_per_sec))
        .max(1)
}

#[inline]
fn transfer_ns(bytes: u64, bw_bytes_per_sec: u64) -> u64 {
    if bytes == 0 || bw_bytes_per_sec == 0 {
        return 0;
    }
    div_ceil_u128((bytes as u128) * NANOS_PER_SECOND, bw_bytes_per_sec as u128) as u64
}

#[inline]
fn mul_q62(a: u128, b: u128) -> u128 {
    // a, b <= 2^62 => a * b <= 2^124, leaving 4 headroom bits in u128.
    ((a * b) + HALF_Q62) >> 62
}

#[inline]
fn pow_q62(mut base: u128, mut exp: u32) -> u128 {
    let mut acc = ONE_Q62;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = mul_q62(acc, base);
        }
        exp >>= 1;
        if exp > 0 {
            base = mul_q62(base, base);
        }
    }
    acc
}

#[inline]
fn div_ceil_u128(num: u128, den: u128) -> u128 {
    debug_assert!(den > 0);
    if num == 0 {
        0
    } else {
        (num + den - 1) / den
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unique_experts_matches_simulator_reference_and_is_monotonic() {
        assert_eq!(estimate_unique_experts(1, 512, 10), 10);
        assert_eq!(estimate_unique_experts(8, 512, 10), 75);
        assert_eq!(estimate_unique_experts(64, 512, 10), 367);
        assert!(estimate_unique_experts(4096, 512, 10) <= 512);
        let mut prev = 0;
        for m in 1..=2048 {
            let cur = estimate_unique_experts(m, 512, 10);
            assert!(cur >= prev, "non-monotonic at m={m}: {cur} < {prev}");
            prev = cur;
        }
    }

    #[test]
    fn test_expert_pcie_share_and_default_dma_target() {
        assert_eq!(expert_pcie_share(0, PCIE_SHARE_NVFP4_Q8, true), 0);
        assert_eq!(expert_pcie_share(2, PCIE_SHARE_NVFP4_Q8, false), 0);
        assert_eq!(expert_pcie_share(2, PCIE_SHARE_NVFP4_Q8, true), 1);
        assert_eq!(expert_pcie_share(8, PCIE_SHARE_NVFP4_Q8, false), 2);
        assert_eq!(expert_pcie_share(10, 512, false), 10);
        let got: Vec<u32> = [2, 4, 5, 6, 7, 10]
            .iter()
            .map(|&n| default_dma_cold_target(n))
            .collect();
        assert_eq!(got, vec![0, 1, 1, 2, 2, 3]);
    }

    #[test]
    fn test_three_regime_planner_matches_simulator_invariants() {
        let p = HybridMoeCostParams::default();
        assert_eq!(plan_hybrid_moe_step(&p, 1).regime, HybridMoeRegime::DecodeZeroCopy);
        assert_eq!(plan_hybrid_moe_step(&p, 2).regime, HybridMoeRegime::BatchDedupVnni);
        assert_eq!(plan_hybrid_moe_step(&p, 16).regime, HybridMoeRegime::BatchDedupVnni);
        assert_eq!(plan_hybrid_moe_step(&p, 17).regime, HybridMoeRegime::PrefillSdma);
        assert_eq!(plan_hybrid_moe_step(&p, 64).regime, HybridMoeRegime::PrefillSdma);

        // VRAM budget invariant: 7,700 experts fit under 32 GiB - 1.5 GiB reserve.
        assert!(
            (p.hot_experts_total as u64) * p.expert_bytes
                <= p.vram_total_bytes - p.vram_reserve_bytes
        );

        let s1 = plan_hybrid_moe_step(&p, 1);
        assert_eq!(s1.cpu_experts + s1.sdma_experts, s1.cold_experts);
        assert!(s1.total_step_ns >= 27_730_000 && s1.total_step_ns <= 30_730_000);
        assert!(s1.tokens_per_sec_x100() >= 3_222 && s1.tokens_per_sec_x100() <= 3_622);

        // PCIe contention cap disabled for M <= 4, active for M > 4.
        assert_eq!(plan_hybrid_moe_step(&p, 4).sdma_experts, 0);
        assert!(plan_hybrid_moe_step(&p, 8).sdma_experts > 0);

        for &m in &[2u32, 8, 32] {
            let s = plan_hybrid_moe_step(&p, m);
            assert_eq!(s.cpu_experts + s.sdma_experts, s.cold_experts);
        }
        assert_eq!(
            [32u32, 48, 64, 96].map(|m| plan_hybrid_moe_step(&p, m).m16_tiles),
            [2, 3, 4, 6]
        );

        let batch: Vec<_> = [2u32, 4, 8, 16].into_iter().map(|m| plan_hybrid_moe_step(&p, m)).collect();
        assert!(batch.windows(2).all(|w| w[1].total_step_ns >= w[0].total_step_ns));
        assert!(batch.last().unwrap().total_step_ns < 80_000_000);
        assert!(batch.windows(2).all(|w| w[1].tokens_per_sec_x100() >= w[0].tokens_per_sec_x100()));

        let prefill: Vec<_> = [64u32, 128, 256].into_iter().map(|m| plan_hybrid_moe_step(&p, m)).collect();
        assert!(prefill.windows(2).all(|w| w[1].tokens_per_sec_x100() >= w[0].tokens_per_sec_x100()));
        assert!(prefill.last().unwrap().ns_per_token() < 5_000_000);
        assert!(prefill.iter().all(|s| s.cpu_experts == 0));
    }
}
