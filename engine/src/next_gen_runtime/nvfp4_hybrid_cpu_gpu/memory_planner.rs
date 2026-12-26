// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-integer geometry-derived VRAM and host-RAM memory planner for hybrid `NVFP4` execution
//! (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/memory_planner.rs`).
//!
//! Ported from `Strata/Strata/include/strata/plan/plan.hpp` and `src/plan/plan_main.cpp`.
//! Derives non-evictable recurrent/conv state and per-token KV + indexer cache bytes directly
//! from model geometry rather than hand-transcribed tables, and refuses (`MemoryPlanError`)
//! whenever fixed costs plus requested context exceed the available VRAM pool instead of
//! silently overcommitting at runtime.
//!
//! All arithmetic is checked `u64` integer math (`0` `f32`/`f64`, `0` OS/CUDA/HIP/Vulkan calls).
//!
//! Used by: hybrid CPU+GPU runtime startup planner and `expert_cache` sizing.
//! Calls: Rust `std` only.

use std::fmt;

/// Default nominal shared VRAM pool byte budget from `plan.hpp` (`5,943,000,000 B`).
pub const DEFAULT_REFERENCE_VRAM_POOL_BYTES: u64 = 5_943_000_000;

/// Model geometry used to derive KV cache, indexer key store, and recurrent state footprints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelMemoryGeometry {
    pub num_layers: u64,
    pub num_qsa_layers: u64,
    pub num_kv_heads: u64,
    pub head_dim: u64,
    pub kv_quant_group_size: u64,
    /// Element byte width of each KV entry (`1` for `INT8` KV).
    pub kv_elem_bytes: u64,
    /// Byte width of each per-group KV scale (`2` for `FP16`/`BF16` scale).
    pub kv_scale_bytes: u64,
    /// Tokens pooled per cached indexer key block.
    pub qsa_pool_block: u64,
    /// Number of cached indexer key heads (distinct from query heads!).
    pub indexer_key_heads: u64,
    pub indexer_key_dim: u64,
    /// Byte width of each cached indexer key element (`1` for `INT8`/`FP8`).
    pub indexer_elem_bytes: u64,
    pub ssm_state_size: u64,
    pub ssm_v_heads: u64,
    pub ssm_d_conv: u64,
    pub ssm_conv_channels: u64,
    /// Byte width of each recurrent/conv state element (`4` for `FP32` state).
    pub state_elem_bytes: u64,
}

impl ModelMemoryGeometry {
    /// Reference `Qwen3.8-Flash-Next` geometry from `Strata/Strata/include/strata/plan/plan.hpp`.
    pub const fn reference_qwen38_flash_next() -> Self {
        Self {
            num_layers: 48,
            num_qsa_layers: 12,
            num_kv_heads: 2,
            head_dim: 256,
            kv_quant_group_size: 64,
            kv_elem_bytes: 1,
            kv_scale_bytes: 2,
            qsa_pool_block: 4,
            indexer_key_heads: 1,
            indexer_key_dim: 128,
            indexer_elem_bytes: 1,
            ssm_state_size: 128,
            ssm_v_heads: 48,
            ssm_d_conv: 4,
            ssm_conv_channels: 10_240,
            state_elem_bytes: 4,
        }
    }

    /// Number of GDN/SSM recurrent layers derived as `num_layers - num_qsa_layers`.
    #[inline]
    pub fn num_gdn_layers(&self) -> Result<u64, MemoryPlanError> {
        self.num_layers
            .checked_sub(self.num_qsa_layers)
            .ok_or_else(|| {
                MemoryPlanError::InvalidGeometry(format!(
                    "num_qsa_layers ({}) exceeds num_layers ({})",
                    self.num_qsa_layers, self.num_layers
                ))
            })
    }
}

/// Fixed non-evictable and per-expert byte costs passed into `make_memory_plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelMemoryCosts {
    pub expert_blob_bytes: u64,
    pub dense_bytes: u64,
    pub embed_bytes: u64,
    pub mtp_bytes: u64,
    pub workspace_bytes: u64,
    /// Optional explicit override for non-evictable recurrent/conv state bytes.
    /// When `None`, derived automatically from `ModelMemoryGeometry::state_bytes_per_sequence`
    /// so callers can never silently omit recurrent state (`plan_main.cpp` guard).
    pub state_bytes_override: Option<u64>,
}

/// Validated VRAM/RAM partition plan produced by `make_memory_plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryPlan {
    pub max_context_tokens: u64,
    pub kv_bytes: u64,
    pub state_bytes: u64,
    pub fixed_bytes: u64,
    pub cache_bytes: u64,
    pub cache_slots: u64,
    pub slot_remainder_bytes: u64,
    pub vram_budget_bytes: u64,
    pub vram_used_bytes: u64,
    /// Non-pool host DRAM bytes counted by `plan.hpp` (`dense_bytes + embed_bytes` only; excludes
    /// `mtp_bytes`, `state_bytes`, and `workspace_bytes`).
    pub dram_non_pool_bytes: u64,
}

/// Error returned when geometry is invalid, arithmetic overflows, or the VRAM budget does not close.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryPlanError {
    InvalidGeometry(String),
    ArithmeticOverflow(&'static str),
    DoesNotClose(String),
}

impl fmt::Display for MemoryPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGeometry(msg) => write!(f, "invalid memory geometry: {msg}"),
            Self::ArithmeticOverflow(ctx) => write!(f, "integer overflow while computing {ctx}"),
            Self::DoesNotClose(msg) => write!(f, "memory plan does not close: {msg}"),
        }
    }
}

impl std::error::Error for MemoryPlanError {}

/// Derive non-evictable GDN recurrence + conv-history bytes per sequence from `geometry`.
pub fn state_bytes_per_sequence(geometry: &ModelMemoryGeometry) -> Result<u64, MemoryPlanError> {
    let gdn_layers = geometry.num_gdn_layers()?;
    let conv_taps = geometry.ssm_d_conv.saturating_sub(1);
    let rec_elems = geometry
        .ssm_state_size
        .checked_mul(geometry.ssm_v_heads)
        .and_then(|v| v.checked_mul(geometry.ssm_state_size))
        .ok_or(MemoryPlanError::ArithmeticOverflow("ssm recurrence elements"))?;
    let conv_elems = conv_taps
        .checked_mul(geometry.ssm_conv_channels)
        .ok_or(MemoryPlanError::ArithmeticOverflow("ssm conv elements"))?;
    let per_layer_bytes = rec_elems
        .checked_add(conv_elems)
        .and_then(|v| v.checked_mul(geometry.state_elem_bytes))
        .ok_or(MemoryPlanError::ArithmeticOverflow("state bytes per layer"))?;
    gdn_layers
        .checked_mul(per_layer_bytes)
        .ok_or(MemoryPlanError::ArithmeticOverflow("total state bytes"))
}

/// Derive quantized KV + pooled shared-key indexer cache bytes per context token.
///
/// Note: `idx_bytes_per_tok` uses conservative `div_ceil` per token so partial blocks never
/// under-allocate VRAM.
pub fn kv_bytes_per_token(geometry: &ModelMemoryGeometry) -> Result<u64, MemoryPlanError> {
    if geometry.kv_quant_group_size == 0 || geometry.qsa_pool_block == 0 {
        return Err(MemoryPlanError::InvalidGeometry(
            "kv_quant_group_size and qsa_pool_block must be positive".to_string(),
        ));
    }
    let kv_elems = 2u64
        .checked_mul(geometry.num_kv_heads)
        .and_then(|v| v.checked_mul(geometry.head_dim))
        .ok_or(MemoryPlanError::ArithmeticOverflow("kv elements"))?;
    let kv_data_bytes = kv_elems
        .checked_mul(geometry.kv_elem_bytes)
        .ok_or(MemoryPlanError::ArithmeticOverflow("kv data bytes"))?;
    let kv_scale_groups = kv_elems.div_ceil(geometry.kv_quant_group_size);
    let kv_scale_total = kv_scale_groups
        .checked_mul(geometry.kv_scale_bytes)
        .ok_or(MemoryPlanError::ArithmeticOverflow("kv scale bytes"))?;
    let idx_elems_per_tok = geometry
        .indexer_key_heads
        .checked_mul(geometry.indexer_key_dim)
        .ok_or(MemoryPlanError::ArithmeticOverflow("indexer key elements"))?;
    let idx_bytes_per_tok = idx_elems_per_tok
        .checked_mul(geometry.indexer_elem_bytes)
        .ok_or(MemoryPlanError::ArithmeticOverflow("indexer key bytes"))?
        .div_ceil(geometry.qsa_pool_block);
    let per_layer = kv_data_bytes
        .checked_add(kv_scale_total)
        .and_then(|v| v.checked_add(idx_bytes_per_tok))
        .ok_or(MemoryPlanError::ArithmeticOverflow("kv bytes per layer"))?;
    geometry
        .num_qsa_layers
        .checked_mul(per_layer)
        .ok_or(MemoryPlanError::ArithmeticOverflow("total kv bytes per token"))
}

/// Compute a validated VRAM partition for `max_context_tokens`, refusing if fixed costs plus KV
/// leave zero room for at least one expert cache slot.
pub fn make_memory_plan(
    max_context_tokens: u64,
    geometry: &ModelMemoryGeometry,
    costs: &ModelMemoryCosts,
    vram_pool_bytes: u64,
) -> Result<MemoryPlan, MemoryPlanError> {
    if costs.expert_blob_bytes == 0 {
        return Err(MemoryPlanError::InvalidGeometry(
            "expert_blob_bytes must be positive".to_string(),
        ));
    }
    let per_token_kv = kv_bytes_per_token(geometry)?;
    let kv_bytes = per_token_kv
        .checked_mul(max_context_tokens)
        .ok_or(MemoryPlanError::ArithmeticOverflow("kv_bytes"))?;
    let state_bytes = match costs.state_bytes_override {
        Some(explicit) => explicit,
        None => state_bytes_per_sequence(geometry)?,
    };
    let fixed_bytes = costs
        .dense_bytes
        .checked_add(costs.embed_bytes)
        .and_then(|v| v.checked_add(costs.mtp_bytes))
        .and_then(|v| v.checked_add(costs.workspace_bytes))
        .and_then(|v| v.checked_add(state_bytes))
        .ok_or(MemoryPlanError::ArithmeticOverflow("fixed_bytes"))?;
    let required = kv_bytes
        .checked_add(fixed_bytes)
        .ok_or(MemoryPlanError::ArithmeticOverflow("kv_bytes + fixed_bytes"))?;
    if required > vram_pool_bytes {
        return Err(MemoryPlanError::DoesNotClose(format!(
            "max_context={max_context_tokens} needs {required} B of the {vram_pool_bytes} B VRAM pool"
        )));
    }
    let cache_bytes = vram_pool_bytes - required;
    let cache_slots = cache_bytes / costs.expert_blob_bytes;
    let slot_remainder_bytes = cache_bytes % costs.expert_blob_bytes;
    if cache_slots == 0 {
        return Err(MemoryPlanError::DoesNotClose(format!(
            "no room for even one expert cache slot ({} B) at max_context={max_context_tokens} (remaining {cache_bytes} B)",
            costs.expert_blob_bytes
        )));
    }
    let dram_non_pool_bytes = costs
        .dense_bytes
        .checked_add(costs.embed_bytes)
        .ok_or(MemoryPlanError::ArithmeticOverflow("dram_non_pool_bytes"))?;
    Ok(MemoryPlan {
        max_context_tokens,
        kv_bytes,
        state_bytes,
        fixed_bytes,
        cache_bytes,
        cache_slots,
        slot_remainder_bytes,
        vram_budget_bytes: vram_pool_bytes,
        vram_used_bytes: vram_pool_bytes - slot_remainder_bytes,
        dram_non_pool_bytes,
    })
}

/// Pure-integer `NVFP4` SoA `148 B/head` KV byte budget per token (`§5.1–5.2`, Slice `S5`):
/// - `codes`: `128 B/head`, `sb`: `16 B/head`, `s2`: `4 B/head` -> `148 B/head`
/// - `K + V` per token per layer = `2 * num_kv_heads * 148` (`592 B` for `num_kv_heads = 2`)
/// - Across `12` main QSA layers = `7,104 B/tok` (plus optional `block_k` indexer bytes).
pub fn kv_bytes_per_token_nvfp4_soa(geometry: &ModelMemoryGeometry) -> Result<u64, MemoryPlanError> {
    if geometry.head_dim != 256 {
        return Err(MemoryPlanError::InvalidGeometry(format!(
            "NVFP4 SoA 148 B/head requires head_dim=256, got {}",
            geometry.head_dim
        )));
    }
    let kv_heads_total = 2u64
        .checked_mul(geometry.num_kv_heads)
        .ok_or(MemoryPlanError::ArithmeticOverflow("nvfp4 kv heads"))?;
    let per_layer_kv = kv_heads_total
        .checked_mul(148)
        .ok_or(MemoryPlanError::ArithmeticOverflow("nvfp4 kv bytes per layer"))?;
    geometry
        .num_qsa_layers
        .checked_mul(per_layer_kv)
        .ok_or(MemoryPlanError::ArithmeticOverflow("total nvfp4 kv bytes per token"))
}

/// Exact `NVFP4` SoA KV + `block_k` (`BF16`) + optional `bk_i4` + fixed `8,256`-slot MTP slab +
/// `raw_k` tail footprint in bytes for `context_tokens` (pure `u64` integer math, zero floats).
pub fn nvfp4_soa_total_kv_and_indexer_bytes(
    geometry: &ModelMemoryGeometry,
    context_tokens: u64,
    include_bk_i4: bool,
) -> Result<u64, MemoryPlanError> {
    if geometry.qsa_pool_block == 0 {
        return Err(MemoryPlanError::InvalidGeometry(
            "qsa_pool_block must be positive".to_string(),
        ));
    }
    let main_kv_per_tok = kv_bytes_per_token_nvfp4_soa(geometry)?;
    let main_kv_bytes = main_kv_per_tok
        .checked_mul(context_tokens)
        .ok_or(MemoryPlanError::ArithmeticOverflow("nvfp4 main kv bytes"))?;
    let num_blocks = context_tokens.div_ceil(geometry.qsa_pool_block);
    // BF16 `block_k`: 128 * 2 B = 256 B/block -> 64 B/tok/layer.
    let bk_bf16_bytes = geometry
        .num_qsa_layers
        .checked_mul(geometry.indexer_key_heads)
        .and_then(|v| v.checked_mul(geometry.indexer_key_dim))
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| v.checked_mul(num_blocks))
        .ok_or(MemoryPlanError::ArithmeticOverflow("bk_bf16 bytes"))?;
    // Optional Phase-2 `bk_i4`: 68 B/block = 17 B/tok/layer (64 B nibbles + 4 B scale).
    let bk_i4_bytes = if include_bk_i4 {
        geometry
            .num_qsa_layers
            .checked_mul(68)
            .and_then(|v| v.checked_mul(num_blocks))
            .ok_or(MemoryPlanError::ArithmeticOverflow("bk_i4 bytes"))?
    } else {
        0
    };
    // Fixed 8,256-slot MTP slab (64 sink + 8,192 pow2 ring) * 592 B/tok = 4,887,552 B (4.66 MiB).
    let mtp_bytes = 8_256u64
        .checked_mul(2u64 * geometry.num_kv_heads * 148)
        .ok_or(MemoryPlanError::ArithmeticOverflow("mtp slab bytes"))?;
    // Fixed `raw_k` tail ring per layer: 1024 tokens * 128 dims * 2 B (BF16) * 12L = 3 MiB.
    let raw_k_bytes = geometry
        .num_qsa_layers
        .checked_mul(1_024)
        .and_then(|v| v.checked_mul(geometry.indexer_key_dim))
        .and_then(|v| v.checked_mul(2))
        .ok_or(MemoryPlanError::ArithmeticOverflow("raw_k bytes"))?;
    main_kv_bytes
        .checked_add(bk_bf16_bytes)
        .and_then(|v| v.checked_add(bk_i4_bytes))
        .and_then(|v| v.checked_add(mtp_bytes))
        .and_then(|v| v.checked_add(raw_k_bytes))
        .ok_or(MemoryPlanError::ArithmeticOverflow("total nvfp4 kv+idx bytes"))
}

/// Pure-integer decimal megabyte formatter (`"117.669 MB"`, truncating sub-KB digits) requiring
/// zero floating point.
pub fn format_bytes_decimal_mb(bytes: u64) -> String {
    let whole_mb = bytes / 1_000_000;
    let frac_kb = (bytes % 1_000_000) / 1_000;
    format!("{whole_mb}.{frac_kb:03} MB")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nvfp4_soa_148_kv_and_indexer_budgets() {
        let g = ModelMemoryGeometry::reference_qwen38_flash_next();
        assert_eq!(kv_bytes_per_token_nvfp4_soa(&g).unwrap(), 7_104);
        // 8K (1 slab): 55.50 MiB KV + 6.00 MiB bk + 1.59375 MiB bk_i4 + 4.66113 MiB MTP + 3.00 MiB raw_k
        let b8k = nvfp4_soa_total_kv_and_indexer_bytes(&g, 8_192, true).unwrap();
        assert_eq!(b8k, 74_191_872); // 70.75 MiB (vs 102 MiB INT8 init)
        // 1M (128 slabs): 7,104 MiB KV + 768 MiB bk + 204 MiB bk_i4 + 4.66113 MiB MTP + 3.00 MiB raw_k
        let b1m = nvfp4_soa_total_kv_and_indexer_bytes(&g, 1_048_576, true).unwrap();
        assert_eq!(b1m, 8_476_333_056); // 8,083.66 MiB (7.89 GiB vs 26.0 GiB BF16)
    }

    #[test]
    fn test_reference_qwen38_geometry_state_and_kv_derivations() {
        let g = ModelMemoryGeometry::reference_qwen38_flash_next();
        assert_eq!(g.num_gdn_layers().unwrap(), 36);
        assert_eq!(state_bytes_per_sequence(&g).unwrap(), 117_669_888);
        assert_eq!(kv_bytes_per_token(&g).unwrap(), 13_056);
        assert_eq!(format_bytes_decimal_mb(117_669_888), "117.669 MB");
    }

    #[test]
    fn test_make_memory_plan_closes_and_includes_default_state() {
        let g = ModelMemoryGeometry::reference_qwen38_flash_next();
        let costs = ModelMemoryCosts {
            expert_blob_bytes: 1_382_400,
            dense_bytes: 0,
            embed_bytes: 0,
            mtp_bytes: 0,
            workspace_bytes: 0,
            state_bytes_override: None,
        };
        let plan = make_memory_plan(20_480, &g, &costs, DEFAULT_REFERENCE_VRAM_POOL_BYTES).unwrap();
        assert_eq!(plan.state_bytes, 117_669_888);
        assert_eq!(plan.kv_bytes, 20_480 * 13_056);
        assert_eq!(
            plan.kv_bytes + plan.fixed_bytes + plan.cache_bytes,
            DEFAULT_REFERENCE_VRAM_POOL_BYTES
        );
        assert_eq!(
            plan.cache_slots * costs.expert_blob_bytes + plan.slot_remainder_bytes,
            plan.cache_bytes
        );
        assert!(plan.cache_slots > 0);
    }

    #[test]
    fn test_make_memory_plan_refuses_overcommit_and_zero_slots() {
        let g = ModelMemoryGeometry::reference_qwen38_flash_next();
        let costs = ModelMemoryCosts {
            expert_blob_bytes: 1_382_400,
            dense_bytes: 0,
            embed_bytes: 0,
            mtp_bytes: 0,
            workspace_bytes: 0,
            state_bytes_override: None,
        };
        assert!(matches!(
            make_memory_plan(1_000_000, &g, &costs, DEFAULT_REFERENCE_VRAM_POOL_BYTES),
            Err(MemoryPlanError::DoesNotClose(_))
        ));
        // Leaves less than one expert slot after state + KV.
        let tight_pool = state_bytes_per_sequence(&g).unwrap() + kv_bytes_per_token(&g).unwrap() + 10;
        assert!(matches!(
            make_memory_plan(1, &g, &costs, tight_pool),
            Err(MemoryPlanError::DoesNotClose(_))
        ));
    }
}
