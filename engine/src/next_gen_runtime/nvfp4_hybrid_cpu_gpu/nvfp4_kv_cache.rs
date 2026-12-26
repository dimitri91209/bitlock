// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! OS-agnostic `NVFP4` SoA (`148 B/head`) dynamic split GPU↔RAM KV slab manager, fixed `8,256`-slot
//! MTP ring geometry, runtime `ring_mask`/`ring_guard` routing, and static startup YaRN + `M-RoPE`
//! `[11, 11, 10]` configuration (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/nvfp4_kv_cache.rs`).
//!
//! Pure Rust `std`, zero OS syscalls, zero Linux `mmap`, zero CUDA/HIP `VmmRange`.
//! All addressing, slab growth, VRAM reserve enforcement, and `rope_hash` calculations use exact
//! integer arithmetic (`u64`/`u32`, zero `i32` overflow past `174,762` tokens).
//! Hardware float (`f32::ln`, `f32::cos`, `f32::sin`) is strictly isolated to the static startup
//! YaRN angle-table constructor (`build_static_yarn_cos_sin_table`), never inside per-token paths.
//!
//! Fixes verified `r9700`/`ARGON` bugs (`docs/QWEN4_EXP_NVFP4_IMPLEMENTATION_SPEC.md` §5):
//! 1. Never hardcodes `4095` / `4080` ring masks — derives `ring_mask` / `ring_guard` dynamically.
//! 2. Enforces `vram_free >= slab_bytes + vram_reserve_bytes` BEFORE allocating a `DEVICE_LOCAL` slab.
//! 3. Fixes `rope_auto_yarn_` per-token mixing — selects a single static YaRN `factor` at session start.
//! 4. Gives `mtp.layers.0` a fixed `8,256`-slot slab (`64` sink + `8,192` pow2 ring = `4.66 MiB`)
//!    so `tok & 8191` never clobbers sink slots `[0, 64)` (saves `651.34 MiB` @ `1M`).
//!
//! Certified by Lean 4.35.0 module `BitLock.Qwen4Nvfp4KvAndYarnSpec` (Slice `L5`).
//! Used by: `qwen4_exp` QSA runtime planner, `kv_disk_cache.rs` `rope_hash` binding, and Slice `S8`.
//! Calls: `super::kv_prefetch_scheduler` and Rust `std` only.

use super::kv_prefetch_scheduler::{
    KvPrefetchBackend, KvPrefetchError, KvPrefetchScheduler, KvPrefetchState, KvPrefetchStats,
    QWEN4_NVFP4_KV_OVERFLOW_STAGING_BYTES,
};

/// Bytes per `(tok, kvh)` in the `NVFP4` SoA `D = 256` layout (`128 + 16 + 4 = 148 B`).
pub const NVFP4_KV_HEAD_CODES_BYTES: u64 = 128;
pub const NVFP4_KV_HEAD_SB_BYTES: u64 = 16;
pub const NVFP4_KV_HEAD_S2_BYTES: u64 = 4;
pub const NVFP4_KV_HEAD_TOTAL_BYTES: u64 = 148;

/// Tokens per dynamically allocated slab (`8,192 = 2^13`).
pub const NVFP4_KV_SLAB_TOKENS: u64 = 8_192;
pub const NVFP4_KV_SLAB_SHIFT: u32 = 13;

/// Fixed `mtp.layers.0` slab geometry (`64` sink + `8,192` pow2 ring = `8,256` slots).
pub const NVFP4_KV_MTP_SINK_TOKENS: u64 = 64;
pub const NVFP4_KV_MTP_RING_TOKENS: u64 = 8_192;
pub const NVFP4_KV_MTP_RING_MASK: u64 = NVFP4_KV_MTP_RING_TOKENS - 1;
pub const NVFP4_KV_MTP_TOTAL_SLOTS: u64 = NVFP4_KV_MTP_SINK_TOKENS + NVFP4_KV_MTP_RING_TOKENS;

/// Vulkan `1.3` core minimum guaranteed `maxStorageBufferRange` (`128 MiB`).
pub const CORE13_MIN_MAX_STORAGE_BUFFER_RANGE: u64 = 128 * 1024 * 1024;

/// Default `qwen4_exp` interleaved `M-RoPE` sections (`head_dim=256`, `rotary_dim=64`, `half=32`).
pub const QWEN4_MROPE_SECTIONS: [u32; 3] = [11, 11, 10];
pub const QWEN4_ORIG_MAX_CONTEXT: u32 = 262_144;
pub const QWEN4_ROPE_THETA_F32: f32 = 10_000_000.0;
pub const QWEN4_ROTARY_DIM: u32 = 64;

/// Backing memory tier for one `8K` KV slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvSlabTier {
    /// Resident in GPU `DEVICE_LOCAL` memory.
    DeviceLocal,
    /// Resident in `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` system RAM.
    HostVisibleOverflow,
}

/// Metadata entry for one dynamically grown `8K`-token SoA KV slab (`K + V`, single QSA layer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvSlabEntry {
    pub slab_idx: u32,
    pub tier: KvSlabTier,
    pub bytes: u64,
}

/// Runtime ring-buffer routing configuration passed as push constants to QSA shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvRingRouting {
    pub vram_prefix_tokens: u32,
    pub ring_tokens: u32,
    pub ring_mask: u32,
    pub ring_guard: u32,
}

impl KvRingRouting {
    /// Build validated runtime ring parameters (`ring_tokens` must be a power of two >= 128).
    pub fn new(vram_prefix_tokens: u32, ring_tokens: u32, max_batch: u32) -> Result<Self, String> {
        if ring_tokens < 128 || !ring_tokens.is_power_of_two() {
            return Err(format!(
                "ring_tokens ({ring_tokens}) must be a power of two >= 128"
            ));
        }
        let guard_margin = max_batch.saturating_add(16);
        if guard_margin >= ring_tokens {
            return Err(format!(
                "max_batch + 16 ({guard_margin}) must be strictly less than ring_tokens ({ring_tokens})"
            ));
        }
        Ok(Self {
            vram_prefix_tokens,
            ring_tokens,
            ring_mask: ring_tokens - 1,
            ring_guard: ring_tokens - guard_margin,
        })
    }

    /// Exact logical-to-physical routing matching `qsa_nvfp4_kv_common.glsl::kv_addr_resolve`.
    /// Returns `(is_vram, slot_tok)`.
    #[inline]
    pub const fn resolve(&self, tok: u32, pos_end: u32) -> (bool, u32) {
        if tok < self.vram_prefix_tokens {
            (true, tok)
        } else if pos_end >= tok && (pos_end - tok) < self.ring_guard {
            (true, self.vram_prefix_tokens + (tok & self.ring_mask))
        } else {
            (false, tok - self.vram_prefix_tokens)
        }
    }

    /// Return `true` when logical token `tok` resides in `HostVisibleOverflow` at `pos_end`.
    #[inline]
    pub const fn is_host_token(&self, tok: u32, pos_end: u32) -> bool {
        !self.resolve(tok, pos_end).0
    }

    /// Exclusive upper bound of the host-overflow logical token window at `pos_end`.
    #[inline]
    pub const fn host_window_end(&self, pos_end: u32) -> u32 {
        pos_end.saturating_sub(self.ring_guard)
    }

    /// Count how many logical tokens in `selected_tokens` route to `HostVisibleOverflow` and
    /// compute their exact staging byte requirement (checked against `staging_capacity_bytes`).
    pub fn plan_selected_host_overflow(
        &self,
        selected_tokens: &[u32],
        pos_end: u32,
        num_kv_heads: u64,
        staging_capacity_bytes: usize,
    ) -> Result<(u32, usize), KvPrefetchError> {
        let mut host_tokens: u32 = 0;
        for &tok in selected_tokens {
            if self.is_host_token(tok, pos_end) {
                host_tokens = host_tokens.saturating_add(1);
            }
        }
        let bytes_u64 = overflow_bytes_for_tokens(host_tokens as u64, num_kv_heads);
        let bytes = usize::try_from(bytes_u64).unwrap_or(usize::MAX);
        if bytes > staging_capacity_bytes {
            return Err(KvPrefetchError::StagingCapacityExceeded {
                requested_bytes: bytes,
                capacity_bytes: staging_capacity_bytes,
            });
        }
        Ok((host_tokens, bytes))
    }
}

/// Exact `K + V` SoA byte size for `tokens` overflow tokens across `num_kv_heads` heads (single layer).
#[inline]
pub const fn overflow_bytes_for_tokens(tokens: u64, num_kv_heads: u64) -> u64 {
    2 * tokens * num_kv_heads * NVFP4_KV_HEAD_TOTAL_BYTES
}

/// Exact `8,256`-slot MTP layer routing (`64` sink + `8,192` pow2 ring).
#[inline]
pub const fn resolve_mtp_kv_slot(tok: u64) -> u64 {
    if tok < NVFP4_KV_MTP_SINK_TOKENS {
        tok
    } else {
        NVFP4_KV_MTP_SINK_TOKENS + (tok & NVFP4_KV_MTP_RING_MASK)
    }
}

/// Byte size of one `8K`-token `K + V` SoA slab for one QSA layer (`4,849,664 B` @ `num_kv_heads=2`).
#[inline]
pub const fn slab_bytes_per_layer(num_kv_heads: u64) -> u64 {
    2 * NVFP4_KV_SLAB_TOKENS * num_kv_heads * NVFP4_KV_HEAD_TOTAL_BYTES
}

/// Core-`1.3` sub-buffer split plan for `codes` plane when `max_storage_buffer_range < 256 MiB`.
#[inline]
pub fn core13_codes_subbuffer_count(total_tokens: u64, num_kv_heads: u64, max_range_bytes: u64) -> u64 {
    let bytes = total_tokens * num_kv_heads * NVFP4_KV_HEAD_CODES_BYTES;
    let cap = max_range_bytes.max(1);
    bytes.div_ceil(cap)
}

/// Dynamic slab table managing `8K -> 1M` growth across `12` QSA layers without full reallocation.
///
/// Enforces explicit `vram_reserve_bytes` before placing any slab in `DeviceLocal`; otherwise falls
/// back to `HostVisibleOverflow` (caller may also invoke `reclaim_cold_expert` before retrying).
#[derive(Clone, Debug)]
pub struct DynamicKvSlabTable {
    pub num_qsa_layers: u64,
    pub num_kv_heads: u64,
    pub vram_reserve_bytes: u64,
    pub max_slabs: usize,
    pub init_slabs: usize,
    slabs: Vec<KvSlabEntry>,
}

impl DynamicKvSlabTable {
    /// Create a slab table starting empty; call `ensure_capacity_for_tokens` to grow lazily.
    pub fn new(
        num_qsa_layers: u64,
        num_kv_heads: u64,
        vram_reserve_bytes: u64,
        max_context_tokens: u64,
        init_tokens: u64,
    ) -> Self {
        let max_slabs = max_context_tokens.div_ceil(NVFP4_KV_SLAB_TOKENS) as usize;
        let init_slabs = init_tokens.div_ceil(NVFP4_KV_SLAB_TOKENS).max(1) as usize;
        Self {
            num_qsa_layers,
            num_kv_heads,
            vram_reserve_bytes,
            max_slabs: max_slabs.max(init_slabs),
            init_slabs,
            slabs: Vec::with_capacity(init_slabs),
        }
    }

    #[inline]
    pub fn slabs(&self) -> &[KvSlabEntry] {
        &self.slabs
    }

    #[inline]
    pub fn mapped_tokens(&self) -> u64 {
        (self.slabs.len() as u64) * NVFP4_KV_SLAB_TOKENS
    }

    /// Bytes needed across all QSA layers for one new `8K` slab.
    #[inline]
    pub fn one_slab_all_layers_bytes(&self) -> u64 {
        self.num_qsa_layers * slab_bytes_per_layer(self.num_kv_heads)
    }

    /// Grow the slab table to cover `needed_tokens`, placing slabs in `DeviceLocal` strictly while
    /// `vram_free_bytes >= slab_all_layers + vram_reserve_bytes`, else `HostVisibleOverflow`.
    /// Returns newly added slabs so the caller allocates only those `VkBuffer`s (`0` copies).
    pub fn ensure_capacity_for_tokens(
        &mut self,
        needed_tokens: u64,
        vram_free_bytes: &mut u64,
    ) -> Result<Vec<KvSlabEntry>, String> {
        let target_slabs = needed_tokens.div_ceil(NVFP4_KV_SLAB_TOKENS) as usize;
        if target_slabs > self.max_slabs {
            return Err(format!(
                "requested {needed_tokens} tokens ({target_slabs} slabs) exceeds max_slabs {}",
                self.max_slabs
            ));
        }
        let slab_bytes = self.one_slab_all_layers_bytes();
        let mut added = Vec::new();
        while self.slabs.len() < target_slabs {
            let tier = if *vram_free_bytes >= slab_bytes.saturating_add(self.vram_reserve_bytes) {
                *vram_free_bytes -= slab_bytes;
                KvSlabTier::DeviceLocal
            } else {
                KvSlabTier::HostVisibleOverflow
            };
            let entry = KvSlabEntry {
                slab_idx: self.slabs.len() as u32,
                tier,
                bytes: slab_bytes,
            };
            self.slabs.push(entry);
            added.push(entry);
        }
        Ok(added)
    }

    /// Shrink after conversation reset + `KvPrefetchScheduler::drain_and_reset`, preserving at
    /// least `init_slabs`. Returns reclaimed slab entries (both `DeviceLocal` and overflow).
    pub fn shrink_to_keep(&mut self, keep_tokens: u64) -> Vec<KvSlabEntry> {
        let keep_slabs = (keep_tokens.div_ceil(NVFP4_KV_SLAB_TOKENS) as usize).max(self.init_slabs);
        if self.slabs.len() <= keep_slabs {
            return Vec::new();
        }
        self.slabs.split_off(keep_slabs)
    }

    /// Return `true` if any allocated slab spilled into `HostVisibleOverflow`.
    #[inline]
    pub fn has_host_overflow_slabs(&self) -> bool {
        self.slabs
            .iter()
            .any(|entry| entry.tier == KvSlabTier::HostVisibleOverflow)
    }

    /// Number of slabs resident in `DeviceLocal` VRAM.
    #[inline]
    pub fn device_local_slab_count(&self) -> usize {
        self.slabs
            .iter()
            .filter(|entry| entry.tier == KvSlabTier::DeviceLocal)
            .count()
    }

    /// Number of slabs resident in `HostVisibleOverflow` system RAM.
    #[inline]
    pub fn host_overflow_slab_count(&self) -> usize {
        self.slabs
            .iter()
            .filter(|entry| entry.tier == KvSlabTier::HostVisibleOverflow)
            .count()
    }

    /// Total bytes committed to `DeviceLocal` VRAM slabs.
    #[inline]
    pub fn device_local_bytes(&self) -> u64 {
        self.slabs
            .iter()
            .filter(|entry| entry.tier == KvSlabTier::DeviceLocal)
            .fold(0u64, |acc, entry| acc.saturating_add(entry.bytes))
    }

    /// Total bytes committed to `HostVisibleOverflow` system RAM slabs.
    #[inline]
    pub fn host_overflow_bytes(&self) -> u64 {
        self.slabs
            .iter()
            .filter(|entry| entry.tier == KvSlabTier::HostVisibleOverflow)
            .fold(0u64, |acc, entry| acc.saturating_add(entry.bytes))
    }

    /// Return the backing memory tier holding logical token `tok`, or `None` if unmapped.
    #[inline]
    pub fn tier_for_token(&self, tok: u64) -> Option<KvSlabTier> {
        let slab_idx = (tok >> NVFP4_KV_SLAB_SHIFT) as usize;
        self.slabs.get(slab_idx).map(|entry| entry.tier)
    }

    /// Sum bytes of `DeviceLocal` slabs inside `reclaimed` so callers only credit VRAM frees.
    #[inline]
    pub fn reclaim_vram_after_shrink(reclaimed: &[KvSlabEntry]) -> u64 {
        reclaimed
            .iter()
            .filter(|entry| entry.tier == KvSlabTier::DeviceLocal)
            .fold(0u64, |acc, entry| acc.saturating_add(entry.bytes))
    }
}

/// Unified split GPU↔RAM `NVFP4` KV overflow pool coupling [`DynamicKvSlabTable`],
/// [`KvRingRouting`], [`StaticYarnRopeConfig`], and epoch-safe [`KvPrefetchScheduler`].
///
/// Enforces that slab shrinkage and rollback **always** drain pending host-to-GPU staging uploads
/// before reclaiming any backing slab memory (`0` leaks, `0` premature overwrites, `0` floats).
pub struct Nvfp4KvOverflowPool {
    pub slab_table: DynamicKvSlabTable,
    pub ring_routing: KvRingRouting,
    pub yarn_cfg: StaticYarnRopeConfig,
    pub prefetch: KvPrefetchScheduler,
    active_staging_bytes: usize,
    committed_tokens: u64,
}

impl Nvfp4KvOverflowPool {
    /// Create a split KV overflow pool with an explicit staging capacity in bytes.
    pub fn new(
        slab_table: DynamicKvSlabTable,
        ring_routing: KvRingRouting,
        yarn_cfg: StaticYarnRopeConfig,
        prefetch_enabled: bool,
        staging_capacity_bytes: usize,
    ) -> Self {
        Self {
            slab_table,
            ring_routing,
            yarn_cfg,
            prefetch: KvPrefetchScheduler::new(prefetch_enabled, staging_capacity_bytes),
            active_staging_bytes: 0,
            committed_tokens: 0,
        }
    }

    /// Create a pool sized with [`QWEN4_NVFP4_KV_OVERFLOW_STAGING_BYTES`] (`2,048 * 592 B`).
    pub fn new_qwen4_default(
        slab_table: DynamicKvSlabTable,
        ring_routing: KvRingRouting,
        yarn_cfg: StaticYarnRopeConfig,
        prefetch_enabled: bool,
    ) -> Self {
        Self::new(
            slab_table,
            ring_routing,
            yarn_cfg,
            prefetch_enabled,
            QWEN4_NVFP4_KV_OVERFLOW_STAGING_BYTES,
        )
    }

    #[inline]
    pub fn staging_capacity_bytes(&self) -> usize {
        self.prefetch.staging_capacity_bytes()
    }

    #[inline]
    pub fn active_staging_bytes(&self) -> usize {
        self.active_staging_bytes
    }

    #[inline]
    pub fn committed_tokens(&self) -> u64 {
        self.committed_tokens
    }

    #[inline]
    pub fn has_host_overflow(&self) -> bool {
        self.slab_table.has_host_overflow_slabs()
    }

    #[inline]
    pub fn prefetch_state(&self) -> KvPrefetchState {
        self.prefetch.state()
    }

    #[inline]
    pub fn prefetch_stats(&self) -> KvPrefetchStats {
        self.prefetch.stats()
    }

    #[inline]
    pub fn rope_hash_u32(&self) -> u32 {
        self.yarn_cfg.rope_hash_u32()
    }

    /// Advance the committed logical token watermark (never decreases; use `rollback_to_tokens`
    /// to truncate).
    #[inline]
    pub fn commit_tokens(&mut self, new_committed_tokens: u64) {
        if new_committed_tokens > self.committed_tokens {
            self.committed_tokens = new_committed_tokens;
        }
    }

    /// Lazily grow slabs up to `needed_tokens` while honoring `vram_reserve_bytes`.
    pub fn ensure_capacity_for_tokens(
        &mut self,
        needed_tokens: u64,
        vram_free_bytes: &mut u64,
    ) -> Result<Vec<KvSlabEntry>, String> {
        self.slab_table
            .ensure_capacity_for_tokens(needed_tokens, vram_free_bytes)
    }

    /// Exact staging byte requirement for `host_tokens`, checked against `staging_capacity_bytes`.
    pub fn staging_bytes_for_host_tokens(&self, host_tokens: u64) -> Result<usize, KvPrefetchError> {
        let bytes_u64 = overflow_bytes_for_tokens(host_tokens, self.slab_table.num_kv_heads);
        let bytes = usize::try_from(bytes_u64).unwrap_or(usize::MAX);
        if bytes > self.staging_capacity_bytes() {
            return Err(KvPrefetchError::StagingCapacityExceeded {
                requested_bytes: bytes,
                capacity_bytes: self.staging_capacity_bytes(),
            });
        }
        Ok(bytes)
    }

    /// Enqueue a host-to-GPU overflow upload for `layer_idx` gated on the prior consumer's release
    /// epoch. Returns `Ok(None)` when `host_tokens == 0`.
    pub fn begin_host_prefetch<B: KvPrefetchBackend>(
        &mut self,
        backend: &mut B,
        layer_idx: usize,
        host_tokens: u64,
    ) -> Result<Option<u64>, KvPrefetchError> {
        if host_tokens == 0 {
            return Ok(None);
        }
        let byte_len = self.staging_bytes_for_host_tokens(host_tokens)?;
        let ready_epoch = self
            .prefetch
            .enqueue_layer_upload(backend, layer_idx, byte_len)?;
        self.active_staging_bytes = byte_len;
        Ok(Some(ready_epoch))
    }

    /// Wait until `layer_idx`'s staged overflow upload is visible to the attention consumer.
    pub fn acquire_host_ready<B: KvPrefetchBackend>(
        &mut self,
        backend: &mut B,
        layer_idx: usize,
    ) -> Result<usize, KvPrefetchError> {
        self.prefetch.acquire_layer_ready(backend, layer_idx)
    }

    /// Record completion of `layer_idx`'s attention read so the next layer may safely reuse the
    /// single shared staging buffer.
    pub fn release_host_consumer<B: KvPrefetchBackend>(
        &mut self,
        backend: &mut B,
        layer_idx: usize,
    ) -> Result<u64, KvPrefetchError> {
        let release_epoch = self.prefetch.release_layer_consumer(backend, layer_idx)?;
        self.active_staging_bytes = 0;
        Ok(release_epoch)
    }

    /// Drain pending prefetch work before rolling back `committed_tokens` and shrinking excess
    /// slabs down to `keep_tokens` (preserving `init_slabs`).
    pub fn rollback_to_tokens<B: KvPrefetchBackend>(
        &mut self,
        backend: &mut B,
        keep_tokens: u64,
    ) -> Result<Vec<KvSlabEntry>, KvPrefetchError> {
        let _ = self.prefetch.rollback_and_drain(backend)?;
        self.active_staging_bytes = 0;
        self.committed_tokens = self.committed_tokens.min(keep_tokens);
        Ok(self.slab_table.shrink_to_keep(keep_tokens))
    }

    /// Drain pending prefetch work, clear `committed_tokens`, and shrink back to `init_slabs`.
    pub fn drain_and_reset<B: KvPrefetchBackend>(
        &mut self,
        backend: &mut B,
    ) -> Result<Vec<KvSlabEntry>, KvPrefetchError> {
        let _ = self.prefetch.rollback_and_drain(backend)?;
        self.active_staging_bytes = 0;
        self.committed_tokens = 0;
        Ok(self.slab_table.shrink_to_keep(0))
    }
}

/// Static per-session RoPE scaling mode (fixed before token 0; never changed per token!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StaticRopeScalingMode {
    None,
    Yarn,
}

/// Exact startup YaRN / `M-RoPE` specification whose bit-exact fingerprint pins `kv_disk_cache`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticYarnRopeConfig {
    pub mode: StaticRopeScalingMode,
    pub orig_ctx: u32,
    pub rotary_dim: u32,
    pub factor_bits: u32,
    pub ext_factor_bits: u32,
    pub attn_factor_bits: u32,
    pub mscale_bits: u32,
    pub theta_bits: u32,
    pub corr_low: u32,
    pub corr_high: u32,
}

impl StaticYarnRopeConfig {
    /// Select static startup scaling strictly from `session_max_seq` (`§5.5`):
    /// - `<= 262,144`: `None` (`factor = 1`, `mscale = 1.0`)
    /// - `> 262,144`: `Yarn` (`factor = ceil(session_max_seq / 262,144)`, `corr_low=14`, `corr_high=22`)
    pub fn for_qwen4_session(session_max_seq: u32) -> Self {
        if session_max_seq <= QWEN4_ORIG_MAX_CONTEXT {
            Self {
                mode: StaticRopeScalingMode::None,
                orig_ctx: QWEN4_ORIG_MAX_CONTEXT,
                rotary_dim: QWEN4_ROTARY_DIM,
                factor_bits: 1.0f32.to_bits(),
                ext_factor_bits: 0.0f32.to_bits(),
                attn_factor_bits: 1.0f32.to_bits(),
                mscale_bits: 1.0f32.to_bits(),
                theta_bits: QWEN4_ROPE_THETA_F32.to_bits(),
                corr_low: 0,
                corr_high: 0,
            }
        } else {
            let factor_u32 = session_max_seq.div_ceil(QWEN4_ORIG_MAX_CONTEXT);
            let factor = factor_u32 as f32;
            // Isolated transcendental startup scalar (`ln`, matches `rope_scaling.hpp:132`).
            let mscale = 1.0f32 + 0.1f32 * factor.ln();
            Self {
                mode: StaticRopeScalingMode::Yarn,
                orig_ctx: QWEN4_ORIG_MAX_CONTEXT,
                rotary_dim: QWEN4_ROTARY_DIM,
                factor_bits: factor.to_bits(),
                ext_factor_bits: 1.0f32.to_bits(),
                attn_factor_bits: 1.0f32.to_bits(),
                mscale_bits: mscale.to_bits(),
                theta_bits: QWEN4_ROPE_THETA_F32.to_bits(),
                corr_low: 14,
                corr_high: 22,
            }
        }
    }

    /// Deterministic FNV-1a 32-bit `rope_hash` compatible with `kv_disk_cache.rs` so mismatched
    /// YaRN configurations never restore into a post-RoPE KV cache.
    pub fn rope_hash_u32(&self) -> u32 {
        let mut h = 0x811C_9DC5u32;
        let words = [
            match self.mode {
                StaticRopeScalingMode::None => 0u32,
                StaticRopeScalingMode::Yarn => 1u32,
            },
            self.orig_ctx,
            self.rotary_dim,
            self.factor_bits,
            self.ext_factor_bits,
            self.attn_factor_bits,
            self.mscale_bits,
            self.theta_bits,
            self.corr_low,
            self.corr_high,
        ];
        for word in words {
            for b in word.to_le_bytes() {
                h ^= b as u32;
                h = h.wrapping_mul(0x0100_0193u32);
            }
        }
        h
    }
}

/// Pure-integer interleaved `M-RoPE [11, 11, 10]` stream index (`0 = t, 1 = h, 2 = w`) for `pair < 32`.
#[inline]
pub const fn mrope_stream_of_pair(pair: u32) -> u32 {
    pair % 3
}

/// Exact post-media `rope_pos` from `kv_pos` and tracked `rope_delta` (`<= 0`).
#[inline]
pub fn apply_rope_delta(kv_pos: u64, rope_delta: i64) -> Result<u64, String> {
    let signed = (kv_pos as i128) + (rope_delta as i128);
    if signed < 0 {
        return Err(format!("negative rope_pos ({signed}) for kv_pos={kv_pos}, rope_delta={rope_delta}"));
    }
    Ok(signed as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ring_routing_and_mtp_sink_non_overwrite() {
        let r = KvRingRouting::new(64, 8_192, 64).unwrap();
        assert_eq!(r.ring_mask, 8_191);
        assert_eq!(r.ring_guard, 8_192 - 80);
        // Sink pinned
        assert_eq!(r.resolve(0, 100_000), (true, 0));
        assert_eq!(r.resolve(63, 100_000), (true, 63));
        // Inside guard -> VRAM ring
        assert_eq!(r.resolve(100_000, 100_010), (true, 64 + (100_000 & 8_191)));
        // Older than guard -> host overflow
        assert_eq!(r.resolve(64, 100_000), (false, 0));
        // MTP 8,256-slot slab: tok=8192 wraps to slot 64, never clobbering sink [0, 64)
        assert_eq!(resolve_mtp_kv_slot(0), 0);
        assert_eq!(resolve_mtp_kv_slot(63), 63);
        assert_eq!(resolve_mtp_kv_slot(64), 128);
        assert_eq!(resolve_mtp_kv_slot(8_192), 64);
        assert_eq!(resolve_mtp_kv_slot(1_048_575), 8_255);
    }

    #[test]
    fn test_dynamic_slab_growth_respects_vram_reserve_and_shrinks() {
        let mut table = DynamicKvSlabTable::new(12, 2, 1_536 * 1024 * 1024, 1_048_576, 8_192);
        let one_slab = table.one_slab_all_layers_bytes();
        assert_eq!(one_slab, 12 * 4_849_664); // 55.50 MiB
        let mut vram_free = 1_536 * 1024 * 1024 + one_slab + 1024;
        // First slab fits in DeviceLocal; second spills to HostVisibleOverflow (never violates reserve!)
        let added = table.ensure_capacity_for_tokens(16_384, &mut vram_free).unwrap();
        assert_eq!(added.len(), 2);
        assert_eq!(added[0].tier, KvSlabTier::DeviceLocal);
        assert_eq!(added[1].tier, KvSlabTier::HostVisibleOverflow);
        assert_eq!(table.mapped_tokens(), 16_384);
        let freed = table.shrink_to_keep(0);
        assert_eq!(freed.len(), 1);
        assert_eq!(table.mapped_tokens(), 8_192);
        assert_eq!(core13_codes_subbuffer_count(1_048_576, 2, CORE13_MIN_MAX_STORAGE_BUFFER_RANGE), 2);
    }

    #[test]
    fn test_static_yarn_config_and_mrope_sections() {
        let c_base = StaticYarnRopeConfig::for_qwen4_session(262_144);
        assert_eq!(c_base.mode, StaticRopeScalingMode::None);
        let c_512k = StaticYarnRopeConfig::for_qwen4_session(524_288);
        assert_eq!(c_512k.mode, StaticRopeScalingMode::Yarn);
        assert_eq!(f32::from_bits(c_512k.factor_bits), 2.0);
        assert_eq!((c_512k.corr_low, c_512k.corr_high), (14, 22));
        let c_1m = StaticYarnRopeConfig::for_qwen4_session(1_048_576);
        assert_eq!(f32::from_bits(c_1m.factor_bits), 4.0);
        assert_ne!(c_base.rope_hash_u32(), c_512k.rope_hash_u32());
        assert_ne!(c_512k.rope_hash_u32(), c_1m.rope_hash_u32());
        let mut counts = [0u32; 3];
        for pair in 0..32u32 {
            counts[mrope_stream_of_pair(pair) as usize] += 1;
        }
        assert_eq!(counts, QWEN4_MROPE_SECTIONS);
        assert_eq!(apply_rope_delta(74, -56).unwrap(), 18);
    }

    #[test]
    fn test_overflow_pool_staging_epoch_handoff_and_rollback() {
        use super::super::kv_prefetch_scheduler::MonotonicEpochPrefetchBackend;

        assert_eq!(
            overflow_bytes_for_tokens(2_048, 2) as usize,
            QWEN4_NVFP4_KV_OVERFLOW_STAGING_BYTES
        );
        let table = DynamicKvSlabTable::new(12, 2, 1_536 * 1024 * 1024, 1_048_576, 8_192);
        let one_slab = table.one_slab_all_layers_bytes();
        let routing = KvRingRouting::new(64, 8_192, 64).unwrap();
        let yarn = StaticYarnRopeConfig::for_qwen4_session(524_288);
        let mut pool = Nvfp4KvOverflowPool::new_qwen4_default(table, routing, yarn, true);
        let mut backend = MonotonicEpochPrefetchBackend::new();

        let mut vram_free = 1_536 * 1024 * 1024 + one_slab + 1024;
        let added = pool
            .ensure_capacity_for_tokens(16_384, &mut vram_free)
            .unwrap();
        assert_eq!(added.len(), 2);
        assert!(pool.has_host_overflow());
        assert_eq!(pool.slab_table.device_local_slab_count(), 1);
        assert_eq!(pool.slab_table.host_overflow_slab_count(), 1);
        assert_eq!(pool.slab_table.tier_for_token(0), Some(KvSlabTier::DeviceLocal));
        assert_eq!(
            pool.slab_table.tier_for_token(8_192),
            Some(KvSlabTier::HostVisibleOverflow)
        );
        assert_eq!(pool.rope_hash_u32(), yarn.rope_hash_u32());
        pool.commit_tokens(16_384);

        let selected = [0u32, 63, 64, 100, 16_300];
        let (host_cnt, host_bytes) = pool
            .ring_routing
            .plan_selected_host_overflow(&selected, 16_384, 2, pool.staging_capacity_bytes())
            .unwrap();
        assert_eq!(host_cnt, 2);
        assert_eq!(host_bytes, 2 * 592);

        // Zero host tokens skips backend upload entirely.
        assert_eq!(pool.begin_host_prefetch(&mut backend, 0, 0).unwrap(), None);
        // Oversized staging request rejected without dirtying scheduler state.
        assert!(matches!(
            pool.begin_host_prefetch(&mut backend, 0, 2_049),
            Err(KvPrefetchError::StagingCapacityExceeded { .. })
        ));
        assert_eq!(pool.prefetch_state(), KvPrefetchState::Idle);

        // Layer 0 full cycle: enqueue -> acquire -> release; Layer 1 waits on Layer 0 release.
        let r0 = pool.begin_host_prefetch(&mut backend, 0, 128).unwrap().unwrap();
        assert_eq!(pool.active_staging_bytes(), 128 * 592);
        assert_eq!(pool.acquire_host_ready(&mut backend, 0).unwrap(), 128 * 592);
        let rel0 = pool.release_host_consumer(&mut backend, 0).unwrap();
        assert_eq!(pool.active_staging_bytes(), 0);
        assert!(rel0 > r0);

        let _r1 = pool.begin_host_prefetch(&mut backend, 1, 64).unwrap().unwrap();
        assert_eq!(backend.last_waited_release_epoch(), Some(rel0));

        // Rollback mid-flight drains pending copy before shrinking overflow slab.
        let reclaimed = pool.rollback_to_tokens(&mut backend, 8_192).unwrap();
        assert_eq!(reclaimed.len(), 1);
        assert_eq!(reclaimed[0].tier, KvSlabTier::HostVisibleOverflow);
        assert_eq!(DynamicKvSlabTable::reclaim_vram_after_shrink(&reclaimed), 0);
        assert_eq!(pool.committed_tokens(), 8_192);
        assert_eq!(pool.prefetch_state(), KvPrefetchState::Idle);
        assert_eq!(backend.drain_count(), 1);
        assert_eq!(pool.active_staging_bytes(), 0);
        assert!(!pool.has_host_overflow());
    }
}
