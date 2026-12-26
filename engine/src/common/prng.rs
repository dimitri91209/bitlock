// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Deterministic pseudo-random number generators (`SplitMix64`, `LCG64`) and sibling sign-seed hashing.
//!
//! Centralizes reproducible, cross-platform pseudo-random sequences used for fixture generation,
//! Fisher-Yates shuffles, Gaussian test-vector synthesis, and deterministic `H_64` Rademacher
//! sign-seed derivation across sibling Transformer projections (`{q,k,v}_proj`, `{gate,up}_proj`).
//!
//! Used by: `crate::verification::gpu_verify_suite`, `crate::cli::commands_bench`, `engine/tests/common/`,
//! and quantization sign-seed builders.
//! Calls: Pure wrapping 64-bit integer arithmetic and standard IEEE-754 `f64` scaling.

/// Advance a 64-bit `SplitMix64` state by one step and return the bijectively mixed 64-bit output word.
///
/// Mathematical exactness: Incrementing `state` by the odd golden-ratio constant `0x9E37_79B9_7F4A_7C15`
/// gives full period `2^64`, and Stafford's Mix13 avalanches every state bit across all 64 output bits
/// identically on every CPU/OS architecture.
///
/// Used by: `SplitMix64::next_u64`, `crate::verification::gpu_verify_suite`, and `engine/tests/`.
/// Calls: `u64::wrapping_add`, `u64::wrapping_mul`.
#[inline]
pub fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Stateful `SplitMix64` generator wrapper providing typed sampling and deterministic slice shuffling.
///
/// Used by: Test fixture generators and verification suites.
/// Calls: `splitmix64_next`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    /// Current internal 64-bit state word.
    pub state: u64,
}

impl SplitMix64 {
    /// Initialize a `SplitMix64` generator from an arbitrary 64-bit `seed`.
    /// Used by: Deterministic test harnesses.
    /// Calls: None.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generate the next 64-bit pseudo-random word.
    /// Used by: `next_u32`, `shuffle_slice`, and test-vector builders.
    /// Calls: `splitmix64_next`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        splitmix64_next(&mut self.state)
    }

    /// Generate a 32-bit pseudo-random word from the low 32 bits of `next_u64`.
    /// Used by: Synthetic `f32` bit-pattern generators.
    /// Calls: `SplitMix64::next_u64`.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
}

/// Disjoint stream tags for stateless counter-based speculative-decode RNG (`§6.4`, `L6`).
pub const SPEC_RNG_STREAM_PICK: u8 = 0;
pub const SPEC_RNG_STREAM_DRAFT: u8 = 1;
pub const SPEC_RNG_STREAM_ACCEPT: u8 = 2;
pub const SPEC_RNG_STREAM_RESID: u8 = 3;

/// Stateless Stafford Mix13 (`SplitMix64` finalizer) matching `spec_verify_reject_and_kv_rollback.comp`.
///
/// Used by: `spec_rng_uniform_q30` and pure-integer rejection-sampling parity tests.
/// Calls: Pure wrapping 64-bit integer arithmetic.
#[inline]
pub const fn splitmix64_hash(mut word: u64) -> u64 {
    word = (word ^ (word >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    word = (word ^ (word >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    word ^ (word >> 31)
}

/// Encode `(abs_pos:20, branch_idx:4, token_id:18, stream_tag:3)` into the exact disjoint 64-bit
/// counter layout proved injective by `Qwen4SpecAndSamplingSpec.spec_rng_counter_injective`:
/// - bits `0..19`:  `abs_pos` (`0..1_048_575`, covers `1M` context)
/// - bits `20..23`: `branch_idx` (`0..15`, covers `M <= 8` tree siblings)
/// - bits `24..39`: reserved `0`
/// - bits `40..57`: `token_id` (`0..262_143`, covers `vocab = 248_320`)
/// - bits `58..60`: reserved `0`
/// - bits `61..63`: `stream_tag` (`0..7`)
///
/// Used by: `spec_rng_uniform_q30` and `spec_verify_reject_and_kv_rollback.comp` parity tests.
#[inline]
pub const fn encode_spec_rng_counter(
    abs_pos: u32,
    branch_idx: u8,
    token_id: u32,
    stream_tag: u8,
) -> u64 {
    ((abs_pos & 0x000F_FFFF) as u64)
        | (((branch_idx & 0x0F) as u64) << 20)
        | (((token_id & 0x0003_FFFF) as u64) << 40)
        | (((stream_tag & 0x07) as u64) << 61)
}

/// Stateless exact uniform integer draw in `[0, 2^30)` (`z_hi >> 2`, zero float division).
///
/// Used by: `crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::spec_tree` and rejection-sampling tests.
/// Calls: `encode_spec_rng_counter`, `splitmix64_hash`.
#[inline]
pub const fn spec_rng_uniform_q30(
    seed: u64,
    abs_pos: u32,
    branch_idx: u8,
    token_id: u32,
    stream_tag: u8,
) -> u32 {
    let counter = encode_spec_rng_counter(abs_pos, branch_idx, token_id, stream_tag);
    (splitmix64_hash(seed ^ counter) >> 34) as u32
}

/// Advance a 64-bit Knuth MMIX linear congruential generator (`state * 6364136223846793005 + 1442695040888963407`).
///
/// Mathematical exactness: Multiplier `a == 1 (mod 4)` and odd increment `c` satisfy the Hull-Dobell theorem
/// for full `2^64` period modulo `2^64`.
///
/// Used by: `crate::cli::commands_bench::run_cpu_bench`, `lcg_f64_uniform`, and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `u64::wrapping_mul`, `u64::wrapping_add`.
#[inline]
pub fn lcg64_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

/// Sample a deterministic uniform `f64` in `[-1.0, +1.0)` using the top 53 bits of `lcg64_next`.
///
/// Used by: `lcg_normal_approx` and `engine/tests/common/tensor_generators.rs`.
/// Calls: `lcg64_next`.
#[inline]
pub fn lcg_f64_uniform(state: &mut u64) -> f64 {
    let bits = (lcg64_next(state) >> 11) as f64 / ((1u64 << 53) as f64);
    bits * 2.0 - 1.0
}

/// Sample a deterministic zero-mean, unit-variance approximate Gaussian `f64` by summing 6 uniform draws
/// (`variance = 6 * (1/3) = 2`) and scaling by `1 / sqrt(2) = 0.7071067811865476`.
///
/// Used by: `engine/tests/common/tensor_generators.rs` and `tcas_v3_codec_parity.rs`.
/// Calls: `lcg_f64_uniform`.
#[inline]
pub fn lcg_normal_approx(state: &mut u64) -> f64 {
    let mut s = 0.0;
    for _ in 0..6 {
        s += lcg_f64_uniform(state);
    }
    s * 0.7071067811865476
}

/// Derive a deterministic non-zero 64-bit `H_64` Rademacher sign seed shared across sibling projections
/// (`{q,k,v}_proj` -> `.attn_qkv`; `{gate,up}_proj` / `{w1,w3}` -> `.mlp_gate_up`) and per-expert
/// Mixture-of-Experts projections (`.experts.<id>.*` -> `.experts.*`) within the same layer so runtime
/// activation caches and 4-launch grouped Mixture-of-Experts slicers transform `x` once per shared input.
///
/// Mathematical exactness: Strips weight suffixes, collapses numeric `.experts.<id>.` expert indices to
/// `.experts.` while leaving non-expert dense tensor names untouched (`Cow::Borrowed`), canonicalizes
/// sibling suffixes, folds `role_code` and `k_cols` into a 64-bit FNV-1a hash (`0xcbf2_9ce4_8422_2325`,
/// prime `0x0100_0000_01b3`), applies Stafford's bijective Mix13 finalizer, and maps
/// `0 -> 0x9e37_79b9_7f4a_7c15` so `sign_seed_u64 == 0` remains reserved for "no seed".
///
/// Used by: Checkpoint quantizers and activation-cache / grouped Mixture-of-Experts reuse tests.
/// Calls: None (pure 64-bit integer hashing).
pub fn derive_sibling_sign_seed_u64(tensor_name: &str, role_code: u8, k_cols: u32) -> u64 {
    let base = crate::common::safetensors_header::strip_weight_suffix(tensor_name);
    let base_norm: std::borrow::Cow<'_, str> =
        if base.contains(".experts.") || base.starts_with("experts.") {
            let segs: Vec<&str> = base.split('.').collect();
            let mut kept: Vec<&str> = Vec::with_capacity(segs.len());
            for (i, &seg) in segs.iter().enumerate() {
                if i > 0
                    && segs[i - 1] == "experts"
                    && !seg.is_empty()
                    && seg.bytes().all(|b| b.is_ascii_digit())
                {
                    continue;
                }
                kept.push(seg);
            }
            std::borrow::Cow::Owned(kept.join("."))
        } else {
            std::borrow::Cow::Borrowed(base)
        };
    let b_ref: &str = base_norm.as_ref();
    let canon: String = if let Some(p) = b_ref
        .strip_suffix(".q_proj")
        .or_else(|| b_ref.strip_suffix(".k_proj"))
        .or_else(|| b_ref.strip_suffix(".v_proj"))
    {
        format!("{}.attn_qkv", p)
    } else if let Some(p) = b_ref
        .strip_suffix(".gate_proj")
        .or_else(|| b_ref.strip_suffix(".up_proj"))
        .or_else(|| b_ref.strip_suffix(".w1"))
        .or_else(|| b_ref.strip_suffix(".w3"))
    {
        format!("{}.mlp_gate_up", p)
    } else {
        b_ref.to_string()
    };
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ ((role_code as u64) << 40) ^ (k_cols as u64);
    for &b in canon.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let out = h ^ (h >> 31);
    if out == 0 { 0x9e37_79b9_7f4a_7c15 } else { out }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sibling_sign_seed_shares_qkv_and_gate_up() {
        let q = derive_sibling_sign_seed_u64("model.layers.0.self_attn.q_proj.weight", 1, 4096);
        let k = derive_sibling_sign_seed_u64("model.layers.0.self_attn.k_proj.weight", 1, 4096);
        let v = derive_sibling_sign_seed_u64("model.layers.0.self_attn.v_proj.weight", 1, 4096);
        let o = derive_sibling_sign_seed_u64("model.layers.0.self_attn.o_proj.weight", 1, 4096);
        assert_ne!(q, 0);
        assert_eq!(q, k);
        assert_eq!(k, v);
        assert_ne!(q, o);
    }

    #[test]
    fn test_sibling_sign_seed_shares_per_expert_moe_projections() {
        let g0 =
            derive_sibling_sign_seed_u64("model.layers.0.mlp.experts.0.gate_proj.weight", 1, 2048);
        let u63 =
            derive_sibling_sign_seed_u64("model.layers.0.mlp.experts.63.up_proj.weight", 1, 2048);
        let g127 = derive_sibling_sign_seed_u64(
            "model.layers.0.mlp.experts.127.gate_proj.weight",
            1,
            2048,
        );
        let g_stacked =
            derive_sibling_sign_seed_u64("model.layers.0.mlp.experts.gate_proj.weight", 1, 2048);
        assert_ne!(g0, 0);
        assert_eq!(g0, u63);
        assert_eq!(g0, g127);
        assert_eq!(g0, g_stacked);

        let d0 =
            derive_sibling_sign_seed_u64("model.layers.0.mlp.experts.0.down_proj.weight", 1, 1024);
        let d63 =
            derive_sibling_sign_seed_u64("model.layers.0.mlp.experts.63.down_proj.weight", 1, 1024);
        let d_stacked =
            derive_sibling_sign_seed_u64("model.layers.0.mlp.experts.down_proj.weight", 1, 1024);
        assert_ne!(d0, 0);
        assert_eq!(d0, d63);
        assert_eq!(d0, d_stacked);
        assert_ne!(g0, d0);

        let g_layer1 =
            derive_sibling_sign_seed_u64("model.layers.1.mlp.experts.0.gate_proj.weight", 1, 2048);
        assert_ne!(g0, g_layer1);

        let mix_w1_0 = derive_sibling_sign_seed_u64(
            "model.layers.0.block_sparse_moe.experts.0.w1.weight",
            1,
            4096,
        );
        let mix_w3_0 = derive_sibling_sign_seed_u64(
            "model.layers.0.block_sparse_moe.experts.0.w3.weight",
            1,
            4096,
        );
        let mix_w1_7 = derive_sibling_sign_seed_u64(
            "model.layers.0.block_sparse_moe.experts.7.w1.weight",
            1,
            4096,
        );
        let mix_w3_7 = derive_sibling_sign_seed_u64(
            "model.layers.0.block_sparse_moe.experts.7.w3.weight",
            1,
            4096,
        );
        assert_eq!(mix_w1_0, mix_w3_0);
        assert_eq!(mix_w1_0, mix_w1_7);
        assert_eq!(mix_w1_0, mix_w3_7);
    }

    #[test]
    fn test_spec_rng_counter_disjoint_and_q30_bounds() {
        let c0 = encode_spec_rng_counter(0, 0, 0, SPEC_RNG_STREAM_PICK);
        let c1 = encode_spec_rng_counter(1_048_575, 15, 262_143, 7);
        let c_draft = encode_spec_rng_counter(42, 3, 248_319, SPEC_RNG_STREAM_DRAFT);
        let c_accept = encode_spec_rng_counter(42, 3, 248_319, SPEC_RNG_STREAM_ACCEPT);
        let c_resid = encode_spec_rng_counter(42, 3, 248_319, SPEC_RNG_STREAM_RESID);
        assert_eq!(c0, 0);
        assert_ne!(c0, c1);
        assert_ne!(c_draft, c_accept);
        assert_ne!(c_accept, c_resid);
        assert_ne!(c_draft, c_resid);
        let u = spec_rng_uniform_q30(0x1234_5678_9ABC_DEF0, 1_048_575, 7, 248_319, SPEC_RNG_STREAM_ACCEPT);
        assert!(u < (1u32 << 30));
        assert_eq!(
            u,
            spec_rng_uniform_q30(0x1234_5678_9ABC_DEF0, 1_048_575, 7, 248_319, SPEC_RNG_STREAM_ACCEPT)
        );
    }
}
