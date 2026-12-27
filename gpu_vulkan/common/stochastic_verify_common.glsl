// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef BITLOCK_GPU_VULKAN_STOCHASTIC_VERIFY_COMMON_GLSL
#define BITLOCK_GPU_VULKAN_STOCHASTIC_VERIFY_COMMON_GLSL

// gpu_vulkan/common/stochastic_verify_common.glsl — Single-Definition Pure-Integer ABI,
// Stateless SplitMix64 RNG & 64-Bit `uvec2` Helpers for Universal Stochastic Inference Shaders.
//
// What this header defines (0 `shared`, 0 `buffer`, 0 `OpTypeFloat`, 0 `OpCapability Int64`):
//   - Canonical 160 B `SpecControlState` (`40 x u32`) and 128 B `SamplingControlBlock` (`32 x u32`)
//     word offsets & control flags (matching `engine/src/common/sampling_config.rs` bit-for-bit).
//   - Pure 32-bit `uvec2` wide-integer helpers (`0 OpUDiv/OpUMod`, `0 subgroupShuffle`, `0 u128`).
//   - Exact Stafford Mix13 `SplitMix64` stateless RNG with the full 64-bit zero-cross-shift
//     counter (`UniversalStochasticSamplingSpec.lean::universal_rng_counter_injective`).
//   - Exact 32-bit CDF threshold (`cdf_shl30_gt_iff_u32_gt_shr30_exact`).
//
// Used by:
//   - `gpu_vulkan/common/sample_logits_common.glsl` (all 14 `sample_logits_*.comp` wrappers)
//   - `gpu_vulkan/backbone/spec_verify_reject_and_kv_rollback.comp`
//   - `gpu_vulkan/backbone/spec_verify_reject_and_kv_rollback_tree.comp`
//
// Calls:
//   - `gpu_vulkan/include/common_types.glsl`

#include "common_types.glsl"

const uint SAMPLING_Q30_ONE                     = 1u << 30u;
const uint SAMPLING_RNG_STREAM_TOKEN_PICK       = 0u;
const uint SAMPLING_RNG_STREAM_DRAFT_PICK       = 1u;
const uint SAMPLING_RNG_STREAM_VERIFY_ACCEPT    = 2u;
const uint SAMPLING_RNG_STREAM_RESIDUAL_PICK    = 3u;

// 160 B `SpecControlState` (`40 x u32`) word offsets in `spec_buf`.
const uint SPEC_OFF_KV_LEN                      = 0u;
const uint SPEC_OFF_ACTIVE_DRAFT_K              = 1u;
const uint SPEC_OFF_LAST_ACCEPTED               = 2u;
const uint SPEC_OFF_EMA_ACCEPT_Q8               = 3u;
const uint SPEC_OFF_LOW_ACCEPT_COOLDOWN         = 4u;
const uint SPEC_OFF_GENERATED_COUNT             = 5u;
const uint SPEC_OFF_EOS_HIT                     = 6u;
const uint SPEC_OFF_DRAFT_TOKENS_BASE           = 7u;
const uint SPEC_STATE_WORDS_U32                 = 40u;
const uint SPEC_COOLDOWN_PROBE_ACTIVE           = 0xFFFFFFFFu;

// 128 B `SamplingControlBlock` (`32 x u32`) word offsets relative to `sampling_ctrl_word_off`.
const uint SCTRL_OFF_INV_TEMP_BITS              = 0u;
const uint SCTRL_OFF_TOP_K                      = 1u;
const uint SCTRL_OFF_TOP_P_Q30                  = 2u;
const uint SCTRL_OFF_MIN_P_Q30                  = 3u;
const uint SCTRL_OFF_REPEAT_PENALTY_BITS        = 4u;
const uint SCTRL_OFF_INV_REPEAT_PENALTY_BITS    = 5u;
const uint SCTRL_OFF_FREQ_PENALTY_BITS          = 6u;
const uint SCTRL_OFF_PRES_PENALTY_BITS          = 7u;
const uint SCTRL_OFF_RNG_SEED_LO                = 8u;
const uint SCTRL_OFF_RNG_SEED_HI                = 9u;
const uint SCTRL_OFF_CONTROL_FLAGS              = 10u;
const uint SCTRL_OFF_FUNNEL_EFFECTIVE_TOP_K     = 11u;
const uint SCTRL_OFF_REQUEST_MAX_TOKENS         = 12u;
const uint SCTRL_OFF_EOS_COUNT                  = 13u;
const uint SCTRL_OFF_EOS_IDS_BASE               = 14u;
const uint SCTRL_OFF_SEEN_TOK_BITMAP_OFF        = 22u;
const uint SCTRL_OFF_SEEN_ROW_BITMAP_OFF        = 23u;

const uint SCTRL_MAX_DEVICE_EOS_IDS             = 8u;

const uint SCTRL_FLAG_HAS_LOGIT_BIAS            = 1u << 0u;
const uint SCTRL_FLAG_HAS_PENALTIES             = 1u << 1u;
const uint SCTRL_FLAG_DOWNWARD_ONLY_PENALTIES   = 1u << 2u;
const uint SCTRL_FLAG_POINT_MASS_ARGMAX         = 1u << 3u;
const uint SCTRL_FLAG_HAS_FREQ_PENALTY          = 1u << 4u;

// Pure 32-bit emulated 64x64 -> low-64 unsigned multiply (0 OpCapability Int64).
uvec2 verify_u64_mul_lo(uvec2 lhs, uvec2 rhs) {
    uint hi0, lo0;
    umulExtended(lhs.x, rhs.x, hi0, lo0);
    return uvec2(lo0, hi0 + lhs.x * rhs.y + lhs.y * rhs.x);
}

// Pure 32-bit emulated 64x32 -> low-64 unsigned multiply (`lhs * rhs < 2^64`).
uvec2 verify_u64_mul_u32_lo(uvec2 lhs, uint rhs) {
    uint hi0, lo0;
    umulExtended(lhs.x, rhs, hi0, lo0);
    return uvec2(lo0, hi0 + lhs.y * rhs);
}

// Constant-shift right by `shift_bits in [1..31]` on emulated 64-bit `uvec2`.
uvec2 verify_u64_shr_const(uvec2 val, uint shift_bits) {
    return uvec2((val.x >> shift_bits) | (val.y << (32u - shift_bits)), val.y >> shift_bits);
}

// Exact shift left by 30 bits of a `uint` into `uvec2` (`val * 2^30`).
uvec2 verify_u64_shl30(uint val) {
    return uvec2(val << 30u, val >> 2u);
}

// Exact Stafford Mix13 finalizer matching `engine/src/common/prng.rs::splitmix64_hash`.
uvec2 splitmix64_hash_uvec2(uvec2 word) {
    uvec2 mixed = word ^ verify_u64_shr_const(word, 30u);
    mixed = verify_u64_mul_lo(mixed, uvec2(0x1CE4E5B9u, 0xBF58476Du));
    mixed = mixed ^ verify_u64_shr_const(mixed, 27u);
    mixed = verify_u64_mul_lo(mixed, uvec2(0x133111EBu, 0x94D049BBu));
    return mixed ^ verify_u64_shr_const(mixed, 31u);
}

// Full 64-bit zero-cross-shift counter matching `encode_universal_rng_counter`
// (`UniversalStochasticSamplingSpec.lean::universal_rng_counter_injective`):
//   c_lo = orig_token_id (32 bits)
//   c_hi = (abs_pos & 0x00FFFFFF) | ((branch_idx & 0x1F) << 24) | ((stream_tag & 0x07) << 29)
uint universal_rng_uniform_q30(
    uint seed_lo,
    uint seed_hi,
    uint abs_pos,
    uint branch_idx,
    uint orig_token_id,
    uint stream_tag
) {
    uint counter_lo = orig_token_id;
    uint counter_hi = (abs_pos & 0x00FFFFFFu)
                    | ((branch_idx & 0x1Fu) << 24u)
                    | ((stream_tag & 0x07u) << 29u);
    uvec2 hashed = splitmix64_hash_uvec2(uvec2(seed_lo ^ counter_lo, seed_hi ^ counter_hi));
    return hashed.y >> 2u;
}

// Exact 32-bit CDF threshold `floor((total_mass_q30 * uniform_q30) / 2^30)` for `total_mass_q30 <= 2^30`
// and `uniform_q30 < 2^30` (`UniversalStochasticSamplingSpec.lean::cdf_shl30_gt_iff_u32_gt_shr30_exact`).
uint compute_cdf_threshold_u32(uint total_mass_q30, uint uniform_q30) {
    uint prod_hi, prod_lo;
    umulExtended(total_mass_q30, uniform_q30, prod_hi, prod_lo);
    return (prod_hi << 2u) | (prod_lo >> 30u);
}

#endif // BITLOCK_GPU_VULKAN_STOCHASTIC_VERIFY_COMMON_GLSL
