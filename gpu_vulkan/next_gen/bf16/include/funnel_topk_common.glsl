// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//
// Shared Pure-Integer ExactFunnel & BitNest-1R FlashProve Top-K Phase-0 Helpers
// (`gpu_vulkan/next_gen/bf16/include/funnel_topk_common.glsl`)
//   - 100% Pure Integer Core Vulkan 1.3 (`0 OpTypeFloat`, `0 OpUDiv/OpUMod`, `0 Int64`, `SpecId 0..5`).
//   - Dedicated `32 B` `FunnelTopkPushConstants` (`0` hijacked `MatrixPushConstants` fields).
//   - Single-definition `SamplingControlBlock` word offsets, conservative FP32 floor lower bound,
//     and single-call-site `sticky_merge_i64` helper (keeps post-RA VGPRs <= 24 across SG in {8,16,32,64}).
//   - Backed formally by Lean 4.35.0 theorems `exact_funnel_topk_zero_divergence`,
//     `exact_funnel_topk_zero_threshold_keeps_all`, `exact_funnel_mixed_buffer_topk_exact`, and
//     `unseen_witness_downward_penalty_mixed_topk_exact` (`UniversalStochasticSamplingSpec.lean`).
//
// Used by: `embed_funnel/funnel_pass2_topk_lb.comp`, `embed_funnel/funnel_bitnest1r_pass2_topk_lb.comp`.
// Calls:   `common_abi.glsl`, `sticky_i64_uvec2.glsl`.
#ifndef NEXTGEN_FUNNEL_TOPK_COMMON_GLSL
#define NEXTGEN_FUNNEL_TOPK_COMMON_GLSL

#define NEXTGEN_CUSTOM_PUSH_CONSTANT_BLOCK
#include "common_abi.glsl"
#include "sticky_i64_uvec2.glsl"

NEXTGEN_DECLARE_LOCAL_SIZE_1D();

// Dedicated `32 B` (`<= 128 B`) static push-constant block (100% request-invariant).
layout(push_constant) uniform FunnelTopkPushConstants {
    uint vocab_rows;
    uint num_tokens;
    uint out_row_stride_u32;
    uint survivor_slot_stride_u32;
    uint funnel_norms_word_off;
    uint sampling_ctrl_word_off;
    uint reserved_pad0;
    uint reserved_pad1;
} pc;

// Canonical `128 B` `SamplingControlBlock` offsets used by Phase-0 Top-K pruning.
const uint SCTRL_OFF_CONTROL_FLAGS          = 10u;
const uint SCTRL_OFF_FUNNEL_EFFECTIVE_TOP_K = 11u;
const uint SCTRL_OFF_SEEN_TOK_BITMAP_OFF    = 22u;
const uint SCTRL_OFF_SEEN_ROW_BITMAP_OFF    = 23u;
const uint SCTRL_FLAG_HAS_PENALTIES         = 1u << 1u;

// Bijective order-preserving mapping from IEEE-754 FP32 bits -> unsigned u32 (for exact atomicMax).
uint fp32_bits_to_ordered_u32(uint fp32_bits) {
    if (fp32_bits == 0x80000000u) fp32_bits = 0u;
    uint sign_mask = uint(int(fp32_bits) >> 31) | 0x80000000u;
    return fp32_bits ^ sign_mask;
}

// Exact directed IEEE-754 FP32 floor rounding of StickyAccI64 (pure integer, 0 floats, 0 FTZ).
// Yields a conservative lower bound (`<= exact`).
uint sticky_i64_to_fp32_floor(StickyAccI64 acc) {
    if ((acc.flags & STICKY64_FLAG_NAN) != 0u)     return 0x7FC00000u;
    if ((acc.flags & STICKY64_FLAG_POS_INF) != 0u) return 0x7F800000u;
    if ((acc.flags & STICKY64_FLAG_NEG_INF) != 0u) return 0xFF800000u;
    if ((acc.flags & STICKY64_FLAG_NONZERO) == 0u) return 0u;

    uint neg_flag   = acc.flags & STICKY64_FLAG_SIGN;
    uint sign_bit   = neg_flag << 31u;
    bool round_away = (neg_flag != 0u);

    int msb_idx    = u64_msb(acc.mag);
    int biased_exp = acc.exp2 + msb_idx + 127;
    if (biased_exp >= 255) {
        return sign_bit | (round_away ? 0x7F800000u : 0x7F7FFFFFu);
    }

    int target_shift = msb_idx - 23;
    if (biased_exp <= 0) {
        target_shift += (1 - biased_exp);
        biased_exp = 0;
    }

    uint significand = 0u;
    bool is_inexact  = false;
    if (target_shift > 0) {
        uint shift_amt = uint(target_shift);
        if (shift_amt >= 64u) {
            significand = 0u;
            is_inexact  = (acc.mag.x | acc.mag.y) != 0u;
        } else if (shift_amt >= 32u) {
            uint hi_shift = shift_amt - 32u;
            significand   = acc.mag.y >> hi_shift;
            uint hi_drop  = (hi_shift == 0u) ? 0u : (acc.mag.y << (32u - hi_shift));
            is_inexact    = (acc.mag.x | hi_drop) != 0u;
        } else {
            significand = (acc.mag.x >> shift_amt) | (acc.mag.y << (32u - shift_amt));
            is_inexact  = (acc.mag.x << (32u - shift_amt)) != 0u;
        }
    } else {
        significand = acc.mag.x << uint(-target_shift);
    }

    if (is_inexact && round_away) {
        significand += 1u;
    }
    if (biased_exp == 0) {
        if (significand >= 0x800000u) {
            biased_exp = 1;
            significand &= 0x7FFFFFu;
        }
    } else {
        if (significand >= 0x1000000u) {
            significand >>= 1u;
            biased_exp += 1;
            if (biased_exp >= 255) {
                return sign_bit | (round_away ? 0x7F800000u : 0x7F7FFFFFu);
            }
        }
        significand &= 0x7FFFFFu;
    }
    return sign_bit | (uint(biased_exp) << 23u) | significand;
}

// Single-call-site `sticky_merge_i64` lower-bound subtraction (`draft - (err + half_ulp)` -> ordered u32).
uint merge_draft_minus_error_to_ordered_lb(
    StickyAccI64 draft_acc,
    StickyAccI64 err_acc,
    StickyAccI64 half_ulp,
    bool has_half_ulp
) {
    StickyAccI64 merge_lhs = err_acc;
    StickyAccI64 merge_rhs = half_ulp;
    [[dont_unroll]]
    for (uint merge_step = 0u; merge_step < 2u; ++merge_step) {
        if (merge_step == 0u && !has_half_ulp) {
            // Skip step 0 merge when draft logit is zero or non-finite.
        } else {
            merge_lhs = sticky_merge_i64(merge_lhs, merge_rhs);
        }
        if (merge_step == 0u) {
            StickyAccI64 neg_err = merge_lhs;
            if ((neg_err.flags & STICKY64_FLAG_NONZERO) != 0u) {
                neg_err.flags ^= STICKY64_FLAG_SIGN;
            } else if ((neg_err.flags & STICKY64_FLAG_POS_INF) != 0u) {
                neg_err.flags = STICKY64_FLAG_NEG_INF;
            }
            merge_lhs = draft_acc;
            merge_rhs = neg_err;
        }
    }
    uint lb_fp32_bits = sticky_i64_to_fp32_floor(merge_lhs);
    bool lb_is_nan = (((lb_fp32_bits >> 23u) & 0xFFu) == 0xFFu) && ((lb_fp32_bits & 0x7FFFFFu) != 0u);
    return lb_is_nan ? 0u : fp32_bits_to_ordered_u32(lb_fp32_bits);
}

#endif // NEXTGEN_FUNNEL_TOPK_COMMON_GLSL
