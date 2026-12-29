// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef BITLOCK_VK_GQA_ATTENTION_COMMON_GLSL
#define BITLOCK_VK_GQA_ATTENTION_COMMON_GLSL

// gpu_vulkan/backbone/gqa/gqa_attention_common.glsl — Shared Exact StickyAccI64 Helpers
// for Grouped-Query Attention (GQA) and Bidirectional Self-Attention Shaders.
//
// What this header provides:
//   - Canonical StickyAccI64 non-finite/signed-zero merge, 48-bit product accumulation,
//     exact post-scaling, RNE encoding, and subgroup-size-agnostic workgroup reductions
//     (S in {8, 16, 32, 64, 128}, dynamic SpecId=5 local_size_x, 0 u128, 0 double-rounding).
//   - Shared LDS scratch `s_sg_sticky` and exact 2-limb online-softmax normalizer `l_tile`
//     reduction helper (`wave18_bf16_attn_ltile_two_limb_exact`).
//
// Used by:
//   - gpu_vulkan/backbone/gqa/attn_decode_n1_gqa_bf16.comp
//   - gpu_vulkan/backbone/gqa/attn_batched_gqa_bf16.comp
//   - gpu_vulkan/backbone/gqa/attn_decode_n1_gqa.comp
//   - gpu_vulkan/backbone/bidirectional_attn/attn_batched_gqa_or_bi.comp
//
// Calls:
//   - gpu_vulkan/common/{storage_accessors, subgroup_ops}.glsl
//   - gpu_vulkan/include/splitk_epilogue_common.glsl (0 u128 includes).

#include "storage_accessors.glsl"
#include "subgroup_ops.glsl"
#include "splitk_epilogue_common.glsl"

shared uint s_scores_bits[128];
shared uvec4 s_sg_sticky[BITLOCK_VK_SPEC_SG_RED_SLOTS];

const float ATTN_NEG_INF_F32 = -3.402823466e38;

#if BITLOCK_VK_USE_INT64 == 1
float attn_mul_f32_precise(float lhs_val, float rhs_val) {
    precise float prod_val = lhs_val * rhs_val;
    return prod_val;
}
#endif

void attn_merge_sticky_state(
    inout StickyAccI64 acc_dst,
    inout uint nonfin_dst,
    inout uint zero_neg_dst,
    StickyAccI64 acc_src,
    uint nonfin_src,
    uint zero_neg_src
) {
    if (nonfin_dst != 0u || nonfin_src != 0u) {
        uint lhs_bits = (nonfin_dst != 0u)
            ? nonfin_dst
            : (bitlock_i64_is_zero(acc_dst.acc)
                ? (zero_neg_dst << 31u)
                : (bitlock_i64_is_neg(acc_dst.acc) ? 0xBF800000u : 0x3F800000u));
        uint rhs_bits = (nonfin_src != 0u)
            ? nonfin_src
            : (bitlock_i64_is_zero(acc_src.acc)
                ? (zero_neg_src << 31u)
                : (bitlock_i64_is_neg(acc_src.acc) ? 0xBF800000u : 0x3F800000u));
        nonfin_dst = ieee_nonfin_add_bits_int(lhs_bits, rhs_bits);
        return;
    }
    bool dst_is_zero = bitlock_i64_is_zero(acc_dst.acc);
    bool src_is_zero = bitlock_i64_is_zero(acc_src.acc);
    if (src_is_zero) {
        if (dst_is_zero) {
            zero_neg_dst &= zero_neg_src;
        }
        return;
    }
    if (dst_is_zero) {
        acc_dst = acc_src;
        zero_neg_dst = 0u;
        return;
    }
    acc_dst = sticky_acc_i64_merge(acc_dst, acc_src);
    if (bitlock_i64_is_zero(acc_dst.acc)) {
        zero_neg_dst = 0u;
    }
}

void attn_accum_f32_prod_bits(
    uint lhs_f32_bits,
    uint rhs_f32_bits,
    inout StickyAccI64 acc,
    inout uint nonfin,
    inout uint zero_neg
) {
    uint sig_lhs, flags_lhs, nonfin_lhs, sig_rhs, flags_rhs, nonfin_rhs;
    int exp_lhs, exp_rhs;
    decompose_f32_bits_to_post_scale_int(lhs_f32_bits, sig_lhs, exp_lhs, flags_lhs, nonfin_lhs);
    decompose_f32_bits_to_post_scale_int(rhs_f32_bits, sig_rhs, exp_rhs, flags_rhs, nonfin_rhs);
    if (nonfin_lhs != 0u || nonfin_rhs != 0u) {
        uint prod_nonfin = ieee_nonfin_mul_bits_int(lhs_f32_bits, rhs_f32_bits);
        uint acc_bits = (nonfin != 0u)
            ? nonfin
            : (bitlock_i64_is_zero(acc.acc)
                ? (zero_neg << 31u)
                : (bitlock_i64_is_neg(acc.acc) ? 0xBF800000u : 0x3F800000u));
        nonfin = ieee_nonfin_add_bits_int(acc_bits, prod_nonfin);
        return;
    }
    if (sig_lhs == 0u || sig_rhs == 0u) {
        if (nonfin == 0u && bitlock_i64_is_zero(acc.acc)) {
            uint prod_neg_bit = (((flags_lhs ^ flags_rhs) & BITLOCK_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 1u : 0u;
            zero_neg &= prod_neg_bit;
        }
        return;
    }
    if (nonfin != 0u) {
        return;
    }
    uint prod_hi, prod_lo;
    umulExtended(sig_lhs, sig_rhs, prod_hi, prod_lo);
    BitLockU64 mag48 = bitlock_u64_from_uvec2(uvec2(prod_lo, prod_hi));
    bool is_neg = (((flags_lhs ^ flags_rhs) & BITLOCK_POST_SCALE_FLAG_NEGATIVE) != 0u);
    StickyAccI64 term = StickyAccI64(bitlock_i64_from_sign_mag(is_neg, mag48), (exp_lhs + exp_rhs) - 48);
    acc = sticky_acc_i64_merge(acc, term);
    if (bitlock_i64_is_zero(acc.acc)) {
        zero_neg = 0u;
    }
}

// Exact FP32 x BF16 product merged into StickyAccI64 without umulExtended (sig24 * sig8 <= 0xFEFFFF01 < 2^32).
void attn_accum_f32_bf16_prod_bits(
    uint lhs_f32_bits,
    uint rhs_bf16,
    inout StickyAccI64 acc,
    inout uint nonfin,
    inout uint zero_neg
) {
    uint sig_lhs, flags_lhs, nonfin_lhs;
    int exp_lhs;
    decompose_f32_bits_to_post_scale_int(lhs_f32_bits, sig_lhs, exp_lhs, flags_lhs, nonfin_lhs);
    uint rhs_mag = rhs_bf16 & 0x7FFFu;
    uint rhs_nonfin = (rhs_mag >= 0x7F80u) ? 1u : 0u;
    if (nonfin_lhs != 0u || rhs_nonfin != 0u) {
        uint prod_nonfin = ieee_nonfin_mul_bits_int(lhs_f32_bits, bf16_to_f32_bits_int(rhs_bf16));
        uint acc_bits = (nonfin != 0u)
            ? nonfin
            : (bitlock_i64_is_zero(acc.acc)
                ? (zero_neg << 31u)
                : (bitlock_i64_is_neg(acc.acc) ? 0xBF800000u : 0x3F800000u));
        nonfin = ieee_nonfin_add_bits_int(acc_bits, prod_nonfin);
        return;
    }
    bool is_neg = (((flags_lhs & BITLOCK_POST_SCALE_FLAG_NEGATIVE) != 0u) != ((rhs_bf16 & 0x8000u) != 0u));
    if (sig_lhs == 0u || rhs_mag == 0u) {
        if (nonfin == 0u && bitlock_i64_is_zero(acc.acc)) {
            zero_neg &= (is_neg ? 1u : 0u);
        }
        return;
    }
    if (nonfin != 0u) {
        return;
    }
    uint rhs_exp_raw = rhs_mag >> 7u;
    uint rhs_sig8 = (rhs_exp_raw == 0u) ? (rhs_mag & 0x7Fu) : (0x80u | (rhs_mag & 0x7Fu));
    int rhs_exp2 = ((rhs_exp_raw == 0u) ? 1 : int(rhs_exp_raw)) - 134;
    BitLockU64 mag32 = bitlock_u64_from_uvec2(uvec2(sig_lhs * rhs_sig8, 0u));
    StickyAccI64 term = StickyAccI64(bitlock_i64_from_sign_mag(is_neg, mag32), (exp_lhs - 24) + rhs_exp2);
    acc = sticky_acc_i64_merge(acc, term);
    if (bitlock_i64_is_zero(acc.acc)) {
        zero_neg = 0u;
    }
}

// Exact BF16 x BF16 product merged into StickyAccI64 without FP32 decomposition (sig8 * sig8 <= 65025).
void attn_accum_bf16_prod_bits(
    uint lhs_bf16,
    uint rhs_bf16,
    inout StickyAccI64 acc,
    inout uint nonfin,
    inout uint zero_neg
) {
    uint lhs_mag = lhs_bf16 & 0x7FFFu;
    uint rhs_mag = rhs_bf16 & 0x7FFFu;
    if (lhs_mag >= 0x7F80u || rhs_mag >= 0x7F80u) {
        uint prod_nonfin = ieee_nonfin_mul_bits_int(bf16_to_f32_bits_int(lhs_bf16), bf16_to_f32_bits_int(rhs_bf16));
        uint acc_bits = (nonfin != 0u)
            ? nonfin
            : (bitlock_i64_is_zero(acc.acc)
                ? (zero_neg << 31u)
                : (bitlock_i64_is_neg(acc.acc) ? 0xBF800000u : 0x3F800000u));
        nonfin = ieee_nonfin_add_bits_int(acc_bits, prod_nonfin);
        return;
    }
    bool is_neg = (((lhs_bf16 ^ rhs_bf16) & 0x8000u) != 0u);
    if (lhs_mag == 0u || rhs_mag == 0u) {
        if (nonfin == 0u && bitlock_i64_is_zero(acc.acc)) {
            zero_neg &= (is_neg ? 1u : 0u);
        }
        return;
    }
    if (nonfin != 0u) {
        return;
    }
    uint lhs_exp_raw = lhs_mag >> 7u;
    uint rhs_exp_raw = rhs_mag >> 7u;
    uint lhs_sig8 = (lhs_exp_raw == 0u) ? (lhs_mag & 0x7Fu) : (0x80u | (lhs_mag & 0x7Fu));
    uint rhs_sig8 = (rhs_exp_raw == 0u) ? (rhs_mag & 0x7Fu) : (0x80u | (rhs_mag & 0x7Fu));
    int prod_exp2 = int(max(lhs_exp_raw, 1u)) + int(max(rhs_exp_raw, 1u)) - 268;
    int signed_prod = is_neg ? -int(lhs_sig8 * rhs_sig8) : int(lhs_sig8 * rhs_sig8);
    acc = sticky_acc_i64_merge(acc, sticky_acc_i64_from_i32(signed_prod, prod_exp2));
    if (bitlock_i64_is_zero(acc.acc)) {
        zero_neg = 0u;
    }
}

void attn_scale_sticky_i64(
    inout StickyAccI64 acc,
    inout uint nonfin,
    inout uint zero_neg,
    uint scale_f32_bits
) {
    uint scale_sig, scale_flags, scale_nonfin;
    int scale_exp;
    decompose_f32_bits_to_post_scale_int(scale_f32_bits, scale_sig, scale_exp, scale_flags, scale_nonfin);
    if (nonfin != 0u || scale_nonfin != 0u) {
        uint acc_bits = (nonfin != 0u)
            ? nonfin
            : (bitlock_i64_is_zero(acc.acc)
                ? (zero_neg << 31u)
                : (bitlock_i64_is_neg(acc.acc) ? 0xBF800000u : 0x3F800000u));
        nonfin = ieee_nonfin_mul_bits_int(acc_bits, scale_f32_bits);
        acc = sticky_acc_i64_zero();
        return;
    }
    if (scale_sig == 0u || bitlock_i64_is_zero(acc.acc)) {
        uint acc_neg = bitlock_i64_is_zero(acc.acc) ? zero_neg : (bitlock_i64_is_neg(acc.acc) ? 1u : 0u);
        uint scale_neg = ((scale_flags & BITLOCK_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 1u : 0u;
        acc = sticky_acc_i64_zero();
        zero_neg = acc_neg ^ scale_neg;
        return;
    }
    acc = apply_int_post_scale_sticky_i64(acc, scale_sig, scale_exp, scale_flags);
    if (bitlock_i64_is_zero(acc.acc)) {
        zero_neg = 0u;
    }
}

uint attn_encode_sticky_i64(StickyAccI64 acc, uint nonfin, uint zero_neg, uint out_dtype) {
    return (nonfin == 0u && bitlock_i64_is_zero(acc.acc))
        ? ((zero_neg != 0u) ? ((out_dtype == BITLOCK_GPU_DTYPE_F32) ? 0x80000000u : 0x8000u) : 0u)
        : encode_sticky_i64_or_nonfin_to_dtype_int(acc, nonfin, out_dtype);
}

uint attn_encode_sticky_i64_f32(StickyAccI64 acc, uint nonfin, uint zero_neg) {
    return attn_encode_sticky_i64(acc, nonfin, zero_neg, BITLOCK_GPU_DTYPE_F32);
}

uint attn_encode_sticky_i64_bf16(StickyAccI64 acc, uint nonfin, uint zero_neg) {
    return attn_encode_sticky_i64(acc, nonfin, zero_neg, BITLOCK_GPU_DTYPE_BF16);
}

uvec4 attn_pack_sticky_uvec4(StickyAccI64 acc, uint nonfin, uint zero_neg) {
    uvec2 words = bitlock_i64_to_uvec2(acc.acc);
    return uvec4(words.x, words.y, uint(acc.exp2), (nonfin != 0u) ? nonfin : (zero_neg & 1u));
}

void attn_unpack_sticky_uvec4(uvec4 packed, out StickyAccI64 acc, out uint nonfin, out uint zero_neg) {
    acc = StickyAccI64(bitlock_i64_from_uvec2(packed.xy), int(packed.z));
    nonfin = (packed.w > 1u) ? packed.w : 0u;
    zero_neg = (packed.w <= 1u) ? (packed.w & 1u) : 0u;
}

float attn_wg_max_f32(float val, uint local_idx) {
    float sg_max = subgroupMax(val);
    uint sg_id = gl_SubgroupID;
    uint sg_cnt = gl_NumSubgroups;
    if (subgroupElect()) {
        s_sg_red_u32[sg_id] = floatBitsToUint(sg_max);
    }
    barrier();
    float best = ATTN_NEG_INF_F32;
    [[dont_unroll]]
    for (uint slot = 0u; slot < sg_cnt; ++slot) {
        best = max(best, uintBitsToFloat(s_sg_red_u32[slot]));
    }
    return best;
}

// Subgroup-size-agnostic (8/16/32/64/128) exact StickyAccI64 workgroup sum (0 FP32 tree drift).
// Uses one unified 2-pass loop so sticky_acc_i64_merge is instantiated at a single call site.
void attn_wg_sum_sticky_i64(
    inout StickyAccI64 acc,
    inout uint nonfin,
    inout uint zero_neg,
    uint local_idx,
    uint active_sgs
) {
    uint sg_size = gl_SubgroupSize;
    uint sg_id = gl_SubgroupID;
    [[dont_unroll]]
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint step_val = (pass == 0u) ? 1u : 0u;
        uint limit = (pass == 0u) ? sg_size : active_sgs;
        if (pass == 1u) {
            if (subgroupElect() && sg_id < active_sgs) {
                s_sg_sticky[sg_id] = attn_pack_sticky_uvec4(acc, nonfin, zero_neg);
            }
            barrier();
            if (local_idx == 0u) {
                acc = sticky_acc_i64_zero();
                nonfin = 0u;
                zero_neg = 1u;
            }
        }
        [[dont_unroll]]
        while (step_val < limit && (pass == 0u || local_idx == 0u)) {
            uvec4 partner_word;
            if (pass == 0u) {
                uvec4 cur_word = attn_pack_sticky_uvec4(acc, nonfin, zero_neg);
                partner_word = uvec4(
                    subgroupShuffleXor(cur_word.x, step_val),
                    subgroupShuffleXor(cur_word.y, step_val),
                    subgroupShuffleXor(cur_word.z, step_val),
                    subgroupShuffleXor(cur_word.w, step_val)
                );
                step_val <<= 1u;
            } else {
                partner_word = s_sg_sticky[step_val];
                step_val += 1u;
            }
            StickyAccI64 partner_acc;
            uint partner_nonfin, partner_zero_neg;
            attn_unpack_sticky_uvec4(partner_word, partner_acc, partner_nonfin, partner_zero_neg);
            attn_merge_sticky_state(acc, nonfin, zero_neg, partner_acc, partner_nonfin, partner_zero_neg);
        }
    }
    if (local_idx == 0u) {
        s_sg_sticky[0] = attn_pack_sticky_uvec4(acc, nonfin, zero_neg);
    }
    barrier();
    attn_unpack_sticky_uvec4(s_sg_sticky[0], acc, nonfin, zero_neg);
}

// Lean-proved exact online-softmax tile normalizer sum (`tile_cnt <= 128`):
// uses 4 non-negative int64 limbs (117 octaves, exp(-81.1) = 6e-36, < 2^60 per limb) over only
// the `active_sgs` subgroups covering `[0..tile_cnt-1]` (0 extra LDS when `2 * active_sgs <= slots`).
// Also executes a workgroup barrier that publishes `s_scores_bits[0..tile_cnt-1]` to all threads.
float attn_compute_softmax_tile_sum_f32(uint my_p_bits, uint local_idx, uint tile_cnt) {
    StickyAccI64 tile_sum_acc = sticky_acc_i64_zero();
    uint tile_sum_nonfin = 0u;
    uint tile_sum_zero_neg = 1u;
    uint active_sgs = min(gl_NumSubgroups, (tile_cnt + gl_SubgroupSize - 1u) >> uint(findLSB(gl_SubgroupSize)));
    active_sgs = max(active_sgs, 1u);
#if BITLOCK_VK_USE_INT64 == 1
    // Compile-time specialization constant: whenever local_size_x >= 256, active_sgs <= 128/SG <= lx/(2*SG) <= slots/2.
    const bool can_4limb = (BITLOCK_VK_SPEC_LOCAL_SIZE_X >= 256u);
    const uint num_limbs = can_4limb ? 4u : 2u;
    int64_t my_limb_val = int64_t(0);
    uint my_limb_idx = 4u;
    uint need_slow = 0u;
    if (local_idx < tile_cnt) {
        uint prob_mag = my_p_bits & 0x7FFFFFFFu;
        uint prob_sign = my_p_bits >> 31u;
        if (prob_mag >= 0x7F800000u || prob_sign != 0u) {
            need_slow = 1u;
        } else if (prob_mag != 0u) {
            uint prob_exp_raw = prob_mag >> 23u;
            if (prob_exp_raw > 127u) {
                need_slow = 1u;
            } else {
                int prob_exp_eff = (prob_exp_raw == 0u) ? 1 : int(prob_exp_raw);
                uint prob_mant24 = (prob_exp_raw == 0u) ? (prob_mag & 0x7FFFFFu) : (0x800000u | (prob_mag & 0x7FFFFFu));
                int exp_shift = 127 - prob_exp_eff;
                if (exp_shift <= 29) {
                    my_limb_idx = 0u;
                    my_limb_val = int64_t(prob_mant24) << uint(29 - exp_shift);
                } else if (exp_shift <= 58) {
                    my_limb_idx = 1u;
                    my_limb_val = int64_t(prob_mant24) << uint(58 - exp_shift);
                } else if (can_4limb && exp_shift <= 87) {
                    my_limb_idx = 2u;
                    my_limb_val = int64_t(prob_mant24) << uint(87 - exp_shift);
                } else if (can_4limb && exp_shift <= 116) {
                    my_limb_idx = 3u;
                    my_limb_val = int64_t(prob_mant24) << uint(116 - exp_shift);
                } else {
                    need_slow = 1u;
                }
            }
        }
    }
    if (gl_SubgroupID < active_sgs) {
        uint sg_slow = subgroupOr(need_slow);
        if (subgroupElect()) {
            s_sg_red_i32[gl_SubgroupID] = int(sg_slow);
        }
        [[dont_unroll]]
        for (uint k = 0u; k < num_limbs; ++k) {
            int64_t lv = (my_limb_idx == k) ? my_limb_val : int64_t(0);
            int64_t sg_v = (subgroupOr(uint(my_limb_idx == k)) != 0u) ? subgroupAdd(lv) : int64_t(0);
            if (subgroupElect()) {
                uvec2 w = bitlock_i64_to_uvec2(sg_v);
                uint dst = gl_SubgroupID + ((k >= 2u) ? active_sgs : 0u);
                if ((k & 1u) == 0u) {
                    s_sg_sticky[dst].xy = w;
                } else {
                    s_sg_sticky[dst].zw = w;
                }
            }
        }
    }
    // Publishes both s_sg_sticky and s_scores_bits[0..tile_cnt-1] to the whole workgroup (1 barrier total).
    barrier();
    uint slow_acc = 0u;
    if (subgroupElect()) {
        [[dont_unroll]]
        for (uint slot_idx = 0u; slot_idx < active_sgs; ++slot_idx) {
            slow_acc |= uint(s_sg_red_i32[slot_idx]);
        }
    }
    uint wg_slow = subgroupBroadcastFirst(slow_acc);
    if (wg_slow == 0u) {
        if (subgroupElect()) {
            // Merge non-negative limbs [0..num_limbs-1] (< 2^60 each) in descending exponent order (-52, -81, -110, -139).
            // Single-limb-at-a-time LDS accumulation eliminates 12 live VGPRs & keeps ISA compact.
            [[dont_unroll]]
            for (uint lidx = 0u; lidx < num_limbs; ++lidx) {
                int64_t lv = int64_t(0);
                uint base = (lidx >= 2u) ? active_sgs : 0u;
                [[dont_unroll]]
                for (uint slot_idx = 0u; slot_idx < active_sgs; ++slot_idx) {
                    uvec4 packed_w = s_sg_sticky[slot_idx + base];
                    lv += bitlock_i64_from_uvec2(((lidx & 1u) == 0u) ? packed_w.xy : packed_w.zw);
                }
                int le = -52 - int(lidx * 29u);
                if (lv != int64_t(0)) {
                    if (tile_sum_acc.acc == int64_t(0)) {
                        tile_sum_acc = StickyAccI64(lv, le);
                    } else {
                        uint64_t hi_u = uint64_t(tile_sum_acc.acc);
                        uint64_t lo_u = uint64_t(lv);
                        uint delta = uint(tile_sum_acc.exp2 - le);
                        uint msb_hi = 63u - bitlock_clz64(hi_u);
                        uint headroom = (msb_hi < 60u) ? (60u - msb_hi) : 0u;
                        bool fits = (delta <= headroom);
                        uint sh_hi = fits ? delta : (headroom + 1u);
                        int e_out = fits ? le : (tile_sum_acc.exp2 - int(headroom) - 1);
                        uint64_t lo_al = fits ? lo_u : sticky_shr_u64(lo_u, delta - headroom - 1u);
                        uint64_t abs_sum = (hi_u << sh_hi) + lo_al;
                        uint shr_ovf = (abs_sum >= (uint64_t(1) << 62u)) ? 1u : 0u;
                        uint64_t norm_mag = (shr_ovf != 0u) ? sticky_shr_u64(abs_sum, shr_ovf) : abs_sum;
                        tile_sum_acc = StickyAccI64(int64_t(norm_mag), e_out + int(shr_ovf));
                    }
                    tile_sum_zero_neg = 0u;
                }
            }
        }
    } else
#endif
    {
        tile_sum_acc = (local_idx < tile_cnt && (my_p_bits & 0x7FFFFFFFu) != 0u && (my_p_bits & 0x7FFFFFFFu) < 0x7F800000u)
            ? unpack_ieee_f32_bits_to_sticky_i64(my_p_bits)
            : sticky_acc_i64_zero();
        tile_sum_nonfin = (local_idx < tile_cnt && (my_p_bits & 0x7FFFFFFFu) >= 0x7F800000u) ? my_p_bits : 0u;
        tile_sum_zero_neg = (local_idx < tile_cnt) ? (my_p_bits >> 31u) : 1u;
        // Parallel subgroup-agnostic StickyAccI64 workgroup reduction over only the active_sgs subgroups.
        attn_wg_sum_sticky_i64(tile_sum_acc, tile_sum_nonfin, tile_sum_zero_neg, local_idx, active_sgs);
    }
    uint tile_sum_bits = 0u;
    if (subgroupElect()) {
        tile_sum_bits = attn_encode_sticky_i64_f32(tile_sum_acc, tile_sum_nonfin, tile_sum_zero_neg);
    }
    return uintBitsToFloat(subgroupBroadcastFirst(tile_sum_bits));
}

#endif // BITLOCK_VK_GQA_ATTENTION_COMMON_GLSL
