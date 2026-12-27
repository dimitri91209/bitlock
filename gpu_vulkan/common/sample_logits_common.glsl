// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//
// Universal Vulkan 1.3+ Transcendental-Only Stochastic Sampler Core
// (`gpu_vulkan/common/sample_logits_common.glsl`)
//
// What this module computes:
//   Single canonical GPU-resident stochastic logit sampler included by the 14 single-purpose
//   `gpu_vulkan/backbone/sample_logits_*.comp` entrypoints (`FP32`, packed `2xBF16`, subnormal-exact
//   packed `2xFP16` x unpermuted/permuted x DirectDraw/DraftDrawAndQ30/VerifyQ30).
//   Reads per-request parameters from the 128 B `SamplingControlBlock` inside `spec_buf`, folds
//   intra-burst causal tentative tokens via a 1,024-bit LDS Bloom filter (`0` global bitmap mutation),
//   runs pre-`exp` `(ordered_logit_u32 DESC, orig_token_id ASC)` `top_k`, applies a single hardware
//   `exp()` + pure-integer IEEE-754 `FP32 -> Q30` RNE conversion, runs 16-bit limb-split `subgroupAdd`
//   mass reductions (`0 subgroupShuffle`, overflow-free up to `SG = 128`), tie-safe `top_p`, `O(1)`
//   `R60` reciprocal normalization (`sum p_q30 == 2^30` via `q30_leader_tok` remainder absorption),
//   and `lid`-ordered coalesced CDF draw when `SAMPLE_EMIT_MODE != 2`.
//
// Why the math is exact:
//   Backed formally by Lean 4.35.0 theorems in `proofs/BitLock/UniversalStochasticSamplingSpec.lean`:
//   `fp32ProbToQ30Rne_bounds`, `fp32ProbToQ30Rne_exp96_boundary_exact`, `tie_safe_topk_topp_tie_count_exact`,
//   `uvec2_16bit_limb_subgroup_sum_no_overflow_and_exact`, `q30_recip_q60_one_step_exact`,
//   `q30_argmax_remainder_exact`, `parallel_tiled_cdf_draw_exact`, `universal_rng_counter_injective`.
//
// Used by: `gpu_vulkan/backbone/sample_logits_*.comp` (14 single-purpose entrypoints).
// Calls:   `common_types.glsl`, `stochastic_verify_common.glsl`.
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_EXT_control_flow_attributes : require

#include "common_types.glsl"
#include "stochastic_verify_common.glsl"

BITLOCK_VK_DECLARE_LOCAL_SIZE_1D();

const uint SAMPLE_SPEC_INPUT_DTYPE = uint(SAMPLE_INPUT_DTYPE); // 0=fp32, 1=packed_bf16, 2=packed_fp16
const uint SAMPLE_SPEC_EMIT_MODE   = uint(SAMPLE_EMIT_MODE);   // 0=direct_draw, 1=draft_draw+q30+pos++, 2=verify_q30

layout(push_constant) uniform SampleLogitsPushConstants {
    uint vocab_size;
    uint raw_row_stride_u32;
    uint raw_base_word_off;
    uint q30_row_stride_u32;
    uint q30_base_word_off;
    uint sampling_ctrl_word_off;
    uint out_token_word_off;
    uint draft_step;
    uint target_seq_pos_plus_one;
} pc;

layout(std430, binding = 0) readonly buffer RawLogitsBuf      { uint data[]; } raw_logits;
#if SAMPLE_HAS_FIBER_PERM == 1
layout(std430, binding = 1) readonly buffer FiberPermBuf      { uint data[]; } fiber_perm;
layout(std430, binding = 2) readonly buffer LogitBiasBuf      { uint data[]; } logit_bias;
layout(std430, binding = 3) readonly buffer RecentCountsBuf   { uint data[]; } recent_counts;
layout(std430, binding = 4) coherent buffer WorkQ30Buf        { uint data[]; } out_q30;
layout(std430, binding = 5) buffer          SpecControlBuf    { uint data[]; } spec_buf;
#if SAMPLE_EMIT_MODE != 2
layout(std430, binding = 6) buffer          OutTokensOrPosBuf { uint data[]; } out_tokens_or_pos;
#endif
#else
layout(std430, binding = 1) readonly buffer LogitBiasBuf      { uint data[]; } logit_bias;
layout(std430, binding = 2) readonly buffer RecentCountsBuf   { uint data[]; } recent_counts;
layout(std430, binding = 3) coherent buffer WorkQ30Buf        { uint data[]; } out_q30;
layout(std430, binding = 4) buffer          SpecControlBuf    { uint data[]; } spec_buf;
#if SAMPLE_EMIT_MODE != 2
layout(std430, binding = 5) buffer          OutTokensOrPosBuf { uint data[]; } out_tokens_or_pos;
#endif
#endif

#if SAMPLE_EMIT_MODE != 2
shared uint shared_tile_probs[BITLOCK_VK_SPEC_LOCAL_SIZE_X];
shared uint shared_cdf_running_cum;
shared uint shared_cdf_winner_token_id;
#endif
shared uint shared_subgroup_max_ordered[BITLOCK_VK_SPEC_SG_RED_SLOTS];
shared uint shared_subgroup_min_token_id[BITLOCK_VK_SPEC_SG_RED_SLOTS];
shared uint shared_subgroup_sum_upper[BITLOCK_VK_SPEC_SG_RED_SLOTS];
shared uint shared_subgroup_leader[BITLOCK_VK_SPEC_SG_RED_SLOTS];
shared uint shared_tentative_tokens[32];
shared uint shared_tentative_bloom[32];
shared uint shared_radix_count_hist[16];
shared uint shared_radix_hist_mass_lo[16];
shared uint shared_radix_hist_mass_hi[16];
shared uint shared_max_ordered;
shared uint shared_argmax_token_id;
shared uint shared_finite_count;
shared uint shared_q30_leader_token_id;
shared uint shared_total_mass_lo;
shared uint shared_total_mass_hi;
shared uint shared_radix_prefix;
shared uint shared_radix_mask;
shared uint shared_radix_remaining_mass_lo;
shared uint shared_radix_remaining_mass_hi;
shared uint shared_tie_available;
shared uint shared_cutoff_val;
shared uint shared_max_tie_token_id;
shared uint shared_recip_q60;

uint fp32_to_ordered_u32(uint raw_bits) {
    uint exp_f = (raw_bits >> 23u) & 0xFFu;
    uint mant = raw_bits & 0x7FFFFFu;
    if (exp_f == 0xFFu && (mant != 0u || (raw_bits >> 31u) != 0u)) return 0u;
    if (raw_bits == 0x80000000u) raw_bits = 0u;
    uint mask = (int(raw_bits) >> 31) | 0x80000000u;
    return raw_bits ^ mask;
}

uint ordered_u32_to_fp32_bits(uint ordered_key) {
    uint mask = ((ordered_key & 0x80000000u) != 0u) ? 0x80000000u : 0xFFFFFFFFu;
    return ordered_key ^ mask;
}

uint f16_bits_to_f32_bits_pure_int(uint half_bits) {
    uint sign = (half_bits & 0x8000u) << 16u;
    uint exp16 = (half_bits >> 10u) & 0x1Fu;
    uint mant16 = half_bits & 0x03FFu;
    if (exp16 == 0u) {
        if (mant16 == 0u) return sign;
        uint msb = uint(findMSB(mant16));
        uint shift = 10u - msb;
        uint exp32 = 113u - shift;
        uint mant32 = ((mant16 << shift) & 0x03FFu) << 13u;
        return sign | (exp32 << 23u) | mant32;
    }
    if (exp16 == 31u) return sign | 0x7F800000u | (mant16 << 13u);
    return sign | ((exp16 + 112u) << 23u) | (mant16 << 13u);
}

uint fp32_prob_bits_to_q30_rne(uint prob_bits) {
    if ((prob_bits >> 31u) != 0u) return 0u;
    uint exp_p = (prob_bits >> 23u) & 0xFFu;
    uint mant = prob_bits & 0x7FFFFFu;
    if (exp_p == 0xFFu && mant != 0u) return 0u;
    if (exp_p >= 127u) return SAMPLING_Q30_ONE;
    if (exp_p < 96u) return 0u;
    uint sig24 = 0x800000u | mant;
    if (exp_p >= 120u) return sig24 << (exp_p - 120u);
    uint rshift = 120u - exp_p;
    uint quot = sig24 >> rshift;
    uint half_step = 1u << (rshift - 1u);
    uint rem = sig24 & ((1u << rshift) - 1u);
    return quot + uint(rem > half_step || (rem == half_step && (quot & 1u) != 0u));
}

void wg_reduce_sum_u64(uint val_lo, uint val_hi, uint lid) {
    uint sg_lo16 = subgroupAdd(val_lo & 0xFFFFu);
    uint sg_hi16 = subgroupAdd(val_lo >> 16u);
    uint sg_up32 = subgroupAdd(val_hi);
    if (subgroupElect()) {
        shared_subgroup_max_ordered[gl_SubgroupID]  = sg_lo16;
        shared_subgroup_min_token_id[gl_SubgroupID] = sg_hi16;
        shared_subgroup_sum_upper[gl_SubgroupID]    = sg_up32;
    }
    barrier();
    if (lid == 0u) {
        uvec2 acc = uvec2(0u, 0u);
        [[dont_unroll]]
        for (uint sg_idx = 0u; sg_idx < gl_NumSubgroups; ++sg_idx) {
            uint mid = shared_subgroup_min_token_id[sg_idx];
            uvec2 term = uvec2(
                shared_subgroup_max_ordered[sg_idx],
                shared_subgroup_sum_upper[sg_idx] + (mid >> 16u)
            );
            acc = uvec2_add(acc, term);
            acc = uvec2_add(acc, uvec2(mid << 16u, 0u));
        }
        shared_total_mass_lo = acc.x;
        shared_total_mass_hi = acc.y;
    }
    barrier();
}

uint load_raw_logit_fp32_bits(uint raw_row_off, uint row_idx) {
    if (SAMPLE_SPEC_INPUT_DTYPE == 1u) {
        uint pair = raw_logits.data[raw_row_off + (row_idx >> 1u)];
        return ((pair >> ((row_idx & 1u) << 4u)) & 0xFFFFu) << 16u;
    }
    if (SAMPLE_SPEC_INPUT_DTYPE == 2u) {
        uint pair = raw_logits.data[raw_row_off + (row_idx >> 1u)];
        return f16_bits_to_f32_bits_pure_int((pair >> ((row_idx & 1u) << 4u)) & 0xFFFFu);
    }
    return raw_logits.data[raw_row_off + row_idx];
}

uint compute_adjusted_ordered_key(
    uint raw_bits,
    uint orig_token_id,
    uint ctrl_flags,
    uint seen_bmp_off,
    uint tentative_cnt,
    uint rep_bits,
    uint inv_rep_bits,
    uint freq_bits,
    uint pres_bits
) {
    uint exp_f = (raw_bits >> 23u) & 0xFFu;
    uint mant = raw_bits & 0x7FFFFFu;
    if (exp_f == 0xFFu && (mant != 0u || (raw_bits >> 31u) != 0u)) return 0u;
    if (exp_f == 0xFFu) return fp32_to_ordered_u32(0x7F800000u);
    precise float val = uintBitsToFloat(raw_bits);
    if ((ctrl_flags & SCTRL_FLAG_HAS_LOGIT_BIAS) != 0u) {
        precise float bias_v = uintBitsToFloat(logit_bias.data[orig_token_id]);
        precise float biased = val + bias_v;
        val = biased;
    }
    if ((ctrl_flags & SCTRL_FLAG_HAS_PENALTIES) != 0u) {
        uint extra_cnt = 0u;
        if (tentative_cnt > 0u) {
            uint bloom_word = shared_tentative_bloom[(orig_token_id * 0x9E3779B9u) >> 27u];
            if (((bloom_word >> (orig_token_id & 31u)) & 1u) != 0u) {
                [[dont_unroll]]
                for (uint tent_idx = 0u; tent_idx < tentative_cnt; ++tent_idx) {
                    if (shared_tentative_tokens[tent_idx] == orig_token_id) extra_cnt += 1u;
                }
            }
        }
        uint seen_word = spec_buf.data[seen_bmp_off + (orig_token_id >> 5u)];
        bool is_seen = (((seen_word >> (orig_token_id & 31u)) & 1u) != 0u) || (extra_cnt > 0u);
        if (is_seen) {
            if (rep_bits != 0x3F800000u) {
                float rep_scale = (val <= 0.0) ? uintBitsToFloat(rep_bits) : uintBitsToFloat(inv_rep_bits);
                precise float scaled = val * rep_scale;
                val = scaled;
            }
            bool has_freq = ((ctrl_flags & SCTRL_FLAG_HAS_FREQ_PENALTY) != 0u)
                && ((freq_bits & 0x7FFFFFFFu) != 0u);
            bool has_pres = (pres_bits & 0x7FFFFFFFu) != 0u;
            if (has_freq) {
                uint total_cnt = recent_counts.data[orig_token_id] + extra_cnt;
                if (total_cnt > 0u) {
                    precise float freq_term = uintBitsToFloat(freq_bits) * float(total_cnt);
                    precise float fp_sum = freq_term + uintBitsToFloat(pres_bits);
                    precise float penalized = val - fp_sum;
                    val = penalized;
                } else if (has_pres) {
                    precise float penalized = val - uintBitsToFloat(pres_bits);
                    val = penalized;
                }
            } else if (has_pres) {
                precise float penalized = val - uintBitsToFloat(pres_bits);
                val = penalized;
            }
        }
    }
    return fp32_to_ordered_u32(floatBitsToUint(val));
}

uint select_kth_smallest_tie_token(
    uint vocab_size,
    uint wg_size,
    uint lid,
    uint q30_row_off,
    uint tie_val,
    uint need_ties
) {
    if (lid == 0u) {
        shared_radix_prefix = 0u;
        shared_radix_mask = 0u;
        shared_radix_remaining_mass_lo = need_ties;
    }
    barrier();
    [[dont_unroll]]
    for (uint pass = 0u; pass < 8u; ++pass) {
        uint shift = 28u - (pass << 2u);
        [[dont_unroll]]
        for (uint idx = lid; idx < 16u; idx += wg_size) shared_radix_count_hist[idx] = 0u;
        barrier();
        uint prefix = shared_radix_prefix;
        uint mask = shared_radix_mask;
        [[dont_unroll]]
        for (uint tok_id = lid; tok_id < vocab_size; tok_id += wg_size) {
            if (out_q30.data[q30_row_off + tok_id] == tie_val && (tok_id & mask) == prefix) {
                atomicAdd(shared_radix_count_hist[(tok_id >> shift) & 0xFu], 1u);
            }
        }
        barrier();
        if (lid == 0u) {
            uint rem = shared_radix_remaining_mass_lo;
            uint chosen = 0u;
            [[dont_unroll]]
            for (uint nib = 0u; nib < 16u; ++nib) {
                uint cnt = shared_radix_count_hist[nib];
                if (cnt >= rem) {
                    chosen = nib;
                    break;
                }
                rem -= cnt;
            }
            shared_radix_prefix = prefix | (chosen << shift);
            shared_radix_mask = mask | (0xFu << shift);
            shared_radix_remaining_mass_lo = rem;
        }
        barrier();
    }
    return shared_radix_prefix;
}

void main() {
    uint tok = gl_WorkGroupID.x;
    uint lid = gl_LocalInvocationID.x;
    uint wg_size = BITLOCK_VK_SPEC_LOCAL_SIZE_X;
    uint vocab_size = pc.vocab_size;
    if (vocab_size == 0u) return;

    uint ctrl_base    = pc.sampling_ctrl_word_off;
    uint inv_t_bits   = spec_buf.data[ctrl_base + SCTRL_OFF_INV_TEMP_BITS];
    uint top_k        = spec_buf.data[ctrl_base + SCTRL_OFF_TOP_K];
    uint top_p_q30    = spec_buf.data[ctrl_base + SCTRL_OFF_TOP_P_Q30];
    uint min_p_q30    = spec_buf.data[ctrl_base + SCTRL_OFF_MIN_P_Q30];
    uint rep_bits     = spec_buf.data[ctrl_base + SCTRL_OFF_REPEAT_PENALTY_BITS];
    uint inv_rep_bits = spec_buf.data[ctrl_base + SCTRL_OFF_INV_REPEAT_PENALTY_BITS];
    uint freq_bits    = spec_buf.data[ctrl_base + SCTRL_OFF_FREQ_PENALTY_BITS];
    uint pres_bits    = spec_buf.data[ctrl_base + SCTRL_OFF_PRES_PENALTY_BITS];
#if SAMPLE_EMIT_MODE != 2
    uint seed_lo      = spec_buf.data[ctrl_base + SCTRL_OFF_RNG_SEED_LO];
    uint seed_hi      = spec_buf.data[ctrl_base + SCTRL_OFF_RNG_SEED_HI];
#endif
    uint ctrl_flags   = spec_buf.data[ctrl_base + SCTRL_OFF_CONTROL_FLAGS];
    uint seen_bmp_off = spec_buf.data[ctrl_base + SCTRL_OFF_SEEN_TOK_BITMAP_OFF];

    uint tentative_cnt = 0u;
    if (SAMPLE_SPEC_EMIT_MODE == 1u) {
        tentative_cnt = min(pc.draft_step, 31u);
    } else if (SAMPLE_SPEC_EMIT_MODE == 2u) {
        tentative_cnt = min(tok, 31u);
    }

    [[dont_unroll]]
    for (uint idx = lid; idx < 32u; idx += wg_size) shared_tentative_bloom[idx] = 0u;
    barrier();
    if ((ctrl_flags & SCTRL_FLAG_HAS_PENALTIES) != 0u) {
        [[dont_unroll]]
        for (uint idx = lid; idx < tentative_cnt; idx += wg_size) {
            uint tent_tok = spec_buf.data[SPEC_OFF_DRAFT_TOKENS_BASE + 1u + idx];
            shared_tentative_tokens[idx] = tent_tok;
            atomicOr(shared_tentative_bloom[(tent_tok * 0x9E3779B9u) >> 27u], 1u << (tent_tok & 31u));
        }
    }
    barrier();

    uint raw_row_off = pc.raw_base_word_off + tok * pc.raw_row_stride_u32;
    uint q30_row_off = pc.q30_base_word_off + tok * pc.q30_row_stride_u32;
    bool early_point_mass = (inv_t_bits == 0u)
        || (top_k == 1u)
        || ((ctrl_flags & SCTRL_FLAG_POINT_MASS_ARGMAX) != 0u);

    uint best_ord = 0u;
    uint best_tok = 0xFFFFFFFFu;
    uint local_finite = 0u;
    [[dont_unroll]]
    for (uint row_idx = lid; row_idx < vocab_size; row_idx += wg_size) {
#if SAMPLE_HAS_FIBER_PERM == 1
        uint orig_token_id = fiber_perm.data[row_idx];
#else
        uint orig_token_id = row_idx;
#endif
        uint raw_bits = load_raw_logit_fp32_bits(raw_row_off, row_idx);
        uint ord = compute_adjusted_ordered_key(
            raw_bits, orig_token_id, ctrl_flags, seen_bmp_off, tentative_cnt,
            rep_bits, inv_rep_bits, freq_bits, pres_bits
        );
        if (!early_point_mass) {
            out_q30.data[q30_row_off + orig_token_id] = ord;
        }
        if (ord > 0u) local_finite += 1u;
        if (best_tok == 0xFFFFFFFFu || ord > best_ord || (ord == best_ord && orig_token_id < best_tok)) {
            best_ord = ord;
            best_tok = orig_token_id;
        }
    }
    uint sg_ord = subgroupMax(best_ord);
    uint sg_min_tok = subgroupMin((best_ord == sg_ord) ? best_tok : 0xFFFFFFFFu);
    uint sg_fin = subgroupAdd(local_finite);
    if (subgroupElect()) {
        shared_subgroup_max_ordered[gl_SubgroupID]  = sg_ord;
        shared_subgroup_min_token_id[gl_SubgroupID] = sg_min_tok;
        shared_subgroup_sum_upper[gl_SubgroupID]    = sg_fin;
    }
#if SAMPLE_HAS_FIBER_PERM == 1
    memoryBarrierBuffer();
#endif
    barrier();
    if (lid == 0u) {
        uint g_ord = 0u;
        uint g_tok = 0xFFFFFFFFu;
        uint g_fin = 0u;
        [[dont_unroll]]
        for (uint sg_idx = 0u; sg_idx < gl_NumSubgroups; ++sg_idx) {
            uint so = shared_subgroup_max_ordered[sg_idx];
            uint st = shared_subgroup_min_token_id[sg_idx];
            g_fin += shared_subgroup_sum_upper[sg_idx];
            if (st != 0xFFFFFFFFu && (g_tok == 0xFFFFFFFFu || so > g_ord || (so == g_ord && st < g_tok))) {
                g_ord = so;
                g_tok = st;
            }
        }
        if (g_tok == 0xFFFFFFFFu || g_fin == 0u) {
            g_tok = 0u;
            g_ord = 0u;
        }
        shared_max_ordered = g_ord;
        shared_argmax_token_id = g_tok;
        shared_finite_count = g_fin;
    }
    barrier();

    uint max_ord = shared_max_ordered;
    uint argmax_tok = shared_argmax_token_id;
    uint finite_cnt = shared_finite_count;
    uint max_bits = ordered_u32_to_fp32_bits(max_ord);
    bool is_point_mass = early_point_mass || (finite_cnt == 0u) || (((max_bits >> 23u) & 0xFFu) == 0xFFu);

    if (is_point_mass) {
        if (SAMPLE_SPEC_EMIT_MODE == 1u || SAMPLE_SPEC_EMIT_MODE == 2u) {
            [[dont_unroll]]
            for (uint tok_id = lid; tok_id < vocab_size; tok_id += wg_size) {
                out_q30.data[q30_row_off + tok_id] = (tok_id == argmax_tok) ? SAMPLING_Q30_ONE : 0u;
            }
        }
        if (lid == 0u) {
#if SAMPLE_EMIT_MODE == 1
            spec_buf.data[SPEC_OFF_DRAFT_TOKENS_BASE + 1u + pc.draft_step] = argmax_tok;
            out_tokens_or_pos.data[0] += 1u;
#elif SAMPLE_EMIT_MODE != 2
            out_tokens_or_pos.data[pc.out_token_word_off + tok] = argmax_tok;
#endif
        }
        return;
    }

    uint k_cut_ord = 1u;
    uint max_k_tie_tok = 0xFFFFFFFFu;
    if (top_k > 0u && finite_cnt > top_k) {
        if (lid == 0u) {
            shared_radix_prefix = 0u;
            shared_radix_mask = 0u;
            shared_radix_remaining_mass_lo = top_k;
            shared_tie_available = 0u;
        }
        barrier();
        [[dont_unroll]]
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint shift = 28u - (pass << 2u);
            [[dont_unroll]]
            for (uint idx = lid; idx < 16u; idx += wg_size) shared_radix_count_hist[idx] = 0u;
            barrier();
            uint prefix = shared_radix_prefix;
            uint mask = shared_radix_mask;
            [[dont_unroll]]
            for (uint tok_id = lid; tok_id < vocab_size; tok_id += wg_size) {
                uint ord = out_q30.data[q30_row_off + tok_id];
                if (ord > 0u && (ord & mask) == prefix) {
                    atomicAdd(shared_radix_count_hist[(ord >> shift) & 0xFu], 1u);
                }
            }
            barrier();
            if (lid == 0u) {
                uint rem = shared_radix_remaining_mass_lo;
                uint chosen = 0u;
                uint avail = 0u;
                [[dont_unroll]]
                for (int nib = 15; nib >= 0; --nib) {
                    uint cnt = shared_radix_count_hist[uint(nib)];
                    if (cnt >= rem) {
                        chosen = uint(nib);
                        avail = cnt;
                        break;
                    }
                    rem -= cnt;
                }
                shared_radix_prefix = prefix | (chosen << shift);
                shared_radix_mask = mask | (0xFu << shift);
                shared_radix_remaining_mass_lo = rem;
                shared_tie_available = avail;
            }
            barrier();
        }
        k_cut_ord = shared_radix_prefix;
        uint need_k_ties = shared_radix_remaining_mass_lo;
        if (shared_tie_available > need_k_ties) {
            max_k_tie_tok = select_kth_smallest_tie_token(
                vocab_size, wg_size, lid, q30_row_off, k_cut_ord, need_k_ties
            );
        }
    }

    float max_logit = uintBitsToFloat(max_bits);
    float inv_temperature = uintBitsToFloat(inv_t_bits);
    uvec2 local_sum = uvec2(0u, 0u);
    uint local_leader = 0xFFFFFFFFu;
    [[dont_unroll]]
    for (uint tok_id = lid; tok_id < vocab_size; tok_id += wg_size) {
        uint ord = out_q30.data[q30_row_off + tok_id];
        uint w_q30 = 0u;
        if (ord > k_cut_ord || (ord == k_cut_ord && tok_id <= max_k_tie_tok)) {
            if (ord == max_ord || tok_id == argmax_tok) {
                w_q30 = SAMPLING_Q30_ONE;
            } else {
                precise float diff = uintBitsToFloat(ordered_u32_to_fp32_bits(ord)) - max_logit;
                precise float shifted = diff * inv_temperature;
                if (shifted >= -22.0) {
                    float prob = exp(min(shifted, 0.0));
                    w_q30 = fp32_prob_bits_to_q30_rne(floatBitsToUint(prob));
                }
            }
            if (min_p_q30 > 0u && tok_id != argmax_tok && w_q30 < min_p_q30) {
                w_q30 = 0u;
            }
        }
        out_q30.data[q30_row_off + tok_id] = w_q30;
        local_sum = uvec2_add(local_sum, uvec2(w_q30, 0u));
        if (w_q30 == SAMPLING_Q30_ONE && tok_id < local_leader) {
            local_leader = tok_id;
        }
    }
    uint sg_leader = subgroupMin(local_leader);
    if (subgroupElect()) shared_subgroup_leader[gl_SubgroupID] = sg_leader;
    wg_reduce_sum_u64(local_sum.x, local_sum.y, lid);
    if (lid == 0u) {
        uint global_leader = argmax_tok;
        [[dont_unroll]]
        for (uint sg_idx = 0u; sg_idx < gl_NumSubgroups; ++sg_idx) {
            global_leader = min(global_leader, shared_subgroup_leader[sg_idx]);
        }
        shared_q30_leader_token_id = global_leader;
    }
    barrier();

    uvec2 total = uvec2(shared_total_mass_lo, shared_total_mass_hi);
    uint q30_leader_tok = shared_q30_leader_token_id;

    if (top_p_q30 > 0u && top_p_q30 < SAMPLING_Q30_ONE) {
        if (lid == 0u) {
            uvec2 prod_hi, prod_lo;
            uvec2_mul_u64_u32_to_u128(total, top_p_q30, prod_hi, prod_lo);
            uvec2 target = uvec2(
                (prod_lo.x >> 30u) | (prod_lo.y << 2u),
                (prod_lo.y >> 30u) | (prod_hi.x << 2u)
            );
            if ((prod_lo.x & 0x3FFFFFFFu) != 0u) target = uvec2_add(target, uvec2(1u, 0u));
            if (uvec2_is_zero(target)) target = uvec2(1u, 0u);
            shared_radix_prefix = 0u;
            shared_radix_mask = 0u;
            shared_radix_remaining_mass_lo = target.x;
            shared_radix_remaining_mass_hi = target.y;
            shared_total_mass_lo = target.x;
            shared_total_mass_hi = target.y;
            shared_tie_available = 0u;
        }
        barrier();

        [[dont_unroll]]
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint shift = 28u - (pass << 2u);
            [[dont_unroll]]
            for (uint idx = lid; idx < 16u; idx += wg_size) {
                shared_radix_count_hist[idx] = 0u;
                shared_radix_hist_mass_lo[idx] = 0u;
                shared_radix_hist_mass_hi[idx] = 0u;
            }
            barrier();
            uint prefix = shared_radix_prefix;
            uint mask = shared_radix_mask;
            [[dont_unroll]]
            for (uint tok_id = lid; tok_id < vocab_size; tok_id += wg_size) {
                uint weight = out_q30.data[q30_row_off + tok_id];
                if (weight > 0u && (weight & mask) == prefix) {
                    uint nib = (weight >> shift) & 0xFu;
                    atomicAdd(shared_radix_count_hist[nib], 1u);
                    uint old_lo = atomicAdd(shared_radix_hist_mass_lo[nib], weight);
                    if (old_lo + weight < old_lo) atomicAdd(shared_radix_hist_mass_hi[nib], 1u);
                }
            }
            barrier();
            if (lid == 0u) {
                uvec2 rem = uvec2(shared_radix_remaining_mass_lo, shared_radix_remaining_mass_hi);
                uint chosen = 0u;
                uint avail = 0u;
                [[dont_unroll]]
                for (int nib = 15; nib >= 0; --nib) {
                    uvec2 hist_mass = uvec2(
                        shared_radix_hist_mass_lo[uint(nib)],
                        shared_radix_hist_mass_hi[uint(nib)]
                    );
                    if (uvec2_ge_u(hist_mass, rem)) {
                        chosen = uint(nib);
                        avail = shared_radix_count_hist[uint(nib)];
                        break;
                    }
                    rem = uvec2_sub(rem, hist_mass);
                }
                shared_radix_prefix = prefix | (chosen << shift);
                shared_radix_mask = mask | (0xFu << shift);
                shared_radix_remaining_mass_lo = rem.x;
                shared_radix_remaining_mass_hi = rem.y;
                shared_tie_available = avail;
            }
            barrier();
        }

        if (lid == 0u) {
            uint p_cut_w = shared_radix_prefix;
            uvec2 rem_mass = uvec2(shared_radix_remaining_mass_lo, shared_radix_remaining_mass_hi);
            uvec2 num = uvec2_sub(uvec2_add(rem_mass, uvec2(p_cut_w, 0u)), uvec2(1u, 0u));
            uint q_ties = 0u;
            uvec2 div_rem = uvec2(0u, 0u);
            [[dont_unroll]]
            for (int bit = 63; bit >= 0; --bit) {
                uint src_word = (bit >= 32) ? num.y : num.x;
                uint src_bit = (src_word >> uint(bit & 31)) & 1u;
                div_rem = uvec2((div_rem.x << 1u) | src_bit, (div_rem.y << 1u) | (div_rem.x >> 31u));
                if (uvec2_ge_u(div_rem, uvec2(p_cut_w, 0u))) {
                    div_rem = uvec2_sub(div_rem, uvec2(p_cut_w, 0u));
                    if (bit < 32) q_ties |= (1u << uint(bit));
                }
            }
            q_ties = clamp(q_ties, 1u, max(shared_tie_available, 1u));
            shared_cutoff_val = p_cut_w;
            shared_radix_remaining_mass_lo = q_ties;
            uvec2 strict_gt_mass = uvec2_sub(uvec2(shared_total_mass_lo, shared_total_mass_hi), rem_mass);
            uvec2 tie_mass = uvec2_mul_u32_u32(q_ties, p_cut_w);
            uvec2 kept_total = uvec2_add(strict_gt_mass, tie_mass);
            shared_total_mass_lo = kept_total.x;
            shared_total_mass_hi = kept_total.y;
        }
        barrier();

        uint p_cut_w = shared_cutoff_val;
        uint need_p_ties = shared_radix_remaining_mass_lo;
        uint max_p_tie_tok = 0xFFFFFFFFu;
        if (shared_tie_available > need_p_ties) {
            max_p_tie_tok = select_kth_smallest_tie_token(
                vocab_size, wg_size, lid, q30_row_off, p_cut_w, need_p_ties
            );
        }
        if (lid == 0u) shared_max_tie_token_id = max_p_tie_tok;
        barrier();

        max_p_tie_tok = shared_max_tie_token_id;
        [[dont_unroll]]
        for (uint tok_id = lid; tok_id < vocab_size; tok_id += wg_size) {
            uint weight = out_q30.data[q30_row_off + tok_id];
            if (weight < p_cut_w || (weight == p_cut_w && tok_id > max_p_tie_tok)) {
                out_q30.data[q30_row_off + tok_id] = 0u;
            }
        }
        barrier();
        total = uvec2(shared_total_mass_lo, shared_total_mass_hi);
    }

    if (lid == 0u) {
        uint r60 = 0u;
        if (total.y == 0u && total.x == SAMPLING_Q30_ONE) {
            r60 = SAMPLING_Q30_ONE;
        } else if (total.y < (1u << 28u)) {
            uvec2 rem = uvec2(SAMPLING_Q30_ONE, 0u);
            [[dont_unroll]]
            for (int bit = 29; bit >= 0; --bit) {
                rem = uvec2(rem.x << 1u, (rem.y << 1u) | (rem.x >> 31u));
                if (uvec2_ge_u(rem, total)) {
                    rem = uvec2_sub(rem, total);
                    r60 |= (1u << uint(bit));
                }
            }
        }
        shared_recip_q60 = r60;
    }
    barrier();

    uint recip_q60 = shared_recip_q60;
    uint local_floor = 0u;
    [[dont_unroll]]
    for (uint tok_id = lid; tok_id < vocab_size; tok_id += wg_size) {
        uint weight = out_q30.data[q30_row_off + tok_id];
        uint p_q30 = 0u;
        if (weight > 0u) {
            if (total.y == 0u && total.x == SAMPLING_Q30_ONE) {
                p_q30 = weight;
            } else {
                uint q_hi, q_lo;
                umulExtended(weight, recip_q60, q_hi, q_lo);
                uint q0 = (q_lo >> 30u) | (q_hi << 2u);
                uvec2 check = verify_u64_mul_u32_lo(total, q0 + 1u);
                p_q30 = q0 + uint(uvec2_ge_u(verify_u64_shl30(weight), check));
            }
        }
        out_q30.data[q30_row_off + tok_id] = p_q30;
        local_floor += p_q30;
    }
    uint sg_floor = subgroupAdd(local_floor);
    if (subgroupElect()) shared_subgroup_max_ordered[gl_SubgroupID] = sg_floor;
    memoryBarrierBuffer();
    barrier();
    if (lid == 0u) {
        uint total_floor = 0u;
        [[dont_unroll]]
        for (uint sg_idx = 0u; sg_idx < gl_NumSubgroups; ++sg_idx) {
            total_floor += shared_subgroup_max_ordered[sg_idx];
        }
        uint rem = (SAMPLING_Q30_ONE > total_floor) ? (SAMPLING_Q30_ONE - total_floor) : 0u;
        out_q30.data[q30_row_off + q30_leader_tok] += rem;
#if SAMPLE_EMIT_MODE != 2
        shared_cdf_running_cum = 0u;
        shared_cdf_winner_token_id = q30_leader_tok;
#endif
    }
#if SAMPLE_EMIT_MODE != 2
    memoryBarrierBuffer();
#endif
    barrier();

#if SAMPLE_EMIT_MODE == 2
    return;
#else
    uint base_pos = (pc.target_seq_pos_plus_one > 0u)
        ? (pc.target_seq_pos_plus_one - 1u)
        : (spec_buf.data[SPEC_OFF_KV_LEN] + 1u);
    uint abs_pos = (SAMPLE_SPEC_EMIT_MODE == 1u) ? (base_pos + pc.draft_step) : (base_pos + tok);
    uint stream_tag = (SAMPLE_SPEC_EMIT_MODE == 1u)
        ? SAMPLING_RNG_STREAM_DRAFT_PICK
        : SAMPLING_RNG_STREAM_TOKEN_PICK;
    uint u_pick = universal_rng_uniform_q30(seed_lo, seed_hi, abs_pos, 0u, 0u, stream_tag);

    [[dont_unroll]]
    for (uint tile_base = 0u; tile_base < vocab_size; tile_base += wg_size) {
        uint tok_id = tile_base + lid;
        uint prob_v = (tok_id < vocab_size) ? out_q30.data[q30_row_off + tok_id] : 0u;
        uint sg_sum = subgroupAdd(prob_v);
        if (subgroupElect()) shared_subgroup_max_ordered[gl_SubgroupID] = sg_sum;
        barrier();
        uint prev_cum = 0u;
        if (lid == 0u) {
            prev_cum = shared_cdf_running_cum;
            uint tile_sum = 0u;
            [[dont_unroll]]
            for (uint sg_idx = 0u; sg_idx < gl_NumSubgroups; ++sg_idx) {
                tile_sum += shared_subgroup_max_ordered[sg_idx];
            }
            shared_cdf_running_cum = prev_cum + tile_sum;
        }
        barrier();
        if (shared_cdf_running_cum > u_pick) {
            shared_tile_probs[lid] = prob_v;
            barrier();
            if (lid == 0u) {
                uint run = prev_cum;
                uint chosen = q30_leader_tok;
                [[dont_unroll]]
                for (uint idx = 0u; idx < wg_size; ++idx) {
                    uint w_i = shared_tile_probs[idx];
                    if (w_i > 0u) {
                        chosen = tile_base + idx;
                        run += w_i;
                        if (run > u_pick) break;
                    }
                }
                shared_cdf_winner_token_id = chosen;
            }
            barrier();
            break;
        }
    }

    if (lid == 0u) {
        uint sampled_tok = shared_cdf_winner_token_id;
#if SAMPLE_EMIT_MODE == 1
        spec_buf.data[SPEC_OFF_DRAFT_TOKENS_BASE + 1u + pc.draft_step] = sampled_tok;
        out_tokens_or_pos.data[0] += 1u;
#else
        out_tokens_or_pos.data[pc.out_token_word_off + tok] = sampled_tok;
#endif
    }
#endif
}
