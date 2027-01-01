// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef BITLOCK_VK_FLASH_ATTN_GQA_FP32_TIER_BC_GLSL
#define BITLOCK_VK_FLASH_ATTN_GQA_FP32_TIER_BC_GLSL

// gpu_vulkan/backbone/gqa/flash_attn_gqa_fp32_tier_bc.glsl — Canonical Shared Tier B (OpSDot)
// and Tier C (Core-1.3 Offset-Binary u24 MAD) FlashAttention-2 Causal GQA Prefill Body (`FP32`).
//
// What this module computes (`Core Rules 2, 4, 14 & 16`):
//   - `BM_Q = 16 x BN_KV = 32` across `SG in {8, 16, 32, 64}` and `local_size_x in {128, 256}`
//     (`head_dim in {64, 128}`, `LDS = 11,008 B <= 16,384 B`, 0 Int64, 0 Int8 storage, 0 OpUDiv, 0 LUTs).
//   - 4-octave 28-bit 2x2 Pairwise Karatsuba (`c_top + c_ll` `s64`, `|c_top| <= 17.04M << 2^31`)
//     for both `Q@K^T` and `P@V` + unified exact `StickyAccI64` tail patches -> single FP32 RNE.
//
// Used by:
//   - gpu_vulkan/backbone/gqa/attn_flash_gqa_fp32_sdot.comp (`FLASH_ATTN_USE_SDOT = 1`)
//   - gpu_vulkan/backbone/gqa/attn_flash_gqa_fp32_core13.comp (`FLASH_ATTN_USE_SDOT = 0`)
//
// Calls:
//   - gpu_vulkan/backbone/gqa/flash_attn_gqa_common.glsl

layout(constant_id = 3) const uint SPEC_SG_SIZE       = 32u;
layout(constant_id = 4) const uint SPEC_STORAGE_FLAGS = 0u;
layout(constant_id = 5) const uint SPEC_LOCAL_SIZE_X  = 128u;
layout(local_size_x = 128, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;

#include "flash_attn_gqa_common.glsl"

layout(set = 0, binding = 0, std430) readonly  buffer QueryBuf    { uint data[]; } query_buf;
layout(set = 0, binding = 1, std430) readonly  buffer KeyCacheBuf { uint data[]; } key_cache_buf;
layout(set = 0, binding = 2, std430) readonly  buffer ValCacheBuf { uint data[]; } val_cache_buf;
layout(set = 0, binding = 3, std430) readonly  buffer SeqPosBuf   { uint data[]; } seq_pos_buf;
layout(set = 0, binding = 4, std430) writeonly buffer OutputBuf   { uint data[]; } output_buf;

const uint BM_Q        = 16u;
const uint BN_KV       = 32u;
const uint D_SLICE_U32 = 8u;
const uint Q_STR_U32   = 16u;

// Static LDS = 4096 + 4096 + 2048 + 512 + 256 = 11,008 B <= 16,384 B
shared uint lds_q[1024u];         // 4 limbs x (16 x 16 u32) = 4,096 B
shared uint lds_kv[1024u];        // 4 limbs x (32 x 8 u32)  = 4,096 B
shared uint lds_p[512u];          // S[16x32] during softmax, then 4 limbs x (16 x 8 u32) P = 2,048 B
shared uint lds_meta[128u];       // [0..63] q_meta (16x2x2), [64..127] k/v_meta (32x2) = 512 B
shared uint lds_row_soft[64u];    // 16 x 4 u32              = 256 B

void load_q_slab64_to_lds_bc(
    uint tid,
    uint d64,
    uint head_dim,
    uint q_tok_base,
    uint q_head_base,
    uint g_mask
) {
    uint total_8 = BM_Q * 2u * 8u; // 256 = 16 rows x 2 slices x 8 groups of 4 (shuffle mask <= 4 < SG_min=8)
    [[dont_unroll]] for (uint idx = tid; idx < total_8; idx += SPEC_LOCAL_SIZE_X) {
        uint sub8   = idx & 7u;
        uint sd_idx = idx >> 3u;
        uint r      = sd_idx >> 1u;
        uint ds     = sd_idx & 1u;
        uint q_tok  = q_tok_base + (r >> push_cfg.g_pack_shift);
        uint q_head = q_head_base + (r & g_mask);
        uint v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
        if (q_tok < push_cfg.n_q && q_head < push_cfg.n_q_heads) {
            uint qb = (q_tok * push_cfg.n_q_heads + q_head) * head_dim + (d64 << 6u) + (ds << 5u) + (sub8 << 2u);
            v0 = query_buf.data[qb + 0u]; v1 = query_buf.data[qb + 1u];
            v2 = query_buf.data[qb + 2u]; v3 = query_buf.data[qb + 3u];
        }
        uint eq = max(max(flash_attn_fp32_finite_normal_exp(v0), flash_attn_fp32_finite_normal_exp(v1)),
                      max(flash_attn_fp32_finite_normal_exp(v2), flash_attn_fp32_finite_normal_exp(v3)));
        eq = max(eq, subgroupShuffleXor(eq, 4u));
        eq = max(eq, subgroupShuffleXor(eq, 2u));
        eq = max(eq, subgroupShuffleXor(eq, 1u));
        uint w3 = 0u, w2 = 0u, w1 = 0u, w0 = 0u, t4 = 0u;
        [[dont_unroll]] for (uint j = 0u; j < 4u; ++j) {
            uint u = (j < 2u) ? ((j == 0u) ? v0 : v1) : ((j == 2u) ? v2 : v3);
            uint l3, l2, l1, l0, it;
            flash_attn_fp32_slice1_4oct_r128(u, eq, l3, l2, l1, l0, it);
            uint sh = j << 3u;
            w3 |= l3 << sh; w2 |= l2 << sh; w1 |= l1 << sh; w0 |= l0 << sh;
            t4 |= it << j;
        }
        uint tm = t4 << (sub8 << 2u);
        tm |= subgroupShuffleXor(tm, 4u);
        tm |= subgroupShuffleXor(tm, 2u);
        tm |= subgroupShuffleXor(tm, 1u);
        uint dst = r * Q_STR_U32 + (ds << 3u) + sub8;
        lds_q[0u   + dst] = w3; lds_q[256u + dst] = w2;
        lds_q[512u + dst] = w1; lds_q[768u + dst] = w0;
        if (sub8 == 0u) {
            lds_meta[(r * 2u + ds) * 2u + 0u] = eq;
            lds_meta[(r * 2u + ds) * 2u + 1u] = tm;
        }
    }
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint head_dim = push_cfg.head_dim;
    if (head_dim == 0u || head_dim > 128u || push_cfg.n_kv_heads == 0u) return;

    uint q_blk      = (push_cfg.q_tiles_total - 1u) - gl_WorkGroupID.x;
    uint g_pack     = 1u << push_cfg.g_pack_shift;
    uint g_mask     = g_pack - 1u;
    uint bm_tok     = BM_Q >> push_cfg.g_pack_shift;
    uint q_tok_base = q_blk * bm_tok;
    if (q_tok_base >= push_cfg.n_q) return;

    uint q_head_base  = gl_WorkGroupID.y << push_cfg.g_pack_shift;
    uint kv_head      = gl_WorkGroupID.y >> push_cfg.kv_head_shift;
    uint base_pos     = ((push_cfg.flags & 4u) != 0u) ? push_cfg.base_pos : seq_pos_buf.data[0];
    uint max_tok_wg   = min(q_tok_base + bm_tok, push_cfg.n_q) - 1u;
    uint wg_kv_len    = min(base_pos + max_tok_wg + 1u, push_cfg.kv_stride);
    uint kv_head_base = kv_head * push_cfg.kv_stride * head_dim;
    uint d_slabs64    = head_dim >> 6u;
    uint d_slices     = head_dim >> 5u;

    if (d_slabs64 == 1u) {
        load_q_slab64_to_lds_bc(tid, 0u, head_dim, q_tok_base, q_head_base, g_mask);
        barrier();
    }

    uvec3 zero_packed = flash_attn_pack_sticky_uvec3(sticky_i64_zero());
    uvec3 o0 = zero_packed, o1 = zero_packed, o2 = zero_packed, o3 = zero_packed;
    uvec3 o4 = zero_packed, o5 = zero_packed, o6 = zero_packed, o7 = zero_packed;
    uint rows_per_pass = SPEC_LOCAL_SIZE_X >> 4u;
    uint o_row_in_pass = tid >> 4u;
    uint o_lane16      = tid & 15u;

    [[dont_unroll]] for (uint r_pass = 0u; r_pass < BM_Q; r_pass += rows_per_pass) {
        uint o_row = r_pass + o_row_in_pass;
        o0 = zero_packed; o1 = zero_packed; o2 = zero_packed; o3 = zero_packed;
        o4 = zero_packed; o5 = zero_packed; o6 = zero_packed; o7 = zero_packed;
        if (tid < BM_Q) {
            lds_row_soft[tid * 4u + 0u] = floatBitsToUint(FLASH_ATTN_NEG_INF_F32);
            lds_row_soft[tid * 4u + 1u] = 0u;
            lds_row_soft[tid * 4u + 2u] = 0u;
            lds_row_soft[tid * 4u + 3u] = 0u;
        }
        barrier();

        [[dont_unroll]] for (uint kv_start = 0u; kv_start < wg_kv_len; kv_start += BN_KV) {
            uint kv_cnt = min(BN_KV, wg_kv_len - kv_start);

            // Phase 1: Q@K^T (4-octave 28-bit 2x2 Pairwise Karatsuba)
            uvec3 s0 = zero_packed, s1 = zero_packed;
            [[dont_unroll]] for (uint d64 = 0u; d64 < d_slabs64; ++d64) {
                if (d_slabs64 > 1u) {
                    load_q_slab64_to_lds_bc(tid, d64, head_dim, q_tok_base, q_head_base, g_mask);
                    barrier();
                }
                [[dont_unroll]] for (uint ds = 0u; ds < 2u; ++ds) {
                    uint d_col_base = (d64 << 6u) + (ds << 5u);
                    [[dont_unroll]] for (uint idx = tid; idx < BN_KV * 8u; idx += SPEC_LOCAL_SIZE_X) {
                        uint c    = idx >> 3u;
                        uint sub8 = idx & 7u;
                        uint v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
                        if (c < kv_cnt) {
                            uint kb = kv_head_base + (kv_start + c) * head_dim + d_col_base + (sub8 << 2u);
                            v0 = key_cache_buf.data[kb + 0u]; v1 = key_cache_buf.data[kb + 1u];
                            v2 = key_cache_buf.data[kb + 2u]; v3 = key_cache_buf.data[kb + 3u];
                        }
                        uint ek = max(max(flash_attn_fp32_finite_normal_exp(v0), flash_attn_fp32_finite_normal_exp(v1)),
                                      max(flash_attn_fp32_finite_normal_exp(v2), flash_attn_fp32_finite_normal_exp(v3)));
                        ek = max(ek, subgroupShuffleXor(ek, 4u));
                        ek = max(ek, subgroupShuffleXor(ek, 2u));
                        ek = max(ek, subgroupShuffleXor(ek, 1u));
                        uint w3 = 0u, w2 = 0u, w1 = 0u, w0 = 0u, t4 = 0u;
                        [[dont_unroll]] for (uint j = 0u; j < 4u; ++j) {
                            uint u = (j < 2u) ? ((j == 0u) ? v0 : v1) : ((j == 2u) ? v2 : v3);
                            uint l3, l2, l1, l0, it;
                            flash_attn_fp32_slice1_4oct_r128(u, ek, l3, l2, l1, l0, it);
                            uint sh = j << 3u;
                            w3 |= l3 << sh; w2 |= l2 << sh; w1 |= l1 << sh; w0 |= l0 << sh;
                            t4 |= it << j;
                        }
                        uint tm = t4 << (sub8 << 2u);
                        tm |= subgroupShuffleXor(tm, 4u);
                        tm |= subgroupShuffleXor(tm, 2u);
                        tm |= subgroupShuffleXor(tm, 1u);
                        uint dst = c * D_SLICE_U32 + sub8;
                        lds_kv[0u   + dst] = w3; lds_kv[256u + dst] = w2;
                        lds_kv[512u + dst] = w1; lds_kv[768u + dst] = w0;
                        if (sub8 == 0u) {
                            lds_meta[64u + c * 2u + 0u] = ek;
                            lds_meta[64u + c * 2u + 1u] = tm;
                        }
                    }
                    barrier();

                    uint eq_r = lds_meta[(o_row * 2u + ds) * 2u + 0u];
                    uint qt_r = lds_meta[(o_row * 2u + ds) * 2u + 1u];
                    uint q_tok = q_tok_base + (o_row >> push_cfg.g_pack_shift);
                    uint q_head = q_head_base + (o_row & g_mask);
                    bool valid_q = (q_tok < push_cfg.n_q && q_head < push_cfg.n_q_heads);

                    [[dont_unroll]] for (uint pb = 0u; pb < 4u; ++pb) {
                        uint qa_hi_b = ((pb >> 1u) == 0u) ? 0u : 512u;
                        uint qa_lo_b = qa_hi_b + 256u;
                        uint kb_hi_b = ((pb & 1u) == 0u) ? 0u : 512u;
                        uint kb_lo_b = kb_hi_b + 256u;
                        int  sh_pb   = (pb == 0u) ? 28 : ((pb == 3u) ? 0 : 14);

                        [[dont_unroll]] for (uint j = 0u; j < 2u; ++j) {
                            uint c = o_lane16 + (j << 4u);
                            int acc_hh = 0, acc_ll = 0, acc_ss = 0;
                            [[dont_unroll]] for (uint cw = 0u; cw < 8u; ++cw) {
                                uint q_off = o_row * Q_STR_U32 + (ds << 3u) + cw;
                                uint k_off = c * D_SLICE_U32 + cw;
                                uint qh = lds_q[qa_hi_b + q_off];
                                uint ql = lds_q[qa_lo_b + q_off];
                                uint kh = lds_kv[kb_hi_b + k_off];
                                uint kl = lds_kv[kb_lo_b + k_off];
                                acc_hh += flash_attn_sdot4_tier_bc(qh, kh);
                                acc_ll += flash_attn_sdot4_tier_bc(ql, kl);
                                acc_ss += flash_attn_sdot4_tier_bc(
                                    flash_attn_swar_add_s8x4(qh, ql),
                                    flash_attn_swar_add_s8x4(kh, kl)
                                );
                            }
                            int c_top = (acc_hh * 128) + (acc_ss - acc_hh - acc_ll);
                            StickyAccI64 cur = flash_attn_unpack_sticky_uvec3((j == 0u) ? s0 : s1);
                            uint tmask = (pb == 3u && valid_q && c < kv_cnt) ? (qt_r | lds_meta[64u + c * 2u + 1u]) : 0u;
                            uint qb = (q_tok * push_cfg.n_q_heads + q_head) * head_dim + d_col_base;
                            uint kb = kv_head_base + (kv_start + c) * head_dim + d_col_base;
                            bool do_dot = (c_top != 0 || acc_ll != 0);
                            [[dont_unroll]] while (do_dot || tmask != 0u) {
                                StickyAccI64 term;
                                if (do_dot) {
                                    do_dot = false;
                                    int e2 = int(eq_r) + int(lds_meta[64u + c * 2u]) - 306 + sh_pb;
                                    term = sticky_i64_from_s64(flash_attn_s64_combine_top7_ll(c_top, acc_ll), e2);
                                } else {
                                    uint b = uint(findLSB(tmask));
                                    tmask &= tmask - 1u;
                                    term = flash_attn_fp32_exact_prod_sticky64(query_buf.data[qb + b], key_cache_buf.data[kb + b]);
                                }
                                cur = sticky_merge_i64(cur, term);
                            }
                            uvec3 psv = flash_attn_pack_sticky_uvec3(cur);
                            if (j == 0u) s0 = psv; else s1 = psv;
                        }
                    }
                    barrier();
                }
            }

            // Write exact FP32 scaled scores -> lds_kv[0..511] (disjoint from packed P in lds_p[0..511]!)
            [[dont_unroll]] for (uint j = 0u; j < 2u; ++j) {
                uint c = o_lane16 + (j << 4u);
                uint q_tok = q_tok_base + (o_row >> push_cfg.g_pack_shift);
                uint kv_pos = kv_start + c;
                float sc = FLASH_ATTN_NEG_INF_F32;
                if (c < kv_cnt && q_tok < push_cfg.n_q && kv_pos <= base_pos + q_tok) {
                    float raw_dot = uintBitsToFloat(sticky_i64_to_fp32_rne(
                        flash_attn_unpack_sticky_uvec3((j == 0u) ? s0 : s1)
                    ));
                    sc = flash_attn_apply_score_scale_and_softcap(raw_dot);
                }
                lds_kv[o_row_in_pass * 32u + c] = floatBitsToUint(sc);
            }
            barrier();

            // Phase 2: Subgroup-agnostic Online Softmax (precise / OpNoContraction) + P_int28 pack
            // Reads scores from lds_kv[0..511] and writes packed P to disjoint lds_p[0..511].
            if (tid < rows_per_pass) {
                uint lr = tid;
                uint gr = r_pass + lr;
                float m_old = uintBitsToFloat(lds_row_soft[gr * 4u + 0u]);
                float l_old = uintBitsToFloat(lds_row_soft[gr * 4u + 1u]);
                float m_tile = FLASH_ATTN_NEG_INF_F32;
                [[dont_unroll]] for (uint c = 0u; c < BN_KV; ++c) {
                    m_tile = max(m_tile, uintBitsToFloat(lds_kv[lr * 32u + c]));
                }
                float m_new = max(m_old, m_tile);
                float alpha = (kv_start > 0u && m_old > FLASH_ATTN_NEG_INF_F32)
                    ? exp(flash_attn_f32_sub_precise(m_old, m_new))
                    : 0.0;
                uint ep = 0u;
                [[dont_unroll]] for (uint c = 0u; c < BN_KV; ++c) {
                    float s = uintBitsToFloat(lds_kv[lr * 32u + c]);
                    uint pb = floatBitsToUint(
                        (s > FLASH_ATTN_NEG_INF_F32) ? exp(flash_attn_f32_sub_precise(s, m_new)) : 0.0
                    );
                    lds_kv[lr * 32u + c] = pb;
                    uint pe = (pb >> 23u) & 0xFFu;
                    if (pe > 0u && pe < 255u) ep = max(ep, pe);
                }
                uint sum_lo = 0u, sum_hi = 0u;
                [[dont_unroll]] for (uint cw = 0u; cw < 8u; ++cw) {
                    uint p0_w = 0u, p1_w = 0u, p2_w = 0u, p3_w = 0u;
                    [[dont_unroll]] for (uint k = 0u; k < 4u; ++k) {
                        uint pb = lds_kv[lr * 32u + (cw << 2u) + k];
                        uint lh0_u8, ll0_u8, lh1_u8, ll1_u8;
                        uint p28 = flash_attn_quantize_p28_and_split(pb, ep, lh0_u8, ll0_u8, lh1_u8, ll1_u8);
                        uint c_add;
                        sum_lo = uaddCarry(sum_lo, p28, c_add);
                        sum_hi += c_add;
                        uint sh8 = k << 3u;
                        p0_w |= lh0_u8 << sh8;
                        p1_w |= ll0_u8 << sh8;
                        p2_w |= lh1_u8 << sh8;
                        p3_w |= ll1_u8 << sh8;
                    }
                    lds_p[0u   + lr * 8u + cw] = p0_w;
                    lds_p[128u + lr * 8u + cw] = p1_w;
                    lds_p[256u + lr * 8u + cw] = p2_w;
                    lds_p[384u + lr * 8u + cw] = p3_w;
                }
                StickyAccI64 l_tile_acc = sticky_i64_from_s64(uvec2(sum_lo, sum_hi), int(ep) - 153);
                float l_tile = uintBitsToFloat(sticky_i64_to_fp32_rne(l_tile_acc));
                float l_scaled = flash_attn_f32_mul_precise(l_old, alpha);
                float l_new = (kv_start == 0u) ? l_tile : flash_attn_f32_add_precise(l_scaled, l_tile);
                lds_row_soft[gr * 4u + 0u] = floatBitsToUint(m_new);
                lds_row_soft[gr * 4u + 1u] = floatBitsToUint(l_new);
                lds_row_soft[gr * 4u + 2u] = floatBitsToUint(alpha);
                lds_row_soft[gr * 4u + 3u] = ep;
            }
            barrier();

            uint n_o_regs = head_dim >> 4u;
            if (kv_start > 0u) {
                uint alpha_b = lds_row_soft[o_row * 4u + 2u];
                [[dont_unroll]] for (uint i = 0u; i < n_o_regs; ++i) {
                    StickyAccI64 oa = flash_attn_scale_sticky_by_f32_bits(
                        flash_attn_unpack_sticky_uvec3(flash_attn_read_o_reg(i, o0, o1, o2, o3, o4, o5, o6, o7)),
                        alpha_b
                    );
                    flash_attn_write_o_reg(i, flash_attn_pack_sticky_uvec3(oa), o0, o1, o2, o3, o4, o5, o6, o7);
                }
            }

            // Phase 3: P@V (`BN_KV=32` x `D<=128`) 2x2 Pairwise Karatsuba + exact `v_tail` patch
            uint ep_r = lds_row_soft[o_row * 4u + 3u];
            [[dont_unroll]] for (uint dh = 0u; dh < d_slices; ++dh) {
                [[dont_unroll]] for (uint idx = tid; idx < 32u * 8u; idx += SPEC_LOCAL_SIZE_X) {
                    uint d_loc = idx >> 3u;
                    uint sub8  = idx & 7u;
                    uint d_abs = (dh << 5u) + d_loc;
                    uint c0 = sub8 << 2u;
                    uint v0 = (c0 + 0u < kv_cnt) ? val_cache_buf.data[kv_head_base + (kv_start + c0 + 0u) * head_dim + d_abs] : 0u;
                    uint v1 = (c0 + 1u < kv_cnt) ? val_cache_buf.data[kv_head_base + (kv_start + c0 + 1u) * head_dim + d_abs] : 0u;
                    uint v2 = (c0 + 2u < kv_cnt) ? val_cache_buf.data[kv_head_base + (kv_start + c0 + 2u) * head_dim + d_abs] : 0u;
                    uint v3 = (c0 + 3u < kv_cnt) ? val_cache_buf.data[kv_head_base + (kv_start + c0 + 3u) * head_dim + d_abs] : 0u;
                    uint ev = max(max(flash_attn_fp32_finite_normal_exp(v0), flash_attn_fp32_finite_normal_exp(v1)),
                                  max(flash_attn_fp32_finite_normal_exp(v2), flash_attn_fp32_finite_normal_exp(v3)));
                    ev = max(ev, subgroupShuffleXor(ev, 4u));
                    ev = max(ev, subgroupShuffleXor(ev, 2u));
                    ev = max(ev, subgroupShuffleXor(ev, 1u));
                    uint w3 = 0u, w2 = 0u, w1 = 0u, w0 = 0u, t4 = 0u;
                    [[dont_unroll]] for (uint j = 0u; j < 4u; ++j) {
                        uint u = (j < 2u) ? ((j == 0u) ? v0 : v1) : ((j == 2u) ? v2 : v3);
                        uint l3, l2, l1, l0, it;
                        flash_attn_fp32_slice1_4oct_r128(u, ev, l3, l2, l1, l0, it);
                        uint sh = j << 3u;
                        w3 |= l3 << sh; w2 |= l2 << sh; w1 |= l1 << sh; w0 |= l0 << sh;
                        t4 |= it << j;
                    }
                    uint tm = t4 << c0;
                    tm |= subgroupShuffleXor(tm, 4u);
                    tm |= subgroupShuffleXor(tm, 2u);
                    tm |= subgroupShuffleXor(tm, 1u);
                    uint dst = d_loc * D_SLICE_U32 + sub8;
                    lds_kv[0u   + dst] = w3; lds_kv[256u + dst] = w2;
                    lds_kv[512u + dst] = w1; lds_kv[768u + dst] = w0;
                    if (sub8 == 0u) {
                        lds_meta[64u + d_loc * 2u + 0u] = ev;
                        lds_meta[64u + d_loc * 2u + 1u] = tm;
                    }
                }
                barrier();

                [[dont_unroll]] for (uint pb = 0u; pb < 4u; ++pb) {
                    uint pa_hi_b = ((pb >> 1u) == 0u) ? 0u : 256u;
                    uint pa_lo_b = pa_hi_b + 128u;
                    uint vb_hi_b = ((pb & 1u) == 0u) ? 0u : 512u;
                    uint vb_lo_b = vb_hi_b + 256u;
                    int  sh_pb   = (pb == 0u) ? 28 : ((pb == 3u) ? 0 : 14);

                    [[dont_unroll]] for (uint sub = 0u; sub < 2u; ++sub) {
                        uint d_loc = (sub << 4u) + o_lane16;
                        uint reg_idx = (dh << 1u) + sub;
                        int acc_hh = 0, acc_ll = 0, acc_ss = 0;
                        [[dont_unroll]] for (uint cw = 0u; cw < 8u; ++cw) {
                            uint p_off = o_row_in_pass * 8u + cw;
                            uint v_off = d_loc * D_SLICE_U32 + cw;
                            uint ph = lds_p[pa_hi_b + p_off];
                            uint pl = lds_p[pa_lo_b + p_off];
                            uint vh = lds_kv[vb_hi_b + v_off];
                            uint vl = lds_kv[vb_lo_b + v_off];
                            acc_hh += flash_attn_sdot4_tier_bc(ph, vh);
                            acc_ll += flash_attn_sdot4_tier_bc(pl, vl);
                            acc_ss += flash_attn_sdot4_tier_bc(
                                flash_attn_swar_add_s8x4(ph, pl),
                                flash_attn_swar_add_s8x4(vh, vl)
                            );
                        }
                        int c_top = (acc_hh * 128) + (acc_ss - acc_hh - acc_ll);
                        uint tmask = (pb == 3u) ? lds_meta[64u + d_loc * 2u + 1u] : 0u;
                        bool do_dot = (c_top != 0 || acc_ll != 0);
                        if (do_dot || tmask != 0u) {
                            StickyAccI64 oa = flash_attn_unpack_sticky_uvec3(
                                flash_attn_read_o_reg(reg_idx, o0, o1, o2, o3, o4, o5, o6, o7)
                            );
                            uint d_abs = (dh << 5u) + d_loc;
                            [[dont_unroll]] while (do_dot || tmask != 0u) {
                                StickyAccI64 term = sticky_i64_zero();
                                if (do_dot) {
                                    do_dot = false;
                                    int e2 = int(ep_r) + int(lds_meta[64u + d_loc * 2u]) - 306 + sh_pb;
                                    term = sticky_i64_from_s64(flash_attn_s64_combine_top7_ll(c_top, acc_ll), e2);
                                } else {
                                    uint b = uint(findLSB(tmask));
                                    tmask &= tmask - 1u;
                                    uint w_idx = o_row_in_pass * 8u + (b >> 2u);
                                    uint sh8 = (b & 3u) << 3u;
                                    int lh0 = bitfieldExtract(int(lds_p[0u   + w_idx]), int(sh8), 8);
                                    int ll0 = bitfieldExtract(int(lds_p[128u + w_idx]), int(sh8), 8);
                                    int lh1 = bitfieldExtract(int(lds_p[256u + w_idx]), int(sh8), 8);
                                    int ll1 = bitfieldExtract(int(lds_p[384u + w_idx]), int(sh8), 8);
                                    int p28 = ((lh0 * 128 + ll0) << 14) + (lh1 * 128 + ll1);
                                    if (p28 != 0 && b < kv_cnt) {
                                        uint v_bits = val_cache_buf.data[kv_head_base + (kv_start + b) * head_dim + d_abs];
                                        term = flash_attn_p28_times_sticky_val(p28, ep_r, sticky_i64_from_fp32_bits(v_bits));
                                    }
                                }
                                oa = sticky_merge_i64(oa, term);
                            }
                            flash_attn_write_o_reg(reg_idx, flash_attn_pack_sticky_uvec3(oa), o0, o1, o2, o3, o4, o5, o6, o7);
                        }
                    }
                }
                barrier();
            }
        }

        // Epilogue for rows in this row pass
        uint q_tok  = q_tok_base + (o_row >> push_cfg.g_pack_shift);
        uint q_head = q_head_base + (o_row & g_mask);
        if (q_tok < push_cfg.n_q && q_head < push_cfg.n_q_heads) {
            float l_final = uintBitsToFloat(lds_row_soft[o_row * 4u + 1u]);
            precise float inv_l = (l_final > 0.0) ? (1.0 / l_final) : 0.0;
            uint inv_l_b  = floatBitsToUint(inv_l);
            uint out_base = (q_tok * push_cfg.n_q_heads + q_head) * head_dim;
            uint n_o_regs = head_dim >> 4u;
            [[dont_unroll]] for (uint i = 0u; i < n_o_regs; ++i) {
                uint d_abs = (i << 4u) + o_lane16;
                StickyAccI64 oa = flash_attn_scale_sticky_by_f32_bits(
                    flash_attn_unpack_sticky_uvec3(flash_attn_read_o_reg(i, o0, o1, o2, o3, o4, o5, o6, o7)),
                    inv_l_b
                );
                output_buf.data[out_base + d_abs] = sticky_i64_to_fp32_rne(oa);
            }
        }
        barrier();
    }
}

#endif // BITLOCK_VK_FLASH_ATTN_GQA_FP32_TIER_BC_GLSL
