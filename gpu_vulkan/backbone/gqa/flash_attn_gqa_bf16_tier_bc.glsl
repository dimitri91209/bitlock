// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef BITLOCK_VK_FLASH_ATTN_GQA_BF16_TIER_BC_GLSL
#define BITLOCK_VK_FLASH_ATTN_GQA_BF16_TIER_BC_GLSL

// gpu_vulkan/backbone/gqa/flash_attn_gqa_bf16_tier_bc.glsl — Canonical Shared Tier B (OpSDot)
// and Tier C (Core-1.3 Offset-Binary u24 MAD) FlashAttention-2 Causal GQA Prefill Body (`BF16`).
//
// What this module computes (`Core Rules 2, 4, 14 & 16`):
//   - `BM_Q = 16 x BN_KV = 32` across `SG in {8, 16, 32, 64}` and `local_size_x in {128, 256}`
//     (`LDS = 10,240 B <= 16,384 B`, 0 Int64, 0 Int8 storage, 0 OpUDiv, 0 Fma, 0 LUTs).
//   - `Q@K^T`: 6-octave centered radix-128 3-op Karatsuba + unified exact `q_tail | k_tail` patch.
//   - `P@V`: Online softmax (`precise` / `OpNoContraction`) -> `P_int28` Dual-Karatsuba +
//     unified exact `v_tail` patch -> single final `sticky_i64_to_bf16_rne`.
//
// Used by:
//   - gpu_vulkan/backbone/gqa/attn_flash_gqa_bf16_sdot.comp (`FLASH_ATTN_USE_SDOT = 1`)
//   - gpu_vulkan/backbone/gqa/attn_flash_gqa_bf16_core13.comp (`FLASH_ATTN_USE_SDOT = 0`)
//
// Calls:
//   - gpu_vulkan/next_gen/bf16/include/bf16_dual_bfp16_exact.glsl
//   - gpu_vulkan/backbone/gqa/flash_attn_gqa_common.glsl

layout(constant_id = 3) const uint SPEC_SG_SIZE       = 32u;
layout(constant_id = 4) const uint SPEC_STORAGE_FLAGS = 0u;
layout(constant_id = 5) const uint SPEC_LOCAL_SIZE_X  = 128u;
layout(local_size_x = 128, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;

#include "bf16_dual_bfp16_exact.glsl"
#include "flash_attn_gqa_common.glsl"

layout(set = 0, binding = 0, std430) readonly  buffer QueryBuf    { uint data[]; } query_buf;
layout(set = 0, binding = 1, std430) readonly  buffer KeyCacheBuf { uint data[]; } key_cache_buf;
layout(set = 0, binding = 2, std430) readonly  buffer ValCacheBuf { uint data[]; } val_cache_buf;
layout(set = 0, binding = 3, std430) readonly  buffer SeqPosBuf   { uint data[]; } seq_pos_buf;
layout(set = 0, binding = 4, std430) writeonly buffer OutputBuf   { uint data[]; } output_buf;

const uint BM_Q         = 16u;
const uint BN_KV        = 32u;
const uint D_SLICE_U32  = 8u;
const uint Q_STRIDE_U32 = 32u;

// Static LDS = 2048 + 2048 + 512 + 5120 + 256 + 256 = 10,240 B <= 16,384 B
shared uint lds_q_hi[BM_Q * Q_STRIDE_U32];  // 2,048 B
shared uint lds_q_lo[BM_Q * Q_STRIDE_U32];  // 2,048 B
shared uint lds_q_meta[BM_Q * 8u];          //   512 B
shared uint lds_work[1280u];                // 5,120 B: [0..255] K/V_hi, [256..511] K/V_lo, [512..1023] S/P
shared uint lds_k_meta[BN_KV * 2u];         //   256 B
shared uint lds_row_soft[BM_Q * 4u];        //   256 B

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

    uint q_head_base       = gl_WorkGroupID.y << push_cfg.g_pack_shift;
    uint kv_head           = gl_WorkGroupID.y >> push_cfg.kv_head_shift;
    uint base_pos          = ((push_cfg.flags & 4u) != 0u) ? push_cfg.base_pos : seq_pos_buf.data[0];
    uint max_tok_in_wg     = min(q_tok_base + bm_tok, push_cfg.n_q) - 1u;
    uint wg_kv_len         = min(base_pos + max_tok_in_wg + 1u, push_cfg.kv_stride);
    uint d_pairs           = head_dim >> 1u;
    uint d_slices          = head_dim >> 5u;
    uint d_slices_shift    = (d_slices > 2u) ? 2u : 1u;
    uint d_slices_mask     = d_slices - 1u;
    uint kv_head_pair_base = kv_head * push_cfg.kv_stride * d_pairs;

    // 1. Pre-slice Q [16, D] once into permanent lds_q_hi / lds_q_lo
    [[dont_unroll]] for (uint idx = tid; idx < BM_Q * d_slices; idx += SPEC_LOCAL_SIZE_X) {
        uint r      = idx >> d_slices_shift;
        uint ds     = idx & d_slices_mask;
        uint q_tok  = q_tok_base + (r >> push_cfg.g_pack_shift);
        uint q_head = q_head_base + (r & g_mask);
        uint eq = 0u, q_tail = 0u;
        if (q_tok < push_cfg.n_q && q_head < push_cfg.n_q_heads) {
            uint qb = (q_tok * push_cfg.n_q_heads + q_head) * d_pairs + (ds << 4u);
            [[dont_unroll]] for (uint p = 0u; p < 16u; ++p) {
                eq = max(eq, bf16_pair_max_exp(query_buf.data[qb + p]));
            }
            [[dont_unroll]] for (uint cw = 0u; cw < 8u; ++cw) {
                uint p0 = query_buf.data[qb + (cw << 1u)];
                uint p1 = query_buf.data[qb + (cw << 1u) + 1u];
                uint qh, ql, qt4;
                bf16_slice4_centered_radix128(p0, p1, eq, qh, ql, qt4);
                q_tail |= (qt4 << (cw << 2u));
                lds_q_hi[r * Q_STRIDE_U32 + (ds << 3u) + cw] = qh;
                lds_q_lo[r * Q_STRIDE_U32 + (ds << 3u) + cw] = ql;
            }
        } else {
            [[dont_unroll]] for (uint cw = 0u; cw < 8u; ++cw) {
                lds_q_hi[r * Q_STRIDE_U32 + (ds << 3u) + cw] = 0u;
                lds_q_lo[r * Q_STRIDE_U32 + (ds << 3u) + cw] = 0u;
            }
        }
        lds_q_meta[r * 8u + ds * 2u + 0u] = eq;
        lds_q_meta[r * 8u + ds * 2u + 1u] = q_tail;
    }
    barrier();

    uvec3 zero_packed = flash_attn_pack_sticky_uvec3(sticky_i64_zero());
    uvec3 o0 = zero_packed, o1 = zero_packed, o2 = zero_packed, o3 = zero_packed;
    uvec3 o4 = zero_packed, o5 = zero_packed, o6 = zero_packed, o7 = zero_packed;
    uint rows_per_pass = SPEC_LOCAL_SIZE_X >> 4u; // 8 @ lx=128, 16 @ lx=256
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

            // Phase 1: Q@K^T (rows_per_pass x 32 scores -> 2 keys per thread)
            uvec3 s0 = zero_packed, s1 = zero_packed;
            [[dont_unroll]] for (uint ds = 0u; ds < d_slices; ++ds) {
                [[dont_unroll]] for (uint c = tid; c < BN_KV; c += SPEC_LOCAL_SIZE_X) {
                    uint ek = 0u, k_tail = 0u;
                    if (c < kv_cnt) {
                        uint kb = kv_head_pair_base + (kv_start + c) * d_pairs + (ds << 4u);
                        [[dont_unroll]] for (uint p = 0u; p < 16u; ++p) {
                            ek = max(ek, bf16_pair_max_exp(key_cache_buf.data[kb + p]));
                        }
                        [[dont_unroll]] for (uint cw = 0u; cw < 8u; ++cw) {
                            uint p0 = key_cache_buf.data[kb + (cw << 1u)];
                            uint p1 = key_cache_buf.data[kb + (cw << 1u) + 1u];
                            uint kh, kl, kt4;
                            bf16_slice4_centered_radix128(p0, p1, ek, kh, kl, kt4);
                            k_tail |= (kt4 << (cw << 2u));
                            lds_work[c * D_SLICE_U32 + cw]        = kh;
                            lds_work[256u + c * D_SLICE_U32 + cw] = kl;
                        }
                    } else {
                        [[dont_unroll]] for (uint cw = 0u; cw < 8u; ++cw) {
                            lds_work[c * D_SLICE_U32 + cw]        = 0u;
                            lds_work[256u + c * D_SLICE_U32 + cw] = 0u;
                        }
                    }
                    lds_k_meta[c * 2u + 0u] = ek;
                    lds_k_meta[c * 2u + 1u] = k_tail;
                }
                barrier();

                uint eq_r = lds_q_meta[o_row * 8u + ds * 2u];
                uint qt_r = lds_q_meta[o_row * 8u + ds * 2u + 1u];
                uint q_tok = q_tok_base + (o_row >> push_cfg.g_pack_shift);
                uint q_head = q_head_base + (o_row & g_mask);
                bool valid_q = (q_tok < push_cfg.n_q && q_head < push_cfg.n_q_heads);
                [[dont_unroll]] for (uint j = 0u; j < 2u; ++j) {
                    uint c = o_lane16 + (j << 4u);
                    int acc_hh = 0, acc_ll = 0, acc_ss = 0;
                    [[dont_unroll]] for (uint cw = 0u; cw < 8u; ++cw) {
                        uint qh = lds_q_hi[o_row * Q_STRIDE_U32 + (ds << 3u) + cw];
                        uint ql = lds_q_lo[o_row * Q_STRIDE_U32 + (ds << 3u) + cw];
                        uint kh = lds_work[c * D_SLICE_U32 + cw];
                        uint kl = lds_work[256u + c * D_SLICE_U32 + cw];
                        acc_hh += flash_attn_sdot4_tier_bc(qh, kh);
                        acc_ll += flash_attn_sdot4_tier_bc(ql, kl);
                        acc_ss += flash_attn_sdot4_tier_bc(
                            flash_attn_swar_add_s8x4(qh, ql),
                            flash_attn_swar_add_s8x4(kh, kl)
                        );
                    }
                    int folded = (acc_hh << 14) + ((acc_ss - acc_hh - acc_ll) << 7) + acc_ll;
                    StickyAccI64 cur = flash_attn_unpack_sticky_uvec3((j == 0u) ? s0 : s1);
                    uint tmask = (valid_q && c < kv_cnt) ? (qt_r | lds_k_meta[c * 2u + 1u]) : 0u;
                    uint qb = (q_tok * push_cfg.n_q_heads + q_head) * d_pairs + (ds << 4u);
                    uint kb = kv_head_pair_base + (kv_start + c) * d_pairs + (ds << 4u);
                    bool do_dot = (folded != 0);
                    [[dont_unroll]] while (do_dot || tmask != 0u) {
                        StickyAccI64 term;
                        if (do_dot) {
                            do_dot = false;
                            int e2 = int(eq_r) + int(lds_k_meta[c * 2u]) - 278;
                            term = sticky_i64_from_s64(s64_from_i32(folded), e2);
                        } else {
                            uint b = uint(findLSB(tmask));
                            tmask &= tmask - 1u;
                            uint hsh = (b & 1u) << 4u;
                            uint q16 = (query_buf.data[qb + (b >> 1u)] >> hsh) & 0xFFFFu;
                            uint k16 = (key_cache_buf.data[kb + (b >> 1u)] >> hsh) & 0xFFFFu;
                            term = bf16_exact_prod_sticky64(q16, k16);
                        }
                        cur = sticky_merge_i64(cur, term);
                    }
                    uvec3 psv = flash_attn_pack_sticky_uvec3(cur);
                    if (j == 0u) s0 = psv; else s1 = psv;
                }
                barrier();
            }

            // Write FP32 scores -> lds_work[0..511] (disjoint from packed P in lds_work[512..1023]!)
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
                lds_work[o_row_in_pass * 32u + c] = floatBitsToUint(sc);
            }
            barrier();

            // Phase 2: Subgroup-agnostic Online Softmax (precise / OpNoContraction) + P_int28 pack
            // Reads scores from lds_work[0..511] and writes packed P to disjoint lds_work[512..1023].
            if (tid < rows_per_pass) {
                uint lr = tid;
                uint gr = r_pass + lr;
                float m_old = uintBitsToFloat(lds_row_soft[gr * 4u + 0u]);
                float l_old = uintBitsToFloat(lds_row_soft[gr * 4u + 1u]);
                float m_tile = FLASH_ATTN_NEG_INF_F32;
                [[dont_unroll]] for (uint c = 0u; c < BN_KV; ++c) {
                    m_tile = max(m_tile, uintBitsToFloat(lds_work[lr * 32u + c]));
                }
                float m_new = max(m_old, m_tile);
                float alpha = (kv_start > 0u && m_old > FLASH_ATTN_NEG_INF_F32)
                    ? exp(flash_attn_f32_sub_precise(m_old, m_new))
                    : 0.0;
                uint ep = 0u;
                [[dont_unroll]] for (uint c = 0u; c < BN_KV; ++c) {
                    float s = uintBitsToFloat(lds_work[lr * 32u + c]);
                    uint pb = floatBitsToUint(
                        (s > FLASH_ATTN_NEG_INF_F32) ? exp(flash_attn_f32_sub_precise(s, m_new)) : 0.0
                    );
                    lds_work[lr * 32u + c] = pb;
                    uint pe = (pb >> 23u) & 0xFFu;
                    if (pe > 0u && pe < 255u) ep = max(ep, pe);
                }
                uint sum_lo = 0u, sum_hi = 0u;
                [[dont_unroll]] for (uint cw = 0u; cw < 8u; ++cw) {
                    uint p0_w = 0u, p1_w = 0u, p2_w = 0u, p3_w = 0u;
                    [[dont_unroll]] for (uint k = 0u; k < 4u; ++k) {
                        uint pb = lds_work[lr * 32u + (cw << 2u) + k];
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
                    lds_work[512u + lr * 8u + cw] = p0_w;
                    lds_work[640u + lr * 8u + cw] = p1_w;
                    lds_work[768u + lr * 8u + cw] = p2_w;
                    lds_work[896u + lr * 8u + cw] = p3_w;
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
                    StickyAccI64 oa = flash_attn_unpack_sticky_uvec3(
                        flash_attn_read_o_reg(i, o0, o1, o2, o3, o4, o5, o6, o7)
                    );
                    oa = flash_attn_scale_sticky_by_f32_bits(oa, alpha_b);
                    flash_attn_write_o_reg(i, flash_attn_pack_sticky_uvec3(oa), o0, o1, o2, o3, o4, o5, o6, o7);
                }
            }

            // Phase 3: P@V (`BN_KV=32` x `D<=128`) Dual-Karatsuba + unified exact `v_tail` patch
            uint ep_r = lds_row_soft[o_row * 4u + 3u];
            [[dont_unroll]] for (uint ds = 0u; ds < d_slices; ++ds) {
                [[dont_unroll]] for (uint d_loc = tid; d_loc < 32u; d_loc += SPEC_LOCAL_SIZE_X) {
                    uint d_abs = (ds << 5u) + d_loc;
                    uint d_pair = d_abs >> 1u;
                    uint d_hsh = (d_abs & 1u) << 4u;
                    uint ev = 0u, v_tail = 0u;
                    [[dont_unroll]] for (uint c = 0u; c < kv_cnt; ++c) {
                        uint v16 = (val_cache_buf.data[kv_head_pair_base + (kv_start + c) * d_pairs + d_pair] >> d_hsh) & 0xFFFFu;
                        ev = max(ev, bf16_finite_normal_exp(v16));
                    }
                    [[dont_unroll]] for (uint cw = 0u; cw < 8u; ++cw) {
                        uint c0 = cw << 2u;
                        uint v0 = (c0 + 0u < kv_cnt) ? ((val_cache_buf.data[kv_head_pair_base + (kv_start + c0 + 0u) * d_pairs + d_pair] >> d_hsh) & 0xFFFFu) : 0u;
                        uint v1 = (c0 + 1u < kv_cnt) ? ((val_cache_buf.data[kv_head_pair_base + (kv_start + c0 + 1u) * d_pairs + d_pair] >> d_hsh) & 0xFFFFu) : 0u;
                        uint v2 = (c0 + 2u < kv_cnt) ? ((val_cache_buf.data[kv_head_pair_base + (kv_start + c0 + 2u) * d_pairs + d_pair] >> d_hsh) & 0xFFFFu) : 0u;
                        uint v3 = (c0 + 3u < kv_cnt) ? ((val_cache_buf.data[kv_head_pair_base + (kv_start + c0 + 3u) * d_pairs + d_pair] >> d_hsh) & 0xFFFFu) : 0u;
                        uint vh, vl, vt4;
                        bf16_slice4_centered_radix128(v0 | (v1 << 16u), v2 | (v3 << 16u), ev, vh, vl, vt4);
                        v_tail |= (vt4 << c0);
                        lds_work[d_loc * D_SLICE_U32 + cw]        = vh;
                        lds_work[256u + d_loc * D_SLICE_U32 + cw] = vl;
                    }
                    lds_k_meta[d_loc * 2u + 0u] = ev;
                    lds_k_meta[d_loc * 2u + 1u] = v_tail;
                }
                barrier();

                [[dont_unroll]] for (uint sub = 0u; sub < 2u; ++sub) {
                    uint d_loc = (sub << 4u) + o_lane16;
                    uint reg_idx = (ds << 1u) + sub;
                    int t_hh = 0, t_ll = 0, t_ss = 0;
                    int b_hh = 0, b_ll = 0, b_ss = 0;
                    [[dont_unroll]] for (uint cw = 0u; cw < 8u; ++cw) {
                        uint vh = lds_work[d_loc * D_SLICE_U32 + cw];
                        uint vl = lds_work[256u + d_loc * D_SLICE_U32 + cw];
                        uint vs = flash_attn_swar_add_s8x4(vh, vl);
                        uint p0 = lds_work[512u + o_row_in_pass * 8u + cw];
                        uint p1 = lds_work[640u + o_row_in_pass * 8u + cw];
                        uint p2 = lds_work[768u + o_row_in_pass * 8u + cw];
                        uint p3 = lds_work[896u + o_row_in_pass * 8u + cw];
                        t_hh += flash_attn_sdot4_tier_bc(p0, vh);
                        t_ll += flash_attn_sdot4_tier_bc(p1, vl);
                        t_ss += flash_attn_sdot4_tier_bc(flash_attn_swar_add_s8x4(p0, p1), vs);
                        b_hh += flash_attn_sdot4_tier_bc(p2, vh);
                        b_ll += flash_attn_sdot4_tier_bc(p3, vl);
                        b_ss += flash_attn_sdot4_tier_bc(flash_attn_swar_add_s8x4(p2, p3), vs);
                    }
                    int f_top = (t_hh << 14) + ((t_ss - t_hh - t_ll) << 7) + t_ll;
                    int f_bot = (b_hh << 14) + ((b_ss - b_hh - b_ll) << 7) + b_ll;
                    uint tmask = lds_k_meta[d_loc * 2u + 1u];
                    if (f_top != 0 || f_bot != 0 || tmask != 0u) {
                        StickyAccI64 oa = flash_attn_unpack_sticky_uvec3(
                            flash_attn_read_o_reg(reg_idx, o0, o1, o2, o3, o4, o5, o6, o7)
                        );
                        int base_e = int(ep_r) + int(lds_k_meta[d_loc * 2u]) - 292;
                        uint d_abs = (ds << 5u) + d_loc;
                        uint d_pair = d_abs >> 1u;
                        uint d_hsh = (d_abs & 1u) << 4u;
                        uint step_mask = (uint(f_top != 0) << 0u) | (uint(f_bot != 0) << 1u);
                        [[dont_unroll]] while (step_mask != 0u || tmask != 0u) {
                            StickyAccI64 term = sticky_i64_zero();
                            if ((step_mask & 1u) != 0u) {
                                step_mask &= ~1u;
                                term = sticky_i64_from_s64(s64_from_i32(f_top), base_e + 14);
                            } else if ((step_mask & 2u) != 0u) {
                                step_mask &= ~2u;
                                term = sticky_i64_from_s64(s64_from_i32(f_bot), base_e);
                            } else {
                                uint b = uint(findLSB(tmask));
                                tmask &= tmask - 1u;
                                uint w_idx = o_row_in_pass * 8u + (b >> 2u);
                                uint sh8 = (b & 3u) << 3u;
                                int lh0 = bitfieldExtract(int(lds_work[512u + w_idx]), int(sh8), 8);
                                int ll0 = bitfieldExtract(int(lds_work[640u + w_idx]), int(sh8), 8);
                                int lh1 = bitfieldExtract(int(lds_work[768u + w_idx]), int(sh8), 8);
                                int ll1 = bitfieldExtract(int(lds_work[896u + w_idx]), int(sh8), 8);
                                int p28 = ((lh0 * 128 + ll0) << 14) + (lh1 * 128 + ll1);
                                if (p28 != 0 && b < kv_cnt) {
                                    uint v16 = (val_cache_buf.data[kv_head_pair_base + (kv_start + b) * d_pairs + d_pair] >> d_hsh) & 0xFFFFu;
                                    term = flash_attn_p28_times_sticky_val(p28, ep_r, sticky_i64_from_bf16_bits(v16));
                                }
                            }
                            oa = sticky_merge_i64(oa, term);
                        }
                        flash_attn_write_o_reg(reg_idx, flash_attn_pack_sticky_uvec3(oa), o0, o1, o2, o3, o4, o5, o6, o7);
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
            uint out_pair_base = (q_tok * push_cfg.n_q_heads + q_head) * d_pairs;
            uint n_o_regs = head_dim >> 4u;
            [[dont_unroll]] for (uint i = 0u; i < n_o_regs; ++i) {
                uint d_abs = (i << 4u) + o_lane16;
                StickyAccI64 oa = flash_attn_scale_sticky_by_f32_bits(
                    flash_attn_unpack_sticky_uvec3(flash_attn_read_o_reg(i, o0, o1, o2, o3, o4, o5, o6, o7)),
                    inv_l_b
                );
                uint b16 = sticky_i64_to_bf16_rne(oa);
                uint partner = subgroupShuffleXor(b16, 1u);
                if ((o_lane16 & 1u) == 0u) {
                    output_buf.data[out_pair_base + (d_abs >> 1u)] = (b16 & 0xFFFFu) | ((partner & 0xFFFFu) << 16u);
                }
            }
        }
        barrier();
    }
}

#endif // BITLOCK_VK_FLASH_ATTN_GQA_BF16_TIER_BC_GLSL
