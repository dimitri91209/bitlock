// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/backbone/attention_ops.hpp — AMD RDNA 4 (gfx1201, gfx1200, Wave32) Tiled
// Online-Softmax Multi-Head & Grouped-Query Attention Kernels (Decode N=1, Causal Prefill,
// and Bidirectional Encoder Attention; Zero u128, Zero True16 .l/.h, 3,104 B LDS).
//
// What this module computes:
//   1. lsi4_rdna4_backbone_attn_decode_n1_gqa: Single-token (N=1) GQA/MHA online-softmax decode
//      reading kv_len = seq_pos_buf[0] + 1 directly on GPU over StaticCache
//      K/V[n_kv_heads, max_seq_len, head_dim] (0 host syncs, 100% hipGraph_t capturable).
//   2. lsi4_rdna4_backbone_attn_batched: Batched (N>=1) causal prefill over StaticCache OR
//      bidirectional (is_causal=0) attention over standalone Q/K/V[N, H, D] for Vision/Audio.
//
// Why its math is exact:
//   Upcasts Q, K, and V to FP32 and scales exact dot products via (Q @ K^T) * scale
//   (exact exponent shift when scale is a power of two, matching gpu_vulkan/backbone/attention_ops.comp 1:1).
//   Online-softmax tile rescaling alpha = exp(m_run - m_new) executes in FP32 without
//   materializing [N_q, N_kv] score matrices, rounding once at the output boundary via
//   canonical integer RNE bijections.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Launched by engine/src/backends/hip/kernel_launchers.rs via GpuBackboneBackend.
//
// Calls:
//   - gpu_amd/rdna4/backbone/norm_ops.hpp (0 u128 includes).

#include "norm_ops.hpp"

// Exact 8-element non-contracted IEEE-754 pairwise binary tree dot product over [d .. d + 7]
// (backed by noncontracted_pairwise_tree_schedule_deterministic_exact, Rdna4VdotAndFloatTrees.lean:1124).
static __attribute__((always_inline)) f32 eval_attn_dot8_rdna4(
    __attribute__((address_space(3))) const f32* s_q,
    CGPtr<u32> k_buf,
    u32 k_base,
    u32 d,
    u32 kv_dt
) {
    f32 p0 = s_q[d + 0u] * backbone_load_f32_rdna4(k_buf, k_base + d + 0u, kv_dt);
    f32 p1 = s_q[d + 1u] * backbone_load_f32_rdna4(k_buf, k_base + d + 1u, kv_dt);
    f32 s01 = p0 + p1;
    f32 p2 = s_q[d + 2u] * backbone_load_f32_rdna4(k_buf, k_base + d + 2u, kv_dt);
    f32 p3 = s_q[d + 3u] * backbone_load_f32_rdna4(k_buf, k_base + d + 3u, kv_dt);
    f32 s03 = s01 + (p2 + p3);
    f32 p4 = s_q[d + 4u] * backbone_load_f32_rdna4(k_buf, k_base + d + 4u, kv_dt);
    f32 p5 = s_q[d + 5u] * backbone_load_f32_rdna4(k_buf, k_base + d + 5u, kv_dt);
    f32 s45 = p4 + p5;
    f32 p6 = s_q[d + 6u] * backbone_load_f32_rdna4(k_buf, k_base + d + 6u, kv_dt);
    f32 p7 = s_q[d + 7u] * backbone_load_f32_rdna4(k_buf, k_base + d + 7u, kv_dt);
    return s03 + (s45 + (p6 + p7));
}

// Shared core online-softmax attention loop for both decode (N=1) and batched (causal/bi) modes.
static __attribute__((always_inline)) void run_rdna4_backbone_attn_core(
    CGPtr<u32> q_buf,
    CGPtr<u32> k_buf,
    CGPtr<u32> v_buf,
    GPtr<u32> out_buf,
    u32 q_tok,
    u32 h_q,
    u32 h_kv,
    u32 n_q_heads,
    u32 n_kv_heads,
    u32 head_dim,
    u32 max_seq_len,
    u32 kv_len,
    bool kv_interleaved,
    u32 q_dt,
    u32 kv_dt,
    u32 out_dt,
    f32 scale
) {
    u32 tid = __builtin_amdgcn_workitem_id_x();
    __lds f32 s_q[256];
    __lds f32 s_scores[256];
    __lds f32 s_out[256];
    __lds f32 s_red8[8];

    u32 q_base = (q_tok * n_q_heads + h_q) * head_dim;
    for (u32 d = tid; d < head_dim; d += 256u) {
        s_q[d] = backbone_load_f32_rdna4(q_buf, q_base + d, q_dt);
        s_out[d] = 0.0f;
    }
    _strict_barrier();

    f32 m_run = LSI4_BACKBONE_NEG_INF_F32;
    f32 l_run = 0.0f;

    for (u32 k0 = 0u; k0 < kv_len; k0 += 256u) {
        u32 rem = kv_len - k0;
        u32 tile_cnt = (rem < 256u) ? rem : 256u;
        f32 my_score = LSI4_BACKBONE_NEG_INF_F32;
        if (tid < tile_cnt) {
            u32 k_pos = k0 + tid;
            u32 k_base = kv_interleaved
                ? ((k_pos * n_kv_heads + h_kv) * head_dim)
                : ((h_kv * max_seq_len + k_pos) * head_dim);
            f32 dot_val = 0.0f;
            u32 d = 0u;
            for (; d + 64u <= head_dim; d += 64u) {
                f32 s_ev = 0.0f;
                f32 s_pair = 0.0f;
                f32 s_quad = 0.0f;
                f32 c64 = 0.0f;
                #pragma clang loop unroll(disable)
                for (u32 oct = 0u; oct < 8u; ++oct) {
                    f32 c8 = eval_attn_dot8_rdna4(s_q, k_buf, k_base, d + (oct << 3u), kv_dt);
                    if ((oct & 1u) == 0u) {
                        s_ev = c8;
                    } else {
                        f32 p2 = s_ev + c8;
                        if ((oct & 2u) == 0u) {
                            s_pair = p2;
                        } else {
                            f32 q4 = s_pair + p2;
                            if (oct == 3u) {
                                s_quad = q4;
                            } else {
                                c64 = s_quad + q4;
                            }
                        }
                    }
                }
                dot_val = (d == 0u) ? c64 : (dot_val + c64);
            }
            #pragma clang loop unroll(disable)
            for (; d + 8u <= head_dim; d += 8u) {
                f32 c8 = eval_attn_dot8_rdna4(s_q, k_buf, k_base, d, kv_dt);
                dot_val = (d == 0u) ? c8 : (dot_val + c8);
            }
            for (; d < head_dim; ++d) {
                f32 kv = backbone_load_f32_rdna4(k_buf, k_base + d, kv_dt);
                dot_val += s_q[d] * kv;
            }
            my_score = dot_val * scale;
        }

        f32 m_tile = backbone_wg_max_f32_rdna4(my_score, tid, s_red8);
        f32 m_new = backbone_fmax_f32_rdna4(m_run, m_tile);
        f32 alpha = (l_run > 0.0f) ? backbone_exp_f32_rdna4(m_run - m_new) : 0.0f;
        f32 my_p = (tid < tile_cnt) ? backbone_exp_f32_rdna4(my_score - m_new) : 0.0f;
        s_scores[tid] = my_p;
        f32 l_tile = backbone_wg_sum_f32_rdna4(my_p, tid, s_red8);

        for (u32 d = tid; d < head_dim; d += 256u) {
            f32 acc = s_out[d] * alpha;
            u32 tile_p8 = (tile_cnt + 7u) & ~7u;
            f32 s_ev = 0.0f;
            f32 s_pair = 0.0f;
            f32 s_quad = 0.0f;
            #pragma clang loop unroll(disable)
            for (u32 t = 0u; t < tile_p8; ++t) {
                f32 pt = 0.0f;
                if (t < tile_cnt) {
                    u32 k_pos = k0 + t;
                    u32 v_base = kv_interleaved
                        ? ((k_pos * n_kv_heads + h_kv) * head_dim)
                        : ((h_kv * max_seq_len + k_pos) * head_dim);
                    f32 vv = backbone_load_f32_rdna4(v_buf, v_base + d, kv_dt);
                    pt = s_scores[t] * vv;
                }
                if ((t & 1u) == 0u) {
                    s_ev = pt;
                } else {
                    f32 p2 = s_ev + pt;
                    if ((t & 2u) == 0u) {
                        s_pair = p2;
                    } else {
                        f32 q4 = s_pair + p2;
                        if ((t & 4u) == 0u) {
                            s_quad = q4;
                        } else {
                            acc += (s_quad + q4);
                        }
                    }
                }
            }
            s_out[d] = acc;
        }
        _strict_barrier();
        m_run = m_new;
        l_run = l_run * alpha + l_tile;
    }

    f32 inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (u32 d = tid; d < head_dim; d += 256u) {
        backbone_store_f32_rdna4(out_buf, q_base + d, s_out[d] * inv_l, out_dt);
    }
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_backbone_attn_decode_n1_gqa.
// Calls: run_rdna4_backbone_attn_core.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_backbone_attn_decode_n1_gqa(
    CGPtr<u32> __restrict__ q_buf,
    CGPtr<u32> __restrict__ k_cache_buf,
    CGPtr<u32> __restrict__ v_cache_buf,
    CGPtr<u32> __restrict__ seq_pos_buf,
    GPtr<u32> __restrict__ out_buf,
    u32 n_q_heads,
    u32 n_kv_heads,
    u32 head_dim,
    u32 max_seq_len,
    u32 dtypes_packed,
    u32 flags,
    f32 scale,
    u32 kv_len_override
) {
    u32 h_q = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_workgroup_id_x());
    u32 nq_u = __builtin_amdgcn_readfirstlane(n_q_heads);
    u32 nkv_u = __builtin_amdgcn_readfirstlane(n_kv_heads);
    u32 hd_u = __builtin_amdgcn_readfirstlane(head_dim);
    u32 max_seq_u = __builtin_amdgcn_readfirstlane(max_seq_len);
    if (h_q >= nq_u || hd_u == 0u || hd_u > 256u || nkv_u == 0u) {
        return;
    }
    u32 fl = __builtin_amdgcn_readfirstlane(flags);
    u32 kv_len = ((fl & 1u) != 0u)
        ? __builtin_amdgcn_readfirstlane(kv_len_override)
        : (__builtin_amdgcn_readfirstlane(seq_pos_buf[0]) + 1u);
    if (kv_len > max_seq_u) {
        kv_len = max_seq_u;
    }
    u32 kv_group = (nq_u >= nkv_u) ? (nq_u / nkv_u) : 1u;
    u32 h_kv = h_q / kv_group;
    u32 dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    run_rdna4_backbone_attn_core(
        q_buf, k_cache_buf, v_cache_buf, out_buf,
        0u, h_q, h_kv, nq_u, nkv_u, hd_u, max_seq_u, kv_len, false,
        dt_pk & 0xFFu, (dt_pk >> 8u) & 0xFFu, (dt_pk >> 16u) & 0xFFu, scale
    );
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_backbone_attn_batched.
// Calls: run_rdna4_backbone_attn_core.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_backbone_attn_batched(
    CGPtr<u32> __restrict__ q_buf,
    CGPtr<u32> __restrict__ k_buf,
    CGPtr<u32> __restrict__ v_buf,
    CGPtr<u32> __restrict__ seq_pos_buf,
    GPtr<u32> __restrict__ out_buf,
    u32 N_q,
    u32 N_kv,
    u32 n_q_heads,
    u32 n_kv_heads,
    u32 head_dim,
    u32 max_seq_len,
    u32 dtypes_packed,
    u32 flags,
    f32 scale,
    u32 pos_override
) {
    u32 q_tok = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_workgroup_id_x());
    u32 h_q = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_workgroup_id_y());
    u32 nq_tok = __builtin_amdgcn_readfirstlane(N_q);
    u32 nq_u = __builtin_amdgcn_readfirstlane(n_q_heads);
    u32 nkv_u = __builtin_amdgcn_readfirstlane(n_kv_heads);
    u32 hd_u = __builtin_amdgcn_readfirstlane(head_dim);
    u32 max_seq_u = __builtin_amdgcn_readfirstlane(max_seq_len);
    if (q_tok >= nq_tok || h_q >= nq_u || hd_u == 0u || hd_u > 256u || nkv_u == 0u) {
        return;
    }
    u32 fl = __builtin_amdgcn_readfirstlane(flags);
    bool is_causal = (fl & 1u) != 0u;
    bool kv_interleaved = (fl & 2u) != 0u;
    u32 base_pos = ((fl & 4u) != 0u)
        ? __builtin_amdgcn_readfirstlane(pos_override)
        : __builtin_amdgcn_readfirstlane(seq_pos_buf[0]);
    u32 kv_len;
    if (is_causal) {
        u32 cand = base_pos + q_tok + 1u;
        kv_len = (cand < max_seq_u) ? cand : max_seq_u;
    } else {
        kv_len = __builtin_amdgcn_readfirstlane(N_kv);
    }
    u32 kv_group = (nq_u >= nkv_u) ? (nq_u / nkv_u) : 1u;
    u32 h_kv = h_q / kv_group;
    u32 dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    run_rdna4_backbone_attn_core(
        q_buf, k_buf, v_buf, out_buf,
        q_tok, h_q, h_kv, nq_u, nkv_u, hd_u, max_seq_u, kv_len, kv_interleaved,
        dt_pk & 0xFFu, (dt_pk >> 8u) & 0xFFu, (dt_pk >> 16u) & 0xFFu, scale
    );
}
