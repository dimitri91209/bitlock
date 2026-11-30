// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/backbone/rope_and_kv_cache.hpp — AMD RDNA 4 (gfx1201, gfx1200, Wave32) Rotary
// Position Embedding (RoPE) & Static KV-Cache Update Kernels (Zero u128, Zero True16 .l/.h).
//
// What this module computes:
//   1. lsi4_rdna4_backbone_rope_split_qkv_cache: Separate Q[N, H_q, D], K[N, H_kv, D],
//      V[N, H_kv, D] half-rotation [-x2, x1] with rope_theta, reading start sequence position
//      from GPU seq_pos_buf[0] and writing StaticCache K/V[H_kv, max_seq_len, D]
//      (1:1 match with gpu_vulkan/backbone/rope_and_kv_cache.comp MODE=0).
//   2. lsi4_rdna4_backbone_rope_gptneox_qkv_cache: Fused GPTNeoX QKV[N, H, 3*D], partial RoPE
//      on [0..rotary_dim), passthrough tail [rotary_dim..D), writing Q[N, H, D] and StaticCache
//      K/V[H, max_seq_len, D] (1:1 match with gpu_vulkan/backbone/rope_and_kv_cache.comp MODE=1).
//
// Why its math is exact:
//   Inverse frequencies 2^(-log2(rope_theta) * (2*i / rotary_dim)) * freq_scale and Cody-Waite
//   FP32 (cos, sin) feed exact <= 48-bit integer products accumulated in StickyAccI64 before a
//   single final canonical integer RNE cast to FP32, BF16, or FP16 (zero double-rounding), reading
//   seq_pos_buf[0] on-device for zero-sync hipGraph_t replay.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Launched by engine/src/backends/hip/kernel_launchers.rs via GpuBackboneBackend.
//
// Calls:
//   - gpu_amd/rdna4/backbone/norm_ops.hpp (0 u128 includes).

#include "norm_ops.hpp"

// Exact <= 48-bit RoPE pair rotation in StickyAccI64 -> single final RNE cast (0 double-rounding):
//   out[idx0] = x1 * c + x2 * (-s),  out[idx1] = x2 * c + x1 * s.
static __attribute__((always_inline)) void backbone_rope_pair_store_rdna4(
    GPtr<u32> out_buf,
    u32 idx0,
    u32 idx1,
    u32 x1_b,
    u32 x2_b,
    u32 s_b,
    u32 c_b,
    u32 out_dt
) {
    u32 neg_s_b = s_b ^ 0x80000000u;
    #pragma clang loop unroll(disable)
    for (u32 half_i = 0u; half_i < 2u; ++half_i) {
        u32 a_x = (half_i == 0u) ? x1_b : x2_b;
        u32 b_x = (half_i == 0u) ? x2_b : x1_b;
        u32 b_sc = (half_i == 0u) ? neg_s_b : s_b;
        StickyAccI64 acc = sticky_acc_i64_zero();
        u32 nf = 0u;
        u32 zneg = 1u;
        #pragma clang loop unroll(disable)
        for (u32 ti = 0u; ti < 2u; ++ti) {
            backbone_accum_f32_prod_i64_rdna4(
                (ti == 0u) ? a_x : b_x,
                (ti == 0u) ? c_b : b_sc,
                acc, nf, zneg);
        }
        backbone_store_sticky_i64_rdna4(out_buf, (half_i == 0u) ? idx0 : idx1, acc, nf, zneg, out_dt);
    }
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_backbone_rope_split_qkv_cache.
// Calls: backbone_log2_f32_rdna4, backbone_exp2_f32_rdna4, backbone_sincos_f32_rdna4,
//        backbone_load_f32_bits_rdna4, backbone_rope_pair_store_rdna4, backbone_load_f32_rdna4,
//        backbone_store_f32_rdna4.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_backbone_rope_split_qkv_cache(
    CGPtr<u32> __restrict__ q_in_buf,
    CGPtr<u32> __restrict__ k_in_buf,
    CGPtr<u32> __restrict__ v_in_buf,
    CGPtr<u32> __restrict__ seq_pos_buf,
    GPtr<u32> __restrict__ q_out_buf,
    GPtr<u32> __restrict__ k_cache_buf,
    GPtr<u32> __restrict__ v_cache_buf,
    u32 N,
    u32 n_q_heads,
    u32 n_kv_heads,
    u32 head_dim,
    u32 rotary_dim,
    u32 max_seq_len,
    u32 dtypes_packed,
    u32 flags,
    f32 rope_theta,
    f32 freq_scale,
    u32 pos_override
) {
    u32 tok = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_workgroup_id_x());
    u32 head_wg = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_workgroup_id_y());
    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 N_u = __builtin_amdgcn_readfirstlane(N);
    u32 hd_u = __builtin_amdgcn_readfirstlane(head_dim);
    u32 max_seq_u = __builtin_amdgcn_readfirstlane(max_seq_len);
    if (tok >= N_u || hd_u == 0u) {
        return;
    }

    u32 dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 in_dt = dt_pk & 0xFFu;
    u32 out_dt = (dt_pk >> 8u) & 0xFFu;
    u32 fl = __builtin_amdgcn_readfirstlane(flags);
    u32 base_pos = ((fl & 1u) != 0u)
        ? __builtin_amdgcn_readfirstlane(pos_override)
        : __builtin_amdgcn_readfirstlane(seq_pos_buf[0]);
    u32 pos = base_pos + tok;
    if (pos >= max_seq_u) {
        return;
    }

    u32 rot_raw = __builtin_amdgcn_readfirstlane(rotary_dim);
    u32 rot_dim = ((rot_raw < hd_u) ? rot_raw : hd_u) & ~1u;
    u32 half_rot = rot_dim >> 1u;
    f32 theta_clamped = (rope_theta > 1.000001f) ? rope_theta : 1.000001f;
    f32 log2_theta = backbone_log2_f32_rdna4(theta_clamped);
    f32 fscale = (freq_scale > 0.0f) ? freq_scale : 1.0f;
    u32 nq_u = __builtin_amdgcn_readfirstlane(n_q_heads);
    u32 nkv_u = __builtin_amdgcn_readfirstlane(n_kv_heads);

    bool is_q = (head_wg < nq_u);
    u32 h_kv = is_q ? 0u : (head_wg - nq_u);
    if (!is_q && h_kv >= nkv_u) {
        return;
    }
    CGPtr<u32> rot_in_buf = is_q ? q_in_buf : k_in_buf;
    GPtr<u32> rot_out_buf = is_q ? q_out_buf : k_cache_buf;
    u32 in_base = is_q ? ((tok * nq_u + head_wg) * hd_u) : ((tok * nkv_u + h_kv) * hd_u);
    u32 out_base = is_q ? in_base : ((h_kv * max_seq_u + pos) * hd_u);

    for (u32 i = tid; i < half_rot; i += 256u) {
        f32 inv_freq = backbone_exp2_f32_rdna4(-log2_theta * ((f32)(2u * i) / (f32)rot_dim));
        f32 angle = (f32)pos * inv_freq * fscale;
        f32 s, c;
        backbone_sincos_f32_rdna4(angle, s, c);
        u32 x1_b = backbone_load_f32_bits_rdna4(rot_in_buf, in_base + i, in_dt);
        u32 x2_b = backbone_load_f32_bits_rdna4(rot_in_buf, in_base + i + half_rot, in_dt);
        u32 s_b = round_f32_bits_to_dtype_f32_bits_int(f32_to_u32_bits(s), in_dt);
        u32 c_b = round_f32_bits_to_dtype_f32_bits_int(f32_to_u32_bits(c), in_dt);
        backbone_rope_pair_store_rdna4(
            rot_out_buf, out_base + i, out_base + i + half_rot,
            x1_b, x2_b, s_b, c_b, out_dt);
    }
    for (u32 d = rot_dim + tid; d < hd_u; d += 256u) {
        f32 xv = backbone_load_f32_rdna4(rot_in_buf, in_base + d, in_dt);
        backbone_store_f32_rdna4(rot_out_buf, out_base + d, xv, out_dt);
    }
    if (!is_q) {
        for (u32 d = tid; d < hd_u; d += 256u) {
            f32 vv = backbone_load_f32_rdna4(v_in_buf, in_base + d, in_dt);
            backbone_store_f32_rdna4(v_cache_buf, out_base + d, vv, out_dt);
        }
    }
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_backbone_rope_gptneox_qkv_cache.
// Calls: backbone_log2_f32_rdna4, backbone_exp2_f32_rdna4, backbone_sincos_f32_rdna4,
//        backbone_load_f32_bits_rdna4, backbone_rope_pair_store_rdna4, backbone_load_f32_rdna4,
//        backbone_store_f32_rdna4.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_backbone_rope_gptneox_qkv_cache(
    CGPtr<u32> __restrict__ qkv_in_buf,
    CGPtr<u32> __restrict__ seq_pos_buf,
    GPtr<u32> __restrict__ q_out_buf,
    GPtr<u32> __restrict__ k_cache_buf,
    GPtr<u32> __restrict__ v_cache_buf,
    u32 N,
    u32 n_heads,
    u32 head_dim,
    u32 rotary_dim,
    u32 max_seq_len,
    u32 dtypes_packed,
    u32 flags,
    f32 rope_theta,
    f32 freq_scale,
    u32 pos_override
) {
    u32 tok = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_workgroup_id_x());
    u32 head_wg = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_workgroup_id_y());
    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 N_u = __builtin_amdgcn_readfirstlane(N);
    u32 nh_u = __builtin_amdgcn_readfirstlane(n_heads);
    u32 hd_u = __builtin_amdgcn_readfirstlane(head_dim);
    u32 max_seq_u = __builtin_amdgcn_readfirstlane(max_seq_len);
    if (tok >= N_u || head_wg >= nh_u || hd_u == 0u) {
        return;
    }

    u32 dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 in_dt = dt_pk & 0xFFu;
    u32 out_dt = (dt_pk >> 8u) & 0xFFu;
    u32 fl = __builtin_amdgcn_readfirstlane(flags);
    u32 base_pos = ((fl & 1u) != 0u)
        ? __builtin_amdgcn_readfirstlane(pos_override)
        : __builtin_amdgcn_readfirstlane(seq_pos_buf[0]);
    u32 pos = base_pos + tok;
    if (pos >= max_seq_u) {
        return;
    }

    u32 rot_raw = __builtin_amdgcn_readfirstlane(rotary_dim);
    u32 rot_dim = ((rot_raw < hd_u) ? rot_raw : hd_u) & ~1u;
    u32 half_rot = rot_dim >> 1u;
    f32 theta_clamped = (rope_theta > 1.000001f) ? rope_theta : 1.000001f;
    f32 log2_theta = backbone_log2_f32_rdna4(theta_clamped);
    f32 fscale = (freq_scale > 0.0f) ? freq_scale : 1.0f;

    // GPTNeoX fused QKV layout: [N, n_heads, 3 * head_dim] where Q=[0..D), K=[D..2D), V=[2D..3D).
    u32 qkv_base = (tok * nh_u + head_wg) * (3u * hd_u);
    u32 q_in_off = qkv_base;
    u32 k_in_off = qkv_base + hd_u;
    u32 v_in_off = qkv_base + 2u * hd_u;
    u32 q_out_base = (tok * nh_u + head_wg) * hd_u;
    u32 cache_base = (head_wg * max_seq_u + pos) * hd_u;

    for (u32 i = tid; i < half_rot; i += 256u) {
        f32 inv_freq = backbone_exp2_f32_rdna4(-log2_theta * ((f32)(2u * i) / (f32)rot_dim));
        f32 angle = (f32)pos * inv_freq * fscale;
        f32 s, c;
        backbone_sincos_f32_rdna4(angle, s, c);

        u32 s_b = round_f32_bits_to_dtype_f32_bits_int(f32_to_u32_bits(s), in_dt);
        u32 c_b = round_f32_bits_to_dtype_f32_bits_int(f32_to_u32_bits(c), in_dt);
        #pragma clang loop unroll(disable)
        for (u32 qk = 0u; qk < 2u; ++qk) {
            u32 src_off = (qk == 0u) ? q_in_off : k_in_off;
            GPtr<u32> dst_buf = (qk == 0u) ? q_out_buf : k_cache_buf;
            u32 dst_base = (qk == 0u) ? q_out_base : cache_base;
            u32 x1_b = backbone_load_f32_bits_rdna4(qkv_in_buf, src_off + i, in_dt);
            u32 x2_b = backbone_load_f32_bits_rdna4(qkv_in_buf, src_off + i + half_rot, in_dt);
            backbone_rope_pair_store_rdna4(
                dst_buf, dst_base + i, dst_base + i + half_rot, x1_b, x2_b, s_b, c_b, out_dt);
        }
    }
    for (u32 d = rot_dim + tid; d < hd_u; d += 256u) {
        f32 qv = backbone_load_f32_rdna4(qkv_in_buf, q_in_off + d, in_dt);
        f32 kv = backbone_load_f32_rdna4(qkv_in_buf, k_in_off + d, in_dt);
        backbone_store_f32_rdna4(q_out_buf, q_out_base + d, qv, out_dt);
        backbone_store_f32_rdna4(k_cache_buf, cache_base + d, kv, out_dt);
    }
    for (u32 d = tid; d < hd_u; d += 256u) {
        f32 vv = backbone_load_f32_rdna4(qkv_in_buf, v_in_off + d, in_dt);
        backbone_store_f32_rdna4(v_cache_buf, cache_base + d, vv, out_dt);
    }
}
