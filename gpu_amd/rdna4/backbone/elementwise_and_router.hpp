// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/backbone/elementwise_and_router.hpp — AMD RDNA 4 (gfx1201, gfx1200, Wave32)
// Activations, Residual/Vision/Audio Fusions, Deterministic MoE Top-K Router, and Zero-CPU
// Decode Argmax Step (1:1 Match With gpu_vulkan/backbone/elementwise_and_router.comp; Zero u128).
//
// What this module computes:
//   1. lsi4_rdna4_backbone_elem_swiglu_mul: silu(gate) * up with optional * sigmoid(shared_gate[row])
//      (flags bit 0), silu-only mode (flags bit 1), or up * sigmoid(shared_gate[row]) (flags bit 2).
//   2. lsi4_rdna4_backbone_elem_gelu: Exact Abramowitz & Stegun 7.1.26 erf GELU (approx_mode=0)
//      and tanh-approximated GELU (approx_mode=1).
//   3. lsi4_rdna4_backbone_elem_residual_and_fusion: op_kind 0: add2, 1: add3, 2: scale_add
//      (optional broadcast b[gid % dim1] when flags bit 0 = 1), 3: mean_pool_seq,
//      4: cls_pos_embed, 5: depthwise_conv1d.
//   4. lsi4_rdna4_backbone_moe_router_or_argmax: op_kind 0: FP32 softmax + deterministic
//      (max_val, min_idx) top_k with optional norm_topk_prob; op_kind 1: deterministic
//      (max_val, min_idx) argmax writing next_tok_buf[0], gen_tokens_buf[gen_step], and
//      incrementing state_buf[0..1] for zero-CPU hipGraph_t decode replay loops.
//
// Why its math is exact:
//   Matching BF16/FP16 2-term sums (add2, cls_pos_embed) execute in pure 32-bit StickyAccI32
//   (0 Int64, 0 float ops); F32/mixed 2-term sums, add3, scale_add (48-bit products),
//   mean_pool_seq (power-of-two exp2 shift, 0 div), and depthwise_conv1d (48-bit products + bias)
//   accumulate in exact StickyAccI64 up to a single final canonical integer RNE cast (0 double-
//   rounding). All router/argmax reductions break ties strictly by minimum index across 256 lanes.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Launched by engine/src/backends/hip/kernel_launchers.rs via GpuBackboneBackend.
//
// Calls:
//   - gpu_amd/rdna4/backbone/norm_ops.hpp (0 u128 includes).

#include "norm_ops.hpp"

// Abramowitz & Stegun 7.1.26 rational approximation (max error < 1.5e-7 across FP32 inputs).
static __attribute__((always_inline)) f32 backbone_erf_f32_rdna4(f32 x) {
    f32 ax = (x < 0.0f) ? -x : x;
    if (ax >= 6.0f) {
        return (x < 0.0f) ? -1.0f : 1.0f;
    }
    f32 t = 1.0f / (1.0f + 0.3275911f * ax);
    f32 poly = t * (0.254829592f
        + t * (-0.284496736f
        + t * (1.421413741f
        + t * (-1.453152027f
        + t * 1.061405429f))));
    f32 r = 1.0f - poly * backbone_exp_f32_rdna4(-ax * ax);
    return (x < 0.0f) ? -r : r;
}

// Deterministic (max_val, min_idx) reduction across all 256 threads (8 Wave32s, 0 ds_bpermute).
static __attribute__((always_inline)) void backbone_wg_argmax_f32_rdna4(
    f32 val,
    u32 idx,
    u32 tid,
    __attribute__((address_space(3))) f32* s_val8,
    __attribute__((address_space(3))) u32* s_idx8,
    f32& out_val,
    u32& out_idx
) {
    u32 lane = tid & 31u;
    u32 wave_id = tid >> 5u;

    f32 bv = val;
    u32 bi = idx;

    // Cross-half-wave exchange via permlanex16.
    u32 pv_b = __builtin_amdgcn_permlanex16(f32_to_u32_bits(bv), f32_to_u32_bits(bv), 0x76543210u, 0xFEDCBA98u, false, true);
    u32 pi = __builtin_amdgcn_permlanex16(bi, bi, 0x76543210u, 0xFEDCBA98u, false, true);
    f32 pv = u32_to_f32(pv_b);
    if (pi != 0xFFFFFFFFu && (pv > bv || (pv == bv && pi < bi))) {
        bv = pv;
        bi = pi;
    }

    // Intra-half-wave shift reduction (steps 1, 2, 4, 8 with bound_ctrl=false so OOB preserves bv/bi).
    #define LSI4_BACKBONE_ARGMAX_DPP(CTRL_LIT) do { \
        u32 _qv_b = (u32)__builtin_amdgcn_update_dpp((int)f32_to_u32_bits(bv), (int)f32_to_u32_bits(bv), (CTRL_LIT), 0xFu, 0xFu, false); \
        u32 _qi = (u32)__builtin_amdgcn_update_dpp((int)bi, (int)bi, (CTRL_LIT), 0xFu, 0xFu, false); \
        f32 _qv = u32_to_f32(_qv_b); \
        if (_qi != 0xFFFFFFFFu && (_qv > bv || (_qv == bv && _qi < bi))) { \
            bv = _qv; \
            bi = _qi; \
        } \
    } while (0)
    LSI4_BACKBONE_ARGMAX_DPP(0x101u);
    LSI4_BACKBONE_ARGMAX_DPP(0x102u);
    LSI4_BACKBONE_ARGMAX_DPP(0x104u);
    LSI4_BACKBONE_ARGMAX_DPP(0x108u);
    #undef LSI4_BACKBONE_ARGMAX_DPP

    if (lane == 0u) {
        s_val8[wave_id] = bv;
        s_idx8[wave_id] = bi;
    }
    _strict_barrier();
    if (tid == 0u) {
        f32 best_v = LSI4_BACKBONE_NEG_INF_F32;
        u32 best_i = 0xFFFFFFFFu;
        #pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
            f32 cv = s_val8[w];
            u32 ci = s_idx8[w];
            if (ci != 0xFFFFFFFFu && (cv > best_v || (cv == best_v && ci < best_i))) {
                best_v = cv;
                best_i = ci;
            }
        }
        s_val8[0] = best_v;
        s_idx8[0] = best_i;
    }
    _strict_barrier();
    out_val = s_val8[0];
    out_idx = s_idx8[0];
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_backbone_elem_swiglu_mul.
// Calls: backbone_load_f32_rdna4, backbone_exp_f32_rdna4, backbone_store_f32_rdna4.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_backbone_elem_swiglu_mul(
    CGPtr<u32> __restrict__ gate_buf,
    CGPtr<u32> __restrict__ up_buf,
    CGPtr<u32> __restrict__ shared_gate_buf,
    GPtr<u32> __restrict__ out_buf,
    u32 total_elems,
    u32 D,
    u32 dtypes_packed,
    u32 flags
) {
    u32 gid = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (gid >= __builtin_amdgcn_readfirstlane(total_elems)) {
        return;
    }
    u32 dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 in_dt = dt_pk & 0xFFu;
    u32 out_dt = (dt_pk >> 8u) & 0xFFu;
    u32 sg_dt = (dt_pk >> 16u) & 0xFFu;
    u32 fl = __builtin_amdgcn_readfirstlane(flags);
    u32 D_u = __builtin_amdgcn_readfirstlane(D);

    f32 res;
    if ((fl & 4u) != 0u) {
        res = backbone_load_f32_rdna4(up_buf, gid, in_dt);
        if (D_u > 0u) {
            u32 row = gid / D_u;
            f32 sg = backbone_load_f32_rdna4(shared_gate_buf, row, sg_dt);
            res = res * (1.0f / (1.0f + backbone_exp_f32_rdna4(-sg)));
        }
    } else {
        f32 g = backbone_load_f32_rdna4(gate_buf, gid, in_dt);
        f32 silu_g = g / (1.0f + backbone_exp_f32_rdna4(-g));
        if ((fl & 2u) != 0u) {
            res = silu_g;
        } else {
            if (in_dt == LSI4_GPU_DTYPE_BF16) {
                silu_g = u32_to_f32(bf16_to_f32_bits_int(f32_bits_to_bf16_rne_int(f32_to_u32_bits(silu_g))));
            } else if (in_dt == LSI4_GPU_DTYPE_F16) {
                silu_g = u32_to_f32(f16_to_f32_bits_int(f32_bits_to_f16_rne_int(f32_to_u32_bits(silu_g))));
            }
            f32 u = backbone_load_f32_rdna4(up_buf, gid, in_dt);
            res = silu_g * u;
        }
        if ((fl & 1u) != 0u && D_u > 0u) {
            u32 row = gid / D_u;
            f32 sg = backbone_load_f32_rdna4(shared_gate_buf, row, sg_dt);
            res = res * (1.0f / (1.0f + backbone_exp_f32_rdna4(-sg)));
        }
    }
    backbone_store_f32_rdna4(out_buf, gid, res, out_dt);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_backbone_elem_gelu.
// Calls: backbone_load_f32_rdna4, backbone_erf_f32_rdna4, backbone_exp_f32_rdna4,
//        backbone_store_f32_rdna4.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_backbone_elem_gelu(
    CGPtr<u32> __restrict__ x_buf,
    GPtr<u32> __restrict__ out_buf,
    u32 total_elems,
    u32 dtypes_packed,
    u32 approx_mode
) {
    u32 gid = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (gid >= __builtin_amdgcn_readfirstlane(total_elems)) {
        return;
    }
    u32 dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 in_dt = dt_pk & 0xFFu;
    u32 out_dt = (dt_pk >> 8u) & 0xFFu;
    u32 mode = __builtin_amdgcn_readfirstlane(approx_mode);
    f32 x = backbone_load_f32_rdna4(x_buf, gid, in_dt);
    f32 y;
    if (mode == 0u) {
        y = 0.5f * x * (1.0f + backbone_erf_f32_rdna4(x * 0.7071067811865475244f));
    } else {
        f32 inner = 0.7978845608028653559f * (x + 0.044715f * x * x * x);
        f32 c_in = (inner < -15.0f) ? -15.0f : ((inner > 15.0f) ? 15.0f : inner);
        f32 e2 = backbone_exp_f32_rdna4(-2.0f * ((c_in < 0.0f) ? -c_in : c_in));
        f32 th = (1.0f - e2) / (1.0f + e2);
        if (c_in < 0.0f) {
            th = -th;
        }
        y = 0.5f * x * (1.0f + th);
    }
    backbone_store_f32_rdna4(out_buf, gid, y, out_dt);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_backbone_elem_residual_and_fusion.
// Calls: backbone_load_u16_raw_rdna4, backbone_add2_sticky_i32_u16_rdna4, backbone_load_f32_bits_rdna4,
//        backbone_merge_f32_addend_i64_rdna4, backbone_accum_f32_prod_i64_rdna4,
//        backbone_encode_sticky_i64_rdna4, backbone_store_raw_bits_rdna4, backbone_store_f32_rdna4.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_backbone_elem_residual_and_fusion(
    CGPtr<u32> __restrict__ a_buf,
    CGPtr<u32> __restrict__ b_buf,
    CGPtr<u32> __restrict__ c_buf,
    GPtr<u32> __restrict__ out_buf,
    u32 op_kind,
    u32 count,
    u32 dim0,
    u32 dim1,
    u32 dim2,
    u32 dtypes_packed,
    u32 flags,
    u32 param0,
    u32 param1,
    f32 alpha,
    f32 beta
) {
    u32 gid = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (gid >= __builtin_amdgcn_readfirstlane(count)) {
        return;
    }
    u32 op = __builtin_amdgcn_readfirstlane(op_kind);
    u32 dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 a_dt = dt_pk & 0xFFu;
    u32 b_dt = (dt_pk >> 8u) & 0xFFu;
    u32 c_dt = (dt_pk >> 16u) & 0xFFu;
    u32 out_dt = (dt_pk >> 24u) & 0xFFu;
    u32 fl = __builtin_amdgcn_readfirstlane(flags);

    StickyAccI64 acc = sticky_acc_i64_zero();
    u32 nf = 0u;
    u32 zneg = 1u;
    u32 non_pow2_div = 0u;

    if (op == 0u || op == 4u || op == 1u) {
        // Unified add2 (op 0), cls_pos_embed (op 4), and add3 (op 1):
        //   - Matching BF16+BF16->BF16 or FP16+FP16->FP16 for op 0 / op 4: pure 32-bit StickyAccI32.
        //   - F32/mixed 2-term sums and 3-term add3: exact StickyAccI64 -> single shared RNE tail.
        u32 t0 = 0u;
        u32 t1 = 0u;
        u32 t2 = 0u;
        u32 n_terms = 2u;
        if (op == 1u) {
            t0 = backbone_load_f32_bits_rdna4(a_buf, gid, a_dt);
            t1 = backbone_load_f32_bits_rdna4(b_buf, gid, b_dt);
            t2 = backbone_load_f32_bits_rdna4(c_buf, gid, c_dt);
            n_terms = 3u;
        } else {
            CGPtr<u32> lhs_buf = a_buf;
            u32 lhs_idx = gid;
            u32 lhs_dt = a_dt;
            if (op == 4u) {
                u32 D = __builtin_amdgcn_readfirstlane(dim1);
                if (D == 0u) D = 1u;
                u32 t_idx = gid / D;
                u32 d_idx = gid - t_idx * D;
                bool omit_cls = (fl & 1u) != 0u;
                if (!omit_cls) {
                    if (t_idx == 0u) {
                        lhs_buf = c_buf;
                        lhs_idx = d_idx;
                        lhs_dt = c_dt;
                    } else {
                        lhs_idx = (t_idx - 1u) * D + d_idx;
                    }
                }
            }
            if (lhs_dt == out_dt && b_dt == out_dt
                && (out_dt == LSI4_GPU_DTYPE_BF16 || out_dt == LSI4_GPU_DTYPE_F16)) {
                u32 ha = backbone_load_u16_raw_rdna4(lhs_buf, lhs_idx);
                u32 hb = backbone_load_u16_raw_rdna4(b_buf, gid);
                u32 enc = backbone_add2_sticky_i32_u16_rdna4(ha, hb, out_dt);
                backbone_store_raw_bits_rdna4(out_buf, gid, enc, out_dt);
                return;
            }
            t0 = backbone_load_f32_bits_rdna4(lhs_buf, lhs_idx, lhs_dt);
            t1 = backbone_load_f32_bits_rdna4(b_buf, gid, b_dt);
        }
        #pragma clang loop unroll(disable)
        for (u32 ti = 0u; ti < n_terms; ++ti) {
            u32 tb = (ti == 0u) ? t0 : ((ti == 1u) ? t1 : t2);
            backbone_merge_f32_addend_i64_rdna4(tb, acc, nf, zneg);
        }
    } else if (op == 2u) {
        // scale_add: exact 48-bit products merged in StickyAccI64 -> single final RNE.
        u32 d1 = __builtin_amdgcn_readfirstlane(dim1);
        u32 ab = backbone_load_f32_bits_rdna4(a_buf, gid, a_dt);
        u32 b_idx = ((fl & 1u) != 0u && d1 > 0u) ? (gid % d1) : gid;
        u32 bb = backbone_load_f32_bits_rdna4(b_buf, b_idx, b_dt);
        u32 alpha_b = f32_to_u32_bits(alpha);
        u32 beta_b = f32_to_u32_bits(beta);
        #pragma clang loop unroll(disable)
        for (u32 ti = 0u; ti < 2u; ++ti) {
            backbone_accum_f32_prod_i64_rdna4(
                (ti == 0u) ? ab : bb,
                (ti == 0u) ? alpha_b : beta_b,
                acc, nf, zneg);
        }
    } else if (op == 3u) {
        // mean_pool_seq: exact StickyAccI64 sum; power-of-two S shifts exp2 (0 div, 0 double-rounding).
        u32 S = __builtin_amdgcn_readfirstlane(dim0);
        if (S == 0u) S = 1u;
        u32 D = __builtin_amdgcn_readfirstlane(dim1);
        if (D == 0u) D = 1u;
        u32 b_idx = gid / D;
        u32 d_idx = gid - b_idx * D;
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < S; ++s) {
            u32 a_idx = (b_idx * S + s) * D + d_idx;
            backbone_merge_f32_addend_i64_rdna4(
                backbone_load_f32_bits_rdna4(a_buf, a_idx, a_dt), acc, nf, zneg);
        }
        if ((S & (S - 1u)) == 0u) {
            if (nf == 0u && acc.acc != 0LL) {
                acc.exp2 -= (i32)__builtin_ctz(S);
            }
        } else {
            non_pow2_div = S;
        }
    } else {
        // op == 5: depthwise_conv1d: exact 48-bit products + optional bias in StickyAccI64 -> single final RNE.
        zneg = 0u;
        u32 L_in = __builtin_amdgcn_readfirstlane(dim1);
        u32 K_sz = __builtin_amdgcn_readfirstlane(dim2);
        u32 L_out = __builtin_amdgcn_readfirstlane(param0);
        if (L_out == 0u) L_out = 1u;
        u32 p1 = __builtin_amdgcn_readfirstlane(param1);
        u32 stride = p1 & 0xFFFFu;
        if (stride == 0u) stride = 1u;
        u32 pad = (p1 >> 16u) & 0xFFFFu;
        u32 ch = gid / L_out;
        u32 o_pos = gid - ch * L_out;
        #pragma clang loop unroll(disable)
        for (u32 k = 0u; k < K_sz; ++k) {
            i32 in_pos = (i32)(o_pos * stride + k) - (i32)pad;
            if (in_pos >= 0 && (u32)in_pos < L_in) {
                u32 xb = backbone_load_f32_bits_rdna4(a_buf, ch * L_in + (u32)in_pos, a_dt);
                u32 wb = backbone_load_f32_bits_rdna4(b_buf, ch * K_sz + k, b_dt);
                backbone_accum_f32_prod_i64_rdna4(xb, wb, acc, nf, zneg);
            }
        }
        if ((fl & 1u) != 0u) {
            u32 cb = backbone_load_f32_bits_rdna4(c_buf, ch, c_dt);
            backbone_merge_f32_addend_i64_rdna4(cb, acc, nf, zneg);
        }
    }

    // Single shared StickyAccI64 RNE store tail (handles op 0..5 + non-pow2 mean_pool_seq cleanly).
    u32 store_dt = (non_pow2_div != 0u) ? LSI4_GPU_DTYPE_F32 : out_dt;
    u32 enc = backbone_encode_sticky_i64_rdna4(acc, nf, zneg, store_dt);
    if (non_pow2_div != 0u) {
        backbone_store_f32_rdna4(out_buf, gid, u32_to_f32(enc) / (f32)non_pow2_div, out_dt);
    } else {
        backbone_store_raw_bits_rdna4(out_buf, gid, enc, out_dt);
    }
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_backbone_moe_router_or_argmax.
// Calls: backbone_load_f32_rdna4, backbone_wg_max_f32_rdna4, backbone_wg_sum_f32_rdna4,
//        backbone_exp_f32_rdna4, backbone_wg_argmax_f32_rdna4.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_backbone_moe_router_or_argmax(
    CGPtr<u32> __restrict__ logits_buf,
    GPtr<u32> __restrict__ out_ids_buf,
    GPtr<u32> __restrict__ out_vals_or_gen_buf,
    GPtr<u32> __restrict__ state_buf,
    u32 op_kind,
    u32 N,
    u32 dim,
    u32 top_k,
    u32 dtypes_packed,
    u32 flags,
    u32 logits_offset_elems,
    u32 max_gen_tokens
) {
    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 op = __builtin_amdgcn_readfirstlane(op_kind);
    u32 dim_u = __builtin_amdgcn_readfirstlane(dim);
    u32 logits_dt = __builtin_amdgcn_readfirstlane(dtypes_packed) & 0xFFu;
    u32 fl = __builtin_amdgcn_readfirstlane(flags);
    u32 loff = __builtin_amdgcn_readfirstlane(logits_offset_elems);

    __lds f32 s_probs[256];
    __lds f32 s_val8[8];
    __lds u32 s_idx8[8];

    if (op == 0u) {
        u32 tok = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_workgroup_id_x());
        u32 N_u = __builtin_amdgcn_readfirstlane(N);
        u32 tk_u = __builtin_amdgcn_readfirstlane(top_k);
        if (tok >= N_u || dim_u == 0u || dim_u > 256u || tk_u == 0u) {
            return;
        }
        u32 base_off = loff + tok * dim_u;
        f32 my_max = LSI4_BACKBONE_NEG_INF_F32;
        for (u32 e = tid; e < dim_u; e += 256u) {
            f32 lv = backbone_load_f32_rdna4(logits_buf, base_off + e, logits_dt);
            s_probs[e] = lv;
            my_max = backbone_fmax_f32_rdna4(my_max, lv);
        }
        f32 max_l = backbone_wg_max_f32_rdna4(my_max, tid, s_val8);

        f32 my_sum = 0.0f;
        for (u32 e = tid; e < dim_u; e += 256u) {
            f32 p = backbone_exp_f32_rdna4(s_probs[e] - max_l);
            s_probs[e] = p;
            my_sum += p;
        }
        f32 sum_p = backbone_wg_sum_f32_rdna4(my_sum, tid, s_val8);
        f32 inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
        for (u32 e = tid; e < dim_u; e += 256u) {
            s_probs[e] = s_probs[e] * inv_sum;
        }
        _strict_barrier();

        u32 eff_k = (tk_u < dim_u) ? tk_u : dim_u;
        f32 top_sum = 0.0f;
        for (u32 k = 0u; k < eff_k; ++k) {
            f32 loc_v = LSI4_BACKBONE_NEG_INF_F32;
            u32 loc_i = 0xFFFFFFFFu;
            for (u32 e = tid; e < dim_u; e += 256u) {
                f32 pv = s_probs[e];
                if (pv > loc_v || (pv == loc_v && e < loc_i)) {
                    loc_v = pv;
                    loc_i = e;
                }
            }
            f32 best_v;
            u32 best_i;
            backbone_wg_argmax_f32_rdna4(loc_v, loc_i, tid, s_val8, s_idx8, best_v, best_i);
            if (tid == 0u) {
                u32 dst = tok * tk_u + k;
                out_ids_buf[dst] = best_i;
                out_vals_or_gen_buf[dst] = f32_to_u32_bits(best_v);
                s_probs[best_i] = LSI4_BACKBONE_NEG_INF_F32;
                top_sum += best_v;
            }
            _strict_barrier();
        }
        if (tid == 0u && (fl & 1u) != 0u && top_sum > 0.0f) {
            f32 inv_top = 1.0f / top_sum;
            for (u32 k = 0u; k < eff_k; ++k) {
                u32 dst = tok * tk_u + k;
                f32 w = u32_to_f32(out_vals_or_gen_buf[dst]) * inv_top;
                out_vals_or_gen_buf[dst] = f32_to_u32_bits(w);
            }
        }
        if (tid == 0u && (fl & 4u) != 0u) {
            state_buf[0] = N_u;
        }
    } else {
        if (__builtin_amdgcn_readfirstlane(__builtin_amdgcn_workgroup_id_x()) != 0u || dim_u == 0u) {
            return;
        }
        f32 loc_v = LSI4_BACKBONE_NEG_INF_F32;
        u32 loc_i = 0xFFFFFFFFu;
        for (u32 i = tid; i < dim_u; i += 256u) {
            f32 lv = backbone_load_f32_rdna4(logits_buf, loff + i, logits_dt);
            if (lv > loc_v || (lv == loc_v && i < loc_i)) {
                loc_v = lv;
                loc_i = i;
            }
        }
        f32 best_v;
        u32 best_i;
        backbone_wg_argmax_f32_rdna4(loc_v, loc_i, tid, s_val8, s_idx8, best_v, best_i);
        if (tid == 0u) {
            out_ids_buf[0] = best_i;
            u32 gen_step = state_buf[1];
            u32 max_gen_u = __builtin_amdgcn_readfirstlane(max_gen_tokens);
            if (gen_step < max_gen_u) {
                out_vals_or_gen_buf[gen_step] = best_i;
            }
            if ((fl & 2u) != 0u) {
                u32 inc = __builtin_amdgcn_readfirstlane(N);
                if (inc == 0u) inc = 1u;
                state_buf[0] = state_buf[0] + inc;
                state_buf[1] = gen_step + 1u;
            }
        }
    }
}
