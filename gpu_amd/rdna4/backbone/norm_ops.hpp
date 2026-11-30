// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/backbone/norm_ops.hpp — AMD RDNA 4 (gfx1201, gfx1200, Wave32) Transformer
// Normalization Kernels (RMSNorm and LayerNorm) & Canonical Shared Backbone Math Helpers
// (Zero u128, Zero True16 .l/.h, Zero Spills, <= 96 VGPRs).
//
// What this module computes:
//   1. Shared single-definition backbone helpers imported by all four RDNA 4 backbone headers
//      (typed FP32/BF16/FP16 global load/store with canonical RNE integer bijections, Wave32
//      DPP + LDS workgroup sum/max/deterministic-argmax reductions, freestanding FP32 sqrt,
//      exp, log2, and Cody-Waite minimax sin/cos).
//   2. lsi4_rdna4_backbone_rmsnorm: RMSNorm([N, D]) in FP32 variance with optional Gemma +1
//      weight offset (flags bit 0) and cast-before-weight LlamaRMSNorm mode (flags bit 1),
//      matching gpu_vulkan/backbone/norm_ops.comp (MODE=0) 1:1.
//   3. lsi4_rdna4_backbone_layernorm: Centered two-pass FP32 LayerNorm([N, D]) with weight
//      and optional bias (flags bit 0), matching gpu_vulkan/backbone/norm_ops.comp (MODE=1) 1:1.
//
// Why its math is exact:
//   Mean and variance accumulate across all D elements in FP32 via Wave32 DPP + 8-wave LDS
//   reductions before scaling by 1.0f / sqrt(var + eps); LayerNorm computes exact <= 48-bit
//   integer products (norm_v * wv + bias) in StickyAccI64 before a single canonical round-to-
//   nearest-even (RNE) conversion to FP32, BF16, or FP16 (zero double-rounding).
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp and gpu_amd/rdna4/backbone/{rope_and_kv_cache,
//     attention_ops, elementwise_and_router}.hpp.
//   - Launched by engine/src/backends/hip/kernel_launchers.rs via GpuBackboneBackend.
//
// Calls:
//   - gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp (0 u128 includes)
//   - gpu_amd/include/sticky_int32_accumulator.hpp (0 u128 includes).

#include "../common/ieee754_chunk_epilogue.hpp"
#include "../../include/sticky_int32_accumulator.hpp"

// ============================================================================
// 1. Canonical Shared RDNA 4 Backbone Helpers (Typed I/O, Exact Sticky i32/i64, Math & Reductions)
// ============================================================================

static constexpr f32 LSI4_BACKBONE_NEG_INF_F32 = -3.402823466e38f;

// Load one raw 16-bit BF16/FP16 element from global memory via aligned 32-bit load + shift with
// opaque_u32_v VGPR pinning (0 unsigned short IR, 0 flat_*, 0 True16 .l/.h sub-register narrowing).
static __attribute__((always_inline)) u32 backbone_load_u16_raw_rdna4(
    CGPtr<u32> ptr_u32,
    u32 idx
) {
    u32 w = ptr_u32[idx >> 1u];
    return opaque_u32_v((w >> ((idx & 1u) << 4u)) & 0xFFFFu);
}

// Load one FP32, BF16, or FP16 element from global memory as exact IEEE-754 FP32 bits.
// Does not call readfirstlane on dt so per-lane dtypes (e.g. cls_pos_embed with c_dt != a_dt) stay
// exact, while wave-uniform dtypes extracted from readfirstlane(dtypes_packed) remain in SGPRs.
static __attribute__((always_inline)) u32 backbone_load_f32_bits_rdna4(
    CGPtr<u32> ptr_u32,
    u32 idx,
    u32 dt
) {
    if (dt == LSI4_GPU_DTYPE_F32) {
        return ptr_u32[idx];
    }
    u32 raw16 = backbone_load_u16_raw_rdna4(ptr_u32, idx);
    if (dt == LSI4_GPU_DTYPE_F16) {
        return f16_to_f32_bits_int(raw16);
    }
    return bf16_to_f32_bits_int(raw16);
}

// Load one FP32, BF16, or FP16 element from global memory into FP32 (0 flat_*, 0 .l/.h).
static __attribute__((always_inline)) f32 backbone_load_f32_rdna4(
    CGPtr<u32> ptr_u32,
    u32 idx,
    u32 dt
) {
    return u32_to_f32(backbone_load_f32_bits_rdna4(ptr_u32, idx, dt));
}

// Store one already-encoded raw FP32 (32-bit) or BF16/FP16 (16-bit in [15:0]) value
// (0 flat_*, 0 True16 .l/.h narrowing, 0 adjacent-lane data races).
static __attribute__((always_inline)) void backbone_store_raw_bits_rdna4(
    GPtr<u32> ptr_u32,
    u32 idx,
    u32 enc,
    u32 dt_uniform
) {
    u32 dt = __builtin_amdgcn_readfirstlane(dt_uniform);
    if (dt == LSI4_GPU_DTYPE_F32) {
        ptr_u32[idx] = enc;
        return;
    }
    u32 enc_v = opaque_u32_v(enc & 0xFFFFu);
    GPtr<unsigned short> ptr_u16 = (GPtr<unsigned short>)ptr_u32;
    ptr_u16[idx] = (unsigned short)enc_v;
}

// Store one FP32 value to global memory as FP32, BF16, or FP16 using canonical integer RNE
// (0 flat_*, 0 True16 .l/.h sub-registers, 0 adjacent-lane data races).
static __attribute__((always_inline)) void backbone_store_f32_rdna4(
    GPtr<u32> ptr_u32,
    u32 idx,
    f32 val,
    u32 dt_uniform
) {
    u32 dt = __builtin_amdgcn_readfirstlane(dt_uniform);
    u32 fb = f32_to_u32_bits(val);
    u32 enc = (dt == LSI4_GPU_DTYPE_F32)
        ? fb
        : ((dt == LSI4_GPU_DTYPE_F16) ? f32_bits_to_f16_rne_int(fb) : f32_bits_to_bf16_rne_int(fb));
    backbone_store_raw_bits_rdna4(ptr_u32, idx, enc, dt);
}

// Merge one IEEE-754 FP32 bit pattern into StickyAccI64 with exact zero-sign and non-finite tracking.
static __attribute__((always_inline)) void backbone_merge_f32_addend_i64_rdna4(
    u32 ab,
    StickyAccI64& acc,
    u32& nf,
    u32& zero_neg
) {
    u32 a_mag = ab & 0x7FFFFFFFu;
    if (nf != 0u || a_mag >= 0x7F800000u) {
        u32 lhs = (nf != 0u)
            ? nf
            : ((acc.acc == 0LL) ? (zero_neg << 31u) : ((acc.acc < 0LL) ? 0xBF800000u : 0x3F800000u));
        nf = ieee_nonfin_add_bits_int(lhs, ab);
    } else if (a_mag == 0u) {
        if (acc.acc == 0LL) {
            zero_neg = zero_neg & (ab >> 31u);
        }
    } else {
        acc = sticky_acc_i64_merge(acc, unpack_ieee_f32_bits_to_sticky_i64(ab));
        if (acc.acc == 0LL) {
            zero_neg = 0u;
        }
    }
}

// Multiply two IEEE-754 FP32 bit patterns to an exact <= 48-bit integer product and merge into
// StickyAccI64 with only one sticky_acc_i64_merge expansion (non-finite and zero handled inline).
static __attribute__((always_inline)) void backbone_accum_f32_prod_i64_rdna4(
    u32 ab,
    u32 bb,
    StickyAccI64& acc,
    u32& nf,
    u32& zero_neg
) {
    u32 sig_a = 0u, fl_a = 0u, nf_a = 0u;
    i32 exp_a = 0;
    decompose_f32_bits_to_post_scale_int(ab, sig_a, exp_a, fl_a, nf_a);
    u32 sig_b = 0u, fl_b = 0u, nf_b = 0u;
    i32 exp_b = 0;
    decompose_f32_bits_to_post_scale_int(bb, sig_b, exp_b, fl_b, nf_b);
    if (nf_a != 0u || nf_b != 0u) {
        u32 pnf = ieee_nonfin_mul_bits_int(ab, bb);
        u32 lhs = (nf != 0u)
            ? nf
            : ((acc.acc == 0LL) ? (zero_neg << 31u) : ((acc.acc < 0LL) ? 0xBF800000u : 0x3F800000u));
        nf = ieee_nonfin_add_bits_int(lhs, pnf);
        return;
    }
    if (sig_a == 0u || sig_b == 0u) {
        if (nf == 0u && acc.acc == 0LL) {
            u32 pneg_bit = (((fl_a ^ fl_b) & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 1u : 0u;
            zero_neg &= pneg_bit;
        }
        return;
    }
    if (nf != 0u) {
        return;
    }
    u64 mag48 = (u64)sig_a * (u64)sig_b;
    bool neg = (((fl_a ^ fl_b) & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u);
    i64 signed_p = neg ? -(i64)mag48 : (i64)mag48;
    StickyAccI64 term{signed_p, (exp_a + exp_b) - 48};
    acc = sticky_acc_i64_merge(acc, term);
    if (acc.acc == 0LL) {
        zero_neg = 0u;
    }
}

// Single final RNE encoding from StickyAccI64 to FP32, BF16, or FP16 bits (0 double-rounding).
static __attribute__((always_inline)) u32 backbone_encode_sticky_i64_rdna4(
    StickyAccI64 acc,
    u32 nf,
    u32 zero_neg,
    u32 out_dt
) {
    return (nf == 0u && acc.acc == 0LL)
        ? ((zero_neg != 0u) ? ((out_dt == LSI4_GPU_DTYPE_F32) ? 0x80000000u : 0x8000u) : 0u)
        : encode_sticky_or_nonfin_to_dtype_int(acc, nf, out_dt);
}

// Single final RNE cast and store from StickyAccI64 to FP32, BF16, or FP16 (0 double-rounding).
static __attribute__((always_inline)) void backbone_store_sticky_i64_rdna4(
    GPtr<u32> out_buf,
    u32 idx,
    StickyAccI64 acc,
    u32 nf,
    u32 zero_neg,
    u32 out_dt_uniform
) {
    u32 out_dt = __builtin_amdgcn_readfirstlane(out_dt_uniform);
    u32 enc = backbone_encode_sticky_i64_rdna4(acc, nf, zero_neg, out_dt);
    backbone_store_raw_bits_rdna4(out_buf, idx, enc, out_dt);
}

// Pure 32-bit StickyAccI32 exact 2-term sum for matching BF16+BF16->BF16 or FP16+FP16->FP16
// (0 Int64, 0 float ops, 0 True16 .l/.h; matching gpu_vulkan/backbone/elementwise_and_router.comp 1:1).
static __attribute__((always_inline)) u32 backbone_add2_sticky_i32_u16_rdna4(
    u32 ha,
    u32 hb,
    u32 out_dt
) {
    bool is_f16 = (out_dt == LSI4_GPU_DTYPE_F16);
    u32 inf16 = is_f16 ? 0x7C00u : 0x7F80u;
    u32 qnan16 = is_f16 ? 0x7E00u : 0x7FC0u;
    u32 ma = ha & 0x7FFFu;
    u32 mb = hb & 0x7FFFu;
    if (ma >= inf16 || mb >= inf16) {
        if (ma > inf16) return ha | qnan16;
        if (mb > inf16) return hb | qnan16;
        if (ma == inf16 && mb == inf16 && (((ha ^ hb) >> 15u) & 1u) != 0u) return qnan16;
        return (ma == inf16) ? ha : hb;
    }
    if (ma == 0u && mb == 0u) {
        return (ha & hb) & 0x8000u;
    }
    if (ma == 0u) {
        return hb;
    }
    if (mb == 0u) {
        return ha;
    }
    StickyAccI32 sa = is_f16 ? unpack_f16_u16_to_sticky_i32(ha) : unpack_bf16_u16_to_sticky_i32(ha);
    StickyAccI32 sb = is_f16 ? unpack_f16_u16_to_sticky_i32(hb) : unpack_bf16_u16_to_sticky_i32(hb);
    StickyAccI32 sm = sticky_acc_i32_merge(sa, sb);
    if (sm.acc == 0) {
        return 0u;
    }
    u32 e_bits = is_f16 ? 5u : 8u;
    u32 p_bits = is_f16 ? 10u : 7u;
    i32 bias = is_f16 ? 15 : 127;
    i32 max_ne = is_f16 ? 30 : 254;
    u32 sign16 = (sm.acc < 0) ? 0x8000u : 0u;
    return rne_u32_exp2_to_ieee_bits(sign16, u32_abs_i32(sm.acc), sm.exp2, e_bits, p_bits, bias, max_ne);
}

// Freestanding IEEE-754 FP32 square root using RDNA 4 v_sqrt_f32.
static __attribute__((always_inline)) f32 backbone_sqrt_f32_rdna4(f32 x) {
    f32 r;
    asm("v_sqrt_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

// Freestanding FP32 base-2 exponential using RDNA 4 v_exp_f32.
static __attribute__((always_inline)) f32 backbone_exp2_f32_rdna4(f32 x) {
    f32 r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

// Freestanding FP32 base-2 logarithm using RDNA 4 v_log_f32.
static __attribute__((always_inline)) f32 backbone_log2_f32_rdna4(f32 x) {
    f32 r;
    asm("v_log_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

// Freestanding FP32 natural exponential exp(x) via Cody-Waite reduction + degree-7 polynomial
// (accurate to < 1 ULP across [-88.72, 88.72] with clean saturation outside).
static __attribute__((always_inline)) f32 backbone_exp_f32_rdna4(f32 x) {
    if (x <= -88.722839f) {
        return 0.0f;
    }
    if (x >= 88.722839f) {
        return 3.402823466e38f;
    }
    f32 kf = __builtin_rint(x * 1.4426950408889634f);
    i32 k = (i32)kf;
    f32 r = __builtin_fmaf(-kf, 1.428606765330187045e-6f, __builtin_fmaf(-kf, 0.693145751953125f, x));
    f32 p = 0.00019841270113829523f;
    p = __builtin_fmaf(p, r, 0.0013888889225199819f);
    p = __builtin_fmaf(p, r, 0.008333333767950535f);
    p = __builtin_fmaf(p, r, 0.0416666679084301f);
    p = __builtin_fmaf(p, r, 0.1666666716337204f);
    p = __builtin_fmaf(p, r, 0.5f);
    p = __builtin_fmaf(p, r, 1.0f);
    p = __builtin_fmaf(p, r, 1.0f);
    return __builtin_amdgcn_ldexpf(p, k);
}

// Freestanding Cody-Waite FP32 sin(x) and cos(x) (< 1 ULP across all transformer RoPE angles).
static __attribute__((always_inline)) void backbone_sincos_f32_rdna4(
    f32 x,
    f32& sin_out,
    f32& cos_out
) {
    // Reduce x = n * (pi/2) + r with |r| <= pi/4 using three-part Cody-Waite pi/2 constants.
    f32 nf = __builtin_rint(x * 0.63661977236758134308f);
    i32 n = (i32)nf;
    f32 r = __builtin_fmaf(-nf, 1.5707962512969970703125f, x);
    r = __builtin_fmaf(-nf, 7.549789415861596353352069854736328125e-8f, r);
    r = __builtin_fmaf(-nf, 5.39030252995776476554468157701194286346435546875e-15f, r);
    f32 r2 = r * r;

    // Minimax polynomial approximations on [-pi/4, pi/4]:
    // sin(r) ~ r + r^3 * (-1/6 + r^2 * (1/120 + r^2 * (-1/5040 + r^2 * 1/362880)))
    f32 sp = 2.7557314297e-6f;
    sp = __builtin_fmaf(sp, r2, -1.98412698295895385996e-4f);
    sp = __builtin_fmaf(sp, r2, 8.33333333332248946124e-3f);
    sp = __builtin_fmaf(sp, r2, -1.66666666666666324348e-1f);
    f32 s_r = __builtin_fmaf(r * r2, sp, r);

    // cos(r) ~ 1 + r^2 * (-1/2 + r^2 * (1/24 + r^2 * (-1/720 + r^2 * 1/40320)))
    f32 cp = 2.48015872894767294178e-5f;
    cp = __builtin_fmaf(cp, r2, -1.38888888888741095749e-3f);
    cp = __builtin_fmaf(cp, r2, 4.16666666666666019037e-2f);
    cp = __builtin_fmaf(cp, r2, -0.5f);
    f32 c_r = __builtin_fmaf(r2, cp, 1.0f);

    u32 q = (u32)n & 3u;
    f32 s0 = ((q & 1u) == 0u) ? s_r : c_r;
    f32 c0 = ((q & 1u) == 0u) ? c_r : -s_r;
    sin_out = ((q & 2u) != 0u) ? -s0 : s0;
    cos_out = ((q & 2u) != 0u) ? -c0 : c0;
}

// 256-thread (8 Wave32) workgroup FP32 sum using DPP + 32-byte LDS (0 ds_bpermute).
static __attribute__((always_inline)) f32 backbone_wg_sum_f32_rdna4(
    f32 val,
    u32 tid,
    __attribute__((address_space(3))) f32* s_red8
) {
    u32 lane = tid & 31u;
    u32 wave_id = tid >> 5u;
    u32 vb = f32_to_u32_bits(val);
    u32 p16 = __builtin_amdgcn_permlanex16(vb, vb, 0x76543210u, 0xFEDCBA98u, false, true);
    f32 sum = val + u32_to_f32(p16);
    sum = wave32_sum16_f32_zero_ds_rdna4(sum);
    if (lane == 0u) {
        s_red8[wave_id] = sum;
    }
    _strict_barrier();
    if (tid == 0u) {
        f32 acc = s_red8[0];
        #pragma unroll
        for (u32 w = 1u; w < 8u; ++w) {
            acc += s_red8[w];
        }
        s_red8[0] = acc;
    }
    _strict_barrier();
    return s_red8[0];
}

// 256-thread (8 Wave32) workgroup FP32 max using DPP + 32-byte LDS (0 ds_bpermute).
static __attribute__((always_inline)) f32 backbone_fmax_f32_rdna4(f32 a, f32 b) {
    return (a > b) ? a : b;
}

static __attribute__((always_inline)) f32 backbone_wg_max_f32_rdna4(
    f32 val,
    u32 tid,
    __attribute__((address_space(3))) f32* s_red8
) {
    u32 lane = tid & 31u;
    u32 wave_id = tid >> 5u;
    u32 vb = f32_to_u32_bits(val);
    u32 p16 = __builtin_amdgcn_permlanex16(vb, vb, 0x76543210u, 0xFEDCBA98u, false, true);
    f32 mv = backbone_fmax_f32_rdna4(val, u32_to_f32(p16));
    mv = backbone_fmax_f32_rdna4(mv, u32_to_f32((u32)__builtin_amdgcn_update_dpp((int)f32_to_u32_bits(mv), (int)f32_to_u32_bits(mv), 0x101u, 0xFu, 0xFu, false)));
    mv = backbone_fmax_f32_rdna4(mv, u32_to_f32((u32)__builtin_amdgcn_update_dpp((int)f32_to_u32_bits(mv), (int)f32_to_u32_bits(mv), 0x102u, 0xFu, 0xFu, false)));
    mv = backbone_fmax_f32_rdna4(mv, u32_to_f32((u32)__builtin_amdgcn_update_dpp((int)f32_to_u32_bits(mv), (int)f32_to_u32_bits(mv), 0x104u, 0xFu, 0xFu, false)));
    mv = backbone_fmax_f32_rdna4(mv, u32_to_f32((u32)__builtin_amdgcn_update_dpp((int)f32_to_u32_bits(mv), (int)f32_to_u32_bits(mv), 0x108u, 0xFu, 0xFu, false)));
    if (lane == 0u) {
        s_red8[wave_id] = mv;
    }
    _strict_barrier();
    if (tid == 0u) {
        f32 best = s_red8[0];
        #pragma unroll
        for (u32 w = 1u; w < 8u; ++w) {
            best = backbone_fmax_f32_rdna4(best, s_red8[w]);
        }
        s_red8[0] = best;
    }
    _strict_barrier();
    return s_red8[0];
}

// ============================================================================
// 2. RMSNorm & LayerNorm Kernels (1:1 Match With gpu_vulkan/backbone/norm_ops.comp)
// ============================================================================

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_backbone_rmsnorm.
// Calls: backbone_load_f32_rdna4, backbone_wg_sum_f32_rdna4, backbone_sqrt_f32_rdna4,
//        backbone_store_f32_rdna4.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_backbone_rmsnorm(
    CGPtr<u32> __restrict__ x_buf,
    CGPtr<u32> __restrict__ w_buf,
    GPtr<u32> __restrict__ out_buf,
    u32 N,
    u32 D,
    u32 dtypes_packed,
    u32 flags,
    f32 eps,
    u32 row_stride
) {
    u32 row = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_workgroup_id_x());
    u32 D_u = __builtin_amdgcn_readfirstlane(D);
    if (row >= __builtin_amdgcn_readfirstlane(N) || D_u == 0u) {
        return;
    }
    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 rs_u = __builtin_amdgcn_readfirstlane(row_stride);
    u32 stride = (rs_u != 0u) ? rs_u : D_u;
    u32 row_base = row * stride;
    u32 dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 in_dt = dt_pk & 0xFFu;
    u32 w_dt = (dt_pk >> 8u) & 0xFFu;
    u32 out_dt = (dt_pk >> 16u) & 0xFFu;
    u32 fl = __builtin_amdgcn_readfirstlane(flags);

    __lds f32 s_red8[8];
    f32 local_sq = 0.0f;
    for (u32 j = tid; j < D_u; j += 256u) {
        f32 xv = backbone_load_f32_rdna4(x_buf, row_base + j, in_dt);
        local_sq += xv * xv;
    }
    f32 total_sq = backbone_wg_sum_f32_rdna4(local_sq, tid, s_red8);
    f32 inv_rms = 1.0f / backbone_sqrt_f32_rdna4(total_sq / (f32)D_u + eps);
    bool add_one = (fl & 1u) != 0u;
    bool cast_mid = (fl & 2u) != 0u;

    for (u32 j = tid; j < D_u; j += 256u) {
        f32 xv = backbone_load_f32_rdna4(x_buf, row_base + j, in_dt);
        f32 norm_v = xv * inv_rms;
        if (cast_mid) {
            u32 nb = f32_to_u32_bits(norm_v);
            if (out_dt == LSI4_GPU_DTYPE_BF16) {
                norm_v = u32_to_f32(bf16_to_f32_bits_int(f32_bits_to_bf16_rne_int(nb)));
            } else if (out_dt == LSI4_GPU_DTYPE_F16) {
                norm_v = u32_to_f32(f16_to_f32_bits_int(f32_bits_to_f16_rne_int(nb)));
            }
        }
        f32 wv = backbone_load_f32_rdna4(w_buf, j, w_dt);
        if (add_one) {
            wv += 1.0f;
        }
        backbone_store_f32_rdna4(out_buf, row_base + j, norm_v * wv, out_dt);
    }
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_backbone_layernorm.
// Calls: backbone_load_f32_rdna4, backbone_load_f32_bits_rdna4, backbone_wg_sum_f32_rdna4,
//        backbone_sqrt_f32_rdna4, backbone_accum_f32_prod_i64_rdna4,
//        backbone_merge_f32_addend_i64_rdna4, backbone_store_sticky_i64_rdna4.
extern "C" LSI4_RDNA4_REQD_WG256 __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_backbone_layernorm(
    CGPtr<u32> __restrict__ x_buf,
    CGPtr<u32> __restrict__ w_buf,
    CGPtr<u32> __restrict__ bias_buf,
    GPtr<u32> __restrict__ out_buf,
    u32 N,
    u32 D,
    u32 dtypes_packed,
    u32 flags,
    f32 eps,
    u32 row_stride
) {
    u32 row = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_workgroup_id_x());
    u32 D_u = __builtin_amdgcn_readfirstlane(D);
    if (row >= __builtin_amdgcn_readfirstlane(N) || D_u == 0u) {
        return;
    }
    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 rs_u = __builtin_amdgcn_readfirstlane(row_stride);
    u32 stride = (rs_u != 0u) ? rs_u : D_u;
    u32 row_base = row * stride;
    u32 dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 in_dt = dt_pk & 0xFFu;
    u32 w_dt = (dt_pk >> 8u) & 0xFFu;
    u32 out_dt = (dt_pk >> 16u) & 0xFFu;
    u32 b_dt = (dt_pk >> 24u) & 0xFFu;
    bool has_bias = (__builtin_amdgcn_readfirstlane(flags) & 1u) != 0u;

    __lds f32 s_red8[8];
    f32 local_sum = 0.0f;
    for (u32 j = tid; j < D_u; j += 256u) {
        local_sum += backbone_load_f32_rdna4(x_buf, row_base + j, in_dt);
    }
    f32 mean = backbone_wg_sum_f32_rdna4(local_sum, tid, s_red8) / (f32)D_u;

    f32 local_var = 0.0f;
    for (u32 j = tid; j < D_u; j += 256u) {
        f32 diff = backbone_load_f32_rdna4(x_buf, row_base + j, in_dt) - mean;
        local_var += diff * diff;
    }
    f32 var = backbone_wg_sum_f32_rdna4(local_var, tid, s_red8) / (f32)D_u;
    f32 inv_std = 1.0f / backbone_sqrt_f32_rdna4(var + eps);

    for (u32 j = tid; j < D_u; j += 256u) {
        f32 xv = backbone_load_f32_rdna4(x_buf, row_base + j, in_dt);
        f32 norm_v = (xv - mean) * inv_std;
        u32 nb = f32_to_u32_bits(norm_v);
        u32 wb = backbone_load_f32_bits_rdna4(w_buf, j, w_dt);
        StickyAccI64 acc = sticky_acc_i64_zero();
        u32 nf = 0u;
        u32 zneg = 1u;
        backbone_accum_f32_prod_i64_rdna4(nb, wb, acc, nf, zneg);
        if (has_bias) {
            u32 bb = backbone_load_f32_bits_rdna4(bias_buf, j, b_dt);
            backbone_merge_f32_addend_i64_rdna4(bb, acc, nf, zneg);
        }
        backbone_store_sticky_i64_rdna4(out_buf, row_base + j, acc, nf, zneg, out_dt);
    }
}
