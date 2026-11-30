// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/epilogue/activation_integer_slicer.hpp — Stage 1 (RDNA 4 Wave32): Pure-Integer
// Online Orthogonal Activation Transform (H_64 / K_16) & Dtype-Matched Barrel-Shift Activation
// Slicer Entrypoints (lsi4_h64_quant_act_tiles, lsi4_h64_act_transform_f32).
//
// What this module computes:
//   Unpacks BF16, FP16, FP32, FP8 (E4M3, E5M2), UE4M3, INT8, UINT8, NVFP4, INT4, and UINT4
//   activations in pure 32-bit integer arithmetic, applies optional 64-point Walsh-Hadamard or
//   16-point Kronecker butterflies, and slices activations into exact INT8, BFP16, or BFP24
//   Matrix-Core tile records (plus signed 16-element sums sum_x16[0..3]).
//
// Why its math is exact:
//   Summing the exact sliced integer activations q_x in i32 satisfies dot(w - izp, q_x) ==
//   dot(w, q_x) - izp * sum_x16 in Z with zero float non-associativity, while 26-bit sticky
//   significand alignment guarantees single-step ties-to-even rounding exactness.
//
// Used by:
//   - Included first by gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Entrypoints launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/linear_executor.rs.
//
// Calls:
//   - Shared primitives in gpu_amd/rdna4/common/raw_act_loaders.hpp.

#include "../common/raw_act_loaders.hpp"

// Pack one 64-element Wave32 activation block (in0 at k=lane, in1 at k=lane+32) into a 112-word
// (448-byte) RDNA 4 Matrix-Core activation tile record rec using 100% pure integer arithmetic.
static __attribute__((always_inline)) void pack_act_tile_record_rdna4_int(
    u32* rec,
    Rdna4SliceLaneInt in0,
    Rdna4SliceLaneInt in1,
    u32 lane,
    u32 k16_anchor,
    u32 view_mask,
    u32 prec_tier,
    bool direct_exact_i8,
    i32 direct_exp_x8,
    i32 e_quantum_min,
    bool single_tok,
    i32* s_q24
) {
    pack_act_tile_record_rdna4_int_impl<true>(
        rec, in0, in1, lane, k16_anchor, view_mask, prec_tier,
        direct_exact_i8, direct_exp_x8, e_quantum_min, single_tok, s_q24);
}

// Single-launch dual-output Wave32 pure-integer online orthogonal rotation + dtype-matched
// (INT8 / BFP16 / BFP24) integer activation tile slicer.
// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_h64_quant_act_tiles.
// Calls: unpack_act_elem_dyadic_int, wave32_transform_dyadic_pair_int, pack_act_tile_record_rdna4_int.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 128)))
void lsi4_h64_quant_act_tiles(
    const u32* __restrict__ x_in_u32,
    const u32* __restrict__ perm_k_u32,
    const u32* __restrict__ sign_mask_u32,
    u64 sign_seed_u64,
    u32* __restrict__ out_act_nat_tiles_u32,
    u32* __restrict__ out_act_h64_tiles_u32,
    f32* __restrict__ out_x_f32,
    f32 input_scale_inv,
    u32 N_tokens,
    u32 K,
    u32 act_dtype,
    u32 transform_kind
) {
    __lds i32 s_q24_all[4][68];

    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 wave_id = tid >> 5u;
    u32 lane = tid & 31u;
    u32 blk64 = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    u32 tok = __builtin_amdgcn_workgroup_id_y();
    u32 num_b64 = (K + 63u) >> 6u;
    if (tok >= N_tokens || blk64 >= num_b64) {
        return;
    }

    i32* s_q24 = s_q24_all[wave_id];
    u32 rec_off = (tok * num_b64 + blk64) * ACT_TILE_U32_STRIDE;
    u32 k0 = blk64 * 64u + lane;
    u32 k1 = k0 + 32u;

    u32 src_k0 = (perm_k_u32 != nullptr && k0 < K) ? perm_k_u32[k0] : k0;
    u32 src_k1 = (perm_k_u32 != nullptr && k1 < K) ? perm_k_u32[k1] : k1;
    bool valid0 = (k0 < K && src_k0 < K);
    bool valid1 = (k1 < K && src_k1 < K);

    u32 scale_bits = f32_to_u32_bits(input_scale_inv);
    bool scale_is_unit = (scale_bits == 0x3F800000u);

    ActDyadicElem el0 = valid0
        ? scale_act_dyadic_elem_int(unpack_act_elem_dyadic_int(x_in_u32, tok * K + src_k0, act_dtype), scale_bits)
        : act_dyadic_zero();
    ActDyadicElem el1 = valid1
        ? scale_act_dyadic_elem_int(unpack_act_elem_dyadic_int(x_in_u32, tok * K + src_k1, act_dtype), scale_bits)
        : act_dyadic_zero();

    u32 k16_anchor = (transform_kind >> 8u) & 1u;
    u32 nat_views = (transform_kind >> 9u) & 3u;
    if (nat_views == 0u) nat_views = LSI4_GPU_ACT_VIEW_BOTH;
    u32 h64_views = (transform_kind >> 11u) & 3u;
    if (h64_views == 0u) h64_views = LSI4_GPU_ACT_VIEW_BOTH;
    bool single_tok = (N_tokens == 1u);
    u32 tk = transform_kind & LSI4_GPU_TRANSFORM_KIND_MASK;
    i32 base_qmin = scale_is_unit ? min_subnormal_quantum_exp_for_dtype(act_dtype) : -149;

    bool need_rot_eval = (out_act_h64_tiles_u32 != nullptr || out_x_f32 != nullptr);
    bool is_rot = (tk != LSI4_GPU_TRANSFORM_NONE);
    i32 direct_exp8 = (act_dtype == LSI4_GPU_DTYPE_NVFP4) ? -1 : 0;

    bool nat_direct_i8 = false;
    u32 nat_tier = select_rdna4_act_prec_tier(act_dtype, transform_kind, false, scale_is_unit, nat_direct_i8);
    i32 di0_base = (nat_direct_i8 && valid0) ? unpack_discrete_act_i8_val(x_in_u32, tok * K + src_k0, act_dtype) : 0;
    i32 di1_base = (nat_direct_i8 && valid1) ? unpack_discrete_act_i8_val(x_in_u32, tok * K + src_k1, act_dtype) : 0;

    Rdna4SliceLaneInt rot_in0 = rdna4_slice_lane_from_dyadic(el0, di0_base);
    Rdna4SliceLaneInt rot_in1 = rdna4_slice_lane_from_dyadic(el1, di1_base);
    i32 rot_qmin = base_qmin;

    if (need_rot_eval) {
        u32 out0_f32_bits = 0u;
        u32 out1_f32_bits = 0u;
        if (is_rot) {
            ActDyadicElem r0 = el0;
            ActDyadicElem r1 = el1;
            if (k0 < K && r0.sig24 != 0u && sign_flip_bit(sign_mask_u32, sign_seed_u64, k0) != 0u) {
                r0.sign ^= 1u;
            }
            if (k1 < K && r1.sig24 != 0u && sign_flip_bit(sign_mask_u32, sign_seed_u64, k1) != 0u) {
                r1.sign ^= 1u;
            }
            StickyAccI64 sa0, sa1;
            u32 nf0 = 0u, nf1 = 0u;
            wave32_transform_dyadic_pair_int(r0, r1, lane, tk, false, sa0, sa1, nf0, nf1);
            rot_in0 = rdna4_slice_lane_from_sticky_i64(sa0, nf0);
            rot_in1 = rdna4_slice_lane_from_sticky_i64(sa1, nf1);
            rot_qmin = base_qmin - ((tk == LSI4_GPU_TRANSFORM_KRONECKER16_C4X4) ? 2 : 3);
            if (rot_qmin < -149) rot_qmin = -149;
            if (out_x_f32 != nullptr) {
                out0_f32_bits = (nf0 != 0u) ? 0x7FC00000u : rne_sticky_i64_to_f32_bits(sa0);
                out1_f32_bits = (nf1 != 0u) ? 0x7FC00000u : rne_sticky_i64_to_f32_bits(sa1);
            }
        } else if (out_x_f32 != nullptr) {
            out0_f32_bits = (el0.nonfin != 0u) ? 0x7FC00000u
                : rne_u64_exp2_to_ieee_bits(el0.sign << 31u, (u64)el0.sig24, el0.exp_top - 23, 8u, 23u, 127, 254);
            out1_f32_bits = (el1.nonfin != 0u) ? 0x7FC00000u
                : rne_u64_exp2_to_ieee_bits(el1.sign << 31u, (u64)el1.sig24, el1.exp_top - 23, 8u, 23u, 127, 254);
        }
        if (out_x_f32 != nullptr) {
            u32* out_x_u32 = (u32*)out_x_f32;
            u32 k_stride = num_b64 * 64u;
            out_x_u32[tok * k_stride + k0] = out0_f32_bits;
            out_x_u32[tok * k_stride + k1] = out1_f32_bits;
        }
    }

    bool h64_direct_i8 = false;
    u32 h64_tier = select_rdna4_act_prec_tier(act_dtype, transform_kind, is_rot, scale_is_unit, h64_direct_i8);

    // Emit pack_act_tile_record_rdna4_int once across natural (pass=0) and rotated (pass=1) outputs
    // to keep instruction-cache footprint compact (< 16 KB .text).
    #pragma unroll
    for (u32 pass = 0u; pass < 2u; ++pass) {
        u32* dst_tiles = (pass == 0u) ? out_act_nat_tiles_u32 : out_act_h64_tiles_u32;
        if (dst_tiles == nullptr) {
            continue;
        }
        if (pass == 1u && out_act_nat_tiles_u32 != nullptr) {
            _wave32_lds_fence();
        }
        Rdna4SliceLaneInt p_in0 = (pass == 0u) ? rdna4_slice_lane_from_dyadic(el0, di0_base) : rot_in0;
        Rdna4SliceLaneInt p_in1 = (pass == 0u) ? rdna4_slice_lane_from_dyadic(el1, di1_base) : rot_in1;
        u32 p_anchor = (pass == 0u) ? k16_anchor : 0u;
        u32 p_views = (pass == 0u) ? nat_views : h64_views;
        u32 p_tier = (pass == 0u) ? nat_tier : h64_tier;
        bool p_di8 = (pass == 0u) ? nat_direct_i8 : h64_direct_i8;
        i32 p_qmin = (pass == 0u) ? base_qmin : rot_qmin;
        pack_act_tile_record_rdna4_int(
            dst_tiles + rec_off,
            p_in0,
            p_in1,
            lane,
            p_anchor,
            p_views,
            p_tier,
            p_di8,
            direct_exp8,
            p_qmin,
            single_tok,
            s_q24
        );
    }
}

// Standalone Wave32 pure-integer online 64-point Walsh-Hadamard / 16-point Kronecker activation
// transform writing IEEE-754 FP32 bit patterns via single-step integer RNE (zero float math).
// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_h64_act_transform_f32.
// Calls: unpack_act_elem_dyadic_int, wave32_transform_dyadic_pair_int, rne_sticky_i64_to_f32_bits.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_h64_act_transform_f32(
    const u32* __restrict__ x_in_u32,
    const u32* __restrict__ sign_mask_u32,
    u64 sign_seed_u64,
    f32* __restrict__ out_f32,
    u32 N_tokens,
    u32 K,
    u32 K_out_stride,
    u32 act_dtype,
    u32 transform_kind
) {
    u32 blk64 = __builtin_amdgcn_workgroup_id_x();
    u32 tok = __builtin_amdgcn_workgroup_id_y();
    u32 lane = __builtin_amdgcn_workitem_id_x();
    if (tok >= N_tokens) {
        return;
    }

    u32 k0 = blk64 * 64u + lane;
    u32 k1 = k0 + 32u;
    ActDyadicElem e0 = (k0 < K) ? unpack_act_elem_dyadic_int(x_in_u32, tok * K + k0, act_dtype) : act_dyadic_zero();
    ActDyadicElem e1 = (k1 < K) ? unpack_act_elem_dyadic_int(x_in_u32, tok * K + k1, act_dtype) : act_dyadic_zero();

    u32 tk = transform_kind & LSI4_GPU_TRANSFORM_KIND_MASK;
    u32 out0_bits = 0u;
    u32 out1_bits = 0u;
    if (tk != LSI4_GPU_TRANSFORM_NONE) {
        if (k0 < K && e0.sig24 != 0u && sign_flip_bit(sign_mask_u32, sign_seed_u64, k0) != 0u) {
            e0.sign ^= 1u;
        }
        if (k1 < K && e1.sig24 != 0u && sign_flip_bit(sign_mask_u32, sign_seed_u64, k1) != 0u) {
            e1.sign ^= 1u;
        }
        StickyAccI64 sa0, sa1;
        u32 nf0 = 0u, nf1 = 0u;
        wave32_transform_dyadic_pair_int(e0, e1, lane, tk, false, sa0, sa1, nf0, nf1);
        out0_bits = (nf0 != 0u) ? 0x7FC00000u : rne_sticky_i64_to_f32_bits(sa0);
        out1_bits = (nf1 != 0u) ? 0x7FC00000u : rne_sticky_i64_to_f32_bits(sa1);
    } else {
        out0_bits = (k0 < K) ? load_act_any_dtype_f32_bits_int(x_in_u32, tok * K + k0, act_dtype) : 0u;
        out1_bits = (k1 < K) ? load_act_any_dtype_f32_bits_int(x_in_u32, tok * K + k1, act_dtype) : 0u;
    }

    u32* out_u32 = (u32*)out_f32;
    if (k0 < K_out_stride) out_u32[tok * K_out_stride + k0] = out0_bits;
    if (k1 < K_out_stride) out_u32[tok * K_out_stride + k1] = out1_bits;
}
