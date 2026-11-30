// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/epilogue/dequant_and_scratch_unpack.hpp — Single-Purpose RDNA 4 (gfx1201, gfx1200,
// Wave32) Auxiliary Raw & Multi-Tier FP32 Dequantizers, Compressed Sparse Row Outlier Patch, and
// Bounded Scratch Unpacker Entrypoints.
//
// What this module computes:
//   Provides the four auxiliary RDNA 4 decompression, outlier-patch, and bounded-scratch kernels:
//     1. lsi4_rdna4_dequant_raw_to_f32: Pure-integer IEEE-754 FP32 dequantizer for raw float,
//        INT8/UINT8, INT4/UINT4/GPTQ, NVFP4, and NF4 weights and activations.
//     2. lsi4_rdna4_dequant_tier_to_f32: Pure-integer IEEE-754 FP32 dequantizer for dual-INT4
//        sub-blocks, 2:4 sparse INT4 tiles, standalone SwiGLU, and MoE natural CSR sticky merges.
//     3. lsi4_csr_patch_gemm_f32: Standalone Tier-6 Compressed Sparse Row outlier patch GEMM.
//     4. lsi4_v3_unpack_to_scratch: Bounded on-stream swizzled-tile / block-64 unpacker into
//        reusable BF16, FP16, or FP32 scratch buffers (lsi4_dequant_desc and --disable-* casts).
//
// Why its math is exact:
//   All raw and tiered element dequantizers evaluate exact integer IEEE-754 FP32 bit bijections
//   from gpu_amd/include/integer_float_bijections.hpp with zero hardware division/reciprocal
//   hazards, while lsi4_v3_unpack_to_scratch applies exact inverse 64-point Walsh-Hadamard
//   transforms, companion scales/zero-points, and natural/rotated CSR outlier strips before a
//   single final ties-to-even output cast.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp immediately after rdna4/moe/moe_dyadic_strict_fallback.hpp.
//   - Entrypoints launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/{linear_executor, moe_executor}.rs.
//
// Calls:
//   - Shared primitives in gpu_amd/include/{integer_float_bijections, inline_outlier_strip,
//     walsh_hadamard_integer, common_types}.hpp and gpu_amd/rdna4/moe/moe_dyadic_strict_fallback.hpp.

#include "../../include/inline_outlier_strip.hpp"
#include "../moe/moe_dyadic_strict_fallback.hpp"

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_any_{float,int_fp4}_gemm_f32.
// Calls: eval_scaled_float_weight_f32_bits_int, eval_scaled_int_fp4_weight_f32_bits_int,
//   load_act_any_dtype_f32_bits_int, ieee_f32_add_bits_int.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_dequant_raw_to_f32(
    CGPtr<u32> __restrict__ w_u32,
    CGPtr<u32> __restrict__ scale_u32,
    CGPtr<u32> __restrict__ aux0_u32,
    CGPtr<u32> __restrict__ g_idx_u32,
    CGPtr<u32> __restrict__ block_tiers_pk,
    GPtr<u32> __restrict__ out_f32_u32,
    f32 tensor_scale_s2,
    u32 row_offset,
    u32 rows,
    u32 m_total,
    u32 cols,
    u32 dtypes_packed,
    u32 scale_cfg,
    u32 group_size,
    u32 scale_cols
) {
    u32 rg = __builtin_amdgcn_workgroup_id_y();
    u32 kg = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (rg >= rows || kg >= cols) {
        return;
    }

    u32 w_dt = __builtin_amdgcn_readfirstlane(dtypes_packed & 0xFFu);
    u32 sc_dt = __builtin_amdgcn_readfirstlane((dtypes_packed >> 8u) & 0xFFu);
    u32 zero_dt = __builtin_amdgcn_readfirstlane((dtypes_packed >> 16u) & 0xFFu);
    u32 op_mode = __builtin_amdgcn_readfirstlane((dtypes_packed >> 24u) & 0xFFu);

    u32 sc_mode = __builtin_amdgcn_readfirstlane(scale_cfg & 0xFFu);
    u32 active_tier = __builtin_amdgcn_readfirstlane((scale_cfg >> 8u) & 0xFFu);
    u32 gs = __builtin_amdgcn_readfirstlane(group_size);
    if (gs == 0u) gs = 16u;

    u32 dst_local = rg * cols + kg;
    if (op_mode == 5u) {
        u32 dst_strided = rg * m_total + row_offset + kg;
        out_f32_u32[dst_strided] = ieee_f32_add_bits_int(out_f32_u32[dst_strided], aux0_u32[dst_local]);
        return;
    }
    u32 rg_g = row_offset + rg;
    if (op_mode == 4u) {
        out_f32_u32[dst_local] = load_act_any_dtype_f32_bits_int(w_u32, rg_g * cols + kg, w_dt);
        return;
    }

    u32 num_blks16 = (cols + 15u) >> 4u;
    u32 out_bits = (op_mode == 0u)
        ? eval_scaled_float_weight_f32_bits_int(
            w_u32, scale_u32, block_tiers_pk, tensor_scale_s2,
            rg_g, kg, m_total, cols, num_blks16, w_dt, sc_dt, sc_mode, gs, scale_cols, active_tier)
        : eval_scaled_int_fp4_weight_f32_bits_int(
            w_u32, scale_u32, aux0_u32, g_idx_u32, block_tiers_pk, tensor_scale_s2,
            rg_g, kg, cols, num_blks16, w_dt, sc_dt, zero_dt, sc_mode, gs, scale_cols, active_tier);
    out_f32_u32[dst_local] = out_bits;
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_any_{dual_int4,t1_sparse_int4}_gemm_f32
//   and engine/src/runtime/moe_executor.rs::launch_moe_nat_csr_merge_hip.
// Calls: merge_moe_nat_csr_sticky_row_g_rdna4, eval_swiglu_rounded_f32_bits_rdna4,
//   eval_dual_int4_tier_weight_f32_bits_int, block_matches_tier, extract_pair_nibbles.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_dequant_tier_to_f32(
    CGPtr<u32> __restrict__ w_u32,
    CGPtr<u32> __restrict__ scale_u32,
    CGPtr<u32> __restrict__ aux0_u32,
    CGPtr<u32> __restrict__ block_tiers_pk,
    GPtr<u32> __restrict__ out_f32_u32,
    f32 tensor_scale_s2,
    u32 row_offset,
    u32 rows,
    u32 cols,
    u32 dtypes_packed,
    u32 active_tier
) {
    u32 rg = __builtin_amdgcn_workgroup_id_y();
    u32 kg = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (rg >= rows || kg >= cols) {
        return;
    }

    u32 sc_dt = __builtin_amdgcn_readfirstlane((dtypes_packed >> 8u) & 0xFFu);
    u32 variant = __builtin_amdgcn_readfirstlane((dtypes_packed >> 16u) & 0xFFu);
    u32 op_mode = __builtin_amdgcn_readfirstlane((dtypes_packed >> 24u) & 0xFFu);
    if (op_mode == 7u) {
        merge_moe_nat_csr_sticky_row_g_rdna4(
            w_u32, (CGPtr<i32>)scale_u32, aux0_u32, block_tiers_pk, out_f32_u32,
            rg, kg, cols, row_offset, dtypes_packed, active_tier);
        return;
    }
    if (op_mode == 6u) {
        u32 idx = rg * cols + kg;
        u32 w_dt = __builtin_amdgcn_readfirstlane(dtypes_packed & 0xFFu);
        out_f32_u32[idx] = eval_swiglu_rounded_f32_bits_rdna4(w_u32[idx], aux0_u32[idx], w_dt);
        return;
    }
    u32 num_blks16 = (cols + 15u) >> 4u;
    u32 rg_g = row_offset + rg;
    u32 out_bits = 0u;

    if (op_mode == 2u) {
        out_bits = eval_dual_int4_tier_weight_f32_bits_int(
            w_u32, aux0_u32, scale_u32, block_tiers_pk, tensor_scale_s2,
            rg_g, kg, cols, num_blks16, sc_dt, variant, active_tier);
    } else {
        u32 blk_idx = rg_g * num_blks16 + (kg >> 4u);
        if (block_matches_tier(block_tiers_pk, active_tier, blk_idx)) {
            u32 ms = w_u32[blk_idx];
            if (ms != 0u) {
                u32 w0 = aux0_u32[blk_idx * 2u + 0u];
                u32 w1 = aux0_u32[blk_idx * 2u + 1u];
                u32 target_q = (kg >> 2u) & 3u;
                u32 lane4 = kg & 3u;
                u32 nib_off = 0u;
                i32 q_i4 = 0;
                #pragma clang loop unroll(disable)
                for (u32 q = 0u; q <= target_q; ++q) {
                    u32 mq = (ms >> (2u * q)) & 3u;
                    if (q < target_q) {
                        nib_off += (mq == 1u) ? 2u : ((mq == 2u) ? 4u : 0u);
                    } else if (mq == 1u) {
                        u32 pb = extract_pair_nibbles(w0, w1, nib_off);
                        u32 sel = (ms >> (8u + 4u * q)) & 0xFu;
                        u32 l0 = sel & 3u, l1 = (sel >> 2u) & 3u;
                        if (lane4 == l0) q_i4 = sign_extend_i4(pb & 0xFu);
                        else if (lane4 == l1 && l1 != l0) q_i4 = sign_extend_i4((pb >> 4u) & 0xFu);
                    } else if (mq == 2u) {
                        u32 pb = extract_pair_nibbles(w0, w1, nib_off + (lane4 & 2u));
                        q_i4 = sign_extend_i4((pb >> ((lane4 & 1u) * 4u)) & 0xFu);
                    }
                }
                if (q_i4 != 0) {
                    u32 sc_b = (scale_u32 != nullptr) ? load_scale_val_f32_bits_int(scale_u32, blk_idx, sc_dt) : 0x3F800000u;
                    u32 s2_b = f32_to_u32_bits(tensor_scale_s2);
                    out_bits = ieee_f32_mul_bits_int(ieee_f32_mul_bits_int(small_i32_exp2_to_f32_bits_int(q_i4, 0), sc_b), s2_b);
                }
            }
        }
    }
    out_f32_u32[rg * cols + kg] = out_bits;
}

// Standalone Tier-6 Compressed Sparse Row outlier patch accumulation into column-major FP32 output.
// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_csr_patch_gemm_f32 and
//   engine/src/runtime/linear_executor.rs.
// Calls: csr_patch_gemm_common<32u>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_csr_patch_gemm_f32(
    const u32* __restrict__ row_offsets,
    const u32* __restrict__ col_k_indices,
    const f32* __restrict__ vals_f32,
    const u32* __restrict__ x_u32,
    f32* __restrict__ c_out,
    u32 M,
    u32 N,
    u32 K,
    u32 x_dtype
) {
    csr_patch_gemm_common<32u>(row_offsets, col_k_indices, vals_f32, x_u32, c_out, M, N, K, x_dtype);
}

// Bounded on-stream tile/block unpacker into reusable BF16/FP16/FP32 scratch (lsi4_dequant_desc and --disable-* casts).
// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_v3_unpack_to_scratch and
//   engine/src/runtime/linear_executor.rs.
// Calls: load_vptr_u32_v3, try_decode_mc_swizzled_elem_f32, decode_v3_fallback_block64_two_plane_lane_f32,
//   apply_h64_csr_block64_lane_f32, wave32_h64_pair, sign_flip_bit, apply_companion_scale_zp_v3,
//   apply_plan_nat_csr_lane_f32, f32_to_f16_rne, f32_to_bf16_rne, atomic_write_u16_slot_v3.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32), amdgpu_num_vgpr(96)))
void lsi4_v3_unpack_to_scratch(
    const u32* __restrict__ src_u32,
    const u32* __restrict__ plan_desc_u32,
    u32* __restrict__ out_scratch_u32,
    f32 tensor_scale_s2,
    u32 M_total,
    u32 row_start,
    u32 row_count,
    u32 K,
    u32 mode_dtypes
) {
    __lds u32 s_upk[5][32];

    u32 blk64_col = __builtin_amdgcn_workgroup_id_x();
    u32 r_local = __builtin_amdgcn_workgroup_id_y();
    u32 lane = __builtin_amdgcn_workitem_id_x();
    u32 rg = row_start + r_local;
    if (r_local >= row_count || rg >= M_total) return;

    u32 src_dtype = mode_dtypes & 0xFFu;
    bool is_raw_mode = ((mode_dtypes >> 16u) & 1u) != 0u;
    if (is_raw_mode || plan_desc_u32 == nullptr) return;

    u32 planes_len = plan_desc_u32[LSI4_V3_DESC_PLANES_BYTE_LEN];
    if (planes_len == 0u) return;

    // Stage 1: Try compact swizzled tile decode into LDS (0 overlap with block64 fallback VGPRs).
    s_upk[0][lane] = 0u;
    s_upk[1][lane] = 0u;
    s_upk[2][lane] = 0u;
    s_upk[3][lane] = 0u;
    s_upk[4][lane] = 0u;
    u32 need_blk64_mask = 0u;
    {
        const u32* mc_plan_u32 = load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_MC_PLAN_PTR_LO);
        #pragma clang loop unroll(disable)
        for (u32 half = 0u; half < 2u; ++half) {
            u32 kg = blk64_col * 64u + half * 32u + lane;
            if (kg < K) {
                f32 wv = 0.0f;
                u32 is_h64_a = 0u;
                if (try_decode_mc_swizzled_elem_f32(src_u32, planes_len, mc_plan_u32, rg, kg, M_total, K, src_dtype, wv, is_h64_a)) {
                    s_upk[half][lane] = f32_to_u32_bits(wv);
                    if (half == 0u) {
                        s_upk[4][lane] = is_h64_a & 1u;
                    }
                } else {
                    need_blk64_mask |= (1u << half);
                }
            }
        }
    }

    // Stage 2: Legacy block-64 two-plane fallback (disjoint VGPR live range from Stage 1).
    if (__builtin_amdgcn_ballot_w32(need_blk64_mask != 0u) != 0u) {
        #pragma clang loop unroll(disable)
        for (u32 half = 0u; half < 2u; ++half) {
            if (((need_blk64_mask >> half) & 1u) == 0u) {
                continue;
            }
            u32 kg = blk64_col * 64u + half * 32u + lane;
            f32 w_a = 0.0f, b_nat = 0.0f;
            u32 is_h64_a = 0u, is_h64_b = 0u;
            bool has_b_nat = false;
            decode_v3_fallback_block64_two_plane_lane_f32(
                src_u32, planes_len, plan_desc_u32, src_dtype, rg * K + kg,
                1u, w_a, is_h64_a, b_nat, has_b_nat, is_h64_b);
            (void)is_h64_b;
            s_upk[half][lane] = f32_to_u32_bits(w_a);
            if (half == 0u) {
                s_upk[4][lane] = (s_upk[4][lane] & ~1u) | is_h64_a;
            }
            if (has_b_nat) {
                s_upk[2u + half][lane] = f32_to_u32_bits(b_nat);
                s_upk[4][lane] |= 2u;
            }
        }
    }
    _wave32_lds_fence();

    // Stage 3: Post-decode H_64 inverse transform, companion scale/zp, tensor scale, CSR & writeout.
    f32 w0 = u32_to_f32(s_upk[0][lane]);
    f32 w1 = u32_to_f32(s_upk[1][lane]);
    u32 flags_lane = s_upk[4][lane];
    u32 blk_is_h64 = flags_lane & 1u;
    bool has_b_nat = (flags_lane & 2u) != 0u;
    f32 b0_nat = u32_to_f32(s_upk[2][lane]);
    f32 b1_nat = u32_to_f32(s_upk[3][lane]);

    const u32* mc_plan_u32 = load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_MC_PLAN_PTR_LO);
    const u32* sign_mask_u32 = load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_SIGN_MASK_PTR_LO);
    u64 sign_seed_u64 = ((u64)plan_desc_u32[LSI4_V3_DESC_SIGN_SEED_LO + 1u] << 32u) | (u64)plan_desc_u32[LSI4_V3_DESC_SIGN_SEED_LO];
    bool has_companion = (plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS] & 2u) != 0u;
    u32 out_dtype = (mode_dtypes >> 8u) & 0xFFu;
    bool scale_s2_nonunit = (tensor_scale_s2 != 1.0f);

    u32 k0 = blk64_col * 64u + lane;
    u32 k1 = k0 + 32u;
    if (mc_plan_u32 != nullptr && ((mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS] & LSI4_MC_STATIC_HAS_H64_CSR) != 0u)) {
        #pragma clang loop unroll(disable)
        for (u32 half = 0u; half < 2u; ++half) {
            f32 wv = (half == 0u) ? w0 : w1;
            apply_h64_csr_block64_lane_f32(mc_plan_u32, rg, blk64_col, blk64_col * 64u + half * 32u + lane, wv, blk_is_h64);
            if (half == 0u) w0 = wv; else w1 = wv;
        }
    }

    if (__builtin_amdgcn_ballot_w32(blk_is_h64 != 0u) != 0u) {
        wave32_h64_pair(w0, w1, lane);
        #pragma clang loop unroll(disable)
        for (u32 half = 0u; half < 2u; ++half) {
            u32 kg = blk64_col * 64u + half * 32u + lane;
            if (kg < K && sign_flip_bit(sign_mask_u32, sign_seed_u64, kg) != 0u) {
                if (half == 0u) w0 = -w0; else w1 = -w1;
            }
        }
    }

    if (has_b_nat) {
        w0 += b0_nat;
        w1 += b1_nat;
    }

    bool has_csr = (plan_desc_u32[LSI4_V3_DESC_CSR_FLAG] != 0u);
    #pragma clang loop unroll(disable)
    for (u32 half = 0u; half < 2u; ++half) {
        u32 kg = blk64_col * 64u + half * 32u + lane;
        f32 wv = (half == 0u) ? w0 : w1;
        if (has_companion && kg < K) {
            wv = apply_companion_scale_zp_v3(wv, rg, kg, M_total, K, plan_desc_u32);
        }
        if (scale_s2_nonunit) {
            wv *= tensor_scale_s2;
        }
        if (has_csr) {
            apply_plan_nat_csr_lane_f32(plan_desc_u32, rg, kg, tensor_scale_s2, wv);
        }
        if (half == 0u) w0 = wv; else w1 = wv;
    }

    if (out_dtype == LSI4_GPU_DTYPE_F32) {
        f32* out_f32 = (f32*)out_scratch_u32;
        if (k0 < K) out_f32[r_local * K + k0] = w0;
        if (k1 < K) out_f32[r_local * K + k1] = w1;
    } else {
        #pragma clang loop unroll(disable)
        for (u32 half = 0u; half < 2u; ++half) {
            u32 kg = blk64_col * 64u + half * 32u + lane;
            f32 wv = (half == 0u) ? w0 : w1;
            u32 h = (out_dtype == LSI4_GPU_DTYPE_F16) ? f32_to_f16_rne(wv) : f32_to_bf16_rne(wv);
            u32 peer_h = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ 1u) << 2u), (i32)h);
            u32 dst_idx = r_local * K + kg;
            if ((K & 1u) == 0u) {
                if ((lane & 1u) == 0u && kg + 1u < K) {
                    out_scratch_u32[dst_idx >> 1u] = (h & 0xFFFFu) | ((peer_h & 0xFFFFu) << 16u);
                }
            } else if (kg < K) {
                atomic_write_u16_slot_v3(out_scratch_u32, dst_idx, h);
            }
        }
    }
}
#pragma clang diagnostic pop
