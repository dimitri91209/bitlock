// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/funnel/embed_gather.hpp — Stage 3A (RDNA 4 Wave32): Direct Compressed-Memory
// Token Embedding Row Gather Kernels (lsi4_v3_embed_gather_gpu, lsi4_embed_gather_f32).
//
// What this module computes:
//   Performs O(1) row-indexed token embedding lookup directly from swizzled Matrix-Core tiles,
//   compressed 64-element blocks, or raw BF16/FP16/FP32/FP8/INT8/INT4/NVFP4 buffers, applying
//   inverse 64-point Walsh-Hadamard or 16-point Kronecker transforms, Compressed Sparse Row
//   outlier patches, companion scales/zero-points, and round-to-nearest-even output conversion.
//
// Why its math is exact:
//   Normalized 64-point Walsh-Hadamard (1/8 * H_64) is involutive, so applying wave32_h64_pair
//   followed by Rademacher sign restoration reconstructs rotated embedding rows losslessly.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/embedding_executor.rs.
//
// Calls:
//   - try_decode_mc_swizzled_elem_f32 and shared helpers in gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp.

#include "../common/ieee754_chunk_epilogue.hpp"

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_v3_embed_gather_gpu.
// Calls: try_decode_mc_swizzled_elem_f32, decode_v3_elem_at_f32, wave32_transform_f32_pair_int_common.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_v3_embed_gather_gpu(
    const u32* __restrict__ planes_u32,
    const u32* __restrict__ plan_desc_u32,
    const u32* __restrict__ token_ids_u32,
    const u32* __restrict__ sign_mask_u32,
    u64 sign_seed_u64,
    u32* __restrict__ out_u32,
    f32 tensor_scale_s2,
    f32 post_scale_f32,
    u32 V_rows,
    u32 K,
    u32 N_tokens,
    u32 dtypes_flags,
    u32 row_start
) {
    u32 blk64_col = __builtin_amdgcn_workgroup_id_x();
    u32 tok = __builtin_amdgcn_workgroup_id_y();
    u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    if (tok >= N_tokens) {
        return;
    }

    u32 df = opaque_u32_v(dtypes_flags);
    u32 w_dtype = opaque_u32_v(df & 0xFFu);
    u32 out_dtype = opaque_u32_v((df >> 8u) & 0xFFu);
    u32 id_dtype = opaque_u32_v((df >> 16u) & 0xFFu);
    u32 raw_tkind = opaque_u32_v((df >> 24u) & 0x3Fu);
    bool subrange_only = ((df >> 30u) & 1u) != 0u;
    bool is_raw_mode = ((df >> 31u) & 1u) != 0u;

    i64 tid_signed = 0;
    if (token_ids_u32 == nullptr) {
        tid_signed = (i64)tok;
    } else if (id_dtype == LSI4_GPU_DTYPE_I64) {
        u32 lo = token_ids_u32[tok * 2u + 0u];
        u32 hi = token_ids_u32[tok * 2u + 1u];
        tid_signed = (i64)(((u64)hi << 32u) | (u64)lo);
    } else {
        tid_signed = (i64)((i32)token_ids_u32[tok]);
    }

    i64 adj_tid = tid_signed - (i64)row_start;
    if (subrange_only && (adj_tid < 0 || (u64)adj_tid >= (u64)V_rows)) {
        return;
    }

    u32 k0 = blk64_col * 64u + lane;
    u32 k1 = k0 + 32u;
    f32 v0 = 0.0f;
    f32 v1 = 0.0f;

    if (adj_tid >= 0 && (u64)adj_tid < (u64)V_rows) {
        u32 rg = (u32)adj_tid;
        u32 static_flags = (plan_desc_u32 != nullptr)
            ? plan_desc_u32[opaque_u32_v(LSI4_V3_DESC_STATIC_FLAGS)]
            : 0u;
        bool has_plane_b = (static_flags & 1u) != 0u;
        bool has_companion = (static_flags & 2u) != 0u;

        u32 E_bits = 8u, P_bits = 7u;
        float_dtype_exp_mant_bits(w_dtype, E_bits, P_bits);

        u32 blk_is_h64 = 0u;
        const u32* mc_plan_u32 = (!is_raw_mode && plan_desc_u32 != nullptr)
            ? load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_MC_PLAN_PTR_LO)
            : nullptr;
        u32 planes_len = (!is_raw_mode && plan_desc_u32 != nullptr)
            ? plan_desc_u32[opaque_u32_v(LSI4_V3_DESC_PLANES_BYTE_LEN)]
            : 0u;

        #pragma clang loop unroll(disable)
        for (u32 half = 0u; half < 2u; ++half) {
            u32 kg = blk64_col * 64u + half * 32u + lane;
            if (kg < K) {
                f32 wv = 0.0f;
                u32 is_h64_a = 0u;
                if (!is_raw_mode && plan_desc_u32 != nullptr) {
                    if (!try_decode_mc_swizzled_elem_f32(
                            planes_u32, planes_len, mc_plan_u32, rg, kg, V_rows, K, w_dtype, wv, is_h64_a)) {
                        const u32* b_u32 = planes_u32;
                        u32 b_len = planes_len, b_base = 0u;
                        resolve_v3_plane_b_view(planes_u32, planes_len, plan_desc_u32, b_u32, b_len, b_base);
                        const u32* blk_dir_a_u32 = load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_A_PTR_LO);
                        const u32* blk_dir_b_u32 = has_plane_b
                            ? load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_B_PTR_LO)
                            : nullptr;
                        u32 blk64 = (rg * K + kg) >> 6u;
                        u32 lane64 = (rg * K + kg) & 63u;
                        u32 off_a = (blk_dir_a_u32 != nullptr)
                            ? blk_dir_a_u32[blk64 * 2u]
                            : (plan_desc_u32[LSI4_V3_DESC_UNI_A_OFF] + blk64 * plan_desc_u32[LSI4_V3_DESC_UNI_A_STRIDE]);
                        u32 meta_a = (blk_dir_a_u32 != nullptr)
                            ? blk_dir_a_u32[blk64 * 2u + 1u]
                            : plan_desc_u32[LSI4_V3_DESC_UNI_A_META];
                        u32 off_b = 0u;
                        u32 meta_b = LSI4_GPU_ENC_ZERO_SENTINEL;
                        if (has_plane_b) {
                            off_b = (blk_dir_b_u32 != nullptr)
                                ? blk_dir_b_u32[blk64 * 2u]
                                : (plan_desc_u32[LSI4_V3_DESC_UNI_B_OFF] + blk64 * plan_desc_u32[LSI4_V3_DESC_UNI_B_STRIDE]);
                            meta_b = (blk_dir_b_u32 != nullptr)
                                ? blk_dir_b_u32[blk64 * 2u + 1u]
                                : plan_desc_u32[LSI4_V3_DESC_UNI_B_META];
                            off_b = (off_b >= b_base) ? (off_b - b_base) : 0u;
                        }
                        is_h64_a = opaque_u32_v((meta_a >> 11u) & 1u);
                        wv = decode_embed_block64_lane_f32(
                            planes_u32, planes_len, off_a, meta_a, off_b, meta_b, w_dtype, E_bits, P_bits, lane64, b_u32, b_len);
                    }
                } else {
                    u32 idx = rg * K + kg;
                    wv = (w_dtype <= LSI4_GPU_DTYPE_F32)
                        ? load_float_elem_f32(planes_u32, idx, w_dtype)
                        : load_int_fp4_elem_f32(planes_u32, idx, w_dtype);
                }
                if (half == 0u) { v0 = wv; blk_is_h64 = is_h64_a; }
                else { v1 = wv; }
            }
        }

        bool desc_mode = (!is_raw_mode && plan_desc_u32 != nullptr);
        #pragma clang loop unroll(disable)
        for (u32 stg = 0u; stg < 2u; ++stg) {
            if (has_companion && plan_desc_u32 != nullptr && ((stg == 0u) ? !desc_mode : desc_mode)) {
                #pragma clang loop unroll(disable)
                for (u32 half = 0u; half < 2u; ++half) {
                    u32 kg = blk64_col * 64u + half * 32u + lane;
                    if (kg < K) {
                        f32 wv = apply_companion_scale_zp_v3((half == 0u) ? v0 : v1, rg, kg, V_rows, K, plan_desc_u32);
                        if (half == 0u) v0 = wv; else v1 = wv;
                    }
                }
            }
            if (stg == 0u) {
                if (desc_mode && mc_plan_u32 != nullptr
                    && ((mc_plan_u32[opaque_u32_v(LSI4_MC_WORD_STATIC_FLAGS)] & LSI4_MC_STATIC_HAS_H64_CSR) != 0u)) {
                    apply_h64_csr_block64_pair_f32(mc_plan_u32, rg, blk64_col, k0, k1, v0, v1, blk_is_h64);
                }
                u32 eff_tk = desc_mode
                    ? ((__builtin_amdgcn_ballot_w32(blk_is_h64 != 0u) != 0u) ? LSI4_GPU_TRANSFORM_WHT64_DYADIC : LSI4_GPU_TRANSFORM_NONE)
                    : raw_tkind;
                if (eff_tk != LSI4_GPU_TRANSFORM_NONE) {
                    wave32_transform_f32_pair_int_common(v0, v1, lane, eff_tk, true);
                    if (k0 < K && sign_flip_bit(sign_mask_u32, sign_seed_u64, k0) != 0u) v0 = -v0;
                    if (k1 < K && sign_flip_bit(sign_mask_u32, sign_seed_u64, k1) != 0u) v1 = -v1;
                }
            }
        }
        if (desc_mode) {
            if (plan_desc_u32[opaque_u32_v(LSI4_V3_DESC_CSR_FLAG)] != 0u) {
                apply_plan_nat_csr_pair_f32(plan_desc_u32, rg, k0, k1, 1.0f, v0, v1);
            }
        }
    }

    f32 tot_scale = tensor_scale_s2 * post_scale_f32;
    v0 *= tot_scale;
    v1 *= tot_scale;

    if (out_dtype == LSI4_GPU_DTYPE_F32) {
        f32* out_f32 = (f32*)out_u32;
        if (k0 < K) out_f32[tok * K + k0] = v0;
        if (k1 < K) out_f32[tok * K + k1] = v1;
    } else {
        #pragma unroll
        for (u32 half = 0u; half < 2u; ++half) {
            u32 kg = blk64_col * 64u + half * 32u + lane;
            f32 wv = (half == 0u) ? v0 : v1;
            u32 h = (out_dtype == LSI4_GPU_DTYPE_F16) ? f32_to_f16_rne(wv) : f32_to_bf16_rne(wv);
            u32 peer_h = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ 1u) << 2u), (i32)h);
            u32 dst_idx = tok * K + kg;
            if ((K & 1u) == 0u) {
                if ((lane & 1u) == 0u && kg + 1u < K) {
                    out_u32[dst_idx >> 1u] = pack_u16_pair_perm_07060302(h, peer_h);
                }
            } else if (kg < K) {
                atomic_write_u16_slot_v3(out_u32, dst_idx, h);
            }
        }
    }
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_embed_gather_f32.
// Calls: load_float_elem_f32, load_int_fp4_elem_f32, wave32_h64_pair, wave32_k16_c4x4_pair.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_embed_gather_f32(
    const u32* __restrict__ w_u32,
    const u32* __restrict__ scale_u32,
    const u32* __restrict__ token_ids_u32,
    const u32* __restrict__ sign_mask_u32,
    u64 sign_seed_u64,
    f32* __restrict__ out_f32,
    f32 post_scale_f32,
    u32 V_rows,
    u32 K,
    u32 N_tokens,
    u32 w_dtype,
    u32 id_dtype,
    u32 scale_dtype,
    u32 scale_mode,
    u32 transform_kind
) {
    u32 blk64 = __builtin_amdgcn_workgroup_id_x();
    u32 tok = __builtin_amdgcn_workgroup_id_y();
    u32 lane = __builtin_amdgcn_workitem_id_x();
    if (tok >= N_tokens) {
        return;
    }

    u32 row_id = (id_dtype == LSI4_GPU_DTYPE_I64) ? token_ids_u32[tok * 2u] : token_ids_u32[tok];
    u32 num_blks16 = (K + 15u) >> 4u;
    u32 k0 = blk64 * 64u + lane;
    u32 k1 = k0 + 32u;

    f32 v0 = 0.0f;
    f32 v1 = 0.0f;
    if (row_id < V_rows) {
        if (k0 < K) {
            u32 idx0 = row_id * K + k0;
            v0 = (w_dtype <= LSI4_GPU_DTYPE_F32)
                ? load_float_elem_f32(w_u32, idx0, w_dtype)
                : load_int_fp4_elem_f32(w_u32, idx0, w_dtype);
            if (scale_u32 != nullptr && scale_mode != LSI4_GPU_COMP_SCALE_NONE) {
                u32 si = (scale_mode == LSI4_GPU_COMP_SCALE_PER_ROW) ? row_id : (row_id * num_blks16 + (k0 >> 4u));
                v0 *= load_scale_val_f32(scale_u32, si, scale_dtype);
            }
        }
        if (k1 < K) {
            u32 idx1 = row_id * K + k1;
            v1 = (w_dtype <= LSI4_GPU_DTYPE_F32)
                ? load_float_elem_f32(w_u32, idx1, w_dtype)
                : load_int_fp4_elem_f32(w_u32, idx1, w_dtype);
            if (scale_u32 != nullptr && scale_mode != LSI4_GPU_COMP_SCALE_NONE) {
                u32 si = (scale_mode == LSI4_GPU_COMP_SCALE_PER_ROW) ? row_id : (row_id * num_blks16 + (k1 >> 4u));
                v1 *= load_scale_val_f32(scale_u32, si, scale_dtype);
            }
        }
    }

    if (transform_kind != LSI4_GPU_TRANSFORM_NONE) {
        if (transform_kind == LSI4_GPU_TRANSFORM_KRONECKER16_C4X4) {
            wave32_k16_c4x4_pair(v0, v1, lane, true);
        } else {
            wave32_h64_pair(v0, v1, lane);
        }
        if (k0 < K && sign_flip_bit(sign_mask_u32, sign_seed_u64, k0) != 0u) v0 = -v0;
        if (k1 < K && sign_flip_bit(sign_mask_u32, sign_seed_u64, k1) != 0u) v1 = -v1;
    }

    if (k0 < K) out_f32[tok * K + k0] = v0 * post_scale_f32;
    if (k1 < K) out_f32[tok * K + k1] = v1 * post_scale_f32;
}
