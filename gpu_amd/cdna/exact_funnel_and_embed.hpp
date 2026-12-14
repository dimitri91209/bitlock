// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_CDNA_EXACT_FUNNEL_AND_EMBED_HPP
#define LSI4_GPU_AMD_CDNA_EXACT_FUNNEL_AND_EMBED_HPP

// gpu_amd/cdna/exact_funnel_and_embed.hpp — Stage 3 (Instinct CDNA 3/4 Wave64): Direct
// Compressed-Memory Token Embedding Row Gather & 100% Matrix-Core Two-Plane ExactFunnel Kernels.
//
// What this module computes:
//   Implements the embedding lookup and language-model output head (lm_head) vocabulary funnel
//   stages on AMD Instinct CDNA 3 (gfx942) and CDNA 4 (gfx950) in native 64-lane wavefront mode:
//     1. lsi4_cdna_v3_embed_gather_gpu: Constant-time O(1) row-indexed token embedding gather
//        directly from swizzled Matrix-Core tiles, compressed 64-element blocks, or raw checkpoint
//        buffers, applying involutive 64-point Walsh-Hadamard or 16-point Kronecker inverse
//        transforms, Compressed Sparse Row outlier patches, companion scales/zero-points, and
//        round-to-nearest-even BF16 / FP16 / FP32 conversion with zero host synchronization.
//     2. lsi4_cdna_embed_gather_f32: Standalone Wave64 token embedding row gather writing FP32.
//     3. lsi4_cdna_x_l2_norm_f32: Computes per-token Euclidean L2 norm ||x_tok||_2 in device memory.
//     4. lsi4_cdna_exact_funnel_max_lb_f32: Pass-1 global maximum Cauchy-Schwarz lower bound per
//        token across M vocabulary rows via order-preserving unsigned 32-bit atomicMax.
//     5. lsi4_cdna_exact_funnel_mark_surv_f32: Pass-2 survivor filter retaining every vocabulary
//        row whose Cauchy-Schwarz upper bound meets or exceeds max_lb[tok].
//     6. Six <16,384-byte .text Wave64 100% Matrix-Core ExactFunnel kernels:
//        - lsi4_cdna_funnel_plane_a_mc_f32 & lsi4_cdna_funnel_int8_plane_a_mc_f32 (Pass-1 Plane-A)
//        - lsi4_cdna_funnel_pass3_{mc,fp32_mc} & lsi4_cdna_funnel_subfmt7_p3_{mc,fp32_mc}
//          (Pass-3 packed 16-row survivor replay & dense two-plane Matrix-Core evaluation).
//
// Why its math is exact:
//   Each 64-lane CDNA wavefront maps one lane per column across a 64-column orthogonal block, and
//   in ExactFunnel Matrix-Core kernels each lane (group = lane >> 4, id16 = lane & 15) decodes 4
//   dyadic weights (k = g*16 + group*4 + 0..3) of row id16 and peels exact 7-bit signed INT8
//   windows through hardware v_mfma_i32_16x16x{32,64}_i8 into StickyAccI64 or StickySuperAccI128.
//
// Used by:
//   - Included fifth in chronological execution order by gpu_amd/lsi4_cdna_instinct.cpp
//   - Launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/{embedding_executor, funnel_executor}.rs
//
// Calls:
//   - cdna_try_decode_mc_swizzled_elem_f32 and MFMA helpers in
//     gpu_amd/cdna/{direct_matrix_core_gemm, dyadic_swar_matrix_core_gemm}.hpp
//   - Shared primitives in gpu_amd/include/{common_types, integer_float_bijections,
//     sticky_int128_accumulator, walsh_hadamard_integer, inline_outlier_strip,
//     exact_funnel_bounds}.hpp.

#include "dyadic_swar_matrix_core_gemm.hpp"
#include "../include/walsh_hadamard_integer.hpp"
#include "../include/exact_funnel_bounds.hpp"

// Direct device-resident version-0.3 Wave64 token embedding row gather supporting swizzled
// Matrix-Core tiles, compressed 64-element blocks, and raw tensors with 32-bit or signed 64-bit
// token indices and subrange shard filtering.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_v3_embed_gather_gpu and
//   engine/src/runtime/embedding_executor.rs.
// Calls: opaque_u32_v, load_desc_ptr_u32_v3, cdna_try_decode_mc_swizzled_elem_f32,
//   decode_v3_block64_lane_f32, decode_raw_native_at_v3, apply_h64_csr_block64_lane_f32,
//   __builtin_amdgcn_ballot_w64, wave64_h64_lane, wave64_k16_c4x4_lane, sign_flip_bit,
//   apply_companion_scale_zp_v3, apply_plan_nat_csr_lane_f32, load_float_elem_f32,
//   load_int_fp4_elem_f32, f32_to_f16_rne, f32_to_bf16_rne, __builtin_amdgcn_ds_bpermute,
//   pack_u16_pair_perm_07060302, atomic_write_u16_slot_v3.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_v3_embed_gather_gpu(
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
    u32 lane = __builtin_amdgcn_workitem_id_x();
    if (tok >= N_tokens) return;

    u32 df = opaque_u32_v(dtypes_flags);
    u32 w_dtype = opaque_u32_v(df & 0xFFu);
    u32 out_dtype = opaque_u32_v((df >> 8u) & 0xFFu);
    u32 id_dtype = opaque_u32_v((df >> 16u) & 0xFFu);
    u32 raw_tkind = opaque_u32_v((df >> 24u) & 0x3Fu);
    bool subrange_only = ((df >> 30u) & 1u) != 0u;
    bool is_raw_mode = ((df >> 31u) & 1u) != 0u;

    i64 tid_signed = (token_ids_u32 == nullptr)
        ? (i64)tok
        : ((id_dtype == LSI4_GPU_DTYPE_I64)
            ? (i64)(((u64)token_ids_u32[tok * 2u + 1u] << 32u) | (u64)token_ids_u32[tok * 2u + 0u])
            : (i64)((i32)token_ids_u32[tok]));

    i64 adj_tid = tid_signed - (i64)row_start;
    if (subrange_only && (adj_tid < 0 || (u64)adj_tid >= (u64)V_rows)) return;

    u32 kg = blk64_col * 64u + lane;
    f32 wv = 0.0f;

    if (adj_tid >= 0 && (u64)adj_tid < (u64)V_rows) {
        u32 rg = (u32)adj_tid;
        if (!is_raw_mode && plan_desc_u32 != nullptr) {
            u32 planes_len = plan_desc_u32[LSI4_V3_DESC_PLANES_BYTE_LEN];
            const u32* mc_plan_u32 = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_MC_PLAN_PTR_LO);
            u32 static_flags = plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS];
            bool has_plane_b = (static_flags & 1u) != 0u;
            bool has_companion = (static_flags & 2u) != 0u;

            u32 E_bits = 8u, P_bits = 7u;
            if (w_dtype == LSI4_GPU_DTYPE_F16) { E_bits = 5u; P_bits = 10u; }
            else if (w_dtype == LSI4_GPU_DTYPE_F32) { E_bits = 8u; P_bits = 23u; }
            else if (w_dtype == LSI4_GPU_DTYPE_F8_E5M2) { E_bits = 5u; P_bits = 2u; }
            else if (w_dtype == LSI4_GPU_DTYPE_F8_E4M3) { E_bits = 4u; P_bits = 3u; }

            u32 blk_is_h64 = 0u;
            u32 h64_b = 0u;
            f32 b_nat = 0.0f;
            bool has_b_nat = false;

            if (kg < K) {
                if (!cdna_try_decode_mc_swizzled_elem_f32(
                        planes_u32, planes_len, mc_plan_u32, rg, kg, V_rows, K, w_dtype, wv, blk_is_h64)) {
                    u32 elem_idx = rg * K + kg;
                    u32 blk64 = elem_idx >> 6u;
                    u32 lane64 = elem_idx & 63u;
                    const u32* blk_dir_a_u32 = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_A_PTR_LO);
                    const u32* blk_dir_b_u32 = has_plane_b
                        ? load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_B_PTR_LO)
                        : nullptr;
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
                    }
                    u32 enc_a = opaque_u32_v(meta_a & LSI4_GPU_BLK_META_ENC_MASK);
                    blk_is_h64 = opaque_u32_v((meta_a >> 11u) & 1u);
                    wv = decode_v3_block64_lane_f32(
                        planes_u32, planes_len, off_a, meta_a, off_b, meta_b, w_dtype, E_bits, P_bits, lane64, 1u);
                    if (has_plane_b && enc_a != LSI4_GPU_ENC_SPLIT3_BF16
                        && (meta_b & LSI4_GPU_BLK_META_ENC_MASK) == LSI4_GPU_ENC_PASSTHROUGH) {
                        b_nat = decode_raw_native_at_v3(planes_u32, planes_len, off_b, lane64, w_dtype);
                        has_b_nat = true;
                        h64_b = opaque_u32_v((meta_b >> 11u) & 1u);
                    }
                }
            }
            if (has_b_nat && h64_b == blk_is_h64) wv += b_nat;
            if (mc_plan_u32 != nullptr && ((mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS] & LSI4_MC_STATIC_HAS_H64_CSR) != 0u)) {
                apply_h64_csr_block64_lane_f32(mc_plan_u32, rg, blk64_col, kg, wv, blk_is_h64);
            }
            if (__builtin_amdgcn_ballot_w64(blk_is_h64 != 0u) != 0ULL) {
                wv = wave64_h64_lane(wv, lane);
                if (kg < K && sign_flip_bit(sign_mask_u32, sign_seed_u64, kg) != 0u) wv = -wv;
            }
            if (has_b_nat && h64_b != blk_is_h64) wv += b_nat;
            if (has_companion && kg < K) {
                wv = apply_companion_scale_zp_v3(wv, rg, kg, V_rows, K, plan_desc_u32);
            }
            if (plan_desc_u32[LSI4_V3_DESC_CSR_FLAG] != 0u && kg < K) {
                apply_plan_nat_csr_lane_f32(plan_desc_u32, rg, kg, 1.0f, wv);
            }
        } else if (kg < K) {
            bool has_companion = (plan_desc_u32 != nullptr) && ((plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS] & 2u) != 0u);
            u32 idx = rg * K + kg;
            wv = (w_dtype <= LSI4_GPU_DTYPE_F32)
                ? load_float_elem_f32(planes_u32, idx, w_dtype)
                : load_int_fp4_elem_f32(planes_u32, idx, w_dtype);
            if (has_companion) {
                wv = apply_companion_scale_zp_v3(wv, rg, kg, V_rows, K, plan_desc_u32);
            }
            if (raw_tkind != LSI4_GPU_TRANSFORM_NONE) {
                wv = (raw_tkind == LSI4_GPU_TRANSFORM_KRONECKER16_C4X4)
                    ? wave64_k16_c4x4_lane(wv, lane, true)
                    : wave64_h64_lane(wv, lane);
                if (sign_flip_bit(sign_mask_u32, sign_seed_u64, kg) != 0u) wv = -wv;
            }
        }
    }

    wv *= tensor_scale_s2 * post_scale_f32;
    if (out_dtype == LSI4_GPU_DTYPE_F32) {
        if (kg < K) ((f32*)out_u32)[tok * K + kg] = wv;
    } else {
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

// Standalone Wave64 O(1) token embedding row gather and inverse Walsh-Hadamard / Kronecker
// transform writing FP32 vectors out_f32[N_tokens, K] on Instinct CDNA 3/4.
// Grid: (ceil(K / 64), N_tokens, 1), Block: (64, 1, 1).
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_embed_gather.
// Calls: load_float_elem_f32, load_int_fp4_elem_f32, load_scale_val_f32, wave64_k16_c4x4_lane,
//   wave64_h64_lane, sign_flip_bit.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_embed_gather_f32(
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
    u32 k = blk64 * 64u + lane;
    f32 v = 0.0f;
    if (row_id < V_rows && k < K) {
        u32 idx = row_id * K + k;
        v = (w_dtype <= LSI4_GPU_DTYPE_F32)
            ? load_float_elem_f32(w_u32, idx, w_dtype)
            : load_int_fp4_elem_f32(w_u32, idx, w_dtype);
        if (scale_u32 != nullptr && scale_mode != LSI4_GPU_COMP_SCALE_NONE) {
            u32 si = (scale_mode == LSI4_GPU_COMP_SCALE_PER_ROW) ? row_id : (row_id * num_blks16 + (k >> 4u));
            v *= load_scale_val_f32(scale_u32, si, scale_dtype);
        }
    }

    if (transform_kind != LSI4_GPU_TRANSFORM_NONE) {
        v = (transform_kind == LSI4_GPU_TRANSFORM_KRONECKER16_C4X4)
            ? wave64_k16_c4x4_lane(v, lane, true)
            : wave64_h64_lane(v, lane);
        if (k < K && sign_flip_bit(sign_mask_u32, sign_seed_u64, k) != 0u) {
            v = -v;
        }
    }
    if (k < K) {
        out_f32[tok * K + k] = v * post_scale_f32;
    }
}

// Compute per-token Euclidean L2 norm ||x_tok||_2 in device memory on Instinct CDNA 3/4 (Wave64).
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_x_l2_norm.
// Calls: x_l2_norm_common<64u>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_x_l2_norm_f32(
    const u32* __restrict__ x_u32,
    f32* __restrict__ out_norms_f32,
    u32 N_tokens,
    u32 K,
    u32 act_dtype
) {
    x_l2_norm_common<64u>(x_u32, out_norms_f32, N_tokens, K, act_dtype);
}

// ExactFunnel Pass-1: Reduce per-token maximum Cauchy-Schwarz lower bound max_lb[col_n] across M
// vocabulary rows on Instinct CDNA 3/4 (Wave64) via order-preserving unsigned 32-bit atomicMax.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_funnel_max_lb.
// Calls: exact_funnel_max_lb_common<64u>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_exact_funnel_max_lb_f32(
    const f32* __restrict__ scores_colmajor,
    const f32* __restrict__ row_err_f32,
    const f32* __restrict__ x_l2_norms,
    f32* __restrict__ max_lb_out,
    u32 M,
    u32 N
) {
    exact_funnel_max_lb_common<64u>(scores_colmajor, row_err_f32, x_l2_norms, max_lb_out, M, N);
}

// ExactFunnel Pass-2: Mark every vocabulary row whose Cauchy-Schwarz upper bound meets or exceeds
// max_lb[col_n] and append its row index into surv_indices[col_n, :] without host synchronization.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_funnel_mark_surv.
// Calls: exact_funnel_mark_surv_common.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_exact_funnel_mark_surv_f32(
    const f32* __restrict__ scores_colmajor,
    const f32* __restrict__ row_err_f32,
    const f32* __restrict__ x_l2_norms,
    const f32* __restrict__ max_lb_in,
    u32* __restrict__ surv_indices,
    u32* __restrict__ n_surv_out,
    u32 M,
    u32 N,
    u32 max_surv_cap
) {
    exact_funnel_mark_surv_common(
        scores_colmajor, row_err_f32, x_l2_norms, max_lb_in, surv_indices, n_surv_out, M, N, max_surv_cap);
}

// ============================================================================
// CDNA Wave64 100% Matrix-Core ExactFunnel Kernels (Pass 1 Plane-A & Pass 3 Survivors)
// ============================================================================

// Dedicated 1,088-byte CDNA Wave64 Local Data Share layout (0 bank conflicts across 64 lanes;
// 4 weights per lane x 64 lanes = 256 weights per [16 x 16] sub-block; accumulators in VGPRs).
template <bool USE_U128>
struct __attribute__((aligned(16))) CdnaFunnelMcLds {
    i32 q_exp_s[16];
    u32 rem_sig[4][64];
    u32 wg_args[8];
};

template <bool ALLOW_F8 = true>
static inline __attribute__((always_inline)) u32 load_funnel_f32_bits_cdna(
    const u32* ptr, u32 idx, u32 dt_in
) {
    u32 dt = opaque_u32_v(dt_in);
    if (dt == LSI4_GPU_DTYPE_F32) {
        return ptr[idx];
    }
    if (!ALLOW_F8 || dt == LSI4_GPU_DTYPE_BF16 || dt == LSI4_GPU_DTYPE_F16) {
        u32 h = opaque_u32_v((ptr[idx >> 1u] >> ((idx & 1u) << 4u)) & w64_vgpr_const(0xFFFFu));
        return (dt == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(h) : (h << 16u);
    }
    u32 b = opaque_u32_v((ptr[idx >> 2u] >> ((idx & 3u) << 3u)) & w64_vgpr_const(0xFFu));
    if (dt == LSI4_GPU_DTYPE_E8M0) return decode_e8m0_to_f32_bits_int(b);
    if (dt == LSI4_GPU_DTYPE_F8_E5M2) return decode_f8e5m2_to_f32_bits_int(b);
    return decode_f8e4m3_to_f32_bits_int((dt == LSI4_GPU_DTYPE_UE4M3) ? (b & w64_vgpr_const(0x7Fu)) : b);
}

static __attribute__((always_inline)) u32 cdna_funnel_u32_at_byte_clamped(
    const u32* buf, u32 max_words, u32 byte_off
) {
    u32 wi = byte_off >> 2u;
    if (wi >= max_words) return 0u;
    u32 w0 = buf[wi];
    u32 w1 = (wi + 1u < max_words) ? buf[wi + 1u] : 0u;
    u32 sel = 0x03020100u + (byte_off & 3u) * 0x01010101u;
    return __builtin_amdgcn_perm(w1, w0, sel);
}

template <bool ALLOW_SPLIT3, bool ALLOW_CLZ_KB1>
static __attribute__((always_inline)) u32 decode_funnel_block64_or_raw_f32_bits_cdna(
    const u32* planes_u32,
    u32 max_words,
    u32 planes_len,
    u32 off_a,
    u32 meta_a,
    u32 off_b,
    u32 meta_b,
    u32 native_dtype,
    u32 E_bits,
    u32 P_bits,
    u32 lane64,
    bool include_plane_b
) {
    u32 enc_a = opaque_u32_v(meta_a & LSI4_GPU_BLK_META_ENC_MASK);
    if (enc_a == LSI4_GPU_ENC_ZERO_SENTINEL) {
        return 0u;
    }
    u32 raw_off = off_a;
    u32 raw_idx = lane64;
    u32 raw_dt = native_dtype;
    bool use_raw = false;
    u32 ieee_raw = 0u;

    if (enc_a == LSI4_GPU_ENC_PASSTHROUGH || enc_a == LSI4_GPU_ENC_BF16_CAST
        || enc_a == LSI4_GPU_ENC_F16_CAST || enc_a == LSI4_GPU_ENC_F32_CAST) {
        use_raw = true;
        raw_dt = (enc_a == LSI4_GPU_ENC_BF16_CAST) ? LSI4_GPU_DTYPE_BF16
               : ((enc_a == LSI4_GPU_ENC_F16_CAST) ? LSI4_GPU_DTYPE_F16
               : ((enc_a == LSI4_GPU_ENC_F32_CAST) ? LSI4_GPU_DTYPE_F32 : native_dtype));
    } else if ((ALLOW_SPLIT3 && enc_a == LSI4_GPU_ENC_SPLIT3_BF16)
               || (ALLOW_CLZ_KB1 && enc_a == LSI4_GPU_ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ)) {
        u32 hdr = cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, off_a);
        u32 e_max = hdr & 0xFFFFu;
        u32 hdr_flags = (hdr >> 16u) & 0xFFu;
        u32 esc_count = (hdr >> 24u) & 0xFFu;
        u32 de_bits = hdr_flags & 0x0Fu;
        bool has_z = (hdr_flags & 0x80u) != 0u;
        bool has_e = esc_count > 0u;
        u32 pos = off_a + 4u;
        u32 z_lo = has_z ? cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, pos) : 0u;
        u32 z_hi = has_z ? cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, pos + 4u) : 0u;
        pos += has_z ? 8u : 0u;
        u32 e_lo = has_e ? cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, pos) : 0u;
        u32 e_hi = has_e ? cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, pos + 4u) : 0u;
        pos += has_e ? 8u : 0u;
        if (mask64_test_bit_v3(z_lo, z_hi, lane64) != 0u) {
            return 0u;
        }
        u32 s_lo = z_lo | e_lo;
        u32 s_hi = z_hi | e_hi;
        u32 n_coded = 64u - ((u32)__builtin_popcount(s_lo) + (u32)__builtin_popcount(s_hi));
        bool is_esc = (mask64_test_bit_v3(e_lo, e_hi, lane64) != 0u);
        u32 coded_idx = lane64 - mask64_popcnt_below_v3(s_lo, s_hi, lane64);
        u32 esc_idx = mask64_popcnt_below_v3(e_lo, e_hi, lane64);
        if (ALLOW_CLZ_KB1 && (!ALLOW_SPLIT3 || enc_a == LSI4_GPU_ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ)) {
            u32 L_bits = 1u + de_bits + P_bits;
            if (is_esc) {
                use_raw = true;
                raw_off = pos + ((n_coded * L_bits + 7u) >> 3u);
                raw_idx = esc_idx;
            } else {
                u32 bit_pos = coded_idx * L_bits;
                u32 w_m = cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, pos + (bit_pos >> 3u)) >> (bit_pos & 7u);
                u32 mant = w_m & ((1u << P_bits) - 1u);
                u32 top_pos = bit_pos + P_bits;
                u32 w_t = cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, pos + (top_pos >> 3u)) >> (top_pos & 7u);
                u32 de = w_t & ((1u << de_bits) - 1u);
                u32 sign = (w_t >> de_bits) & 1u;
                ieee_raw = (sign << (E_bits + P_bits)) | ((e_max - de) << P_bits) | mant;
            }
        } else if constexpr (ALLOW_SPLIT3) {
            u32 hi_m = 7u - de_bits;
            u32 lo_m = P_bits - hi_m;
            bool use_b = include_plane_b
                && ((meta_b & LSI4_GPU_BLK_META_ENC_MASK) != LSI4_GPU_ENC_ZERO_SENTINEL);
            if (is_esc) {
                if (!use_b) return 0u;
                use_raw = true;
                raw_off = off_b + ((n_coded * lo_m + 7u) >> 3u);
                raw_idx = esc_idx;
            } else {
                u32 ba = cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, pos + coded_idx) & 0xFFu;
                u32 sign = (ba >> 7u) & 1u;
                u32 de = (ba >> hi_m) & ((1u << de_bits) - 1u);
                u32 mant_hi = ba & ((1u << hi_m) - 1u);
                u32 low_part = (lo_m >= 1u) ? (1u << (lo_m - 1u)) : 0u;
                if (use_b) {
                    u32 bit_lo = coded_idx * lo_m;
                    u32 w_lo = cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, off_b + (bit_lo >> 3u)) >> (bit_lo & 7u);
                    low_part = (lo_m > 0u) ? (w_lo & ((1u << lo_m) - 1u)) : 0u;
                }
                ieee_raw = (sign << (E_bits + P_bits)) | ((e_max - de) << P_bits) | (mant_hi << lo_m) | low_part;
            }
        }
    } else {
        return 0u;
    }

    if (use_raw) {
        u32 elem_bytes = (raw_dt == LSI4_GPU_DTYPE_F32) ? 4u
                       : ((raw_dt == LSI4_GPU_DTYPE_BF16 || raw_dt == LSI4_GPU_DTYPE_F16) ? 2u : 1u);
        u32 bo = raw_off + raw_idx * elem_bytes;
        if (bo + elem_bytes > planes_len) return 0u;
        u32 w = cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, bo);
        if (elem_bytes == 4u) return w;
        ieee_raw = (elem_bytes == 2u) ? (w & 0xFFFFu) : (w & 0xFFu);
        native_dtype = raw_dt;
    }

    if (native_dtype == LSI4_GPU_DTYPE_F32) return ieee_raw;
    if (native_dtype == LSI4_GPU_DTYPE_BF16) return (ieee_raw & 0xFFFFu) << 16u;
    if (native_dtype == LSI4_GPU_DTYPE_F16) return f16_to_f32_bits_int(ieee_raw);
    if (native_dtype == LSI4_GPU_DTYPE_F8_E5M2) return decode_f8e5m2_to_f32_bits_int(ieee_raw);
    return decode_f8e4m3_to_f32_bits_int(ieee_raw);
}

static __attribute__((always_inline)) void mul_dyadic_w_by_f32_bits_cdna(
    i64& w_sig, i32& w_exp, u32 sc_bits
) {
    u32 mag_sc = sc_bits & 0x7FFFFFFFu;
    if (w_sig == 0LL || mag_sc == 0u || mag_sc >= 0x7F800000u) {
        w_sig = 0LL; w_exp = 0; return;
    }
    u32 eraw = mag_sc >> 23u;
    u32 frac = mag_sc & 0x007FFFFFu;
    u32 lz = (eraw == 0u) ? ((u32)__builtin_clz(frac | 1u) - 8u) : 0u;
    i64 s24 = (i64)((eraw == 0u) ? (frac << lz) : (0x00800000u | frac));
    if ((sc_bits >> 31u) != 0u) s24 = -s24;
    i32 es = (eraw == 0u) ? (-149 - (i32)lz) : ((i32)eraw - 150);
    w_sig *= s24;
    w_exp += es;
}

template <bool INC_PLANE_B, bool IS_SUBFMT7_FAM>
static __attribute__((always_inline)) void decode_funnel_elem_sig32_cdna(
    const u32* planes_u32,
    u32 max_words,
    u32 planes_len,
    const u32* plan_desc_u32,
    const u32* mc_plan_u32,
    const u32* tile_dir_u32,
    const u32* blk_dir_a_u32,
    const u32* blk_dir_b_u32,
    u32 row_m,
    u32 kg,
    u32 M,
    u32 K,
    u32 native_dtype,
    u32 E_bits,
    u32 P_bits,
    bool rt_inc_b,
    bool has_plane_b,
    u32& sig32_out,
    i32& lsb_exp_out,
    u32& sign_out,
    u32& is_h64_out
) {
    sig32_out = 0u;
    lsb_exp_out = -32768;
    sign_out = 0u;
    is_h64_out = 0u;
    if (kg >= K || row_m >= M) {
        return;
    }

    i64 w_sig = 0LL;
    i32 w_exp = 0;
    u32 elem_idx = row_m * K + kg;
    u32 blk64 = elem_idx >> 6u;
    u32 lane64 = elem_idx & 63u;
    bool do_b = INC_PLANE_B && rt_inc_b && has_plane_b;

    if constexpr (IS_SUBFMT7_FAM) {
        (void)blk_dir_a_u32; (void)E_bits; (void)P_bits;
        u32 num_b64 = (K + 63u) >> 6u;
        u32 tile_id = (row_m >> 4u) * num_b64 + (kg >> 6u);
        u32 j = kg & 63u, r = row_m & 15u;
        u32 bo_iu8 = (j >> 4u) * 256u + ((((j >> 3u) & 1u) << 4u) | r) * 8u + (j & 7u);

        #pragma clang loop unroll(disable)
        for (u32 pl = 0u; pl < (do_b ? 2u : 1u); ++pl) {
            i64 t_sig = 0LL;
            i32 t_exp = 0;
            u32 p_off = 0u, va_rel = 0u, sc_rel = 0u, scale_fmt = 0u, va_slices = 0u, t_idx = tile_id;
            bool run_swiz = false;

            if (pl == 0u) {
                if (mc_plan_u32 != nullptr) {
                    u32 b_idx = 0u, dir_sub = 7u;
                    if (tile_dir_u32 != nullptr) {
                        t_idx = tile_dir_u32[tile_id * 2u + 0u];
                        u32 bm = tile_dir_u32[tile_id * 2u + 1u];
                        dir_sub = opaque_u32_v((bm >> 8u) & 0xFFu);
                        b_idx = opaque_u32_v(bm & 0xFFu);
                    }
                    if (dir_sub != LSI4_GPU_TILE_SUBFMT_ZERO && b_idx < opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT])) {
                        u32 bbase = LSI4_MC_HEADER_WORDS + b_idx * LSI4_MC_BUCKET_WORDS;
                        u32 cfg4 = mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG];
                        if (opaque_u32_v(cfg4 & 0xFFu) == LSI4_GPU_TILE_SUBFMT_DENSE_INT8) {
                            scale_fmt = opaque_u32_v((cfg4 >> 8u) & 0xFFu);
                            va_slices = opaque_u32_v((cfg4 >> 16u) & 0xFFu);
                            is_h64_out = (mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG] >> 8u) & 1u;
                            p_off = mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF];
                            va_rel = mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF];
                            sc_rel = mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF];
                            run_swiz = true;
                        }
                    }
                }
            } else {
                u32 uni_b_meta = plan_desc_u32[LSI4_V3_DESC_UNI_B_META];
                if (blk_dir_b_u32 == nullptr && (uni_b_meta & LSI4_GPU_BLK_META_ENC_MASK) == LSI4_GPU_ENC_SWIZZLED_INT8) {
                    p_off = plan_desc_u32[LSI4_V3_DESC_UNI_B_OFF];
                    if (p_off + 32u <= planes_len && cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, p_off) == LSI4_GPU_V3_TILE_PLANE_MAGIC) {
                        u32 w1 = cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, p_off + 4u);
                        u32 tcnt = cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, p_off + 8u);
                        va_rel = cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, p_off + 16u);
                        sc_rel = cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, p_off + 20u);
                        u32 idx_rel = cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, p_off + 28u);
                        scale_fmt = opaque_u32_v((w1 >> 8u) & 0xFFu);
                        va_slices = opaque_u32_v((w1 >> 16u) & 0xFFu);
                        if (opaque_u32_v(w1 & 0xFFu) == LSI4_GPU_TILE_SUBFMT_DENSE_INT8 && idx_rel == 0u && tile_id < tcnt) {
                            t_idx = tile_id;
                            run_swiz = true;
                        }
                    }
                } else {
                    u32 off_b = (blk_dir_b_u32 != nullptr) ? blk_dir_b_u32[blk64 * 2u] : (plan_desc_u32[LSI4_V3_DESC_UNI_B_OFF] + blk64 * plan_desc_u32[LSI4_V3_DESC_UNI_B_STRIDE]);
                    u32 meta_b = (blk_dir_b_u32 != nullptr) ? blk_dir_b_u32[blk64 * 2u + 1u] : uni_b_meta;
                    u32 enc_b = opaque_u32_v(meta_b & LSI4_GPU_BLK_META_ENC_MASK);
                    if (enc_b == LSI4_GPU_ENC_PASSTHROUGH || enc_b == LSI4_GPU_ENC_BF16_CAST
                        || enc_b == LSI4_GPU_ENC_F16_CAST || enc_b == LSI4_GPU_ENC_F32_CAST) {
                        u32 rdt = (enc_b == LSI4_GPU_ENC_BF16_CAST) ? LSI4_GPU_DTYPE_BF16
                                : ((enc_b == LSI4_GPU_ENC_F16_CAST) ? LSI4_GPU_DTYPE_F16
                                : ((enc_b == LSI4_GPU_ENC_F32_CAST) ? LSI4_GPU_DTYPE_F32 : native_dtype));
                        u32 eb = (rdt == LSI4_GPU_DTYPE_F32) ? 4u : ((rdt == LSI4_GPU_DTYPE_BF16 || rdt == LSI4_GPU_DTYPE_F16) ? 2u : 1u);
                        u32 bo = off_b + lane64 * eb;
                        if (bo + eb <= planes_len) {
                            u32 rw = cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, bo);
                            u32 fb = (rdt == LSI4_GPU_DTYPE_F32) ? rw
                                   : ((rdt == LSI4_GPU_DTYPE_BF16) ? ((rw & 0xFFFFu) << 16u)
                                   : ((rdt == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(rw & 0xFFFFu) : 0u));
                            StickyAccI64 tu = unpack_ieee_f32_bits_to_sticky_i64(fb);
                            t_sig = tu.acc; t_exp = tu.exp2;
                        }
                    }
                }
            }

            if (run_swiz) {
                u32 sc_stride = (scale_fmt == 1u) ? 32u : ((scale_fmt == 2u || scale_fmt == 3u) ? 64u : ((scale_fmt == 4u) ? 128u : ((scale_fmt == 5u) ? 16u : 0u)));
                u32 va_off = p_off + va_rel + t_idx * va_slices * 256u;
                u32 sc_off = p_off + sc_rel + t_idx * sc_stride;
                i32 q8 = sign_extend_i8(cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, va_off + bo_iu8) & 0xFFu);
                if (q8 != 0) {
                    if (scale_fmt == LSI4_GPU_TILE_SCALE_EXP8_16) {
                        u32 e_top = cdna_funnel_u32_at_byte_clamped(planes_u32, max_words, sc_off + r) & 0xFFu;
                        if (e_top != 0u) { t_sig = (i64)q8; t_exp = (i32)e_top - 141; }
                    } else {
                        t_sig = (i64)q8;
                        if (scale_fmt != LSI4_GPU_TILE_SCALE_NONE) {
                            u32 s_dt = (scale_fmt == 1u) ? LSI4_GPU_DTYPE_BF16 : LSI4_GPU_DTYPE_F32;
                            mul_dyadic_w_by_f32_bits_cdna(t_sig, t_exp, load_funnel_f32_bits_cdna<false>(planes_u32 + (sc_off >> 2u), r, s_dt));
                        }
                    }
                }
            }

            if (t_sig != 0LL) {
                if (w_sig == 0LL) {
                    w_sig = t_sig; w_exp = t_exp;
                } else {
                    if (t_exp > w_exp) {
                        i64 ts = w_sig; i32 te = w_exp;
                        w_sig = t_sig; w_exp = t_exp;
                        t_sig = ts; t_exp = te;
                    }
                    u32 d = (u32)(w_exp - t_exp);
                    if (d <= 28u) {
                        w_sig = shl_i64_safe(w_sig, d) + t_sig;
                        w_exp = t_exp;
                    } else {
                        u32 shr = d - 28u;
                        u64 tm = u64_abs_i64(t_sig);
                        u64 tq = (shr >= 64u) ? 0ULL : (tm >> shr);
                        u64 tst = (ctz64_u64(tm) < shr) ? 1ULL : 0ULL;
                        w_sig = shl_i64_safe(w_sig, 28u) + ((t_sig < 0LL) ? -(i64)(tq | tst) : (i64)(tq | tst));
                        w_exp -= 28;
                    }
                }
            }
        }
    } else {
        (void)mc_plan_u32; (void)tile_dir_u32;
        u32 off_a = (blk_dir_a_u32 != nullptr) ? blk_dir_a_u32[blk64 * 2u] : (plan_desc_u32[LSI4_V3_DESC_UNI_A_OFF] + blk64 * plan_desc_u32[LSI4_V3_DESC_UNI_A_STRIDE]);
        u32 meta_a = (blk_dir_a_u32 != nullptr) ? blk_dir_a_u32[blk64 * 2u + 1u] : plan_desc_u32[LSI4_V3_DESC_UNI_A_META];
        is_h64_out = (meta_a >> 11u) & 1u;
        u32 off_b = 0u, meta_b = LSI4_GPU_ENC_ZERO_SENTINEL;
        if constexpr (INC_PLANE_B) {
            if (do_b) {
                off_b = (blk_dir_b_u32 != nullptr) ? blk_dir_b_u32[blk64 * 2u] : (plan_desc_u32[LSI4_V3_DESC_UNI_B_OFF] + blk64 * plan_desc_u32[LSI4_V3_DESC_UNI_B_STRIDE]);
                meta_b = (blk_dir_b_u32 != nullptr) ? blk_dir_b_u32[blk64 * 2u + 1u] : plan_desc_u32[LSI4_V3_DESC_UNI_B_META];
            }
        } else {
            (void)blk_dir_b_u32;
        }
        u32 fb = decode_funnel_block64_or_raw_f32_bits_cdna<true, INC_PLANE_B>(
            planes_u32, max_words, planes_len, off_a, meta_a, off_b, meta_b,
            native_dtype, E_bits, P_bits, lane64, do_b);
        StickyAccI64 t = unpack_ieee_f32_bits_to_sticky_i64(fb);
        w_sig = t.acc;
        w_exp = t.exp2;
    }

    if (w_sig == 0LL) {
        return;
    }
    sign_out = (w_sig < 0LL) ? 1u : 0u;
    u64 mag = u64_abs_i64(w_sig);
    i32 le = w_exp;
    if (mag > 0xFFFFFFFFULL) {
        u32 shr = (63u - clz64_u64(mag)) - 31u;
        mag = (mag >> shr) | ((ctz64_u64(mag) < shr) ? 1ULL : 0ULL);
        le += (i32)shr;
    }
    sig32_out = (u32)mag;
    lsb_exp_out = le;
}

// Peel exact 7-bit signed INT8 windows from 16 dyadic weights per row (4 weights per Wave64 lane
// stored in 1,088-B LDS) and execute CDNA v_mfma_i32_16x16x{32,64}_i8 Matrix-Core accumulation.
template <bool USE_U128>
static __attribute__((always_inline)) void peel_mfma_iu8_subblock_cdna(
    __attribute__((address_space(3))) CdnaFunnelMcLds<USE_U128>& lds,
    StickyAccI64& acc0,
    StickyAccI64& acc1,
    StickySuperAccI128& acc128,
    u64 lp64,
    u32 sgn_mask4,
    u32 row_is_h64,
    const u32* act_nat_tiles_u32,
    const u32* act_h64_tiles_u32,
    u32 lane,
    u32 id16,
    u32 group,
    u32 tok_n,
    u32 tok_valid_u,
    u32 num_b64,
    u32 blk64,
    u32 g,
    u32 r_beg
) {
    constexpr u32 R_CNT = USE_U128 ? 1u : 2u;

    #pragma clang loop unroll(disable)
    for (u32 dom = 0u; dom < 2u; ++dom) {
        const u32* act_src = (dom == 0u) ? act_nat_tiles_u32 : act_h64_tiles_u32;
        if (act_src == nullptr) continue;
        u32 dm_u = ((dom == 0u) ? (row_is_h64 == 0u) : (row_is_h64 != 0u)) ? 1u : 0u;
        u32 init_nz = 0u;
        if (dm_u != 0u) {
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) init_nz |= lds.rem_sig[j][lane];
        }
        if (__builtin_amdgcn_ballot_w64(init_nz != 0u) == 0ULL) continue;

        const u32* act_gmem = ptr_add_u32_masked(
            act_src, (((tok_valid_u != 0u) ? tok_n : 0u) * num_b64 + blk64) * CDNA_ACT_TILE_U32_STRIDE);
        if (__builtin_amdgcn_ballot_w64(((tok_valid_u != 0u) ? act_gmem[LSI4_CDNA_ACT_MAX_ABS_BITS_WORD] : 0u) != 0u) == 0ULL) {
            continue;
        }
        u32 act_flags = (tok_valid_u != 0u) ? act_gmem[LSI4_CDNA_ACT_FLAGS_WORD] : 0u;
        u32 sk_b1_u = (__builtin_amdgcn_ballot_w64((tok_valid_u != 0u) && ((act_flags & 8u) == 0u)) == 0ULL) ? 1u : 0u;
        u32 b0_u = (__builtin_amdgcn_ballot_w64((tok_valid_u != 0u) && ((act_flags & (1u << (8u + g))) != 0u)) != 0ULL) ? 1u : 0u;
        bool sx_z_b = false;
        i32 sx16_exp = ieee_pow2_bits_to_exp2_int((tok_valid_u != 0u) ? act_gmem[LSI4_CDNA_ACT_GROUP_SCALE_X16_OFF + g] : 0u, sx_z_b);
        // pfl: bit0=dom_match, bit1=tok_valid_nz, bit2=skip_b1, bit3=b0_any
        u32 pfl = opaque_u32_v(dm_u | (((tok_valid_u != 0u) && !sx_z_b) ? 2u : 0u) | (sk_b1_u << 2u) | (b0_u << 3u));
        u32 n_bl_s = (u32)__builtin_amdgcn_readfirstlane((b0_u != 0u) ? 3u : ((sk_b1_u != 0u) ? 1u : 2u));

        #pragma clang loop unroll(disable)
        for (u32 win = 0u; win < 64u; ++win) {
            i32 neg_inf = (i32)w64_vgpr_const(0xFFFF8000u);
            i32 e_max_4 = neg_inf, e_win = neg_inf, q_exp = 0;
            u32 lane_nz = 0u, w0 = 0u, aborted_u = 0u;

            #pragma clang loop unroll(disable)
            for (u32 sub_p = 0u; sub_p < 2u; ++sub_p) {
                if (((pfl & 1u) != 0u) && (sub_p == 0u || e_win > (i32)w64_vgpr_const(0xFFFF8300u))) {
                    #pragma clang loop unroll(disable)
                    for (u32 j = 0u; j < 4u; ++j) {
                        u32 rs = lds.rem_sig[j][lane];
                        if (rs != 0u) {
                            u32 raw16 = opaque_u32_v((u32)(lp64 >> (j * 16u)) & w64_vgpr_const(0xFFFFu));
                            i32 le = unpack_i16_from_lo16(raw16);
                            i32 te = le + 31 - (i32)__builtin_clz(rs);
                            if (sub_p == 0u) {
                                lane_nz = 1u;
                                if (te > e_max_4) e_max_4 = te;
                            } else if (te >= q_exp) {
                                u32 shr = (u32)((q_exp > le) ? (q_exp - le) : 0);
                                u32 mag7 = (le >= q_exp) ? (rs << (u32)(le - q_exp)) : ((shr < 32u) ? (rs >> shr) : 0u);
                                lds.rem_sig[j][lane] = (le >= q_exp) ? 0u : ((shr < 32u) ? (rs & ((1u << shr) - 1u)) : rs);
                                i32 q8 = (((sgn_mask4 >> j) & 1u) != 0u) ? -(i32)mag7 : (i32)mag7;
                                w0 |= (((u32)q8 & w64_vgpr_const(0xFFu)) << (j * 8u));
                            }
                        }
                    }
                }
                if (sub_p == 0u) {
                    if (__builtin_amdgcn_ballot_w64(lane_nz != 0u) == 0ULL) {
                        aborted_u = 1u;
                        break;
                    }
                    i32 p32 = __builtin_amdgcn_ds_bpermute((i32)((lane ^ 32u) << 2u), e_max_4);
                    i32 m32 = (p32 > e_max_4) ? p32 : e_max_4;
                    i32 p16 = __builtin_amdgcn_ds_bpermute((i32)((lane ^ 16u) << 2u), m32);
                    e_win = (p16 > m32) ? p16 : m32;
                    q_exp = (e_win > (i32)w64_vgpr_const(0xFFFF8300u)) ? (e_win - 6) : 0;
                    if (group == 0u) lds.q_exp_s[id16] = q_exp;
                    _wave64_lds_fence();
                }
            }
            if (__builtin_amdgcn_ballot_w64(aborted_u == 0u) == 0ULL) break;

            i64 d64_r0 = 0LL, d64_r1 = 0LL;
            #pragma clang loop unroll(disable)
            for (u32 bl = 0u; bl < n_bl_s; ++bl) {
                if (bl == 1u && ((pfl & 4u) != 0u)) continue;
                u32 boff = (bl == 0u) ? LSI4_CDNA_ACT_IU8_B2_OFF : ((bl == 1u) ? LSI4_CDNA_ACT_IU8_B1_OFF : LSI4_CDNA_ACT_IU8_B0_OFF);
                u32 vb0 = ((pfl & 2u) != 0u) ? *ptr_add_u32_masked(act_gmem, boff + g * 4u + group) : 0u;
                i32x4 cb = cdna_mfma_iu8_k16_w0(1u, w0, (bl == 0u) ? 1u : 0u, vb0);
                u32 sh = (((pfl & 8u) != 0u) ? (16u - bl * 8u) : (8u - bl * 8u));
                d64_r0 += shl_i64_safe((i64)cb[r_beg], sh);
                if constexpr (!USE_U128) {
                    d64_r1 += shl_i64_safe((i64)cb[r_beg + 1u], sh);
                }
            }

            #pragma clang loop unroll(disable)
            for (u32 r_loc = 0u; r_loc < R_CNT; ++r_loc) {
                i64 d64 = (r_loc == 0u) ? d64_r0 : d64_r1;
                if (((pfl & 2u) != 0u) && d64 != 0LL) {
                    u32 r16 = group * 4u + r_beg + r_loc;
                    i32 tot_e = lds.q_exp_s[r16] + sx16_exp - (((pfl & 8u) != 0u) ? 8 : 0);
                    if constexpr (USE_U128) {
                        acc128 = sticky_superacc_i128_merge(acc128, sticky_superacc_i128_from_i64(d64, tot_e));
                    } else {
                        StickyAccI64 cur = (r_loc == 0u) ? acc0 : acc1;
                        StickyAccI64 m = sticky_acc_i64_merge(cur, sticky_acc_i64_from_i64(d64, tot_e));
                        if (r_loc == 0u) acc0 = m; else acc1 = m;
                    }
                }
            }
            _wave64_lds_fence();
        }
    }
}

static __attribute__((always_inline)) void finish_funnel_plane_a_epilogue_cdna(
    StickyAccI64 v,
    u32 r,
    u32 rm,
    u32 M,
    const u32* row_sc_u32,
    u32 row_sc_dt,
    const u32* bias_u32,
    u32 bias_dtype,
    u32 s2_sig32,
    u32 s2_exp_flags,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 bias_inv_ps_bits,
    u32 out_dtype,
    u32* scores_u32,
    u32 score_row_base,
    u32* y_out_u32,
    u32 out_row_base,
    u32& prev_lo16
) {
    u32 rsc_bits = w64_vgpr_const(0x3F800000u);
    u32 bb_bits = 0u;
    // efl: bit0=has_scores, bit1=has_yout, bit2=has_rsc, bit3=has_bias
    u32 efl = opaque_u32_v(
        ((scores_u32 != nullptr) ? 1u : 0u)
        | ((y_out_u32 != nullptr) ? 2u : 0u)
        | ((row_sc_u32 != nullptr) ? 4u : 0u)
        | ((bias_u32 != nullptr && bias_dtype != 0u) ? 8u : 0u));
    #pragma clang loop unroll(disable)
    for (u32 ld_pass = 0u; ld_pass < 2u; ++ld_pass) {
        if ((ld_pass == 0u && ((efl & 4u) == 0u)) || (ld_pass == 1u && ((efl & 8u) == 0u))) continue;
        const u32* lptr = (ld_pass == 0u) ? row_sc_u32 : bias_u32;
        u32 ldt = (ld_pass == 0u) ? row_sc_dt : bias_dtype;
        u32 fb = load_funnel_f32_bits_cdna(lptr, rm, ldt);
        if (ld_pass == 0u) rsc_bits = fb;
        else bb_bits = fb;
    }

    #pragma clang loop unroll(disable)
    for (u32 ep_pass = 0u; ep_pass < 2u; ++ep_pass) {
        if ((ep_pass == 0u && ((efl & 1u) == 0u)) || (ep_pass == 1u && ((efl & 2u) == 0u))) {
            continue;
        }
        u32 p_sig = opaque_u32_v((ep_pass == 0u) ? s2_sig32 : tot_sig32);
        u32 p_ef  = opaque_u32_v((ep_pass == 0u) ? s2_exp_flags : tot_exp_flags);
        u32 p_dt  = opaque_u32_v((ep_pass == 0u) ? LSI4_GPU_DTYPE_F32 : out_dtype);
        u64 comb_sig56 = 0ULL; i32 comb_exp = 0;
        u32 neg_sc = 0u, zero_sc = 0u, nf_sc = 0u;
        combine_post_sig32_and_row_sc_int(
            p_sig, p_ef, (efl & 4u) != 0u, rsc_bits,
            comb_sig56, comb_exp, neg_sc, zero_sc, nf_sc);
        u32 sum_zero = (v.acc == 0LL) ? 1u : 0u;
        u32 sum_neg  = (v.acc < 0LL) ? 1u : 0u;
        StickyAccI64 scaled = (sum_zero == 0u && nf_sc == 0u && zero_sc == 0u)
            ? apply_int_post_scale_sig56_sticky_i64(v, comb_sig56, comb_exp, neg_sc)
            : sticky_acc_i64_zero();
        u32 zero_neg = (sum_zero != 0u || zero_sc != 0u) ? ((sum_neg ^ neg_sc) & 1u) : 0u;
        u32 nonfin_bits = 0u;
        if (nf_sc != 0u) {
            u32 lhs = (sum_zero != 0u) ? (sum_neg << 31u) : ((sum_neg << 31u) | w64_vgpr_const(0x3F800000u));
            nonfin_bits = ieee_nonfin_mul_bits_int(lhs, nf_sc);
        }
        if (((efl & 8u) != 0u) && (ep_pass == 1u || bias_inv_ps_bits != 0u)) {
            u32 b_mag = bb_bits & w64_vgpr_const(0x7FFFFFFFu);
            if (nonfin_bits != 0u || b_mag >= w64_vgpr_const(0x7F800000u)) {
                u32 lhs = (nonfin_bits != 0u)
                    ? nonfin_bits
                    : ((scaled.acc == 0LL) ? (zero_neg << 31u) : ((scaled.acc < 0LL) ? w64_vgpr_const(0xBF800000u) : w64_vgpr_const(0x3F800000u)));
                nonfin_bits = ieee_nonfin_add_bits_int(lhs, bb_bits);
            } else if (b_mag == 0u) {
                if (scaled.acc == 0LL) zero_neg &= (bb_bits >> 31u);
            } else {
                StickyAccI64 bu = unpack_ieee_f32_bits_to_sticky_i64(bb_bits);
                i64 bs = bu.acc; i32 be = bu.exp2;
                if (ep_pass == 0u && bias_inv_ps_bits != w64_vgpr_const(0x3F800000u)) {
                    mul_dyadic_w_by_f32_bits_cdna(bs, be, bias_inv_ps_bits);
                }
                scaled = sticky_acc_i64_merge(scaled, sticky_acc_i64_from_i64(bs, be));
                if (scaled.acc == 0LL) zero_neg = 0u;
            }
        }
        u32 enc = (nonfin_bits == 0u && scaled.acc == 0LL)
            ? ((zero_neg != 0u) ? ((p_dt == LSI4_GPU_DTYPE_F32) ? w64_vgpr_const(0x80000000u) : w64_vgpr_const(0x8000u)) : 0u)
            : encode_sticky_or_nonfin_to_dtype_int(scaled, nonfin_bits, p_dt);
        if (ep_pass == 0u) {
            scores_u32[score_row_base + r] = enc;
        } else {
            u32 dst_idx = out_row_base + r;
            if (out_dtype == LSI4_GPU_DTYPE_F32) {
                y_out_u32[dst_idx] = enc;
            } else if (((out_row_base & 1u) == 0u) && ((rm | 1u) < M)) {
                if ((r & 1u) == 0u) prev_lo16 = enc;
                else y_out_u32[(dst_idx - 1u) >> 1u] = pack_u16_pair_perm_07060302(prev_lo16, enc);
            } else {
                atomic_write_u16_slot_v3(y_out_u32, dst_idx, enc);
            }
        }
    }
}

template <bool USE_U128, bool IS_SUBFMT7_FAM>
static __attribute__((always_inline)) void run_cdna_funnel_pass3_mc(
    __attribute__((address_space(3))) CdnaFunnelMcLds<USE_U128>& lds,
    const u32* __restrict__ planes_u32,
    const u32* __restrict__ plan_desc_u32,
    const u32* __restrict__ surv_indices,
    const u32* __restrict__ n_surv_per_col,
    const u32* __restrict__ act_nat_tiles_u32,
    const u32* __restrict__ act_h64_tiles_u32,
    const u32* __restrict__ bias_u32,
    u32* __restrict__ y_out_u32,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 row_offset,
    u32 out_row_stride
) {
    u32 num_b64_s = (K + 63u) >> 6u;
    planes_u32 = pin_ptr_to_vgpr(planes_u32);
    plan_desc_u32 = pin_ptr_to_vgpr(plan_desc_u32);
    surv_indices = pin_ptr_to_vgpr(surv_indices);
    n_surv_per_col = pin_ptr_to_vgpr(n_surv_per_col);
    act_nat_tiles_u32 = pin_ptr_to_vgpr(act_nat_tiles_u32);
    act_h64_tiles_u32 = pin_ptr_to_vgpr(act_h64_tiles_u32);

    u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    if (lane == 0u) {
        u64 b64 = (u64)bias_u32;
        u64 y64 = (u64)y_out_u32;
        lds.wg_args[0] = tot_sig32;
        lds.wg_args[1] = tot_exp_flags;
        lds.wg_args[2] = out_row_stride;
        lds.wg_args[3] = (u32)b64;
        lds.wg_args[4] = (u32)(b64 >> 32u);
        lds.wg_args[5] = (u32)y64;
        lds.wg_args[6] = (u32)(y64 >> 32u);
        lds.wg_args[7] = dtypes_packed;
    }
    _wave64_lds_fence();

    u32 native_dtype = opaque_u32_v(dtypes_packed & 0xFFu);
    M = opaque_u32_v(M);
    N = opaque_u32_v(N);
    K = opaque_u32_v(K);
    call_flags = opaque_u32_v(call_flags);
    row_offset = opaque_u32_v(row_offset);

    u32 id16 = lane & 15u, group = lane >> 4u;
    u32 wg_x = opaque_u32_v(__builtin_amdgcn_workgroup_id_x());
    u32 wg_y = opaque_u32_v(__builtin_amdgcn_workgroup_id_y());

    u32 row_ld = 0u, tok_n = 0u;
    u32 rv_u = 0u, tv_u = 0u, dp_u = 0u;

    if (surv_indices != nullptr) {
        if (wg_x >= N) return;
        u32 surv_cap = call_flags >> LSI4_MC_CALL_SPLITK_SHIFT;
        u32 ns = opaque_u32_v(n_surv_per_col[wg_x]);
        bool overflow_dense = (ns > surv_cap);
        u32 eff_cnt = overflow_dense ? M : ns;
        if (wg_y * 16u >= eff_cnt) return;
        u32 slot = wg_y * 16u + id16;
        if (overflow_dense) {
            row_ld = slot; rv_u = (row_ld < M) ? 1u : 0u;
        } else if (slot < ns) {
            u32 r_idx = surv_indices[wg_x * surv_cap + slot];
            if ((call_flags & 4u) != 0u) {
                if (r_idx >= row_offset && r_idx < row_offset + M) { row_ld = r_idx - row_offset; rv_u = 1u; }
            } else if (r_idx < M) {
                row_ld = r_idx; rv_u = 1u;
            }
        }
        if (__builtin_amdgcn_ballot_w64(rv_u != 0u) == 0ULL) return;
        tok_n = wg_x; tv_u = (id16 == 0u) ? 1u : 0u;
    } else {
        if (wg_y * 16u >= M) return;
        row_ld = wg_y * 16u + id16; rv_u = (row_ld < M) ? 1u : 0u;
        tok_n = wg_x * 16u + id16; tv_u = (tok_n < N) ? 1u : 0u;
        dp_u = 1u;
    }

    u32 planes_len = opaque_u32_v(plan_desc_u32[LSI4_V3_DESC_PLANES_BYTE_LEN]);
    if (planes_len == 0u) return;
    u32 max_words = (planes_len + 3u) >> 2u;
    const u32* mc_plan_u32 = IS_SUBFMT7_FAM ? load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_MC_PLAN_PTR_LO) : nullptr;
    u32 static_flags = opaque_u32_v(plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS]);
    u32 comp_cfg0 = opaque_u32_v(plan_desc_u32[LSI4_V3_DESC_COMPANION_DTYPE_CFG]);
    bool per_row_comp_only = ((static_flags & 2u) != 0u)
        && (opaque_u32_v((comp_cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (opaque_u32_v((comp_cfg0 >> 8u) & 0xFFu) == 0u);
    u32 hb_u = (static_flags & 1u);
    u32 ib_u = ((call_flags & 2u) != 0u) ? 1u : 0u;
    u32 am_u = ((call_flags & LSI4_MC_CALL_ACCUMULATE) != 0u) ? 1u : 0u;
    // ffl: bit0=row_valid, bit1=tok_valid, bit2=dense_pair_ok, bit3=has_plane_b, bit4=inc_b, bit5=acc_mode
    u32 ffl = opaque_u32_v(rv_u | (tv_u << 1u) | (dp_u << 2u) | (hb_u << 3u) | (ib_u << 4u) | (am_u << 5u));

    const u32* tile_dir_u32 = (IS_SUBFMT7_FAM && mc_plan_u32 != nullptr) ? pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO)) : nullptr;
    const u32* blk_dir_a_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_A_PTR_LO));
    const u32* blk_dir_b_u32 = ((ffl & 24u) == 24u) ? pin_ptr_to_vgpr(load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_B_PTR_LO)) : nullptr;
    const u32* row_sc_u32 = per_row_comp_only ? pin_ptr_to_vgpr(load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_SCALE_PTR_LO)) : nullptr;
    u32 row_sc_dt = per_row_comp_only ? opaque_u32_v(comp_cfg0 & 0xFFu) : 0u;

    u32 E_bits = 8u, P_bits = 7u;
    if (native_dtype == LSI4_GPU_DTYPE_F16) { E_bits = 5u; P_bits = 10u; }
    else if (native_dtype == LSI4_GPU_DTYPE_F32) { E_bits = 8u; P_bits = 23u; }
    else if (native_dtype == LSI4_GPU_DTYPE_F8_E5M2) { E_bits = 5u; P_bits = 2u; }
    else if (native_dtype == LSI4_GPU_DTYPE_F8_E4M3) { E_bits = 4u; P_bits = 3u; }

    u32 num_b64 = opaque_u32_v(num_b64_s);
    constexpr u32 N_RGRP = USE_U128 ? 4u : 2u;
    constexpr u32 R_CNT  = USE_U128 ? 1u : 2u;

    #pragma clang loop unroll(disable)
    for (u32 r_grp = 0u; r_grp < N_RGRP; ++r_grp) {
        u32 r_beg = r_grp * R_CNT;
        StickyAccI64 acc0 = sticky_acc_i64_zero();
        StickyAccI64 acc1 = sticky_acc_i64_zero();
        StickySuperAccI128 acc128 = sticky_superacc_i128_zero();
        if (group == 0u) lds.q_exp_s[id16] = ((ffl & 1u) != 0u) ? (i32)row_ld : -1;
        _wave64_lds_fence();
        i32 rm0_s = lds.q_exp_s[group * 4u + r_beg];
        i32 rm1_s = (!USE_U128) ? lds.q_exp_s[group * 4u + r_beg + 1u] : -1;
        _wave64_lds_fence();

        #pragma clang loop unroll(disable)
        for (u32 blk64 = 0u; blk64 < num_b64_s; ++blk64) {
            #pragma clang loop unroll(disable)
            for (u32 g = 0u; g < 4u; ++g) {
                u64 lp64 = 0ULL;
                u32 sgn_mask4 = 0u, row_is_h64 = 0u;
                u32 kg_base = blk64 * 64u + g * 16u + group * 4u;
                #pragma clang loop unroll(disable)
                for (u32 j = 0u; j < 4u; ++j) {
                    u32 s32 = 0u, sgn = 0u, h64 = 0u; i32 le = -32768;
                    if ((ffl & 1u) != 0u) {
                        decode_funnel_elem_sig32_cdna<true, IS_SUBFMT7_FAM>(
                            planes_u32, max_words, planes_len, plan_desc_u32, mc_plan_u32,
                            tile_dir_u32, blk_dir_a_u32, blk_dir_b_u32,
                            row_ld, kg_base + j, M, K, native_dtype, E_bits, P_bits,
                            (ffl & 16u) != 0u, (ffl & 8u) != 0u, s32, le, sgn, h64);
                    }
                    lds.rem_sig[j][lane] = s32;
                    lp64 |= ((u64)((u32)le & 0xFFFFu) << (j * 16u));
                    sgn_mask4 |= (sgn << j);
                    row_is_h64 |= h64;
                }
                row_is_h64 |= (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ 32u) << 2u), (i32)row_is_h64);
                row_is_h64 |= (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ 16u) << 2u), (i32)row_is_h64);
                peel_mfma_iu8_subblock_cdna<USE_U128>(
                    lds, acc0, acc1, acc128, lp64, sgn_mask4, row_is_h64,
                    act_nat_tiles_u32, act_h64_tiles_u32, lane, id16, group, tok_n, (ffl >> 1u) & 1u, num_b64, blk64, g, r_beg);
            }
        }
        if ((ffl & 2u) == 0u) continue;

        u32 tot_sig_ep = opaque_u32_v(lds.wg_args[0]);
        u32 tot_ef_ep  = opaque_u32_v(lds.wg_args[1]);
        u32 rstr_ep    = opaque_u32_v(lds.wg_args[2]);
        const u32* ep_bias_u32 = pin_ptr_to_vgpr((const void*)(((u64)lds.wg_args[4] << 32u) | (u64)lds.wg_args[3]));
        u32* ep_yout_u32 = (u32*)pin_ptr_to_vgpr((const void*)(((u64)lds.wg_args[6] << 32u) | (u64)lds.wg_args[5]));
        u32 dt_ep      = opaque_u32_v(lds.wg_args[7]);
        u32 out_dtype  = opaque_u32_v((dt_ep >> 16u) & 0xFFu);
        u32 bias_dtype = opaque_u32_v((dt_ep >> 24u) & 0xFFu);
        u32 eff_stride = (rstr_ep >= row_offset + M) ? rstr_ep : (row_offset + M);

        u32 prev_lo16 = 0u;
        u32 dense_out_base = tok_n * eff_stride + row_offset + wg_y * 16u + group * 4u;

        #pragma clang loop unroll(disable)
        for (u32 r_loc = 0u; r_loc < R_CNT; ++r_loc) {
            u32 r = r_beg + r_loc;
            i32 rm_signed = (r_loc == 0u) ? rm0_s : rm1_s;
            if (rm_signed < 0) continue;
            u32 rm = (u32)rm_signed;
            u32 dst_idx = tok_n * eff_stride + row_offset + rm;
            StickyAccI64 v = (r_loc == 0u) ? acc0 : acc1;
            StickySuperAccI128 v128 = acc128;

            u32 nonfin_bits = 0u, zero_neg = 0u, rsc_bits = 0x3F800000u;
            #pragma clang loop unroll(disable)
            for (u32 step = 0u; step < 4u; ++step) {
                if (step == 1u) {
                    u64 comb_sig56 = 0ULL; i32 comb_exp = 0;
                    u32 neg_sc = 0u, zero_sc = 0u, nf_sc = 0u;
                    combine_post_sig32_and_row_sc_int(
                        tot_sig_ep, tot_ef_ep, row_sc_u32 != nullptr, rsc_bits,
                        comb_sig56, comb_exp, neg_sc, zero_sc, nf_sc);
                    u32 s_zero = USE_U128 ? (((v128.hi | v128.lo) == 0ULL) ? 1u : 0u) : ((v.acc == 0LL) ? 1u : 0u);
                    u32 s_neg  = USE_U128 ? (v128.sign & 1u) : ((v.acc < 0LL) ? 1u : 0u);
                    if (nf_sc != 0u) {
                        u32 lhs = (s_zero != 0u) ? (s_neg << 31u) : ((s_neg << 31u) | 0x3F800000u);
                        nonfin_bits = ieee_nonfin_mul_bits_int(lhs, nf_sc);
                        v = sticky_acc_i64_zero();
                    } else if (zero_sc != 0u || s_zero != 0u) {
                        v = sticky_acc_i64_zero();
                        zero_neg = (s_neg ^ neg_sc) & 1u;
                    } else if constexpr (USE_U128) {
                        v = apply_int_post_scale_sig56_u128_to_i64(v128, comb_sig56, comb_exp, neg_sc);
                    } else {
                        v = apply_int_post_scale_sig56_sticky_i64(v, comb_sig56, comb_exp, neg_sc);
                    }
                    continue;
                }
                bool en = (step == 0u) ? (row_sc_u32 != nullptr)
                        : ((step == 2u) ? (ep_bias_u32 != nullptr && bias_dtype != 0u) : ((ffl & 32u) != 0u));
                if (!en) continue;
                const u32* ld_ptr = (step == 0u) ? row_sc_u32 : ((step == 2u) ? ep_bias_u32 : ep_yout_u32);
                u32 ld_dt = (step == 0u) ? row_sc_dt : ((step == 2u) ? bias_dtype : out_dtype);
                u32 fbits = load_funnel_f32_bits_cdna<!USE_U128>(ld_ptr, (step == 3u) ? dst_idx : rm, ld_dt);
                if (step == 0u) { rsc_bits = fbits; continue; }
                u32 fmag = fbits & 0x7FFFFFFFu;
                if (nonfin_bits != 0u || fmag >= 0x7F800000u) {
                    u32 lhs = (nonfin_bits != 0u) ? nonfin_bits : ((v.acc == 0LL) ? (zero_neg << 31u) : ((v.acc < 0LL) ? 0xBF800000u : 0x3F800000u));
                    nonfin_bits = ieee_nonfin_add_bits_int(lhs, fbits);
                } else if (fmag == 0u) {
                    if (v.acc == 0LL) zero_neg &= (fbits >> 31u);
                } else {
                    v = sticky_acc_i64_merge(v, unpack_ieee_f32_bits_to_sticky_i64(fbits));
                    if (v.acc == 0LL) zero_neg = 0u;
                }
            }

            u32 enc = (nonfin_bits == 0u && v.acc == 0LL)
                ? ((zero_neg != 0u) ? ((out_dtype == LSI4_GPU_DTYPE_F32) ? 0x80000000u : 0x8000u) : 0u)
                : encode_sticky_or_nonfin_to_dtype_int(v, nonfin_bits, out_dtype);

            if (out_dtype == LSI4_GPU_DTYPE_F32) {
                ep_yout_u32[dst_idx] = enc;
            } else if (!USE_U128 && ((ffl & 36u) == 4u) && ((dense_out_base & 1u) == 0u) && ((rm | 1u) < M)) {
                if ((r & 1u) == 0u) prev_lo16 = enc;
                else ep_yout_u32[(dst_idx - 1u) >> 1u] = pack_u16_pair_perm_07060302(prev_lo16, enc);
            } else {
                atomic_write_u16_slot_v3(ep_yout_u32, dst_idx, enc);
            }
        }
        _wave64_lds_fence();
    }
}

// ExactFunnel Pass-1 CDNA Wave64 Matrix-Core Plane-A evaluator (<16 KB .text) for two-plane SPLIT3/raw.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_cdna_funnel_plane_a_mc.
// Calls: decode_funnel_elem_sig32_cdna<false, false>, peel_mfma_iu8_subblock_cdna<false>,
//   finish_funnel_plane_a_epilogue_cdna.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_funnel_plane_a_mc_f32(
    const u32* __restrict__ planes_u32,
    const u32* __restrict__ plan_desc_u32,
    const u32* __restrict__ act_nat_tiles_u32,
    const u32* __restrict__ act_h64_tiles_u32,
    const u32* __restrict__ bias_u32,
    f32* __restrict__ scores_colmajor,
    u32* __restrict__ y_out_u32,
    u32 s2_sig32,
    u32 s2_exp_flags,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 bias_inv_ps_bits,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 row_offset,
    u32 out_row_stride
) {
    __lds CdnaFunnelMcLds<false> lds;
    planes_u32 = pin_ptr_to_vgpr(planes_u32);
    plan_desc_u32 = pin_ptr_to_vgpr(plan_desc_u32);
    act_nat_tiles_u32 = pin_ptr_to_vgpr(act_nat_tiles_u32);
    act_h64_tiles_u32 = pin_ptr_to_vgpr(act_h64_tiles_u32);
    bias_u32 = pin_ptr_to_vgpr(bias_u32);
    scores_colmajor = (f32*)pin_ptr_to_vgpr(scores_colmajor);
    y_out_u32 = (u32*)pin_ptr_to_vgpr(y_out_u32);
    u32 num_b64_s = (K + 63u) >> 6u;
    s2_sig32 = opaque_u32_v(s2_sig32);
    s2_exp_flags = opaque_u32_v(s2_exp_flags);
    tot_sig32 = opaque_u32_v(tot_sig32);
    tot_exp_flags = opaque_u32_v(tot_exp_flags);
    bias_inv_ps_bits = opaque_u32_v(bias_inv_ps_bits);
    M = opaque_u32_v(M);
    N = opaque_u32_v(N);
    K = opaque_u32_v(K);
    dtypes_packed = opaque_u32_v(dtypes_packed);
    row_offset = opaque_u32_v(row_offset);
    out_row_stride = opaque_u32_v(out_row_stride);

    u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 tile_n = opaque_u32_v(__builtin_amdgcn_workgroup_id_x());
    u32 tile_m = opaque_u32_v(__builtin_amdgcn_workgroup_id_y());
    if (tile_m * 16u >= M) return;
    u32 planes_len = opaque_u32_v(plan_desc_u32[LSI4_V3_DESC_PLANES_BYTE_LEN]);
    if (planes_len == 0u) return;
    u32 max_words = (planes_len + 3u) >> 2u;
    u32 static_flags = opaque_u32_v(plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS]);
    u32 comp_cfg0 = opaque_u32_v(plan_desc_u32[LSI4_V3_DESC_COMPANION_DTYPE_CFG]);
    bool per_row_comp_only = ((static_flags & 2u) != 0u)
        && (opaque_u32_v((comp_cfg0 >> 16u) & w64_vgpr_const(0xFFu)) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (opaque_u32_v((comp_cfg0 >> 8u) & w64_vgpr_const(0xFFu)) == 0u);
    const u32* blk_dir_a_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_A_PTR_LO));
    const u32* row_sc_u32 = per_row_comp_only ? pin_ptr_to_vgpr(load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_SCALE_PTR_LO)) : nullptr;
    u32 row_sc_dt = per_row_comp_only ? opaque_u32_v(comp_cfg0 & w64_vgpr_const(0xFFu)) : 0u;

    u32 native_dtype = opaque_u32_v(dtypes_packed & w64_vgpr_const(0xFFu));
    u32 out_dtype = opaque_u32_v((dtypes_packed >> 16u) & w64_vgpr_const(0xFFu));
    u32 bias_dtype = opaque_u32_v((dtypes_packed >> 24u) & w64_vgpr_const(0xFFu));
    u32 E_bits = 8u, P_bits = 7u;
    if (native_dtype == LSI4_GPU_DTYPE_F16) { E_bits = 5u; P_bits = 10u; }
    else if (native_dtype == LSI4_GPU_DTYPE_F32) { E_bits = 8u; P_bits = 23u; }
    else if (native_dtype == LSI4_GPU_DTYPE_F8_E5M2) { E_bits = 5u; P_bits = 2u; }
    else if (native_dtype == LSI4_GPU_DTYPE_F8_E4M3) { E_bits = 4u; P_bits = 3u; }

    u32 id16 = lane & 15u;
    u32 group = lane >> 4u;
    u32 row_ld = tile_m * 16u + id16;
    u32 tok_n = tile_n * 16u + id16;
    u32 tok_valid_u = opaque_u32_v((tok_n < N) ? 1u : 0u);
    u32 num_b64 = opaque_u32_v(num_b64_s);
    u32 eff_stride = (out_row_stride >= row_offset + M) ? out_row_stride : (row_offset + M);

    #pragma clang loop unroll(disable)
    for (u32 r_grp = 0u; r_grp < 2u; ++r_grp) {
        u32 r_beg = r_grp * 2u;
        StickyAccI64 acc0 = sticky_acc_i64_zero();
        StickyAccI64 acc1 = sticky_acc_i64_zero();
        StickySuperAccI128 unused128 = sticky_superacc_i128_zero();
        _wave64_lds_fence();

        #pragma clang loop unroll(disable)
        for (u32 blk64 = 0u; blk64 < num_b64_s; ++blk64) {
            #pragma clang loop unroll(disable)
            for (u32 g = 0u; g < 4u; ++g) {
                u64 lp64 = 0ULL;
                u32 sgn_mask4 = 0u, row_is_h64 = 0u;
                u32 kg_base = blk64 * 64u + g * 16u + group * 4u;
                #pragma clang loop unroll(disable)
                for (u32 j = 0u; j < 4u; ++j) {
                    u32 s32 = 0u, sgn = 0u, h64 = 0u; i32 le = -32768;
                    decode_funnel_elem_sig32_cdna<false, false>(
                        planes_u32, max_words, planes_len, plan_desc_u32, nullptr,
                        nullptr, blk_dir_a_u32, nullptr,
                        row_ld, kg_base + j, M, K, native_dtype, E_bits, P_bits,
                        false, false, s32, le, sgn, h64);
                    lds.rem_sig[j][lane] = s32;
                    lp64 |= ((u64)((u32)le & 0xFFFFu) << (j * 16u));
                    sgn_mask4 |= (sgn << j);
                    row_is_h64 |= h64;
                }
                row_is_h64 |= (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ 32u) << 2u), (i32)row_is_h64);
                row_is_h64 |= (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ 16u) << 2u), (i32)row_is_h64);
                peel_mfma_iu8_subblock_cdna<false>(
                    lds, acc0, acc1, unused128, lp64, sgn_mask4, row_is_h64,
                    act_nat_tiles_u32, act_h64_tiles_u32, lane, id16, group, tok_n, tok_valid_u, num_b64, blk64, g, r_beg);
            }
        }
        if (tok_valid_u == 0u) continue;
        u32 row_base = tile_m * 16u + group * 4u;
        u32 score_row_base = tok_n * ((scores_colmajor != nullptr && out_row_stride == 0u) ? M : eff_stride) + row_offset + row_base;
        u32 out_row_base = tok_n * eff_stride + row_offset + row_base;
        u32 prev_lo16 = 0u;
        #pragma clang loop unroll(disable)
        for (u32 r_loc = 0u; r_loc < 2u; ++r_loc) {
            u32 r = r_beg + r_loc, rm = row_base + r;
            if (rm >= M) continue;
            StickyAccI64 v = (r_loc == 0u) ? acc0 : acc1;
            finish_funnel_plane_a_epilogue_cdna(
                v, r, rm, M, row_sc_u32, row_sc_dt, bias_u32, bias_dtype,
                s2_sig32, s2_exp_flags, tot_sig32, tot_exp_flags, bias_inv_ps_bits,
                out_dtype, (u32*)scores_colmajor, score_row_base, y_out_u32, out_row_base, prev_lo16);
        }
        _wave64_lds_fence();
    }
}

// ExactFunnel Pass-1 CDNA Wave64 direct subfmt 7 (INT8 dense + T0_ZERO) Matrix-Core kernel (<16 KB).
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_cdna_funnel_subfmt7_pa_mc.
// Calls: cdna_mfma_iu8_k64, finish_funnel_plane_a_epilogue_cdna.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_funnel_int8_plane_a_mc_f32(
    const u32* __restrict__ planes_u32,
    const u32* __restrict__ plan_desc_u32,
    const u32* __restrict__ act_nat_tiles_u32,
    const u32* __restrict__ act_h64_tiles_u32,
    const u32* __restrict__ bias_u32,
    f32* __restrict__ scores_colmajor,
    u32* __restrict__ y_out_u32,
    u32 s2_sig32,
    u32 s2_exp_flags,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 bias_inv_ps_bits,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 row_offset,
    u32 out_row_stride
) {
    __lds CdnaMcSpecLds<false, false> lds;
    planes_u32 = pin_ptr_to_vgpr(planes_u32);
    plan_desc_u32 = pin_ptr_to_vgpr(plan_desc_u32);
    act_nat_tiles_u32 = pin_ptr_to_vgpr(act_nat_tiles_u32);
    act_h64_tiles_u32 = pin_ptr_to_vgpr(act_h64_tiles_u32);
    bias_u32 = pin_ptr_to_vgpr(bias_u32);
    scores_colmajor = (f32*)pin_ptr_to_vgpr(scores_colmajor);
    y_out_u32 = (u32*)pin_ptr_to_vgpr(y_out_u32);
    s2_sig32 = opaque_u32_v(s2_sig32);
    s2_exp_flags = opaque_u32_v(s2_exp_flags);
    tot_sig32 = opaque_u32_v(tot_sig32);
    tot_exp_flags = opaque_u32_v(tot_exp_flags);
    bias_inv_ps_bits = opaque_u32_v(bias_inv_ps_bits);
    M = opaque_u32_v(M);
    N = opaque_u32_v(N);
    K = opaque_u32_v(K);
    dtypes_packed = opaque_u32_v(dtypes_packed);
    row_offset = opaque_u32_v(row_offset);
    out_row_stride = opaque_u32_v(out_row_stride);

    u32 lane = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 tile_n = opaque_u32_v(__builtin_amdgcn_workgroup_id_x());
    u32 tile_m = opaque_u32_v(__builtin_amdgcn_workgroup_id_y());
    if (tile_m * 16u >= M) return;
    const u32* mc_plan_u32 = load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_MC_PLAN_PTR_LO);
    if (mc_plan_u32 == nullptr) return;
    const u32* tile_dir_u32 = load_vptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
    u32 bkt_cnt = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
    u32 static_flags = opaque_u32_v(plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS]);
    u32 comp_cfg0 = opaque_u32_v(plan_desc_u32[LSI4_V3_DESC_COMPANION_DTYPE_CFG]);
    bool per_row_comp_only = ((static_flags & 2u) != 0u)
        && (opaque_u32_v((comp_cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (opaque_u32_v((comp_cfg0 >> 8u) & 0xFFu) == 0u);
    const u32* row_sc_u32 = per_row_comp_only ? load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_SCALE_PTR_LO) : nullptr;
    u32 row_sc_dt = per_row_comp_only ? opaque_u32_v(comp_cfg0 & 0xFFu) : 0u;
    u32 out_dtype = opaque_u32_v((dtypes_packed >> 16u) & 0xFFu);
    u32 bias_dtype = opaque_u32_v((dtypes_packed >> 24u) & 0xFFu);
    u32 id16 = lane & 15u, group = lane >> 4u;
    u32 tok_n = tile_n * 16u + id16;
    u32 tok_valid_u = opaque_u32_v((tok_n < N) ? 1u : 0u);
    u32 num_b64 = (K + 63u) >> 6u;
    u32 eff_stride = (out_row_stride >= row_offset + M) ? out_row_stride : (row_offset + M);
    i32x4 zero_c = {0, 0, 0, 0};

    zero_cdna_mc_spec_lds_acc<false, false>(lds, lane);
    #pragma clang loop unroll(disable)
    for (u32 blk64 = 0u; blk64 < num_b64; ++blk64) {
        u32 tile_id = tile_m * num_b64 + blk64;
        u32 t_idx = tile_id, b_idx = 0u, dir_sub = 0xFFu;
        if (tile_dir_u32 != nullptr) {
            t_idx = tile_dir_u32[tile_id * 2u + 0u];
            u32 bmeta = tile_dir_u32[tile_id * 2u + 1u];
            dir_sub = opaque_u32_v((bmeta >> 8u) & 0xFFu);
            b_idx = opaque_u32_v(bmeta & 0xFFu);
        }
        if (dir_sub == LSI4_GPU_TILE_SUBFMT_ZERO || b_idx >= bkt_cnt) continue;
        u32 bbase = LSI4_MC_HEADER_WORDS + b_idx * LSI4_MC_BUCKET_WORDS;
        u32 cfg4 = opaque_u32_v(mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
        if (opaque_u32_v(cfg4 & 0xFFu) != LSI4_GPU_TILE_SUBFMT_DENSE_INT8) continue;
        u32 scale_fmt = opaque_u32_v((cfg4 >> 8u) & 0xFFu);
        u32 va_slices = opaque_u32_v((cfg4 >> 16u) & 0xFFu);
        u32 is_h64 = (mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG] >> 8u) & 1u;
        u32 p_off = mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF];
        u32 va_rel = mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF];
        u32 sc_rel = mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF];
        u32 sc_stride = (scale_fmt == 1u) ? 32u : ((scale_fmt == 2u || scale_fmt == 3u) ? 64u : ((scale_fmt == 4u) ? 128u : ((scale_fmt == 5u) ? 16u : 0u)));
        const u32* sc_ptr = planes_u32 + ((p_off + sc_rel + t_idx * sc_stride) >> 2u);
        const i32x2* va_base = (const i32x2*)(planes_u32 + ((p_off + va_rel + t_idx * va_slices * 256u) >> 2u));
        const u32* act_src = (is_h64 != 0u) ? act_h64_tiles_u32 : act_nat_tiles_u32;
        if (act_src == nullptr) continue;
        const u32* act_gmem = ptr_add_u32_masked(act_src, (((tok_valid_u != 0u) ? tok_n : 0u) * num_b64 + blk64) * CDNA_ACT_TILE_U32_STRIDE);
        if (__builtin_amdgcn_ballot_w64(((tok_valid_u != 0u) ? act_gmem[LSI4_CDNA_ACT_MAX_ABS_BITS_WORD] : 0u) != 0u) == 0ULL) continue;
        u32 act_flags = (tok_valid_u != 0u) ? act_gmem[LSI4_CDNA_ACT_FLAGS_WORD] : 0u;
        bool skip_b1 = (__builtin_amdgcn_ballot_w64((tok_valid_u != 0u) && ((act_flags & 8u) == 0u)) == 0ULL);
        bool b0_any = (__builtin_amdgcn_ballot_w64((tok_valid_u != 0u) && ((act_flags & 1u) != 0u)) != 0ULL);
        bool sx_zero = false;
        i32 sx16_exp = ieee_pow2_bits_to_exp2_int((tok_valid_u != 0u) ? act_gmem[LSI4_CDNA_ACT_SCALE_X16_WORD] : 0u, sx_zero);
        u32 sfl = opaque_u32_v((((tok_valid_u != 0u) && !sx_zero) ? 1u : 0u) | (skip_b1 ? 2u : 0u) | (b0_any ? 4u : 0u));

        i32x2 lo8 = va_base[group * 32u + id16];
        i32x2 hi8 = va_base[group * 32u + 16u + id16];
        i32x4 va = {lo8[0], lo8[1], hi8[0], hi8[1]};
        i32x4 vb2 = ((sfl & 1u) != 0u) ? ((const i32x4*)ptr_add_u32_masked(act_gmem, LSI4_CDNA_ACT_IU8_B2_OFF))[group] : zero_c;
        i32x4 vb1 = ((sfl & 3u) == 1u) ? ((const i32x4*)ptr_add_u32_masked(act_gmem, LSI4_CDNA_ACT_IU8_B1_OFF))[group] : zero_c;
        i32x4 vb0 = ((sfl & 5u) == 5u) ? ((const i32x4*)ptr_add_u32_masked(act_gmem, LSI4_CDNA_ACT_IU8_B0_OFF))[group] : zero_c;
        i32x4 cb2 = cdna_mfma_iu8_k64(1u, va, 1u, vb2);
        i32x4 cb1 = ((sfl & 2u) != 0u) ? zero_c : cdna_mfma_iu8_k64(1u, va, 0u, vb1);
        i32x4 cb0 = ((sfl & 4u) != 0u) ? cdna_mfma_iu8_k64(1u, va, 0u, vb0) : zero_c;

        #pragma clang loop unroll(disable)
        for (u32 r = 0u; r < 4u; ++r) {
            u32 r16 = group * 4u + r;
            if ((sfl & 1u) != 0u) {
                i64 d64 = ((sfl & 4u) != 0u) ? ((shl_i64_safe((i64)cb2[r], 16u) + shl_i64_safe((i64)cb1[r], 8u)) + (i64)cb0[r])
                                              : (shl_i64_safe((i64)cb2[r], 8u) + (i64)cb1[r]);
                StickyAccI64 dg = sticky_acc_i64_from_i64(d64, sx16_exp - (((sfl & 4u) != 0u) ? 8 : 0));
                if (dg.acc != 0LL && scale_fmt != LSI4_GPU_TILE_SCALE_NONE) {
                    if (scale_fmt == LSI4_GPU_TILE_SCALE_EXP8_16) {
                        u32 e_top = opaque_u32_v((sc_ptr[r16 >> 2u] >> ((r16 & 3u) << 3u)) & 0xFFu);
                        dg = (e_top == 0u) ? sticky_acc_i64_zero() : StickyAccI64{dg.acc, dg.exp2 + (i32)e_top - 141};
                    } else {
                        u32 s_dt = (scale_fmt == 1u) ? LSI4_GPU_DTYPE_BF16 : LSI4_GPU_DTYPE_F32;
                        dg = scale_sticky_f32_bits_compact(dg, load_funnel_f32_bits_cdna(sc_ptr, r16, s_dt));
                    }
                }
                if (dg.acc != 0LL) {
                    StickyAccI64 cur{lds.acc_sig[r][lane], unpack_exp16_slot(lds.acc_exp_pk[r >> 1u][lane], r & 1u)};
                    StickyAccI64 m = sticky_acc_i64_merge(cur, dg);
                    lds.acc_sig[r][lane] = m.acc;
                    lds.acc_exp_pk[r >> 1u][lane] = write_exp16_slot(lds.acc_exp_pk[r >> 1u][lane], r & 1u, m.exp2);
                }
            }
        }
    }
    _wave64_lds_fence();
    if (tok_valid_u == 0u) return;
    u32 row_base = tile_m * 16u + group * 4u;
    u32 score_row_base = tok_n * ((scores_colmajor != nullptr && out_row_stride == 0u) ? M : eff_stride) + row_offset + row_base;
    u32 out_row_base = tok_n * eff_stride + row_offset + row_base;
    u32 prev_lo16 = 0u;
    #pragma clang loop unroll(disable)
    for (u32 r = 0u; r < 4u; ++r) {
        u32 rm = row_base + r;
        if (rm >= M) continue;
        StickyAccI64 v{lds.acc_sig[r][lane], unpack_exp16_slot(lds.acc_exp_pk[r >> 1u][lane], r & 1u)};
        finish_funnel_plane_a_epilogue_cdna(
            v, r, rm, M, row_sc_u32, row_sc_dt, bias_u32, bias_dtype,
            s2_sig32, s2_exp_flags, tot_sig32, tot_exp_flags, bias_inv_ps_bits,
            out_dtype, (u32*)scores_colmajor, score_row_base, y_out_u32, out_row_base, prev_lo16);
    }
}

// ExactFunnel Pass-3 & dense two-plane SPLIT3/raw Matrix-Core kernel for non-FP32 dtypes (<16 KB).
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_cdna_funnel_pass3_mc.
// Calls: run_cdna_funnel_pass3_mc<false, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_funnel_pass3_mc(
    const u32* __restrict__ planes_u32,
    const u32* __restrict__ plan_desc_u32,
    const u32* __restrict__ surv_indices,
    const u32* __restrict__ n_surv_per_col,
    const u32* __restrict__ act_nat_tiles_u32,
    const u32* __restrict__ act_h64_tiles_u32,
    const u32* __restrict__ bias_u32,
    u32* __restrict__ y_out_u32,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 row_offset,
    u32 out_row_stride
) {
    __lds CdnaFunnelMcLds<false> lds;
    run_cdna_funnel_pass3_mc<false, false>(
        lds, planes_u32, plan_desc_u32, surv_indices, n_surv_per_col,
        act_nat_tiles_u32, act_h64_tiles_u32, bias_u32, y_out_u32, tot_sig32, tot_exp_flags,
        M, N, K, dtypes_packed, call_flags, row_offset, out_row_stride);
}

// ExactFunnel Pass-3 & dense two-plane SPLIT3/raw Matrix-Core kernel exclusively for FP32 (<16 KB).
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_cdna_funnel_pass3_fp32_mc.
// Calls: run_cdna_funnel_pass3_mc<true, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_funnel_pass3_fp32_mc(
    const u32* __restrict__ planes_u32,
    const u32* __restrict__ plan_desc_u32,
    const u32* __restrict__ surv_indices,
    const u32* __restrict__ n_surv_per_col,
    const u32* __restrict__ act_nat_tiles_u32,
    const u32* __restrict__ act_h64_tiles_u32,
    const u32* __restrict__ bias_u32,
    u32* __restrict__ y_out_u32,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 row_offset,
    u32 out_row_stride
) {
    __lds CdnaFunnelMcLds<true> lds;
    run_cdna_funnel_pass3_mc<true, false>(
        lds, planes_u32, plan_desc_u32, surv_indices, n_surv_per_col,
        act_nat_tiles_u32, act_h64_tiles_u32, bias_u32, y_out_u32, tot_sig32, tot_exp_flags,
        M, N, K, dtypes_packed, call_flags, row_offset, out_row_stride);
}

// ExactFunnel Pass-3 & dense subfmt 7 + CLZ_KB1/raw Matrix-Core kernel for non-FP32 dtypes (<16 KB).
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_cdna_funnel_subfmt7_p3_mc.
// Calls: run_cdna_funnel_pass3_mc<false, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_funnel_int8_pass3_mc(
    const u32* __restrict__ planes_u32,
    const u32* __restrict__ plan_desc_u32,
    const u32* __restrict__ surv_indices,
    const u32* __restrict__ n_surv_per_col,
    const u32* __restrict__ act_nat_tiles_u32,
    const u32* __restrict__ act_h64_tiles_u32,
    const u32* __restrict__ bias_u32,
    u32* __restrict__ y_out_u32,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 row_offset,
    u32 out_row_stride
) {
    __lds CdnaFunnelMcLds<false> lds;
    run_cdna_funnel_pass3_mc<false, true>(
        lds, planes_u32, plan_desc_u32, surv_indices, n_surv_per_col,
        act_nat_tiles_u32, act_h64_tiles_u32, bias_u32, y_out_u32, tot_sig32, tot_exp_flags,
        M, N, K, dtypes_packed, call_flags, row_offset, out_row_stride);
}

// ExactFunnel Pass-3 & dense subfmt 7 + CLZ_KB1/raw Matrix-Core kernel exclusively for FP32 (<16 KB).
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_cdna_funnel_subfmt7_p3_fp32_mc.
// Calls: run_cdna_funnel_pass3_mc<true, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_funnel_int8_pass3_fp32_mc(
    const u32* __restrict__ planes_u32,
    const u32* __restrict__ plan_desc_u32,
    const u32* __restrict__ surv_indices,
    const u32* __restrict__ n_surv_per_col,
    const u32* __restrict__ act_nat_tiles_u32,
    const u32* __restrict__ act_h64_tiles_u32,
    const u32* __restrict__ bias_u32,
    u32* __restrict__ y_out_u32,
    u32 tot_sig32,
    u32 tot_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 row_offset,
    u32 out_row_stride
) {
    __lds CdnaFunnelMcLds<true> lds;
    run_cdna_funnel_pass3_mc<true, true>(
        lds, planes_u32, plan_desc_u32, surv_indices, n_surv_per_col,
        act_nat_tiles_u32, act_h64_tiles_u32, bias_u32, y_out_u32, tot_sig32, tot_exp_flags,
        M, N, K, dtypes_packed, call_flags, row_offset, out_row_stride);
}

#endif // LSI4_GPU_AMD_CDNA_EXACT_FUNNEL_AND_EMBED_HPP
