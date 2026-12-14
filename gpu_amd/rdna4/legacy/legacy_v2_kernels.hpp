// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/legacy/legacy_v2_kernels.hpp — Stage 5 (RDNA 4 Wave32): Version-0.2 Count-Leading-Zeros
// Octave Dequantizers, Structured 2-of-4 Sparse 4-Bit Matrix-Core GEMM, Direct NVFP4 (E2M1) &
// Baseline BF16 Reference Kernels (capped <= 96 VGPRs, 0 spills, 0 True16 sub-register ops).
//
// What this module computes:
//   Preserves all ten version-0.2 RDNA 4 (gfx1201, gfx1200) benchmark, verification, and legacy
//   container ABI entrypoints bit-for-bit on top of gpu_amd/include/:
//     1. lsi4_clz_dequant_bf16 & lsi4_clz_dequant_f32: Bit-exact count-leading-zeros octave
//        dequantizers for BF16 (3 slices) and FP32 (7 slices) weights.
//     2. lsi4_swmmac_octave_2of4_clz_gemm_f32: 3-mode 2-of-4 structured-sparse INT4 Matrix-Core GEMM using
//        v_swmmac_i32_16x16x64_iu4 + radix-16 Horner slice accumulation + escape fixup.
//     3. lsi4_swmmac_nvfp4_inreg_gemm_f32 & lsi4_nvfp4_inreg_gemv_f32: Direct in-register E2M1
//        (NVFP4 + UE4M3) Dual-INT4 Matrix-Core GEMM and Wave32 coalesced GEMV.
//     4. lsi4_swmmac_funnel_plane_a_gemm_f32, lsi4_swmmac_full_bf16_gemm_f32 &
//        lsi4_funnel_gemv_f32: Version-0.2 two-plane top-octave cascade Matrix-Core GEMMs and GEMV.
//     5. lsi4_native_bf16_gemv_f32 & lsi4_native_bf16_gemm_f32: Pure-32-bit zero-True16 baseline
//        BF16 GEMV and tiled shared-memory GEMM reference kernels.
//
// Why its math is exact:
//   Every signed INT8 activation is split losslessly into signed high 4-bit and unsigned low 4-bit
//   nibbles (x = 16 * x_hi + x_lo), multiplied on 32-bit integer Matrix Cores, and recombined via
//   exact integer shifts before applying exact power-of-two exponent scaling (__builtin_amdgcn_ldexpf).
//
// Used by:
//   - Included last by gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Launched by engine/src/backends/hip/kernel_launchers.rs and engine/src/verification/.
//
// Calls:
//   - Shared primitives in gpu_amd/include/{common_types, integer_float_bijections,
//     sticky_int32_accumulator}.hpp.

#include "../../include/integer_float_bijections.hpp"
#include "../../include/sticky_int32_accumulator.hpp"

static __attribute__((always_inline)) void build_swmmac_operands_from_3mode(
    u32 modes_sels,
    u32 w0,
    u32 w1,
    i32x2& va_out,
    i32& vidx_out
) {
    u32 va0 = 0u;
    u32 va1 = 0u;
    u32 vidx = 0u;
    u32 nib_off = 0u;

    #pragma unroll
    for (u32 q = 0u; q < 4u; ++q) {
        u32 mq = (modes_sels >> (2u * q)) & 3u;
        u32 pay_a = 0u;
        u32 sel_a = 0x4u;
        u32 pay_b = 0u;
        u32 sel_b = 0xEu;

        if (mq == 1u) {
            pay_a = extract_pair_nibbles(w0, w1, nib_off);
            sel_a = (modes_sels >> (8u + 4u * q)) & 0xFu;
            nib_off += 2u;
        } else if (mq == 2u) {
            pay_a = extract_pair_nibbles(w0, w1, nib_off);
            sel_a = 0x4u;
            pay_b = extract_pair_nibbles(w0, w1, nib_off + 2u);
            sel_b = 0xEu;
            nib_off += 4u;
        }

        va0 |= (pay_a << (8u * q));
        va1 |= (pay_b << (8u * q));
        vidx |= (sel_a << (4u * q)) | (sel_b << (16u + 4u * q));
    }

    va_out[0] = (i32)va0;
    va_out[1] = (i32)va1;
    vidx_out = (i32)vidx;
}

static __attribute__((always_inline)) void pack_dense16_nibbles_for_swmmac(
    u32 w0,
    u32 w1,
    i32x2& va_out
) {
    va_out[0] = (i32)__builtin_amdgcn_perm(w1, w0, 0x06040200u);
    va_out[1] = (i32)__builtin_amdgcn_perm(w1, w0, 0x07050301u);
}

static __attribute__((always_inline)) void split_qhi8_pair_to_hi_lo_nibbles(
    u32 qw0,
    u32 qw1,
    u32& hi_out,
    u32& lo_out
) {
    u32 h = 0u;
    u32 l = 0u;
    #pragma unroll
    for (u32 b = 0u; b < 4u; ++b) {
        i32 q0 = sign_extend_i8((qw0 >> (8u * b)) & 0xFFu);
        i32 q1 = sign_extend_i8((qw1 >> (8u * b)) & 0xFFu);
        h |= (((u32)(q0 >> 4) & 0xFu) << (4u * b))
           | (((u32)(q1 >> 4) & 0xFu) << (4u * (b + 4u)));
        l |= (((u32)q0 & 0xFu) << (4u * b))
           | (((u32)q1 & 0xFu) << (4u * (b + 4u)));
    }
    hi_out = h;
    lo_out = l;
}

static __attribute__((always_inline)) void cooperative_load_x_i8_blk_to_lds(
    const u32* __restrict__ x_packed_colmajor,
    u32 tile_n,
    u32 N,
    u32 k_words_per_col,
    u32 blk,
    u32 tid,
    __attribute__((address_space(3))) u32* s_x_raw,
    __attribute__((address_space(3))) i32* s_vb
) {
    if (tid < 64u) {
        u32 col = tid >> 2u;
        u32 w_idx = tid & 3u;
        u32 col_n = tile_n * 16u + col;
        u32 val = (col_n < N) ? x_packed_colmajor[col_n * k_words_per_col + blk * 4u + w_idx] : 0u;
        s_x_raw[tid] = val;
    }
    workgroup_barrier();
    if (tid < 16u) {
        u32 w_in0 = s_x_raw[tid * 4u + 0u];
        u32 w_in1 = s_x_raw[tid * 4u + 1u];
        u32 w_in2 = s_x_raw[tid * 4u + 2u];
        u32 w_in3 = s_x_raw[tid * 4u + 3u];

        u32 hi0 = 0u, lo0 = 0u, hi1 = 0u, lo1 = 0u;
        #pragma unroll
        for (u32 b = 0u; b < 4u; ++b) {
            i32 x0 = sign_extend_i8((w_in0 >> (8u * b)) & 0xFFu);
            i32 x1 = sign_extend_i8((w_in1 >> (8u * b)) & 0xFFu);
            i32 x2 = sign_extend_i8((w_in2 >> (8u * b)) & 0xFFu);
            i32 x3 = sign_extend_i8((w_in3 >> (8u * b)) & 0xFFu);

            hi0 |= (((u32)(x0 >> 4) & 0xFu) << (4u * b))
                 | (((u32)(x1 >> 4) & 0xFu) << (4u * (b + 4u)));
            lo0 |= (((u32)x0 & 0xFu) << (4u * b))
                 | (((u32)x1 & 0xFu) << (4u * (b + 4u)));
            hi1 |= (((u32)(x2 >> 4) & 0xFu) << (4u * b))
                 | (((u32)(x3 >> 4) & 0xFu) << (4u * (b + 4u)));
            lo1 |= (((u32)x2 & 0xFu) << (4u * b))
                 | (((u32)x3 & 0xFu) << (4u * (b + 4u)));
        }
        s_vb[tid * 4u + 0u] = (i32)hi0;
        s_vb[tid * 4u + 1u] = (i32)hi1;
        s_vb[tid * 4u + 2u] = (i32)lo0;
        s_vb[tid * 4u + 3u] = (i32)lo1;
    }
    workgroup_barrier();
}

// Bit-exact Wave32 count-leading-zeros BF16 octave dequantizer + v_perm_b32 pair packer.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_dequant_bf16.
// Calls: clz_dequant_bf16_common<32u>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_clz_dequant_bf16(
    const u32* __restrict__ block_pass_offsets,
    const u32* __restrict__ pass_headers,
    const u32* __restrict__ pass_slices,
    const u32* __restrict__ block_esc_offsets,
    const u32* __restrict__ esc_entries,
    u32* __restrict__ out_bf16_pairs,
    u32 num_pairs
) {
    clz_dequant_bf16_common<32u>(
        block_pass_offsets, pass_headers, pass_slices, block_esc_offsets, esc_entries, out_bf16_pairs, num_pairs);
}

// Bit-exact Wave32 count-leading-zeros FP32 octave dequantizer (7 nibble slices per pass).
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_dequant_f32.
// Calls: clz_dequant_f32_common<32u>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_clz_dequant_f32(
    const u32* __restrict__ block_pass_offsets,
    const u32* __restrict__ pass_headers,
    const u32* __restrict__ pass_slices,
    const u32* __restrict__ block_esc_offsets,
    const u32* __restrict__ esc_indices,
    const u32* __restrict__ esc_raw_bits,
    u32* __restrict__ out_f32_bits,
    u32 num_elems
) {
    clz_dequant_f32_common<32u>(
        block_pass_offsets, pass_headers, pass_slices, block_esc_offsets,
        esc_indices, esc_raw_bits, out_f32_bits, num_elems);
}

// Version-0.2 3-mode 2-of-4 structured-sparse INT4 Matrix-Core GEMM using v_swmmac_i32_16x16x64_iu4.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_gemm.
// Calls: sign_extend_i8, build_swmmac_operands_from_3mode, __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32,
//   horner_step_iu4_hi_lo, __builtin_amdgcn_ldexpf.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void lsi4_swmmac_octave_2of4_clz_gemm_f32(
    const u32* __restrict__ tile_pass_offsets,
    const u32* __restrict__ tp_modes_sels,
    const i32* __restrict__ tp_exp_shifts,
    const u32* __restrict__ tp_slices,
    const u32* __restrict__ x_packed_colmajor,
    const u32* __restrict__ row_esc_offsets,
    const u32* __restrict__ esc_k_indices,
    const f32* __restrict__ esc_w_f32,
    f32* __restrict__ c_out,
    u32 M,
    u32 N,
    u32 K,
    u32 n_slices,
    i32 act_scale_exp
) {
    u32 tile_n = __builtin_amdgcn_workgroup_id_x();
    u32 tile_m = __builtin_amdgcn_workgroup_id_y();
    u32 lane = __builtin_amdgcn_workitem_id_x();
    u32 half = lane >> 4u;
    u32 id16 = lane & 15u;

    if (tile_m * 16u >= M || tile_n * 16u >= N) {
        return;
    }

    f32 acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    u32 num_k_blocks = K >> 4u;
    u32 col_n = tile_n * 16u + id16;
    u32 k_words_per_col = K >> 2u;

    for (u32 blk = 0u; blk < num_k_blocks; ++blk) {
        i32x4 vb_hi = {0, 0, 0, 0};
        i32x4 vb_lo = {0, 0, 0, 0};

        if (half == 0u) {
            const u32* x_col = x_packed_colmajor + col_n * k_words_per_col + blk * 4u;
            u32 w_in0 = x_col[0];
            u32 w_in1 = x_col[1];
            u32 w_in2 = x_col[2];
            u32 w_in3 = x_col[3];

            u32 hi0 = 0u, lo0 = 0u;
            u32 hi1 = 0u, lo1 = 0u;

            #pragma unroll
            for (u32 b = 0u; b < 4u; ++b) {
                i32 x0 = sign_extend_i8((w_in0 >> (8u * b)) & 0xFFu);
                i32 x1 = sign_extend_i8((w_in1 >> (8u * b)) & 0xFFu);
                i32 x2 = sign_extend_i8((w_in2 >> (8u * b)) & 0xFFu);
                i32 x3 = sign_extend_i8((w_in3 >> (8u * b)) & 0xFFu);

                hi0 |= (((u32)(x0 >> 4) & 0xFu) << (4u * b))
                     | (((u32)(x1 >> 4) & 0xFu) << (4u * (b + 4u)));
                lo0 |= (((u32)x0 & 0xFu) << (4u * b))
                     | (((u32)x1 & 0xFu) << (4u * (b + 4u)));

                hi1 |= (((u32)(x2 >> 4) & 0xFu) << (4u * b))
                     | (((u32)(x3 >> 4) & 0xFu) << (4u * (b + 4u)));
                lo1 |= (((u32)x2 & 0xFu) << (4u * b))
                     | (((u32)x3 & 0xFu) << (4u * (b + 4u)));
            }

            vb_hi = {(i32)hi0, (i32)hi1, (i32)hi0, (i32)hi1};
            vb_lo = {(i32)lo0, (i32)lo1, (i32)lo0, (i32)lo1};
        }

        u32 tb_idx = tile_m * num_k_blocks + blk;
        u32 tp_begin = tile_pass_offsets[tb_idx];
        u32 tp_end = tile_pass_offsets[tb_idx + 1u];

        for (u32 tp = tp_begin; tp < tp_end; ++tp) {
            u32 modes_sels = (half == 0u) ? tp_modes_sels[tp * 16u + id16] : 0u;
            i32x8 zero_c = {0, 0, 0, 0, 0, 0, 0, 0};

            const i32* exp_base = tp_exp_shifts + tp * 16u + half * 8u;
            i32x8 group_sum = {0, 0, 0, 0, 0, 0, 0, 0};
            u32 group_cnt = 0u;

            for (u32 step = 0u; step < n_slices; ++step) {
                u32 slice_r = (n_slices - 1u) - step;
                i32x2 va_cur = {0, 0};
                i32 vidx_cur = 0xEEEE4444;
                if (half == 0u) {
                    const u32* sw_cur = tp_slices + (tp * n_slices + slice_r) * 32u + id16 * 2u;
                    build_swmmac_operands_from_3mode(modes_sels, sw_cur[0], sw_cur[1], va_cur, vidx_cur);
                }

                i32x8 c_h, c_l;
                if (step == 0u) {
                    c_h = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(1, va_cur, 1, vb_hi, zero_c, vidx_cur, 0);
                    c_l = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(1, va_cur, 0, vb_lo, zero_c, vidx_cur, 0);
                } else {
                    c_h = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(0, va_cur, 1, vb_hi, zero_c, vidx_cur, 0);
                    c_l = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(0, va_cur, 0, vb_lo, zero_c, vidx_cur, 0);
                }

                #pragma unroll
                for (u32 r_row = 0u; r_row < 8u; ++r_row) {
                    group_sum[r_row] = horner_step_iu4_hi_lo(group_sum[r_row], c_h[r_row], c_l[r_row]);
                }
                group_cnt += 1u;

                if (group_cnt == 3u || slice_r == 0u) {
                    i32 slice_shift = (i32)(slice_r << 2u);
                    #pragma unroll
                    for (u32 r_row = 0u; r_row < 8u; ++r_row) {
                        acc[r_row] += __builtin_amdgcn_ldexpf((f32)group_sum[r_row], exp_base[r_row] + slice_shift);
                        group_sum[r_row] = 0;
                    }
                    group_cnt = 0u;
                }
            }
        }
    }

    const u32* x_col_full = x_packed_colmajor + col_n * k_words_per_col;
    for (u32 r_row = 0u; r_row < 8u; ++r_row) {
        u32 row_m = tile_m * 16u + half * 8u + r_row;
        u32 e_begin = row_esc_offsets[row_m];
        u32 e_end = row_esc_offsets[row_m + 1u];
        f32 esc_sum = 0.0f;
        for (u32 e = e_begin; e < e_end; ++e) {
            u32 k_idx = esc_k_indices[e];
            u32 x_word = x_col_full[k_idx >> 2u];
            i32 x_i8 = sign_extend_i8((x_word >> (8u * (k_idx & 3u))) & 0xFFu);
            f32 x_val = __builtin_amdgcn_ldexpf((f32)x_i8, act_scale_exp);
            esc_sum += esc_w_f32[e] * x_val;
        }
        c_out[row_m * N + col_n] = acc[r_row] + esc_sum;
    }
}

// Direct in-register E2M1 (NVFP4 + UE4M3) Dual-INT4 Matrix-Core GEMM.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_nvfp4_inreg_gemm.
// Calls: workgroup_barrier, sign_extend_i8, unpack_nvfp4_u32_to_dual_i4,
//   pack_dense16_nibbles_for_swmmac, __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32,
//   __builtin_amdgcn_ballot_w32, combine_iu4_hi_lo_dot, decode_f8e4m3_to_f32,
//   cooperative_load_x_i8_blk_to_lds.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_swmmac_nvfp4_inreg_gemm_f32(
    const u32* __restrict__ w_nvfp4_u32,
    const u32* __restrict__ w_scale_e4m3_pk,
    f32 tensor_scale_s2,
    const u32* __restrict__ x_packed_colmajor,
    f32* __restrict__ c_out,
    u32 M,
    u32 N,
    u32 K,
    i32 act_scale_exp
) {
    __lds u32 s_x_raw[256];
    __lds i32 s_vb[4][64];

    u32 tile_n = __builtin_amdgcn_workgroup_id_x();
    u32 tile_m64 = __builtin_amdgcn_workgroup_id_y();
    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 wave_id = tid >> 5u;
    u32 lane = tid & 31u;
    u32 half = lane >> 4u;
    u32 id16 = lane & 15u;

    u32 wave_row_base = tile_m64 * 64u + wave_id * 16u;
    u32 col_n = tile_n * 16u + id16;
    u32 num_k_blocks = K >> 4u;
    u32 u32_per_row = K >> 3u;
    u32 k_words_per_col = K >> 2u;
    f32 half_s2_x = __builtin_amdgcn_ldexpf(tensor_scale_s2, act_scale_exp - 1);

    f32 acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    i32x8 zero_c = {0, 0, 0, 0, 0, 0, 0, 0};
    i32 vidx_dense = (half == 0u) ? (i32)0xEEEE4444u : 0;

    u32 blk = 0u;
    for (; blk + 4u <= num_k_blocks; blk += 4u) {
        #pragma unroll
        for (u32 step = 0u; step < 2u; ++step) {
            u32 idx = tid + step * 128u;
            u32 sub = idx >> 6u;
            u32 col = (idx >> 2u) & 15u;
            u32 w_idx = idx & 3u;
            u32 cn = tile_n * 16u + col;
            s_x_raw[idx] = (cn < N) ? x_packed_colmajor[cn * k_words_per_col + (blk + sub) * 4u + w_idx] : 0u;
        }
        workgroup_barrier();

        if (tid < 64u) {
            u32 sub = tid >> 4u;
            u32 col = tid & 15u;
            u32 base = tid * 4u;
            u32 w_in0 = s_x_raw[base + 0u];
            u32 w_in1 = s_x_raw[base + 1u];
            u32 w_in2 = s_x_raw[base + 2u];
            u32 w_in3 = s_x_raw[base + 3u];
            u32 hi0 = 0u, lo0 = 0u, hi1 = 0u, lo1 = 0u;
            #pragma unroll
            for (u32 b = 0u; b < 4u; ++b) {
                i32 x0 = sign_extend_i8((w_in0 >> (8u * b)) & 0xFFu);
                i32 x1 = sign_extend_i8((w_in1 >> (8u * b)) & 0xFFu);
                i32 x2 = sign_extend_i8((w_in2 >> (8u * b)) & 0xFFu);
                i32 x3 = sign_extend_i8((w_in3 >> (8u * b)) & 0xFFu);
                hi0 |= (((u32)(x0 >> 4) & 0xFu) << (4u * b))
                     | (((u32)(x1 >> 4) & 0xFu) << (4u * (b + 4u)));
                lo0 |= (((u32)x0 & 0xFu) << (4u * b))
                     | (((u32)x1 & 0xFu) << (4u * (b + 4u)));
                hi1 |= (((u32)(x2 >> 4) & 0xFu) << (4u * b))
                     | (((u32)(x3 >> 4) & 0xFu) << (4u * (b + 4u)));
                lo1 |= (((u32)x2 & 0xFu) << (4u * b))
                     | (((u32)x3 & 0xFu) << (4u * (b + 4u)));
            }
            s_vb[sub][col * 4u + 0u] = (i32)hi0;
            s_vb[sub][col * 4u + 1u] = (i32)hi1;
            s_vb[sub][col * 4u + 2u] = (i32)lo0;
            s_vb[sub][col * 4u + 3u] = (i32)lo1;
        }
        workgroup_barrier();

        #pragma unroll
        for (u32 sub = 0u; sub < 4u; ++sub) {
            i32x4 vb_hi = {0, 0, 0, 0};
            i32x4 vb_lo = {0, 0, 0, 0};
            i32x2 va_a = {0, 0};
            i32x2 va_b = {0, 0};
            u32 any_qb_mask = 0u;

            if (half == 0u) {
                i32 h0 = s_vb[sub][id16 * 4u + 0u];
                i32 h1 = s_vb[sub][id16 * 4u + 1u];
                i32 l0 = s_vb[sub][id16 * 4u + 2u];
                i32 l1 = s_vb[sub][id16 * 4u + 3u];
                vb_hi = {h0, h1, h0, h1};
                vb_lo = {l0, l1, l0, l1};

                u32 row_load = wave_row_base + id16;
                if (row_load < M) {
                    u32 w0 = w_nvfp4_u32[row_load * u32_per_row + (blk + sub) * 2u + 0u];
                    u32 w1 = w_nvfp4_u32[row_load * u32_per_row + (blk + sub) * 2u + 1u];
                    u32 qa0 = 0u, qb0 = 0u, qa1 = 0u, qb1 = 0u;
                    unpack_nvfp4_u32_to_dual_i4(w0, qa0, qb0);
                    unpack_nvfp4_u32_to_dual_i4(w1, qa1, qb1);
                    pack_dense16_nibbles_for_swmmac(qa0, qa1, va_a);
                    pack_dense16_nibbles_for_swmmac(qb0, qb1, va_b);
                    any_qb_mask = qb0 | qb1;
                }
            }

            i32x8 ca_hi = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(1, va_a, 1, vb_hi, zero_c, vidx_dense, 0);
            i32x8 ca_lo = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(1, va_a, 0, vb_lo, zero_c, vidx_dense, 0);

            i32x8 cb_hi = {0, 0, 0, 0, 0, 0, 0, 0};
            i32x8 cb_lo = {0, 0, 0, 0, 0, 0, 0, 0};
            if (__builtin_amdgcn_ballot_w32(any_qb_mask != 0u) != 0u) {
                cb_hi = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(1, va_b, 1, vb_hi, zero_c, vidx_dense, 0);
                cb_lo = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(1, va_b, 0, vb_lo, zero_c, vidx_dense, 0);
            }

            #pragma unroll
            for (u32 r_row = 0u; r_row < 8u; ++r_row) {
                u32 row_m = wave_row_base + half * 8u + r_row;
                if (row_m < M) {
                    i32 dot_i = combine_iu4_hi_lo_dot(ca_hi[r_row] + cb_hi[r_row], ca_lo[r_row] + cb_lo[r_row]);
                    u32 s_idx = row_m * num_k_blocks + (blk + sub);
                    u32 sb = (w_scale_e4m3_pk[s_idx >> 2u] >> ((s_idx & 3u) << 3u)) & 0xFFu;
                    f32 sc = decode_f8e4m3_to_f32(sb) * half_s2_x;
                    acc[r_row] += (f32)dot_i * sc;
                }
            }
        }
        workgroup_barrier();
    }

    for (; blk < num_k_blocks; ++blk) {
        cooperative_load_x_i8_blk_to_lds(x_packed_colmajor, tile_n, N, k_words_per_col, blk, tid, s_x_raw, s_vb[0]);

        i32x4 vb_hi = {0, 0, 0, 0};
        i32x4 vb_lo = {0, 0, 0, 0};
        i32x2 va_a = {0, 0};
        i32x2 va_b = {0, 0};
        u32 any_qb_mask = 0u;

        if (half == 0u) {
            i32 h0 = s_vb[0][id16 * 4u + 0u];
            i32 h1 = s_vb[0][id16 * 4u + 1u];
            i32 l0 = s_vb[0][id16 * 4u + 2u];
            i32 l1 = s_vb[0][id16 * 4u + 3u];
            vb_hi = {h0, h1, h0, h1};
            vb_lo = {l0, l1, l0, l1};

            u32 row_load = wave_row_base + id16;
            if (row_load < M) {
                u32 w0 = w_nvfp4_u32[row_load * u32_per_row + blk * 2u + 0u];
                u32 w1 = w_nvfp4_u32[row_load * u32_per_row + blk * 2u + 1u];
                u32 qa0 = 0u, qb0 = 0u, qa1 = 0u, qb1 = 0u;
                unpack_nvfp4_u32_to_dual_i4(w0, qa0, qb0);
                unpack_nvfp4_u32_to_dual_i4(w1, qa1, qb1);
                pack_dense16_nibbles_for_swmmac(qa0, qa1, va_a);
                pack_dense16_nibbles_for_swmmac(qb0, qb1, va_b);
                any_qb_mask = qb0 | qb1;
            }
        }

        i32x8 ca_hi = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(1, va_a, 1, vb_hi, zero_c, vidx_dense, 0);
        i32x8 ca_lo = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(1, va_a, 0, vb_lo, zero_c, vidx_dense, 0);

        i32x8 cb_hi = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8 cb_lo = {0, 0, 0, 0, 0, 0, 0, 0};
        if (__builtin_amdgcn_ballot_w32(any_qb_mask != 0u) != 0u) {
            cb_hi = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(1, va_b, 1, vb_hi, zero_c, vidx_dense, 0);
            cb_lo = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(1, va_b, 0, vb_lo, zero_c, vidx_dense, 0);
        }

        #pragma unroll
        for (u32 r_row = 0u; r_row < 8u; ++r_row) {
            u32 row_m = wave_row_base + half * 8u + r_row;
            if (row_m < M) {
                i32 dot_i = combine_iu4_hi_lo_dot(ca_hi[r_row] + cb_hi[r_row], ca_lo[r_row] + cb_lo[r_row]);
                u32 s_idx = row_m * num_k_blocks + blk;
                u32 sb = (w_scale_e4m3_pk[s_idx >> 2u] >> ((s_idx & 3u) << 3u)) & 0xFFu;
                f32 sc = decode_f8e4m3_to_f32(sb) * half_s2_x;
                acc[r_row] += (f32)dot_i * sc;
            }
        }
        workgroup_barrier();
    }

    if (col_n < N) {
        #pragma unroll
        for (u32 r_row = 0u; r_row < 8u; ++r_row) {
            u32 row_m = wave_row_base + half * 8u + r_row;
            if (row_m < M) {
                c_out[row_m * N + col_n] = acc[r_row];
            }
        }
    }
}

// Direct in-register E2M1 (NVFP4 + UE4M3) single-token decode GEMV (N = 1, Wave32 coalesced).
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_nvfp4_inreg_gemv.
// Calls: decode_f8e4m3_to_f32, decode_e2m1_twice_i32, __builtin_amdgcn_ds_bpermute, f32_to_i32, i32_to_f32.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_nvfp4_inreg_gemv_f32(
    const u32* __restrict__ w_nvfp4_u32,
    const u32* __restrict__ w_scale_e4m3_pk,
    f32 tensor_scale_s2,
    const f32* __restrict__ x_f32,
    f32* __restrict__ y_out,
    u32 M,
    u32 K
) {
    u32 wg_id = __builtin_amdgcn_workgroup_id_x();
    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 wave_id = tid >> 5u;
    u32 lane = tid & 31u;
    u32 row = wg_id * 8u + wave_id;
    if (row >= M) {
        return;
    }

    u32 num_blks = K >> 4u;
    u32 u32_per_row = K >> 3u;
    f32 half_s2 = 0.5f * tensor_scale_s2;
    f32 acc = 0.0f;

    for (u32 blk = lane; blk < num_blks; blk += 32u) {
        u32 w0 = w_nvfp4_u32[row * u32_per_row + blk * 2u + 0u];
        u32 w1 = w_nvfp4_u32[row * u32_per_row + blk * 2u + 1u];

        u32 s_idx = row * num_blks + blk;
        u32 sb = (w_scale_e4m3_pk[s_idx >> 2u] >> ((s_idx & 3u) << 3u)) & 0xFFu;
        f32 sc = decode_f8e4m3_to_f32(sb) * half_s2;

        const f32* xp = x_f32 + blk * 16u;
        f32 blk_sum = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            i32 v0 = decode_e2m1_twice_i32((w0 >> (4u * j)) & 0xFu);
            i32 v1 = decode_e2m1_twice_i32((w1 >> (4u * j)) & 0xFu);
            blk_sum += (f32)v0 * xp[j] + (f32)v1 * xp[8u + j];
        }
        acc += blk_sum * sc;
    }

    #pragma unroll
    for (u32 offset = 16u; offset >= 1u; offset >>= 1u) {
        i32 peer = __builtin_amdgcn_ds_bpermute((i32)((lane ^ offset) << 2u), f32_to_i32(acc));
        acc += i32_to_f32(peer);
    }
    if (lane == 0u) {
        y_out[row] = acc;
    }
}

// Version-0.2 Plane-A ExactFunnel Matrix-Core GEMM (INT8 Plane-A split into Dual-INT4 v_swmmac_i32_16x16x64_iu4).
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_tcas_plane_a_gemm.
// Calls: cooperative_load_x_i8_blk_to_lds, split_qhi8_pair_to_hi_lo_nibbles,
//   pack_dense16_nibbles_for_swmmac, __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32,
//   combine_quad_iu4_qhi8_dot, __builtin_amdgcn_ldexpf, workgroup_barrier.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_swmmac_funnel_plane_a_gemm_f32(
    const u32* __restrict__ w_qhi8_u32,
    const u32* __restrict__ w_emax_pk,
    const u32* __restrict__ x_packed_colmajor,
    f32* __restrict__ c_out,
    u32 M,
    u32 N,
    u32 K,
    i32 act_scale_exp
) {
    __lds u32 s_x_raw[64];
    __lds i32 s_vb[64];

    u32 tile_n = __builtin_amdgcn_workgroup_id_x();
    u32 tile_m64 = __builtin_amdgcn_workgroup_id_y();
    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 wave_id = tid >> 5u;
    u32 lane = tid & 31u;
    u32 half = lane >> 4u;
    u32 id16 = lane & 15u;

    u32 wave_row_base = tile_m64 * 64u + wave_id * 16u;
    u32 col_n = tile_n * 16u + id16;
    u32 num_k_blocks = K >> 4u;
    u32 qwords_per_row = K >> 2u;
    u32 k_words_per_col = K >> 2u;

    f32 acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    i32x8 zero_c = {0, 0, 0, 0, 0, 0, 0, 0};

    for (u32 blk = 0u; blk < num_k_blocks; ++blk) {
        cooperative_load_x_i8_blk_to_lds(x_packed_colmajor, tile_n, N, k_words_per_col, blk, tid, s_x_raw, s_vb);

        i32x4 vb_hi = {0, 0, 0, 0};
        i32x4 vb_lo = {0, 0, 0, 0};
        i32x2 va_whi = {0, 0};
        i32x2 va_wlo = {0, 0};
        i32 vidx_dense = (half == 0u) ? (i32)0xEEEE4444u : 0;

        if (half == 0u) {
            i32 h0 = s_vb[id16 * 4u + 0u];
            i32 h1 = s_vb[id16 * 4u + 1u];
            i32 l0 = s_vb[id16 * 4u + 2u];
            i32 l1 = s_vb[id16 * 4u + 3u];
            vb_hi = {h0, h1, h0, h1};
            vb_lo = {l0, l1, l0, l1};

            u32 row_load = wave_row_base + id16;
            if (row_load < M) {
                const u32* qp = w_qhi8_u32 + row_load * qwords_per_row + blk * 4u;
                u32 hi0 = 0u, lo0 = 0u, hi1 = 0u, lo1 = 0u;
                split_qhi8_pair_to_hi_lo_nibbles(qp[0], qp[1], hi0, lo0);
                split_qhi8_pair_to_hi_lo_nibbles(qp[2], qp[3], hi1, lo1);
                pack_dense16_nibbles_for_swmmac(hi0, hi1, va_whi);
                pack_dense16_nibbles_for_swmmac(lo0, lo1, va_wlo);
            }
        }

        i32x8 c_hh = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(1, va_whi, 1, vb_hi, zero_c, vidx_dense, 0);
        i32x8 c_hl = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(1, va_whi, 0, vb_lo, zero_c, vidx_dense, 0);
        i32x8 c_lh = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(0, va_wlo, 1, vb_hi, zero_c, vidx_dense, 0);
        i32x8 c_ll = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(0, va_wlo, 0, vb_lo, zero_c, vidx_dense, 0);

        #pragma unroll
        for (u32 r_row = 0u; r_row < 8u; ++r_row) {
            u32 row_m = wave_row_base + half * 8u + r_row;
            if (row_m < M) {
                u32 e_idx = row_m * num_k_blocks + blk;
                u32 emax = (w_emax_pk[e_idx >> 2u] >> ((e_idx & 3u) << 3u)) & 0xFFu;
                if (emax != 0u) {
                    i32 dot_i = combine_quad_iu4_qhi8_dot(c_hh[r_row], c_hl[r_row], c_lh[r_row], c_ll[r_row]);
                    acc[r_row] += __builtin_amdgcn_ldexpf((f32)dot_i, (i32)emax - 133 + act_scale_exp);
                }
            }
        }
        workgroup_barrier();
    }

    if (col_n < N) {
        #pragma unroll
        for (u32 r_row = 0u; r_row < 8u; ++r_row) {
            u32 row_m = wave_row_base + half * 8u + r_row;
            if (row_m < M) {
                c_out[row_m * N + col_n] = acc[r_row];
            }
        }
    }
}

// Version-0.2 Full-BF16 Interior Matrix-Core GEMM (capped <= 96 VGPRs, 0 spills).
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_tcas_full_bf16_gemm.
// Calls: cooperative_load_x_i8_blk_to_lds, sign_extend_i8, pack_dense16_nibbles_for_swmmac,
//   __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32, shl_i32_safe, __builtin_amdgcn_ldexpf,
//   workgroup_barrier, u32_to_f32.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128), amdgpu_num_vgpr(96)))
void lsi4_swmmac_full_bf16_gemm_f32(
    const u32* __restrict__ w_qhi8_u32,
    const u32* __restrict__ w_ulo4_u32,
    const u32* __restrict__ w_emax_pk,
    const u32* __restrict__ x_packed_colmajor,
    const u32* __restrict__ row_tail_offsets,
    const u32* __restrict__ tail_k_indices,
    const u32* __restrict__ tail_sm8_meta,
    const u32* __restrict__ row_esc_offsets,
    const u32* __restrict__ esc_k_indices,
    const u32* __restrict__ esc_raw_hi16,
    f32* __restrict__ c_out,
    u32 M,
    u32 N,
    u32 K,
    i32 act_scale_exp
) {
    __lds u32 s_x_raw[64];
    __lds i32 s_vb[64];

    u32 tile_n = __builtin_amdgcn_workgroup_id_x();
    u32 tile_m64 = __builtin_amdgcn_workgroup_id_y();
    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 wave_id = tid >> 5u;
    u32 lane = tid & 31u;
    u32 half = lane >> 4u;
    u32 id16 = lane & 15u;

    u32 wave_row_base = tile_m64 * 64u + wave_id * 16u;
    u32 col_n = tile_n * 16u + id16;
    u32 num_k_blocks = K >> 4u;
    u32 qwords_per_row = K >> 2u;
    u32 u4words_per_row = K >> 3u;
    u32 k_words_per_col = K >> 2u;

    f32 acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    i32x8 zero_c = {0, 0, 0, 0, 0, 0, 0, 0};

    for (u32 blk = 0u; blk < num_k_blocks; ++blk) {
        cooperative_load_x_i8_blk_to_lds(x_packed_colmajor, tile_n, N, k_words_per_col, blk, tid, s_x_raw, s_vb);

        i32x4 vb_hi = {0, 0, 0, 0};
        i32x4 vb_lo = {0, 0, 0, 0};
        i32x2 va_whi = {0, 0};
        i32x2 va_wlo = {0, 0};
        i32x2 va_ulo = {0, 0};
        i32x2 va_msk = {0, 0};
        i32 vidx_dense = (half == 0u) ? (i32)0xEEEE4444u : 0;

        if (half == 0u) {
            i32 h0 = s_vb[id16 * 4u + 0u];
            i32 h1 = s_vb[id16 * 4u + 1u];
            i32 l0 = s_vb[id16 * 4u + 2u];
            i32 l1 = s_vb[id16 * 4u + 3u];
            vb_hi = {h0, h1, h0, h1};
            vb_lo = {l0, l1, l0, l1};

            u32 row_load = wave_row_base + id16;
            if (row_load < M) {
                const u32* qp = w_qhi8_u32 + row_load * qwords_per_row + blk * 4u;
                u32 u0 = w_ulo4_u32[row_load * u4words_per_row + blk * 2u + 0u];
                u32 u1 = w_ulo4_u32[row_load * u4words_per_row + blk * 2u + 1u];

                u32 hi0 = 0u, lo0 = 0u, hi1 = 0u, lo1 = 0u;
                u32 mu0 = 0u, mu1 = 0u, msk0 = 0u, msk1 = 0u;

                #pragma unroll
                for (u32 b = 0u; b < 4u; ++b) {
                    i32 raw0 = sign_extend_i8((qp[0] >> (8u * b)) & 0xFFu);
                    i32 raw1 = sign_extend_i8((qp[1] >> (8u * b)) & 0xFFu);
                    i32 raw2 = sign_extend_i8((qp[2] >> (8u * b)) & 0xFFu);
                    i32 raw3 = sign_extend_i8((qp[3] >> (8u * b)) & 0xFFu);

                    u32 keep0 = (raw0 >= 8 || raw0 <= -8) ? 1u : 0u;
                    u32 keep1 = (raw1 >= 8 || raw1 <= -8) ? 1u : 0u;
                    u32 keep2 = (raw2 >= 8 || raw2 <= -8) ? 1u : 0u;
                    u32 keep3 = (raw3 >= 8 || raw3 <= -8) ? 1u : 0u;

                    i32 q0 = keep0 ? raw0 : 0;
                    i32 q1 = keep1 ? raw1 : 0;
                    i32 q2 = keep2 ? raw2 : 0;
                    i32 q3 = keep3 ? raw3 : 0;

                    hi0 |= (((u32)(q0 >> 4) & 0xFu) << (4u * b)) | (((u32)(q1 >> 4) & 0xFu) << (4u * (b + 4u)));
                    lo0 |= (((u32)q0 & 0xFu) << (4u * b)) | (((u32)q1 & 0xFu) << (4u * (b + 4u)));
                    hi1 |= (((u32)(q2 >> 4) & 0xFu) << (4u * b)) | (((u32)(q3 >> 4) & 0xFu) << (4u * (b + 4u)));
                    lo1 |= (((u32)q2 & 0xFu) << (4u * b)) | (((u32)q3 & 0xFu) << (4u * (b + 4u)));

                    u32 un0 = (u0 >> (4u * b)) & 0xFu;
                    u32 un1 = (u0 >> (4u * (b + 4u))) & 0xFu;
                    u32 un2 = (u1 >> (4u * b)) & 0xFu;
                    u32 un3 = (u1 >> (4u * (b + 4u))) & 0xFu;

                    mu0 |= ((keep0 ? un0 : 0u) << (4u * b)) | ((keep1 ? un1 : 0u) << (4u * (b + 4u)));
                    mu1 |= ((keep2 ? un2 : 0u) << (4u * b)) | ((keep3 ? un3 : 0u) << (4u * (b + 4u)));
                    msk0 |= (keep0 << (4u * b)) | (keep1 << (4u * (b + 4u)));
                    msk1 |= (keep2 << (4u * b)) | (keep3 << (4u * (b + 4u)));
                }

                pack_dense16_nibbles_for_swmmac(hi0, hi1, va_whi);
                pack_dense16_nibbles_for_swmmac(lo0, lo1, va_wlo);
                pack_dense16_nibbles_for_swmmac(mu0, mu1, va_ulo);
                pack_dense16_nibbles_for_swmmac(msk0, msk1, va_msk);
            }
        }

        i32 dot_top8[8];
        {
            i32x8 c_hh = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(1, va_whi, 1, vb_hi, zero_c, vidx_dense, 0);
            #pragma unroll
            for (u32 r_row = 0u; r_row < 8u; ++r_row) dot_top8[r_row] = shl_i32_safe(c_hh[r_row], 12u);
        }
        {
            i32x8 c_hl = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(1, va_whi, 0, vb_lo, zero_c, vidx_dense, 0);
            #pragma unroll
            for (u32 r_row = 0u; r_row < 8u; ++r_row) dot_top8[r_row] += shl_i32_safe(c_hl[r_row], 8u);
        }
        asm volatile("" : "+v"(dot_top8[0]), "+v"(dot_top8[1]), "+v"(dot_top8[2]), "+v"(dot_top8[3]),
                          "+v"(dot_top8[4]), "+v"(dot_top8[5]), "+v"(dot_top8[6]), "+v"(dot_top8[7]));
        {
            i32x8 c_lh = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(0, va_wlo, 1, vb_hi, zero_c, vidx_dense, 0);
            #pragma unroll
            for (u32 r_row = 0u; r_row < 8u; ++r_row) dot_top8[r_row] += shl_i32_safe(c_lh[r_row], 8u);
        }
        {
            i32x8 c_ll = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(0, va_wlo, 0, vb_lo, zero_c, vidx_dense, 0);
            #pragma unroll
            for (u32 r_row = 0u; r_row < 8u; ++r_row) dot_top8[r_row] += shl_i32_safe(c_ll[r_row], 4u);
        }
        asm volatile("" : "+v"(dot_top8[0]), "+v"(dot_top8[1]), "+v"(dot_top8[2]), "+v"(dot_top8[3]),
                          "+v"(dot_top8[4]), "+v"(dot_top8[5]), "+v"(dot_top8[6]), "+v"(dot_top8[7]));
        {
            i32x8 c_uh = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(0, va_ulo, 1, vb_hi, zero_c, vidx_dense, 0);
            #pragma unroll
            for (u32 r_row = 0u; r_row < 8u; ++r_row) dot_top8[r_row] += shl_i32_safe(c_uh[r_row], 4u);
        }
        {
            i32x8 c_ul = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(0, va_ulo, 0, vb_lo, zero_c, vidx_dense, 0);
            #pragma unroll
            for (u32 r_row = 0u; r_row < 8u; ++r_row) dot_top8[r_row] += c_ul[r_row];
        }
        asm volatile("" : "+v"(dot_top8[0]), "+v"(dot_top8[1]), "+v"(dot_top8[2]), "+v"(dot_top8[3]),
                          "+v"(dot_top8[4]), "+v"(dot_top8[5]), "+v"(dot_top8[6]), "+v"(dot_top8[7]));
        {
            i32x8 c_mh = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(0, va_msk, 1, vb_hi, zero_c, vidx_dense, 0);
            #pragma unroll
            for (u32 r_row = 0u; r_row < 8u; ++r_row) dot_top8[r_row] -= 7 * shl_i32_safe(c_mh[r_row], 4u);
        }
        {
            i32x8 c_ml = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(0, va_msk, 0, vb_lo, zero_c, vidx_dense, 0);
            #pragma unroll
            for (u32 r_row = 0u; r_row < 8u; ++r_row) dot_top8[r_row] -= 7 * c_ml[r_row];
        }

        #pragma unroll
        for (u32 r_row = 0u; r_row < 8u; ++r_row) {
            u32 row_m = wave_row_base + half * 8u + r_row;
            if (row_m < M) {
                u32 e_idx = row_m * num_k_blocks + blk;
                u32 emax = (w_emax_pk[e_idx >> 2u] >> ((e_idx & 3u) << 3u)) & 0xFFu;
                if (emax != 0u) {
                    acc[r_row] += __builtin_amdgcn_ldexpf((f32)dot_top8[r_row], (i32)emax - 137 + act_scale_exp);
                }
            }
        }
        workgroup_barrier();
    }

    if (col_n >= N) {
        return;
    }

    const u32* x_col_full = x_packed_colmajor + col_n * k_words_per_col;
    #pragma unroll
    for (u32 r_row = 0u; r_row < 8u; ++r_row) {
        u32 row_m = wave_row_base + half * 8u + r_row;
        if (row_m >= M) {
            continue;
        }
        f32 rem_sum = 0.0f;
        u32 t_begin = row_tail_offsets[row_m];
        u32 t_end = row_tail_offsets[row_m + 1u];
        for (u32 t = t_begin; t < t_end; ++t) {
            u32 k_idx = tail_k_indices[t];
            u32 meta = tail_sm8_meta[t];
            u32 sign = (meta >> 7u) & 1u;
            u32 exp = (meta >> 8u) & 0xFFu;
            u32 mant = meta & 0x7Fu;
            u32 raw_f32_bits = (sign << 31u) | (exp << 23u) | (mant << 16u);
            f32 w_val = u32_to_f32(raw_f32_bits);
            u32 x_word = x_col_full[k_idx >> 2u];
            i32 x_i8 = sign_extend_i8((x_word >> (8u * (k_idx & 3u))) & 0xFFu);
            f32 x_val = __builtin_amdgcn_ldexpf((f32)x_i8, act_scale_exp);
            rem_sum += w_val * x_val;
        }

        u32 e_begin = row_esc_offsets[row_m];
        u32 e_end = row_esc_offsets[row_m + 1u];
        for (u32 e = e_begin; e < e_end; ++e) {
            u32 k_idx = esc_k_indices[e];
            f32 w_val = u32_to_f32(esc_raw_hi16[e]);
            u32 x_word = x_col_full[k_idx >> 2u];
            i32 x_i8 = sign_extend_i8((x_word >> (8u * (k_idx & 3u))) & 0xFFu);
            f32 x_val = __builtin_amdgcn_ldexpf((f32)x_i8, act_scale_exp);
            rem_sum += w_val * x_val;
        }
        c_out[row_m * N + col_n] = acc[r_row] + rem_sum;
    }
}
#pragma clang diagnostic pop

// Version-0.2 Plane-A ExactFunnel single-token decode GEMV (N = 1, INT8 + shared 8-bit exponent).
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_tcas_funnel_gemv.
// Calls: sign_extend_i8, __builtin_amdgcn_ldexpf, __builtin_amdgcn_ds_bpermute, f32_to_i32, i32_to_f32.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_funnel_gemv_f32(
    const u32* __restrict__ w_qhi8_u32,
    const u32* __restrict__ w_emax_pk,
    const f32* __restrict__ x_f32,
    f32* __restrict__ y_out,
    u32 M,
    u32 K
) {
    u32 wg_id = __builtin_amdgcn_workgroup_id_x();
    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 wave_id = tid >> 5u;
    u32 lane = tid & 31u;
    u32 row = wg_id * 8u + wave_id;
    if (row >= M) {
        return;
    }

    u32 num_blks = K >> 4u;
    u32 qwords_per_row = K >> 2u;
    f32 acc = 0.0f;

    for (u32 blk = lane; blk < num_blks; blk += 32u) {
        u32 e_idx = row * num_blks + blk;
        u32 emax = (w_emax_pk[e_idx >> 2u] >> ((e_idx & 3u) << 3u)) & 0xFFu;
        if (emax != 0u) {
            const u32* qp = w_qhi8_u32 + row * qwords_per_row + blk * 4u;
            u32 qw0 = qp[0];
            u32 qw1 = qp[1];
            u32 qw2 = qp[2];
            u32 qw3 = qp[3];
            const f32* xp = x_f32 + blk * 16u;
            f32 blk_sum = 0.0f;
            #pragma unroll
            for (u32 b = 0u; b < 4u; ++b) {
                i32 v0 = sign_extend_i8((qw0 >> (8u * b)) & 0xFFu);
                i32 v1 = sign_extend_i8((qw1 >> (8u * b)) & 0xFFu);
                i32 v2 = sign_extend_i8((qw2 >> (8u * b)) & 0xFFu);
                i32 v3 = sign_extend_i8((qw3 >> (8u * b)) & 0xFFu);
                blk_sum += (f32)v0 * xp[b] + (f32)v1 * xp[4u + b] + (f32)v2 * xp[8u + b] + (f32)v3 * xp[12u + b];
            }
            acc += __builtin_amdgcn_ldexpf(blk_sum, (i32)emax - 133);
        }
    }

    #pragma unroll
    for (u32 offset = 16u; offset >= 1u; offset >>= 1u) {
        i32 peer = __builtin_amdgcn_ds_bpermute((i32)((lane ^ offset) << 2u), f32_to_i32(acc));
        acc += i32_to_f32(peer);
    }
    if (lane == 0u) {
        y_out[row] = acc;
    }
}

// Native BF16 single-token decode GEMV reference baseline (pure 32-bit coalesced pair loads, 0 True16 ops).
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_native_bf16_gemv.
// Calls: u32_to_f32, __builtin_amdgcn_ds_bpermute, f32_to_i32, i32_to_f32.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_native_bf16_gemv_f32(
    const u32* __restrict__ w_bf16_pairs,
    const f32* __restrict__ x_f32,
    f32* __restrict__ y_out,
    u32 M,
    u32 K
) {
    u32 wg_id = __builtin_amdgcn_workgroup_id_x();
    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 wave_id = tid >> 5u;
    u32 lane = tid & 31u;
    u32 row = wg_id * 8u + wave_id;
    if (row >= M) {
        return;
    }

    u32 num_blks = K >> 4u;
    u32 pairs_per_row = K >> 1u;
    f32 acc = 0.0f;

    for (u32 blk = lane; blk < num_blks; blk += 32u) {
        const u32* wp = w_bf16_pairs + row * pairs_per_row + blk * 8u;
        const f32* xp = x_f32 + blk * 16u;
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {
            u32 pair = wp[i];
            f32 w_lo = u32_to_f32(pair << 16u);
            f32 w_hi = u32_to_f32(pair & 0xFFFF0000u);
            acc += w_lo * xp[2u * i] + w_hi * xp[2u * i + 1u];
        }
    }

    #pragma unroll
    for (u32 offset = 16u; offset >= 1u; offset >>= 1u) {
        i32 peer = __builtin_amdgcn_ds_bpermute((i32)((lane ^ offset) << 2u), f32_to_i32(acc));
        acc += i32_to_f32(peer);
    }
    if (lane == 0u) {
        y_out[row] = acc;
    }
}

// Native BF16 tiled Local Data Share GEMM reference baseline ([64 x 16] workgroup tile, 0 True16 ops).
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_native_bf16_gemm.
// Calls: sign_extend_i8, __builtin_amdgcn_ldexpf, u32_to_f32, workgroup_barrier.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void lsi4_native_bf16_gemm_f32(
    const u32* __restrict__ w_bf16_pairs,
    const u32* __restrict__ x_packed_colmajor,
    f32* __restrict__ c_out,
    u32 M,
    u32 N,
    u32 K,
    i32 act_scale_exp
) {
    __lds f32 s_w[4][16][16];
    __lds f32 s_x[16][16];

    u32 tile_n = __builtin_amdgcn_workgroup_id_x();
    u32 tile_m64 = __builtin_amdgcn_workgroup_id_y();
    u32 tid = __builtin_amdgcn_workitem_id_x();
    u32 wave_id = tid >> 5u;
    u32 lane = tid & 31u;
    u32 half = lane >> 4u;
    u32 id16 = lane & 15u;

    u32 wave_row_base = tile_m64 * 64u + wave_id * 16u;
    u32 col_n = tile_n * 16u + id16;
    u32 num_k_blocks = K >> 4u;
    u32 pairs_per_row = K >> 1u;
    u32 k_words_per_col = K >> 2u;

    f32 acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    u32 r_load = lane >> 1u;
    u32 k_half = lane & 1u;

    for (u32 blk = 0u; blk < num_k_blocks; ++blk) {
        if (tid < 64u) {
            u32 col = tid >> 2u;
            u32 w_idx = tid & 3u;
            u32 cn = tile_n * 16u + col;
            u32 xw = (cn < N) ? x_packed_colmajor[cn * k_words_per_col + blk * 4u + w_idx] : 0u;
            #pragma unroll
            for (u32 b = 0u; b < 4u; ++b) {
                i32 xv = sign_extend_i8((xw >> (8u * b)) & 0xFFu);
                s_x[w_idx * 4u + b][col] = __builtin_amdgcn_ldexpf((f32)xv, act_scale_exp);
            }
        }
        u32 wr = wave_row_base + r_load;
        if (wr < M) {
            const u32* wp = w_bf16_pairs + wr * pairs_per_row + blk * 8u + k_half * 4u;
            #pragma unroll
            for (u32 i = 0u; i < 4u; ++i) {
                u32 pair = wp[i];
                s_w[wave_id][r_load][k_half * 8u + 2u * i + 0u] = u32_to_f32(pair << 16u);
                s_w[wave_id][r_load][k_half * 8u + 2u * i + 1u] = u32_to_f32(pair & 0xFFFF0000u);
            }
        } else {
            #pragma unroll
            for (u32 i = 0u; i < 4u; ++i) {
                s_w[wave_id][r_load][k_half * 8u + 2u * i + 0u] = 0.0f;
                s_w[wave_id][r_load][k_half * 8u + 2u * i + 1u] = 0.0f;
            }
        }
        workgroup_barrier();

        #pragma unroll
        for (u32 r_row = 0u; r_row < 8u; ++r_row) {
            u32 r = half * 8u + r_row;
            f32 sum = 0.0f;
            #pragma unroll
            for (u32 kk = 0u; kk < 16u; ++kk) {
                sum += s_w[wave_id][r][kk] * s_x[kk][id16];
            }
            acc[r_row] += sum;
        }
        workgroup_barrier();
    }

    if (col_n < N) {
        #pragma unroll
        for (u32 r_row = 0u; r_row < 8u; ++r_row) {
            u32 row_m = wave_row_base + half * 8u + r_row;
            if (row_m < M) {
                c_out[row_m * N + col_n] = acc[r_row];
            }
        }
    }
}
