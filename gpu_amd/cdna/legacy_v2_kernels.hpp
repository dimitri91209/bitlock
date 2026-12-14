// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_CDNA_LEGACY_V2_KERNELS_HPP
#define LSI4_GPU_AMD_CDNA_LEGACY_V2_KERNELS_HPP

// gpu_amd/cdna/legacy_v2_kernels.hpp — Stage 5 (Instinct CDNA 3/4 Wave64): Version-0.2
// Count-Leading-Zeros Octave Dequantizers, Carry-Rippled Sparse SMFMAC & Dense MFMA Kernels.
//
// What this module computes:
//   Preserves all six version-0.2 Instinct CDNA 3/4 (gfx942, gfx950) Wave64 benchmark,
//   verification, and legacy container kernels bit-for-bit on top of the shared primitives in
//   gpu_amd/include/ and gpu_amd/cdna/direct_matrix_core_gemm.hpp:
//     1. lsi4_cdna_clz_dequant_bf16 & lsi4_cdna_clz_dequant_f32: Wave64 bit-exact count-leading-zeros
//        octave dequantizers (using v_ffbh_u32 + v_perm_b32) sharing clz_dequant_*_common<64u>.
//     2. lsi4_cdna_smfmac_octave_2of4_clz_gemm_f32: Carry-rippled 2-of-4 structured-sparse INT8 Matrix-Core
//        GEMM via v_smfmac_i32_16x16x64_i8.
//     3. lsi4_cdna_mfma_dense_gemm_f32: Dense INT8 Matrix-Core GEMM (v_mfma_i32_16x16x32_i8 on
//        gfx942; double-rate v_mfma_i32_16x16x64_i8 on gfx950).
//     4. lsi4_cdna_smfmac_nvfp4_inreg_gemm_f32: Direct in-register 4-bit E2M1 (NVFP4) Wave64
//        SMFMAC GEMM with 100%-Wave64 radix-128 scale hoisting.
//     5. lsi4_cdna_mfma_funnel_plane_a_gemm_f32: Version-0.2 TOPS-Cascade Plane-A ExactFunnel
//        Wave64 MFMA GEMM with 100%-Wave64 radix-128 exponent hoisting.
//
// Why its math is exact:
//   Carry-rippled byte coalescing preserves Q == 0 <=> c_q == 0 for every byte slice so 2-of-4
//   sparse zero positions remain invariant on 8-bit SMFMAC units; radix-128 carry-balanced splits
//   keep every pre-scaled limb inside [-128, +127] with zero overflow.
//
// Used by:
//   - Included seventh (last) by gpu_amd/lsi4_cdna_instinct.cpp
//   - Launched by engine/src/backends/hip/kernel_launchers.rs and verification suites in engine/src/verification/
//
// Calls:
//   - cdna_mfma_i8_k64 in gpu_amd/cdna/direct_matrix_core_gemm.hpp
//   - Shared primitives in gpu_amd/include/{common_types, integer_float_bijections,
//     sticky_int128_accumulator}.hpp.

#include "direct_matrix_core_gemm.hpp"

// Wave64 bit-exact count-leading-zeros BF16 octave dequantizer + v_perm_b32 pair packer.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_dequant_bf16.
// Calls: clz_dequant_bf16_common<64u>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_clz_dequant_bf16(
    const u32* __restrict__ block_pass_offsets,
    const u32* __restrict__ pass_headers,
    const u32* __restrict__ pass_slices,
    const u32* __restrict__ block_esc_offsets,
    const u32* __restrict__ esc_entries,
    u32* __restrict__ out_bf16_pairs,
    u32 num_pairs
) {
    clz_dequant_bf16_common<64u>(
        block_pass_offsets, pass_headers, pass_slices, block_esc_offsets, esc_entries, out_bf16_pairs, num_pairs);
}

// Wave64 bit-exact count-leading-zeros F32 octave dequantizer (7 nibble slices per pass).
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_dequant_f32.
// Calls: clz_dequant_f32_common<64u>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_clz_dequant_f32(
    const u32* __restrict__ block_pass_offsets,
    const u32* __restrict__ pass_headers,
    const u32* __restrict__ pass_slices,
    const u32* __restrict__ block_esc_offsets,
    const u32* __restrict__ esc_indices,
    const u32* __restrict__ esc_raw_bits,
    u32* __restrict__ out_f32_bits,
    u32 num_elems
) {
    clz_dequant_f32_common<64u>(
        block_pass_offsets, pass_headers, pass_slices, block_esc_offsets,
        esc_indices, esc_raw_bits, out_f32_bits, num_elems);
}

// CDNA 3/4 Wave64 carry-rippled 2-of-4 structured-sparse INT8 Matrix-Core GEMM using
// v_smfmac_i32_16x16x64_i8 + v_ldexp_f32.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_gemm.
// Calls: carry_ripple_coalesce_byte, __builtin_amdgcn_smfmac_i32_16x16x64_i8, __builtin_amdgcn_ldexpf.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_smfmac_octave_2of4_clz_gemm_f32(
    const u32* __restrict__ sparse_q_pairs,
    const i32* __restrict__ sparse_idx,
    const i32* __restrict__ dense_x_i8,
    const i32* __restrict__ pass_exp_shifts,
    f32* __restrict__ c_out,
    u32 num_k_tiles,
    u32 n_byte_slices,
    u32 N
) {
    u32 tile_n = __builtin_amdgcn_workgroup_id_x();
    u32 tile_m = __builtin_amdgcn_workgroup_id_y();
    u32 lane = __builtin_amdgcn_workitem_id_x();
    u32 group = lane >> 4u;
    u32 id16 = lane & 15u;

    f32 acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kt = 0u; kt < num_k_tiles; ++kt) {
        u32 base_a = ((tile_m * num_k_tiles + kt) * 64u + lane) * 8u;
        i32 q0 = (i32)sparse_q_pairs[base_a + 0u];
        i32 q1 = (i32)sparse_q_pairs[base_a + 1u];
        i32 q2 = (i32)sparse_q_pairs[base_a + 2u];
        i32 q3 = (i32)sparse_q_pairs[base_a + 3u];
        i32 q4 = (i32)sparse_q_pairs[base_a + 4u];
        i32 q5 = (i32)sparse_q_pairs[base_a + 5u];
        i32 q6 = (i32)sparse_q_pairs[base_a + 6u];
        i32 q7 = (i32)sparse_q_pairs[base_a + 7u];

        i32 vidx = sparse_idx[(tile_m * num_k_tiles + kt) * 64u + lane];
        u32 base_b = ((tile_n * num_k_tiles + kt) * 64u + lane) * 4u;
        i32x4 vb = {
            dense_x_i8[base_b + 0u],
            dense_x_i8[base_b + 1u],
            dense_x_i8[base_b + 2u],
            dense_x_i8[base_b + 3u]
        };

        u32 pack_lo[4] = {0u, 0u, 0u, 0u};
        u32 pack_hi[4] = {0u, 0u, 0u, 0u};
        for (u32 b_slice = 0u; b_slice < n_byte_slices; ++b_slice) {
            u32 b0 = carry_ripple_coalesce_byte(q0);
            u32 b1 = carry_ripple_coalesce_byte(q1);
            u32 b2 = carry_ripple_coalesce_byte(q2);
            u32 b3 = carry_ripple_coalesce_byte(q3);
            u32 b4 = carry_ripple_coalesce_byte(q4);
            u32 b5 = carry_ripple_coalesce_byte(q5);
            u32 b6 = carry_ripple_coalesce_byte(q6);
            u32 b7 = carry_ripple_coalesce_byte(q7);
            pack_lo[b_slice] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            pack_hi[b_slice] = b4 | (b5 << 8u) | (b6 << 16u) | (b7 << 24u);
        }

        i32x4 tile_sum = {0, 0, 0, 0};
        for (u32 step = 0u; step < n_byte_slices; ++step) {
            u32 b_slice = (n_byte_slices - 1u) - step;
            i32x2 va = {(i32)pack_lo[b_slice], (i32)pack_hi[b_slice]};
            i32x4 zero_c = {0, 0, 0, 0};
            i32x4 part = __builtin_amdgcn_smfmac_i32_16x16x64_i8(va, vb, zero_c, vidx, 0, 0);
            #pragma unroll
            for (u32 r = 0u; r < 4u; ++r) {
                tile_sum[r] = (tile_sum[r] << 8) + part[r];
            }
        }

        const i32* exp_ptr = pass_exp_shifts + (tile_m * num_k_tiles + kt) * 16u + group * 4u;
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            acc[r] += __builtin_amdgcn_ldexpf((f32)tile_sum[r], exp_ptr[r]);
        }
    }

    u32 col_n = tile_n * 16u + id16;
    #pragma unroll
    for (u32 r = 0u; r < 4u; ++r) {
        u32 row_m = tile_m * 16u + group * 4u + r;
        c_out[row_m * N + col_n] = acc[r];
    }
}

// CDNA 3/4 Wave64 dense INT8 Matrix-Core GEMM using cdna_mfma_i8_k64 + v_ldexp_f32.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_cdna_mfma_dense_gemm.
// Calls: cdna_mfma_i8_k64, __builtin_amdgcn_ldexpf.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_mfma_dense_gemm_f32(
    const i32* __restrict__ dense_a_i8,
    const i32* __restrict__ dense_b_i8,
    const i32* __restrict__ tile_exp_shifts,
    f32* __restrict__ c_out,
    u32 num_k64_tiles,
    u32 N
) {
    u32 tile_n = __builtin_amdgcn_workgroup_id_x();
    u32 tile_m = __builtin_amdgcn_workgroup_id_y();
    u32 lane = __builtin_amdgcn_workitem_id_x();
    u32 group = lane >> 4u;
    u32 id16 = lane & 15u;

    f32 acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kt = 0u; kt < num_k64_tiles; ++kt) {
        u32 off = ((tile_m * num_k64_tiles + kt) * 64u + lane) * 4u;
        u32 off_b = ((tile_n * num_k64_tiles + kt) * 64u + lane) * 4u;

        i32x4 va = {dense_a_i8[off + 0u], dense_a_i8[off + 1u], dense_a_i8[off + 2u], dense_a_i8[off + 3u]};
        i32x4 vb = {dense_b_i8[off_b + 0u], dense_b_i8[off_b + 1u], dense_b_i8[off_b + 2u], dense_b_i8[off_b + 3u]};
        i32x4 vc = cdna_mfma_i8_k64(va, vb);

        const i32* exp_ptr = tile_exp_shifts + (tile_m * num_k64_tiles + kt) * 16u + group * 4u;
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            acc[r] += __builtin_amdgcn_ldexpf((f32)vc[r], exp_ptr[r]);
        }
    }

    u32 col_n = tile_n * 16u + id16;
    #pragma unroll
    for (u32 r = 0u; r < 4u; ++r) {
        u32 row_m = tile_m * 16u + group * 4u + r;
        c_out[row_m * N + col_n] = acc[r];
    }
}

// CDNA 3/4 Wave64 direct in-register 4-bit E2M1 (NVFP4) SMFMAC GEMM lifting 2*E2M1 into signed
// 8-bit bytes and hoisting 4 micro-block F8_E4M3 scales into a single 100%-Wave64 radix-128
// carry-balanced pair whenever the exponent span across K = 64 fits within 7 octaves.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_nvfp4_inreg_gemm.
// Calls: __builtin_amdgcn_ldexpf, decode_e2m1_twice_i32, opaque_u32_v, __builtin_amdgcn_ballot_w64,
//   sign_extend_i8, __builtin_amdgcn_smfmac_i32_16x16x64_i8, combine_radix128_i8_dot,
//   decode_f8e4m3_to_f32.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_smfmac_nvfp4_inreg_gemm_f32(
    const u32* __restrict__ w_nvfp4_u32,
    const u32* __restrict__ w_scale_e4m3_pk,
    f32 tensor_scale_s2,
    const i32* __restrict__ dense_x_i8,
    f32* __restrict__ c_out,
    u32 M,
    u32 N,
    u32 K,
    i32 act_scale_exp
) {
    u32 tile_n = __builtin_amdgcn_workgroup_id_x();
    u32 tile_m = __builtin_amdgcn_workgroup_id_y();
    u32 lane = __builtin_amdgcn_workitem_id_x();
    u32 group = lane >> 4u;
    u32 id16 = lane & 15u;
    if (tile_m * 16u >= M || tile_n * 16u >= N) {
        return;
    }

    u32 num_k64_tiles = K >> 6u;
    u32 u32_per_row = K >> 3u;
    f32 half_s2_x = __builtin_amdgcn_ldexpf(tensor_scale_s2, act_scale_exp - 1);
    f32 acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (u32 kt = 0u; kt < num_k64_tiles; ++kt) {
        u32 k16 = kt * 4u + group;
        u32 row_load = tile_m * 16u + id16;
        u32 w0 = (row_load < M) ? w_nvfp4_u32[row_load * u32_per_row + k16 * 2u + 0u] : 0u;
        u32 w1 = (row_load < M) ? w_nvfp4_u32[row_load * u32_per_row + k16 * 2u + 1u] : 0u;

        u32 e0 = 0u, e1 = 0u, o0 = 0u, o1 = 0u;
        #pragma unroll
        for (u32 b = 0u; b < 4u; ++b) {
            u32 sh = (b & 1u) * 4u + (b >> 1u) * 16u;
            i32 ve0 = decode_e2m1_twice_i32((w0 >> sh) & 0xFu);
            i32 ve1 = decode_e2m1_twice_i32((w1 >> sh) & 0xFu);
            i32 vo0 = decode_e2m1_twice_i32((w0 >> (sh + 8u)) & 0xFu);
            i32 vo1 = decode_e2m1_twice_i32((w1 >> (sh + 8u)) & 0xFu);
            e0 |= (((u32)ve0 & 0xFFu) << (8u * b));
            e1 |= (((u32)ve1 & 0xFFu) << (8u * b));
            o0 |= (((u32)vo0 & 0xFFu) << (8u * b));
            o1 |= (((u32)vo1 & 0xFFu) << (8u * b));
        }

        u32 base_b = ((tile_n * num_k64_tiles + kt) * 64u + lane) * 4u;
        i32x4 vb = {dense_x_i8[base_b], dense_x_i8[base_b + 1u], dense_x_i8[base_b + 2u], dense_x_i8[base_b + 3u]};
        i32x4 zero_c = {0, 0, 0, 0};

        u32 row_pk_sc = (row_load < M) ? w_scale_e4m3_pk[row_load * num_k64_tiles + kt] : 0u;
        u32 my_sb = opaque_u32_v((row_pk_sc >> (group * 8u)) & 0xFFu);
        u32 max_exp = 0u, min_nz_exp = 255u;
        #pragma unroll
        for (u32 g = 0u; g < 4u; ++g) {
            u32 sb_g = opaque_u32_v((row_pk_sc >> (g * 8u)) & 0xFFu);
            u32 eg = opaque_u32_v((sb_g >> 3u) & 0xFu);
            u32 eff_e = opaque_u32_v((eg != 0u) ? eg : (((sb_g & 7u) != 0u) ? 1u : 0u));
            if (eff_e > max_exp) max_exp = eff_e;
            if (eff_e != 0u && eff_e < min_nz_exp) min_nz_exp = eff_e;
        }

        u32 sb4[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            u32 row_m = tile_m * 16u + group * 4u + r;
            if (row_m < M) {
                sb4[r] = w_scale_e4m3_pk[row_m * num_k64_tiles + kt];
            }
        }

        bool wide_span = (max_exp > min_nz_exp) && ((max_exp - min_nz_exp) > 7u);
        if (__builtin_amdgcn_ballot_w64(wide_span) == 0ULL) {
            u32 eg = (my_sb >> 3u) & 0xFu;
            u32 mg = my_sb & 7u;
            u32 eff_e = (eg != 0u) ? eg : ((mg != 0u) ? 1u : 0u);
            u32 mant4 = (eg != 0u) ? (8u + mg) : mg;
            u32 sh = (eff_e != 0u && max_exp >= eff_e) ? (7u - (max_exp - eff_e)) : 0u;
            u32 mult = (eff_e != 0u) ? (mant4 << sh) : 0u;

            u32 eh0 = 0u, eh1 = 0u, el0 = 0u, el1 = 0u;
            u32 oh0 = 0u, oh1 = 0u, ol0 = 0u, ol1 = 0u;
            #pragma unroll
            for (u32 b = 0u; b < 4u; ++b) {
                u32 bsh = b * 8u;
                i32 pe0 = sign_extend_i8((e0 >> bsh) & 0xFFu) * (i32)mult;
                i32 pe1 = sign_extend_i8((e1 >> bsh) & 0xFFu) * (i32)mult;
                i32 po0 = sign_extend_i8((o0 >> bsh) & 0xFFu) * (i32)mult;
                i32 po1 = sign_extend_i8((o1 >> bsh) & 0xFFu) * (i32)mult;
                i32 pe0_h = (pe0 + 64) >> 7, pe0_l = pe0 - (pe0_h << 7);
                i32 pe1_h = (pe1 + 64) >> 7, pe1_l = pe1 - (pe1_h << 7);
                i32 po0_h = (po0 + 64) >> 7, po0_l = po0 - (po0_h << 7);
                i32 po1_h = (po1 + 64) >> 7, po1_l = po1 - (po1_h << 7);
                eh0 |= (((u32)pe0_h & 0xFFu) << bsh); el0 |= (((u32)pe0_l & 0xFFu) << bsh);
                eh1 |= (((u32)pe1_h & 0xFFu) << bsh); el1 |= (((u32)pe1_l & 0xFFu) << bsh);
                oh0 |= (((u32)po0_h & 0xFFu) << bsh); ol0 |= (((u32)po0_l & 0xFFu) << bsh);
                oh1 |= (((u32)po1_h & 0xFFu) << bsh); ol1 |= (((u32)po1_l & 0xFFu) << bsh);
            }

            i32x4 vc_hi = __builtin_amdgcn_smfmac_i32_16x16x64_i8((i32x2){(i32)eh0, (i32)eh1}, vb, zero_c, (i32)0x44444444u, 0, 0);
            vc_hi = __builtin_amdgcn_smfmac_i32_16x16x64_i8((i32x2){(i32)oh0, (i32)oh1}, vb, vc_hi, (i32)0xEEEEEEEEu, 0, 0);
            i32x4 vc_lo = __builtin_amdgcn_smfmac_i32_16x16x64_i8((i32x2){(i32)el0, (i32)el1}, vb, zero_c, (i32)0x44444444u, 0, 0);
            vc_lo = __builtin_amdgcn_smfmac_i32_16x16x64_i8((i32x2){(i32)ol0, (i32)ol1}, vb, vc_lo, (i32)0xEEEEEEEEu, 0, 0);

            #pragma unroll
            for (u32 r = 0u; r < 4u; ++r) {
                u32 row_m = tile_m * 16u + group * 4u + r;
                if (row_m < M) {
                    u32 r_pk = sb4[r];
                    u32 r_max_e = 0u;
                    #pragma unroll
                    for (u32 g = 0u; g < 4u; ++g) {
                        u32 sbg = opaque_u32_v((r_pk >> (g * 8u)) & 0xFFu);
                        u32 eg_r = opaque_u32_v((sbg >> 3u) & 0xFu);
                        u32 ef_r = opaque_u32_v((eg_r != 0u) ? eg_r : (((sbg & 7u) != 0u) ? 1u : 0u));
                        if (ef_r > r_max_e) r_max_e = ef_r;
                    }
                    if (r_max_e != 0u) {
                        f32 row_sc = __builtin_amdgcn_ldexpf(half_s2_x, (i32)r_max_e - 17);
                        acc[r] += (f32)combine_radix128_i8_dot(vc_hi[r], vc_lo[r]) * row_sc;
                    }
                }
            }
        } else {
            #pragma unroll
            for (u32 g = 0u; g < 4u; ++g) {
                i32x2 va_ev = (group == g) ? (i32x2){(i32)e0, (i32)e1} : (i32x2){0, 0};
                i32x2 va_od = (group == g) ? (i32x2){(i32)o0, (i32)o1} : (i32x2){0, 0};
                i32x4 vc_ev = __builtin_amdgcn_smfmac_i32_16x16x64_i8(va_ev, vb, zero_c, (i32)0x44444444u, 0, 0);
                i32x4 vc = __builtin_amdgcn_smfmac_i32_16x16x64_i8(va_od, vb, vc_ev, (i32)0xEEEEEEEEu, 0, 0);
                #pragma unroll
                for (u32 r = 0u; r < 4u; ++r) {
                    u32 row_m = tile_m * 16u + group * 4u + r;
                    if (row_m < M) {
                        u32 sb = (sb4[r] >> (g << 3u)) & 0xFFu;
                        acc[r] += (f32)vc[r] * (decode_f8e4m3_to_f32(sb) * half_s2_x);
                    }
                }
            }
        }
    }

    u32 col_n = tile_n * 16u + id16;
    if (col_n < N) {
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            u32 row_m = tile_m * 16u + group * 4u + r;
            if (row_m < M) {
                c_out[row_m * N + col_n] = acc[r];
            }
        }
    }
}

// CDNA 3/4 Wave64 version-0.2 TOPS-Cascade Plane-A ExactFunnel MFMA GEMM hoisting 4 micro-block
// exponents into a 100%-Wave64 radix-128 pair whenever the exponent span across K = 64 is <= 7.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_tcas_plane_a_gemm.
// Calls: opaque_u32_v, __builtin_amdgcn_ballot_w64, sign_extend_i8, cdna_mfma_i8_k64,
//   combine_radix128_i8_dot, __builtin_amdgcn_ldexpf.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_mfma_funnel_plane_a_gemm_f32(
    const u32* __restrict__ w_qhi8_u32,
    const u32* __restrict__ w_emax_pk,
    const i32* __restrict__ dense_x_i8,
    f32* __restrict__ c_out,
    u32 num_k64_tiles,
    u32 N
) {
    u32 tile_n = __builtin_amdgcn_workgroup_id_x();
    u32 tile_m = __builtin_amdgcn_workgroup_id_y();
    u32 lane = __builtin_amdgcn_workitem_id_x();
    u32 group = lane >> 4u;
    u32 id16 = lane & 15u;

    f32 acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u32 qwords_per_row = num_k64_tiles * 16u;

    for (u32 kt = 0u; kt < num_k64_tiles; ++kt) {
        u32 row_load = tile_m * 16u + id16;
        const u32* qp = w_qhi8_u32 + row_load * qwords_per_row + kt * 16u + group * 4u;
        u32 base_b = ((tile_n * num_k64_tiles + kt) * 64u + lane) * 4u;
        i32x4 va = {(i32)qp[0], (i32)qp[1], (i32)qp[2], (i32)qp[3]};
        i32x4 vb = {dense_x_i8[base_b], dense_x_i8[base_b + 1u], dense_x_i8[base_b + 2u], dense_x_i8[base_b + 3u]};

        u32 row_em_pk = w_emax_pk[row_load * num_k64_tiles + kt];
        u32 my_em = opaque_u32_v((row_em_pk >> (group * 8u)) & 0xFFu);
        u32 max_em = 0u, min_nz_em = 255u;
        #pragma unroll
        for (u32 g = 0u; g < 4u; ++g) {
            u32 eg = opaque_u32_v((row_em_pk >> (g * 8u)) & 0xFFu);
            if (eg > max_em) max_em = eg;
            if (eg != 0u && eg < min_nz_em) min_nz_em = eg;
        }

        u32 emax4[4];
        #pragma unroll
        for (u32 r = 0u; r < 4u; ++r) {
            u32 row_m = tile_m * 16u + group * 4u + r;
            emax4[r] = w_emax_pk[row_m * num_k64_tiles + kt];
        }

        bool wide_em = (max_em > min_nz_em) && ((max_em - min_nz_em) > 7u);
        if (__builtin_amdgcn_ballot_w64(wide_em) == 0ULL) {
            u32 sh = (my_em != 0u && max_em >= my_em) ? (7u - (max_em - my_em)) : 0u;
            i32x4 va_hi = {0, 0, 0, 0};
            i32x4 va_lo = {0, 0, 0, 0};
            if (my_em != 0u) {
                #pragma unroll
                for (u32 w = 0u; w < 4u; ++w) {
                    u32 qw = (u32)va[w];
                    u32 hw = 0u, lw = 0u;
                    #pragma unroll
                    for (u32 b = 0u; b < 4u; ++b) {
                        u32 bsh = b * 8u;
                        i32 qv = sign_extend_i8((qw >> bsh) & 0xFFu) << sh;
                        i32 qh = (qv + 64) >> 7;
                        i32 ql = qv - (qh << 7);
                        hw |= (((u32)qh & 0xFFu) << bsh);
                        lw |= (((u32)ql & 0xFFu) << bsh);
                    }
                    va_hi[w] = (i32)hw;
                    va_lo[w] = (i32)lw;
                }
            }
            i32x4 vc_h = cdna_mfma_i8_k64(va_hi, vb);
            i32x4 vc_l = {0, 0, 0, 0};
            if (__builtin_amdgcn_ballot_w64((va_lo[0] | va_lo[1] | va_lo[2] | va_lo[3]) != 0) != 0ULL) {
                vc_l = cdna_mfma_i8_k64(va_lo, vb);
            }
            #pragma unroll
            for (u32 r = 0u; r < 4u; ++r) {
                u32 r_pk = emax4[r];
                u32 r_max_em = 0u;
                #pragma unroll
                for (u32 g = 0u; g < 4u; ++g) {
                    u32 eg_r = opaque_u32_v((r_pk >> (g * 8u)) & 0xFFu);
                    if (eg_r > r_max_em) r_max_em = eg_r;
                }
                if (r_max_em != 0u) {
                    acc[r] += __builtin_amdgcn_ldexpf((f32)combine_radix128_i8_dot(vc_h[r], vc_l[r]), (i32)r_max_em - 140);
                }
            }
        } else {
            #pragma unroll
            for (u32 g = 0u; g < 4u; ++g) {
                i32x4 va_g = (group == g) ? va : (i32x4){0, 0, 0, 0};
                i32x4 vc = cdna_mfma_i8_k64(va_g, vb);
                #pragma unroll
                for (u32 r = 0u; r < 4u; ++r) {
                    u32 emax = (emax4[r] >> (g << 3u)) & 0xFFu;
                    if (emax != 0u) {
                        acc[r] += __builtin_amdgcn_ldexpf((f32)vc[r], (i32)emax - 133);
                    }
                }
            }
        }
    }

    u32 col_n = tile_n * 16u + id16;
    #pragma unroll
    for (u32 r = 0u; r < 4u; ++r) {
        u32 row_m = tile_m * 16u + group * 4u + r;
        c_out[row_m * N + col_n] = acc[r];
    }
}

#endif // LSI4_GPU_AMD_CDNA_LEGACY_V2_KERNELS_HPP
