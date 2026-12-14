// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_CDNA_DIRECT_MATRIX_CORE_GEMM_HPP
#define LSI4_GPU_AMD_CDNA_DIRECT_MATRIX_CORE_GEMM_HPP

// gpu_amd/cdna/direct_matrix_core_gemm.hpp — Stage 2A (Instinct CDNA 3/4 Wave64): Pure-Integer
// 32-Bit MFMA / SMFMAC Matrix-Core Horner Primitives, Coalesced Bank-Conflict-Free LDS Sticky-I64
// / Sticky-U128 Accumulators, and Template-Specialized <16-KB Decode & Prefill Kernels.
//
// What this module computes:
//   1. Hardware 32-bit integer Matrix-Core building blocks for AMD Instinct CDNA 3
//      (gfx942: v_mfma_i32_16x16x32_i8 & v_smfmac_i32_16x16x64_i8) and CDNA 4
//      (gfx950: double-rate v_mfma_i32_16x16x64_i8 & v_smfmac_i32_16x16x64_i8) in native
//      64-lane wavefront mode, mapping (lane = group * 16 + id16, vgpr_idx = 0..3) ->
//      (row = group * 4 + vgpr_idx, col = id16).
//   2. Signed and unsigned 8-bit full-K64 (cdna_mfma_iu8_k64, cdna_smfmac_iu8_k64) and
//      per-16-column sub-block (cdna_mfma_iu8_k16_w0) Matrix-Core primitives using the exact
//      decomposition u = 2 * ((u >> 1) & 0x7F) + (u & 1), plus 4-bit dense and 2-of-4 sparse
//      nibble unpackers via v_perm_b32.
//   3. Zero-bank-conflict Wave64 Local Data Share layout (CdnaMcSpecLds) with XOR-swizzled
//      32-bank activation staging (col32 = id16 | (((wo ^ (wo >> 2)) & 1) << 4)), coalesced
//      62-bit StickyAccI64 (1 pass/tile) and 126-bit 2 x u64 StickySuperAccI128 (2 passes/tile,
//      FP32-only) accumulators, pure-integer unsigned division without v_div_scale_f32, and
//      compact single-step integer RNE output epilogue.
//   4. Fourteen dedicated <16,384-byte .text CDNA Wave64 Matrix-Core entrypoints specialized
//      across Decode (N <= 16, 1 wave = 64 threads/WG, 0 cross-wave barriers) and Prefill
//      (N > 16, 4 waves = 256 threads/WG, cooperative LDS staging):
//        - lsi4_cdna_v3_raw_mc_{gemm,prefill}_f32: Raw INT8, UINT8, INT4, UINT4, NVFP4, FP8.
//        - lsi4_cdna_v3_direct_mc_{gemm,prefill}_f32: Direct subformats 10, 12, 14, 20 (i64).
//        - lsi4_cdna_v3_direct_fp32_{dec,pre}_f32: Direct 24..32b subformats 13, 15, 17 (u128).
//        - lsi4_cdna_v3_sparse_mc_{gemm,prefill}_f32: 4-bit sparse/low-bit subformats 1,2,3,4,6.
//        - lsi4_cdna_v3_spi8_mc_{dec,pre}_f32: 8-bit sparse & hybrid subformats 5, 7, 8, 9, 11.
//        - lsi4_cdna_v3_comp_mc_{dec,pre}_f32: Sub-64 companion dense subformats 2,7,8,10,12,13,15,17.
//        - lsi4_cdna_v3_csp_mc_{dec,pre}_f32: Sub-64 companion 2:4 sparse subformats 1, 9, 20.
//
// Why its math is exact:
//   CDNA MFMA_i8 and SMFMAC_i8 instructions interpret both operands as signed bytes in [-128, 127].
//   Splitting unsigned bytes u in [0, 255] into u_hi = (u >> 1) in [0, 127] and u_lo = (u & 1) in
//   {0, 1} keeps all operands non-negative signed bytes so 2 * MFMA(a, u_hi) + MFMA(a, u_lo) ==
//   a * u identically; all K-blocks, zero-point ring terms, post-scales, and biases merge inside
//   StickyAccI64 or StickySuperAccI128 before one ties-to-even IEEE-754 RNE step.
//
// Used by:
//   - Included second in chronological execution order by gpu_amd/lsi4_cdna_instinct.cpp
//   - Shared CDNA helpers called by gpu_amd/cdna/{dyadic_swar_matrix_core_gemm,
//     exact_funnel_and_embed, legacy_v2_kernels}.hpp
//   - Entrypoints launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/linear_executor.rs
//
// Calls:
//   - Primitives in gpu_amd/include/{common_types, integer_float_bijections,
//     sticky_int128_accumulator, inline_outlier_strip, splitk_epilogue_common}.hpp.

#include "../include/common_types.hpp"
#include "../include/integer_float_bijections.hpp"
#include "../include/sticky_int128_accumulator.hpp"
#include "../include/inline_outlier_strip.hpp"
#include "../include/splitk_epilogue_common.hpp"

#ifndef LSI4_CDNA_ACT_GROUP_SCALE_X24_OFF
#define LSI4_CDNA_ACT_GROUP_SCALE_X24_OFF 56u
#define LSI4_CDNA_ACT_GROUP_SCALE_X16_OFF 60u
#endif

using i64x4 = i64 __attribute__((ext_vector_type(4)));

// Execute one [16 x 16 x 64] signed 8-bit Matrix-Core dot product across a 64-lane CDNA wavefront,
// dispatching single-instruction v_mfma_i32_16x16x64_i8 on CDNA 4 (gfx950) and two chained
// v_mfma_i32_16x16x32_i8 instructions on CDNA 3 (gfx942).
static __attribute__((always_inline)) i32x4 cdna_mfma_i8_k64(i32x4 va, i32x4 vb) {
    i32x4 vc = {0, 0, 0, 0};
#if defined(__gfx950__)
    vc = __builtin_amdgcn_mfma_i32_16x16x64_i8(va, vb, vc, 0, 0, 0);
#else
    i64 da0 = ((i64)(u32)va[1] << 32) | (u32)va[0];
    i64 db0 = ((i64)(u32)vb[1] << 32) | (u32)vb[0];
    vc = __builtin_amdgcn_mfma_i32_16x16x32_i8(da0, db0, vc, 0, 0, 0);
    i64 da1 = ((i64)(u32)va[3] << 32) | (u32)va[2];
    i64 db1 = ((i64)(u32)vb[3] << 32) | (u32)vb[2];
    vc = __builtin_amdgcn_mfma_i32_16x16x32_i8(da1, db1, vc, 0, 0, 0);
#endif
    return vc;
}

// Compute exact [16 x 16 x 64] signed-8-bit weight (va) by unsigned-8-bit activation (vb_u)
// dense Matrix-Core dot product on CDNA via b_u = 2 * (b_u >> 1) + (b_u & 1).
static __attribute__((always_inline)) i32x4 cdna_mfma_s8_u8_k64(i32x4 va, i32x4 vb_u) {
    i32x4 vb_hi, vb_lo;
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        u32 uw = (u32)vb_u[w];
        vb_hi[w] = (i32)((uw >> 1u) & 0x7F7F7F7Fu);
        vb_lo[w] = (i32)(uw & 0x01010101u);
    }
    i32x4 ch = cdna_mfma_i8_k64(va, vb_hi);
    i32x4 cl = cdna_mfma_i8_k64(va, vb_lo);
    i32x4 out;
    #pragma unroll
    for (u32 r = 0u; r < 4u; ++r) {
        out[r] = shl_i32_safe(ch[r], 1u) + cl[r];
    }
    return out;
}

// Compute exact [16 x 16 x 64] 2-of-4 structured-sparse signed-8-bit weight (va_sp, vidx) by
// unsigned-8-bit activation (vb_u) Matrix-Core dot product on CDNA v_smfmac_i32_16x16x64_i8.
static __attribute__((always_inline)) i32x4 cdna_smfmac_s8_u8_k64(i32x2 va_sp, i32x4 vb_u, i32 vidx) {
    i32x4 zc = {0, 0, 0, 0};
    i32x4 vb_hi = {
        (i32)(((u32)vb_u[0] >> 1u) & 0x7F7F7F7Fu),
        (i32)(((u32)vb_u[1] >> 1u) & 0x7F7F7F7Fu),
        (i32)(((u32)vb_u[2] >> 1u) & 0x7F7F7F7Fu),
        (i32)(((u32)vb_u[3] >> 1u) & 0x7F7F7F7Fu)
    };
    i32x4 vb_lo = {
        (i32)((u32)vb_u[0] & 0x01010101u),
        (i32)((u32)vb_u[1] & 0x01010101u),
        (i32)((u32)vb_u[2] & 0x01010101u),
        (i32)((u32)vb_u[3] & 0x01010101u)
    };
    i32x4 ch = __builtin_amdgcn_smfmac_i32_16x16x64_i8(va_sp, vb_hi, zc, vidx, 0, 0);
    i32x4 cl = __builtin_amdgcn_smfmac_i32_16x16x64_i8(va_sp, vb_lo, zc, vidx, 0, 0);
    i32x4 out;
    #pragma unroll
    for (u32 r = 0u; r < 4u; ++r) {
        out[r] = shl_i32_safe(ch[r], 1u) + cl[r];
    }
    return out;
}

// Prevent MachineLICM from hoisting loop-invariant VGPR comparison masks (s[a:a+1] pairs)
// across high-pressure inner loops so each comparison reuses dedicated VCC (0 general SGPRs).
static __attribute__((always_inline)) u32 sink_u32_v(u32 x) {
    asm volatile("" : "+v"(x));
    return x;
}

// Pure-integer unsigned 32-bit quotient n / d (d > 0) avoiding AMDGPU v_div_scale_f32 lowering
// and nested divergent EXEC-mask saves.
static __attribute__((always_inline)) u32 div_u32_cdna_int(u32 n, u32 d) {
    u32 q = 0u;
    u32 rem = (d > 0u) ? n : 0u;
    u32 step_d = (d > 0u) ? d : 1u;
    u32 shift = (rem >= step_d) ? ((u32)__builtin_clz(step_d) - (u32)__builtin_clz(rem)) : 0u;
    #pragma clang loop unroll(disable)
    for (u32 i = 0u; i <= shift; ++i) {
        u32 s = shift - i;
        u32 ds = step_d << s;
        u32 ge = (rem >= ds) ? 1u : 0u;
        rem -= (ge != 0u) ? ds : 0u;
        q |= (ge << s);
    }
    return (d <= 1u) ? n : q;
}

// Single-subblock [16 x 16 x 16] signed 8-bit Matrix-Core dot product on Wave64:
// lane = (group << 4) | id16 supplies 4 signed bytes at k_in_16 = group * 4 + (0..3) in va0 / vb0.
static __attribute__((always_inline)) i32x4 cdna_mfma_s8_k16_w0(u32 va0, u32 vb0) {
    i32x4 vc = {0, 0, 0, 0};
#if defined(__gfx950__)
    i32x4 va = {(i32)va0, 0, 0, 0};
    i32x4 vb = {(i32)vb0, 0, 0, 0};
    vc = __builtin_amdgcn_mfma_i32_16x16x64_i8(va, vb, vc, 0, 0, 0);
#else
    i64 da = (i64)(u64)va0;
    i64 db = (i64)(u64)vb0;
    vc = __builtin_amdgcn_mfma_i32_16x16x32_i8(da, db, vc, 0, 0, 0);
#endif
    return vc;
}

// General signed/unsigned [16 x 16 x 16] Wave64 Matrix-Core dot product over word 0 (4 bytes/lane).
static __attribute__((always_inline)) i32x4 cdna_mfma_iu8_k16_w0(
    u32 sign_w, u32 va0, u32 sign_b, u32 vb0
) {
    i32x4 acc = {0, 0, 0, 0};
    u32 wp_cnt = (sign_w != 0u) ? 1u : 2u;
    u32 bp_cnt = (sign_b != 0u) ? 1u : 2u;
    #pragma clang loop unroll(disable)
    for (u32 wp = 0u; wp < wp_cnt; ++wp) {
        u32 aw = (sign_w != 0u) ? va0 : ((wp == 0u) ? ((va0 >> 1u) & 0x7F7F7F7Fu) : (va0 & 0x01010101u));
        u32 w_sh = (sign_w == 0u && wp == 0u) ? 1u : 0u;
        #pragma clang loop unroll(disable)
        for (u32 bp = 0u; bp < bp_cnt; ++bp) {
            u32 bw = (sign_b != 0u) ? vb0 : ((bp == 0u) ? ((vb0 >> 1u) & 0x7F7F7F7Fu) : (vb0 & 0x01010101u));
            u32 sh = w_sh + ((sign_b == 0u && bp == 0u) ? 1u : 0u);
            i32x4 p = cdna_mfma_s8_k16_w0(aw, bw);
            #pragma unroll
            for (u32 r = 0u; r < 4u; ++r) {
                acc[r] += shl_i32_safe(p[r], sh);
            }
        }
    }
    return acc;
}

// General signed/unsigned [16 x 16 x 64] Wave64 dense Matrix-Core dot product (16 bytes/lane).
static __attribute__((always_inline)) i32x4 cdna_mfma_iu8_k64(
    u32 sign_w, i32x4 va, u32 sign_b, i32x4 vb
) {
    i32x4 acc = {0, 0, 0, 0};
    u32 wp_cnt = (sign_w != 0u) ? 1u : 2u;
    u32 bp_cnt = (sign_b != 0u) ? 1u : 2u;
    #pragma clang loop unroll(disable)
    for (u32 wp = 0u; wp < wp_cnt; ++wp) {
        i32x4 aw = va;
        if (sign_w == 0u) {
            #pragma unroll
            for (u32 w = 0u; w < 4u; ++w) {
                u32 u = (u32)va[w];
                aw[w] = (i32)((wp == 0u) ? ((u >> 1u) & 0x7F7F7F7Fu) : (u & 0x01010101u));
            }
        }
        u32 w_sh = (sign_w == 0u && wp == 0u) ? 1u : 0u;
        #pragma clang loop unroll(disable)
        for (u32 bp = 0u; bp < bp_cnt; ++bp) {
            i32x4 bw = vb;
            if (sign_b == 0u) {
                #pragma unroll
                for (u32 w = 0u; w < 4u; ++w) {
                    u32 u = (u32)vb[w];
                    bw[w] = (i32)((bp == 0u) ? ((u >> 1u) & 0x7F7F7F7Fu) : (u & 0x01010101u));
                }
            }
            u32 sh = w_sh + ((sign_b == 0u && bp == 0u) ? 1u : 0u);
            i32x4 p = cdna_mfma_i8_k64(aw, bw);
            #pragma unroll
            for (u32 r = 0u; r < 4u; ++r) {
                acc[r] += shl_i32_safe(p[r], sh);
            }
        }
    }
    return acc;
}

// General signed/unsigned [16 x 16 x 64] Wave64 2-of-4 structured-sparse Matrix-Core dot product.
static __attribute__((always_inline)) i32x4 cdna_smfmac_iu8_k64(
    u32 sign_w, i32x2 va_sp, u32 sign_b, i32x4 vb, i32 vidx16
) {
    i32x4 acc = {0, 0, 0, 0};
    i32x4 zc = {0, 0, 0, 0};
    u32 wp_cnt = (sign_w != 0u) ? 1u : 2u;
    u32 bp_cnt = (sign_b != 0u) ? 1u : 2u;
    #pragma clang loop unroll(disable)
    for (u32 wp = 0u; wp < wp_cnt; ++wp) {
        i32x2 aw = va_sp;
        if (sign_w == 0u) {
            #pragma unroll
            for (u32 w = 0u; w < 2u; ++w) {
                u32 u = (u32)va_sp[w];
                aw[w] = (i32)((wp == 0u) ? ((u >> 1u) & 0x7F7F7F7Fu) : (u & 0x01010101u));
            }
        }
        u32 w_sh = (sign_w == 0u && wp == 0u) ? 1u : 0u;
        #pragma clang loop unroll(disable)
        for (u32 bp = 0u; bp < bp_cnt; ++bp) {
            i32x4 bw = vb;
            if (sign_b == 0u) {
                #pragma unroll
                for (u32 w = 0u; w < 4u; ++w) {
                    u32 u = (u32)vb[w];
                    bw[w] = (i32)((bp == 0u) ? ((u >> 1u) & 0x7F7F7F7Fu) : (u & 0x01010101u));
                }
            }
            u32 sh = w_sh + ((sign_b == 0u && bp == 0u) ? 1u : 0u);
            i32x4 p = __builtin_amdgcn_smfmac_i32_16x16x64_i8(aw, bw, zc, vidx16, 0, 0);
            #pragma unroll
            for (u32 r = 0u; r < 4u; ++r) {
                acc[r] += shl_i32_safe(p[r], sh);
            }
        }
    }
    return acc;
}

// Borrow-free SWAR sign extension of four 4-bit nibbles (stored in low 4 bits of each byte) to i8x4.
static __attribute__((always_inline)) u32 sext_i4x4_swar(u32 u) {
    return u | ((u & 0x08080808u) * 0x1Eu);
}

// Unpack an 8-nibble 32-bit word (n0..n7) into two 4-byte words ([n0..n3], [n4..n7]) via v_perm_b32.
static __attribute__((always_inline)) void unpack_nib8_to_u8x4_pair(
    u32 pk8, bool signed_i4, u32& out_lo, u32& out_hi
) {
    u32 ev4 = pk8 & 0x0F0F0F0Fu;
    u32 od4 = (pk8 >> 4u) & 0x0F0F0F0Fu;
    u32 u0 = __builtin_amdgcn_perm(od4, ev4, 0x05010400u);
    u32 u1 = __builtin_amdgcn_perm(od4, ev4, 0x07030602u);
    out_lo = signed_i4 ? sext_i4x4_swar(u0) : u0;
    out_hi = signed_i4 ? sext_i4x4_swar(u1) : u1;
}

// Template-specialized CDNA Wave64 Local Data Share layout bounded to <= 14,848 B per workgroup
// (2,560 B on 1-wave Decode; 14,848 B on 4-wave Prefill <= 16,384 B -> full 4-WG / 16-wave CU
// occupancy on gfx942 and gfx950 with 0 bank conflicts across all 64 lanes):
//   - i64 (USE_U128 == false): all 4 rows/lane in 1 pass (r_grp = 0).
//   - FP32 u128 (USE_U128 == true): 2 rows/pass across r_grp = 0..1.
template <bool IS_PREFILL, bool USE_U128>
struct __attribute__((aligned(16))) CdnaMcSpecLds;

template <>
struct __attribute__((aligned(16))) CdnaMcSpecLds<false, false> {
    i64 acc_sig[4][64];
    u32 acc_exp_pk[2][64];
    u32 wg_args[1][10];
};

template <>
struct __attribute__((aligned(16))) CdnaMcSpecLds<true, false> {
    i64 acc_sig[4][256];
    u32 acc_exp_pk[2][256];
    u32 act_t[36][32];
    u32 wg_args[4][10];
};

template <>
struct __attribute__((aligned(16))) CdnaMcSpecLds<false, true> {
    u64 acc_hi[2][64];
    u64 acc_lo[2][64];
    u32 acc_se[2][64];
    u32 wg_args[1][10];
};

template <>
struct __attribute__((aligned(16))) CdnaMcSpecLds<true, true> {
    u64 acc_hi[2][256];
    u64 acc_lo[2][256];
    u32 acc_se[2][256];
    u32 act_t[36][32];
    u32 wg_args[4][10];
};

template <bool IS_PREFILL, bool USE_U128>
static __attribute__((always_inline)) void stash_cdna_epilogue_args_lds(
    __attribute__((address_space(3))) CdnaMcSpecLds<IS_PREFILL, USE_U128>& lds,
    u32 wave_id,
    u32 lane,
    const u32* bias_u32,
    u32* out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride,
    u32 per_row_comp_u32
) {
    if (lane == 0u) {
        u64 b64 = (u64)bias_u32;
        u64 o64 = (u64)out_u32;
        lds.wg_args[wave_id][0] = ps_sig32;
        lds.wg_args[wave_id][1] = ps_exp_flags;
        lds.wg_args[wave_id][2] = dtypes_packed;
        lds.wg_args[wave_id][3] = call_flags;
        lds.wg_args[wave_id][4] = out_row_stride;
        lds.wg_args[wave_id][5] = per_row_comp_u32;
        lds.wg_args[wave_id][6] = (u32)b64;
        lds.wg_args[wave_id][7] = (u32)(b64 >> 32u);
        lds.wg_args[wave_id][8] = (u32)o64;
        lds.wg_args[wave_id][9] = (u32)(o64 >> 32u);
    }
    _wave64_lds_fence();
}

// Zero-bank-conflict column index in act_t[wo][32] guaranteeing 32 distinct banks across every
// 32-lane Wave64 sub-phase for K=64 reads (wo = b + group*4 + w), K=16 reads (wo = b + g*4 + group),
// and uniform metadata broadcasts (wo in 32..35).
static __attribute__((always_inline)) u32 cdna_act_lds_col32(u32 wo, u32 tok_col16) {
    return tok_col16 | (((wo ^ (wo >> 2u)) & 1u) << 4u);
}

template <typename T>
static __attribute__((always_inline)) const T* ptr_add_u32_masked(const T* base, u32 idx) {
    return base + ((u64)idx & 0xFFFFFFFFULL);
}

template <typename T>
static __attribute__((always_inline)) T* ptr_add_u32_masked_mut(T* base, u32 idx) {
    return base + ((u64)idx & 0xFFFFFFFFULL);
}

static __attribute__((always_inline)) i32 unpack_exp16_slot(u32 pk, u32 hi_slot) {
    u32 raw16 = (pk >> (hi_slot * 16u)) & 0xFFFFu;
    return (i32)(raw16 ^ 0x8000u) - 0x8000;
}

static __attribute__((always_inline)) u32 write_exp16_slot(u32 pk, u32 hi_slot, i32 exp2) {
    u32 sh = hi_slot * 16u;
    i32 cl = (exp2 < -32768) ? -32768 : ((exp2 > 32767) ? 32767 : exp2);
    return (pk & ~(0xFFFFu << sh)) | (((u32)cl & 0xFFFFu) << sh);
}

static __attribute__((always_inline)) u32 pack_u128_se(u32 sign, i32 exp2) {
    return ((sign & 1u) << 31u) | ((u32)exp2 & 0x7FFFFFFFu);
}

static __attribute__((always_inline)) void unpack_u128_se_pair(u32 se, u32& sign_out, i32& exp2_out) {
    sign_out = se >> 31u;
    u32 raw31 = se & 0x7FFFFFFFu;
    exp2_out = (i32)(raw31 ^ 0x40000000u) - 0x40000000;
}

template <bool IS_PREFILL, bool USE_U128>
static __attribute__((always_inline)) void zero_cdna_mc_spec_lds_acc(
    __attribute__((address_space(3))) CdnaMcSpecLds<IS_PREFILL, USE_U128>& lds,
    u32 tid
) {
    if constexpr (USE_U128) {
        #pragma unroll
        for (u32 r = 0u; r < 2u; ++r) {
            lds.acc_hi[r][tid] = 0ULL;
            lds.acc_lo[r][tid] = 0ULL;
            lds.acc_se[r][tid] = 0u;
        }
    } else {
        #pragma clang loop unroll(disable)
        for (u32 r = 0u; r < 4u; ++r) {
            lds.acc_sig[r][tid] = 0LL;
        }
        lds.acc_exp_pk[0][tid] = 0u;
        lds.acc_exp_pk[1][tid] = 0u;
    }
    _wave64_lds_fence();
}

template <bool USE_U128>
static __attribute__((always_inline)) void stage_cdna_prefill_act_t(
    __attribute__((address_space(3))) CdnaMcSpecLds<true, USE_U128>& lds,
    const u32* single_src,
    u32 tile_n,
    u32 N,
    u32 num_b64,
    u32 blk64,
    u32 wave_id,
    u32 lane
) {
    #pragma clang loop unroll(disable)
    for (u32 c_sub = 0u; c_sub < 4u; ++c_sub) {
        u32 c_loc = wave_id * 4u + c_sub;
        u32 gn = tile_n * 16u + c_loc;
        const u32* g_rec = ptr_add_u32_masked(single_src, (gn * num_b64 + blk64) * CDNA_ACT_TILE_U32_STRIDE);
        if (lane < 36u) {
            u32 src_w = (lane < 32u) ? lane : (LSI4_CDNA_ACT_SCALE_X24_WORD + (lane - 32u));
            lds.act_t[lane][cdna_act_lds_col32(lane, c_loc)] = (gn < N) ? g_rec[src_w] : 0u;
        }
    }
    _strict_barrier();
}

template <bool IS_PREFILL, bool USE_U128>
static __attribute__((always_inline)) u32 load_act_meta_word_cdna(
    __attribute__((address_space(3))) const CdnaMcSpecLds<IS_PREFILL, USE_U128>& lds,
    const u32* act_gmem,
    bool use_coop_lds,
    u32 id16,
    u32 lds_row,
    u32 gmem_word
) {
    if constexpr (IS_PREFILL) {
        return use_coop_lds ? lds.act_t[lds_row][cdna_act_lds_col32(lds_row, id16)] : act_gmem[gmem_word];
    } else {
        (void)lds; (void)use_coop_lds; (void)id16; (void)lds_row;
        return act_gmem[gmem_word];
    }
}

template <bool IS_PREFILL, bool USE_U128>
static __attribute__((always_inline)) i32x4 load_act_iu8_k64_cdna(
    __attribute__((address_space(3))) const CdnaMcSpecLds<IS_PREFILL, USE_U128>& lds,
    const u32* act_gmem,
    bool use_coop_lds,
    u32 id16,
    u32 group,
    u32 limb_idx
) {
    if constexpr (IS_PREFILL) {
        if (use_coop_lds && limb_idx < 2u) {
            u32 base = limb_idx * 16u + group * 4u;
            return (i32x4){
                (i32)lds.act_t[base + 0u][cdna_act_lds_col32(base + 0u, id16)],
                (i32)lds.act_t[base + 1u][cdna_act_lds_col32(base + 1u, id16)],
                (i32)lds.act_t[base + 2u][cdna_act_lds_col32(base + 2u, id16)],
                (i32)lds.act_t[base + 3u][cdna_act_lds_col32(base + 3u, id16)]
            };
        }
    } else {
        (void)lds; (void)use_coop_lds; (void)id16;
    }
    u32 gmem_off = (limb_idx == 0u) ? LSI4_CDNA_ACT_IU8_B2_OFF
                 : ((limb_idx == 1u) ? LSI4_CDNA_ACT_IU8_B1_OFF : LSI4_CDNA_ACT_IU8_B0_OFF);
    return ((const i32x4*)ptr_add_u32_masked(act_gmem, gmem_off))[group];
}

template <bool IS_PREFILL, bool USE_U128>
static __attribute__((always_inline)) u32 load_act_iu8_k16_w0_cdna(
    __attribute__((address_space(3))) const CdnaMcSpecLds<IS_PREFILL, USE_U128>& lds,
    const u32* act_gmem,
    bool use_coop_lds,
    u32 id16,
    u32 g,
    u32 group,
    u32 limb_idx
) {
    if constexpr (IS_PREFILL) {
        if (use_coop_lds && limb_idx < 2u) {
            u32 wo = limb_idx * 16u + g * 4u + group;
            return lds.act_t[wo][cdna_act_lds_col32(wo, id16)];
        }
    } else {
        (void)lds; (void)use_coop_lds; (void)id16;
    }
    u32 gmem_off = (limb_idx == 0u) ? LSI4_CDNA_ACT_IU8_B2_OFF
                 : ((limb_idx == 1u) ? LSI4_CDNA_ACT_IU8_B1_OFF : LSI4_CDNA_ACT_IU8_B0_OFF);
    return *ptr_add_u32_masked(act_gmem, gmem_off + g * 4u + group);
}

static __attribute__((always_inline)) void split_i32_divmod256_cdna(
    i32 x, i32& out_quo, u32& out_rem
) {
    u32 biased = (u32)(x + 16777216);
    out_quo = (i32)(biased >> 8u) - 65536;
    out_rem = biased & 0xFFu;
}

static __attribute__((always_inline)) i32 ieee_pow2_bits_to_exp2_int(u32 bits, bool& is_zero) {
    u32 mag = bits & 0x7FFFFFFFu;
    is_zero = (mag == 0u);
    u32 eraw = opaque_u32_v(mag >> 23u);
    u32 safe_m = (mag != 0u) ? mag : 1u;
    i32 sub_e = -118 - (i32)__builtin_clz(safe_m);
    return (eraw != 0u) ? ((i32)eraw - 127) : sub_e;
}

static __attribute__((always_inline)) StickyAccI64 horner_i64_rem8_to_sticky_cdna(
    i64 dot_a, u32 rem8, bool b0_any, i32 sx16_exp, i32 base_shift
) {
    if (!b0_any) {
        return sticky_acc_i64_from_i64(dot_a, sx16_exp + base_shift);
    }
    if (u64_abs_i64(dot_a) < (1ULL << 53u)) {
        return sticky_acc_i64_from_i64(shl_i64_safe(dot_a, 8u) + (i64)rem8, sx16_exp - 8 + base_shift);
    }
    return sticky_acc_i64_from_i64(dot_a | ((rem8 != 0u) ? 1LL : 0LL), sx16_exp + base_shift);
}

static __attribute__((always_inline)) StickySuperAccI128 horner_i64_rem8_to_u128_cdna(
    i64 dot_a, u32 rem8, bool b0_any, i32 sx16_exp, i32 base_shift
) {
    if (!b0_any) {
        return sticky_superacc_i128_from_i64(dot_a, sx16_exp + base_shift);
    }
    if (dot_a == 0LL && rem8 == 0u) {
        return sticky_superacc_i128_zero();
    }
    i32 e_out = sx16_exp - 8 + base_shift;
    if (dot_a >= 0LL) {
        u64 m = (u64)dot_a;
        return StickySuperAccI128{0u, 0u, m >> 56u, (m << 8u) | (u64)rem8, e_out};
    }
    u64 m = u64_abs_i64(dot_a);
    u64 hi = 0ULL, lo = 0ULL;
    sub_u128_pair(m >> 56u, m << 8u, 0ULL, (u64)rem8, hi, lo);
    return ((hi | lo) == 0ULL)
        ? sticky_superacc_i128_zero()
        : StickySuperAccI128{1u, 0u, hi, lo, e_out};
}

static __attribute__((always_inline)) StickyAccI64 scale_sticky_f32_bits_compact(
    StickyAccI64 v, u32 sc_bits
) {
    u32 mag_sc = sc_bits & 0x7FFFFFFFu;
    if (v.acc == 0LL || mag_sc == 0u || mag_sc >= 0x7F800000u) {
        return sticky_acc_i64_zero();
    }
    u32 sgn_sc = sc_bits >> 31u;
    u32 eraw = opaque_u32_v(mag_sc >> 23u);
    u32 frac = opaque_u32_v(mag_sc & 0x007FFFFFu);
    u32 lz = (eraw == 0u) ? ((u32)__builtin_clz(frac) - 8u) : 0u;
    u32 sig24 = (eraw == 0u) ? (frac << lz) : (0x00800000u | frac);
    i32 e_sc = (eraw == 0u) ? (-149 - (i32)lz) : ((i32)eraw - 150);
    u32 tz = (u32)__builtin_ctz(sig24);
    sig24 >>= tz;
    e_sc += (i32)tz;
    if (sig24 == 1u) {
        return StickyAccI64{(sgn_sc != 0u) ? -v.acc : v.acc, v.exp2 + e_sc};
    }
    u32 neg = ((v.acc < 0LL) ? 1u : 0u) ^ sgn_sc;
    u64 mag = u64_abs_i64(v.acc);
    u64 p_lo = (u64)(u32)mag * (u64)sig24;
    u64 p_hi = (mag >> 32u) * (u64)sig24 + (p_lo >> 32u);
    u32 lo32 = (u32)p_lo;
    u64 out_mag = 0ULL;
    i32 out_exp = v.exp2 + e_sc;
    if ((p_hi >> 29u) == 0ULL) {
        out_mag = (p_hi << 32u) | (u64)lo32;
    } else {
        u32 shr = 32u - (u32)__builtin_clz((u32)(p_hi >> 29u));
        out_mag = (p_hi << (32u - shr)) | (u64)(lo32 >> shr) | (((lo32 & ((1u << shr) - 1u)) != 0u) ? 1ULL : 0ULL);
        out_exp += (i32)shr;
    }
    return StickyAccI64{(neg != 0u) ? (i64)(0ULL - out_mag) : (i64)out_mag, out_exp};
}

static __attribute__((always_inline)) StickySuperAccI128 scale_u128_f32_bits_compact(
    StickySuperAccI128 s, u32 sc_bits
) {
    u32 mag_sc = sc_bits & 0x7FFFFFFFu;
    if ((s.hi | s.lo) == 0ULL || mag_sc == 0u || mag_sc >= 0x7F800000u) {
        return sticky_superacc_i128_zero();
    }
    u32 sgn_sc = sc_bits >> 31u;
    u32 eraw = opaque_u32_v(mag_sc >> 23u);
    u32 frac = opaque_u32_v(mag_sc & 0x007FFFFFu);
    u32 lz = (eraw == 0u) ? ((u32)__builtin_clz(frac) - 8u) : 0u;
    u32 sig24 = (eraw == 0u) ? (frac << lz) : (0x00800000u | frac);
    i32 e_sc = (eraw == 0u) ? (-149 - (i32)lz) : ((i32)eraw - 150);
    u32 tz = (u32)__builtin_ctz(sig24);
    sig24 >>= tz;
    e_sc += (i32)tz;
    if (sig24 == 1u) {
        return StickySuperAccI128{s.sign ^ sgn_sc, 0u, s.hi, s.lo, s.exp2 + e_sc};
    }
    if (s.hi >= (1ULL << 38u)) {
        s.lo = (s.lo >> 24u) | (s.hi << 40u) | (((s.lo & 0x00FFFFFFULL) != 0ULL) ? 1ULL : 0ULL);
        s.hi >>= 24u;
        s.exp2 += 24;
    }
    u64 p0_hi = 0ULL, out_lo = 0ULL;
    mul_u64_u32_to_u128(s.lo, sig24, p0_hi, out_lo);
    u64 out_hi = s.hi * (u64)sig24 + p0_hi;
    return StickySuperAccI128{s.sign ^ sgn_sc, 0u, out_hi, out_lo, s.exp2 + e_sc};
}

static __attribute__((always_inline)) u32 load_any_f32_bits_cdna(
    const u32* ptr, u32 idx, u32 dt_in
) {
    u32 dt = opaque_u32_v(dt_in);
    if (dt == LSI4_GPU_DTYPE_F32) {
        return ptr[idx];
    }
    if (dt == LSI4_GPU_DTYPE_BF16 || dt == LSI4_GPU_DTYPE_F16) {
        u32 h = opaque_u32_v((ptr[idx >> 1u] >> ((idx & 1u) << 4u)) & w64_vgpr_const(0xFFFFu));
        return (dt == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(h) : bf16_to_f32_bits_int(h);
    }
    u32 b = opaque_u32_v((ptr[idx >> 2u] >> ((idx & 3u) << 3u)) & w64_vgpr_const(0xFFu));
    if (dt == LSI4_GPU_DTYPE_E8M0) {
        return decode_e8m0_to_f32_bits_int(b);
    }
    if (dt == LSI4_GPU_DTYPE_F8_E5M2) {
        return decode_f8e5m2_to_f32_bits_int(b);
    }
    return decode_f8e4m3_to_f32_bits_int((dt == LSI4_GPU_DTYPE_UE4M3) ? (b & w64_vgpr_const(0x7Fu)) : b);
}

static __attribute__((always_inline)) i32 load_qzero_i32_cdna(
    const u32* qz_u32, u32 z_idx, u32 z_dt_in
) {
    u32 z_dt = opaque_u32_v(z_dt_in);
    if (z_dt == LSI4_GPU_DTYPE_I8 || z_dt == LSI4_GPU_DTYPE_U8) {
        u32 b = opaque_u32_v((qz_u32[z_idx >> 2u] >> ((z_idx & 3u) << 3u)) & w64_vgpr_const(0xFFu));
        return (z_dt == LSI4_GPU_DTYPE_I8) ? sign_extend_i8(b) : (i32)b;
    }
    u32 nib = opaque_u32_v((qz_u32[z_idx >> 3u] >> ((z_idx & 7u) << 2u)) & 0xFu);
    return (z_dt == LSI4_GPU_DTYPE_I4_PACKED) ? sign_extend_i4(nib) : (i32)nib;
}

// Accumulate one K=64 limb (va_k64) across (vb2, vb1, optional vb0) into (dot_a, rem4) via Horner.
static __attribute__((always_inline)) void accum_horner_limb_k64_cdna(
    i64x4& dot_a,
    u32& rem4,
    u32 sign_w,
    i32x4 va,
    i32x4 vb2,
    i32x4 vb1,
    i32x4 vb0,
    bool skip_b1,
    bool b0_any
) {
    i32x4 ch = cdna_mfma_iu8_k64(sign_w, va, 1u, vb2);
    i32x4 cm = skip_b1 ? (i32x4){0, 0, 0, 0} : cdna_mfma_iu8_k64(sign_w, va, 0u, vb1);
    #pragma unroll
    for (u32 r = 0u; r < 4u; ++r) {
        dot_a[r] += (i64)combine_radix256_i8_dot(ch[r], cm[r]);
    }
    if (b0_any) {
        i32x4 cl = cdna_mfma_iu8_k64(sign_w, va, 0u, vb0);
        #pragma clang loop unroll(disable)
        for (u32 r = 0u; r < 4u; ++r) {
            i32 l_quo = 0; u32 l_rem = 0u;
            split_i32_divmod256_cdna(cl[r], l_quo, l_rem);
            dot_a[r] += (i64)l_quo;
            rem4 |= (l_rem << (r * 8u));
        }
    }
}

// Accumulate one K=16 sub-block limb (va0) across (vb2_0, vb1_0, optional vb0_0) into (dot_a, rem4).
static __attribute__((always_inline)) void accum_horner_limb_k16_cdna(
    i64x4& dot_a,
    u32& rem4,
    u32 sign_w,
    u32 va0,
    u32 vb2_0,
    u32 vb1_0,
    u32 vb0_0,
    bool skip_b1,
    bool b0_any
) {
    i32x4 ch = cdna_mfma_iu8_k16_w0(sign_w, va0, 1u, vb2_0);
    i32x4 cm = skip_b1 ? (i32x4){0, 0, 0, 0} : cdna_mfma_iu8_k16_w0(sign_w, va0, 0u, vb1_0);
    #pragma unroll
    for (u32 r = 0u; r < 4u; ++r) {
        dot_a[r] += (i64)combine_radix256_i8_dot(ch[r], cm[r]);
    }
    if (b0_any) {
        i32x4 cl = cdna_mfma_iu8_k16_w0(sign_w, va0, 0u, vb0_0);
        #pragma clang loop unroll(disable)
        for (u32 r = 0u; r < 4u; ++r) {
            i32 l_quo = 0; u32 l_rem = 0u;
            split_i32_divmod256_cdna(cl[r], l_quo, l_rem);
            dot_a[r] += (i64)l_quo;
            rem4 |= (l_rem << (r * 8u));
        }
    }
}

// Accumulate one K=64 2-of-4 sparse limb (va_sp, vidx16) across (vb2, vb1, optional vb0) into dot_a.
static __attribute__((always_inline)) void accum_smfmac_k64_i64_cdna(
    i64x4& dst_dot,
    u32 sign_w,
    i32x2 va_sp,
    i32 vidx16,
    i32x4 vb2,
    i32x4 vb1,
    i32x4 vb0,
    bool skip_b1,
    bool use_24b,
    u32 p_shl
) {
    if (__builtin_amdgcn_ballot_w64((va_sp[0] | va_sp[1]) != 0) == 0ULL) {
        return;
    }
    i32x4 ch = cdna_smfmac_iu8_k64(sign_w, va_sp, 1u, vb2, vidx16);
    i32x4 cm = skip_b1 ? (i32x4){0, 0, 0, 0} : cdna_smfmac_iu8_k64(sign_w, va_sp, 0u, vb1, vidx16);
    i32x4 cl = use_24b ? cdna_smfmac_iu8_k64(sign_w, va_sp, 0u, vb0, vidx16) : (i32x4){0, 0, 0, 0};
    #pragma unroll
    for (u32 r = 0u; r < 4u; ++r) {
        i64 d = (i64)combine_radix256_i8_dot(ch[r], cm[r]);
        if (use_24b) {
            d = shl_i64_safe(d, 8u) + (i64)cl[r];
        }
        dst_dot[r] += shl_i64_safe(d, p_shl);
    }
}

static constexpr u32 CDNA_MFLAG_TOK_VALID   = (1u << 0u);
static constexpr u32 CDNA_MFLAG_SX_ZERO     = (1u << 1u);
static constexpr u32 CDNA_MFLAG_B0_ANY      = (1u << 2u);
static constexpr u32 CDNA_MFLAG_SUB64_COMP  = (1u << 3u);
static constexpr u32 CDNA_MFLAG_U4_SHIFT8   = (1u << 4u);

// Template-specialized Wave64 K-step merge into coalesced LDS accumulators:
//   row mapping: r16 = group * 4 + r (r in 0..3), rm = tile_m * 16 + r16.
template <bool IS_PREFILL, bool USE_U128, bool HAS_TILE_SCALE, bool HAS_SUB64_COMP>
static __attribute__((always_inline)) void merge_step_lds_acc_cdna(
    __attribute__((address_space(3))) CdnaMcSpecLds<IS_PREFILL, USE_U128>& lds,
    const u32* mc_plan_u32,
    u32 tid,
    u32 r_beg,
    i64x4 dot_a,
    u32 rem4,
    u32 mflags,
    i32 sx16_exp,
    i32 base_shift,
    const u32* sc_base_u32,
    u32 scale_fmt,
    u32 subfmt_id,
    u32 native_dtype,
    u32 sc_slot,
    u32 kg16,
    i32 sum_q_g,
    i32 unit_q_exp,
    u32 tile_m,
    u32 group,
    u32 M,
    u32 K
) {
    mflags = opaque_u32_v(mflags);
    u32 do_sub64_init = HAS_SUB64_COMP ? ((mflags & CDNA_MFLAG_SUB64_COMP) != 0u ? 1u : 0u) : 0u;
    u32 comp_sc_cols = 1u;
    u32 s_mode_v = 0u, s_dt_v = 0u, z_dt_v = 0u, bn_v = 16u, g_col = 0u, qz_w8 = 0u;
    u32 c_fl_v = 0u; // bit 0: gptq_p1, bit 1: use_qz_w8
    u32 s_safe_kg = (kg16 < K) ? kg16 : 0u;
    u32 num_blks16 = (K + 15u) >> 4u;
    u32 s_kg_div_gs = 0u;
    u32 half8 = group >> 1u;

    if constexpr (HAS_SUB64_COMP) {
        if (do_sub64_init != 0u) {
            const u32* comp_gi_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_u32, 6u));
            u32 comp_cfg0 = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
            u32 comp_gs_pk = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_GROUP_SIZE_PACKED]);
            comp_sc_cols = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_SCALE_COLS]);
            u32 g_idx_per_g16 = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]) & LSI4_MC_STATIC_GIDX_PER_G16;
            s_mode_v = opaque_u32_v((comp_cfg0 >> 16u) & 0xFFu);
            s_dt_v = opaque_u32_v(comp_cfg0 & 0xFFu);
            z_dt_v = opaque_u32_v((comp_cfg0 >> 8u) & 0xFFu);
            u32 gptq_p1_u = (comp_cfg0 >> 24u) & 1u;
            u32 gs = opaque_u32_v(comp_gs_pk & 0xFFFFu);
            if (gs == 0u) gs = 16u;
            bn_v = opaque_u32_v(comp_gs_pk >> 16u);
            if (bn_v == 0u) bn_v = gs;
            s_kg_div_gs = div_u32_cdna_int(s_safe_kg, gs);
            g_col = (comp_gi_u32 != nullptr)
                ? ((g_idx_per_g16 != 0u) ? comp_gi_u32[s_safe_kg >> 4u] : comp_gi_u32[s_safe_kg])
                : s_kg_div_gs;
            const u32* qz_init = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_u32, 4u));
            u32 uqz = (qz_init != nullptr && z_dt_v != 0u
                && (s_mode_v == LSI4_GPU_COMP_SCALE_GROUP_KMAJ || gptq_p1_u != 0u)
                && ((tile_m * 16u + half8 * 8u) < M)) ? 2u : 0u;
            c_fl_v = opaque_u32_v(gptq_p1_u | uqz);
            if (uqz != 0u) {
                qz_w8 = qz_init[g_col * ((M + 7u) >> 3u) + (tile_m * 2u + half8)];
            }
        }
    } else {
        (void)mc_plan_u32;
    }

    constexpr u32 R_CNT = USE_U128 ? 2u : 4u;
    #pragma clang loop unroll(disable)
    for (u32 r_loc = 0u; r_loc < R_CNT; ++r_loc) {
        u32 r = r_beg + r_loc;
        u32 r16 = group * 4u + r;
        u32 rm = tile_m * 16u + r16;
        u32 mf_r = sink_u32_v(mflags);
        u32 sfmt_r = sink_u32_v(scale_fmt);
        if constexpr (HAS_SUB64_COMP) {
            if (((mf_r & CDNA_MFLAG_SUB64_COMP) != 0u) && (rm >= M || kg16 >= K)) {
                continue;
            }
        }
        u32 rem_r = opaque_u32_v((rem4 >> (r * 8u)) & 0xFFu);
        bool valid_nz = ((mf_r & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_SX_ZERO)) == CDNA_MFLAG_TOK_VALID);
        bool b0_any = (mf_r & CDNA_MFLAG_B0_ANY) != 0u;

        if constexpr (USE_U128) {
            (void)subfmt_id; (void)native_dtype;
            StickySuperAccI128 dg = (!valid_nz)
                ? sticky_superacc_i128_zero()
                : horner_i64_rem8_to_u128_cdna(dot_a[r], rem_r, b0_any, sx16_exp, base_shift);
            if constexpr (HAS_TILE_SCALE) {
                if ((dg.hi | dg.lo) != 0ULL && sfmt_r != LSI4_GPU_TILE_SCALE_NONE) {
                    dg = scale_u128_f32_bits_compact(dg, load_tile_scale_bits_at(sc_base_u32, sfmt_r, r16, sc_slot));
                }
            }
            if ((dg.hi | dg.lo) != 0ULL) {
                u32 cur_s = 0u; i32 cur_e = 0;
                unpack_u128_se_pair(lds.acc_se[r_loc][tid], cur_s, cur_e);
                StickySuperAccI128 cur{cur_s, 0u, lds.acc_hi[r_loc][tid], lds.acc_lo[r_loc][tid], cur_e};
                StickySuperAccI128 m = sticky_superacc_i128_merge(cur, dg);
                lds.acc_hi[r_loc][tid] = m.hi;
                lds.acc_lo[r_loc][tid] = m.lo;
                lds.acc_se[r_loc][tid] = pack_u128_se(m.sign, m.exp2);
            }
        } else {
            StickyAccI64 dg = (!valid_nz)
                ? sticky_acc_i64_zero()
                : horner_i64_rem8_to_sticky_cdna(dot_a[r], rem_r, b0_any, sx16_exp, base_shift);
            if constexpr (HAS_TILE_SCALE) {
                if (dg.acc != 0LL && sfmt_r != LSI4_GPU_TILE_SCALE_NONE) {
                    if (sfmt_r == LSI4_GPU_TILE_SCALE_EXP8_16) {
                        u32 e_top = opaque_u32_v((sc_base_u32[r16 >> 2u] >> ((r16 & 3u) << 3u)) & 0xFFu);
                        if (e_top == 0u) {
                            dg = sticky_acc_i64_zero();
                        } else {
                            u32 sub_r = sink_u32_v(subfmt_id);
                            u32 nd_r = sink_u32_v(native_dtype);
                            i32 exp_bias = (sub_r == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4) ? 148
                                         : ((sub_r == LSI4_GPU_TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4
                                             && nd_r == LSI4_GPU_DTYPE_F16) ? 29 : 141);
                            dg.exp2 += (i32)e_top - exp_bias;
                        }
                    } else if constexpr (!HAS_SUB64_COMP) {
                        dg = scale_sticky_f32_bits_compact(dg, load_tile_scale_bits_at(sc_base_u32, sfmt_r, r16, sc_slot));
                    }
                }
            }

            if constexpr (HAS_SUB64_COMP) {
                u32 r_in_8 = (group & 1u) * 4u + r;
                #pragma clang loop unroll(disable)
                for (u32 sub_op = 0u; sub_op < 2u; ++sub_op) {
                    u32 mf_op = sink_u32_v(mflags);
                    u32 sm_op = sink_u32_v(s_mode_v);
                    u32 sc_b = 0x3F800000u;
                    StickyAccI64 lhs_m = sticky_acc_i64_zero();
                    u32 do_merge_u = 0u;
                    if (sub_op == 0u) {
                        if constexpr (HAS_TILE_SCALE) {
                            u32 sf_op = sink_u32_v(scale_fmt);
                            if (dg.acc != 0LL && sf_op != LSI4_GPU_TILE_SCALE_NONE && sf_op != LSI4_GPU_TILE_SCALE_EXP8_16) {
                                sc_b = load_tile_scale_bits_at(sc_base_u32, sf_op, r16, sc_slot);
                            }
                        }
                        if ((mf_op & CDNA_MFLAG_SUB64_COMP) != 0u) {
                            const u32* comp_qz_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_u32, 4u));
                            u32 nd_op = sink_u32_v(native_dtype);
                            u32 zdt_op = sink_u32_v(z_dt_v);
                            u32 cfl_op = sink_u32_v(c_fl_v);
                            bool u4_sh8 = (mf_op & CDNA_MFLAG_U4_SHIFT8) != 0u;
                            if (nd_op != LSI4_GPU_DTYPE_NVFP4 && (((cfl_op & 2u) != 0u) || (comp_qz_u32 != nullptr && zdt_op != 0u) || u4_sh8)) {
                                i32 izp = 0;
                                if ((cfl_op & 2u) != 0u) {
                                    izp = (i32)opaque_u32_v((qz_w8 >> (r_in_8 * 4u)) & 0xFu) + (i32)(cfl_op & 1u);
                                } else if (comp_qz_u32 != nullptr && zdt_op != 0u) {
                                    u32 z_idx = (sm_op == LSI4_GPU_COMP_SCALE_PER_ROW || (sm_op == LSI4_GPU_COMP_SCALE_NONE && comp_sc_cols <= 1u))
                                              ? rm : (rm * comp_sc_cols + g_col);
                                    izp = load_qzero_i32_cdna(comp_qz_u32, z_idx, zdt_op);
                                }
                                if (u4_sh8) izp -= 8;
                                lhs_m = sticky_acc_i64_from_i64(-(i64)izp * (i64)sum_q_g, unit_q_exp);
                                do_merge_u = (lhs_m.acc != 0LL) ? 1u : 0u;
                            }
                        }
                    } else {
                        const u32* comp_sc_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_u32, 2u));
                        if (((mf_op & CDNA_MFLAG_SUB64_COMP) != 0u) && comp_sc_u32 != nullptr && sm_op != LSI4_GPU_COMP_SCALE_NONE && dg.acc != 0LL) {
                            u32 rm_div_bn = div_u32_cdna_int(rm, sink_u32_v(bn_v));
                            u32 s_idx = (sm_op == LSI4_GPU_COMP_SCALE_PER_ROW) ? rm
                                      : ((sm_op == LSI4_GPU_COMP_SCALE_PER_BLK16 || sm_op == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT4 || sm_op == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT5) ? (rm * num_blks16 + (s_safe_kg >> 4u))
                                      : ((sm_op == LSI4_GPU_COMP_SCALE_BLOCK2D_INV) ? (rm_div_bn * comp_sc_cols + s_kg_div_gs)
                                      : ((sm_op == LSI4_GPU_COMP_SCALE_GROUP_ROWMAJ) ? (rm * comp_sc_cols + g_col)
                                      : ((sm_op == LSI4_GPU_COMP_SCALE_GROUP_KMAJ) ? (g_col * M + rm) : 0u))));
                            sc_b = load_any_f32_bits_cdna(comp_sc_u32, s_idx, sink_u32_v(s_dt_v));
                        }
                        if (dg.acc != 0LL || sc_b == 0u) {
                            lhs_m = StickyAccI64{lds.acc_sig[r_loc][tid], unpack_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u)};
                            do_merge_u = 1u;
                        }
                    }
                    if (sc_b != 0x3F800000u && dg.acc != 0LL) {
                        dg = scale_sticky_f32_bits_compact(dg, sc_b);
                    }
                    if (do_merge_u != 0u && (sub_op == 0u || dg.acc != 0LL)) {
                        dg = sticky_acc_i64_merge(lhs_m, dg);
                        if (sub_op == 1u) {
                            lds.acc_sig[r_loc][tid] = dg.acc;
                            lds.acc_exp_pk[r_loc >> 1u][tid] = write_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u, dg.exp2);
                        }
                    }
                }
            } else {
                if (dg.acc != 0LL) {
                    StickyAccI64 cur{lds.acc_sig[r_loc][tid], unpack_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u)};
                    StickyAccI64 m = sticky_acc_i64_merge(cur, dg);
                    lds.acc_sig[r_loc][tid] = m.acc;
                    lds.acc_exp_pk[r_loc >> 1u][tid] = write_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u, m.exp2);
                }
            }
        }
    }
}

// Compact single-site pure-integer Wave64 epilogue (<1.4 KB .text, 0 SGPR/VGPR spills, 0 True16):
//   - Split-K / part active: writes StickySplitKPartI64 (non-FP32) or StickySplitKPartU128 (FP32).
//   - Split-K == 1: uniform scalar 56-bit integer post-scale + NaN/Inf/-0.0-safe RNE + strided out.
template <bool IS_PREFILL, bool USE_U128, bool HAS_PER_ROW_SC>
static __attribute__((always_inline)) void finish_mc_spec_epilogue_cdna(
    __attribute__((address_space(3))) const CdnaMcSpecLds<IS_PREFILL, USE_U128>& lds,
    const u32* mc_plan_u32,
    u32 tid,
    u32 wave_id,
    u32 r_beg,
    u32 M,
    u32 N,
    u32 tile_m,
    u32 group,
    u32 tok_n
) {
    u32 sig_ep = opaque_u32_v(lds.wg_args[wave_id][0]);
    u32 pef_ep = opaque_u32_v(lds.wg_args[wave_id][1]);
    u32 dt_ep  = opaque_u32_v(lds.wg_args[wave_id][2]);
    u32 fl_ep  = opaque_u32_v(lds.wg_args[wave_id][3]);
    u32 rstr_v = opaque_u32_v(lds.wg_args[wave_id][4]);
    u32 per_row_comp_u32 = opaque_u32_v(lds.wg_args[wave_id][5]);
    const u32* ep_bias_u32 = pin_ptr_to_vgpr((const void*)(((u64)lds.wg_args[wave_id][7] << 32u) | (u64)lds.wg_args[wave_id][6]));
    u32* ep_out_u32 = (u32*)pin_ptr_to_vgpr((const void*)(((u64)lds.wg_args[wave_id][9] << 32u) | (u64)lds.wg_args[wave_id][8]));

    u32 raw_out_dt = opaque_u32_v((dt_ep >> 8u) & 0xFFu);
    u32 bias_dtype = opaque_u32_v((dt_ep >> 16u) & 0xFFu);
    u32 out_odd    = opaque_u32_v((dt_ep >> 24u) & 1u);
    u32 ep_kz      = opaque_u32_v(__builtin_amdgcn_workgroup_id_z());

    u32 write_rm_u = (fl_ep & LSI4_MC_CALL_WRITE_ROWMAJOR_TYPED) != 0u ? 1u : 0u;
    u32 out_dtype  = opaque_u32_v((write_rm_u != 0u) ? raw_out_dt : LSI4_GPU_DTYPE_F32);
    u32 ep_m = opaque_u32_v(
        ((((fl_ep >> LSI4_MC_CALL_SPLITK_SHIFT) > 1u) || ((fl_ep & LSI4_MC_CALL_WRITE_SPLITK_PART) != 0u)) ? 1u : 0u)
        | (((fl_ep & LSI4_MC_CALL_ACCUMULATE) != 0u) ? 2u : 0u)
        | (write_rm_u << 2u)
        | ((USE_U128 || ((fl_ep & LSI4_MC_CALL_SPLITK_U128) != 0u)) ? 8u : 0u)
        | ((out_dtype == LSI4_GPU_DTYPE_F32) ? 16u : 0u)
        | ((out_dtype == LSI4_GPU_DTYPE_F16) ? 32u : 0u));

    u32 eff_stride = (rstr_v >= out_odd + M) ? rstr_v : (out_odd + M);
    u32 row_base = tile_m * 16u + group * 4u;
    u32 out_row_base = tok_n * eff_stride + out_odd + row_base;

    const u32* row_sc_u32 = nullptr;
    u32 row_sc_dt = 0u;
    if constexpr (HAS_PER_ROW_SC) {
        if (per_row_comp_u32 != 0u) {
            row_sc_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_u32, 2u));
            row_sc_dt = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG] & 0xFFu);
        }
    } else {
        (void)mc_plan_u32; (void)per_row_comp_u32;
    }
    u32 prev_lo16 = 0u;

    constexpr u32 R_CNT = USE_U128 ? 2u : 4u;
    #pragma clang loop unroll(disable)
    for (u32 r_loc = 0u; r_loc < R_CNT; ++r_loc) {
        u32 r = r_beg + r_loc;
        u32 rm = row_base + r;
        if (rm >= M) continue;

        StickyAccI64 v = sticky_acc_i64_zero();
        StickySuperAccI128 v128 = sticky_superacc_i128_zero();
        if constexpr (USE_U128) {
            u32 cs = 0u; i32 ce = 0;
            unpack_u128_se_pair(lds.acc_se[r_loc][tid], cs, ce);
            v128 = StickySuperAccI128{cs, 0u, lds.acc_hi[r_loc][tid], lds.acc_lo[r_loc][tid], ce};
        } else {
            v = StickyAccI64{lds.acc_sig[r_loc][tid], unpack_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u)};
        }

        if ((ep_m & 1u) != 0u) {
            u32 part_idx = (ep_kz * N + tok_n) * M + rm;
            if constexpr (USE_U128) {
                ((StickySplitKPartU128*)ep_out_u32)[part_idx] = StickySplitKPartU128{v128.hi, v128.lo, v128.exp2, v128.sign & 1u, 0u, 0u};
            } else {
                u32 w_off = part_idx * (((ep_m & 8u) != 0u) ? 8u : 4u);
                *((StickySplitKPartI64*)(ep_out_u32 + w_off)) = StickySplitKPartI64{v.acc, v.exp2, 0u};
            }
            continue;
        }

        u32 nonfin_bits = 0u;
        u32 zero_neg = 0u;
        u32 rsc_bits = 0x3F800000u;

        #pragma clang loop unroll(disable)
        for (u32 step = 0u; step < 4u; ++step) {
            if constexpr (!HAS_PER_ROW_SC) {
                if (step == 0u) continue;
            }
            if (step == 1u) {
                u64 comb_sig56 = 0ULL; i32 comb_exp = 0;
                u32 neg_sc = 0u, zero_sc = 0u, nf_sc = 0u;
                combine_post_sig32_and_row_sc_int(
                    sig_ep, pef_ep, HAS_PER_ROW_SC && (row_sc_u32 != nullptr), rsc_bits,
                    comb_sig56, comb_exp, neg_sc, zero_sc, nf_sc);
                u32 s_zero = USE_U128 ? (((v128.hi | v128.lo) == 0ULL) ? 1u : 0u) : ((v.acc == 0LL) ? 1u : 0u);
                u32 s_neg  = USE_U128 ? (v128.sign & 1u) : ((v.acc < 0LL) ? 1u : 0u);
                if (nf_sc != 0u) {
                    u32 lhs = (s_zero != 0u) ? (s_neg << 31u) : ((s_neg << 31u) | 0x3F800000u);
                    nonfin_bits = ieee_nonfin_mul_bits_int(lhs, nf_sc);
                    if constexpr (USE_U128) v128 = sticky_superacc_i128_zero();
                    else v = sticky_acc_i64_zero();
                } else if (zero_sc != 0u || s_zero != 0u) {
                    if constexpr (USE_U128) v128 = sticky_superacc_i128_zero();
                    else v = sticky_acc_i64_zero();
                    zero_neg = (s_neg ^ neg_sc) & 1u;
                } else {
                    if constexpr (USE_U128) v128 = apply_int_post_scale_sig56_u128(v128, comb_sig56, comb_exp, neg_sc);
                    else v = apply_int_post_scale_sig56_sticky_i64(v, comb_sig56, comb_exp, neg_sc);
                }
                continue;
            }

            bool en = (step == 0u) ? (HAS_PER_ROW_SC && row_sc_u32 != nullptr)
                    : ((step == 2u) ? (((ep_m & 4u) != 0u) && ep_bias_u32 != nullptr && bias_dtype != 0u) : ((ep_m & 2u) != 0u));
            if (!en) continue;
            const u32* ld_ptr = (step == 0u) ? row_sc_u32 : ((step == 2u) ? ep_bias_u32 : ep_out_u32);
            u32 ld_dt  = (step == 0u) ? row_sc_dt  : ((step == 2u) ? bias_dtype  : out_dtype);
            u32 ld_idx = (step == 3u) ? (out_row_base + r) : rm;
            u32 fbits = 0u;
            if constexpr (USE_U128 || !HAS_PER_ROW_SC) {
                if (ld_dt == LSI4_GPU_DTYPE_F32) fbits = ld_ptr[ld_idx];
                else {
                    u32 h = opaque_u32_v((ld_ptr[ld_idx >> 1u] >> ((ld_idx & 1u) << 4u)) & 0xFFFFu);
                    fbits = (ld_dt == LSI4_GPU_DTYPE_F16) ? f16_to_f32_bits_int(h) : bf16_to_f32_bits_int(h);
                }
            } else {
                fbits = load_any_f32_bits_cdna(ld_ptr, ld_idx, ld_dt);
            }
            if (step == 0u) {
                rsc_bits = fbits;
                continue;
            }
            u32 fmag = fbits & 0x7FFFFFFFu;
            bool cur_z = USE_U128 ? ((v128.hi | v128.lo) == 0ULL) : (v.acc == 0LL);
            bool cur_n = USE_U128 ? (v128.sign != 0u) : (v.acc < 0LL);
            if (nonfin_bits != 0u || fmag >= 0x7F800000u) {
                u32 lhs = (nonfin_bits != 0u) ? nonfin_bits : (cur_z ? (zero_neg << 31u) : (cur_n ? 0xBF800000u : 0x3F800000u));
                nonfin_bits = ieee_nonfin_add_bits_int(lhs, fbits);
            } else if (fmag == 0u) {
                if (cur_z) zero_neg &= (fbits >> 31u);
            } else {
                StickyAccI64 term = unpack_ieee_f32_bits_to_sticky_i64(fbits);
                if constexpr (USE_U128) {
                    v128 = sticky_superacc_i128_merge(v128, sticky_superacc_i128_from_i64(term.acc, term.exp2));
                    if ((v128.hi | v128.lo) == 0ULL) zero_neg = 0u;
                } else {
                    v = sticky_acc_i64_merge(v, term);
                    if (v.acc == 0LL) zero_neg = 0u;
                }
            }
        }

        if constexpr (USE_U128) {
            v = sticky_superacc_i128_to_sticky_i64(v128);
        }

        bool is_f32_out = (ep_m & 16u) != 0u;
        bool is_f16_out = (ep_m & 32u) != 0u;
        u32 sign_pos = is_f32_out ? 0x80000000u : 0x8000u;
        u32 sb = (v.acc == 0LL) ? ((zero_neg != 0u) ? sign_pos : 0u) : ((v.acc < 0LL) ? sign_pos : 0u);
        u32 enc_fin = (v.acc == 0LL)
            ? sb
            : rne_u64_exp2_to_ieee_bits(
                sb, u64_abs_i64(v.acc), v.exp2,
                is_f16_out ? 5u : 8u,
                is_f32_out ? 23u : (is_f16_out ? 10u : 7u),
                is_f16_out ? 15 : 127,
                is_f16_out ? 30 : 254);
        bool is_nan = (nonfin_bits & 0x7FFFFFFFu) > 0x7F800000u;
        u32 enc_nf = is_f32_out ? nonfin_bits
            : (is_f16_out ? (((nonfin_bits >> 16u) & 0x8000u) | (is_nan ? 0x7E00u : 0x7C00u))
                          : (((nonfin_bits >> 16u) & 0xFFFFu) | (is_nan ? 64u : 0u)));
        u32 enc = (nonfin_bits != 0u) ? enc_nf : enc_fin;

        u32 dst_idx = out_row_base + r;
        if (is_f32_out) {
            ep_out_u32[dst_idx] = enc;
        } else if (((ep_m & 2u) == 0u) && ((out_row_base & 1u) == 0u) && ((rm | 1u) < M)) {
            if ((r & 1u) == 0u) prev_lo16 = enc;
            else ep_out_u32[(dst_idx - 1u) >> 1u] = pack_u16_pair_perm_07060302(prev_lo16, enc);
        } else {
            atomic_write_u16_slot_v3(ep_out_u32, dst_idx, enc);
        }
    }
}

// ============================================================================
// Template Body 1: Raw Passthrough (INT8, UINT8, INT4, UINT4, NVFP4, FP8)
// ============================================================================

template <bool IS_PREFILL>
static __attribute__((always_inline)) void run_raw_mc_gemm_cdna(
    __attribute__((address_space(3))) CdnaMcSpecLds<IS_PREFILL, false>& lds,
    const u32* planes_u32,
    const u32* mc_plan_u32,
    const u32* act_nat_tiles_u32,
    const u32* bias_u32,
    u32* out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride
) {
    planes_u32 = pin_ptr_to_vgpr(planes_u32);
    mc_plan_u32 = pin_ptr_to_vgpr(mc_plan_u32);
    act_nat_tiles_u32 = pin_ptr_to_vgpr(act_nat_tiles_u32);
    u32 raw_sk_s = call_flags >> LSI4_MC_CALL_SPLITK_SHIFT;
    u32 split_k_s = (raw_sk_s > 1u) ? raw_sk_s : 1u;
    u32 num_b64_s = (K + 63u) >> 6u;
    u32 chunk_b64_s = (split_k_s > 1u) ? (u32)__builtin_amdgcn_readfirstlane(div_u32_cdna_int(opaque_u32_v(num_b64_s + split_k_s - 1u), opaque_u32_v(split_k_s))) : num_b64_s;
    u32 blk_start = __builtin_amdgcn_workgroup_id_z() * chunk_b64_s;
    u32 blk_end = blk_start + chunk_b64_s;
    if (blk_end > num_b64_s) blk_end = num_b64_s;
    u32 num_b64 = opaque_u32_v(num_b64_s);

    M = opaque_u32_v(M);
    N = opaque_u32_v(N);
    K = opaque_u32_v(K);

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    constexpr u32 WAVES = IS_PREFILL ? 4u : 1u;
    u32 tile_n = opaque_u32_v(__builtin_amdgcn_workgroup_id_x());
    u32 wave_id = IS_PREFILL ? (tid >> 6u) : 0u;
    u32 lane = tid & 63u;
    u32 tile_m = opaque_u32_v(__builtin_amdgcn_workgroup_id_y()) * WAVES + wave_id;
    if constexpr (!IS_PREFILL) {
        if (tile_m * 16u >= M) return;
    }

    u32 static_flags = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    u32 native_dtype = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_NATIVE_DTYPE]);
    u32 comp_cfg0_init = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
    u32 has_comp_u = ((static_flags & w64_vgpr_const(LSI4_MC_STATIC_HAS_COMPANION)) != 0u) ? 1u : 0u;
    u32 per_row_u = (has_comp_u != 0u
        && (opaque_u32_v((comp_cfg0_init >> 16u) & w64_vgpr_const(0xFFu)) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (opaque_u32_v((comp_cfg0_init >> 8u) & w64_vgpr_const(0xFFu)) == 0u)) ? 1u : 0u;
    u32 sub64_u = (has_comp_u != 0u && per_row_u == 0u) ? 1u : 0u;
    // Pack static flags into 1 VGPR: bit0=per_row_comp_only, bit1=sub64_comp, bit2=gptq_k_major, bit3=u4_unsigned
    u32 u4_uns_u = (native_dtype == LSI4_GPU_DTYPE_U4_PACKED && sub64_u == 0u) ? 8u : 0u;
    u32 rflags = opaque_u32_v(per_row_u | (sub64_u << 1u) | (((static_flags & w64_vgpr_const(LSI4_MC_STATIC_GPTQ_K_MAJOR)) != 0u) ? 4u : 0u) | u4_uns_u);
    u32 n_iu8_limbs_s = (u32)__builtin_amdgcn_readfirstlane((native_dtype == LSI4_GPU_DTYPE_F8_E4M3) ? 3u : 1u);

    stash_cdna_epilogue_args_lds<IS_PREFILL, false>(
        lds, wave_id, lane, bias_u32, out_u32, ps_sig32, ps_exp_flags, dtypes_packed, call_flags, out_row_stride, per_row_u);
    zero_cdna_mc_spec_lds_acc<IS_PREFILL, false>(lds, tid);

    #pragma clang loop unroll(disable)
    for (u32 blk64 = blk_start; blk64 < blk_end; ++blk64) {
        if constexpr (IS_PREFILL) {
            stage_cdna_prefill_act_t<false>(lds, act_nat_tiles_u32, tile_n, N, num_b64, blk64, wave_id, lane);
        }

        if (tile_m * 16u < M) {
            u32 id16 = lane & 15u;
            u32 group = lane >> 4u;
            u32 tok_n = tile_n * 16u + id16;
            u32 tv_u = (tok_n < N) ? CDNA_MFLAG_TOK_VALID : 0u;
            const u32* act_gmem = ptr_add_u32_masked(act_nat_tiles_u32, (((tv_u != 0u) ? tok_n : 0u) * num_b64 + blk64) * CDNA_ACT_TILE_U32_STRIDE);
            u32 mx_bits = (tv_u != 0u) ? load_act_meta_word_cdna<IS_PREFILL, false>(lds, act_gmem, IS_PREFILL, id16, 34u, LSI4_CDNA_ACT_MAX_ABS_BITS_WORD) : 0u;

            if (__builtin_amdgcn_ballot_w64(mx_bits != 0u) != 0ULL) {
                u32 act_flags = (tv_u != 0u) ? load_act_meta_word_cdna<IS_PREFILL, false>(lds, act_gmem, IS_PREFILL, id16, 35u, LSI4_CDNA_ACT_FLAGS_WORD) : 0u;
                u32 sk_b1_u = (__builtin_amdgcn_ballot_w64((tv_u != 0u) && ((act_flags & 8u) == 0u)) == 0ULL) ? 1u : 0u;
                u32 r_ld = opaque_u32_v(tile_m * 16u + id16);
                i32 base_shift = (native_dtype == LSI4_GPU_DTYPE_NVFP4) ? -1
                               : ((native_dtype == LSI4_GPU_DTYPE_F8_E4M3) ? -9 : 0);

                #pragma clang loop unroll(disable)
                for (u32 g = 0u; g < 4u; ++g) {
                    i64x4 dot_a = {0LL, 0LL, 0LL, 0LL};
                    u32 rem4 = 0u;
                    u32 b0_u = (__builtin_amdgcn_ballot_w64((act_flags & (1u << (8u + g))) != 0u) != 0ULL) ? CDNA_MFLAG_B0_ANY : 0u;
                    // gfl: bit0=tok_valid, bit2=b0_any, bit3=sub64_comp, bit5=skip_b1, bit6=any_g
                    u32 gfl = opaque_u32_v(tv_u | b0_u | (((rflags & 2u) != 0u) ? (CDNA_MFLAG_SUB64_COMP | 64u) : 0u) | (sk_b1_u << 5u));
                    u32 kg16 = blk64 * 64u + g * 16u;
                    u32 kg4 = kg16 + group * 4u;

                    #pragma clang loop unroll(disable)
                    for (u32 limb = 0u; limb < n_iu8_limbs_s; ++limb) {
                        #pragma unroll
                        for (u32 r = 0u; r < 4u; ++r) {
                            u32 prev_rem = opaque_u32_v((rem4 >> (r * 8u)) & 0xFFu);
                            dot_a[r] = shl_i64_safe(dot_a[r], 8u) + (i64)prev_rem;
                        }
                        rem4 = 0u;
                        u32 nd_l = sink_u32_v(native_dtype);
                        u32 rf_l = sink_u32_v(rflags);
                        u32 sign_w = (nd_l == LSI4_GPU_DTYPE_U8) ? 0u : ((limb == 0u || ((rf_l & 8u) != 0u)) ? 1u : 0u);
                        u32 va0 = 0u;
                        if (r_ld < M && kg4 < K) {
                            if (nd_l == LSI4_GPU_DTYPE_NVFP4) {
                                u32 pk8 = *ptr_add_u32_masked(planes_u32, r_ld * (K >> 3u) + (blk64 * 4u + g) * 2u + (group >> 1u));
                                u32 n16 = (pk8 >> ((group & 1u) * 16u)) & 0xFFFFu;
                                u32 n4_b = (n16 & 0xFu)
                                         | (((n16 >> 4u) & 0xFu) << 8u)
                                         | (((n16 >> 8u) & 0xFu) << 16u)
                                         | (((n16 >> 12u) & 0xFu) << 24u);
                                va0 = (u32)unpack_nvfp4_n4_to_2e2m1_i8x4(n4_b);
                            } else if (nd_l == LSI4_GPU_DTYPE_I8 || nd_l == LSI4_GPU_DTYPE_U8) {
                                va0 = *ptr_add_u32_masked(planes_u32, r_ld * (K >> 2u) + (blk64 * 4u + g) * 4u + group);
                            } else if (nd_l == LSI4_GPU_DTYPE_F8_E4M3) {
                                u32 fw = *ptr_add_u32_masked(planes_u32, r_ld * (K >> 2u) + (blk64 * 4u + g) * 4u + group);
                                u32 byte_idx = 2u - limb;
                                #pragma unroll
                                for (u32 jb = 0u; jb < 4u; ++jb) {
                                    u32 bv = (fw >> (jb * 8u)) & 0xFFu;
                                    u32 mag7 = opaque_u32_v(bv & 0x7Fu);
                                    u32 exp4 = opaque_u32_v(mag7 >> 3u);
                                    u32 nz = (exp4 != 0u) ? 1u : 0u;
                                    i32 u_int = (mag7 == 0x7Fu) ? 0 : (i32)(((mag7 & 7u) | (nz << 3u)) << (exp4 - nz));
                                    i32 z = ((bv & 0x80u) != 0u) ? -u_int : u_int;
                                    va0 |= ((((u32)z >> (byte_idx * 8u)) & 0xFFu) << (jb * 8u));
                                }
                            } else {
                                u32 w_off = ((rf_l & 4u) != 0u)
                                    ? (((blk64 * 4u + g) * 2u + (group >> 1u)) * M + r_ld)
                                    : (r_ld * (K >> 3u) + (blk64 * 4u + g) * 2u + (group >> 1u));
                                u32 wn16 = (*ptr_add_u32_masked(planes_u32, w_off) >> ((group & 1u) * 16u)) & 0xFFFFu;
                                u32 xor8 = (nd_l == LSI4_GPU_DTYPE_U4_PACKED && ((rf_l & 2u) != 0u)) ? 8u : 0u;
                                #pragma unroll
                                for (u32 j = 0u; j < 4u; ++j) {
                                    u32 nl = ((wn16 >> (j * 4u)) & 0xFu) ^ xor8;
                                    u32 vl = ((rf_l & 8u) != 0u) ? nl : ((u32)sign_extend_i4(nl) & 0xFFu);
                                    va0 |= (vl << (j * 8u));
                                }
                            }
                        }

                        if (__builtin_amdgcn_ballot_w64(va0 != 0u) != 0ULL) {
                            gfl = opaque_u32_v(gfl | 64u);
                            bool tv_b = (gfl & CDNA_MFLAG_TOK_VALID) != 0u;
                            bool sk1_b = (gfl & 32u) != 0u;
                            bool b0_b = (gfl & CDNA_MFLAG_B0_ANY) != 0u;
                            u32 vb2_0 = tv_b ? load_act_iu8_k16_w0_cdna<IS_PREFILL, false>(lds, act_gmem, IS_PREFILL, id16, g, group, 0u) : 0u;
                            u32 vb1_0 = (tv_b && !sk1_b) ? load_act_iu8_k16_w0_cdna<IS_PREFILL, false>(lds, act_gmem, IS_PREFILL, id16, g, group, 1u) : 0u;
                            u32 vb0_0 = (tv_b && b0_b) ? *ptr_add_u32_masked(act_gmem, LSI4_CDNA_ACT_IU8_B0_OFF + g * 4u + group) : 0u;
                            accum_horner_limb_k16_cdna(dot_a, rem4, sign_w, va0, vb2_0, vb1_0, vb0_0, sk1_b, b0_b);
                        }
                    }

                    if ((gfl & 64u) != 0u) {
                        u32 sx16_g_bits = ((gfl & CDNA_MFLAG_TOK_VALID) != 0u) ? act_gmem[LSI4_CDNA_ACT_GROUP_SCALE_X16_OFF + g] : 0u;
                        bool sx_zero = false;
                        i32 sx16_exp = ieee_pow2_bits_to_exp2_int(sx16_g_bits, sx_zero);
                        u32 tier_m = opaque_u32_v((act_flags >> 4u) & 3u);
                        i32 unit_q_exp = sx16_exp + ((tier_m == LSI4_GPU_PREC_W8A8_I32_I64) ? 8 : ((tier_m == LSI4_GPU_PREC_BFP24_STICKY_I128) ? -8 : 0));
                        i32 sum_q_g = (((gfl & CDNA_MFLAG_TOK_VALID) != 0u) && !sx_zero) ? (i32)act_gmem[LSI4_CDNA_ACT_SUM16_OFF + g] : 0;
                        u32 mf = (gfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_B0_ANY | CDNA_MFLAG_SUB64_COMP))
                               | (sx_zero ? CDNA_MFLAG_SX_ZERO : 0u)
                               | ((native_dtype == LSI4_GPU_DTYPE_U4_PACKED && ((rflags & 2u) != 0u)) ? CDNA_MFLAG_U4_SHIFT8 : 0u);

                        merge_step_lds_acc_cdna<IS_PREFILL, false, false, true>(
                            lds, mc_plan_u32, tid, 0u, dot_a, rem4, mf,
                            sx16_exp, base_shift, nullptr, 0u, 0u, native_dtype, 0u,
                            kg16, sum_q_g, unit_q_exp, tile_m, group, M, K);
                    }
                }
            }
        }
        if constexpr (IS_PREFILL) {
            _strict_barrier();
        }
    }

    u32 tok_out = tile_n * 16u + (lane & 15u);
    if (tile_m * 16u < M && tok_out < N) {
        finish_mc_spec_epilogue_cdna<IS_PREFILL, false, true>(
            lds, mc_plan_u32, tid, wave_id, 0u, M, N, tile_m, lane >> 4u, tok_out);
    }
}

// ============================================================================
// Template Body 2: Direct-Load Multi-Slice (i64: 10, 12, 14, 20; u128: 13, 15, 17)
// ============================================================================

template <bool USE_U128>
static __attribute__((always_inline)) bool match_direct_subfmt_cdna(u32 sub) {
    if constexpr (USE_U128) {
        return sub == 13u || sub == 15u || sub == 17u;
    } else {
        return sub == 10u || sub == 12u || sub == 14u || sub == 20u;
    }
}

template <bool IS_PREFILL, bool USE_U128>
static __attribute__((always_inline)) void run_direct_mc_gemm_cdna(
    __attribute__((address_space(3))) CdnaMcSpecLds<IS_PREFILL, USE_U128>& lds,
    const u32* planes_u32,
    const u32* mc_plan_u32,
    const u32* act_nat_tiles_u32,
    const u32* act_h64_tiles_u32,
    const u32* x_nat_raw_u32,
    const f32* x_h64_f32,
    const u32* bias_u32,
    u32* out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride
) {
    (void)x_nat_raw_u32; (void)x_h64_f32;
    planes_u32 = pin_ptr_to_vgpr(planes_u32);
    mc_plan_u32 = pin_ptr_to_vgpr(mc_plan_u32);
    act_nat_tiles_u32 = pin_ptr_to_vgpr(act_nat_tiles_u32);
    act_h64_tiles_u32 = pin_ptr_to_vgpr(act_h64_tiles_u32);
    u32 raw_sk_s = call_flags >> LSI4_MC_CALL_SPLITK_SHIFT;
    u32 split_k_s = (raw_sk_s > 1u) ? raw_sk_s : 1u;
    u32 num_b64_s = (K + 63u) >> 6u;
    u32 chunk_b64_s = (split_k_s > 1u) ? (u32)__builtin_amdgcn_readfirstlane(div_u32_cdna_int(opaque_u32_v(num_b64_s + split_k_s - 1u), opaque_u32_v(split_k_s))) : num_b64_s;
    u32 blk_start = __builtin_amdgcn_workgroup_id_z() * chunk_b64_s;
    u32 blk_end = blk_start + chunk_b64_s;
    if (blk_end > num_b64_s) blk_end = num_b64_s;
    u32 num_b64 = opaque_u32_v(num_b64_s);

    M = opaque_u32_v(M);
    N = opaque_u32_v(N);
    K = opaque_u32_v(K);

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    constexpr u32 WAVES = IS_PREFILL ? 4u : 1u;
    u32 tile_n = opaque_u32_v(__builtin_amdgcn_workgroup_id_x());
    u32 wave_id = IS_PREFILL ? (tid >> 6u) : 0u;
    u32 lane = tid & 63u;
    u32 tile_m = opaque_u32_v(__builtin_amdgcn_workgroup_id_y()) * WAVES + wave_id;
    u32 coop_u = (IS_PREFILL && (act_nat_tiles_u32 == nullptr || act_h64_tiles_u32 == nullptr)) ? 1u : 0u;
    if (coop_u == 0u && tile_m * 16u >= M) return;

    u32 static_flags = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    u32 native_dtype = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_NATIVE_DTYPE]);
    u32 comp_cfg0_init = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
    u32 per_row_u = (((static_flags & LSI4_MC_STATIC_HAS_COMPANION) != 0u)
        && (opaque_u32_v((comp_cfg0_init >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (opaque_u32_v((comp_cfg0_init >> 8u) & 0xFFu) == 0u)) ? 1u : 0u;
    // kfl: bit0=coop_lds, bit1=per_row_comp_only
    u32 kfl = opaque_u32_v(coop_u | (per_row_u << 1u));

    stash_cdna_epilogue_args_lds<IS_PREFILL, USE_U128>(
        lds, wave_id, lane, bias_u32, out_u32, ps_sig32, ps_exp_flags, dtypes_packed, call_flags, out_row_stride, per_row_u);

    constexpr u32 N_RGRP = USE_U128 ? 2u : 1u;
    constexpr u32 R_STEP = USE_U128 ? 2u : 4u;
    #pragma clang loop unroll(disable)
    for (u32 r_grp = 0u; r_grp < N_RGRP; ++r_grp) {
        u32 r_beg = r_grp * R_STEP;
        zero_cdna_mc_spec_lds_acc<IS_PREFILL, USE_U128>(lds, tid);

        #pragma clang loop unroll(disable)
        for (u32 blk64 = blk_start; blk64 < blk_end; ++blk64) {
            if constexpr (IS_PREFILL) {
                if ((kfl & 1u) != 0u) {
                    stage_cdna_prefill_act_t<USE_U128>(
                        lds, (act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32,
                        tile_n, N, num_b64, blk64, wave_id, lane);
                }
            }

            if (tile_m * 16u < M) {
                const u32* tile_dir_u32 = load_vptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
                u32 tile_id = tile_m * num_b64 + blk64;
                u32 t_idx = tile_id, bucket_idx = 0u, dir_sub = USE_U128 ? 15u : 20u;
                if (tile_dir_u32 != nullptr) {
                    t_idx = tile_dir_u32[tile_id * 2u + 0u];
                    u32 bmeta = tile_dir_u32[tile_id * 2u + 1u];
                    bucket_idx = opaque_u32_v(bmeta & 0xFFu);
                    dir_sub = opaque_u32_v((bmeta >> 8u) & 0xFFu);
                }
                if (bucket_idx < opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT])
                    && (tile_dir_u32 == nullptr || match_direct_subfmt_cdna<USE_U128>(dir_sub))) {
                    u32 bbase = LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS;
                    u32 cfg4 = opaque_u32_v(mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                    u32 s_sub = opaque_u32_v(cfg4 & 0xFFu);
                    if (match_direct_subfmt_cdna<USE_U128>(s_sub)) {
                        u32 p_off = mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF];
                        u32 cfg5 = opaque_u32_v(mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                        u32 s_scf = opaque_u32_v((cfg4 >> 8u) & 0xFFu);
                        u32 va_slices = opaque_u32_v((cfg4 >> 16u) & 0xFFu);
                        u32 aux_stride = opaque_u32_v((cfg4 >> 24u) & 0xFFu) * 64u;
                        u32 s_h64 = (cfg5 >> 8u) & 1u;
                        u32 sc_stride = (s_scf == 1u) ? 32u
                                      : ((s_scf == 2u || s_scf == 3u) ? 64u
                                      : ((s_scf == 4u) ? 128u : ((s_scf == 5u) ? 16u : 0u)));
                        const i32x2* va_v2      = (const i32x2*)ptr_add_u32_masked(planes_u32, (p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u);
                        const u32* sc_base_u32  = ptr_add_u32_masked(planes_u32, (p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u);
                        const u32* aux_base_u32 = ptr_add_u32_masked(planes_u32, (p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u);

                        u32 id16 = lane & 15u;
                        u32 group = lane >> 4u;
                        u32 tok_n = tile_n * 16u + id16;
                        bool use_coop_lds = (kfl & 1u) != 0u;
                        u32 tv_u = (tok_n < N) ? CDNA_MFLAG_TOK_VALID : 0u;
                        const u32* act_src_buf = (s_h64 != 0u && act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
                        const u32* act_gmem = ptr_add_u32_masked(act_src_buf, (((tv_u != 0u) ? tok_n : 0u) * num_b64 + blk64) * CDNA_ACT_TILE_U32_STRIDE);
                        u32 mx_bits = (tv_u != 0u) ? load_act_meta_word_cdna<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, 34u, LSI4_CDNA_ACT_MAX_ABS_BITS_WORD) : 0u;

                        if (__builtin_amdgcn_ballot_w64(mx_bits != 0u) != 0ULL) {
                            u32 act_flags = (tv_u != 0u) ? load_act_meta_word_cdna<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, 35u, LSI4_CDNA_ACT_FLAGS_WORD) : 0u;
                            u32 sk_b1_u = (__builtin_amdgcn_ballot_w64((tv_u != 0u) && ((act_flags & 8u) == 0u)) == 0ULL) ? 1u : 0u;
                            u32 u24_u   = (__builtin_amdgcn_ballot_w64((act_flags & 1u) != 0u) != 0ULL) ? 1u : 0u;
                            u32 tier_m  = opaque_u32_v((act_flags >> 4u) & 3u);
                            i32 tier_off = (tier_m == LSI4_GPU_PREC_W8A8_I32_I64) ? 8 : ((tier_m == LSI4_GPU_PREC_BFP24_STICKY_I128) ? -8 : 0);

                            u32 sx16_blk_bits = load_act_meta_word_cdna<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, 33u, LSI4_CDNA_ACT_SCALE_X16_WORD);
                            bool sx_z_b = false;
                            i32 sx16_blk_exp = ieee_pow2_bits_to_exp2_int(sx16_blk_bits, sx_z_b);
                            // tfl: bit0=tok_valid, bit1=sx_zero, bit2=use_24b, bit3=skip_b1
                            u32 tfl = opaque_u32_v(tv_u | (sx_z_b ? CDNA_MFLAG_SX_ZERO : 0u) | (u24_u << 2u) | (sk_b1_u << 3u));
                            bool valid_nz = ((tfl & 3u) == 1u);

                            i32x4 vb2 = valid_nz ? load_act_iu8_k64_cdna<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, group, 0u) : (i32x4){0, 0, 0, 0};
                            i32x4 vb1 = (valid_nz && ((tfl & 8u) == 0u)) ? load_act_iu8_k64_cdna<IS_PREFILL, USE_U128>(lds, act_gmem, use_coop_lds, id16, group, 1u) : (i32x4){0, 0, 0, 0};
                            i32x4 vb0 = (valid_nz && ((tfl & 4u) != 0u)) ? ((const i32x4*)ptr_add_u32_masked(act_gmem, LSI4_CDNA_ACT_IU8_B0_OFF))[group] : (i32x4){0, 0, 0, 0};

                            u32 n_iu8_limbs = USE_U128
                                ? ((s_sub == 17u) ? 4u : 3u)
                                : ((s_sub == 10u || s_sub == 20u) ? 1u : ((s_sub == 12u) ? 2u : 0u));
                            u32 sp20_u = (!USE_U128 && s_sub == 20u) ? 1u : 0u;
                            u32 total_steps = ((sp20_u != 0u) ? 3u : 2u)
                                + ((s_scf == LSI4_GPU_TILE_SCALE_F32_AFFINE_16) ? 1u : 0u);

                            #pragma clang loop unroll(disable)
                            for (u32 step = 0u; step < total_steps; ++step) {
                                if (step == 0u && n_iu8_limbs == 0u) continue;
                                if (step == 1u && (USE_U128 ? (s_sub != 15u) : (s_sub == 12u))) continue;

                                i64x4 dot_a = {0LL, 0LL, 0LL, 0LL};
                                u32 rem4 = 0u;
                                u32 st_fl = 0u; // bit0=any_step, bit2=b0_any
                                i32 sx16_exp = sx16_blk_exp, base_shift = 0;
                                u32 sc_slot = 0u;

                                if (step == 0u) {
                                    st_fl = tfl & CDNA_MFLAG_B0_ANY;
                                    base_shift = USE_U128
                                        ? ((s_sub == 15u) ? 4 : 0)
                                        : ((s_sub == 20u) ? 8 : ((s_sub == 10u) ? 4 : 0));
                                    #pragma clang loop unroll(disable)
                                    for (u32 limb = 0u; limb < n_iu8_limbs; ++limb) {
                                        #pragma unroll
                                        for (u32 r = 0u; r < 4u; ++r) {
                                            u32 prev_rem = opaque_u32_v((rem4 >> (r * 8u)) & 0xFFu);
                                            dot_a[r] = shl_i64_safe(dot_a[r], 8u) + (i64)prev_rem;
                                        }
                                        rem4 = 0u;
                                        i32x2 lo8 = *ptr_add_u32_masked(va_v2, (limb * 4u + group) * 32u + id16);
                                        i32x2 hi8 = *ptr_add_u32_masked(va_v2, (limb * 4u + group) * 32u + 16u + id16);
                                        i32x4 va = {lo8[0], lo8[1], hi8[0], hi8[1]};
                                        if (__builtin_amdgcn_ballot_w64((va[0] | va[1] | va[2] | va[3]) != 0) != 0ULL) {
                                            st_fl = opaque_u32_v(st_fl | 1u);
                                            accum_horner_limb_k64_cdna(dot_a, rem4, (limb == 0u) ? 1u : 0u, va, vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u);
                                        }
                                    }
                                } else if (step == 1u) {
                                    st_fl = tfl & CDNA_MFLAG_B0_ANY;
                                    base_shift = (sp20_u != 0u) ? 4 : 0;
                                    u32 sl_base = USE_U128 ? 12u : ((s_sub == 14u) ? 0u : 4u);
                                    bool sgn4 = (!USE_U128 && s_sub == 14u);
                                    i32x2 pk = *ptr_add_u32_masked(va_v2, sl_base * 32u + lane);
                                    u32 w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                                    unpack_nib8_to_u8x4_pair((u32)pk[0], sgn4, w0, w1);
                                    unpack_nib8_to_u8x4_pair((u32)pk[1], sgn4, w2, w3);
                                    i32x4 va = {(i32)w0, (i32)w1, (i32)w2, (i32)w3};
                                    if (__builtin_amdgcn_ballot_w64((va[0] | va[1] | va[2] | va[3]) != 0) != 0ULL) {
                                        st_fl = opaque_u32_v(st_fl | 1u);
                                        accum_horner_limb_k64_cdna(dot_a, rem4, 1u, va, vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u);
                                    }
                                } else if (step == 2u && sp20_u != 0u) {
                                    if constexpr (!USE_U128) {
                                        u32 lane32 = ((group >> 1u) << 4u) | id16;
                                        u32 sub_h = group & 1u;
                                        u32 pk_lo4 = *ptr_add_u32_masked((const u32*)(va_v2 + 6u * 32u), lane32 * 2u + sub_h);
                                        if (__builtin_amdgcn_ballot_w64(pk_lo4 != 0u) != 0ULL) {
                                            u32 u0 = 0u, u1 = 0u;
                                            unpack_nib8_to_u8x4_pair(pk_lo4, false, u0, u1);
                                            i32 vidx16 = (i32)((*ptr_add_u32_masked(aux_base_u32, lane32) >> (sub_h * 16u)) & 0xFFFFu);
                                            accum_smfmac_k64_i64_cdna(
                                                dot_a, 1u, (i32x2){(i32)u0, (i32)u1}, vidx16,
                                                vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u, 0u);
                                            sx16_exp = ((tfl & 4u) != 0u) ? (sx16_blk_exp - 8) : sx16_blk_exp;
                                            st_fl = 1u;
                                        }
                                    }
                                } else {
                                    sc_slot = 2u;
                                    sx16_exp = sx16_blk_exp + tier_off;
                                    i64 sum64_q = ((tfl & 3u) == 1u)
                                        ? ((i64)(i32)act_gmem[LSI4_CDNA_ACT_SUM16_OFF + 0u]
                                         + (i64)(i32)act_gmem[LSI4_CDNA_ACT_SUM16_OFF + 1u]
                                         + (i64)(i32)act_gmem[LSI4_CDNA_ACT_SUM16_OFF + 2u]
                                         + (i64)(i32)act_gmem[LSI4_CDNA_ACT_SUM16_OFF + 3u])
                                        : 0LL;
                                    #pragma unroll
                                    for (u32 r = 0u; r < 4u; ++r) dot_a[r] = sum64_q;
                                    st_fl = 1u;
                                }

                                if ((st_fl & 1u) != 0u) {
                                    merge_step_lds_acc_cdna<IS_PREFILL, USE_U128, true, false>(
                                        lds, mc_plan_u32, tid, r_beg, dot_a, rem4,
                                        (tfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_SX_ZERO)) | (st_fl & CDNA_MFLAG_B0_ANY),
                                        sx16_exp, base_shift, sc_base_u32, s_scf, s_sub, native_dtype, sc_slot,
                                        0u, 0, 0, tile_m, group, M, K);
                                }
                            }
                        }
                    }
                }
            }
            if constexpr (IS_PREFILL) {
                if ((kfl & 1u) != 0u) _strict_barrier();
            }
        }

        u32 tok_out = tile_n * 16u + (lane & 15u);
        if (tile_m * 16u < M && tok_out < N) {
            finish_mc_spec_epilogue_cdna<IS_PREFILL, USE_U128, true>(
                lds, mc_plan_u32, tid, wave_id, r_beg, M, N, tile_m, lane >> 4u, tok_out);
        }
    }
}

// ============================================================================
// Template Body 3: Disjoint Sparse/Low-Bit Families (IS_SPI8 == false: 1,2,3,4,6; IS_SPI8 == true: 5,7,8,9,11)
// ============================================================================

template <bool IS_SPI8>
static __attribute__((always_inline)) bool match_sparse_subfmt_cdna(u32 sub) {
    if constexpr (IS_SPI8) {
        return sub == 5u || sub == 7u || sub == 8u || sub == 9u || sub == 11u;
    } else {
        return sub == 1u || sub == 2u || sub == 3u || sub == 4u || sub == 6u;
    }
}

template <bool IS_PREFILL, bool IS_SPI8>
static __attribute__((always_inline)) void run_sparse_mc_gemm_cdna(
    __attribute__((address_space(3))) CdnaMcSpecLds<IS_PREFILL, false>& lds,
    const u32* planes_u32,
    const u32* mc_plan_u32,
    const u32* act_nat_tiles_u32,
    const u32* act_h64_tiles_u32,
    const u32* x_nat_raw_u32,
    const f32* x_h64_f32,
    const u32* bias_u32,
    u32* out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride
) {
    (void)x_nat_raw_u32; (void)x_h64_f32;
    planes_u32 = pin_ptr_to_vgpr(planes_u32);
    mc_plan_u32 = pin_ptr_to_vgpr(mc_plan_u32);
    act_nat_tiles_u32 = pin_ptr_to_vgpr(act_nat_tiles_u32);
    act_h64_tiles_u32 = pin_ptr_to_vgpr(act_h64_tiles_u32);
    u32 raw_sk_s = call_flags >> LSI4_MC_CALL_SPLITK_SHIFT;
    u32 split_k_s = (raw_sk_s > 1u) ? raw_sk_s : 1u;
    u32 num_b64_s = (K + 63u) >> 6u;
    u32 chunk_b64_s = (split_k_s > 1u) ? (u32)__builtin_amdgcn_readfirstlane(div_u32_cdna_int(opaque_u32_v(num_b64_s + split_k_s - 1u), opaque_u32_v(split_k_s))) : num_b64_s;
    u32 blk_start = __builtin_amdgcn_workgroup_id_z() * chunk_b64_s;
    u32 blk_end = blk_start + chunk_b64_s;
    if (blk_end > num_b64_s) blk_end = num_b64_s;
    u32 num_b64 = opaque_u32_v(num_b64_s);

    M = opaque_u32_v(M);
    N = opaque_u32_v(N);
    K = opaque_u32_v(K);

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    constexpr u32 WAVES = IS_PREFILL ? 4u : 1u;
    u32 tile_n = opaque_u32_v(__builtin_amdgcn_workgroup_id_x());
    u32 wave_id = IS_PREFILL ? (tid >> 6u) : 0u;
    u32 lane = tid & 63u;
    u32 tile_m = opaque_u32_v(__builtin_amdgcn_workgroup_id_y()) * WAVES + wave_id;
    u32 coop_u = (IS_PREFILL && (act_nat_tiles_u32 == nullptr || act_h64_tiles_u32 == nullptr)) ? 1u : 0u;
    if (coop_u == 0u && tile_m * 16u >= M) return;

    u32 static_flags = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    u32 native_dtype = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_NATIVE_DTYPE]);
    u32 comp_cfg0_init = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
    u32 per_row_u = (((static_flags & LSI4_MC_STATIC_HAS_COMPANION) != 0u)
        && (opaque_u32_v((comp_cfg0_init >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (opaque_u32_v((comp_cfg0_init >> 8u) & 0xFFu) == 0u)) ? 1u : 0u;
    u32 kfl = opaque_u32_v(coop_u | (per_row_u << 1u));

    stash_cdna_epilogue_args_lds<IS_PREFILL, false>(
        lds, wave_id, lane, bias_u32, out_u32, ps_sig32, ps_exp_flags, dtypes_packed, call_flags, out_row_stride, per_row_u);
    zero_cdna_mc_spec_lds_acc<IS_PREFILL, false>(lds, tid);

    #pragma clang loop unroll(disable)
    for (u32 blk64 = blk_start; blk64 < blk_end; ++blk64) {
        if constexpr (IS_PREFILL) {
            if ((kfl & 1u) != 0u) {
                stage_cdna_prefill_act_t<false>(
                    lds, (act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32,
                    tile_n, N, num_b64, blk64, wave_id, lane);
            }
        }

        if (tile_m * 16u < M) {
            const u32* tile_dir_u32 = load_vptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
            u32 tile_id = tile_m * num_b64 + blk64;
            u32 t_idx = tile_id, bucket_idx = 0u, dir_sub = IS_SPI8 ? 7u : 1u;
            if (tile_dir_u32 != nullptr) {
                t_idx = tile_dir_u32[tile_id * 2u + 0u];
                u32 bmeta = tile_dir_u32[tile_id * 2u + 1u];
                bucket_idx = opaque_u32_v(bmeta & 0xFFu);
                dir_sub = opaque_u32_v((bmeta >> 8u) & 0xFFu);
            }
            if (bucket_idx < opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT])
                && (tile_dir_u32 == nullptr || match_sparse_subfmt_cdna<IS_SPI8>(dir_sub))) {
                u32 bbase = LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS;
                u32 cfg4 = opaque_u32_v(mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                u32 s_sub = opaque_u32_v(cfg4 & 0xFFu);
                if (match_sparse_subfmt_cdna<IS_SPI8>(s_sub)) {
                    u32 p_off = mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF];
                    u32 cfg5 = opaque_u32_v(mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                    u32 s_scf = opaque_u32_v((cfg4 >> 8u) & 0xFFu);
                    u32 va_slices = opaque_u32_v((cfg4 >> 16u) & 0xFFu);
                    u32 aux_stride = opaque_u32_v((cfg4 >> 24u) & 0xFFu) * 64u;
                    u32 s_edt = opaque_u32_v(cfg5 & 0xFFu);
                    u32 s_h64 = (cfg5 >> 8u) & 1u;
                    u32 sc_stride = (s_scf == 1u) ? 32u
                                  : ((s_scf == 2u || s_scf == 3u) ? 64u
                                  : ((s_scf == 4u) ? 128u : ((s_scf == 5u) ? 16u : 0u)));
                    const u32* va_base_u32  = ptr_add_u32_masked(planes_u32, (p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u);
                    const u32* sc_base_u32  = ptr_add_u32_masked(planes_u32, (p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u);
                    const u32* aux_base_u32 = ptr_add_u32_masked(planes_u32, (p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u);
                    const i32x2* va_v2      = (const i32x2*)va_base_u32;

                    u32 id16 = lane & 15u;
                    u32 group = lane >> 4u;
                    u32 tok_n = tile_n * 16u + id16;
                    bool use_coop_lds = (kfl & 1u) != 0u;
                    u32 tv_u = (tok_n < N) ? CDNA_MFLAG_TOK_VALID : 0u;
                    const u32* act_src_buf = (s_h64 != 0u && act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
                    const u32* act_gmem = ptr_add_u32_masked(act_src_buf, (((tv_u != 0u) ? tok_n : 0u) * num_b64 + blk64) * CDNA_ACT_TILE_U32_STRIDE);
                    u32 mx_bits = (tv_u != 0u) ? load_act_meta_word_cdna<IS_PREFILL, false>(lds, act_gmem, use_coop_lds, id16, 34u, LSI4_CDNA_ACT_MAX_ABS_BITS_WORD) : 0u;

                    if (__builtin_amdgcn_ballot_w64(mx_bits != 0u) != 0ULL) {
                        u32 act_flags = (tv_u != 0u) ? load_act_meta_word_cdna<IS_PREFILL, false>(lds, act_gmem, use_coop_lds, id16, 35u, LSI4_CDNA_ACT_FLAGS_WORD) : 0u;
                        u32 sk_b1_u = (__builtin_amdgcn_ballot_w64((tv_u != 0u) && ((act_flags & 8u) == 0u)) == 0ULL) ? 1u : 0u;
                        u32 u24_u   = (__builtin_amdgcn_ballot_w64((act_flags & 1u) != 0u) != 0ULL) ? 1u : 0u;
                        u32 sx16_blk_bits = load_act_meta_word_cdna<IS_PREFILL, false>(lds, act_gmem, use_coop_lds, id16, 33u, LSI4_CDNA_ACT_SCALE_X16_WORD);
                        bool sx_z_b = false;
                        i32 sx16_blk_exp = ieee_pow2_bits_to_exp2_int(sx16_blk_bits, sx_z_b);
                        u32 tfl = opaque_u32_v(tv_u | (sx_z_b ? CDNA_MFLAG_SX_ZERO : 0u) | (u24_u << 2u) | (sk_b1_u << 3u));
                        bool valid_nz = ((tfl & 3u) == 1u);

                        i32x4 vb2 = valid_nz ? load_act_iu8_k64_cdna<IS_PREFILL, false>(lds, act_gmem, use_coop_lds, id16, group, 0u) : (i32x4){0, 0, 0, 0};
                        i32x4 vb1 = (valid_nz && ((tfl & 8u) == 0u)) ? load_act_iu8_k64_cdna<IS_PREFILL, false>(lds, act_gmem, use_coop_lds, id16, group, 1u) : (i32x4){0, 0, 0, 0};
                        i32x4 vb0 = (valid_nz && ((tfl & 4u) != 0u)) ? ((const i32x4*)ptr_add_u32_masked(act_gmem, LSI4_CDNA_ACT_IU8_B0_OFF))[group] : (i32x4){0, 0, 0, 0};

                        if constexpr (IS_SPI8) {
                            #pragma clang loop unroll(disable)
                            for (u32 step = 0u; step < 2u; ++step) {
                                if (step == 0u && s_sub == 5u) continue;
                                if (step == 1u && (s_sub == 7u || s_sub == 8u)) continue;

                                i64x4 dot_a = {0LL, 0LL, 0LL, 0LL};
                                u32 rem4 = 0u;
                                u32 st_fl = 0u;
                                i32 sx16_exp = sx16_blk_exp, base_shift = 0;

                                if (step == 0u) {
                                    st_fl = tfl & CDNA_MFLAG_B0_ANY;
                                    base_shift = (s_sub == 8u) ? -1 : ((s_sub == 9u) ? 4 : ((s_sub == 11u) ? 8 : 0));
                                    i32x4 va = {0, 0, 0, 0};
                                    if (s_sub == 8u) {
                                        u32 pk0 = *ptr_add_u32_masked(va_base_u32, group * 32u + id16);
                                        u32 pk1 = *ptr_add_u32_masked(va_base_u32, group * 32u + 16u + id16);
                                        va = {
                                            unpack_nvfp4_n4_to_2e2m1_i8x4(pk0 & 0x0F0F0F0Fu),
                                            unpack_nvfp4_n4_to_2e2m1_i8x4((pk0 >> 4u) & 0x0F0F0F0Fu),
                                            unpack_nvfp4_n4_to_2e2m1_i8x4(pk1 & 0x0F0F0F0Fu),
                                            unpack_nvfp4_n4_to_2e2m1_i8x4((pk1 >> 4u) & 0x0F0F0F0Fu)
                                        };
                                    } else {
                                        i32x2 lo8 = *ptr_add_u32_masked(va_v2, group * 32u + id16);
                                        i32x2 hi8 = *ptr_add_u32_masked(va_v2, group * 32u + 16u + id16);
                                        va = {lo8[0], lo8[1], hi8[0], hi8[1]};
                                    }
                                    if (__builtin_amdgcn_ballot_w64((va[0] | va[1] | va[2] | va[3]) != 0) != 0ULL) {
                                        st_fl = opaque_u32_v(st_fl | 1u);
                                        accum_horner_limb_k64_cdna(dot_a, rem4, 1u, va, vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u);
                                    }
                                } else {
                                    sx16_exp = ((tfl & 4u) != 0u) ? (sx16_blk_exp - 8) : sx16_blk_exp;
                                    if (s_sub == 9u) {
                                        u32 lane32 = ((group >> 1u) << 4u) | id16;
                                        u32 sub_h = group & 1u;
                                        u32 pk8 = *ptr_add_u32_masked((const u32*)(va_v2 + 4u * 32u), lane32 * 2u + sub_h);
                                        if (__builtin_amdgcn_ballot_w64(pk8 != 0u) != 0ULL) {
                                            u32 s0 = 0u, s1 = 0u;
                                            unpack_nib8_to_u8x4_pair(pk8, true, s0, s1);
                                            i32 vidx16 = (i32)((*ptr_add_u32_masked(aux_base_u32, lane32) >> (sub_h * 16u)) & 0xFFFFu);
                                            accum_smfmac_k64_i64_cdna(
                                                dot_a, 1u, (i32x2){(i32)s0, (i32)s1}, vidx16,
                                                vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u, 0u);
                                            st_fl = 1u;
                                        }
                                    } else {
                                        u32 sl_sp = (s_sub == 11u) ? 4u : 0u;
                                        i32x2 va_sp = *ptr_add_u32_masked(va_v2, sl_sp * 32u + lane);
                                        i32 vidx16 = (i32)((*ptr_add_u32_masked(aux_base_u32, lane >> 1u) >> ((lane & 1u) * 16u)) & 0xFFFFu);
                                        accum_smfmac_k64_i64_cdna(
                                            dot_a, 1u, va_sp, vidx16,
                                            vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u, 0u);
                                        st_fl = 1u;
                                    }
                                }

                                if ((st_fl & 1u) != 0u) {
                                    merge_step_lds_acc_cdna<IS_PREFILL, false, true, false>(
                                        lds, mc_plan_u32, tid, 0u, dot_a, rem4,
                                        (tfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_SX_ZERO)) | (st_fl & CDNA_MFLAG_B0_ANY),
                                        sx16_exp, base_shift, sc_base_u32, s_scf, s_sub, native_dtype, 0u,
                                        0u, 0, 0, tile_m, group, M, K);
                                }
                            }
                        } else {
                            u32 n_steps = (s_sub == 4u) ? 2u : 1u;
                            u32 lane32 = ((group >> 1u) << 4u) | id16;
                            u32 sub_h = group & 1u;

                            #pragma clang loop unroll(disable)
                            for (u32 st = 0u; st < n_steps; ++st) {
                                i64x4 dot_a = {0LL, 0LL, 0LL, 0LL};
                                u32 rem4 = 0u;
                                u32 st_fl = 0u;
                                i32 sx16_exp = sx16_blk_exp;

                                if (st == 0u && s_sub == 2u) {
                                    st_fl = tfl & CDNA_MFLAG_B0_ANY;
                                    i32x2 pk = *ptr_add_u32_masked(va_v2, lane);
                                    bool u4_xor8 = (native_dtype == LSI4_GPU_DTYPE_U4_PACKED && s_scf == 0u);
                                    u32 p0 = u4_xor8 ? ((u32)pk[0] ^ 0x88888888u) : (u32)pk[0];
                                    u32 p1 = u4_xor8 ? ((u32)pk[1] ^ 0x88888888u) : (u32)pk[1];
                                    u32 w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                                    unpack_nib8_to_u8x4_pair(p0, !u4_xor8, w0, w1);
                                    unpack_nib8_to_u8x4_pair(p1, !u4_xor8, w2, w3);
                                    i32x4 va = {(i32)w0, (i32)w1, (i32)w2, (i32)w3};
                                    if (__builtin_amdgcn_ballot_w64((va[0] | va[1] | va[2] | va[3]) != 0) != 0ULL) {
                                        st_fl = opaque_u32_v(st_fl | 1u);
                                        accum_horner_limb_k64_cdna(dot_a, rem4, 1u, va, vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u);
                                    }
                                } else if (s_sub == 1u || (s_sub == 4u && st == 1u)) {
                                    sx16_exp = (((tfl & 4u) != 0u) ? (sx16_blk_exp - 8) : sx16_blk_exp)
                                             - ((st == 0u && s_sub == 1u && s_edt == 10u) ? 1 : 0);
                                    u32 sl_sp = (st == 1u) ? 2u : 0u;
                                    u32 pk8 = *ptr_add_u32_masked((const u32*)(va_v2 + sl_sp * 32u), lane32 * 2u + sub_h);
                                    if (__builtin_amdgcn_ballot_w64(pk8 != 0u) != 0ULL) {
                                        u32 u0 = 0u, u1 = 0u;
                                        bool is_nv = (st == 0u && s_sub == 1u && s_edt == 10u);
                                        unpack_nib8_to_u8x4_pair(pk8, !is_nv, u0, u1);
                                        i32x2 va_sp = is_nv
                                            ? (i32x2){unpack_nvfp4_n4_to_2e2m1_i8x4(u0), unpack_nvfp4_n4_to_2e2m1_i8x4(u1)}
                                            : (i32x2){(i32)u0, (i32)u1};
                                        i32 vidx16 = (i32)((*ptr_add_u32_masked(aux_base_u32, lane32) >> (sub_h * 16u)) & 0xFFFFu);
                                        accum_smfmac_k64_i64_cdna(
                                            dot_a, 1u, va_sp, vidx16,
                                            vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u, 0u);
                                        st_fl = 1u;
                                    }
                                } else {
                                    // Dense ev/od subformats 3, 4 (coarse st == 0), and 6 (combined (s4 << 4) | u4 -> i8).
                                    st_fl = tfl & CDNA_MFLAG_B0_ANY;
                                    u32 pk_ev = *ptr_add_u32_masked((const u32*)va_v2, lane32 * 2u + sub_h);
                                    u32 pk_od = *ptr_add_u32_masked((const u32*)(va_v2 + 32u), lane32 * 2u + sub_h);
                                    bool is_s6 = (s_sub == 6u);
                                    u32 e0 = 0u, e1 = 0u, o0 = 0u, o1 = 0u;
                                    unpack_nib8_to_u8x4_pair(pk_ev, !is_s6, e0, e1);
                                    unpack_nib8_to_u8x4_pair(pk_od, !is_s6, o0, o1);
                                    u32 w0 = __builtin_amdgcn_perm(o0, e0, 0x05040100u);
                                    u32 w1 = __builtin_amdgcn_perm(o0, e0, 0x07060302u);
                                    u32 w2 = __builtin_amdgcn_perm(o1, e1, 0x05040100u);
                                    u32 w3 = __builtin_amdgcn_perm(o1, e1, 0x07060302u);
                                    if (is_s6) {
                                        u32 fe_pk = *ptr_add_u32_masked((const u32*)(va_v2 + 64u), lane32 * 2u + sub_h);
                                        u32 fo_pk = *ptr_add_u32_masked((const u32*)(va_v2 + 96u), lane32 * 2u + sub_h);
                                        u32 fe0 = 0u, fe1 = 0u, fo0 = 0u, fo1 = 0u;
                                        unpack_nib8_to_u8x4_pair(fe_pk, false, fe0, fe1);
                                        unpack_nib8_to_u8x4_pair(fo_pk, false, fo0, fo1);
                                        w0 = (w0 << 4u) | __builtin_amdgcn_perm(fo0, fe0, 0x05040100u);
                                        w1 = (w1 << 4u) | __builtin_amdgcn_perm(fo0, fe0, 0x07060302u);
                                        w2 = (w2 << 4u) | __builtin_amdgcn_perm(fo1, fe1, 0x05040100u);
                                        w3 = (w3 << 4u) | __builtin_amdgcn_perm(fo1, fe1, 0x07060302u);
                                    }
                                    i32x4 va = {(i32)w0, (i32)w1, (i32)w2, (i32)w3};
                                    if (__builtin_amdgcn_ballot_w64((va[0] | va[1] | va[2] | va[3]) != 0) != 0ULL) {
                                        st_fl = opaque_u32_v(st_fl | 1u);
                                        accum_horner_limb_k64_cdna(dot_a, rem4, 1u, va, vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u);
                                    }
                                }

                                if ((st_fl & 1u) != 0u) {
                                    merge_step_lds_acc_cdna<IS_PREFILL, false, true, false>(
                                        lds, mc_plan_u32, tid, 0u, dot_a, rem4,
                                        (tfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_SX_ZERO)) | (st_fl & CDNA_MFLAG_B0_ANY),
                                        sx16_exp, 0, sc_base_u32, s_scf, s_sub, native_dtype, st,
                                        0u, 0, 0, tile_m, group, M, K);
                                }
                            }
                        }
                    }
                }
            }
        }
        if constexpr (IS_PREFILL) {
            if ((kfl & 1u) != 0u) _strict_barrier();
        }
    }

    u32 tok_out = tile_n * 16u + (lane & 15u);
    if (tile_m * 16u < M && tok_out < N) {
        finish_mc_spec_epilogue_cdna<IS_PREFILL, false, true>(
            lds, mc_plan_u32, tid, wave_id, 0u, M, N, tile_m, lane >> 4u, tok_out);
    }
}

// ============================================================================
// Template Body 4: Disjoint Sub-64 Companion Swizzled Families
//   IS_CSP == false: Dense companion swizzled subformats 2, 7, 8, 10, 12, 13, 15, 17
//   IS_CSP == true:  2-of-4 sparse companion swizzled subformats 1, 9, 20
// ============================================================================

template <bool IS_CSP>
static __attribute__((always_inline)) bool match_comp_swiz_subfmt_cdna(u32 s) {
    if constexpr (IS_CSP) {
        return s == 1u || s == 9u || s == 20u;
    } else {
        return s == 2u || s == 7u || s == 8u || s == 10u || s == 12u || s == 13u || s == 15u || s == 17u;
    }
}

template <bool IS_PREFILL, bool IS_CSP>
static __attribute__((always_inline)) void run_comp_mc_gemm_cdna(
    __attribute__((address_space(3))) CdnaMcSpecLds<IS_PREFILL, false>& lds,
    const u32* planes_u32,
    const u32* mc_plan_u32,
    const u32* act_nat_tiles_u32,
    const u32* act_h64_tiles_u32,
    const u32* x_nat_raw_u32,
    const f32* x_h64_f32,
    const u32* bias_u32,
    u32* out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride
) {
    (void)x_nat_raw_u32; (void)x_h64_f32;
    planes_u32 = pin_ptr_to_vgpr(planes_u32);
    mc_plan_u32 = pin_ptr_to_vgpr(mc_plan_u32);
    act_nat_tiles_u32 = pin_ptr_to_vgpr(act_nat_tiles_u32);
    act_h64_tiles_u32 = pin_ptr_to_vgpr(act_h64_tiles_u32);
    u32 raw_sk_s = call_flags >> LSI4_MC_CALL_SPLITK_SHIFT;
    u32 split_k_s = (raw_sk_s > 1u) ? raw_sk_s : 1u;
    u32 num_b64_s = (K + 63u) >> 6u;
    u32 chunk_b64_s = (split_k_s > 1u) ? (u32)__builtin_amdgcn_readfirstlane(div_u32_cdna_int(opaque_u32_v(num_b64_s + split_k_s - 1u), opaque_u32_v(split_k_s))) : num_b64_s;
    u32 blk_start = __builtin_amdgcn_workgroup_id_z() * chunk_b64_s;
    u32 blk_end = blk_start + chunk_b64_s;
    if (blk_end > num_b64_s) blk_end = num_b64_s;
    u32 num_b64 = opaque_u32_v(num_b64_s);

    M = opaque_u32_v(M);
    N = opaque_u32_v(N);
    K = opaque_u32_v(K);

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    constexpr u32 WAVES = IS_PREFILL ? 4u : 1u;
    u32 tile_n = opaque_u32_v(__builtin_amdgcn_workgroup_id_x());
    u32 wave_id = IS_PREFILL ? (tid >> 6u) : 0u;
    u32 lane = tid & 63u;
    u32 tile_m = opaque_u32_v(__builtin_amdgcn_workgroup_id_y()) * WAVES + wave_id;
    u32 coop_u = opaque_u32_v((IS_PREFILL && (act_nat_tiles_u32 == nullptr || act_h64_tiles_u32 == nullptr)) ? 1u : 0u);
    if (coop_u == 0u && tile_m * 16u >= M) return;

    u32 static_flags = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    (void)static_flags;
    u32 native_dtype = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_NATIVE_DTYPE]);

    stash_cdna_epilogue_args_lds<IS_PREFILL, false>(
        lds, wave_id, lane, bias_u32, out_u32, ps_sig32, ps_exp_flags, dtypes_packed, call_flags, out_row_stride, 0u);
    zero_cdna_mc_spec_lds_acc<IS_PREFILL, false>(lds, tid);

    #pragma clang loop unroll(disable)
    for (u32 blk64 = blk_start; blk64 < blk_end; ++blk64) {
        if constexpr (IS_PREFILL) {
            if (coop_u != 0u) {
                stage_cdna_prefill_act_t<false>(
                    lds, (act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32,
                    tile_n, N, num_b64, blk64, wave_id, lane);
            }
        }

        if (tile_m * 16u < M) {
            const u32* tile_dir_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO));
            u32 tile_id = tile_m * num_b64 + blk64;
            u32 t_idx = tile_id, bucket_idx = 0u, dir_sub = IS_CSP ? 1u : 8u;
            if (tile_dir_u32 != nullptr) {
                t_idx = tile_dir_u32[tile_id * 2u + 0u];
                u32 bmeta = tile_dir_u32[tile_id * 2u + 1u];
                bucket_idx = opaque_u32_v(bmeta & 0xFFu);
                dir_sub = opaque_u32_v((bmeta >> 8u) & 0xFFu);
            }
            if (bucket_idx < opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT])
                && (tile_dir_u32 == nullptr || match_comp_swiz_subfmt_cdna<IS_CSP>(dir_sub))) {
                u32 bbase = LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS;
                u32 cfg4 = opaque_u32_v(mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                u32 s_sub = opaque_u32_v(cfg4 & w64_vgpr_const(0xFFu));
                if (match_comp_swiz_subfmt_cdna<IS_CSP>(s_sub)) {
                    u32 p_off = mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF];
                    u32 cfg5 = opaque_u32_v(mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                    u32 s_scf = opaque_u32_v((cfg4 >> 8u) & w64_vgpr_const(0xFFu));
                    u32 va_slices = opaque_u32_v((cfg4 >> 16u) & w64_vgpr_const(0xFFu));
                    u32 aux_stride = opaque_u32_v((cfg4 >> 24u) & w64_vgpr_const(0xFFu)) * 64u;
                    u32 s_h64 = (cfg5 >> 8u) & 1u;
                    u32 sc_stride = (s_scf == 1u) ? 32u
                                  : ((s_scf == 2u || s_scf == 3u) ? 64u
                                  : ((s_scf == 4u) ? 128u : ((s_scf == 5u) ? 16u : 0u)));
                    const u32* va_base_u32 = ptr_add_u32_masked(planes_u32, (p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u);
                    const u32* sc_base_u32 = ptr_add_u32_masked(planes_u32, (p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u);

                    u32 id16 = lane & 15u;
                    u32 group = lane >> 4u;
                    u32 tok_n = tile_n * 16u + id16;
                    bool use_coop_lds = (coop_u != 0u);
                    u32 tv_u = (tok_n < N) ? CDNA_MFLAG_TOK_VALID : 0u;
                    const u32* act_src_buf = (s_h64 != 0u && act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
                    const u32* act_gmem = ptr_add_u32_masked(act_src_buf, (((tv_u != 0u) ? tok_n : 0u) * num_b64 + blk64) * CDNA_ACT_TILE_U32_STRIDE);
                    u32 mx_bits = (tv_u != 0u) ? load_act_meta_word_cdna<IS_PREFILL, false>(lds, act_gmem, use_coop_lds, id16, 34u, LSI4_CDNA_ACT_MAX_ABS_BITS_WORD) : 0u;

                    if (__builtin_amdgcn_ballot_w64(mx_bits != 0u) != 0ULL) {
                        u32 act_flags = (tv_u != 0u) ? load_act_meta_word_cdna<IS_PREFILL, false>(lds, act_gmem, use_coop_lds, id16, 35u, LSI4_CDNA_ACT_FLAGS_WORD) : 0u;
                        u32 sk_b1_u = (__builtin_amdgcn_ballot_w64((tv_u != 0u) && ((act_flags & 8u) == 0u)) == 0ULL) ? 1u : 0u;
                        u32 tier_m = opaque_u32_v((act_flags >> 4u) & 3u);
                        i32 tier_off = (tier_m == LSI4_GPU_PREC_W8A8_I32_I64) ? 8 : ((tier_m == LSI4_GPU_PREC_BFP24_STICKY_I128) ? -8 : 0);

                        u32 n_iu8_limbs = IS_CSP ? 1u
                            : ((s_sub == 12u) ? 2u : ((s_sub == 13u || s_sub == 15u) ? 3u : ((s_sub == 17u) ? 4u : 1u)));
                        u32 fine4_u = (IS_CSP ? (s_sub != 1u) : (s_sub == 10u || s_sub == 15u)) ? 1u : 0u;

                        #pragma clang loop unroll(disable)
                        for (u32 g = 0u; g < 4u; ++g) {
                            i64x4 dot_a = {0LL, 0LL, 0LL, 0LL};
                            u32 rem4 = 0u;
                            u32 b0_u = (__builtin_amdgcn_ballot_w64((act_flags & (1u << (8u + g))) != 0u) != 0ULL) ? CDNA_MFLAG_B0_ANY : 0u;
                            // gfl: bit0=tok_valid, bit2=b0_any, bit3=skip_b1
                            u32 gfl = opaque_u32_v(tv_u | b0_u | (sk_b1_u << 3u));
                            i32 base_shift = IS_CSP
                                ? ((s_sub == 1u) ? -1 : ((s_sub == 9u) ? -4 : 0))
                                : ((s_sub == 8u) ? -1 : ((fine4_u != 0u) ? -4 : 0));
                            u32 total_l_s = (u32)__builtin_amdgcn_readfirstlane(n_iu8_limbs + fine4_u);
                            u32 lane32 = ((group >> 1u) << 4u) | id16;
                            u32 sub_h = group & 1u;

                            #pragma clang loop unroll(disable)
                            for (u32 limb = 0u; limb < total_l_s; ++limb) {
                                #pragma unroll
                                for (u32 r = 0u; r < 4u; ++r) {
                                    u32 prev_rem = opaque_u32_v((rem4 >> (r * 8u)) & 0xFFu);
                                    dot_a[r] = shl_i64_safe(dot_a[r], 8u) + (i64)prev_rem;
                                }
                                rem4 = 0u;

                                u32 va0 = 0u;
                                u32 sign_w = (limb == 0u) ? 1u : 0u;
                                bool is_fine = (limb >= n_iu8_limbs);
                                u32 sub_l = sink_u32_v(s_sub);

                                if constexpr (IS_CSP) {
                                    if (!is_fine && sub_l != 1u) {
                                        va0 = *ptr_add_u32_masked(va_base_u32, (limb * 4u + g) * 64u + lane32 * 2u + sub_h);
                                    } else {
                                        if (is_fine && sub_l == 20u) {
                                            u32 w8 = *ptr_add_u32_masked(va_base_u32, (4u + (g >> 1u)) * 64u + (((g & 1u) << 4u) | id16) * 2u + (group >> 1u));
                                            u32 n16 = (w8 >> (sub_h * 16u)) & 0xFFFFu;
                                            #pragma unroll
                                            for (u32 j = 0u; j < 4u; ++j) {
                                                va0 |= ((((n16 >> (j * 4u)) & 0xFu) << 4u) << (j * 8u));
                                            }
                                        }
                                        const u32* aux_base_u32 = ptr_add_u32_masked(planes_u32, (p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u);
                                        u32 sp_sl = (sub_l == 1u) ? 0u : ((sub_l == 20u) ? 6u : 4u);
                                        u32 lane_q = ((g >> 1u) << 4u) | id16;
                                        u32 q_in_8 = ((g & 1u) << 2u) | group;
                                        u32 sp_w = *ptr_add_u32_masked(va_base_u32, sp_sl * 64u + lane_q * 2u + (q_in_8 >> 2u));
                                        u32 pb = (sp_w >> ((q_in_8 & 3u) * 8u)) & 0xFFu;
                                        u32 sl = opaque_u32_v((*ptr_add_u32_masked(aux_base_u32, lane_q) >> (q_in_8 * 4u)) & 0xFu);
                                        if (is_fine) sign_w = (sub_l == 9u) ? 1u : 0u;
                                        u32 l0 = opaque_u32_v(sl & 3u), l1 = opaque_u32_v((sl >> 2u) & 3u);
                                        if (l0 != l1) {
                                            u32 n0 = pb & 0xFu, n1 = (pb >> 4u) & 0xFu;
                                            u32 v0b = (sub_l == 1u) ? ((u32)decode_e2m1_twice_i32(n0) & 0xFFu)
                                                    : ((sub_l == 9u) ? (((u32)sign_extend_i4(n0) << 4u) & 0xFFu) : n0);
                                            u32 v1b = (sub_l == 1u) ? ((u32)decode_e2m1_twice_i32(n1) & 0xFFu)
                                                    : ((sub_l == 9u) ? (((u32)sign_extend_i4(n1) << 4u) & 0xFFu) : n1);
                                            va0 |= (v0b << (l0 * 8u)) | (v1b << (l1 * 8u));
                                        }
                                    }
                                } else {
                                    (void)aux_stride;
                                    if (!is_fine && sub_l == 8u) {
                                        u32 pk = *ptr_add_u32_masked(va_base_u32, g * 32u + lane32);
                                        u32 n4 = (sub_h == 0u) ? (pk & 0x0F0F0F0Fu) : ((pk >> 4u) & 0x0F0F0F0Fu);
                                        va0 = (u32)unpack_nvfp4_n4_to_2e2m1_i8x4(n4);
                                    } else if (!is_fine && sub_l != 2u) {
                                        va0 = *ptr_add_u32_masked(va_base_u32, (limb * 4u + g) * 64u + lane32 * 2u + sub_h);
                                    } else {
                                        u32 sl_b = (!is_fine) ? 0u : ((sub_l == 15u) ? 12u : 4u);
                                        u32 w8 = *ptr_add_u32_masked(va_base_u32, (sl_b + (g >> 1u)) * 64u + (((g & 1u) << 4u) | id16) * 2u + (group >> 1u));
                                        u32 n16 = (w8 >> (sub_h * 16u)) & 0xFFFFu;
                                        #pragma unroll
                                        for (u32 j = 0u; j < 4u; ++j) {
                                            u32 nl = (n16 >> (j * 4u)) & 0xFu;
                                            u32 vl = (!is_fine) ? ((u32)sign_extend_i4(nl) & 0xFFu) : (nl << 4u);
                                            va0 |= (vl << (j * 8u));
                                        }
                                    }
                                }

                                if (__builtin_amdgcn_ballot_w64(va0 != 0u) != 0ULL) {
                                    bool tv_b = (gfl & CDNA_MFLAG_TOK_VALID) != 0u;
                                    bool sk1_b = (gfl & 8u) != 0u;
                                    bool b0_b = (gfl & CDNA_MFLAG_B0_ANY) != 0u;
                                    u32 vb2_0 = tv_b ? load_act_iu8_k16_w0_cdna<IS_PREFILL, false>(lds, act_gmem, (coop_u != 0u), id16, g, group, 0u) : 0u;
                                    u32 vb1_0 = (tv_b && !sk1_b) ? load_act_iu8_k16_w0_cdna<IS_PREFILL, false>(lds, act_gmem, (coop_u != 0u), id16, g, group, 1u) : 0u;
                                    u32 vb0_0 = (tv_b && b0_b) ? *ptr_add_u32_masked(act_gmem, LSI4_CDNA_ACT_IU8_B0_OFF + g * 4u + group) : 0u;
                                    accum_horner_limb_k16_cdna(dot_a, rem4, sign_w, va0, vb2_0, vb1_0, vb0_0, sk1_b, b0_b);
                                }
                            }

                            u32 sx16_g_bits = ((gfl & CDNA_MFLAG_TOK_VALID) != 0u) ? act_gmem[LSI4_CDNA_ACT_GROUP_SCALE_X16_OFF + g] : 0u;
                            bool sx_zero = false;
                            i32 sx16_exp = ieee_pow2_bits_to_exp2_int(sx16_g_bits, sx_zero);
                            i32 unit_q_exp = sx16_exp + tier_off;
                            i32 sum_q_g = (((gfl & CDNA_MFLAG_TOK_VALID) != 0u) && !sx_zero) ? (i32)act_gmem[LSI4_CDNA_ACT_SUM16_OFF + g] : 0;
                            u32 mf = (gfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_B0_ANY))
                                   | (sx_zero ? CDNA_MFLAG_SX_ZERO : 0u)
                                   | CDNA_MFLAG_SUB64_COMP
                                   | ((!IS_CSP && native_dtype == LSI4_GPU_DTYPE_U4_PACKED && s_sub == 2u && s_scf == 0u) ? CDNA_MFLAG_U4_SHIFT8 : 0u);

                            merge_step_lds_acc_cdna<IS_PREFILL, false, true, true>(
                                lds, mc_plan_u32, tid, 0u, dot_a, rem4, mf,
                                sx16_exp, base_shift, sc_base_u32, s_scf, s_sub, native_dtype, 0u,
                                blk64 * 64u + g * 16u, sum_q_g, unit_q_exp, tile_m, group, M, K);
                        }
                    }
                }
            }
        }
        if constexpr (IS_PREFILL) {
            if (coop_u != 0u) _strict_barrier();
        }
    }

    u32 tok_out = tile_n * 16u + (lane & 15u);
    if (tile_m * 16u < M && tok_out < N) {
        finish_mc_spec_epilogue_cdna<IS_PREFILL, false, false>(
            lds, nullptr, tid, wave_id, 0u, M, N, tile_m, lane >> 4u, tok_out);
    }
}

// ============================================================================
// Fourteen Exported <16-KB CDNA Wave64 Matrix-Core Kernel Entrypoints (Stage 2A)
// ============================================================================

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_raw_mc_gemm_cdna<false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_v3_raw_mc_gemm_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    (void)ah; (void)xn; (void)xh;
    __lds CdnaMcSpecLds<false, false> lds;
    run_raw_mc_gemm_cdna<false>(lds, p, mp, an, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_raw_mc_gemm_cdna<true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_v3_raw_mc_prefill_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    (void)ah; (void)xn; (void)xh;
    __lds CdnaMcSpecLds<true, false> lds;
    run_raw_mc_gemm_cdna<true>(lds, p, mp, an, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_direct_mc_gemm_cdna<false, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_v3_direct_mc_gemm_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<false, false> lds;
    run_direct_mc_gemm_cdna<false, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_direct_mc_gemm_cdna<true, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_v3_direct_mc_prefill_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<true, false> lds;
    run_direct_mc_gemm_cdna<true, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_direct_mc_gemm_cdna<false, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_v3_direct_fp32_dec_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<false, true> lds;
    run_direct_mc_gemm_cdna<false, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_direct_mc_gemm_cdna<true, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_v3_direct_fp32_pre_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<true, true> lds;
    run_direct_mc_gemm_cdna<true, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_sparse_mc_gemm_cdna<false, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_v3_sparse_mc_gemm_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<false, false> lds;
    run_sparse_mc_gemm_cdna<false, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_sparse_mc_gemm_cdna<true, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_v3_sparse_mc_prefill_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<true, false> lds;
    run_sparse_mc_gemm_cdna<true, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_sparse_mc_gemm_cdna<false, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_v3_spi8_mc_dec_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<false, false> lds;
    run_sparse_mc_gemm_cdna<false, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_sparse_mc_gemm_cdna<true, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_v3_spi8_mc_pre_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<true, false> lds;
    run_sparse_mc_gemm_cdna<true, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_comp_mc_gemm_cdna<false, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_v3_comp_mc_dec_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<false, false> lds;
    run_comp_mc_gemm_cdna<false, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_comp_mc_gemm_cdna<true, false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_v3_comp_mc_pre_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<true, false> lds;
    run_comp_mc_gemm_cdna<true, false>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_comp_mc_gemm_cdna<false, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_v3_csp_mc_dec_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<false, false> lds;
    run_comp_mc_gemm_cdna<false, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_comp_mc_gemm_cdna<true, true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_v3_csp_mc_pre_f32(
    const u32* __restrict__ p, const u32* __restrict__ mp, const u32* __restrict__ an,
    const u32* __restrict__ ah, const u32* __restrict__ xn, const f32* __restrict__ xh,
    const u32* __restrict__ bi, u32* __restrict__ ou, u32 ps_sig, u32 ps_ef,
    u32 M, u32 N, u32 K, u32 dt, u32 cf, u32 rstr
) {
    __lds CdnaMcSpecLds<true, false> lds;
    run_comp_mc_gemm_cdna<true, true>(lds, p, mp, an, ah, xn, xh, bi, ou, ps_sig, ps_ef, M, N, K, dt, cf, rstr);
}

#endif // LSI4_GPU_AMD_CDNA_DIRECT_MATRIX_CORE_GEMM_HPP
