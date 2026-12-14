// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/moe/moe_int_mc.hpp — RDNA 4 (gfx1201, gfx1200, Wave32) Pure-Integer Matrix-Core
// Grouped Mixture-of-Experts Gate+Up+SwiGLU and Down-Projection Kernels (Raw, Direct, Direct-FP32,
// Sparse, Sparse-INT8, Sub-64 Companion, and Sub-64 Sparse Companion Families).
//
// What this module computes:
//   1. Shared 8-row scalar integer Horner accumulators (MoeDot8, zero v_movrel), cooperative
//      stride-36 Local Data Share activation staging, per-family swizzled weight limb unpackers,
//      and StickyAccI64 / StickySuperAccI128 K-step and epilogue mergers.
//   2. Five fused Launch-2 gate + up + SwiGLU + intermediate-slicer integer Matrix-Core kernels:
//      lsi4_rdna4_moe_gate_up_swiglu_{raw,direct,direct_fp32,sparse,spi8}_mc.
//   3. Seven grouped Launch-3 down-projection (and single-projection) integer Matrix-Core kernels:
//      lsi4_rdna4_moe_grouped_down_{raw,direct,direct_fp32,sparse,spi8,comp,csp}_mc.
//
// Why its math is exact:
//   Every weight and activation limb is evaluated via 32-bit integer Matrix-Core instructions
//   (v_wmma_i32_16x16x16_iu8) and radix-256 Horner shifts into 64-bit StickyAccI64 or 128-bit
//   StickySuperAccI128 accumulators before a single IEEE-754 Round-to-Nearest-Even conversion,
//   with zero floating-point ops in Launch-3 integer kernels, zero True16 (.l/.h) sub-registers,
//   zero v_movrel, zero flat_* memory instructions, and zero register spills.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp and gpu_amd/rdna4/moe/moe_dyadic_strict_fallback.hpp.
//   - Entrypoints launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/moe_executor.rs.
//
// Calls:
//   - Primitives in gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp and
//     gpu_amd/rdna4/moe/moe_bucket_and_swiglu_slice.hpp.

#include "../common/fp32_u128_epilogue.hpp"
#include "moe_bucket_and_swiglu_slice.hpp"

// ============================================================================
// 1. Scalar 8-Row Integer Dot Accumulator & Cooperative Stride-36 LDS Staging
// ============================================================================

struct MoeDot8 {
    i64 d0, d1, d2, d3, d4, d5, d6, d7;
};

static __attribute__((always_inline)) MoeDot8 zero_moe_dot8_rdna4() {
    return MoeDot8{0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL, 0LL};
}

static __attribute__((always_inline)) MoeDot8 fill_moe_dot8_rdna4(i64 v) {
    return MoeDot8{v, v, v, v, v, v, v, v};
}

static __attribute__((always_inline)) void add_scalar_moe_dot8_rdna4(MoeDot8& d, i64 add_v) {
    d.d0 += add_v; d.d1 += add_v; d.d2 += add_v; d.d3 += add_v;
    d.d4 += add_v; d.d5 += add_v; d.d6 += add_v; d.d7 += add_v;
}

static __attribute__((always_inline)) void shift_moe_dot8_rem8_rdna4(
    MoeDot8& d, u32& rem_lo4, u32& rem_hi4
) {
    u32 rl = rem_lo4, rh = rem_hi4;
    #pragma unroll
    for (u32 r = 0u; r < 8u; ++r) {
        i64 nxt = shl_i64_safe(d.d0, 8u) + (i64)(rl & 0xFFu);
        d.d0 = d.d1; d.d1 = d.d2; d.d2 = d.d3; d.d3 = d.d4;
        d.d4 = d.d5; d.d5 = d.d6; d.d6 = d.d7; d.d7 = nxt;
        rl = (rl >> 8u) | ((rh & 0xFFu) << 24u);
        rh >>= 8u;
    }
    rem_lo4 = 0u;
    rem_hi4 = 0u;
}

static __attribute__((always_inline)) i64 select_moe_dot8_elem_rdna4(const MoeDot8& d, u32 r) {
    i64 lo = (r < 2u) ? ((r == 0u) ? d.d0 : d.d1) : ((r == 2u) ? d.d2 : d.d3);
    i64 hi = (r < 6u) ? ((r == 4u) ? d.d4 : d.d5) : ((r == 6u) ? d.d6 : d.d7);
    return (r < 4u) ? lo : hi;
}

template <u32 FAM>
static __attribute__((always_inline)) bool match_moe_v3_subfmt_rdna4(u32 sub) {
    if constexpr (FAM == RDNA4_MOE_FAM_DIRECT) {
        return sub == 7u || sub == 10u || sub == 12u || sub == 14u || sub == 20u;
    } else if constexpr (FAM == RDNA4_MOE_FAM_DIRECT_FP32) {
        return sub == 13u || sub == 15u || sub == 17u;
    } else if constexpr (FAM == RDNA4_MOE_FAM_SPARSE) {
        return sub == 1u || sub == 2u || sub == 3u || sub == 4u || sub == 6u;
    } else if constexpr (FAM == RDNA4_MOE_FAM_SPI8) {
        return sub == 5u || sub == 7u || sub == 8u || sub == 9u || sub == 11u;
    } else if constexpr (FAM == RDNA4_MOE_FAM_SUB64_COMP) {
        return sub == 2u || sub == 7u || sub == 8u || sub == 10u || sub == 12u || sub == 13u || sub == 15u || sub == 17u
            || sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT;
    } else if constexpr (FAM == RDNA4_MOE_FAM_SUB64_CSP) {
        return sub == 1u || sub == 9u || sub == 20u;
    } else if constexpr (FAM == RDNA4_MOE_FAM_DYADIC) {
        return sub == 16u || sub == 19u || sub == 21u
            || sub == LSI4_GPU_TILE_SUBFMT_BF16_8OCT_11BIT
            || sub == LSI4_GPU_TILE_SUBFMT_FP16_8OCT_14BIT
            || sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT;
    } else if constexpr (FAM == RDNA4_MOE_FAM_DYADIC_FP32) {
        return sub == 18u || sub == LSI4_GPU_TILE_SUBFMT_FP32_8OCT_27BIT;
    } else {
        return false;
    }
}

template <bool USE_U128>
static __attribute__((always_inline)) void stage_rdna4_moe_act_stride36(
    __attribute__((address_space(3))) Rdna4McSpecLds<true, USE_U128>& lds,
    CGPtr<u32> single_src,
    CGPtr<u32> d_sorted_routes_u32,
    u32 route_start,
    u32 route_count,
    bool index_by_tok,
    u32 num_b64,
    u32 blk64,
    u32 wave_id,
    u32 lane
) {
    #pragma clang loop unroll(disable)
    for (u32 c_sub = 0u; c_sub < 4u; ++c_sub) {
        u32 c_loc = wave_id * 4u + c_sub;
        bool valid = (c_loc < route_count);
        u32 act_row = 0u;
        if (valid) {
            u32 r_pos = route_start + c_loc;
            act_row = index_by_tok ? d_sorted_routes_u32[r_pos * 2u + 0u] : r_pos;
        }
        CGPtr<u32> g_rec = ptr_add_g_u32_masked(single_src, (act_row * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
        lds.act[c_loc][lane] = valid ? g_rec[lane] : 0u;
        if (lane < 4u) {
            lds.act[c_loc][32u + lane] = valid ? g_rec[LSI4_RDNA4_ACT_SCALE_X24_WORD + lane] : 0u;
        }
    }
    _strict_barrier();
}

template <bool USE_U128>
static __attribute__((always_inline)) u32 load_moe_act_meta_word_g_rdna4(
    __attribute__((address_space(3))) const Rdna4McSpecLds<true, USE_U128>& lds,
    CGPtr<u32> act_gmem,
    bool use_coop_lds,
    u32 id16,
    u32 lds_col,
    u32 gmem_word
) {
    return use_coop_lds ? lds.act[id16][lds_col] : act_gmem[gmem_word];
}

template <bool USE_U128>
static __attribute__((always_inline)) i32x2 load_moe_act_iu8_pair_g_rdna4(
    __attribute__((address_space(3))) const Rdna4McSpecLds<true, USE_U128>& lds,
    CGPtr<u32> act_gmem,
    bool use_coop_lds,
    u32 id16,
    u32 g,
    u32 half,
    u32 limb_idx
) {
    if (use_coop_lds) {
        u32 wo = limb_idx * 16u + (g * 2u + half) * 2u;
        return (i32x2){(i32)lds.act[id16][wo], (i32)lds.act[id16][wo + 1u]};
    }
    u32 gmem_off = (limb_idx == 0u) ? LSI4_RDNA4_ACT_IU8_B2_OFF : LSI4_RDNA4_ACT_IU8_B1_OFF;
    return ((CGPtr<i32x2>)ptr_add_g_u32_masked(act_gmem, gmem_off))[g * 2u + half];
}

// ============================================================================
// 2. Family-Specialized Swizzled Integer Limb Unpackers & Horner Accumulators
// ============================================================================

template <u32 FAM>
static __attribute__((always_inline)) void unpack_moe_v3_limb_iu8_rdna4(
    u32 eff_sub,
    u32 s_edt,
    CGPtr<u32> va_base_u32,
    CGPtr<u32> aux_base_u32,
    u32 g,
    u32 limb,
    u32 n_iu8_limbs,
    u32 lane,
    u32 id16,
    u32 half,
    i32x2& va_g,
    u32& sign_w
) {
    CGPtr<i32x2> va_v2 = (CGPtr<i32x2>)va_base_u32;
    sign_w = (limb == 0u) ? 1u : 0u;
    bool is_fine = (limb >= n_iu8_limbs);

    if constexpr (FAM == RDNA4_MOE_FAM_DIRECT_FP32) {
        (void)s_edt; (void)aux_base_u32;
        if (!is_fine) {
            va_g = *ptr_add_g_u32_masked(va_v2, (limb * 4u + g) * 32u + lane);
        } else {
            i32x2 va_src = *ptr_add_g_u32_masked(va_v2, (12u + (g >> 1u)) * 32u + (((g & 1u) << 4u) | id16));
            u32 wn = opaque_u32_v((half == 0u) ? (u32)va_src[0] : (u32)va_src[1]);
            u32 ev4 = wn & 0x0F0F0F0Fu, od4 = (wn >> 4u) & 0x0F0F0F0Fu;
            va_g = {
                (i32)(__builtin_amdgcn_perm(od4, ev4, 0x05010400u) << 4u),
                (i32)(__builtin_amdgcn_perm(od4, ev4, 0x07030602u) << 4u)
            };
        }
        return;
    }

    if constexpr (FAM == RDNA4_MOE_FAM_DIRECT) {
        (void)s_edt;
        if (!is_fine) {
            va_g = *ptr_add_g_u32_masked(va_v2, (limb * 4u + g) * 32u + lane);
            return;
        }
        u32 sl_b = (eff_sub == 14u) ? 0u : 4u;
        i32x2 va_src = *ptr_add_g_u32_masked(va_v2, (sl_b + (g >> 1u)) * 32u + (((g & 1u) << 4u) | id16));
        u32 wn = opaque_u32_v((half == 0u) ? (u32)va_src[0] : (u32)va_src[1]);
        u32 ev4 = wn & 0x0F0F0F0Fu, od4 = (wn >> 4u) & 0x0F0F0F0Fu;
        u32 u0 = __builtin_amdgcn_perm(od4, ev4, 0x05010400u);
        u32 u1 = __builtin_amdgcn_perm(od4, ev4, 0x07030602u);
        u32 b_lo = (eff_sub == 14u) ? (u0 | ((u0 & 0x08080808u) * 0x1Eu)) : (u0 << 4u);
        u32 b_hi = (eff_sub == 14u) ? (u1 | ((u1 & 0x08080808u) * 0x1Eu)) : (u1 << 4u);
        if (eff_sub != 20u) {
            sign_w = (eff_sub == 14u) ? 1u : 0u;
            va_g = {(i32)b_lo, (i32)b_hi};
            return;
        }
        i32x2 va_sp = *ptr_add_g_u32_masked(va_v2, 6u * 32u + lane);
        u32 vidx_sp = *ptr_add_g_u32_masked(aux_base_u32, lane);
        i32 src_peer = (i32)((((g >> 1u) << 4u) | id16) << 2u);
        u32 src_va = opaque_u32_v((u32)__builtin_amdgcn_ds_bpermute(src_peer, ((g & 1u) != 0u) ? va_sp[1] : va_sp[0]));
        u32 src_vx = opaque_u32_v((u32)__builtin_amdgcn_ds_bpermute(src_peer, (i32)vidx_sp));
        u32 sel_h = opaque_u32_v(((g & 1u) != 0u) ? (src_vx >> 16u) : (src_vx & 0xFFFFu));
        u32 pay16 = opaque_u32_v((half == 0u) ? (src_va & 0xFFFFu) : (src_va >> 16u));
        u32 sel8 = opaque_u32_v((half == 0u) ? (sel_h & 0xFFu) : (sel_h >> 8u));
        sign_w = 0u;
        #pragma unroll
        for (u32 qs = 0u; qs < 2u; ++qs) {
            u32 pb = opaque_u32_v((pay16 >> (qs * 8u)) & 0xFFu);
            u32 sl = opaque_u32_v((sel8 >> (qs * 4u)) & 0xFu);
            u32 l0 = sl & 3u, l1 = (sl >> 2u) & 3u, qw = 0u;
            if (l0 != l1) {
                qw = ((pb & 0xFu) << (l0 * 8u)) | (((pb >> 4u) & 0xFu) << (l1 * 8u));
            }
            if (qs == 0u) b_lo |= qw; else b_hi |= qw;
        }
        va_g = {(i32)b_lo, (i32)b_hi};
        return;
    }

    if constexpr (FAM == RDNA4_MOE_FAM_SPARSE) {
        if (eff_sub == 2u || eff_sub == 3u || (eff_sub == 4u && !is_fine) || eff_sub == 6u) {
            u32 p32 = 0u;
            if (eff_sub == 2u) {
                i32x2 va_src = *ptr_add_g_u32_masked(va_v2, (g >> 1u) * 32u + (((g & 1u) << 4u) | id16));
                p32 = opaque_u32_v((half == 0u) ? (u32)va_src[0] : (u32)va_src[1]);
            } else {
                u32 sl_ev = (eff_sub == 6u && limb == 1u) ? 2u : 0u;
                i32 src_peer = (i32)((((g >> 1u) << 4u) | id16) << 2u);
                i32x2 va_ev = *ptr_add_g_u32_masked(va_v2, sl_ev * 32u + lane);
                i32x2 va_od = *ptr_add_g_u32_masked(va_v2, (sl_ev + 1u) * 32u + lane);
                u32 ev32 = opaque_u32_v((u32)__builtin_amdgcn_ds_bpermute(src_peer, ((g & 1u) != 0u) ? va_ev[1] : va_ev[0]));
                u32 od32 = opaque_u32_v((u32)__builtin_amdgcn_ds_bpermute(src_peer, ((g & 1u) != 0u) ? va_od[1] : va_od[0]));
                u32 ev16 = opaque_u32_v((half == 0u) ? (ev32 & 0xFFFFu) : (ev32 >> 16u));
                u32 od16 = opaque_u32_v((half == 0u) ? (od32 & 0xFFFFu) : (od32 >> 16u));
                p32 = __builtin_amdgcn_perm(od16, ev16, 0x05010400u);
            }
            u32 ev4 = p32 & 0x0F0F0F0Fu, od4 = (p32 >> 4u) & 0x0F0F0F0Fu;
            u32 u0 = __builtin_amdgcn_perm(od4, ev4, 0x05010400u);
            u32 u1 = __builtin_amdgcn_perm(od4, ev4, 0x07030602u);
            bool is_u4_lo = (eff_sub == 6u && limb == 1u);
            sign_w = is_u4_lo ? 0u : 1u;
            va_g = {
                (i32)(is_u4_lo ? (u0 << 4u) : (u0 | ((u0 & 0x08080808u) * 0x1Eu))),
                (i32)(is_u4_lo ? (u1 << 4u) : (u1 | ((u1 & 0x08080808u) * 0x1Eu)))
            };
            return;
        }
        u32 sp_sl = (eff_sub == 1u) ? 0u : 2u;
        i32x2 va_sp = *ptr_add_g_u32_masked(va_v2, sp_sl * 32u + lane);
        u32 vidx_sp = *ptr_add_g_u32_masked(aux_base_u32, lane);
        i32 src_peer = (i32)((((g >> 1u) << 4u) | id16) << 2u);
        u32 src_va = opaque_u32_v((u32)__builtin_amdgcn_ds_bpermute(src_peer, ((g & 1u) != 0u) ? va_sp[1] : va_sp[0]));
        u32 src_vx = opaque_u32_v((u32)__builtin_amdgcn_ds_bpermute(src_peer, (i32)vidx_sp));
        u32 sel_h = opaque_u32_v(((g & 1u) != 0u) ? (src_vx >> 16u) : (src_vx & 0xFFFFu));
        u32 pay16 = opaque_u32_v((half == 0u) ? (src_va & 0xFFFFu) : (src_va >> 16u));
        u32 sel8 = opaque_u32_v((half == 0u) ? (sel_h & 0xFFu) : (sel_h >> 8u));
        bool is_nvfp4_sp = (eff_sub == 1u && s_edt == LSI4_GPU_DTYPE_NVFP4);
        sign_w = 1u;
        u32 b_lo = 0u, b_hi = 0u;
        #pragma unroll
        for (u32 qs = 0u; qs < 2u; ++qs) {
            u32 pb = opaque_u32_v((pay16 >> (qs * 8u)) & 0xFFu);
            u32 sl = opaque_u32_v((sel8 >> (qs * 4u)) & 0xFu);
            u32 l0 = sl & 3u, l1 = (sl >> 2u) & 3u, qw = 0u;
            if (l0 != l1) {
                u32 n0 = pb & 0xFu, n1 = (pb >> 4u) & 0xFu;
                u32 v0b = is_nvfp4_sp ? ((u32)decode_e2m1_twice_i32(n0) & 0xFFu) : ((u32)sign_extend_i4(n0) & 0xFFu);
                u32 v1b = is_nvfp4_sp ? ((u32)decode_e2m1_twice_i32(n1) & 0xFFu) : ((u32)sign_extend_i4(n1) & 0xFFu);
                qw = (v0b << (l0 * 8u)) | (v1b << (l1 * 8u));
            }
            if (qs == 0u) b_lo = qw; else b_hi = qw;
        }
        va_g = {(i32)b_lo, (i32)b_hi};
        return;
    }

    if constexpr (FAM == RDNA4_MOE_FAM_SPI8) {
        (void)s_edt;
        if (!is_fine && (eff_sub == 7u || eff_sub == 9u || eff_sub == 11u)) {
            va_g = *ptr_add_g_u32_masked(va_v2, g * 32u + lane);
            return;
        }
        if (!is_fine && eff_sub == 8u) {
            u32 pk = *ptr_add_g_u32_masked(va_base_u32, g * 32u + lane);
            va_g[0] = unpack_nvfp4_n4_to_2e2m1_i8x4(pk & 0x0F0F0F0Fu);
            va_g[1] = unpack_nvfp4_n4_to_2e2m1_i8x4((pk >> 4u) & 0x0F0F0F0Fu);
            return;
        }
        bool sp_i8 = (eff_sub == 5u || eff_sub == 11u);
        u32 pay32 = 0u, sel8 = 0u;
        if (sp_i8) {
            u32 sp8_sl = ((eff_sub == 11u) ? 4u : 0u) + (g >> 1u);
            u32 sp_row_idx = ((g & 1u) << 4u) | id16;
            i32 tlane_sp = (i32)(sp_row_idx << 2u);
            i32x2 va_sp8 = *ptr_add_g_u32_masked(va_v2, sp8_sl * 32u + lane);
            u32 aux_w = *ptr_add_g_u32_masked(aux_base_u32, (g >> 1u) * 16u + (lane >> 1u));
            u32 src_p0 = opaque_u32_v((u32)__builtin_amdgcn_ds_bpermute(tlane_sp, va_sp8[0]));
            u32 src_p1 = opaque_u32_v((u32)__builtin_amdgcn_ds_bpermute(tlane_sp, va_sp8[1]));
            u32 aux_pair = opaque_u32_v((u32)__builtin_amdgcn_ds_bpermute(tlane_sp, (i32)aux_w));
            u32 vidx16 = opaque_u32_v(((sp_row_idx & 1u) != 0u) ? (aux_pair >> 16u) : (aux_pair & 0xFFFFu));
            pay32 = (half == 0u) ? src_p0 : src_p1;
            sel8 = opaque_u32_v((half == 0u) ? (vidx16 & 0xFFu) : (vidx16 >> 8u));
        } else {
            i32x2 va_sp = *ptr_add_g_u32_masked(va_v2, 4u * 32u + lane);
            u32 vidx_sp = *ptr_add_g_u32_masked(aux_base_u32, lane);
            i32 src_peer = (i32)((((g >> 1u) << 4u) | id16) << 2u);
            u32 src_va = opaque_u32_v((u32)__builtin_amdgcn_ds_bpermute(src_peer, ((g & 1u) != 0u) ? va_sp[1] : va_sp[0]));
            u32 src_vx = opaque_u32_v((u32)__builtin_amdgcn_ds_bpermute(src_peer, (i32)vidx_sp));
            u32 sel_h = opaque_u32_v(((g & 1u) != 0u) ? (src_vx >> 16u) : (src_vx & 0xFFFFu));
            pay32 = opaque_u32_v((half == 0u) ? (src_va & 0xFFFFu) : (src_va >> 16u));
            sel8 = opaque_u32_v((half == 0u) ? (sel_h & 0xFFu) : (sel_h >> 8u));
        }
        sign_w = 1u;
        u32 b_lo = 0u, b_hi = 0u;
        #pragma unroll
        for (u32 qs = 0u; qs < 2u; ++qs) {
            u32 sl = opaque_u32_v((sel8 >> (qs * 4u)) & 0xFu);
            u32 l0 = sl & 3u, l1 = (sl >> 2u) & 3u, qw = 0u;
            if (l0 != l1) {
                u32 v0b = 0u, v1b = 0u;
                if (sp_i8) {
                    u32 pb16 = opaque_u32_v((pay32 >> (qs * 16u)) & 0xFFFFu);
                    v0b = pb16 & 0xFFu;
                    v1b = (pb16 >> 8u) & 0xFFu;
                } else {
                    u32 pb = opaque_u32_v((pay32 >> (qs * 8u)) & 0xFFu);
                    v0b = ((u32)sign_extend_i4(pb & 0xFu) << 4u) & 0xFFu;
                    v1b = ((u32)sign_extend_i4((pb >> 4u) & 0xFu) << 4u) & 0xFFu;
                }
                qw = (v0b << (l0 * 8u)) | (v1b << (l1 * 8u));
            }
            if (qs == 0u) b_lo = qw; else b_hi = qw;
        }
        va_g = {(i32)b_lo, (i32)b_hi};
        return;
    }

    if constexpr (FAM == RDNA4_MOE_FAM_SUB64_COMP) {
        (void)s_edt; (void)aux_base_u32;
        if (!is_fine && eff_sub == 8u) {
            u32 pk = *ptr_add_g_u32_masked(va_base_u32, g * 32u + lane);
            va_g[0] = unpack_nvfp4_n4_to_2e2m1_i8x4(pk & 0x0F0F0F0Fu);
            va_g[1] = unpack_nvfp4_n4_to_2e2m1_i8x4((pk >> 4u) & 0x0F0F0F0Fu);
            return;
        }
        if (!is_fine && eff_sub != 2u) {
            va_g = *ptr_add_g_u32_masked(va_v2, (limb * 4u + g) * 32u + lane);
            return;
        }
        u32 sl_b = (eff_sub == 2u) ? 0u : ((eff_sub == 15u) ? 12u : 4u);
        i32x2 va_src = *ptr_add_g_u32_masked(va_v2, (sl_b + (g >> 1u)) * 32u + (((g & 1u) << 4u) | id16));
        u32 wn = opaque_u32_v((half == 0u) ? (u32)va_src[0] : (u32)va_src[1]);
        u32 b_lo = 0u, b_hi = 0u;
        sign_w = is_fine ? 0u : 1u;
        #pragma clang loop unroll(disable)
        for (u32 j = 0u; j < 4u; ++j) {
            u32 nl = (wn >> (j * 4u)) & 0xFu;
            u32 nh = (wn >> ((j + 4u) * 4u)) & 0xFu;
            u32 vl = is_fine ? (nl << 4u) : ((u32)sign_extend_i4(nl) & 0xFFu);
            u32 vh = is_fine ? (nh << 4u) : ((u32)sign_extend_i4(nh) & 0xFFu);
            b_lo |= (vl << (j * 8u));
            b_hi |= (vh << (j * 8u));
        }
        va_g = {(i32)b_lo, (i32)b_hi};
        return;
    }

    if constexpr (FAM == RDNA4_MOE_FAM_SUB64_CSP) {
        if (!is_fine) {
            va_g = *ptr_add_g_u32_masked(va_v2, g * 32u + lane);
            return;
        }
        u32 b_lo = 0u, b_hi = 0u;
        if (eff_sub == 20u) {
            i32x2 va_src = *ptr_add_g_u32_masked(va_v2, (4u + (g >> 1u)) * 32u + (((g & 1u) << 4u) | id16));
            u32 wn = opaque_u32_v((half == 0u) ? (u32)va_src[0] : (u32)va_src[1]);
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {
                b_lo |= ((((wn >> (j * 4u)) & 0xFu) << 4u) << (j * 8u));
                b_hi |= ((((wn >> ((j + 4u) * 4u)) & 0xFu) << 4u) << (j * 8u));
            }
        }
        u32 sp_sl = (eff_sub == 1u) ? 0u : ((eff_sub == 20u) ? 6u : 4u);
        i32x2 va_sp = *ptr_add_g_u32_masked(va_v2, sp_sl * 32u + lane);
        u32 vidx_sp = *ptr_add_g_u32_masked(aux_base_u32, lane);
        i32 src_peer = (i32)((((g >> 1u) << 4u) | id16) << 2u);
        u32 src_va = opaque_u32_v((u32)__builtin_amdgcn_ds_bpermute(src_peer, ((g & 1u) != 0u) ? va_sp[1] : va_sp[0]));
        u32 src_vx = opaque_u32_v((u32)__builtin_amdgcn_ds_bpermute(src_peer, (i32)vidx_sp));
        u32 sel_h = opaque_u32_v(((g & 1u) != 0u) ? (src_vx >> 16u) : (src_vx & 0xFFFFu));
        u32 pay16 = opaque_u32_v((half == 0u) ? (src_va & 0xFFFFu) : (src_va >> 16u));
        u32 sel8 = opaque_u32_v((half == 0u) ? (sel_h & 0xFFu) : (sel_h >> 8u));
        bool is_nvfp4_sp = (eff_sub == 1u && s_edt == LSI4_GPU_DTYPE_NVFP4);
        sign_w = (eff_sub == 20u) ? 0u : 1u;
        #pragma unroll
        for (u32 qs = 0u; qs < 2u; ++qs) {
            u32 pb = opaque_u32_v((pay16 >> (qs * 8u)) & 0xFFu);
            u32 sl = opaque_u32_v((sel8 >> (qs * 4u)) & 0xFu);
            u32 l0 = sl & 3u, l1 = (sl >> 2u) & 3u, qw = 0u;
            if (l0 != l1) {
                u32 n0 = pb & 0xFu, n1 = (pb >> 4u) & 0xFu;
                u32 v0b = is_nvfp4_sp ? ((u32)decode_e2m1_twice_i32(n0) & 0xFFu)
                        : ((eff_sub == 9u) ? (((u32)sign_extend_i4(n0) << 4u) & 0xFFu)
                        : ((eff_sub == 20u) ? n0 : ((u32)sign_extend_i4(n0) & 0xFFu)));
                u32 v1b = is_nvfp4_sp ? ((u32)decode_e2m1_twice_i32(n1) & 0xFFu)
                        : ((eff_sub == 9u) ? (((u32)sign_extend_i4(n1) << 4u) & 0xFFu)
                        : ((eff_sub == 20u) ? n1 : ((u32)sign_extend_i4(n1) & 0xFFu)));
                qw = (v0b << (l0 * 8u)) | (v1b << (l1 * 8u));
            }
            if (qs == 0u) b_lo |= qw; else b_hi |= qw;
        }
        va_g = {(i32)b_lo, (i32)b_hi};
    }
}

template <bool USE_U128, bool UNROLL_R = true>
static __attribute__((always_inline)) void accum_moe_horner_limb_rdna4(
    __attribute__((address_space(3))) const Rdna4McSpecLds<true, USE_U128>& lds,
    CGPtr<u32> act_gmem,
    bool use_coop_lds,
    u32 id16,
    u32 g,
    u32 half,
    bool tok_valid,
    bool skip_b1,
    bool b0_any,
    u32 sign_w,
    i32x2 va_g,
    MoeDot8& dot_a,
    u32& rem_lo4,
    u32& rem_hi4
) {
    i32x8 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
    i32x2 vb2 = tok_valid ? load_moe_act_iu8_pair_g_rdna4<USE_U128>(lds, act_gmem, use_coop_lds, id16, g, half, 0u) : (i32x2){0, 0};
    i32x8 c_hi = (sign_w != 0u)
        ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_g, 1, vb2, z8, 0)
        : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_g, 1, vb2, z8, 0);
    {
        i32 c0 = c_hi[0], c1 = c_hi[1], c2 = c_hi[2], c3 = c_hi[3];
        i32 c4 = c_hi[4], c5 = c_hi[5], c6 = c_hi[6], c7 = c_hi[7];
        #pragma clang loop unroll_count(UNROLL_R ? 8 : 1)
        for (u32 r = 0u; r < 8u; ++r) {
            i64 nxt = dot_a.d0 + shl_i64_safe((i64)c0, 8u);
            dot_a.d0 = dot_a.d1; dot_a.d1 = dot_a.d2; dot_a.d2 = dot_a.d3; dot_a.d3 = dot_a.d4;
            dot_a.d4 = dot_a.d5; dot_a.d5 = dot_a.d6; dot_a.d6 = dot_a.d7; dot_a.d7 = nxt;
            c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = c5; c5 = c6; c6 = c7;
        }
    }
    u32 ul_end = b0_any ? 2u : (skip_b1 ? 0u : 1u);
    #pragma clang loop unroll(disable)
    for (u32 ul = (skip_b1 ? 1u : 0u); ul < ul_end; ++ul) {
        i32x2 vbu = {0, 0};
        if (tok_valid) {
            vbu = (ul == 0u)
                ? load_moe_act_iu8_pair_g_rdna4<USE_U128>(lds, act_gmem, use_coop_lds, id16, g, half, 1u)
                : ((CGPtr<i32x2>)ptr_add_g_u32_masked(act_gmem, LSI4_RDNA4_ACT_IU8_B0_OFF))[g * 2u + half];
        }
        i32x8 c_u = (sign_w != 0u)
            ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, va_g, 0, vbu, z8, 0)
            : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(0, va_g, 0, vbu, z8, 0);
        i32 c0 = c_u[0], c1 = c_u[1], c2 = c_u[2], c3 = c_u[3];
        i32 c4 = c_u[4], c5 = c_u[5], c6 = c_u[6], c7 = c_u[7];
        u32 rl = 0u, rh = 0u;
        #pragma clang loop unroll_count(UNROLL_R ? 8 : 1)
        for (u32 r = 0u; r < 8u; ++r) {
            i64 add_v = (i64)c0;
            u32 l_rem = 0u;
            if (ul != 0u) {
                i32 l_quo = 0;
                split_i32_divmod256_rdna4(c0, l_quo, l_rem);
                add_v = (i64)l_quo;
            }
            i64 nxt = dot_a.d0 + add_v;
            dot_a.d0 = dot_a.d1; dot_a.d1 = dot_a.d2; dot_a.d2 = dot_a.d3; dot_a.d3 = dot_a.d4;
            dot_a.d4 = dot_a.d5; dot_a.d5 = dot_a.d6; dot_a.d6 = dot_a.d7; dot_a.d7 = nxt;
            c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = c5; c5 = c6; c6 = c7;
            if (ul != 0u) {
                rl = (rl >> 8u) | ((rh & 0xFFu) << 24u);
                rh = (rh >> 8u) | (l_rem << 24u);
            }
        }
        if (ul != 0u) {
            rem_lo4 |= rl;
            rem_hi4 |= rh;
        }
    }
}

// ============================================================================
// 3. K-Step Sticky-Integer Mergers & Integer Family Tile K-Loop
// ============================================================================

template <bool USE_U128, bool HAS_TILE_SCALE, bool HAS_SUB64_COMP>
static __attribute__((always_inline)) void merge_moe_down_step_lds_acc_g_rdna4(
    __attribute__((address_space(3))) Rdna4McSpecLds<true, USE_U128>& lds,
    CGPtr<u32> mc_plan_u32,
    u32 tid,
    u32 r_beg,
    const MoeDot8& dot_a,
    u32 rem_lo4,
    u32 rem_hi4,
    bool b0_any,
    bool tok_valid,
    bool sx_zero,
    i32 sx16_exp,
    i32 base_shift,
    CGPtr<u32> sc_base_u32,
    u32 scale_fmt,
    u32 subfmt_id,
    u32 native_dtype,
    u32 sc_slot,
    bool sub64_comp_rt,
    u32 kg16,
    i32 sum_q_g,
    i32 unit_q_exp,
    u32 tile_m,
    u32 half,
    u32 M,
    u32 K,
    bool u4_shift8_adj
) {
    bool do_sub64 = HAS_SUB64_COMP && sub64_comp_rt;
    u32 comp_sc_cols = 1u;
    u32 s_mode = 0u, s_dt = 0u, z_dt = 0u, gs = 16u, bn = 16u, g_col = 0u;
    bool gptq_p1 = false, use_qz_w8 = false;
    u32 s_safe_kg = __builtin_amdgcn_readfirstlane((kg16 < K) ? kg16 : 0u);
    u32 num_blks16 = __builtin_amdgcn_readfirstlane((K + 15u) >> 4u);
    u32 s_kg_div_gs = 0u;

    if constexpr (HAS_SUB64_COMP) {
        if (do_sub64) {
            CGPtr<u32> mp_mg = mc_plan_u32;
            asm volatile("" : "+s"(mp_mg) :: "memory");
            CGPtr<u32> comp_gi_u32 = load_desc_ptr_g_u32_v3(mp_mg, 6u);
            u32 comp_cfg0 = __builtin_amdgcn_readfirstlane(mp_mg[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
            u32 comp_gs_pk = __builtin_amdgcn_readfirstlane(mp_mg[LSI4_MC_WORD_GROUP_SIZE_PACKED]);
            comp_sc_cols = __builtin_amdgcn_readfirstlane(mp_mg[LSI4_MC_WORD_SCALE_COLS]);
            bool g_idx_per_g16 = (__builtin_amdgcn_readfirstlane(mp_mg[LSI4_MC_WORD_STATIC_FLAGS]) & LSI4_MC_STATIC_GIDX_PER_G16) != 0u;
            s_mode = (comp_cfg0 >> 16u) & 0xFFu;
            s_dt = comp_cfg0 & 0xFFu;
            z_dt = (comp_cfg0 >> 8u) & 0xFFu;
            gptq_p1 = ((comp_cfg0 >> 24u) & 1u) != 0u;
            gs = comp_gs_pk & 0xFFFFu;
            if (gs == 0u) gs = 16u;
            bn = comp_gs_pk >> 16u;
            if (bn == 0u) bn = gs;
            s_kg_div_gs = (s_mode == LSI4_GPU_COMP_SCALE_BLOCK2D_INV || (comp_gi_u32 == nullptr && (s_mode == LSI4_GPU_COMP_SCALE_GROUP_ROWMAJ || s_mode == LSI4_GPU_COMP_SCALE_GROUP_KMAJ)))
                ? div_u32_pure_int(s_safe_kg, gs)
                : 0u;
            g_col = (comp_gi_u32 != nullptr)
                ? __builtin_amdgcn_readfirstlane(g_idx_per_g16 ? comp_gi_u32[s_safe_kg >> 4u] : comp_gi_u32[s_safe_kg])
                : s_kg_div_gs;
            use_qz_w8 = z_dt != 0u
                && (s_mode == LSI4_GPU_COMP_SCALE_GROUP_KMAJ || gptq_p1)
                && ((tile_m * 16u + half * 8u) < M);
        }
    } else {
        (void)mc_plan_u32;
    }

    constexpr u32 R_CNT = USE_U128 ? 2u : 4u;
    #pragma clang loop unroll(disable)
    for (u32 r_loc = 0u; r_loc < R_CNT; ++r_loc) {
        u32 r = r_beg + r_loc;
        u32 r16 = half * 8u + r;
        u32 rm = tile_m * 16u + r16;
        if constexpr (HAS_SUB64_COMP) {
            if (do_sub64 && (rm >= M || kg16 >= K)) {
                continue;
            }
        }
        i64 dot_r = select_moe_dot8_elem_rdna4(dot_a, r);
        u32 rem_r = (r < 4u) ? ((rem_lo4 >> (r * 8u)) & 0xFFu) : ((rem_hi4 >> ((r - 4u) * 8u)) & 0xFFu);

        if constexpr (USE_U128) {
            StickySuperAccI128 dg = (!tok_valid || sx_zero)
                ? sticky_superacc_i128_zero()
                : horner_i64_rem8_to_u128_rdna4(dot_r, rem_r, b0_any, sx16_exp, base_shift);
            if constexpr (HAS_TILE_SCALE) {
                if ((dg.hi | dg.lo) != 0ULL && scale_fmt != LSI4_GPU_TILE_SCALE_NONE) {
                    if (scale_fmt == LSI4_GPU_TILE_SCALE_EXP8_16) {
                        u32 e_top = (sc_base_u32[r16 >> 2u] >> ((r16 & 3u) << 3u)) & 0xFFu;
                        if (e_top == 0u) {
                            dg = sticky_superacc_i128_zero();
                        } else {
                            dg.exp2 += (i32)e_top - exp8_16_bias_for_subfmt_rdna4(subfmt_id, native_dtype);
                        }
                    } else if constexpr (!HAS_SUB64_COMP) {
                        dg = scale_u128_f32_bits_compact(dg, load_tile_scale_bits_g_at_rdna4(sc_base_u32, scale_fmt, r16, sc_slot));
                    }
                }
            }
            if constexpr (HAS_SUB64_COMP) {
                #pragma clang loop unroll(disable)
                for (u32 sub_op = 0u; sub_op < 2u; ++sub_op) {
                    u32 sc_b = 0x3F800000u;
                    if (sub_op == 0u) {
                        if constexpr (HAS_TILE_SCALE) {
                            if ((dg.hi | dg.lo) != 0ULL
                                && scale_fmt != LSI4_GPU_TILE_SCALE_NONE
                                && scale_fmt != LSI4_GPU_TILE_SCALE_EXP8_16) {
                                sc_b = load_tile_scale_bits_g_at_rdna4(sc_base_u32, scale_fmt, r16, sc_slot);
                            }
                        }
                    } else {
                        CGPtr<u32> mp_sc = mc_plan_u32;
                        asm volatile("" : "+s"(mp_sc));
                        CGPtr<u32> comp_sc_u32 = load_desc_ptr_g_u32_v3(mp_sc, 2u);
                        if (do_sub64 && comp_sc_u32 != nullptr && s_mode != LSI4_GPU_COMP_SCALE_NONE && (dg.hi | dg.lo) != 0ULL) {
                            u32 s_idx = 0u;
                            if (s_mode == LSI4_GPU_COMP_SCALE_PER_ROW) s_idx = rm;
                            else if (s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16 || s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT4 || s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT5) s_idx = rm * num_blks16 + (s_safe_kg >> 4u);
                            else if (s_mode == LSI4_GPU_COMP_SCALE_BLOCK2D_INV) {
                                u32 rm_h = __builtin_amdgcn_readfirstlane(tile_m * 16u + r);
                                s_idx = div_u32_pure_int(opaque_u32_v(rm_h + (half << 3u)), bn) * comp_sc_cols + s_kg_div_gs;
                            }
                            else if (s_mode == LSI4_GPU_COMP_SCALE_GROUP_ROWMAJ) s_idx = rm * comp_sc_cols + g_col;
                            else if (s_mode == LSI4_GPU_COMP_SCALE_GROUP_KMAJ) s_idx = g_col * M + rm;
                            sc_b = load_moe_aux_f32_bits_rdna4(comp_sc_u32, s_idx, s_dt);
                        }
                    }
                    if (sc_b != 0x3F800000u && (dg.hi | dg.lo) != 0ULL) {
                        dg = scale_u128_f32_bits_compact(dg, sc_b);
                    }
                    StickySuperAccI128 lhs_m = sticky_superacc_i128_zero();
                    bool do_merge = false;
                    if (sub_op == 0u) {
                        if (do_sub64) {
                            CGPtr<u32> mp_qz = mc_plan_u32;
                            asm volatile("" : "+s"(mp_qz));
                            CGPtr<u32> comp_qz_u32 = load_desc_ptr_g_u32_v3(mp_qz, 4u);
                            bool qz_row = use_qz_w8 && comp_qz_u32 != nullptr;
                            if (native_dtype != LSI4_GPU_DTYPE_NVFP4 && (qz_row || (comp_qz_u32 != nullptr && z_dt != 0u) || u4_shift8_adj)) {
                                i32 izp = 0;
                                if (qz_row) {
                                    u32 qz_w8_row = comp_qz_u32[g_col * ((M + 7u) >> 3u) + (tile_m * 2u + half)];
                                    izp = (i32)opaque_u32_v((qz_w8_row >> (r * 4u)) & 0xFu) + (gptq_p1 ? 1 : 0);
                                } else if (comp_qz_u32 != nullptr && z_dt != 0u) {
                                    u32 z_idx = (s_mode == LSI4_GPU_COMP_SCALE_PER_ROW || (s_mode == LSI4_GPU_COMP_SCALE_NONE && comp_sc_cols <= 1u))
                                              ? rm : (rm * comp_sc_cols + g_col);
                                    izp = load_qzero_i32_g_rdna4(comp_qz_u32, z_idx, z_dt);
                                }
                                if (u4_shift8_adj) izp -= 8;
                                lhs_m = sticky_superacc_i128_from_i64(-(i64)izp * (i64)sum_q_g, unit_q_exp);
                                do_merge = ((lhs_m.hi | lhs_m.lo) != 0ULL);
                            }
                        }
                    } else if ((dg.hi | dg.lo) != 0ULL || sc_b == 0u) {
                        u32 cur_s = 0u; i32 cur_e = 0;
                        unpack_u128_se(lds.acc_se[r_loc][tid], cur_s, cur_e);
                        lhs_m = StickySuperAccI128{cur_s, 0u, lds.acc_hi[r_loc][tid], lds.acc_lo[r_loc][tid], cur_e};
                        do_merge = true;
                    }
                    if (do_merge && (sub_op == 0u || (dg.hi | dg.lo) != 0ULL)) {
                        dg = sticky_superacc_i128_merge(lhs_m, dg);
                        if (sub_op == 1u) {
                            lds.acc_lo[r_loc][tid] = dg.lo;
                            lds.acc_hi[r_loc][tid] = dg.hi;
                            lds.acc_se[r_loc][tid] = pack_u128_se(dg.sign, dg.exp2);
                        }
                    }
                }
            } else {
                if ((dg.hi | dg.lo) != 0ULL) {
                    u32 cur_s = 0u; i32 cur_e = 0;
                    unpack_u128_se(lds.acc_se[r_loc][tid], cur_s, cur_e);
                    StickySuperAccI128 cur{cur_s, 0u, lds.acc_hi[r_loc][tid], lds.acc_lo[r_loc][tid], cur_e};
                    StickySuperAccI128 m = sticky_superacc_i128_merge(cur, dg);
                    lds.acc_lo[r_loc][tid] = m.lo;
                    lds.acc_hi[r_loc][tid] = m.hi;
                    lds.acc_se[r_loc][tid] = pack_u128_se(m.sign, m.exp2);
                }
            }
        } else {
            StickyAccI64 dg = (!tok_valid || sx_zero)
                ? sticky_acc_i64_zero()
                : horner_i64_rem8_to_sticky_rdna4(dot_r, rem_r, b0_any, sx16_exp, base_shift);
            if constexpr (HAS_TILE_SCALE) {
                if (dg.acc != 0LL && scale_fmt != LSI4_GPU_TILE_SCALE_NONE) {
                    if (scale_fmt == LSI4_GPU_TILE_SCALE_EXP8_16) {
                        u32 e_top = (sc_base_u32[r16 >> 2u] >> ((r16 & 3u) << 3u)) & 0xFFu;
                        if (e_top == 0u) {
                            dg = sticky_acc_i64_zero();
                        } else {
                            dg.exp2 += (i32)e_top - exp8_16_bias_for_subfmt_rdna4(subfmt_id, native_dtype);
                        }
                    } else if constexpr (!HAS_SUB64_COMP) {
                        dg = scale_sticky_f32_bits_compact(dg, load_tile_scale_bits_g_at_rdna4(sc_base_u32, scale_fmt, r16, sc_slot));
                    }
                }
            }

            if constexpr (HAS_SUB64_COMP) {
                #pragma clang loop unroll(disable)
                for (u32 sub_op = 0u; sub_op < 2u; ++sub_op) {
                    u32 sc_b = 0x3F800000u;
                    StickyAccI64 lhs_m = sticky_acc_i64_zero();
                    bool do_merge = false;
                    if (sub_op == 0u) {
                        if constexpr (HAS_TILE_SCALE) {
                            if (dg.acc != 0LL && scale_fmt != LSI4_GPU_TILE_SCALE_NONE && scale_fmt != LSI4_GPU_TILE_SCALE_EXP8_16) {
                                sc_b = load_tile_scale_bits_g_at_rdna4(sc_base_u32, scale_fmt, r16, sc_slot);
                            }
                        }
                        if (do_sub64) {
                            CGPtr<u32> mp_qz = mc_plan_u32;
                            asm volatile("" : "+s"(mp_qz));
                            CGPtr<u32> comp_qz_u32 = load_desc_ptr_g_u32_v3(mp_qz, 4u);
                            bool qz_row = use_qz_w8 && comp_qz_u32 != nullptr;
                            if (native_dtype != LSI4_GPU_DTYPE_NVFP4 && (qz_row || (comp_qz_u32 != nullptr && z_dt != 0u) || u4_shift8_adj)) {
                                i32 izp = 0;
                                if (qz_row) {
                                    u32 qz_w8_row = comp_qz_u32[g_col * ((M + 7u) >> 3u) + (tile_m * 2u + half)];
                                    izp = (i32)opaque_u32_v((qz_w8_row >> (r * 4u)) & 0xFu) + (gptq_p1 ? 1 : 0);
                                } else if (comp_qz_u32 != nullptr && z_dt != 0u) {
                                    u32 z_idx = (s_mode == LSI4_GPU_COMP_SCALE_PER_ROW || (s_mode == LSI4_GPU_COMP_SCALE_NONE && comp_sc_cols <= 1u))
                                              ? rm : (rm * comp_sc_cols + g_col);
                                    izp = load_qzero_i32_g_rdna4(comp_qz_u32, z_idx, z_dt);
                                }
                                if (u4_shift8_adj) izp -= 8;
                                lhs_m = sticky_acc_i64_from_i64(-(i64)izp * (i64)sum_q_g, unit_q_exp);
                                do_merge = (lhs_m.acc != 0LL);
                            }
                        }
                    } else {
                        CGPtr<u32> mp_sc = mc_plan_u32;
                        asm volatile("" : "+s"(mp_sc));
                        CGPtr<u32> comp_sc_u32 = load_desc_ptr_g_u32_v3(mp_sc, 2u);
                        if (do_sub64 && comp_sc_u32 != nullptr && s_mode != LSI4_GPU_COMP_SCALE_NONE && dg.acc != 0LL) {
                            u32 s_idx = 0u;
                            if (s_mode == LSI4_GPU_COMP_SCALE_PER_ROW) s_idx = rm;
                            else if (s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16 || s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT4 || s_mode == LSI4_GPU_COMP_SCALE_PER_BLK16_ALT5) s_idx = rm * num_blks16 + (s_safe_kg >> 4u);
                            else if (s_mode == LSI4_GPU_COMP_SCALE_BLOCK2D_INV) {
                                u32 rm_h = __builtin_amdgcn_readfirstlane(tile_m * 16u + r);
                                s_idx = div_u32_pure_int(opaque_u32_v(rm_h + (half << 3u)), bn) * comp_sc_cols + s_kg_div_gs;
                            }
                            else if (s_mode == LSI4_GPU_COMP_SCALE_GROUP_ROWMAJ) s_idx = rm * comp_sc_cols + g_col;
                            else if (s_mode == LSI4_GPU_COMP_SCALE_GROUP_KMAJ) s_idx = g_col * M + rm;
                            sc_b = load_moe_aux_f32_bits_rdna4(comp_sc_u32, s_idx, s_dt);
                        }
                        if (dg.acc != 0LL || sc_b == 0u) {
                            lhs_m = StickyAccI64{lds.acc_sig[r_loc][tid], unpack_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u)};
                            do_merge = true;
                        }
                    }
                    if (sc_b != 0x3F800000u && dg.acc != 0LL) {
                        dg = scale_sticky_f32_bits_compact(dg, sc_b);
                    }
                    if (do_merge && (sub_op == 0u || dg.acc != 0LL)) {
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

template <bool USE_U128, bool HAS_TILE_SCALE>
static __attribute__((always_inline)) void merge_moe_fused_k_or_ep_lds_rdna4(
    __attribute__((address_space(3))) Rdna4McSpecLds<true, USE_U128>& lds,
    const __attribute__((address_space(3))) u32* wg_args,
    bool is_ep_iter,
    u32 s_gu,
    u32 tid,
    u32 wave_id,
    u32 id16,
    u32 half,
    u32 r_beg,
    const MoeDot8& dot_a,
    u32 rem_lo4,
    u32 rem_hi4,
    bool b0_any,
    bool tok_valid,
    bool sx_zero,
    i32 sx16_exp,
    i32 base_shift,
    CGPtr<u32> sc_base_u32,
    u32 scale_fmt,
    u32 subfmt_id,
    u32 native_dtype,
    u32 sc_slot
) {
    constexpr u32 R_CNT = USE_U128 ? 2u : 4u;
    #pragma clang loop unroll(disable)
    for (u32 r_loc = 0u; r_loc < R_CNT; ++r_loc) {
        u32 r = r_beg + r_loc;
        u32 r16 = half * 8u + r;
        u32 col_in_64 = wave_id * 16u + r16;
        u32 ep_inter_dim = is_ep_iter ? opaque_u32_v(wg_args[7]) : 0u;
        u32 ep_blk64_inter = is_ep_iter ? opaque_u32_v(wg_args[8]) : 0u;
        u32 rm_local = ep_blk64_inter * 64u + col_in_64;
        if (is_ep_iter && (!tok_valid || rm_local >= ep_inter_dim)) {
            continue;
        }
        i64 dot_r = select_moe_dot8_elem_rdna4(dot_a, r);
        u32 rem_r = (r < 4u) ? ((rem_lo4 >> (r * 8u)) & 0xFFu) : ((rem_hi4 >> ((r - 4u) * 8u)) & 0xFFu);

        u32 row_sc_bits = 0x3F800000u;
        u32 bias_bits = 0u;
        bool has_rsc = false;
        u32 ps_sig32_use = 0x80000000u;
        u32 ps_ef_use = 1u;
        GPtr<u32> ep_inter_ptr = nullptr;
        u32 ep_rec_off = 0u;
        u32 ep_idt = 0u;

        if (is_ep_iter) {
            CGPtr<u32> exp_w = pin_g_ptr_to_vgpr_rdna4(wg_args[0], wg_args[1]);
            CGPtr<u32> pw = exp_w + s_gu * LSI4_MOE_PROJ_U32_WORDS;
            CGPtr<u32> mc_plan_ep = pin_const_g_ptr_rdna4(load_desc_ptr_g_u32_v3(pw, LSI4_MOE_PROJ_MC_PLAN_LO));
            u32 static_flags = opaque_u32_v(mc_plan_ep[LSI4_MC_WORD_STATIC_FLAGS]);
            u32 comp_cfg0 = opaque_u32_v(mc_plan_ep[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
            bool per_row_comp = ((static_flags & LSI4_MC_STATIC_HAS_COMPANION) != 0u)
                && (((comp_cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
                && (((comp_cfg0 >> 8u) & 0xFFu) == 0u);
            CGPtr<u32> row_sc_u32 = per_row_comp ? pin_const_g_ptr_rdna4(load_desc_ptr_g_u32_v3(mc_plan_ep, 2u)) : nullptr;
            CGPtr<u32> bias_u32 = pin_const_g_ptr_rdna4(load_desc_ptr_g_u32_v3(pw, LSI4_MOE_PROJ_BIAS_LO));
            u32 bias_dtype = opaque_u32_v((exp_w[LSI4_MOE_EXP_FLAGS_WORD] >> (8u + s_gu * 8u)) & 0xFFu);
            u32 ep_row_off = opaque_u32_v(pw[LSI4_MOE_PROJ_ROW_OFFSET]);
            has_rsc = (row_sc_u32 != nullptr);
            ps_sig32_use = opaque_u32_v(pw[LSI4_MOE_PROJ_POST_SCALE_SIG24]) << 8u;
            ps_ef_use = opaque_u32_v(pw[LSI4_MOE_PROJ_POST_SCALE_EXP_FLAGS]);
            ep_inter_ptr = pin_mut_g_ptr_to_vgpr_rdna4(wg_args[2], wg_args[3]);
            ep_idt = __builtin_amdgcn_readfirstlane(wg_args[5]);
            u32 ep_route_start = opaque_u32_v(wg_args[9]);
            ep_rec_off = ((ep_route_start + id16) * ((ep_inter_dim + 63u) >> 6u) + ep_blk64_inter) * ACT_TILE_U32_STRIDE;

            #pragma clang loop unroll(disable)
            for (u32 aux_i = 0u; aux_i < 2u; ++aux_i) {
                CGPtr<u32> ap = (aux_i == 0u) ? row_sc_u32 : bias_u32;
                u32 adt = (aux_i == 0u) ? (comp_cfg0 & 0xFFu) : bias_dtype;
                u32 aidx = (aux_i == 0u) ? (ep_row_off + rm_local) : rm_local;
                if (ap != nullptr && (aux_i == 0u || adt != 0u)) {
                    u32 val_b = load_moe_aux_f32_bits_rdna4(ap, aidx, adt);
                    if (aux_i == 0u) row_sc_bits = val_b; else bias_bits = val_b;
                }
            }
        } else if constexpr (HAS_TILE_SCALE) {
            if (scale_fmt != LSI4_GPU_TILE_SCALE_NONE && scale_fmt != LSI4_GPU_TILE_SCALE_EXP8_16) {
                has_rsc = true;
                bool ts_bf16 = (scale_fmt == LSI4_GPU_TILE_SCALE_BF16_16 || (scale_fmt == LSI4_GPU_TILE_SCALE_BF16_PAIR_16 && sc_slot != 2u));
                bool ts_f32  = !ts_bf16 && (scale_fmt == LSI4_GPU_TILE_SCALE_F32_16 || (scale_fmt == LSI4_GPU_TILE_SCALE_F32_AFFINE_16 && sc_slot != 1u));
                bool ts_zero = (scale_fmt == LSI4_GPU_TILE_SCALE_BF16_16 && sc_slot != 0u)
                            || (scale_fmt == LSI4_GPU_TILE_SCALE_F32_16 && sc_slot != 0u)
                            || (!ts_bf16 && !ts_f32);
                if (ts_zero) {
                    row_sc_bits = 0u;
                } else {
                    u32 base_el = ts_bf16 ? ((sc_slot == 1u) ? 16u : 0u) : ((sc_slot == 2u) ? 16u : 0u);
                    row_sc_bits = load_moe_aux_f32_bits_rdna4(
                        sc_base_u32, base_el + r16, ts_bf16 ? LSI4_GPU_DTYPE_BF16 : LSI4_GPU_DTYPE_F32);
                }
            }
        }

        u64 comb_sig56 = 0ULL;
        i32 comb_exp = 0;
        u32 neg_sc = 0u, zero_sc = 0u, nf_sc_bits = 0u;
        combine_post_sig32_and_row_sc_int(
            ps_sig32_use, ps_ef_use, has_rsc, row_sc_bits,
            comb_sig56, comb_exp, neg_sc, zero_sc, nf_sc_bits);

        u32 bmag = bias_bits & 0x7FFFFFFFu;
        bool has_fin_bias = is_ep_iter && (bmag != 0u) && (bmag < 0x7F800000u);

        if constexpr (USE_U128) {
            u32 cur_s = 0u; i32 cur_e = 0;
            unpack_u128_se(lds.acc_se[r_loc][tid], cur_s, cur_e);
            StickySuperAccI128 cur{cur_s, 0u, lds.acc_hi[r_loc][tid], lds.acc_lo[r_loc][tid], cur_e};
            bool cur_nz = ((cur.hi | cur.lo) != 0ULL);

            StickySuperAccI128 to_scale = cur;
            if (!is_ep_iter) {
                to_scale = (!tok_valid || sx_zero)
                    ? sticky_superacc_i128_zero()
                    : horner_i64_rem8_to_u128_rdna4(dot_r, rem_r, b0_any, sx16_exp, base_shift);
                if constexpr (HAS_TILE_SCALE) {
                    if ((to_scale.hi | to_scale.lo) != 0ULL && scale_fmt == LSI4_GPU_TILE_SCALE_EXP8_16) {
                        u32 e_top = (sc_base_u32[r16 >> 2u] >> ((r16 & 3u) << 3u)) & 0xFFu;
                        if (e_top == 0u) {
                            to_scale = sticky_superacc_i128_zero();
                        } else {
                            to_scale.exp2 += (i32)e_top - exp8_16_bias_for_subfmt_rdna4(subfmt_id, native_dtype);
                        }
                    }
                }
            } else {
                (void)subfmt_id; (void)native_dtype;
            }
            StickySuperAccI128 scaled = sticky_superacc_i128_canonicalize(
                apply_int_post_scale_sig56_u128(to_scale, comb_sig56, comb_exp, neg_sc));

            StickySuperAccI128 lhs = is_ep_iter ? scaled : cur;
            StickySuperAccI128 rhs = sticky_superacc_i128_zero();
            if (is_ep_iter) {
                if (has_fin_bias) {
                    StickyAccI64 bt = unpack_ieee_f32_bits_to_sticky_i64(bias_bits);
                    rhs = sticky_superacc_i128_from_i64(bt.acc, bt.exp2);
                }
            } else {
                rhs = scaled;
            }
            bool rhs_nz = ((rhs.hi | rhs.lo) != 0ULL);
            StickySuperAccI128 merged = rhs_nz ? sticky_superacc_i128_merge(lhs, rhs) : lhs;

            if (!is_ep_iter) {
                if (rhs_nz) {
                    lds.acc_hi[r_loc][tid] = merged.hi;
                    lds.acc_lo[r_loc][tid] = merged.lo;
                    lds.acc_se[r_loc][tid] = pack_u128_se(merged.sign, merged.exp2);
                }
            } else {
                u32 cur_b = 0u;
                if (cur_nz && nf_sc_bits != 0u) {
                    u32 pnf = (nf_sc_bits == 0x7FC00000u) ? 0x7FC00000u : (nf_sc_bits ^ ((cur.sign & 1u) << 31u));
                    cur_b = (bmag >= 0x7F800000u)
                        ? ((pnf == 0x7FC00000u || bmag > 0x7F800000u || (pnf ^ bias_bits) == 0x80000000u) ? 0x7FC00000u : pnf)
                        : pnf;
                } else if (bmag >= 0x7F800000u) {
                    cur_b = bias_bits | ((bmag > 0x7F800000u) ? 0x00400000u : 0u);
                } else {
                    cur_b = rne_sticky_i64_to_f32_bits(sticky_superacc_i128_to_sticky_i64(merged));
                }
                GPtr<u32> slot_ptr = ep_inter_ptr + ep_rec_off + col_in_64;
                *slot_ptr = (s_gu == 0u) ? cur_b : eval_swiglu_rounded_f32_bits_rdna4(*slot_ptr, cur_b, ep_idt);
            }
        } else {
            StickyAccI64 cur{lds.acc_sig[r_loc][tid], unpack_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u)};
            bool cur_nz = (cur.acc != 0LL);

            StickyAccI64 to_scale = cur;
            if (!is_ep_iter) {
                to_scale = (!tok_valid || sx_zero)
                    ? sticky_acc_i64_zero()
                    : horner_i64_rem8_to_sticky_rdna4(dot_r, rem_r, b0_any, sx16_exp, base_shift);
                if constexpr (HAS_TILE_SCALE) {
                    if (to_scale.acc != 0LL && scale_fmt == LSI4_GPU_TILE_SCALE_EXP8_16) {
                        u32 e_top = (sc_base_u32[r16 >> 2u] >> ((r16 & 3u) << 3u)) & 0xFFu;
                        if (e_top == 0u) {
                            to_scale = sticky_acc_i64_zero();
                        } else {
                            to_scale.exp2 += (i32)e_top - exp8_16_bias_for_subfmt_rdna4(subfmt_id, native_dtype);
                        }
                    }
                }
            }
            StickyAccI64 scaled = sticky_acc_i64_canonicalize(
                apply_int_post_scale_sig56_sticky_i64(to_scale, comb_sig56, comb_exp, neg_sc));

            StickyAccI64 lhs = is_ep_iter ? scaled : cur;
            StickyAccI64 rhs = is_ep_iter
                ? (has_fin_bias ? unpack_ieee_f32_bits_to_sticky_i64(bias_bits) : sticky_acc_i64_zero())
                : scaled;
            bool rhs_nz = (rhs.acc != 0LL);
            StickyAccI64 merged = rhs_nz ? sticky_acc_i64_merge(lhs, rhs) : lhs;

            if (!is_ep_iter) {
                if (rhs_nz) {
                    lds.acc_sig[r_loc][tid] = merged.acc;
                    lds.acc_exp_pk[r_loc >> 1u][tid] = write_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u, merged.exp2);
                }
            } else {
                u32 cur_b = 0u;
                if (cur_nz && nf_sc_bits != 0u) {
                    u32 cur_sgn = (cur.acc < 0LL) ? 1u : 0u;
                    u32 pnf = (nf_sc_bits == 0x7FC00000u) ? 0x7FC00000u : (nf_sc_bits ^ (cur_sgn << 31u));
                    cur_b = (bmag >= 0x7F800000u)
                        ? ((pnf == 0x7FC00000u || bmag > 0x7F800000u || (pnf ^ bias_bits) == 0x80000000u) ? 0x7FC00000u : pnf)
                        : pnf;
                } else if (bmag >= 0x7F800000u) {
                    cur_b = bias_bits | ((bmag > 0x7F800000u) ? 0x00400000u : 0u);
                } else {
                    cur_b = rne_sticky_i64_to_f32_bits(merged);
                }
                GPtr<u32> slot_ptr = ep_inter_ptr + ep_rec_off + col_in_64;
                *slot_ptr = (s_gu == 0u) ? cur_b : eval_swiglu_rounded_f32_bits_rdna4(*slot_ptr, cur_b, ep_idt);
            }
        }
    }
}

template <u32 FAM, bool ALLOW_RAW_SUB64 = true, bool FUSED_EPILOGUE = false>
static __attribute__((always_inline)) void eval_moe_int_tile_k_loop_rdna4(
    __attribute__((address_space(3))) Rdna4McSpecLds<true, moe_fam_uses_u128_rdna4<FAM>()>& lds,
    CGPtr<u32> planes_u32,
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> act_nat_tiles_u32,
    CGPtr<u32> act_h64_tiles_u32,
    CGPtr<u32> d_sorted_routes_u32,
    u32 route_start,
    u32 route_count,
    bool index_by_tok,
    u32 tile_m,
    bool tile_active,
    u32 M_total,
    u32 K,
    u32 tid,
    u32 wave_id,
    u32 lane,
    u32 r_beg,
    const __attribute__((address_space(3))) u32* wg_args_lds = nullptr,
    u32 fused_gu = 0u
) {
    constexpr bool USE_U128 = moe_fam_uses_u128_rdna4<FAM>();
    constexpr bool IS_RAW_ONLY = (FAM == RDNA4_MOE_FAM_RAW);
    constexpr bool RAW_SUB64 = IS_RAW_ONLY && ALLOW_RAW_SUB64;
    constexpr bool HAS_SUB64 = (RAW_SUB64 || FAM == RDNA4_MOE_FAM_SUB64_COMP || FAM == RDNA4_MOE_FAM_SUB64_CSP);

    zero_rdna4_mc_spec_lds_acc<true, USE_U128>(lds, tid);
    if constexpr (ALLOW_RAW_SUB64) {
        if (mc_plan_u32 == nullptr) {
            return;
        }
    }

    u32 num_b64 = (K + 63u) >> 6u;
    bool use_coop_lds = (act_nat_tiles_u32 == nullptr || act_h64_tiles_u32 == nullptr);
    CGPtr<u32> single_act_src = (act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
    if constexpr (!FUSED_EPILOGUE) {
        if (single_act_src == nullptr) {
            return;
        }
    }

    u32 static_flags = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    u32 native_dtype = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_NATIVE_DTYPE]);
    u32 num_buckets = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
    bool has_companion = (static_flags & LSI4_MC_STATIC_HAS_COMPANION) != 0u;
    u32 comp_cfg0 = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
    bool per_row_comp_only = has_companion
        && (((comp_cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (((comp_cfg0 >> 8u) & 0xFFu) == 0u);
    if constexpr (ALLOW_RAW_SUB64) {
        bool is_raw_plan = (static_flags & LSI4_MC_STATIC_RAW_MODE) != 0u;
        bool actual_sub64 = has_companion && !per_row_comp_only;
        constexpr bool V3_EXPECTS_SUB64 = (FAM == RDNA4_MOE_FAM_SUB64_COMP || FAM == RDNA4_MOE_FAM_SUB64_CSP);
        if (is_raw_plan != IS_RAW_ONLY || (!IS_RAW_ONLY && actual_sub64 != V3_EXPECTS_SUB64)) {
            return;
        }
    }
    bool sub64_comp = HAS_SUB64 && has_companion && !per_row_comp_only;
    bool gptq_k_major = IS_RAW_ONLY && ((static_flags & LSI4_MC_STATIC_GPTQ_K_MAJOR) != 0u);

    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;
    bool tok_valid = (id16 < route_count);
    u32 my_act_row = 0u;
    if (tok_valid) {
        u32 r_pos = route_start + id16;
        my_act_row = index_by_tok ? d_sorted_routes_u32[r_pos * 2u + 0u] : r_pos;
    }

    u32 total_blk_iters = FUSED_EPILOGUE ? (num_b64 + 1u) : num_b64;
    #pragma clang loop unroll(disable)
    for (u32 blk64 = 0u; blk64 < total_blk_iters; ++blk64) {
        bool is_ep_iter = FUSED_EPILOGUE && (blk64 == num_b64);
        if (!is_ep_iter && use_coop_lds) {
            stage_rdna4_moe_act_stride36<USE_U128>(
                lds, single_act_src, d_sorted_routes_u32, route_start, route_count,
                index_by_tok, num_b64, blk64, wave_id, lane);
        }

        if (tile_active && tile_m * 16u < M_total) {
            if constexpr (IS_RAW_ONLY) {
                CGPtr<u32> act_gmem = is_ep_iter ? nullptr : ptr_add_g_u32_masked(act_nat_tiles_u32, (my_act_row * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
                u32 mx_bits = (!is_ep_iter && tok_valid) ? load_moe_act_meta_word_g_rdna4<false>(lds, act_gmem, use_coop_lds, id16, 34u, LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD) : 0u;
                if (is_ep_iter || __builtin_amdgcn_ballot_w32(mx_bits != 0u) != 0u) {
                    u32 act_flags = (!is_ep_iter && tok_valid) ? load_moe_act_meta_word_g_rdna4<false>(lds, act_gmem, use_coop_lds, id16, 35u, LSI4_RDNA4_ACT_FLAGS_WORD) : 0u;
                    bool skip_b1 = !is_ep_iter && (__builtin_amdgcn_ballot_w32(tok_valid && ((act_flags & 8u) == 0u)) == 0u);
                    u32 tier_m = opaque_u32_v((act_flags >> 4u) & 3u);
                    i32 tier_off = (tier_m == LSI4_GPU_PREC_W8A8_I32_I64) ? 8 : ((tier_m == LSI4_GPU_PREC_BFP24_STICKY_I128) ? -8 : 0);
                    u32 r_ld = opaque_u32_v(tile_m * 16u + id16);
                    u32 n_iu8_limbs = (native_dtype == LSI4_GPU_DTYPE_F8_E4M3) ? 3u : 1u;
                    i32 base_shift = (native_dtype == LSI4_GPU_DTYPE_NVFP4) ? -1 : ((native_dtype == LSI4_GPU_DTYPE_F8_E4M3) ? -9 : 0);
                    u32 g_end = is_ep_iter ? 1u : 4u;

                    #pragma clang loop unroll(disable)
                    for (u32 g = 0u; g < g_end; ++g) {
                        MoeDot8 dot_a = zero_moe_dot8_rdna4();
                        u32 rem_lo4 = 0u, rem_hi4 = 0u;
                        bool any_g = is_ep_iter || sub64_comp;
                        bool b0_any = !is_ep_iter && (__builtin_amdgcn_ballot_w32((act_flags & (1u << (8u + g))) != 0u) != 0u);
                        u32 kg16 = blk64 * 64u + g * 16u;

                        if (!is_ep_iter) {
                            #pragma clang loop unroll(disable)
                            for (u32 limb = 0u; limb < n_iu8_limbs; ++limb) {
                                shift_moe_dot8_rem8_rdna4(dot_a, rem_lo4, rem_hi4);
                                bool u4_unsigned = (native_dtype == LSI4_GPU_DTYPE_U4_PACKED && !sub64_comp);
                                u32 sign_w = (native_dtype == LSI4_GPU_DTYPE_U8 || u4_unsigned) ? 0u : ((limb == 0u) ? 1u : 0u);
                                i32x2 va_g = {0, 0};
                                if (r_ld < M_total && kg16 < K) {
                                    if (native_dtype == LSI4_GPU_DTYPE_NVFP4) {
                                        u32 pk8 = *ptr_add_g_u32_masked(planes_u32, r_ld * (K >> 3u) + (blk64 * 4u + g) * 2u + half);
                                        u32 ev4 = pk8 & 0x0F0F0F0Fu, od4 = (pk8 >> 4u) & 0x0F0F0F0Fu;
                                        va_g[0] = unpack_nvfp4_n4_to_2e2m1_i8x4(__builtin_amdgcn_perm(od4, ev4, 0x05010400u));
                                        va_g[1] = unpack_nvfp4_n4_to_2e2m1_i8x4(__builtin_amdgcn_perm(od4, ev4, 0x07030602u));
                                    } else if (native_dtype == LSI4_GPU_DTYPE_I8 || native_dtype == LSI4_GPU_DTYPE_U8) {
                                        va_g = *(CGPtr<i32x2>)ptr_add_g_u32_masked(planes_u32, r_ld * (K >> 2u) + (blk64 * 4u + g) * 4u + half * 2u);
                                    } else if (native_dtype == LSI4_GPU_DTYPE_F8_E4M3) {
                                        CGPtr<u32> rp = ptr_add_g_u32_masked(planes_u32, r_ld * (K >> 2u) + (blk64 * 4u + g) * 4u + half * 2u);
                                        u32 byte_idx = 2u - limb;
                                        i32 cw0 = 0, cw1 = 0;
                                        #pragma unroll
                                        for (u32 wi = 0u; wi < 2u; ++wi) {
                                            u32 fw = rp[wi], cw = 0u;
                                            #pragma unroll
                                            for (u32 jb = 0u; jb < 4u; ++jb) {
                                                u32 bv = (fw >> (jb * 8u)) & 0xFFu;
                                                u32 mag7 = bv & 0x7Fu, exp4 = mag7 >> 3u, nz = (exp4 != 0u) ? 1u : 0u;
                                                i32 u_int = (mag7 == 0x7Fu) ? 0 : (i32)(((mag7 & 7u) | (nz << 3u)) << (exp4 - nz));
                                                i32 z = ((bv & 0x80u) != 0u) ? -u_int : u_int;
                                                cw |= ((((u32)z >> (byte_idx * 8u)) & 0xFFu) << (jb * 8u));
                                            }
                                            if (wi == 0u) cw0 = (i32)cw; else cw1 = (i32)cw;
                                        }
                                        va_g = {cw0, cw1};
                                    } else {
                                        u32 w_off = gptq_k_major
                                            ? (((blk64 * 4u + g) * 2u + half) * M_total + r_ld)
                                            : (r_ld * (K >> 3u) + (blk64 * 4u + g) * 2u + half);
                                        u32 wn = opaque_u32_v(*ptr_add_g_u32_masked(planes_u32, w_off));
                                        u32 b0 = 0u, b1 = 0u;
                                        u32 xor8 = (native_dtype == LSI4_GPU_DTYPE_U4_PACKED && sub64_comp) ? 8u : 0u;
                                        #pragma unroll
                                        for (u32 j = 0u; j < 4u; ++j) {
                                            u32 nl = ((wn >> (j * 4u)) & 0xFu) ^ xor8;
                                            u32 nh = ((wn >> ((j + 4u) * 4u)) & 0xFu) ^ xor8;
                                            u32 vl = u4_unsigned ? nl : ((u32)sign_extend_i4(nl) & 0xFFu);
                                            u32 vh = u4_unsigned ? nh : ((u32)sign_extend_i4(nh) & 0xFFu);
                                            b0 |= (vl << (j * 8u));
                                            b1 |= (vh << (j * 8u));
                                        }
                                        va_g = {(i32)b0, (i32)b1};
                                    }
                                }
                                if (__builtin_amdgcn_ballot_w32((va_g[0] | va_g[1]) != 0) != 0u) {
                                    any_g = true;
                                    accum_moe_horner_limb_rdna4<false>(
                                        lds, act_gmem, use_coop_lds, id16, g, half,
                                        tok_valid, skip_b1, b0_any, sign_w, va_g, dot_a, rem_lo4, rem_hi4);
                                }
                            }
                        }
                        if (any_g) {
                            u32 sx16_g_bits = (!is_ep_iter && tok_valid) ? act_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + g] : 0u;
                            bool sx_zero = false;
                            i32 sx16_exp = is_ep_iter ? 0 : ieee_pow2_bits_to_exp2_int(sx16_g_bits, sx_zero);
                            if constexpr (FUSED_EPILOGUE) {
                                merge_moe_fused_k_or_ep_lds_rdna4<false, false>(
                                    lds, wg_args_lds, is_ep_iter, fused_gu, tid, wave_id, id16, half, r_beg,
                                    dot_a, rem_lo4, rem_hi4, b0_any, tok_valid, sx_zero,
                                    sx16_exp, base_shift, nullptr, 0u, 0u, native_dtype, 0u);
                            } else {
                                i32 unit_q_exp = sx16_exp + tier_off;
                                i32 sum_q_g = (tok_valid && !sx_zero) ? (i32)act_gmem[LSI4_RDNA4_ACT_SUM16_OFF + g] : 0;
                                merge_moe_down_step_lds_acc_g_rdna4<false, false, RAW_SUB64>(
                                    lds, mc_plan_u32, tid, r_beg, dot_a, rem_lo4, rem_hi4, b0_any, tok_valid, sx_zero,
                                    sx16_exp, base_shift, nullptr, 0u, 0u, native_dtype, 0u, RAW_SUB64 && sub64_comp,
                                    kg16, sum_q_g, unit_q_exp, tile_m, half, M_total, K,
                                    RAW_SUB64 && native_dtype == LSI4_GPU_DTYPE_U4_PACKED && sub64_comp);
                            }
                        }
                    }
                }
            } else {
                u32 s_scf = 0u, s_edt = 0u, eff_sub = 7u;
                CGPtr<u32> va_base_u32 = nullptr;
                CGPtr<u32> sc_base_u32 = nullptr;
                CGPtr<u32> aux_base_u32 = nullptr;
                CGPtr<u32> act_gmem = nullptr;
                u32 act_flags = 0u;
                bool skip_b1 = false;
                i32 tier_off = 0;
                bool run_v3_tile = is_ep_iter;

                if (!is_ep_iter) {
                    CGPtr<u32> tile_dir_u32 = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO);
                    u32 tile_id = __builtin_amdgcn_readfirstlane(tile_m * num_b64 + blk64);
                    u32 t_idx = tile_id, bucket_idx = 0u, dir_sub = 7u;
                    if (tile_dir_u32 != nullptr) {
                        t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
                        u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
                        bucket_idx = bmeta & 0xFFu;
                        dir_sub = (bmeta >> 8u) & 0xFFu;
                    }
                    if (dir_sub != LSI4_GPU_TILE_SUBFMT_ZERO
                        && dir_sub != LSI4_GPU_TILE_SUBFMT_FALLBACK_BLOCK64
                        && bucket_idx < num_buckets) {
                        u32 bbase = LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS;
                        u32 cfg4 = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                        u32 cfg5 = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                        u32 raw_sub = cfg4 & 0xFFu;
                        s_scf = (cfg4 >> 8u) & 0xFFu;
                        u32 va_slices = (cfg4 >> 16u) & 0xFFu;
                        u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
                        s_edt = cfg5 & 0xFFu;
                        u32 s_h64 = (cfg5 >> 8u) & 1u;
                        eff_sub = raw_sub;
                        if (match_moe_v3_subfmt_rdna4<FAM>(eff_sub)) {
                            u32 sc_stride = tile_scale_byte_stride(s_scf);
                            u32 p_off = __builtin_amdgcn_readfirstlane(mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF]);
                            va_base_u32  = ptr_add_g_u32_masked(planes_u32, __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u));
                            sc_base_u32  = ptr_add_g_u32_masked(planes_u32, __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u));
                            aux_base_u32 = ptr_add_g_u32_masked(planes_u32, __builtin_amdgcn_readfirstlane((p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u));

                            CGPtr<u32> act_src_buf = (s_h64 != 0u && act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
                            act_gmem = ptr_add_g_u32_masked(act_src_buf, (my_act_row * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
                            u32 mx_bits = tok_valid ? load_moe_act_meta_word_g_rdna4<USE_U128>(lds, act_gmem, use_coop_lds, id16, 34u, LSI4_RDNA4_ACT_MAX_ABS_BITS_WORD) : 0u;
                            if (__builtin_amdgcn_ballot_w32(mx_bits != 0u) != 0u) {
                                act_flags = tok_valid ? load_moe_act_meta_word_g_rdna4<USE_U128>(lds, act_gmem, use_coop_lds, id16, 35u, LSI4_RDNA4_ACT_FLAGS_WORD) : 0u;
                                skip_b1 = (__builtin_amdgcn_ballot_w32(tok_valid && ((act_flags & 8u) == 0u)) == 0u);
                                u32 tier_m = opaque_u32_v((act_flags >> 4u) & 3u);
                                tier_off = (tier_m == LSI4_GPU_PREC_W8A8_I32_I64) ? 8
                                         : ((tier_m == LSI4_GPU_PREC_BFP24_STICKY_I128) ? -8 : 0);
                                run_v3_tile = true;
                            }
                        }
                    }
                }

                if (run_v3_tile) {
                    eff_sub = __builtin_amdgcn_readfirstlane(eff_sub);
                    s_scf   = __builtin_amdgcn_readfirstlane(s_scf);
                    s_edt   = __builtin_amdgcn_readfirstlane(s_edt);

                    u32 n_iu8_limbs = (eff_sub == 17u) ? 4u
                        : ((eff_sub == 13u || eff_sub == 15u) ? 3u
                        : ((eff_sub == 12u || eff_sub == 6u || eff_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT) ? 2u
                        : ((eff_sub == 1u || eff_sub == 5u || eff_sub == 14u) ? 0u : 1u)));
                    bool has_fine = (eff_sub == 1u || eff_sub == 5u || eff_sub == 9u || eff_sub == 10u
                        || eff_sub == 11u || eff_sub == 14u || eff_sub == 15u || eff_sub == 20u);
                    u32 total_l = n_iu8_limbs + (has_fine ? 1u : 0u);
                    constexpr bool CAN_AFFINE_ZP = (FAM == RDNA4_MOE_FAM_DIRECT || FAM == RDNA4_MOE_FAM_DIRECT_FP32);
                    bool has_affine_zp = CAN_AFFINE_ZP
                        && !is_ep_iter && (eff_sub == 13u || eff_sub == 14u) && (s_scf == LSI4_GPU_TILE_SCALE_F32_AFFINE_16);
                    u32 n_sub4_steps = (!is_ep_iter && FAM == RDNA4_MOE_FAM_SPARSE && eff_sub == 4u) ? 2u : 1u;

                    #pragma clang loop unroll(disable)
                    for (u32 st4 = 0u; st4 < n_sub4_steps; ++st4) {
                        u32 cur_n_iu8 = (st4 == 1u) ? 0u : n_iu8_limbs;
                        u32 cur_tot_l = (st4 == 1u) ? 1u : total_l;
                        u32 g_steps = is_ep_iter ? 1u : ((st4 == 0u && has_affine_zp) ? 8u : 4u);

                        #pragma clang loop unroll(disable)
                        for (u32 gs_step = 0u; gs_step < g_steps; ++gs_step) {
                            u32 g = gs_step & 3u;
                            bool is_zp_pass = CAN_AFFINE_ZP && !is_ep_iter && (gs_step >= 4u);
                            MoeDot8 dot_a = zero_moe_dot8_rdna4();
                            u32 rem_lo4 = 0u, rem_hi4 = 0u;
                            bool any_g = is_ep_iter || ((!is_zp_pass) && sub64_comp);
                            bool b0_any = (!is_ep_iter && !is_zp_pass) && (__builtin_amdgcn_ballot_w32((act_flags & (1u << (8u + g))) != 0u) != 0u);
                            u32 kg16 = blk64 * 64u + g * 16u;

                            u32 sx16_g_bits = (!is_ep_iter && tok_valid) ? act_gmem[LSI4_RDNA4_ACT_GROUP_SCALE_X16_OFF + g] : 0u;
                            bool sx_zero = false;
                            i32 sx16_exp = is_ep_iter ? 0 : ieee_pow2_bits_to_exp2_int(sx16_g_bits, sx_zero);
                            i32 unit_q_exp = sx16_exp + tier_off;
                            i32 sum_q_g = (!is_ep_iter && tok_valid && !sx_zero) ? (i32)act_gmem[LSI4_RDNA4_ACT_SUM16_OFF + g] : 0;
                            i32 base_shift = 0;
                            u32 sc_slot = st4;

                            if (!is_ep_iter) {
                                if constexpr (CAN_AFFINE_ZP) {
                                    if (is_zp_pass) {
                                        sc_slot = 2u;
                                        sx16_exp = unit_q_exp;
                                        if (sum_q_g != 0) {
                                            any_g = true;
                                            dot_a = fill_moe_dot8_rdna4((i64)sum_q_g);
                                        }
                                    }
                                }
                                if (!is_zp_pass) {
                                    base_shift = (eff_sub == 8u || (eff_sub == 1u && s_edt == LSI4_GPU_DTYPE_NVFP4)) ? -1
                                               : ((eff_sub == 6u || eff_sub == 9u || eff_sub == 10u || eff_sub == 15u) ? -4 : 0);

                                    #pragma clang loop unroll(disable)
                                    for (u32 limb = 0u; limb < cur_tot_l; ++limb) {
                                        shift_moe_dot8_rem8_rdna4(dot_a, rem_lo4, rem_hi4);

                                        i32x2 va_g = {0, 0};
                                        u32 sign_w = 1u;
                                        if (FAM == RDNA4_MOE_FAM_SUB64_COMP && eff_sub == LSI4_GPU_TILE_SUBFMT_FP8_8OCT_7BIT) {
                                            va_g = unpack_prelim1_fp8_1limb_g_rdna4(va_base_u32, aux_base_u32, g, lane, limb);
                                            sign_w = (limb == 0u) ? 1u : 0u;
                                        } else {
                                            unpack_moe_v3_limb_iu8_rdna4<FAM>(
                                                eff_sub, s_edt, va_base_u32, aux_base_u32,
                                                g, (st4 == 1u) ? 1u : limb, cur_n_iu8, lane, id16, half, va_g, sign_w);
                                        }

                                        if (__builtin_amdgcn_ballot_w32((va_g[0] | va_g[1]) != 0) != 0u) {
                                            any_g = true;
                                            accum_moe_horner_limb_rdna4<USE_U128>(
                                                lds, act_gmem, use_coop_lds, id16, g, half,
                                                tok_valid, skip_b1, b0_any, sign_w, va_g, dot_a, rem_lo4, rem_hi4);
                                        }
                                    }
                                }

                                constexpr bool CAN_SUB2 = (FAM == RDNA4_MOE_FAM_SPARSE || FAM == RDNA4_MOE_FAM_SUB64_COMP);
                                bool u4_sh8_v3 = CAN_SUB2 && (!USE_U128 && !is_zp_pass
                                    && native_dtype == LSI4_GPU_DTYPE_U4_PACKED && eff_sub == 2u && s_scf == 0u);
                                if constexpr (CAN_SUB2 && !HAS_SUB64) {
                                    if (u4_sh8_v3 && tok_valid && !sx_zero) {
                                        i64 add8 = shl_i64_safe((i64)sum_q_g, 3u + (u32)(tier_off + (b0_any ? 8 : 0)));
                                        add_scalar_moe_dot8_rdna4(dot_a, add8);
                                        any_g = true;
                                    }
                                }
                                if constexpr (!FUSED_EPILOGUE) {
                                    if (any_g) {
                                        merge_moe_down_step_lds_acc_g_rdna4<USE_U128, true, HAS_SUB64>(
                                            lds, mc_plan_u32, tid, r_beg, dot_a, rem_lo4, rem_hi4, b0_any, tok_valid, sx_zero,
                                            sx16_exp, base_shift, sc_base_u32, s_scf, eff_sub, native_dtype, sc_slot,
                                            (!is_zp_pass) && sub64_comp, kg16, sum_q_g, unit_q_exp, tile_m, half, M_total, K,
                                            HAS_SUB64 && u4_sh8_v3);
                                    }
                                }
                            }

                            if constexpr (FUSED_EPILOGUE) {
                                if (any_g) {
                                    merge_moe_fused_k_or_ep_lds_rdna4<USE_U128, true>(
                                        lds, wg_args_lds, is_ep_iter, fused_gu, tid, wave_id, id16, half, r_beg,
                                        dot_a, rem_lo4, rem_hi4, b0_any, tok_valid, sx_zero,
                                        sx16_exp, base_shift, sc_base_u32, s_scf, eff_sub, native_dtype, sc_slot);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!is_ep_iter && use_coop_lds) {
            _strict_barrier();
        }
    }
}

// ============================================================================
// 4. Launch 2: Fused Integer Gate + Up + SwiGLU + Intermediate Slicer Kernels
// ============================================================================

template <u32 FAM>
static __attribute__((always_inline)) void run_rdna4_moe_gate_up_swiglu_int_mc(
    __attribute__((address_space(3))) Rdna4MoeGateUpLds<moe_fam_uses_u128_rdna4<FAM>()>& lds,
    CGPtr<Lsi4MoeExpertPtrs> expert_ptrs,
    CGPtr<Lsi4MoeTileWorkItem> d_worklist,
    CGPtr<u32> d_counters_u32,
    CGPtr<u32> d_sorted_routes_u32,
    CGPtr<u32> d_act_nat_tiles_u32,
    CGPtr<u32> d_act_h64_tiles_u32,
    GPtr<u32> d_inter_nat_tiles_u32,
    f32 down_input_scale_inv,
    u32 inter_dim,
    u32 hidden_dim,
    u32 inter_dtype,
    u32 down_prec_flags
) {
    constexpr bool USE_U128 = moe_fam_uses_u128_rdna4<FAM>();

    u32 tile_z = __builtin_amdgcn_workgroup_id_z();
    u32 active_tiles = __builtin_amdgcn_readfirstlane(d_counters_u32[0]);
    if (tile_z >= active_tiles || d_inter_nat_tiles_u32 == nullptr || inter_dim == 0u) {
        return;
    }

    CGPtr<u32> wl_u32 = ((CGPtr<u32>)d_worklist) + tile_z * 4u;
    u32 eid = __builtin_amdgcn_readfirstlane(wl_u32[0]);
    u32 route_start = __builtin_amdgcn_readfirstlane(wl_u32[1]);
    u32 route_count = __builtin_amdgcn_readfirstlane(wl_u32[2]);
    CGPtr<u32> exp_w_init = ((CGPtr<u32>)expert_ptrs) + eid * LSI4_MOE_EXPERT_U32_WORDS;

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 lane = tid & 31u;
    u32 blk64_inter = __builtin_amdgcn_workgroup_id_x();
    u32 num_b64_inter = (inter_dim + 63u) >> 6u;

    if (tid == 0u) {
        u64 e64 = (u64)exp_w_init;
        u64 i64p = (u64)d_inter_nat_tiles_u32;
        lds.k.wg_args[0] = (u32)e64;
        lds.k.wg_args[1] = (u32)(e64 >> 32u);
        lds.k.wg_args[2] = (u32)i64p;
        lds.k.wg_args[3] = (u32)(i64p >> 32u);
        lds.k.wg_args[4] = f32_to_u32_bits(down_input_scale_inv);
        lds.k.wg_args[5] = inter_dtype;
        lds.k.wg_args[6] = down_prec_flags;
        lds.k.wg_args[7] = inter_dim;
        lds.k.wg_args[8] = blk64_inter;
        lds.k.wg_args[9] = route_start;
    }
    _strict_barrier();

    constexpr u32 N_RGRP = USE_U128 ? 4u : 2u;
    constexpr u32 R_STEP = USE_U128 ? 2u : 4u;
    d_sorted_routes_u32 = pin_const_g_ptr_rdna4(d_sorted_routes_u32);

    #pragma clang loop unroll(disable)
    for (u32 gu = 0u; gu < 2u; ++gu) {
        u32 s_gu = __builtin_amdgcn_readfirstlane(gu);
        CGPtr<u32> exp_w_k = uniform_const_g_ptr_u32_rdna4(lds.k.wg_args[0], lds.k.wg_args[1]);
        CGPtr<u32> pw_k = uniform_g_ptr_u32_rdna4(exp_w_k + s_gu * LSI4_MOE_PROJ_U32_WORDS);
        CGPtr<u32> planes_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_k, LSI4_MOE_PROJ_PLANES_LO));
        CGPtr<u32> mc_plan_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_k, LSI4_MOE_PROJ_MC_PLAN_LO));
        u32 row_off = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_ROW_OFFSET]);
        u32 M_total = __builtin_amdgcn_readfirstlane(pw_k[LSI4_MOE_PROJ_M_TOTAL_ROWS]);
        u32 col64_base = blk64_inter * 64u + wave_id * 16u;
        u32 tile_m = ((row_off + col64_base) >> 4u);
        bool tile_active = (col64_base < inter_dim) && (tile_m * 16u < M_total);

        #pragma clang loop unroll(disable)
        for (u32 r_grp = 0u; r_grp < N_RGRP; ++r_grp) {
            u32 r_beg = r_grp * R_STEP;
            eval_moe_int_tile_k_loop_rdna4<FAM, false, true>(
                lds.k.mc, planes_u32, mc_plan_u32, d_act_nat_tiles_u32, d_act_h64_tiles_u32,
                d_sorted_routes_u32, route_start, route_count, true,
                tile_m, tile_active, M_total, hidden_dim, tid, wave_id, lane, r_beg,
                lds.k.wg_args, s_gu);
            _strict_barrier();
        }
        asm volatile("s_wait_storecnt 0" ::: "memory");
        _strict_barrier();
    }

    GPtr<u32> s_inter_nat = uniform_mut_g_ptr_u32_rdna4(lds.k.wg_args[2], lds.k.wg_args[3]);
    u32 s_dinv_bits = __builtin_amdgcn_readfirstlane(lds.k.wg_args[4]);
    u32 s_idt = __builtin_amdgcn_readfirstlane(lds.k.wg_args[5]);
    u32 s_idt_raw = s_idt & 0xFFu;
    u32 s_dpf = __builtin_amdgcn_readfirstlane(lds.k.wg_args[6]);
    _strict_barrier();

    bool scale_is_unit = (s_dinv_bits == 0x3F800000u);
    i32 base_qmin = scale_is_unit
        ? ((s_idt_raw == LSI4_GPU_DTYPE_BF16) ? -133 : ((s_idt_raw == LSI4_GPU_DTYPE_F16) ? -24 : -149))
        : -149;
    u32 inter_tier = (s_idt_raw == LSI4_GPU_DTYPE_F32 || s_idt_raw == LSI4_GPU_DTYPE_F16 || (s_dpf & 1u) != 0u)
        ? LSI4_GPU_PREC_BFP24_STICKY_I128
        : LSI4_GPU_PREC_BFP16_STICKY_I64;

    __attribute__((address_space(3))) i32* s_q24 = lds.s_q24_inter[wave_id];
    u32 k0 = blk64_inter * 64u + lane;
    u32 k1 = k0 + 32u;

    #pragma clang loop unroll(disable)
    for (u32 sub_t = 0u; sub_t < 4u; ++sub_t) {
        u32 tok_loc = wave_id * 4u + sub_t;
        if (tok_loc >= route_count) {
            break;
        }
        u32 r_pos = route_start + tok_loc;
        GPtr<u32> rec_ptr = s_inter_nat + (r_pos * num_b64_inter + blk64_inter) * ACT_TILE_U32_STRIDE;
        u32 b0_f32 = (k0 < inter_dim) ? rec_ptr[lane] : 0u;
        u32 b1_f32 = (k1 < inter_dim) ? rec_ptr[lane + 32u] : 0u;
        asm volatile("s_wait_loadcnt 0" ::: "memory");
        pack_moe_swiglu_inter_iu8_tile_rdna4(rec_ptr, b0_f32, b1_f32, lane, inter_tier, base_qmin, s_dinv_bits, s_q24);
        _wave32_lds_fence();
    }
}

#define DEFINE_RDNA4_MOE_INT_GATE_UP_KERNEL(NAME, FAM) \
/* Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_rdna4_moe_gate_up_swiglu_int_mc. */ \
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128))) \
void NAME( \
    CGPtr<Lsi4MoeExpertPtrs> __restrict__ ep, CGPtr<Lsi4MoeTileWorkItem> __restrict__ wl, \
    CGPtr<u32> __restrict__ cnt, CGPtr<u32> __restrict__ sr, \
    CGPtr<u32> __restrict__ an, CGPtr<u32> __restrict__ ah, \
    GPtr<u32> __restrict__ in_nat, \
    f32 d_inv, u32 inter_d, u32 hid_d, u32 inter_dt, u32 d_pf \
) { \
    __lds Rdna4MoeGateUpLds<moe_fam_uses_u128_rdna4<FAM>()> lds; \
    run_rdna4_moe_gate_up_swiglu_int_mc<FAM>(lds, ep, wl, cnt, sr, an, ah, in_nat, d_inv, inter_d, hid_d, inter_dt, d_pf); \
}

DEFINE_RDNA4_MOE_INT_GATE_UP_KERNEL(lsi4_rdna4_moe_gate_up_swiglu_raw_mc,         RDNA4_MOE_FAM_RAW)
DEFINE_RDNA4_MOE_INT_GATE_UP_KERNEL(lsi4_rdna4_moe_gate_up_swiglu_direct_mc,      RDNA4_MOE_FAM_DIRECT)
DEFINE_RDNA4_MOE_INT_GATE_UP_KERNEL(lsi4_rdna4_moe_gate_up_swiglu_direct_fp32_mc, RDNA4_MOE_FAM_DIRECT_FP32)
DEFINE_RDNA4_MOE_INT_GATE_UP_KERNEL(lsi4_rdna4_moe_gate_up_swiglu_sparse_mc,      RDNA4_MOE_FAM_SPARSE)
DEFINE_RDNA4_MOE_INT_GATE_UP_KERNEL(lsi4_rdna4_moe_gate_up_swiglu_spi8_mc,        RDNA4_MOE_FAM_SPI8)

#undef DEFINE_RDNA4_MOE_INT_GATE_UP_KERNEL

// ============================================================================
// 5. Launch 3: Grouped Integer Down-Projection / Single-Projection Kernels
// ============================================================================

template <u32 FAM>
static __attribute__((always_inline)) void run_rdna4_moe_grouped_down_int_mc(
    __attribute__((address_space(3))) Rdna4McSpecLds<true, moe_fam_uses_u128_rdna4<FAM>()>& lds,
    CGPtr<Lsi4MoeExpertPtrs> expert_ptrs,
    CGPtr<Lsi4MoeTileWorkItem> d_worklist,
    CGPtr<u32> d_counters_u32,
    CGPtr<u32> d_sorted_routes_u32,
    CGPtr<u32> d_act_nat_tiles_u32,
    CGPtr<u32> d_act_h64_tiles_u32,
    GPtr<u32> d_route_sticky_out_u32,
    u32 out_dim,
    u32 k_dim,
    u32 down_flags
) {
    constexpr bool USE_U128 = moe_fam_uses_u128_rdna4<FAM>();

    u32 tile_z = __builtin_amdgcn_workgroup_id_z();
    u32 active_tiles = __builtin_amdgcn_readfirstlane(d_counters_u32[0]);
    if (tile_z >= active_tiles || out_dim == 0u) {
        return;
    }

    CGPtr<u32> wl_u32 = ((CGPtr<u32>)d_worklist) + tile_z * 4u;
    u32 eid = __builtin_amdgcn_readfirstlane(wl_u32[0]);
    u32 route_start = __builtin_amdgcn_readfirstlane(wl_u32[1]);
    u32 route_count = __builtin_amdgcn_readfirstlane(wl_u32[2]);

    u32 sel_code = (down_flags >> LSI4_MOE_DOWN_PROJ_SEL_SHIFT) & 3u;
    u32 proj_idx = (sel_code == 1u) ? 0u : ((sel_code == 2u) ? 1u : 2u);
    CGPtr<u32> exp_table_u32 = (CGPtr<u32>)expert_ptrs;
    CGPtr<u32> pw_d = uniform_g_ptr_u32_rdna4(exp_table_u32 + eid * LSI4_MOE_EXPERT_U32_WORDS + proj_idx * LSI4_MOE_PROJ_U32_WORDS);
    CGPtr<u32> planes_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_d, LSI4_MOE_PROJ_PLANES_LO));
    CGPtr<u32> mc_plan_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(pw_d, LSI4_MOE_PROJ_MC_PLAN_LO));
    u32 row_off = __builtin_amdgcn_readfirstlane(pw_d[LSI4_MOE_PROJ_ROW_OFFSET]);
    u32 M_total = __builtin_amdgcn_readfirstlane(pw_d[LSI4_MOE_PROJ_M_TOTAL_ROWS]);

    u32 v_out_lo  = opaque_u32_v((u32)(u64)d_route_sticky_out_u32);
    u32 v_out_hi  = opaque_u32_v((u32)((u64)d_route_sticky_out_u32 >> 32u));
    u32 v_out_dim = opaque_u32_v(out_dim);
    u32 v_fl      = opaque_u32_v(down_flags);
    u32 v_row_off = opaque_u32_v(row_off);

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 lane = tid & 31u;
    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;

    u32 tm_first = row_off >> 4u;
    u32 tm_last = (row_off + out_dim - 1u) >> 4u;
    u32 tile_m = tm_first + __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    bool tile_active = (tile_m <= tm_last) && (tile_m * 16u < M_total);
    bool index_by_tok = (down_flags & LSI4_MOE_DOWN_ACT_INDEXED_BY_TOKEN) != 0u;
    u32 r_slot = (id16 < route_count) ? d_sorted_routes_u32[(route_start + id16) * 2u + 1u] : 0u;
    if constexpr (FAM == RDNA4_MOE_FAM_SUB64_COMP || FAM == RDNA4_MOE_FAM_SUB64_CSP) {
        d_sorted_routes_u32 = pin_const_g_ptr_rdna4(d_sorted_routes_u32);
        d_act_nat_tiles_u32 = pin_const_g_ptr_rdna4(d_act_nat_tiles_u32);
        d_act_h64_tiles_u32 = pin_const_g_ptr_rdna4(d_act_h64_tiles_u32);
    }

    constexpr u32 N_RGRP = USE_U128 ? 4u : 2u;
    constexpr u32 R_STEP = USE_U128 ? 2u : 4u;

    #pragma clang loop unroll(disable)
    for (u32 r_grp = 0u; r_grp < N_RGRP; ++r_grp) {
        u32 r_beg = r_grp * R_STEP;
        eval_moe_int_tile_k_loop_rdna4<FAM>(
            lds, planes_u32, mc_plan_u32, d_act_nat_tiles_u32, d_act_h64_tiles_u32,
            d_sorted_routes_u32, route_start, route_count, index_by_tok,
            tile_m, tile_active, M_total, k_dim, tid, wave_id, lane, r_beg);

        if (tile_active && id16 < route_count) {
            GPtr<u32> s_rout = uniform_mut_g_ptr_u32_rdna4(v_out_lo, v_out_hi);
            u32 s_odim = __builtin_amdgcn_readfirstlane(v_out_dim);
            u32 s_fl = __builtin_amdgcn_readfirstlane(v_fl);
            u32 s_roff = __builtin_amdgcn_readfirstlane(v_row_off);
            bool acc_partial = (s_fl & LSI4_MOE_DOWN_ACCUMULATE_PARTIAL) != 0u;
            bool part_u128 = USE_U128 || ((s_fl & LSI4_MC_CALL_SPLITK_U128) != 0u);

            #pragma clang loop unroll(disable)
            for (u32 r_loc = 0u; r_loc < R_STEP; ++r_loc) {
                u32 r16 = half * 8u + r_beg + r_loc;
                u32 rg = tile_m * 16u + r16;
                if (rg < s_roff || rg >= s_roff + s_odim) {
                    continue;
                }
                u32 dst_idx = r_slot * s_odim + (rg - s_roff);
                if constexpr (USE_U128) {
                    u32 cs = 0u; i32 ce = 0;
                    unpack_u128_se(lds.acc_se[r_loc][tid], cs, ce);
                    StickySuperAccI128 v128{cs, 0u, lds.acc_hi[r_loc][tid], lds.acc_lo[r_loc][tid], ce};
                    if (acc_partial) {
                        StickySplitKPartU128 prev = ((CGPtr<StickySplitKPartU128>)s_rout)[dst_idx];
                        v128 = sticky_superacc_i128_merge(StickySuperAccI128{prev.sign & 1u, 0u, prev.hi, prev.lo, prev.exp2}, v128);
                    }
                    ((GPtr<StickySplitKPartU128>)s_rout)[dst_idx] =
                        StickySplitKPartU128{v128.hi, v128.lo, v128.exp2, v128.sign & 1u, 0u, 0u};
                } else {
                    StickyAccI64 v64{lds.acc_sig[r_loc][tid], unpack_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u)};
                    if (part_u128) {
                        StickySuperAccI128 v128 = sticky_superacc_i128_from_i64(v64.acc, v64.exp2);
                        if (acc_partial) {
                            StickySplitKPartU128 prev = ((CGPtr<StickySplitKPartU128>)s_rout)[dst_idx];
                            v128 = sticky_superacc_i128_merge(StickySuperAccI128{prev.sign & 1u, 0u, prev.hi, prev.lo, prev.exp2}, v128);
                        }
                        ((GPtr<StickySplitKPartU128>)s_rout)[dst_idx] =
                            StickySplitKPartU128{v128.hi, v128.lo, v128.exp2, v128.sign & 1u, 0u, 0u};
                    } else {
                        if (acc_partial) {
                            StickySplitKPartI64 prev = ((CGPtr<StickySplitKPartI64>)s_rout)[dst_idx];
                            v64 = sticky_acc_i64_merge(StickyAccI64{prev.acc, prev.exp2}, v64);
                        }
                        ((GPtr<StickySplitKPartI64>)s_rout)[dst_idx] =
                            StickySplitKPartI64{v64.acc, v64.exp2, 0u};
                    }
                }
            }
        }
    }
}

#define DEFINE_RDNA4_MOE_INT_DOWN_KERNEL(NAME, FAM) \
/* Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_rdna4_moe_grouped_down_int_mc. */ \
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128))) \
void NAME( \
    CGPtr<Lsi4MoeExpertPtrs> __restrict__ ep, CGPtr<Lsi4MoeTileWorkItem> __restrict__ wl, \
    CGPtr<u32> __restrict__ cnt, CGPtr<u32> __restrict__ sr, \
    CGPtr<u32> __restrict__ an, CGPtr<u32> __restrict__ ah, \
    GPtr<u32> __restrict__ r_out, u32 out_d, u32 k_d, u32 fl \
) { \
    __lds Rdna4McSpecLds<true, moe_fam_uses_u128_rdna4<FAM>()> lds; \
    run_rdna4_moe_grouped_down_int_mc<FAM>(lds, ep, wl, cnt, sr, an, ah, r_out, out_d, k_d, fl); \
}

DEFINE_RDNA4_MOE_INT_DOWN_KERNEL(lsi4_rdna4_moe_grouped_down_raw_mc,         RDNA4_MOE_FAM_RAW)
DEFINE_RDNA4_MOE_INT_DOWN_KERNEL(lsi4_rdna4_moe_grouped_down_direct_mc,      RDNA4_MOE_FAM_DIRECT)
DEFINE_RDNA4_MOE_INT_DOWN_KERNEL(lsi4_rdna4_moe_grouped_down_direct_fp32_mc, RDNA4_MOE_FAM_DIRECT_FP32)
DEFINE_RDNA4_MOE_INT_DOWN_KERNEL(lsi4_rdna4_moe_grouped_down_sparse_mc,      RDNA4_MOE_FAM_SPARSE)
DEFINE_RDNA4_MOE_INT_DOWN_KERNEL(lsi4_rdna4_moe_grouped_down_spi8_mc,        RDNA4_MOE_FAM_SPI8)
DEFINE_RDNA4_MOE_INT_DOWN_KERNEL(lsi4_rdna4_moe_grouped_down_comp_mc,        RDNA4_MOE_FAM_SUB64_COMP)
DEFINE_RDNA4_MOE_INT_DOWN_KERNEL(lsi4_rdna4_moe_grouped_down_csp_mc,         RDNA4_MOE_FAM_SUB64_CSP)

#undef DEFINE_RDNA4_MOE_INT_DOWN_KERNEL
