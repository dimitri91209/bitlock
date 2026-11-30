// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/gemv/gemv_fp16_fast.hpp — Dedicated Lean RDNA 4 (gfx1201, gfx1200, Wave32)
// Fast-Inference FP16 Decode GEMV Kernels (N = 1 Burst-Loaded 1-WMMA / Selectable v_dot2_f32_f16
// and 2 <= N <= 4 1-WMMA v_wmma_f32_16x16x16_f16).
//
// What this module computes:
//   Two single-launch 256-thread (8 Wave32s/workgroup) fast-inference FP16 decode entrypoints
//   with stripped kernel argument lists (zero lookup-table pointers, zero strict-bitwise Kulisch
//   branches, zero opposite-dtype BF16 branches, zero 3-limb integer fallbacks, and zero
//   ds_bpermute instructions):
//     1. lsi4_rdna4_fused_gemv_fp16_dyadic_n1: Single-token (N = 1) FP16 decode over subformats
//        0, 23, 19 (including raw subformat 16 with va_slices == 7), and 20 using <= 2-bucket
//        SGPR descriptor hoisting, scalar-guarded unconditional global_load_b128 activation bursts,
//        and pure-integer 32-bit VGPR VOP3P packed 2x16-bit bitfield ops feeding burst-unrolled
//        16-cycle v_wmma_f32_16x16x16_f16 (or compile-time selectable v_dot2_f32_f16 via
//        LSI4_RDNA4_GEMV_FP16_N1_USE_FDOT2), coalesced half-wave natural Compressed Sparse Row
//        residual accumulation, and HIP-Graph-safe self-resetting grid_z Split-K.
//     2. lsi4_rdna4_fused_gemv_fp16_dyadic: Multi-token (2 <= N <= 4) FP16 decode over subformats
//        0, 23, 19 (including raw subformat 16 with va_slices == 7), and 20 using <= 2-bucket
//        SGPR descriptor hoisting, scalar-guarded global_load_b128 activation bursts, pure-integer
//        32-bit VGPR VOP3P packed 2x16-bit unpackers feeding v_wmma_f32_16x16x16_f16, coalesced
//        half-wave Compressed Sparse Row accumulation, and 64-row multi-tile workgroup mapping
//        when M >= 8192 and M % 64 == 0.
//
// Why its math is exact:
//   Reconstructs 100% bit-exact IEEE-754 FP16 weight bits in full 32-bit VGPRs with zero True16
//   (.l/.h) sub-register instructions. On 7-slice FP16 dyadic tiles (eff_sub == 19) with F32_16
//   scales, sc_b encodes 2^(e_top - 36), so resolve_dyadic_1wmma_etop_rdna4<false> recovers the
//   exact FP16 biased exponent ((sc_b & 0x7FFFFFFFu) == 0u ? 0u : ((sc_b >> 23u) - 91u)), applies
//   exact 2^-10 compensation on subnormal-prescaled rows (1 <= e_top <= 12), and never double-scales
//   by ts_b * 2^21 (0-ULP subformat 19 invariant).
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp (compiled into gpu_amd/bin/gfx120{0,1}.hsaco).
//   - Dispatched by engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
//
// Calls:
//   - Primitives in gpu_amd/rdna4/common/{vdot_and_wmma_ops, vop3p_float_unpack,
//     raw_act_loaders, ieee754_chunk_epilogue}.hpp.

#include "../common/ieee754_chunk_epilogue.hpp"

#ifndef LSI4_RDNA4_GEMV_FP16_N1_USE_FDOT2
#define LSI4_RDNA4_GEMV_FP16_N1_USE_FDOT2 0
#endif

struct __attribute__((aligned(16))) Rdna4GemvFp16FastLds {
    f32 red_f32[8][16];    // [0..512):   8 waves x 16 rows FP32 partial-sum reduction
    f32 csr_row[16];       // [512..576): 16-row coalesced half-wave NAT_CSR residual sums (tile 0)
    f32 csr_row_hi[16];    // [576..640): 16-row coalesced half-wave NAT_CSR residual sums (tile 1)
};
static_assert(sizeof(Rdna4GemvFp16FastLds) <= 640u, "FP16 fast GEMV LDS must stay <= 640 bytes");
static_assert(sizeof(Rdna4GemvFp16FastLds) <= 8192u, "FP16 fast GEMV LDS must stay <= 8,192 bytes");

template <bool USE_FDOT2>
static __attribute__((always_inline)) void eval_fp16_sub23_blk64_step_rdna4(
    u32 sc_raw,
    u64 cw64,
    u64 nw01,
    u64 nw23,
    u64 v0,
    u64 v1,
    u64 v2,
    u64 v3,
    i32x4 a0,
    i32x4 a1,
    i32x4 a2,
    i32x4 a3,
    u32 id16,
    f32& acc_fdot,
    float8& c_acc
) {
    u32 et = (sc_raw >> ((id16 & 3u) << 3u)) & 0xFFu;
    u32 et_guard2 = ((et & 0x3Fu) * 0x00010001u) | 0x00400040u;
    u32 et_nz_mask = (et == 0u) ? 0u : 0xFFFFFFFFu;
    __asm__("" : "+v"(et_nz_mask));
    #pragma unroll
    for (u32 g = 0u; g < 4u; ++g) {
        u64 vg = (g == 0u) ? v0 : ((g == 1u) ? v1 : ((g == 2u) ? v2 : v3));
        i32x4 ag = (g == 0u) ? a0 : ((g == 1u) ? a1 : ((g == 2u) ? a2 : a3));
        i32x2 w0_p = {(i32)(u32)vg, (i32)(u32)(vg >> 32u)};
        u64 nwp = (g < 2u) ? nw01 : nw23;
        u32 nw = ((g & 1u) == 0u) ? (u32)nwp : (u32)(nwp >> 32u);
        u32 cw16 = (u32)((cw64 >> (g * 16u)) & 0xFFFFULL);
        u32 p0 = unpack_fp16_subfmt23_pair_pre_u32_rdna4(et_guard2, et_nz_mask, w0_p, nw, cw16, 0u);
        u32 p1 = unpack_fp16_subfmt23_pair_pre_u32_rdna4(et_guard2, et_nz_mask, w0_p, nw, cw16, 1u);
        u32 p2 = unpack_fp16_subfmt23_pair_pre_u32_rdna4(et_guard2, et_nz_mask, w0_p, nw, cw16, 2u);
        u32 p3 = unpack_fp16_subfmt23_pair_pre_u32_rdna4(et_guard2, et_nz_mask, w0_p, nw, cw16, 3u);
        half8 wt_h8 = pack_u32x4_to_half8_rdna4(p0, p1, p2, p3);
        if constexpr (USE_FDOT2) {
            acc_fdot = fdot2_half8_rdna4(ag, wt_h8, acc_fdot);
        } else {
            c_acc = wmma_f32_16x16x16_f16_rdna4(__builtin_bit_cast(half8, ag), wt_h8, c_acc);
        }
    }
}

// Dedicated zero-branch single-bucket subformat 23 + EXP8_16 software-pipelined inner loop for aligned
// FP16 activations ((act_dt == F16) && ((K & 63) == 0)) using burst-unrolled 16-cycle v_wmma_f32_16x16x16_f16
// (default !USE_FDOT2, matching hipBLASLt Matrix-Core accumulation) or selectable 1-cycle v_dot2_f32_f16.
template <bool USE_FDOT2>
static __attribute__((always_inline)) f32 eval_fp16_sub23_uniform_fast_rdna4(
    CGPtr<u32> planes_u32,
    CGPtr<u32> x_nat_raw_u32,
    u32 va_off_b0,
    u32 sc_off_b0,
    u32 va_slices_b0,
    u32 tile_m,
    u32 num_b64,
    u32 g_wave_init,
    u32 g_stride,
    u32 lane
) {
    if (g_wave_init >= num_b64) {
        return 0.0f;
    }
    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 va_tile_bytes = va_slices_b0 * 256u;
    f32 acc_fdot = 0.0f;
    float8 c_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    using V4GPtr = const i32x4 __attribute__((address_space(1))) *;

    auto issue_blk_loads = [&](
        u32 blk64,
        u32& sc_raw, u64& cw64, u64& nw01, u64& nw23,
        u64& v0, u64& v1, u64& v2, u64& v3,
        i32x4& a0, i32x4& a1, i32x4& a2, i32x4& a3
    ) __attribute__((always_inline)) {
        u32 tid_b = tile_m * num_b64 + blk64;
        u32 s_va_w = __builtin_amdgcn_readfirstlane((va_off_b0 + tid_b * va_tile_bytes) >> 2u);
        u32 s_sc_w = __builtin_amdgcn_readfirstlane((sc_off_b0 + tid_b * 16u) >> 2u);
        CGPtr<u64> va_p64 = (CGPtr<u64>)ptr_add_g_u32_masked(planes_u32, s_va_w + lane * 2u);
        CGPtr<u32> sc_p32 = ptr_add_g_u32_masked(planes_u32, s_sc_w);
        V4GPtr xp = (V4GPtr)ptr_add_g_u32_masked(x_nat_raw_u32, blk64 * 32u + half * 4u);
        sc_raw = sc_p32[id16 >> 2u];
        cw64 = va_p64[192u];
        nw01 = va_p64[128u];
        v0   = va_p64[0u];
        a0   = xp[0u];
        v1   = va_p64[32u];
        a1   = xp[2u];
        nw23 = va_p64[160u];
        v2   = va_p64[64u];
        a2   = xp[4u];
        v3   = va_p64[96u];
        a3   = xp[6u];
    };

    u32 cur_sc = 0u;
    u64 cur_cw = 0ULL, cur_nw01 = 0ULL, cur_nw23 = 0ULL;
    u64 cur_v0 = 0ULL, cur_v1 = 0ULL, cur_v2 = 0ULL, cur_v3 = 0ULL;
    i32x4 cur_a0, cur_a1, cur_a2, cur_a3;
    issue_blk_loads(
        g_wave_init, cur_sc, cur_cw, cur_nw01, cur_nw23,
        cur_v0, cur_v1, cur_v2, cur_v3, cur_a0, cur_a1, cur_a2, cur_a3);

    #pragma clang loop unroll(disable)
    for (u32 next_blk = g_wave_init + g_stride; next_blk < num_b64; next_blk += g_stride) {
        u32 nxt_sc = 0u;
        u64 nxt_cw = 0ULL, nxt_nw01 = 0ULL, nxt_nw23 = 0ULL;
        u64 nxt_v0 = 0ULL, nxt_v1 = 0ULL, nxt_v2 = 0ULL, nxt_v3 = 0ULL;
        i32x4 nxt_a0, nxt_a1, nxt_a2, nxt_a3;
        issue_blk_loads(
            next_blk, nxt_sc, nxt_cw, nxt_nw01, nxt_nw23,
            nxt_v0, nxt_v1, nxt_v2, nxt_v3, nxt_a0, nxt_a1, nxt_a2, nxt_a3);
        __builtin_amdgcn_sched_barrier(0);
        eval_fp16_sub23_blk64_step_rdna4<USE_FDOT2>(
            cur_sc, cur_cw, cur_nw01, cur_nw23,
            cur_v0, cur_v1, cur_v2, cur_v3,
            cur_a0, cur_a1, cur_a2, cur_a3,
            id16, acc_fdot, c_acc);
        cur_sc = nxt_sc; cur_cw = nxt_cw; cur_nw01 = nxt_nw01; cur_nw23 = nxt_nw23;
        cur_v0 = nxt_v0; cur_v1 = nxt_v1; cur_v2 = nxt_v2; cur_v3 = nxt_v3;
        cur_a0 = nxt_a0; cur_a1 = nxt_a1; cur_a2 = nxt_a2; cur_a3 = nxt_a3;
    }

    if constexpr (USE_FDOT2) {
        __builtin_amdgcn_sched_barrier(0);
    }
    eval_fp16_sub23_blk64_step_rdna4<USE_FDOT2>(
        cur_sc, cur_cw, cur_nw01, cur_nw23,
        cur_v0, cur_v1, cur_v2, cur_v3,
        cur_a0, cur_a1, cur_a2, cur_a3,
        id16, acc_fdot, c_acc);

    return USE_FDOT2 ? sum_halves_f32_permlanex16_rdna4(acc_fdot) : c_acc[0];
}

template <bool USE_FDOT2 = (LSI4_RDNA4_GEMV_FP16_N1_USE_FDOT2 != 0)>
static __attribute__((always_inline)) void run_fused_gemv_fp16_dyadic_n1_fast_rdna4(
    __attribute__((address_space(3))) Rdna4GemvFp16FastLds& lds,
    CGPtr<u32> planes_u32,
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> x_nat_raw_u32,
    CGPtr<u32> bias_u32,
    GPtr<u32> out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    GPtr<u32> sk_ws_u32
) {
    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 lane = tid & 31u;
    u32 wg_y = __builtin_amdgcn_workgroup_id_y();
    u32 s_K = __builtin_amdgcn_readfirstlane(K);
    u32 s_dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 s_cf = __builtin_amdgcn_readfirstlane(call_flags);
    u32 raw_gz = (s_cf >> LSI4_MC_CALL_SPLITK_SHIFT) & 0xFFu;
    u32 out_odd_init = (s_dt_pk >> 24u) & 1u;
    bool multi2 = (sk_ws_u32 == nullptr) && (raw_gz <= 1u) && (out_odd_init == 0u)
        && (M >= 4096u) && ((M & 31u) == 0u) && (s_K <= 2048u);
    u32 r_sub = multi2 ? __builtin_amdgcn_readfirstlane(wave_id >> 2u) : 0u;
    u32 kw_id = multi2 ? __builtin_amdgcn_readfirstlane(wave_id & 3u) : wave_id;
    u32 tile_m = multi2 ? (wg_y * 2u + r_sub) : wg_y;
    if (tile_m * 16u >= M || s_K == 0u) return;

    u32 grid_z = (!multi2 && sk_ws_u32 != nullptr && raw_gz > 1u && tile_m < 256u)
        ? ((raw_gz <= 4u) ? raw_gz : 4u) : 1u;
    u32 kz_init = (grid_z > 1u) ? __builtin_amdgcn_workgroup_id_z() : 0u;
    if (kz_init >= grid_z) return;

    u32 g_wave_init = multi2 ? kw_id : __builtin_amdgcn_readfirstlane(kz_init * 8u + wave_id);
    u32 g_stride = multi2 ? 4u : __builtin_amdgcn_readfirstlane(8u * grid_z);
    u32 act_dt = s_dt_pk & 0xFFu;
    bool fast_aligned_x = (act_dt == LSI4_GPU_DTYPE_F16) && ((s_K & 63u) == 0u);
    u32 num_b_tot = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
    u32 num_b64 = (s_K + 63u) >> 6u;
    CGPtr<u32> tile_dir_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO));
    Rdna4HoistedMcBuckets2 hb = hoist_mc_buckets2_sgpr_rdna4(mc_plan_u32, num_b_tot);
    bool has_csr_wg = ((s_cf & LSI4_MC_CALL_INLINE_CSR) != 0u)
        && ((__builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]) & LSI4_MC_STATIC_HAS_NAT_CSR) != 0u);
    bool do_csr_here = has_csr_wg && (kz_init == 0u);
    CGPtr<u32> csr_ro = nullptr, csr_ck = nullptr, csr_cv = nullptr;
    if (do_csr_here) {
        csr_ro = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO));
        csr_ck = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_COL_IDX_PTR_LO));
        csr_cv = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_VALS_PTR_LO));
        if (csr_ro == nullptr || csr_ck == nullptr) {
            csr_cv = nullptr;
        }
    }
    CGPtr<u32> safe_csr_ro = (csr_cv != nullptr) ? csr_ro : planes_u32;
    u32 csr_rm0 = (multi2 ? (wg_y * 2u) : tile_m) * 16u
        + (multi2 ? (wave_id * 4u + (lane >> 3u)) : (wave_id * 2u + (lane >> 4u)));
    u32 safe_rm0 = (csr_cv != nullptr) ? __builtin_elementwise_min(csr_rm0, M - 1u) : 0u;
    u32 cbeg_pf = safe_csr_ro[safe_rm0];
    u32 cend_pf = safe_csr_ro[safe_rm0 + 1u];

    bool is_uni_sub23 = fast_aligned_x && (tile_dir_u32 == nullptr) && (num_b_tot == 1u)
        && ((hb.b0_cfg4 & 0xFFu) == LSI4_GPU_TILE_SUBFMT_PRELIM1_FP16_14B)
        && (((hb.b0_cfg4 >> 8u) & 0xFFu) == LSI4_GPU_TILE_SCALE_EXP8_16);

    f32 my_sum = 0.0f;
    if (__builtin_expect(is_uni_sub23, 1)) {
        u32 va_sl_b0 = (hb.b0_cfg4 >> 16u) & 0xFFu;
        my_sum = eval_fp16_sub23_uniform_fast_rdna4<USE_FDOT2>(
            planes_u32, x_nat_raw_u32, hb.b0_va_off, hb.b0_sc_off, va_sl_b0,
            tile_m, num_b64, g_wave_init, g_stride, lane);
    } else {
        u32 id16 = lane & 15u;
        u32 half = lane >> 4u;
        float8 c_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        f32 c_acc_half = 0.0f;
        f32 extra_acc = 0.0f;
        const u32 __attribute__((address_space(4))) * td_s =
            (const u32 __attribute__((address_space(4))) *)tile_dir_u32;

        #pragma clang loop unroll(disable)
        for (u32 blk64 = g_wave_init; blk64 < num_b64; blk64 += g_stride) {
            u32 tile_id = tile_m * num_b64 + blk64;
            u32 t_idx = tile_id, bucket_idx = 0u;
            if (td_s != nullptr) {
                t_idx = __builtin_amdgcn_readfirstlane(td_s[tile_id * 2u + 0u]);
                u32 bmeta = __builtin_amdgcn_readfirstlane(td_s[tile_id * 2u + 1u]);
                bucket_idx = bmeta & 0xFFu;
                if (((bmeta >> 8u) & 0xFFu) == LSI4_GPU_TILE_SUBFMT_T0_ZERO) continue;
            }
            if (bucket_idx >= num_b_tot) continue;

            u32 cfg4 = 0u;
            CGPtr<u32> va_base_u32 = nullptr, sc_base_u32 = nullptr, aux_base_u32 = nullptr;
            resolve_mc_bucket_ptrs_sgpr_rdna4(
                hb, planes_u32, mc_plan_u32, bucket_idx, t_idx,
                cfg4, va_base_u32, sc_base_u32, aux_base_u32);
            u32 raw_sub = cfg4 & 0xFFu;
            if (raw_sub == LSI4_GPU_TILE_SUBFMT_T0_ZERO) continue;
            u32 eff_sub = (raw_sub == LSI4_GPU_TILE_SUBFMT_T5_DYADIC_EXPDELTA_IU8)
                ? LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7 : raw_sub;
            u32 scf_0 = (cfg4 >> 8u) & 0xFFu;

            if (eff_sub == LSI4_GPU_TILE_SUBFMT_T5_DIRECT_8OCT_IU8_IU4_SP4) {
                bool sc_exp8 = (scf_0 == LSI4_GPU_TILE_SCALE_EXP8_16);
                bool sc_none = (scf_0 == LSI4_GPU_TILE_SCALE_NONE);
                u32 et = sc_exp8 ? ((sc_base_u32[id16 >> 2u] >> ((id16 & 3u) << 3u)) & 0xFFu) : 1u;
                u32 ts = (!sc_exp8 && !sc_none) ? load_tile_scale_bits_g_at_rdna4(sc_base_u32, scf_0, id16, 0u) : 0x3F800000u;
                f32 tile_sum = 0.0f;
                #pragma clang loop unroll(disable)
                for (u32 g = 0u; g < 4u; ++g) {
                    u32 kg16 = blk64 * 64u + g * 16u;
                    if (kg16 < s_K) {
                        i32x4 act_v4 = load_raw_act_vec8_ptr_rdna4<false>(
                            x_nat_raw_u32, 0u, kg16 + half * 8u, s_K, act_dt, fast_aligned_x);
                        i32x2 va0 = {0, 0}, va1 = {0, 0}, va2 = {0, 0};
                        decode_fused_gemv_nondyadic_3limb_rdna4(20u, 0u, va_base_u32, aux_base_u32, g, lane, va0, va1, va2);
                        u32 hp0 = 0u, hp1 = 0u, hp2 = 0u, hp3 = 0u;
                        u32 lp0 = 0u, lp1 = 0u, lp2 = 0u, lp3 = 0u;
                        bool any_lo = pack_3limb_to_1wmma_hi_lo_rdna4<false, false>(
                            va0, va1, va2, true, false, -4,
                            hp0, hp1, hp2, hp3, lp0, lp1, lp2, lp3);
                        tile_sum += wmma_16x16x16_gemv_row0_rdna4<false, USE_FDOT2>(act_v4, hp0, hp1, hp2, hp3);
                        if (__builtin_amdgcn_ballot_w32(any_lo) != 0u) {
                            tile_sum += wmma_16x16x16_gemv_row0_rdna4<false, USE_FDOT2>(act_v4, lp0, lp1, lp2, lp3);
                        }
                    }
                }
                if (lane < 16u) {
                    f32 row_mul = sc_exp8
                        ? ((et == 0u) ? 0.0f : __builtin_amdgcn_ldexpf(1.0f, (i32)et - 25))
                        : (sc_none ? 16.0f
                            : (((ts & 0x7FFFFFFFu) == 0u || (ts & 0x7FFFFFFFu) >= 0x7F800000u)
                                ? 0.0f : __builtin_amdgcn_ldexpf(u32_to_f32(ts), 4)));
                    extra_acc = __builtin_fmaf(tile_sum, row_mul, extra_acc);
                }
            } else {
                CGPtr<u64> va_p64 = (CGPtr<u64>)ptr_add_g_u32_masked(va_base_u32, lane * 2u);
                if (__builtin_expect(eff_sub == LSI4_GPU_TILE_SUBFMT_PRELIM1_FP16_14B, 1)) {
                    i32x4 a0, a1, a2, a3;
                    load_raw_act_blk64_quad_g_rdna4<false>(
                        x_nat_raw_u32, 0u, blk64, half, s_K, act_dt, fast_aligned_x, a0, a1, a2, a3);
                    u32 sc_raw_pf = (scf_0 == LSI4_GPU_TILE_SCALE_EXP8_16) ? sc_base_u32[id16 >> 2u] : 0u;
                    u64 cw64 = va_p64[192u];
                    u64 nw01 = va_p64[128u];
                    u64 v0 = va_p64[0u];
                    u64 v1 = va_p64[32u];
                    u64 nw23 = va_p64[160u];
                    u64 v2 = va_p64[64u];
                    u64 v3 = va_p64[96u];
                    u32 et = (scf_0 == LSI4_GPU_TILE_SCALE_EXP8_16)
                        ? ((sc_raw_pf >> ((id16 & 3u) << 3u)) & 0xFFu)
                        : resolve_dyadic_1wmma_etop_rdna4<false>(eff_sub, scf_0, sc_base_u32, id16);
                    #pragma unroll
                    for (u32 g = 0u; g < 4u; ++g) {
                        u64 vg = (g == 0u) ? v0 : ((g == 1u) ? v1 : ((g == 2u) ? v2 : v3));
                        i32x4 ag = (g == 0u) ? a0 : ((g == 1u) ? a1 : ((g == 2u) ? a2 : a3));
                        i32x2 w0_p = {(i32)(u32)vg, (i32)(u32)(vg >> 32u)};
                        u64 nwp = (g < 2u) ? nw01 : nw23;
                        u32 nw = ((g & 1u) == 0u) ? (u32)nwp : (u32)(nwp >> 32u);
                        u32 cw16 = (u32)((cw64 >> (g * 16u)) & 0xFFFFULL);
                        half8 wt_h8 = unpack_fp16_subfmt23_half8_rdna4<true>(et, w0_p, nw, cw16);
                        if constexpr (USE_FDOT2) {
                            c_acc_half = fdot2_half8_rdna4(ag, wt_h8, c_acc_half);
                        } else {
                            c_acc = wmma_f32_16x16x16_f16_rdna4(__builtin_bit_cast(half8, ag), wt_h8, c_acc);
                        }
                    }
                } else {
                    i32x4 a0, a1, a2, a3;
                    load_raw_act_blk64_quad_g_rdna4<false>(
                        x_nat_raw_u32, 0u, blk64, half, s_K, act_dt, fast_aligned_x, a0, a1, a2, a3);
                    u64 v0 = va_p64[0u], v1 = va_p64[32u], v2 = va_p64[64u], v3 = va_p64[96u];
                    u64 nw01 = va_p64[128u], nw23 = va_p64[160u];
                    u64 cw64 = va_p64[192u];
                    // 0-ULP subformat 19 invariant: resolve_dyadic_1wmma_etop_rdna4<false> handles both
                    // EXP8_16 and F32_16 ((sc_b == 0) ? 0 : ((sc_b >> 23) - 91)), and never post-scales by ts * 2^21.
                    u32 hi32 = aux_base_u32[lane];
                    u32 et_eff = resolve_dyadic_1wmma_etop_rdna4<false>(eff_sub, scf_0, sc_base_u32, id16);
                    bool row_ps = dyadic_1wmma_row_prescaled_rdna4<false>(eff_sub, et_eff);
                    if constexpr (USE_FDOT2) {
                        f32 tile_sum_half = 0.0f;
                        #pragma clang loop unroll(disable)
                        for (u32 g = 0u; g < 4u; ++g) {
                            u64 vg = (g == 0u) ? v0 : ((g == 1u) ? v1 : ((g == 2u) ? v2 : v3));
                            i32x4 ag = (g == 0u) ? a0 : ((g == 1u) ? a1 : ((g == 2u) ? a2 : a3));
                            i32x2 w0_p = {(i32)(u32)vg, (i32)(u32)(vg >> 32u)};
                            u64 nwp = (g < 2u) ? nw01 : nw23;
                            u32 nw = ((g & 1u) == 0u) ? (u32)nwp : (u32)(nwp >> 32u);
                            u32 cw16 = (u32)((cw64 >> (g * 16u)) & 0xFFFFULL);
                            u32 hi8 = (hi32 >> (g * 8u)) & 0xFFu;
                            half8 wt_h8 = unpack_fp16_subfmt19_half8_rdna4<false>(et_eff, w0_p, nw, cw16, hi8, 0u);
                            tile_sum_half = fdot2_half8_rdna4(ag, wt_h8, tile_sum_half);
                        }
                        f32 tile_sum = sum_halves_f32_permlanex16_rdna4(tile_sum_half);
                        if (lane < 16u) {
                            f32 row_mul = row_ps ? 0.0009765625f : 1.0f;
                            extra_acc = __builtin_fmaf(tile_sum, row_mul, extra_acc);
                        }
                    } else {
                        bool direct_c = ((__builtin_amdgcn_ballot_w32(row_ps) & 0xFFFFu) == 0u);
                        float8 tile_c8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        #pragma clang loop unroll(disable)
                        for (u32 g = 0u; g < 4u; ++g) {
                            u64 vg = (g == 0u) ? v0 : ((g == 1u) ? v1 : ((g == 2u) ? v2 : v3));
                            i32x4 ag = (g == 0u) ? a0 : ((g == 1u) ? a1 : ((g == 2u) ? a2 : a3));
                            i32x2 w0_p = {(i32)(u32)vg, (i32)(u32)(vg >> 32u)};
                            u64 nwp = (g < 2u) ? nw01 : nw23;
                            u32 nw = ((g & 1u) == 0u) ? (u32)nwp : (u32)(nwp >> 32u);
                            u32 cw16 = (u32)((cw64 >> (g * 16u)) & 0xFFFFULL);
                            u32 hi8 = (hi32 >> (g * 8u)) & 0xFFu;
                            half8 wt_h8 = unpack_fp16_subfmt19_half8_rdna4<false>(et_eff, w0_p, nw, cw16, hi8, 0u);
                            float8 base_c8 = direct_c ? c_acc : tile_c8;
                            float8 next_c8 = wmma_f32_16x16x16_f16_rdna4(__builtin_bit_cast(half8, ag), wt_h8, base_c8);
                            if (direct_c) c_acc = next_c8;
                            else tile_c8 = next_c8;
                        }
                        if (!direct_c && lane < 16u) {
                            f32 row_mul = row_ps ? 0.0009765625f : 1.0f;
                            extra_acc = __builtin_fmaf(tile_c8[0], row_mul, extra_acc);
                        }
                    }
                }
            }
        }
        my_sum = (USE_FDOT2 ? sum_halves_f32_permlanex16_rdna4(c_acc_half) : c_acc[0]) + extra_acc;
    }

    if (lane < 16u) {
        lds.red_f32[wave_id][lane] = my_sum;
    }
    if (csr_cv != nullptr) {
        u32 csr_r_loc = multi2 ? (wave_id * 4u + (lane >> 3u)) : (wave_id * 2u + (lane >> 4u));
        u32 csr_rm_chk = (multi2 ? (wg_y * 2u) : tile_m) * 16u + csr_r_loc;
        if (csr_rm_chk >= M) {
            cbeg_pf = 0u;
            cend_pf = 0u;
        }
        u32 s_act_dt = __builtin_amdgcn_readfirstlane(act_dt);
        bool is_f16_csr = (s_act_dt == LSI4_GPU_DTYPE_F16);
        auto decode_f16_csr_act = [](u32 h16) __attribute__((always_inline)) -> f32 {
            if (__builtin_expect((h16 & 0x7FFFu) < 0x7C00u, 1)) {
                return (h16 == 0x8000u) ? -0.0f : fdot2_f32_f16_rdna4(h16, 0x00003C00u, 0.0f);
            }
            return u32_to_f32(f16_to_f32_bits_int(h16));
        };
        if (multi2) {
            u32 sub8 = lane & 7u;
            f32 lacc = 0.0f;
            #pragma clang loop unroll(disable)
            for (u32 base = cbeg_pf; base < cend_pf; base += 8u) {
                u32 it = base + sub8;
                if (it < cend_pf) {
                    u32 col = csr_ck[it];
                    u32 wb = csr_cv[it];
                    if (col < s_K) {
                        f32 xv = load_nat_csr_act_f32_fast_rdna4(x_nat_raw_u32, col, s_act_dt);
                        lacc = __builtin_fmaf(u32_to_f32(wb), xv, lacc);
                    }
                }
            }
            lacc += u32_to_f32((u32)__builtin_amdgcn_update_dpp(0, (i32)f32_to_u32_bits(lacc), 0x111, 0xF, 0xF, true));
            lacc += u32_to_f32((u32)__builtin_amdgcn_update_dpp(0, (i32)f32_to_u32_bits(lacc), 0x112, 0xF, 0xF, true));
            lacc += u32_to_f32((u32)__builtin_amdgcn_update_dpp(0, (i32)f32_to_u32_bits(lacc), 0x114, 0xF, 0xF, true));
            if (sub8 == 7u) {
                if (csr_r_loc < 16u) lds.csr_row[csr_r_loc] = lacc;
                else lds.csr_row_hi[csr_r_loc - 16u] = lacc;
            }
        } else {
            u32 id16_csr = lane & 15u;
            f32 lacc = 0.0f;
            #pragma clang loop unroll(disable)
            for (u32 base = cbeg_pf; base < cend_pf; base += 32u) {
                u32 last_it = cend_pf - 1u;
                u32 it0 = base + id16_csr;
                u32 it1 = it0 + 16u;
                u32 s_it0 = __builtin_elementwise_min(it0, last_it);
                u32 s_it1 = __builtin_elementwise_min(it1, last_it);
                u32 rcol0 = csr_ck[s_it0];
                u32 rwb0  = csr_cv[s_it0];
                u32 rcol1 = csr_ck[s_it1];
                u32 rwb1  = csr_cv[s_it1];
                bool v0_ok = (it0 < cend_pf) && (rcol0 < s_K);
                bool v1_ok = (it1 < cend_pf) && (rcol1 < s_K);
                if (__builtin_expect(is_f16_csr, 1)) {
                    u32 sc0 = __builtin_elementwise_min(rcol0, s_K - 1u);
                    u32 sc1 = __builtin_elementwise_min(rcol1, s_K - 1u);
                    u32 xw0 = x_nat_raw_u32[sc0 >> 1u];
                    u32 xw1 = x_nat_raw_u32[sc1 >> 1u];
                    f32 xv0 = v0_ok ? decode_f16_csr_act((xw0 >> ((sc0 & 1u) << 4u)) & 0xFFFFu) : 0.0f;
                    f32 xv1 = v1_ok ? decode_f16_csr_act((xw1 >> ((sc1 & 1u) << 4u)) & 0xFFFFu) : 0.0f;
                    if (v0_ok) lacc = __builtin_fmaf(u32_to_f32(rwb0), xv0, lacc);
                    if (v1_ok) lacc = __builtin_fmaf(u32_to_f32(rwb1), xv1, lacc);
                } else {
                    if (v0_ok) lacc = __builtin_fmaf(u32_to_f32(rwb0), load_nat_csr_act_f32_fast_rdna4(x_nat_raw_u32, rcol0, s_act_dt), lacc);
                    if (v1_ok) lacc = __builtin_fmaf(u32_to_f32(rwb1), load_nat_csr_act_f32_fast_rdna4(x_nat_raw_u32, rcol1, s_act_dt), lacc);
                }
            }
            f32 rsum = wave32_sum16_f32_zero_ds_rdna4(lacc);
            if (id16_csr == 0u) lds.csr_row[csr_r_loc] = rsum;
        }
    } else if (do_csr_here) {
        if (lane < 16u) {
            lds.csr_row[lane] = 0.0f;
            if (multi2) lds.csr_row_hi[lane] = 0.0f;
        }
    }

    _strict_barrier();
    bool is_ep_wave = multi2 ? ((wave_id == 0u) || (wave_id == 4u)) : (wave_id == 0u);
    if (!is_ep_wave) return;

    f32 acc = 0.0f;
    if (lane < 16u) {
        if (multi2) {
            u32 wb = r_sub * 4u;
            acc = (lds.red_f32[wb + 0u][lane] + lds.red_f32[wb + 1u][lane])
                + (lds.red_f32[wb + 2u][lane] + lds.red_f32[wb + 3u][lane]);
        } else {
            acc = ((lds.red_f32[0u][lane] + lds.red_f32[1u][lane]) + (lds.red_f32[2u][lane] + lds.red_f32[3u][lane]))
                + ((lds.red_f32[4u][lane] + lds.red_f32[5u][lane]) + (lds.red_f32[6u][lane] + lds.red_f32[7u][lane]));
        }
        if (do_csr_here) {
            acc += (r_sub == 0u) ? lds.csr_row[lane] : lds.csr_row_hi[lane];
        }
    }

    if (!splitk_gridz_reduce_f32_row16_rdna4(sk_ws_u32, tile_m, grid_z, kz_init, lane, acc)) {
        return;
    }

    u32 rm = tile_m * 16u + lane;
    if (lane < 16u && rm < M) {
        apply_post_scale_bias_and_store_row16_f32_rdna4(
            acc, bias_u32, out_u32, ps_sig32, ps_exp_flags,
            s_dt_pk, s_cf, 0u, M, lane, rm, M);
    }
}

static __attribute__((always_inline)) void run_fused_gemv_fp16_dyadic_fast_rdna4(
    __attribute__((address_space(3))) Rdna4GemvFp16FastLds& lds,
    CGPtr<u32> planes_u32,
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> x_nat_raw_u32,
    CGPtr<u32> bias_u32,
    GPtr<u32> out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride
) {
    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = __builtin_amdgcn_readfirstlane(tid >> 5u);
    u32 lane = tid & 31u;
    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 tok_n = __builtin_amdgcn_workgroup_id_x();
    bool multi4 = (N > 1u) && (M >= 8192u) && ((M & 63u) == 0u);
    u32 wg_y = __builtin_amdgcn_workgroup_id_y();
    u32 s_K = __builtin_amdgcn_readfirstlane(K);
    if (tok_n >= N || (wg_y * (multi4 ? 64u : 16u)) >= M || s_K == 0u) return;

    u32 s_dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 s_cf = __builtin_amdgcn_readfirstlane(call_flags);
    u32 r_sub_tile = multi4 ? __builtin_amdgcn_readfirstlane(wave_id >> 1u) : 0u;
    u32 kw_id = multi4 ? __builtin_amdgcn_readfirstlane(wave_id & 1u) : wave_id;
    u32 n_kw = multi4 ? 2u : 8u;
    u32 tile_m = wg_y * (multi4 ? 4u : 1u) + r_sub_tile;
    u32 rm = tile_m * 16u + id16;

    u32 act_dt = s_dt_pk & 0xFFu;
    bool fast_aligned_x = (act_dt == LSI4_GPU_DTYPE_F16) && ((s_K & 63u) == 0u);
    u32 tok_base = __builtin_amdgcn_readfirstlane(tok_n * s_K);
    u32 num_b_tot = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
    u32 num_b64 = (s_K + 63u) >> 6u;
    CGPtr<u32> tile_dir_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO));
    Rdna4HoistedMcBuckets2 hb = hoist_mc_buckets2_sgpr_rdna4(mc_plan_u32, num_b_tot);
    bool has_csr_wg = ((s_cf & LSI4_MC_CALL_INLINE_CSR) != 0u)
        && ((__builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]) & LSI4_MC_STATIC_HAS_NAT_CSR) != 0u);

    float8 c_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    f32 extra_acc = 0.0f;

    #pragma clang loop unroll(disable)
    for (u32 blk64 = kw_id; blk64 < num_b64; blk64 += n_kw) {
        u32 tile_id = tile_m * num_b64 + blk64;
        u32 t_idx = tile_id, bucket_idx = 0u;
        if (tile_dir_u32 != nullptr) {
            t_idx = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 0u]);
            u32 bmeta = __builtin_amdgcn_readfirstlane(tile_dir_u32[tile_id * 2u + 1u]);
            bucket_idx = bmeta & 0xFFu;
            if (((bmeta >> 8u) & 0xFFu) == LSI4_GPU_TILE_SUBFMT_T0_ZERO) continue;
        }
        if (bucket_idx >= num_b_tot) continue;

        u32 cfg4 = 0u;
        CGPtr<u32> va_base_u32 = nullptr, sc_base_u32 = nullptr, aux_base_u32 = nullptr;
        resolve_mc_bucket_ptrs_sgpr_rdna4(
            hb, planes_u32, mc_plan_u32, bucket_idx, t_idx,
            cfg4, va_base_u32, sc_base_u32, aux_base_u32);
        u32 raw_sub = cfg4 & 0xFFu;
        if (raw_sub == LSI4_GPU_TILE_SUBFMT_T0_ZERO) continue;
        u32 eff_sub = (raw_sub == LSI4_GPU_TILE_SUBFMT_T5_DYADIC_EXPDELTA_IU8)
            ? LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7 : raw_sub;
        u32 scf_0 = (cfg4 >> 8u) & 0xFFu;

        if (eff_sub == LSI4_GPU_TILE_SUBFMT_T5_DIRECT_8OCT_IU8_IU4_SP4) {
            bool sc_exp8 = (scf_0 == LSI4_GPU_TILE_SCALE_EXP8_16);
            bool sc_none = (scf_0 == LSI4_GPU_TILE_SCALE_NONE);
            u32 et = sc_exp8 ? ((sc_base_u32[id16 >> 2u] >> ((id16 & 3u) << 3u)) & 0xFFu) : 1u;
            u32 ts = (!sc_exp8 && !sc_none) ? load_tile_scale_bits_g_at_rdna4(sc_base_u32, scf_0, id16, 0u) : 0x3F800000u;
            f32 tile_sum = 0.0f;
            #pragma clang loop unroll(disable)
            for (u32 g = 0u; g < 4u; ++g) {
                u32 kg16 = blk64 * 64u + g * 16u;
                if (kg16 < s_K) {
                    i32x4 act_v4 = load_raw_act_vec8_ptr_rdna4<false>(
                        x_nat_raw_u32, tok_base, kg16 + half * 8u, s_K, act_dt, fast_aligned_x);
                    i32x2 va0 = {0, 0}, va1 = {0, 0}, va2 = {0, 0};
                    decode_fused_gemv_nondyadic_3limb_rdna4(20u, 0u, va_base_u32, aux_base_u32, g, lane, va0, va1, va2);
                    u32 hp0 = 0u, hp1 = 0u, hp2 = 0u, hp3 = 0u;
                    u32 lp0 = 0u, lp1 = 0u, lp2 = 0u, lp3 = 0u;
                    bool any_lo = pack_3limb_to_1wmma_hi_lo_rdna4<false, false>(
                        va0, va1, va2, true, false, -4,
                        hp0, hp1, hp2, hp3, lp0, lp1, lp2, lp3);
                    tile_sum += wmma_16x16x16_gemv_row0_rdna4<false, false>(act_v4, hp0, hp1, hp2, hp3);
                    if (__builtin_amdgcn_ballot_w32(any_lo) != 0u) {
                        tile_sum += wmma_16x16x16_gemv_row0_rdna4<false, false>(act_v4, lp0, lp1, lp2, lp3);
                    }
                }
            }
            if (lane < 16u) {
                f32 row_mul = sc_exp8
                    ? ((et == 0u) ? 0.0f : __builtin_amdgcn_ldexpf(1.0f, (i32)et - 25))
                    : (sc_none ? 16.0f
                        : (((ts & 0x7FFFFFFFu) == 0u || (ts & 0x7FFFFFFFu) >= 0x7F800000u)
                            ? 0.0f : __builtin_amdgcn_ldexpf(u32_to_f32(ts), 4)));
                extra_acc = __builtin_fmaf(tile_sum, row_mul, extra_acc);
            }
        } else {
            i32x4 a0, a1, a2, a3;
            load_raw_act_blk64_quad_g_rdna4<false>(
                x_nat_raw_u32, tok_base, blk64, half, s_K, act_dt, fast_aligned_x, a0, a1, a2, a3);
            CGPtr<u64> va_p64 = (CGPtr<u64>)ptr_add_g_u32_masked(va_base_u32, lane * 2u);
            u64 v0 = va_p64[0u], v1 = va_p64[32u], v2 = va_p64[64u], v3 = va_p64[96u];
            u64 nw01 = va_p64[128u], nw23 = va_p64[160u];
            u64 cw64 = va_p64[192u];

            if (__builtin_expect(eff_sub == LSI4_GPU_TILE_SUBFMT_PRELIM1_FP16_14B, 1)) {
                u32 et = resolve_dyadic_1wmma_etop_rdna4<false>(eff_sub, scf_0, sc_base_u32, id16);
                #pragma unroll
                for (u32 g = 0u; g < 4u; ++g) {
                    u64 vg = (g == 0u) ? v0 : ((g == 1u) ? v1 : ((g == 2u) ? v2 : v3));
                    i32x4 ag = (g == 0u) ? a0 : ((g == 1u) ? a1 : ((g == 2u) ? a2 : a3));
                    i32x2 w0_p = {(i32)(u32)vg, (i32)(u32)(vg >> 32u)};
                    u64 nwp = (g < 2u) ? nw01 : nw23;
                    u32 nw = ((g & 1u) == 0u) ? (u32)nwp : (u32)(nwp >> 32u);
                    u32 cw16 = (u32)((cw64 >> (g * 16u)) & 0xFFFFULL);
                    half8 wt_h8 = unpack_fp16_subfmt23_half8_rdna4<true>(et, w0_p, nw, cw16);
                    c_acc = wmma_f32_16x16x16_f16_rdna4(__builtin_bit_cast(half8, ag), wt_h8, c_acc);
                }
            } else {
                u32 hi32 = aux_base_u32[lane];
                u32 et_eff = resolve_dyadic_1wmma_etop_rdna4<false>(eff_sub, scf_0, sc_base_u32, id16);
                bool row_ps = dyadic_1wmma_row_prescaled_rdna4<false>(eff_sub, et_eff);
                bool direct_c = ((__builtin_amdgcn_ballot_w32(row_ps) & 0xFFFFu) == 0u);

                float8 tile_c8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (u32 g = 0u; g < 4u; ++g) {
                    u64 vg = (g == 0u) ? v0 : ((g == 1u) ? v1 : ((g == 2u) ? v2 : v3));
                    i32x4 ag = (g == 0u) ? a0 : ((g == 1u) ? a1 : ((g == 2u) ? a2 : a3));
                    i32x2 w0_p = {(i32)(u32)vg, (i32)(u32)(vg >> 32u)};
                    u64 nwp = (g < 2u) ? nw01 : nw23;
                    u32 nw = ((g & 1u) == 0u) ? (u32)nwp : (u32)(nwp >> 32u);
                    u32 cw16 = (u32)((cw64 >> (g * 16u)) & 0xFFFFULL);
                    u32 hi8 = (hi32 >> (g * 8u)) & 0xFFu;
                    half8 wt_h8 = unpack_fp16_subfmt19_half8_rdna4<true>(et_eff, w0_p, nw, cw16, hi8, 0u);
                    float8 base_c8 = direct_c ? c_acc : tile_c8;
                    float8 next_c8 = wmma_f32_16x16x16_f16_rdna4(__builtin_bit_cast(half8, ag), wt_h8, base_c8);
                    if (direct_c) c_acc = next_c8;
                    else tile_c8 = next_c8;
                }
                if (!direct_c && lane < 16u) {
                    f32 row_mul = row_ps ? 0.0009765625f : 1.0f;
                    extra_acc = __builtin_fmaf(tile_c8[0], row_mul, extra_acc);
                }
            }
        }
    }

    f32 my_sum = c_acc[0] + extra_acc;
    finish_fast_gemv_row16_out_rdna4(
        lds, my_sum, multi4, has_csr_wg, mc_plan_u32, x_nat_raw_u32, tok_base, act_dt,
        tile_m, rm, M, s_K, wave_id, lane, r_sub_tile, kw_id, n_kw,
        bias_u32, out_u32, ps_sig32, ps_exp_flags, s_dt_pk, s_cf, tok_n, out_row_stride);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

// Single-token (N = 1) stripped-argument fast-inference FP16 dyadic decode GEMV entrypoint.
// Reconstructs bit-exact IEEE-754 FP16 weights via 32-bit VGPR VOP3P 2x16-bit bitfield ops feeding
// burst-unrolled 16-cycle v_wmma_f32_16x16x16_f16 (or compile-time selectable v_dot2_f32_f16) with
// balanced pairwise wave summation and self-resetting grid_z Split-K.
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_fp16_dyadic_n1_fast_rdna4.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_fp16_dyadic_n1(
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ mc_plan_u32,
    CGPtr<u32> __restrict__ x_nat_raw_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<u32> __restrict__ out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    GPtr<u32> __restrict__ sk_ws_u32
) {
    __lds Rdna4GemvFp16FastLds lds;
    run_fused_gemv_fp16_dyadic_n1_fast_rdna4<>(
        lds, planes_u32, mc_plan_u32, x_nat_raw_u32, bias_u32, out_u32,
        ps_sig32, ps_exp_flags, M, K, dtypes_packed, call_flags, sk_ws_u32);
}

// Multi-token (2 <= N <= 4) stripped-argument fast-inference FP16 dyadic decode GEMV entrypoint.
// Reconstructs bit-exact IEEE-754 FP16 weights via 32-bit VGPR VOP3P 2x16-bit bitfield ops feeding
// single-instruction 16-cycle v_wmma_f32_16x16x16_f16 with zero lookup tables or strict branches.
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_fp16_dyadic_fast_rdna4.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_fp16_dyadic(
    CGPtr<u32> __restrict__ planes_u32,
    CGPtr<u32> __restrict__ mc_plan_u32,
    CGPtr<u32> __restrict__ x_nat_raw_u32,
    CGPtr<u32> __restrict__ bias_u32,
    GPtr<u32> __restrict__ out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride
) {
    __lds Rdna4GemvFp16FastLds lds;
    run_fused_gemv_fp16_dyadic_fast_rdna4(
        lds, planes_u32, mc_plan_u32, x_nat_raw_u32, bias_u32, out_u32,
        ps_sig32, ps_exp_flags, M, N, K, dtypes_packed, call_flags, out_row_stride);
}

#pragma clang diagnostic pop
