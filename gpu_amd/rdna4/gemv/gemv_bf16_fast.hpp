// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/gemv/gemv_bf16_fast.hpp — Dedicated Lean RDNA 4 (gfx1201, gfx1200, Wave32)
// Fast-Inference BF16 Decode GEMV Kernels (N = 1 Burst-Loaded 1-WMMA / Selectable v_dot2_f32_bf16
// and 2 <= N <= 4 1-WMMA v_wmma_f32_16x16x16_bf16).
//
// What this module computes:
//   Two single-launch 256-thread (8 Wave32s/workgroup) fast-inference BF16 decode entrypoints
//   with stripped kernel argument lists (zero lookup-table pointers, zero strict-bitwise Kulisch
//   branches, zero opposite-dtype FP16 branches, zero 3-limb integer fallbacks, and zero
//   ds_bpermute instructions):
//     1. lsi4_rdna4_fused_gemv_bf16_dyadic_n1: Single-token (N = 1) BF16 decode over subformats
//        0, 22, 21, and 16 (6-slice BF16 dyadic) using <= 2-bucket SGPR descriptor hoisting,
//        scalar-guarded unconditional global_load_b128 activation bursts, and 2-3 pure-integer
//        32-bit VGPR VOP3P packed 2x16-bit bitfield ops feeding burst-unrolled 16-cycle
//        v_wmma_f32_16x16x16_bf16 (or compile-time selectable 1-cycle v_dot2_f32_bf16 via
//        LSI4_RDNA4_GEMV_BF16_N1_USE_FDOT2), balanced pairwise 8-wave reduction, coalesced
//        half-wave natural Compressed Sparse Row residual accumulation, and HIP-Graph-safe
//        self-resetting grid_z Split-K reduction.
//     2. lsi4_rdna4_fused_gemv_bf16_dyadic: Multi-token (2 <= N <= 4, and chunked 5 <= N <= 16)
//        BF16 decode over subformats 0, 22, 21, and 16 (6-slice BF16 dyadic) using <= 2-bucket
//        SGPR descriptor hoisting, scalar-guarded global_load_b128 activation bursts, pure-integer
//        32-bit VGPR VOP3P packed 2x16-bit unpackers feeding single-instruction 16-cycle
//        v_wmma_f32_16x16x16_bf16, balanced pairwise 8-wave reduction, coalesced half-wave
//        Compressed Sparse Row accumulation, and 64-row multi-tile workgroup mapping when
//        M >= 8192 and M % 64 == 0.
//
// Why its math is exact:
//   Reconstructs 100% bit-exact IEEE-754 BF16 weight bits (including 2^8 subnormal pre-scaling on
//   subformat 21 rows with 1 <= e_top <= 14 compensated post-dot by 2^-8, plus exact 2^21 tile
//   post-scaling on subformat 16 F32_16/BF16_16 scales) directly in 32-bit VGPRs with zero True16
//   (.l/.h) sub-register instructions, executing on the exact same 16-element BF16 Matrix-Core
//   hardware pipeline as native BF16 matmul while streaming fewer VRAM bytes.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp (compiled into gpu_amd/bin/gfx120{0,1}.hsaco).
//   - Dispatched by engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
//
// Calls:
//   - Primitives in gpu_amd/rdna4/common/{vdot_and_wmma_ops, vop3p_float_unpack,
//     raw_act_loaders, ieee754_chunk_epilogue}.hpp.

#include "../common/ieee754_chunk_epilogue.hpp"

#ifndef LSI4_RDNA4_GEMV_BF16_N1_USE_FDOT2
#define LSI4_RDNA4_GEMV_BF16_N1_USE_FDOT2 0
#endif

struct __attribute__((aligned(16))) Rdna4GemvBf16FastLds {
    f32 red_f32[8][16]; // [0..512):   8 waves x 16 rows FP32 partial-sum reduction
    f32 csr_row[16];    // [512..576): 16-row coalesced half-wave NAT_CSR residual sums
};
static_assert(sizeof(Rdna4GemvBf16FastLds) <= 576u, "BF16 fast GEMV LDS must stay <= 576 bytes");
static_assert(sizeof(Rdna4GemvBf16FastLds) <= 8192u, "BF16 fast GEMV LDS must stay <= 8,192 bytes");

template <bool USE_FDOT2>
static __attribute__((always_inline)) void eval_bf16_sub22_blk64_step_rdna4(
    u32 sc_raw,
    u64 cw64,
    u32 hi32,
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
    #pragma unroll
    for (u32 g = 0u; g < 4u; ++g) {
        u64 vg = (g == 0u) ? v0 : ((g == 1u) ? v1 : ((g == 2u) ? v2 : v3));
        i32x4 ag = (g == 0u) ? a0 : ((g == 1u) ? a1 : ((g == 2u) ? a2 : a3));
        i32x2 w0_p = {(i32)(u32)vg, (i32)(u32)(vg >> 32u)};
        u32 cw16 = (u32)((cw64 >> (g * 16u)) & 0xFFFFULL);
        u32 hi8 = (hi32 >> (g * 8u)) & 0xFFu;
        short8 wt_s8 = unpack_bf16_subfmt22_short8_rdna4<true>(et, w0_p, cw16, hi8);
        if constexpr (USE_FDOT2) {
            acc_fdot = fdot2_short8_rdna4(ag, wt_s8, acc_fdot);
        } else {
            c_acc = wmma_f32_16x16x16_bf16_rdna4(__builtin_bit_cast(short8, ag), wt_s8, c_acc);
        }
    }
}

// Dedicated zero-branch single-bucket subformat 22 + EXP8_16 software-pipelined inner loop for aligned
// BF16 activations ((act_dt == BF16) && ((K & 63) == 0)) using burst-unrolled 16-cycle v_wmma_f32_16x16x16_bf16
// (default !USE_FDOT2, matching hipBLASLt Matrix-Core accumulation) or selectable 1-cycle v_dot2_f32_bf16.
template <bool USE_FDOT2>
static __attribute__((always_inline)) f32 eval_bf16_sub22_uniform_fast_rdna4(
    CGPtr<u32> planes_u32,
    CGPtr<u32> x_nat_raw_u32,
    u32 va_off_b0,
    u32 sc_off_b0,
    u32 aux_off_b0,
    u32 va_slices_b0,
    u32 aux_stride_b0,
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
        u32& sc_raw, u64& cw64, u32& hi32,
        u64& v0, u64& v1, u64& v2, u64& v3,
        i32x4& a0, i32x4& a1, i32x4& a2, i32x4& a3
    ) __attribute__((always_inline)) {
        u32 tid_b = tile_m * num_b64 + blk64;
        u32 s_va_w  = __builtin_amdgcn_readfirstlane((va_off_b0  + tid_b * va_tile_bytes) >> 2u);
        u32 s_sc_w  = __builtin_amdgcn_readfirstlane((sc_off_b0  + tid_b * 16u) >> 2u);
        u32 s_aux_w = __builtin_amdgcn_readfirstlane((aux_off_b0 + tid_b * aux_stride_b0) >> 2u);
        CGPtr<u64> va_p64 = (CGPtr<u64>)ptr_add_g_u32_masked(planes_u32, s_va_w + lane * 2u);
        CGPtr<u32> sc_p32 = ptr_add_g_u32_masked(planes_u32, s_sc_w);
        CGPtr<u32> aux_p32 = ptr_add_g_u32_masked(planes_u32, s_aux_w);
        V4GPtr xp = (V4GPtr)ptr_add_g_u32_masked(x_nat_raw_u32, blk64 * 32u + half * 4u);
        sc_raw = sc_p32[id16 >> 2u];
        cw64   = va_p64[128u];
        hi32   = aux_p32[lane];
        v0     = va_p64[0u];
        a0     = xp[0u];
        v1     = va_p64[32u];
        a1     = xp[2u];
        v2     = va_p64[64u];
        a2     = xp[4u];
        v3     = va_p64[96u];
        a3     = xp[6u];
    };

    u32 cur_sc = 0u, cur_hi = 0u;
    u64 cur_cw = 0ULL;
    u64 cur_v0 = 0ULL, cur_v1 = 0ULL, cur_v2 = 0ULL, cur_v3 = 0ULL;
    i32x4 cur_a0, cur_a1, cur_a2, cur_a3;
    issue_blk_loads(
        g_wave_init, cur_sc, cur_cw, cur_hi,
        cur_v0, cur_v1, cur_v2, cur_v3, cur_a0, cur_a1, cur_a2, cur_a3);

    #pragma clang loop unroll(disable)
    for (u32 next_blk = g_wave_init + g_stride; next_blk < num_b64; next_blk += g_stride) {
        u32 nxt_sc = 0u, nxt_hi = 0u;
        u64 nxt_cw = 0ULL;
        u64 nxt_v0 = 0ULL, nxt_v1 = 0ULL, nxt_v2 = 0ULL, nxt_v3 = 0ULL;
        i32x4 nxt_a0, nxt_a1, nxt_a2, nxt_a3;
        issue_blk_loads(
            next_blk, nxt_sc, nxt_cw, nxt_hi,
            nxt_v0, nxt_v1, nxt_v2, nxt_v3, nxt_a0, nxt_a1, nxt_a2, nxt_a3);
        __builtin_amdgcn_sched_barrier(0);
        eval_bf16_sub22_blk64_step_rdna4<USE_FDOT2>(
            cur_sc, cur_cw, cur_hi,
            cur_v0, cur_v1, cur_v2, cur_v3,
            cur_a0, cur_a1, cur_a2, cur_a3,
            id16, acc_fdot, c_acc);
        cur_sc = nxt_sc; cur_cw = nxt_cw; cur_hi = nxt_hi;
        cur_v0 = nxt_v0; cur_v1 = nxt_v1; cur_v2 = nxt_v2; cur_v3 = nxt_v3;
        cur_a0 = nxt_a0; cur_a1 = nxt_a1; cur_a2 = nxt_a2; cur_a3 = nxt_a3;
    }

    if constexpr (USE_FDOT2) {
        __builtin_amdgcn_sched_barrier(0);
    }
    eval_bf16_sub22_blk64_step_rdna4<USE_FDOT2>(
        cur_sc, cur_cw, cur_hi,
        cur_v0, cur_v1, cur_v2, cur_v3,
        cur_a0, cur_a1, cur_a2, cur_a3,
        id16, acc_fdot, c_acc);

    return USE_FDOT2 ? sum_halves_f32_permlanex16_rdna4(acc_fdot) : c_acc[0];
}

template <bool USE_FDOT2 = (LSI4_RDNA4_GEMV_BF16_N1_USE_FDOT2 != 0)>
static __attribute__((always_inline)) void run_fused_gemv_bf16_dyadic_n1_fast_rdna4(
    __attribute__((address_space(3))) Rdna4GemvBf16FastLds& lds,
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
    u32 id16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 wg_tile_m = __builtin_amdgcn_workgroup_id_y();
    u32 s_K = __builtin_amdgcn_readfirstlane(K);
    if (s_K == 0u) return;

    u32 s_dt_pk = __builtin_amdgcn_readfirstlane(dtypes_packed);
    u32 s_cf = __builtin_amdgcn_readfirstlane(call_flags);
    bool stagger_rne = ((s_cf & LSI4_MC_CALL_TORCH_STAGE_RNE) != 0u) && (sk_ws_u32 == nullptr);
    u32 eff_M = stagger_rne
        ? (M * 8u - ((s_cf >> LSI4_MC_CALL_SPLITK_SHIFT) & 0x7Fu))
        : M;
    u32 tile_m = stagger_rne
        ? __builtin_amdgcn_readfirstlane(wg_tile_m * 8u + wave_id)
        : wg_tile_m;
    if ((!stagger_rne && wg_tile_m * 16u >= M) || (stagger_rne && tile_m * 16u >= eff_M)) {
        return;
    }

    u32 raw_gz = stagger_rne ? 1u : ((s_cf >> LSI4_MC_CALL_SPLITK_SHIFT) & 0xFFu);
    u32 grid_z = (!stagger_rne && sk_ws_u32 != nullptr && raw_gz > 1u && wg_tile_m < 256u)
        ? ((raw_gz <= 4u) ? raw_gz : 4u) : 1u;
    u32 kz_init = (grid_z > 1u) ? __builtin_amdgcn_workgroup_id_z() : 0u;
    if (kz_init >= grid_z) return;

    u32 g_wave_init = __builtin_amdgcn_readfirstlane(kz_init * 8u + wave_id);
    u32 g_stride = __builtin_amdgcn_readfirstlane(8u * grid_z);
    u32 act_dt = s_dt_pk & 0xFFu;
    bool fast_aligned_x = (act_dt == LSI4_GPU_DTYPE_BF16) && ((s_K & 63u) == 0u);
    u32 num_b_tot = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
    u32 num_b64 = (s_K + 63u) >> 6u;
    CGPtr<u32> tile_dir_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO));
    Rdna4HoistedMcBuckets2 hb = hoist_mc_buckets2_sgpr_rdna4(mc_plan_u32, num_b_tot);
    bool has_csr_wg = ((s_cf & LSI4_MC_CALL_INLINE_CSR) != 0u)
        && ((__builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]) & LSI4_MC_STATIC_HAS_NAT_CSR) != 0u);
    u32 rm = tile_m * 16u + id16;

    bool is_uni_sub22 = (!stagger_rne) && fast_aligned_x && (tile_dir_u32 == nullptr) && (num_b_tot == 1u)
        && ((hb.b0_cfg4 & 0xFFu) == LSI4_GPU_TILE_SUBFMT_PRELIM1_BF16_11B)
        && (((hb.b0_cfg4 >> 8u) & 0xFFu) == LSI4_GPU_TILE_SCALE_EXP8_16);

    f32 my_sum = 0.0f;
    bool pre_csr_handled = false;
    if (__builtin_expect(is_uni_sub22, 1)) {
        u32 va_sl_b0 = (hb.b0_cfg4 >> 16u) & 0xFFu;
        u32 aux_stride_b0 = ((hb.b0_cfg4 >> 24u) & 0xFFu) * 64u;
        my_sum = eval_bf16_sub22_uniform_fast_rdna4<USE_FDOT2>(
            planes_u32, x_nat_raw_u32, hb.b0_va_off, hb.b0_sc_off, hb.b0_aux_off,
            va_sl_b0, aux_stride_b0, tile_m, num_b64, g_wave_init, g_stride, lane);
    } else {
        float8 c_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        f32 c_acc_half = 0.0f;
        f32 extra_acc = 0.0f;
        const u32 __attribute__((address_space(4))) * td_s =
            (const u32 __attribute__((address_space(4))) *)tile_dir_u32;
        bool use_wmma = (!USE_FDOT2) || stagger_rne;
        u32 step_init = stagger_rne ? 0u : g_wave_init;
        u32 step_stride = stagger_rne ? 1u : g_stride;
        u32 blk_start = stagger_rne
            ? stagger_blk_start_linear_n1_rdna4(tile_m, eff_M, s_K, num_b64)
            : 0u;
        Rdna4PreWmmaBf16CsrWave csr_st = init_pre_wmma_bf16_csr_wave_rdna4(
            stagger_rne && ((s_cf & LSI4_MC_CALL_INLINE_CSR) != 0u),
            mc_plan_u32, num_b_tot, rm, eff_M, blk_start);
        pre_csr_handled = csr_st.csr_handled;

        #pragma clang loop unroll(disable)
        for (u32 step = step_init; step < num_b64; step += step_stride) {
            u32 blk64 = stagger_rne ? wrap_blk64_rdna4(blk_start, step, num_b64) : step;
            if (csr_st.wave_any_csr && blk64 == 0u) {
                csr_st.csr_cur = csr_st.csr_beg;
            }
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
            u32 eff_sub = cfg4 & 0xFFu;
            if (eff_sub == LSI4_GPU_TILE_SUBFMT_T0_ZERO) continue;
            u32 scf_0 = (cfg4 >> 8u) & 0xFFu;

            i32x4 a0, a1, a2, a3;
            load_raw_act_blk64_quad_g_rdna4<true>(
                x_nat_raw_u32, 0u, blk64, half, s_K, act_dt, fast_aligned_x, a0, a1, a2, a3);
            CGPtr<u64> va_p64 = (CGPtr<u64>)ptr_add_g_u32_masked(va_base_u32, lane * 2u);
            u64 v0 = va_p64[0u], v1 = va_p64[32u], v2 = va_p64[64u], v3 = va_p64[96u];
            u64 w4_64 = va_p64[128u];
            bool is_sub22 = (eff_sub == LSI4_GPU_TILE_SUBFMT_PRELIM1_BF16_11B);

            if (__builtin_expect(is_sub22 && !csr_st.wave_any_csr, 1)) {
                u32 et = resolve_dyadic_1wmma_etop_rdna4<true>(eff_sub, scf_0, sc_base_u32, id16);
                u64 cw64 = w4_64;
                u32 hi32 = aux_base_u32[lane];

                #pragma unroll
                for (u32 g = 0u; g < 4u; ++g) {
                    u64 vg = (g == 0u) ? v0 : ((g == 1u) ? v1 : ((g == 2u) ? v2 : v3));
                    i32x4 ag = (g == 0u) ? a0 : ((g == 1u) ? a1 : ((g == 2u) ? a2 : a3));
                    i32x2 w0_p = {(i32)(u32)vg, (i32)(u32)(vg >> 32u)};
                    u32 cw16 = (u32)((cw64 >> (g * 16u)) & 0xFFFFULL);
                    u32 hi8 = (hi32 >> (g * 8u)) & 0xFFu;
                    short8 wt_s8 = unpack_bf16_subfmt22_short8_rdna4<true>(et, w0_p, cw16, hi8);
                    if constexpr (USE_FDOT2) {
                        if (use_wmma) {
                            c_acc = wmma_f32_16x16x16_bf16_rdna4(__builtin_bit_cast(short8, ag), wt_s8, c_acc);
                        } else {
                            c_acc_half = fdot2_short8_rdna4(ag, wt_s8, c_acc_half);
                        }
                    } else {
                        c_acc = wmma_f32_16x16x16_bf16_rdna4(__builtin_bit_cast(short8, ag), wt_s8, c_acc);
                    }
                }
            } else {
                u64 nw01 = w4_64;
                u64 nw23 = is_sub22 ? 0ULL : va_p64[160u];
                u32 hi32 = is_sub22 ? aux_base_u32[lane] : 0u;
                bool needs_ts21 = (!is_sub22) && dyadic_1wmma_needs_ts_postscale21_rdna4(eff_sub, scf_0);
                u32 ts = needs_ts21 ? load_tile_scale_bits_g_at_rdna4(sc_base_u32, scf_0, id16, 0u) : 0x3F800000u;
                u32 et_eff = resolve_dyadic_1wmma_etop_rdna4<true>(eff_sub, scf_0, sc_base_u32, id16);
                if (needs_ts21 && (ts & 0x7FFFFFFFu) == 0u) et_eff = 0u;
                bool row_ps = (!is_sub22) && dyadic_1wmma_row_prescaled_rdna4<true>(eff_sub, et_eff);
                bool direct_c = is_sub22 || ((!needs_ts21) && ((__builtin_amdgcn_ballot_w32(row_ps) & 0xFFFFu) == 0u));

                float8 tile_c8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                f32 tile_sum_half = 0.0f;
                #pragma clang loop unroll(disable)
                for (u32 g = 0u; g < 4u; ++g) {
                    u64 vg = (g == 0u) ? v0 : ((g == 1u) ? v1 : ((g == 2u) ? v2 : v3));
                    i32x4 ag = (g == 0u) ? a0 : ((g == 1u) ? a1 : ((g == 2u) ? a2 : a3));
                    i32x2 w0_p = {(i32)(u32)vg, (i32)(u32)(vg >> 32u)};
                    short8 wt_s8;
                    if (is_sub22) {
                        u32 cw16 = (u32)((nw01 >> (g * 16u)) & 0xFFFFULL);
                        u32 hi8 = (hi32 >> (g * 8u)) & 0xFFu;
                        wt_s8 = unpack_bf16_subfmt22_short8_rdna4<true>(et_eff, w0_p, cw16, hi8);
                    } else {
                        u64 nwp = (g < 2u) ? nw01 : nw23;
                        u32 nw = ((g & 1u) == 0u) ? (u32)nwp : (u32)(nwp >> 32u);
                        wt_s8 = unpack_bf16_subfmt21_or_16_short8_rdna4<true>(eff_sub, et_eff, w0_p, nw, 0u);
                    }
                    wt_s8 = patch_wt_s8_bf16_csr_rdna4(wt_s8, csr_st, blk64, g, half);
                    if (use_wmma) {
                        float8 base_c8 = direct_c ? c_acc : tile_c8;
                        float8 next_c8 = wmma_f32_16x16x16_bf16_rdna4(__builtin_bit_cast(short8, ag), wt_s8, base_c8);
                        if (direct_c) c_acc = next_c8;
                        else tile_c8 = next_c8;
                    } else if (direct_c) {
                        c_acc_half = fdot2_short8_rdna4(ag, wt_s8, c_acc_half);
                    } else {
                        tile_sum_half = fdot2_short8_rdna4(ag, wt_s8, tile_sum_half);
                    }
                }
                if (!direct_c) {
                    f32 tile_sum = use_wmma ? tile_c8[0] : sum_halves_f32_permlanex16_rdna4(tile_sum_half);
                    if (lane < 16u) {
                        f32 row_mul = needs_ts21
                            ? (((ts & 0x7FFFFFFFu) == 0u || (ts & 0x7FFFFFFFu) >= 0x7F800000u)
                                ? 0.0f : __builtin_amdgcn_ldexpf(u32_to_f32(ts), 21))
                            : (row_ps ? 0.00390625f : 1.0f);
                        extra_acc = __builtin_fmaf(tile_sum, row_mul, extra_acc);
                    }
                }
            }
        }
        my_sum = (use_wmma ? c_acc[0] : sum_halves_f32_permlanex16_rdna4(c_acc_half)) + extra_acc;
    }

    f32 acc = my_sum;
    if (!stagger_rne) {
        bool do_csr_here = has_csr_wg && (kz_init == 0u);
        if (do_csr_here) {
            accum_nat_csr_f32_wg256_coalesced_rdna4(
                lds.csr_row, mc_plan_u32, x_nat_raw_u32, 0u, act_dt,
                wg_tile_m * 16u, M, s_K, wave_id, lane);
        }

        if (lane < 16u) {
            lds.red_f32[wave_id][lane] = my_sum;
        }
        _strict_barrier();
        if (wave_id != 0u) return;

        if (lane < 16u) {
            acc = ((lds.red_f32[0u][lane] + lds.red_f32[1u][lane]) + (lds.red_f32[2u][lane] + lds.red_f32[3u][lane]))
                + ((lds.red_f32[4u][lane] + lds.red_f32[5u][lane]) + (lds.red_f32[6u][lane] + lds.red_f32[7u][lane]));
            if (do_csr_here) {
                acc += lds.csr_row[lane];
            }
        }

        if (!splitk_gridz_reduce_f32_row16_rdna4(sk_ws_u32, wg_tile_m, grid_z, kz_init, lane, acc)) {
            return;
        }
    } else if (has_csr_wg && !pre_csr_handled && lane < 16u && rm < eff_M) {
        accum_nat_csr_f32_strided_g_rdna4(
            mc_plan_u32, x_nat_raw_u32, 0u, act_dt, rm, eff_M, s_K, 0u, 1u, acc);
    }

    if (lane < 16u && rm < eff_M) {
        apply_post_scale_bias_and_store_row16_f32_rdna4(
            acc, bias_u32, out_u32, ps_sig32, ps_exp_flags,
            s_dt_pk, s_cf, 0u, eff_M, lane, rm, eff_M);
    }
}

static __attribute__((always_inline)) void run_fused_gemv_bf16_dyadic_fast_rdna4(
    __attribute__((address_space(3))) Rdna4GemvBf16FastLds& lds,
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
    bool fast_aligned_x = (act_dt == LSI4_GPU_DTYPE_BF16) && ((s_K & 63u) == 0u);
    u32 tok_base = __builtin_amdgcn_readfirstlane(tok_n * s_K);
    u32 num_b_tot = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT]);
    u32 num_b64 = (s_K + 63u) >> 6u;
    CGPtr<u32> tile_dir_u32 = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO));
    const u32 __attribute__((address_space(4))) * td_s =
        (const u32 __attribute__((address_space(4))) *)tile_dir_u32;
    Rdna4HoistedMcBuckets2 hb = hoist_mc_buckets2_sgpr_rdna4(mc_plan_u32, num_b_tot);
    bool has_csr_wg = ((s_cf & LSI4_MC_CALL_INLINE_CSR) != 0u)
        && ((__builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]) & LSI4_MC_STATIC_HAS_NAT_CSR) != 0u);

    float8 c_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    f32 extra_acc = 0.0f;

    #pragma clang loop unroll(disable)
    for (u32 blk64 = kw_id; blk64 < num_b64; blk64 += n_kw) {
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
        u32 eff_sub = cfg4 & 0xFFu;
        if (eff_sub == LSI4_GPU_TILE_SUBFMT_T0_ZERO) continue;
        u32 scf_0 = (cfg4 >> 8u) & 0xFFu;

        i32x4 a0, a1, a2, a3;
        load_raw_act_blk64_quad_g_rdna4<true>(
            x_nat_raw_u32, tok_base, blk64, half, s_K, act_dt, fast_aligned_x, a0, a1, a2, a3);
        CGPtr<u64> va_p64 = (CGPtr<u64>)ptr_add_g_u32_masked(va_base_u32, lane * 2u);
        u64 v0 = va_p64[0u], v1 = va_p64[32u], v2 = va_p64[64u], v3 = va_p64[96u];
        u64 w4_64 = va_p64[128u];

        if (__builtin_expect(eff_sub == LSI4_GPU_TILE_SUBFMT_PRELIM1_BF16_11B, 1)) {
            u32 et = resolve_dyadic_1wmma_etop_rdna4<true>(eff_sub, scf_0, sc_base_u32, id16);
            u64 cw64 = w4_64;
            u32 hi32 = aux_base_u32[lane];

            #pragma unroll
            for (u32 g = 0u; g < 4u; ++g) {
                u64 vg = (g == 0u) ? v0 : ((g == 1u) ? v1 : ((g == 2u) ? v2 : v3));
                i32x4 ag = (g == 0u) ? a0 : ((g == 1u) ? a1 : ((g == 2u) ? a2 : a3));
                i32x2 w0_p = {(i32)(u32)vg, (i32)(u32)(vg >> 32u)};
                u32 cw16 = (u32)((cw64 >> (g * 16u)) & 0xFFFFULL);
                u32 hi8 = (hi32 >> (g * 8u)) & 0xFFu;
                short8 wt_s8 = unpack_bf16_subfmt22_short8_rdna4<true>(et, w0_p, cw16, hi8);
                c_acc = wmma_f32_16x16x16_bf16_rdna4(__builtin_bit_cast(short8, ag), wt_s8, c_acc);
            }
        } else {
            u64 nw01 = w4_64, nw23 = va_p64[160u];
            bool needs_ts21 = dyadic_1wmma_needs_ts_postscale21_rdna4(eff_sub, scf_0);
            u32 ts = needs_ts21 ? load_tile_scale_bits_g_at_rdna4(sc_base_u32, scf_0, id16, 0u) : 0x3F800000u;
            u32 et_eff = resolve_dyadic_1wmma_etop_rdna4<true>(eff_sub, scf_0, sc_base_u32, id16);
            if (needs_ts21 && (ts & 0x7FFFFFFFu) == 0u) et_eff = 0u;
            bool row_ps = dyadic_1wmma_row_prescaled_rdna4<true>(eff_sub, et_eff);
            bool direct_c = (!needs_ts21) && ((__builtin_amdgcn_ballot_w32(row_ps) & 0xFFFFu) == 0u);

            float8 tile_c8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (u32 g = 0u; g < 4u; ++g) {
                u64 vg = (g == 0u) ? v0 : ((g == 1u) ? v1 : ((g == 2u) ? v2 : v3));
                i32x4 ag = (g == 0u) ? a0 : ((g == 1u) ? a1 : ((g == 2u) ? a2 : a3));
                i32x2 w0_p = {(i32)(u32)vg, (i32)(u32)(vg >> 32u)};
                u64 nwp = (g < 2u) ? nw01 : nw23;
                u32 nw = ((g & 1u) == 0u) ? (u32)nwp : (u32)(nwp >> 32u);
                short8 wt_s8 = unpack_bf16_subfmt21_or_16_short8_rdna4<true>(eff_sub, et_eff, w0_p, nw, 0u);
                float8 base_c8 = direct_c ? c_acc : tile_c8;
                float8 next_c8 = wmma_f32_16x16x16_bf16_rdna4(__builtin_bit_cast(short8, ag), wt_s8, base_c8);
                if (direct_c) c_acc = next_c8;
                else tile_c8 = next_c8;
            }
            if (!direct_c && lane < 16u) {
                f32 row_mul = needs_ts21
                    ? (((ts & 0x7FFFFFFFu) == 0u || (ts & 0x7FFFFFFFu) >= 0x7F800000u)
                        ? 0.0f : __builtin_amdgcn_ldexpf(u32_to_f32(ts), 21))
                    : (row_ps ? 0.00390625f : 1.0f);
                extra_acc = __builtin_fmaf(tile_c8[0], row_mul, extra_acc);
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

// Single-token (N = 1) stripped-argument fast-inference BF16 dyadic decode GEMV entrypoint.
// Reconstructs bit-exact IEEE-754 BF16 weights via 32-bit VGPR VOP3P 2x16-bit bitfield ops feeding
// burst-unrolled 16-cycle v_wmma_f32_16x16x16_bf16 (or compile-time selectable v_dot2_f32_bf16)
// with balanced pairwise wave summation and self-resetting grid_z Split-K.
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_bf16_dyadic_n1_fast_rdna4.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_bf16_dyadic_n1(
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
    __lds Rdna4GemvBf16FastLds lds;
    run_fused_gemv_bf16_dyadic_n1_fast_rdna4<>(
        lds, planes_u32, mc_plan_u32, x_nat_raw_u32, bias_u32, out_u32,
        ps_sig32, ps_exp_flags, M, K, dtypes_packed, call_flags, sk_ws_u32);
}

// Multi-token (2 <= N <= 4) stripped-argument fast-inference BF16 dyadic decode GEMV entrypoint.
// Reconstructs bit-exact IEEE-754 BF16 weights via 32-bit VGPR VOP3P 2x16-bit bitfield ops feeding
// single-instruction 16-cycle v_wmma_f32_16x16x16_bf16 with zero lookup tables or strict branches.
// Used by: engine/src/backends/hip/kernel_launchers.rs (launch_rdna4_fused_gemv_strided).
// Calls: run_fused_gemv_bf16_dyadic_fast_rdna4.
extern "C" LSI4_RDNA4_REQD_WG256
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(96)))
void lsi4_rdna4_fused_gemv_bf16_dyadic(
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
    __lds Rdna4GemvBf16FastLds lds;
    run_fused_gemv_bf16_dyadic_fast_rdna4(
        lds, planes_u32, mc_plan_u32, x_nat_raw_u32, bias_u32, out_u32,
        ps_sig32, ps_exp_flags, M, N, K, dtypes_packed, call_flags, out_row_stride);
}

#pragma clang diagnostic pop
