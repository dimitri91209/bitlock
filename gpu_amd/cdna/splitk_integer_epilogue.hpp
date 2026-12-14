// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_CDNA_SPLITK_INTEGER_EPILOGUE_HPP
#define LSI4_GPU_AMD_CDNA_SPLITK_INTEGER_EPILOGUE_HPP

// gpu_amd/cdna/splitk_integer_epilogue.hpp — Stage 4 (Instinct CDNA 3/4 Wave64): Coalesced
// Associative Sticky-Integer Split-K Reduction & Typed Round-to-Nearest-Even Output Epilogues.
//
// What this module computes:
//   Wraps the canonical shared epilogue implementations in gpu_amd/include/splitk_epilogue_common.hpp
//   as exported AMD Instinct CDNA 3/4 (gfx942, gfx950) Wave64 kernel entrypoints:
//     1. lsi4_cdna_splitk_reduce_epilogue: Legacy deterministic FP32 Split-K summation epilogue.
//     2. lsi4_cdna_epilogue_f32_to_out: General [N_tokens, M_out] row-major output conversion from
//        column-major or row-major FP32/INT32 accumulators with post_scale_f32 and optional bias.
//     3. lsi4_cdna_splitk_reduce_sticky_epilogue: Associative dtype-matched pure-integer Split-K
//        reduction over StickySplitKPartI64 (non-FP32 Policy A) with optional inline Compressed
//        Sparse Row strips, single-step 56-bit integer post-scale, and strided RNE output.
//     4. lsi4_cdna_splitk_reduce_sticky_fp32_epilogue: Associative pure-integer Split-K reduction
//        over StickySplitKPartU128 (2 x u64, exclusively for FP32 Policy A).
//
// Why its math is exact:
//   Merging StickySplitKPartI64 / StickySplitKPartU128 slices in ascending kz = 0 .. split_k - 1
//   preserves the exact sticky bit across arbitrary Split-K partition counts (Split-K = 1, 2, 4,
//   8, 16, 256 are bit-identical), followed by one IEEE-754 ties-to-even RNE step packed via
//   32-bit v_perm_b32(0x07060302) with zero 16-bit sub-register True16 instructions.
//
// Used by:
//   - Included sixth in chronological execution order by gpu_amd/lsi4_cdna_instinct.cpp
//   - Launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/linear_executor.rs
//
// Calls:
//   - splitk_reduce_epilogue_common, epilogue_f32_to_out_common, and
//     splitk_reduce_sticky_epilogue_common in gpu_amd/include/splitk_epilogue_common.hpp.

#include "../include/splitk_epilogue_common.hpp"

// Coalesced 256-thread Split-K partial-sum reduction + hoisted row scale + bias + typed
// round-to-nearest-even BF16 / FP16 / FP32 output epilogue for Instinct CDNA 3/4.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_splitk_reduce_epilogue.
// Calls: splitk_reduce_epilogue_common.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_splitk_reduce_epilogue(
    const f32* __restrict__ c_part_f32,
    const u32* __restrict__ mc_plan_u32,
    const u32* __restrict__ bias_u32,
    u32* __restrict__ out_u32,
    f32 tot_post,
    u32 M,
    u32 N,
    u32 split_k,
    u32 dtypes_packed,
    u32 call_flags
) {
    splitk_reduce_epilogue_common(
        c_part_f32, mc_plan_u32, bias_u32, out_u32, tot_post, M, N, split_k, dtypes_packed, call_flags);
}

// General 64-thread [N_tokens, M_out] row-major output epilogue converting FP32 or INT32
// accumulators to round-to-nearest-even BF16, FP16, or FP32 outputs on Instinct CDNA 3/4.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_epilogue_f32_to_out.
// Calls: epilogue_f32_to_out_common.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_epilogue_f32_to_out(
    const f32* __restrict__ c_acc,
    const u32* __restrict__ bias_u32,
    u32* __restrict__ out_u32,
    f32 post_scale_f32,
    u32 M,
    u32 N,
    u32 bias_dtype,
    u32 out_dtype,
    u32 c_is_row_major
) {
    epilogue_f32_to_out_common(
        c_acc, bias_u32, out_u32, post_scale_f32, M, N, bias_dtype, out_dtype, c_is_row_major);
}

// Wave64 zero-spill associative pure-integer Split-K reduction over StickySplitKPartU128 (FP32)
// packing all loop-spanning flags into one VGPR while delegating math to splitk_epilogue_common.hpp.
static __attribute__((always_inline)) void cdna_splitk_reduce_sticky_u128_epilogue(
    const void* __restrict__ c_part_raw,
    const u32* __restrict__ mc_plan_u32,
    const u32* __restrict__ x_nat_raw_u32,
    const f32* __restrict__ x_h64_f32,
    const u32* __restrict__ bias_u32,
    u32* __restrict__ out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 split_k,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride
) {
    u32 gid = opaque_u32_v(__builtin_amdgcn_workgroup_id_x()) * 256u + opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 total_elems = N * M;
    u32 x_dtype = opaque_u32_v(dtypes_packed & w64_vgpr_const(0xFFu));
    u32 out_dtype = opaque_u32_v((dtypes_packed >> 8u) & w64_vgpr_const(0xFFu));
    u32 bias_dtype = opaque_u32_v((dtypes_packed >> 16u) & w64_vgpr_const(0xFFu));
    u32 out_odd = opaque_u32_v((dtypes_packed >> 24u) & 1u);
    u32 eff_stride = (out_row_stride >= out_odd + M) ? out_row_stride : (out_odd + M);

    const u32* row_sc_u32 = nullptr;
    u32 row_sc_dt = 0u;
    u32 st_flags = 0u;
    if (mc_plan_u32 != nullptr) {
        st_flags = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
        u32 cfg0 = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
        if ((st_flags & w64_vgpr_const(LSI4_MC_STATIC_HAS_COMPANION)) != 0u
            && opaque_u32_v((cfg0 >> 16u) & w64_vgpr_const(0xFFu)) == LSI4_GPU_COMP_SCALE_PER_ROW
            && opaque_u32_v((cfg0 >> 8u) & w64_vgpr_const(0xFFu)) == 0u) {
            row_sc_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_SCALE_PTR_LO));
            row_sc_dt = opaque_u32_v(cfg0 & w64_vgpr_const(0xFFu));
        }
    }

    // sfl: bit0=acc_mode, bit1=run_csr, bit2=is_f32_out, bit3=has_rsc
    u32 sfl = opaque_u32_v(
        (((call_flags & LSI4_MC_CALL_ACCUMULATE) != 0u) ? 1u : 0u)
        | (((call_flags & LSI4_MC_CALL_INLINE_CSR) != 0u) ? 2u : 0u)
        | ((out_dtype == LSI4_GPU_DTYPE_F32) ? 4u : 0u)
        | ((row_sc_u32 != nullptr) ? 8u : 0u));

    const StickySplitKPartU128* part_u128 = (const StickySplitKPartU128*)c_part_raw;
    u32 k_chunks = opaque_u32_v(split_k & w64_vgpr_const(0xFFFFu));
    u32 num_fams = opaque_u32_v((split_k >> 16u) & w64_vgpr_const(0xFFu));
    if (num_fams == 0u) num_fams = 1u;
    u32 i64_fam_mask = opaque_u32_v(split_k >> 24u);
    u32 num_b64 = (K + 63u) >> 6u;

    u32 base_elem = ((sfl & 4u) != 0u) ? gid : (gid * 2u);
    if (base_elem >= total_elems) return;
    u32 n_pair = ((sfl & 4u) != 0u) ? 1u : ((base_elem + 1u < total_elems) ? 2u : 1u);
    u32 h0 = 0u, h1 = 0u, dst0 = 0u, dst1 = 0u;

    #pragma clang loop unroll(disable)
    for (u32 pk = 0u; pk < n_pair; ++pk) {
        u32 elem_idx = base_elem + pk;
        u32 tok_n = elem_idx / M;
        u32 rm = elem_idx - tok_n * M;
        u32 dst_idx = tok_n * eff_stride + out_odd + rm;

        u32 rsc_bits = ((sfl & 8u) != 0u) ? load_scale_val_f32_bits_int(row_sc_u32, rm, row_sc_dt) : w64_vgpr_const(0x3F800000u);
        u64 comb_sig56 = 0ULL;
        i32 comb_exp = 0;
        u32 neg_scale = 0u, is_zero_sc = 0u, nf_sc_bits = 0u;
        combine_post_sig32_and_row_sc_int(
            ps_sig32, ps_exp_flags, (sfl & 8u) != 0u, rsc_bits,
            comb_sig56, comb_exp, neg_scale, is_zero_sc, nf_sc_bits);
        comb_exp = (i32)opaque_u32_v((u32)comb_exp);
        neg_scale = opaque_u32_v(neg_scale);
        is_zero_sc = opaque_u32_v(is_zero_sc);
        nf_sc_bits = opaque_u32_v(nf_sc_bits);

        u32 sum_nonfin = 0u;
        u32 zero_neg128 = 0u;
        StickySuperAccI128 s128 = sticky_superacc_i128_zero();

        #pragma clang loop unroll(disable)
        for (u32 st_step = 0u; st_step < 6u; ++st_step) {
            if (st_step == 3u) {
                bool sz = ((s128.hi | s128.lo) == 0ULL);
                if (sum_nonfin != 0u || nf_sc_bits != 0u) {
                    u32 lhs = (sum_nonfin != 0u) ? sum_nonfin : (sz ? 0u : (((s128.sign & 1u) << 31u) | w64_vgpr_const(0x3F800000u)));
                    u32 rhs = (nf_sc_bits != 0u) ? nf_sc_bits : ((is_zero_sc != 0u ? 0u : w64_vgpr_const(0x3F800000u)) | (neg_scale << 31u));
                    sum_nonfin = ieee_nonfin_mul_bits_int(lhs, rhs);
                    s128 = sticky_superacc_i128_zero();
                } else if (sz || is_zero_sc != 0u) {
                    zero_neg128 = ((s128.sign & 1u) ^ neg_scale) & 1u;
                    s128 = sticky_superacc_i128_zero();
                } else {
                    s128 = apply_int_post_scale_sig56_u128(s128, comb_sig56, comb_exp, neg_scale);
                }
                continue;
            }
            if ((st_step == 1u || st_step == 2u) && (((sfl & 2u) == 0u) || mc_plan_u32 == nullptr)) continue;
            if (st_step == 4u && (bias_u32 == nullptr || bias_dtype == 0u)) continue;
            if (st_step == 5u && ((sfl & 1u) == 0u)) continue;

            u32 iter_beg = 0u, iter_end = 1u;
            const u32* csr_ck = nullptr;
            const u32* csr_cv = nullptr;
            const u32* csr_xp = nullptr;
            u32 csr_xstr = K, csr_xdt = x_dtype;
            if (st_step == 0u) {
                iter_end = (u32)__builtin_amdgcn_readfirstlane(k_chunks * num_fams);
            } else if (st_step <= 2u) {
                bool is_h64 = (st_step == 1u);
                csr_xp = is_h64 ? (const u32*)x_h64_f32 : x_nat_raw_u32;
                bool act_c = is_h64 ? (((st_flags & w64_vgpr_const(LSI4_MC_STATIC_HAS_H64_CSR)) != 0u) && csr_xp != nullptr)
                                    : (((st_flags & w64_vgpr_const(LSI4_MC_STATIC_HAS_NAT_CSR)) != 0u) && csr_xp != nullptr);
                if (!act_c) continue;
                u32 ro_w = is_h64 ? LSI4_MC_WORD_H64_CSR_ROW_OFF_PTR_LO : LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO;
                const u32* ro = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_u32, ro_w));
                csr_ck = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_u32, ro_w + 2u));
                csr_cv = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_u32, ro_w + 4u));
                if (ro == nullptr || csr_ck == nullptr || csr_cv == nullptr) continue;
                csr_xstr = is_h64 ? (num_b64 * 64u) : K;
                csr_xdt  = is_h64 ? LSI4_GPU_DTYPE_F32 : x_dtype;
                iter_beg = ro[rm]; iter_end = ro[rm + 1u];
            }

            #pragma clang loop unroll(disable)
            for (u32 it = iter_beg; it < iter_end; ++it) {
                StickySuperAccI128 rhs128 = sticky_superacc_i128_zero();
                u32 tnf = 0u, post_z_u = 0u, post_z_sgn = 0u;

                if (st_step == 0u) {
                    u32 kz = it / num_fams;
                    u32 fm = it - kz * num_fams;
                    u32 slot_idx = (fm * k_chunks + kz) * total_elems + elem_idx;
                    if (((i64_fam_mask >> fm) & 1u) != 0u) {
                        StickySplitKPartI64 p64 = *((const StickySplitKPartI64*)(part_u128 + slot_idx));
                        tnf = p64.nonfin_bits;
                        rhs128 = sticky_superacc_i128_from_i64(p64.acc, p64.exp2);
                    } else {
                        StickySplitKPartU128 p = part_u128[slot_idx];
                        tnf = p.nonfin_bits;
                        rhs128 = StickySuperAccI128{p.sign & 1u, 0u, p.hi, p.lo, p.exp2};
                    }
                } else if (st_step <= 2u) {
                    u32 col = csr_ck[it];
                    if (col >= csr_xstr) continue;
                    u32 xb = load_float_elem_f32_bits_int(csr_xp, tok_n * csr_xstr + col, csr_xdt);
                    u32 wb = csr_cv[it];
                    u32 xmag = xb & w64_vgpr_const(0x7FFFFFFFu);
                    if (xmag >= w64_vgpr_const(0x7F800000u)) {
                        tnf = ((wb & w64_vgpr_const(0x7FFFFFFFu)) == 0u) ? w64_vgpr_const(0x7FC00000u) : ((xb ^ (wb & w64_vgpr_const(0x80000000u))) | ((xmag > w64_vgpr_const(0x7F800000u)) ? w64_vgpr_const(0x00400000u) : 0u));
                    } else {
                        StickyAccI64 xs = unpack_ieee_f32_bits_to_sticky_i64(xb);
                        StickyAccI64 ws = unpack_ieee_f32_bits_to_sticky_i64(wb);
                        if (xs.acc != 0LL && ws.acc != 0LL) {
                            rhs128 = sticky_superacc_i128_from_i64(ws.acc * xs.acc, ws.exp2 + xs.exp2);
                        }
                    }
                } else {
                    u32 ab = load_float_elem_f32_bits_int((st_step == 4u) ? bias_u32 : out_u32, (st_step == 4u) ? rm : dst_idx, (st_step == 4u) ? bias_dtype : out_dtype);
                    u32 amag = ab & w64_vgpr_const(0x7FFFFFFFu);
                    if (amag >= w64_vgpr_const(0x7F800000u)) {
                        tnf = ab;
                    } else if (amag == 0u) {
                        post_z_u = 1u;
                        post_z_sgn = ab >> 31u;
                    } else {
                        StickyAccI64 at = unpack_ieee_f32_bits_to_sticky_i64(ab);
                        rhs128 = sticky_superacc_i128_from_i64(at.acc, at.exp2);
                    }
                }

                if (tnf != 0u || (st_step >= 4u && sum_nonfin != 0u)) {
                    u32 lhs = (sum_nonfin != 0u) ? sum_nonfin : (((s128.hi | s128.lo) == 0ULL) ? (zero_neg128 << 31u) : ((s128.sign != 0u) ? w64_vgpr_const(0xBF800000u) : w64_vgpr_const(0x3F800000u)));
                    sum_nonfin = (st_step < 4u && sum_nonfin == 0u) ? tnf : ieee_nonfin_add_bits_int(lhs, (tnf != 0u) ? tnf : (post_z_sgn << 31u));
                } else if (post_z_u != 0u) {
                    if ((s128.hi | s128.lo) == 0ULL) zero_neg128 &= post_z_sgn;
                } else if ((rhs128.hi | rhs128.lo) != 0ULL) {
                    s128 = sticky_superacc_i128_merge(s128, rhs128);
                    if (st_step >= 4u && (s128.hi | s128.lo) == 0ULL) zero_neg128 = 0u;
                }
            }
        }

        StickyAccI64 fin64 = sticky_superacc_i128_to_sticky_i64(s128);
        u32 val = (sum_nonfin == 0u && fin64.acc == 0LL)
            ? ((zero_neg128 != 0u) ? (((sfl & 4u) != 0u) ? w64_vgpr_const(0x80000000u) : w64_vgpr_const(0x8000u)) : 0u)
            : encode_sticky_or_nonfin_to_dtype_int(fin64, sum_nonfin, out_dtype);
        if (pk == 0u) { h0 = val; dst0 = dst_idx; }
        else          { h1 = val; dst1 = dst_idx; }
    }

    if ((sfl & 4u) != 0u) {
        out_u32[dst0] = h0;
        return;
    }
    if (n_pair == 2u && ((sfl & 1u) == 0u) && ((dst0 & 1u) == 0u) && (dst1 == dst0 + 1u)) {
        out_u32[dst0 >> 1u] = pack_u16_pair_perm_07060302(h0, h1);
    } else {
        atomic_write_u16_slot_v3(out_u32, dst0, h0);
        if (n_pair == 2u) {
            atomic_write_u16_slot_v3(out_u32, dst1, h1);
        }
    }
}

// Associative dtype-matched pure-integer Split-K reduction over StickySplitKPartI64 (non-FP32)
// with optional inline Compressed Sparse Row strips, 56-bit integer post-scale, and strided RNE.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_splitk_reduce_sticky_epilogue.
// Calls: splitk_reduce_sticky_epilogue_common<false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_splitk_reduce_sticky_epilogue(
    const void* __restrict__ c_part_raw,
    const u32* __restrict__ mc_plan_u32,
    const u32* __restrict__ x_nat_raw_u32,
    const f32* __restrict__ x_h64_f32,
    const u32* __restrict__ bias_u32,
    u32* __restrict__ out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 split_k,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride
) {
    splitk_reduce_sticky_epilogue_common<false>(
        pin_ptr_to_vgpr(c_part_raw),
        pin_ptr_to_vgpr(mc_plan_u32),
        pin_ptr_to_vgpr(x_nat_raw_u32),
        (const f32*)pin_ptr_to_vgpr(x_h64_f32),
        pin_ptr_to_vgpr(bias_u32),
        (u32*)pin_ptr_to_vgpr(out_u32),
        opaque_u32_v(ps_sig32),
        opaque_u32_v(ps_exp_flags),
        opaque_u32_v(M),
        opaque_u32_v(N),
        opaque_u32_v(K),
        opaque_u32_v(split_k),
        opaque_u32_v(dtypes_packed),
        opaque_u32_v(call_flags),
        opaque_u32_v(out_row_stride));
}

// Associative pure-integer Split-K reduction over StickySplitKPartU128 (exclusively for FP32)
// with optional inline Compressed Sparse Row strips, 56-bit integer post-scale, and strided RNE.
// Used by: engine/src/backends/hip/kernel_launchers.rs::fn_splitk_reduce_sticky_fp32_epilogue.
// Calls: cdna_splitk_reduce_sticky_u128_epilogue.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_splitk_reduce_sticky_fp32_epilogue(
    const void* __restrict__ c_part_raw,
    const u32* __restrict__ mc_plan_u32,
    const u32* __restrict__ x_nat_raw_u32,
    const f32* __restrict__ x_h64_f32,
    const u32* __restrict__ bias_u32,
    u32* __restrict__ out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 split_k,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride
) {
    cdna_splitk_reduce_sticky_u128_epilogue(
        pin_ptr_to_vgpr(c_part_raw),
        pin_ptr_to_vgpr(mc_plan_u32),
        pin_ptr_to_vgpr(x_nat_raw_u32),
        (const f32*)pin_ptr_to_vgpr(x_h64_f32),
        pin_ptr_to_vgpr(bias_u32),
        (u32*)pin_ptr_to_vgpr(out_u32),
        opaque_u32_v(ps_sig32),
        opaque_u32_v(ps_exp_flags),
        opaque_u32_v(M),
        opaque_u32_v(N),
        opaque_u32_v(K),
        opaque_u32_v(split_k),
        opaque_u32_v(dtypes_packed),
        opaque_u32_v(call_flags),
        opaque_u32_v(out_row_stride));
}

#endif // LSI4_GPU_AMD_CDNA_SPLITK_INTEGER_EPILOGUE_HPP
