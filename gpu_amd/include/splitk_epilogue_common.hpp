// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_SPLITK_EPILOGUE_COMMON_HPP
#define LSI4_GPU_AMD_SPLITK_EPILOGUE_COMMON_HPP

// gpu_amd/include/splitk_epilogue_common.hpp — Shared Pure-Integer Sticky Split-K Reduction,
// (sig24_u32, exp2_i16) Post-Scale Application & Single-Step Round-to-Nearest-Even Output Epilogues.
//
// What this module computes:
//   Defines once for both AMD RDNA 4 (gfx1201, gfx1200) and Instinct CDNA 3/4 (gfx942, gfx950)
//   using 100% pure integer arithmetic (zero floating-point instructions, zero True16 ops):
//     1. splitk_reduce_sticky_i64_epilogue_common: Coalesced deterministic Split-K reduction over
//        StickyAccI64 partial buffers (Split-K = 1 bit-identical to Split-K = 4..256), integer
//        Lsi4IntPostScale multiplication, integer-unpacked bias/accumulate merge, and single-step
//        NaN-safe integer RNE output conversion to BF16, FP16, or FP32 via v_perm_b32(0x07060302).
//     2. splitk_reduce_epilogue_common & epilogue_f32_to_out_common: Backward-compatible wrappers
//        executed entirely through StickyAccI64 + integer post-scale + single-step integer RNE.
//     3. splitk_reduce_sticky_epilogue_common<USE_U128>: Guarded below `#endif` under
//        `LSI4_GPU_AMD_STICKY_INT128_ACCUMULATOR_HPP` so non-u128 RDNA 4 headers never pull in u128.
//
// Why its math is exact:
//   All partial slices, companion row scales, post-scales, and additive biases are folded inside a
//   62-bit (or 126-bit on USE_U128 == true) sticky-LSB integer accumulator before a single IEEE-754
//   RNE step at the output boundary, eliminating intermediate 24-bit float rounding drift.
//
// Used by:
//   - gpu_amd/rdna4/epilogue/splitk_integer_epilogue.hpp
//   - gpu_amd/cdna/splitk_integer_epilogue.hpp
//
// Calls:
//   - Primitives in gpu_amd/include/{common_types, sticky_int64_accumulator, integer_float_bijections}.hpp
//     (and sticky_int128_accumulator.hpp / fp32_u128_epilogue.hpp when included by Split-K callers).

#include "integer_float_bijections.hpp"
#include "sticky_int64_accumulator.hpp"

// Decompose an IEEE-754 FP32 bit pattern into integer (sig24_u32, exp2, flags_u16, special_bits)
// matching Lsi4IntPostScale semantics in pure integer bitops.
static __attribute__((always_inline)) void decompose_f32_bits_to_post_scale_int(
    u32 bits,
    u32& sig24_out,
    i32& exp2_out,
    u32& flags_out,
    u32& is_nonfin_out
) {
    u32 mag = bits & 0x7FFFFFFFu;
    u32 neg = ((bits >> 31u) & 1u) ? LSI4_POST_SCALE_FLAG_NEGATIVE : 0u;
    is_nonfin_out = (mag >= 0x7F800000u) ? 1u : 0u;
    if (mag == 0u || is_nonfin_out != 0u) {
        sig24_out = 0u;
        exp2_out = 0;
        flags_out = LSI4_POST_SCALE_FLAG_ZERO | neg;
        return;
    }
    u32 eraw = mag >> 23u;
    u32 frac = mag & 0x007FFFFFu;
    if (eraw == 0u) {
        u32 lz = (u32)__builtin_clz(frac) - 8u;
        sig24_out = frac << lz;
        exp2_out = (-126 - (i32)lz) + 1;
    } else {
        sig24_out = 0x00800000u | frac;
        exp2_out = ((i32)eraw - 127) + 1;
    }
    flags_out = neg;
}

// Encode a StickyAccI64 (or non-finite IEEE-754 FP32 override bits when nonfin_f32_bits != 0)
// directly to BF16 (16-bit), FP16 (16-bit), or FP32 (32-bit) using a single rne_u64_exp2_to_ieee_bits site.
static __attribute__((always_inline)) u32 encode_sticky_or_nonfin_to_dtype_int(
    StickyAccI64 acc,
    u32 nonfin_f32_bits,
    u32 out_dtype
) {
    if (nonfin_f32_bits != 0u) {
        if (out_dtype == LSI4_GPU_DTYPE_F32) return nonfin_f32_bits;
        bool is_nan = (nonfin_f32_bits & 0x7FFFFFFFu) > 0x7F800000u;
        if (out_dtype == LSI4_GPU_DTYPE_F16) {
            return ((nonfin_f32_bits >> 16u) & 0x8000u) | (is_nan ? 0x7E00u : 0x7C00u);
        }
        return ((nonfin_f32_bits >> 16u) & 0xFFFFu) | (is_nan ? 0x0040u : 0u);
    }
    if (acc.acc == 0LL) {
        return 0u;
    }
    bool is_f32 = (out_dtype == LSI4_GPU_DTYPE_F32);
    bool is_f16 = (out_dtype == LSI4_GPU_DTYPE_F16);
    u32 e_bits = is_f16 ? 5u : 8u;
    u32 p_bits = is_f32 ? 23u : (is_f16 ? 10u : 7u);
    i32 bias = is_f16 ? 15 : 127;
    i32 max_ne = is_f16 ? 30 : 254;
    u32 sbit = (acc.acc < 0LL) ? (is_f32 ? 0x80000000u : 0x8000u) : 0u;
    return rne_u64_exp2_to_ieee_bits(sbit, u64_abs_i64(acc.acc), acc.exp2, e_bits, p_bits, bias, max_ne);
}

// Pure-integer Split-K reduction over StickyAccI64 partial buffers with Lsi4IntPostScale.
static __attribute__((always_inline)) void splitk_reduce_sticky_i64_epilogue_common(
    const StickyAccI64* __restrict__ c_part_i64,
    const Lsi4IntPostScale* __restrict__ row_post_scales,
    Lsi4IntPostScale tensor_post,
    const u32* __restrict__ bias_u32,
    u32* __restrict__ out_u32,
    u32 M,
    u32 N,
    u32 out_row_stride,
    u32 split_k,
    u32 dtypes_packed,
    u32 call_flags
) {
    u32 gid = opaque_u32_v(__builtin_amdgcn_workgroup_id_x()) * 256u + __builtin_amdgcn_workitem_id_x();
    u32 total_elems = N * M;
    u32 dt_pk = opaque_u32_v(dtypes_packed);
    u32 out_dtype = opaque_u32_v((dt_pk >> 8u) & 0xFFu);
    u32 bias_dtype = opaque_u32_v((dt_pk >> 16u) & 0xFFu);
    bool acc_mode = (opaque_u32_v(call_flags) & LSI4_MC_CALL_ACCUMULATE) != 0u;
    u32 eff_stride = (out_row_stride != 0u) ? out_row_stride : M;

    auto eval_elem = [&](u32 elem_idx, u32& out_dst_idx) -> u32 {
        u32 rm = 0u;
        u32 tok_n = (N <= 1u) ? (rm = elem_idx, 0u) : divmod_u32_pure_int(elem_idx, M, rm);
        out_dst_idx = tok_n * eff_stride + rm;
        StickyAccI64 sum = sticky_acc_i64_zero();
        for (u32 kz = 0u; kz < split_k; ++kz) {
            sum = sticky_acc_i64_merge(sum, c_part_i64[kz * total_elems + elem_idx]);
        }
        Lsi4IntPostScale ps = (row_post_scales != nullptr) ? row_post_scales[rm] : tensor_post;
        sum = apply_int_post_scale_sticky_i64(
            sum, ps.sig24_u32, unpack_i16_from_lo16((u32)ps.exp2_i16 & 0xFFFFu), (u32)ps.flags_u16 & 0xFFFFu);
        u32 nonfin_bits = 0u;
        if (bias_u32 != nullptr && bias_dtype != 0u) {
            u32 bb = load_float_elem_f32_bits_int(bias_u32, rm, bias_dtype);
            if ((bb & 0x7FFFFFFFu) >= 0x7F800000u) nonfin_bits = bb;
            else sum = sticky_acc_i64_merge(sum, unpack_ieee_f32_bits_to_sticky_i64(bb));
        }
        if (acc_mode && nonfin_bits == 0u) {
            u32 ob = load_float_elem_f32_bits_int(out_u32, out_dst_idx, out_dtype);
            if ((ob & 0x7FFFFFFFu) >= 0x7F800000u) nonfin_bits = ob;
            else sum = sticky_acc_i64_merge(sum, unpack_ieee_f32_bits_to_sticky_i64(ob));
        }
        return encode_sticky_or_nonfin_to_dtype_int(sum, nonfin_bits, out_dtype);
    };

    if (out_dtype == LSI4_GPU_DTYPE_F32) {
        if (gid >= total_elems) return;
        u32 dst_idx = 0u;
        u32 v = eval_elem(gid, dst_idx);
        out_u32[dst_idx] = v;
        return;
    }

    u32 e0 = gid * 2u;
    if (e0 >= total_elems) return;
    u32 dst0 = 0u;
    u32 h0 = eval_elem(e0, dst0);
    u32 e1 = e0 + 1u;
    if (e1 < total_elems && eff_stride == M) {
        u32 dst1 = 0u;
        u32 h1 = eval_elem(e1, dst1);
        out_u32[gid] = pack_u16_pair_perm_07060302(h0, h1);
    } else {
        atomic_write_u16_slot_v3(out_u32, dst0, h0);
        if (e1 < total_elems) {
            u32 dst1 = 0u;
            u32 h1 = eval_elem(e1, dst1);
            atomic_write_u16_slot_v3(out_u32, dst1, h1);
        }
    }
}

// Exact IEEE-754 addition a_bits + b_bits when at least one operand is +-Inf or NaN (0 float ops).
static __attribute__((always_inline)) u32 ieee_nonfin_add_bits_int(u32 a_bits, u32 b_bits) {
    u32 ma = a_bits & 0x7FFFFFFFu;
    u32 mb = b_bits & 0x7FFFFFFFu;
    if (ma > 0x7F800000u) return a_bits | 0x00400000u;
    if (mb > 0x7F800000u) return b_bits | 0x00400000u;
    if (ma == 0x7F800000u && mb == 0x7F800000u && ((a_bits ^ b_bits) >> 31u) != 0u) {
        return 0x7FC00000u;
    }
    return (ma == 0x7F800000u) ? a_bits : b_bits;
}

// Exact IEEE-754 product a_bits * b_bits when at least one operand is +-Inf or NaN (0 float ops).
static __attribute__((always_inline)) u32 ieee_nonfin_mul_bits_int(u32 a_bits, u32 b_bits) {
    u32 sign = (a_bits ^ b_bits) & 0x80000000u;
    u32 ma = a_bits & 0x7FFFFFFFu;
    u32 mb = b_bits & 0x7FFFFFFFu;
    if (ma > 0x7F800000u) return a_bits | 0x00400000u;
    if (mb > 0x7F800000u) return b_bits | 0x00400000u;
    return (ma == 0u || mb == 0u) ? 0x7FC00000u : (sign | 0x7F800000u);
}

// Shared NaN/Inf/-0.0-safe pure-integer epilogue finalizer merging bias and optional accumulate-mode
// prior output into a post-scaled StickyAccI64 before a single IEEE-754 RNE step (0 float ops).
static __attribute__((always_inline)) u32 finalize_sticky_epilogue_elem_int(
    StickyAccI64 scaled_sum,
    u32 sum_was_zero,
    u32 sum_neg_sign,
    u32 sum_nonfin_bits,
    u32 neg_scale,
    u32 is_zero_scale,
    u32 nonfin_scale_bits,
    const u32* bias_u32,
    u32 bias_dtype,
    u32 rm,
    bool acc_mode,
    const u32* out_u32,
    u32 out_dst_idx,
    u32 out_dtype
) {
    u32 nonfin_bits = 0u;
    u32 zero_neg = 0u;
    if (sum_nonfin_bits != 0u || nonfin_scale_bits != 0u) {
        u32 lhs = (sum_nonfin_bits != 0u)
            ? sum_nonfin_bits
            : ((sum_was_zero != 0u) ? (sum_neg_sign << 31u) : ((sum_neg_sign << 31u) | 0x3F800000u));
        u32 rhs = (nonfin_scale_bits != 0u)
            ? nonfin_scale_bits
            : ((is_zero_scale != 0u) ? ((neg_scale & 1u) << 31u) : (((neg_scale & 1u) << 31u) | 0x3F800000u));
        nonfin_bits = ieee_nonfin_mul_bits_int(lhs, rhs);
        scaled_sum = sticky_acc_i64_zero();
    } else if (sum_was_zero != 0u || is_zero_scale != 0u) {
        scaled_sum = sticky_acc_i64_zero();
        zero_neg = (sum_neg_sign ^ neg_scale) & 1u;
    }

    #pragma clang loop unroll(disable)
    for (u32 add_step = 0u; add_step < 2u; ++add_step) {
        bool en = (add_step == 0u) ? (bias_u32 != nullptr && bias_dtype != 0u) : acc_mode;
        if (!en) {
            continue;
        }
        const u32* src_ptr = (add_step == 0u) ? bias_u32 : out_u32;
        u32 src_idx = (add_step == 0u) ? rm : out_dst_idx;
        u32 src_dt  = (add_step == 0u) ? bias_dtype : out_dtype;
        u32 ab = load_float_elem_f32_bits_int(src_ptr, src_idx, src_dt);
        u32 a_mag = ab & 0x7FFFFFFFu;
        if (nonfin_bits != 0u || a_mag >= 0x7F800000u) {
            u32 lhs = (nonfin_bits != 0u)
                ? nonfin_bits
                : ((scaled_sum.acc == 0LL) ? (zero_neg << 31u) : ((scaled_sum.acc < 0LL) ? 0xBF800000u : 0x3F800000u));
            nonfin_bits = ieee_nonfin_add_bits_int(lhs, ab);
        } else if (a_mag == 0u) {
            if (scaled_sum.acc == 0LL) {
                zero_neg = zero_neg & (ab >> 31u);
            }
        } else {
            scaled_sum = sticky_acc_i64_merge(scaled_sum, unpack_ieee_f32_bits_to_sticky_i64(ab));
            if (scaled_sum.acc == 0LL) {
                zero_neg = 0u;
            }
        }
    }

    if (nonfin_bits == 0u && scaled_sum.acc == 0LL) {
        return (zero_neg != 0u)
            ? ((out_dtype == LSI4_GPU_DTYPE_F32) ? 0x80000000u : 0x8000u)
            : 0u;
    }
    return encode_sticky_or_nonfin_to_dtype_int(scaled_sum, nonfin_bits, out_dtype);
}

// Pure-integer backward-compatible Split-K reduction and RNE output epilogue (0 float ops).
static __attribute__((always_inline)) void splitk_reduce_epilogue_common(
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
    u32 gid = opaque_u32_v(__builtin_amdgcn_workgroup_id_x()) * 256u + __builtin_amdgcn_workitem_id_x();
    u32 total_elems = N * M;
    u32 dt_pk = opaque_u32_v(dtypes_packed);
    u32 out_dtype = opaque_u32_v((dt_pk >> 8u) & 0xFFu);
    u32 bias_dtype = opaque_u32_v((dt_pk >> 16u) & 0xFFu);
    bool acc_mode = (opaque_u32_v(call_flags) & LSI4_MC_CALL_ACCUMULATE) != 0u;
    const u32* c_part_u32 = (const u32*)c_part_f32;
    u32 tot_post_bits = f32_to_u32_bits(tot_post);

    const u32* row_sc_u32 = nullptr;
    u32 row_sc_dt = 0u;
    if (mc_plan_u32 != nullptr) {
        u32 st_flags = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
        u32 cfg0 = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
        if ((st_flags & LSI4_MC_STATIC_HAS_COMPANION) != 0u
            && ((cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW
            && ((cfg0 >> 8u) & 0xFFu) == 0u) {
            row_sc_u32 = load_vptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_SCALE_PTR_LO);
            row_sc_dt = opaque_u32_v(cfg0 & 0xFFu);
        }
    }

    auto eval_legacy_elem = [&](u32 elem_idx, u32 rm) -> u32 {
        StickyAccI64 sum = sticky_acc_i64_zero();
        u32 nonfin_bits = 0u;
        for (u32 kz = 0u; kz < split_k; ++kz) {
            u32 pb = c_part_u32[kz * total_elems + elem_idx];
            if ((pb & 0x7FFFFFFFu) >= 0x7F800000u) {
                nonfin_bits = (nonfin_bits == 0u) ? pb : ieee_nonfin_add_bits_int(nonfin_bits, pb);
            } else {
                sum = sticky_acc_i64_merge(sum, unpack_ieee_f32_bits_to_sticky_i64(pb));
            }
        }
        u32 eff_sc_bits = tot_post_bits;
        if (row_sc_u32 != nullptr) {
            eff_sc_bits = ieee_f32_mul_bits_int(load_scale_val_f32_bits_int(row_sc_u32, rm, row_sc_dt), eff_sc_bits);
        }
        if (nonfin_bits != 0u) {
            nonfin_bits = ieee_nonfin_mul_bits_int(nonfin_bits, eff_sc_bits);
        } else {
            u32 ps_sig = 0u, ps_flags = 0u, ps_nf = 0u;
            i32 ps_exp = 0;
            decompose_f32_bits_to_post_scale_int(eff_sc_bits, ps_sig, ps_exp, ps_flags, ps_nf);
            if (ps_nf != 0u) {
                u32 sum_proxy = (sum.acc == 0LL) ? 0u : ((sum.acc < 0LL) ? 0xBF800000u : 0x3F800000u);
                nonfin_bits = ieee_nonfin_mul_bits_int(sum_proxy, eff_sc_bits);
            } else {
                sum = apply_int_post_scale_sticky_i64(sum, ps_sig, ps_exp, ps_flags);
            }
        }
        if (bias_u32 != nullptr && bias_dtype != 0u) {
            u32 bb = load_float_elem_f32_bits_int(bias_u32, rm, bias_dtype);
            if (nonfin_bits != 0u || (bb & 0x7FFFFFFFu) >= 0x7F800000u) {
                nonfin_bits = ieee_nonfin_add_bits_int(nonfin_bits, bb);
            } else {
                sum = sticky_acc_i64_merge(sum, unpack_ieee_f32_bits_to_sticky_i64(bb));
            }
        }
        if (acc_mode) {
            u32 ob = load_float_elem_f32_bits_int(out_u32, elem_idx, out_dtype);
            if (nonfin_bits != 0u || (ob & 0x7FFFFFFFu) >= 0x7F800000u) {
                nonfin_bits = ieee_nonfin_add_bits_int(nonfin_bits, ob);
            } else {
                sum = sticky_acc_i64_merge(sum, unpack_ieee_f32_bits_to_sticky_i64(ob));
            }
        }
        return encode_sticky_or_nonfin_to_dtype_int(sum, nonfin_bits, out_dtype);
    };

    bool is_f32_out = (out_dtype == LSI4_GPU_DTYPE_F32);
    u32 base_elem = is_f32_out ? gid : (gid * 2u);
    if (base_elem >= total_elems) {
        return;
    }
    u32 n_pair = is_f32_out ? 1u : ((base_elem + 1u < total_elems) ? 2u : 1u);
    u32 h0 = 0u;
    u32 h1 = 0u;
    #pragma clang loop unroll(disable)
    for (u32 pk = 0u; pk < n_pair; ++pk) {
        u32 ei = base_elem + pk;
        u32 rem_m = ei;
        if (N > 1u) {
            (void)divmod_u32_pure_int(ei, M, rem_m);
        }
        u32 val = eval_legacy_elem(ei, rem_m);
        if (pk == 0u) h0 = val; else h1 = val;
    }
    if (is_f32_out) {
        out_u32[gid] = h0;
        return;
    }
    if (n_pair == 1u) {
        h1 = (opaque_u32_v(out_u32[gid]) >> 16u) & 0xFFFFu;
    }
    out_u32[gid] = pack_u16_pair_perm_07060302(h0, h1);
}

// Shared 64-thread pure-integer general accumulator-to-typed-output epilogue (0 float ops).
static __attribute__((always_inline)) void epilogue_f32_to_out_common(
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
    u32 gid = __builtin_amdgcn_workgroup_id_x() * 64u + __builtin_amdgcn_workitem_id_x();
    u32 total = M * N;
    bool c_row_maj = (c_is_row_major & 1u) != 0u;
    bool c_is_i32 = (c_is_row_major & 2u) != 0u;
    const u32* c_u32 = (const u32*)c_acc;
    const i32* c_i32 = (const i32*)c_acc;
    u32 ps_bits = f32_to_u32_bits(post_scale_f32);
    u32 ps_sig = 0u, ps_flags = 0u, ps_nf = 0u;
    i32 ps_exp = 0;
    decompose_f32_bits_to_post_scale_int(ps_bits, ps_sig, ps_exp, ps_flags, ps_nf);

    auto eval_one = [&](u32 idx) -> u32 {
        u32 row_m = 0u;
        u32 col_n = (N <= 1u) ? (row_m = idx, 0u) : divmod_u32_pure_int(idx, M, row_m);
        u32 src_idx = c_row_maj ? idx : (row_m * N + col_n);
        StickyAccI64 val = sticky_acc_i64_zero();
        u32 nonfin_bits = 0u;
        if (c_is_i32) {
            val = sticky_acc_i64_from_i64((i64)c_i32[src_idx], 0);
        } else {
            u32 raw_b = c_u32[src_idx];
            if ((raw_b & 0x7FFFFFFFu) >= 0x7F800000u) nonfin_bits = raw_b;
            else val = unpack_ieee_f32_bits_to_sticky_i64(raw_b);
        }
        if (nonfin_bits != 0u || ps_nf != 0u) {
            u32 lhs = (nonfin_bits != 0u)
                ? nonfin_bits
                : ((val.acc == 0LL) ? 0u : ((val.acc < 0LL) ? 0xBF800000u : 0x3F800000u));
            nonfin_bits = ieee_nonfin_mul_bits_int(lhs, ps_bits);
        } else {
            val = apply_int_post_scale_sticky_i64(val, ps_sig, ps_exp, ps_flags);
        }
        if (bias_u32 != nullptr && bias_dtype != 0u) {
            u32 bb = load_float_elem_f32_bits_int(bias_u32, row_m, bias_dtype);
            if (nonfin_bits != 0u || (bb & 0x7FFFFFFFu) >= 0x7F800000u) {
                nonfin_bits = ieee_nonfin_add_bits_int(nonfin_bits, bb);
            } else {
                val = sticky_acc_i64_merge(val, unpack_ieee_f32_bits_to_sticky_i64(bb));
            }
        }
        return encode_sticky_or_nonfin_to_dtype_int(val, nonfin_bits, out_dtype);
    };

    bool is_f32_out = (out_dtype == LSI4_GPU_DTYPE_F32);
    u32 base_elem = is_f32_out ? gid : (gid * 2u);
    if (base_elem >= total) {
        return;
    }
    u32 n_pair = is_f32_out ? 1u : ((base_elem + 1u < total) ? 2u : 1u);
    u32 h0 = 0u;
    u32 h1 = 0u;
    #pragma clang loop unroll(disable)
    for (u32 pk = 0u; pk < n_pair; ++pk) {
        u32 val = eval_one(base_elem + pk);
        if (pk == 0u) h0 = val; else h1 = val;
    }
    if (is_f32_out) {
        out_u32[gid] = h0;
        return;
    }
    if (n_pair == 2u) {
        out_u32[gid] = pack_u16_pair_perm_07060302(h0, h1);
    } else {
        __atomic_fetch_and(&out_u32[gid], 0xFFFF0000u, __ATOMIC_RELAXED);
        __atomic_fetch_or(&out_u32[gid], h0 & 0xFFFFu, __ATOMIC_RELAXED);
    }
}

#endif // LSI4_GPU_AMD_SPLITK_EPILOGUE_COMMON_HPP

#if defined(LSI4_GPU_AMD_STICKY_INT128_ACCUMULATOR_HPP) && !defined(LSI4_GPU_AMD_SPLITK_REDUCE_STICKY_DEFINED)
#define LSI4_GPU_AMD_SPLITK_REDUCE_STICKY_DEFINED

// Associative dtype-matched pure-integer Split-K reduction over StickySplitKPartI64 (USE_U128 == false)
// or StickySplitKPartU128 (USE_U128 == true), evaluating optional CSR outlier strips, folding 32-bit
// (s2 * post_scale) and per-row companion scales in integer space, and emitting native strided
// (out_odd, out_row_stride) RNE output (<10 KB .text per specialization).
template <bool USE_U128>
static __attribute__((always_inline)) void splitk_reduce_sticky_epilogue_common(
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
    u32 gid = opaque_u32_v(__builtin_amdgcn_workgroup_id_x()) * 256u + __builtin_amdgcn_workitem_id_x();
    u32 total_elems = N * M;
    u32 dt_pk = opaque_u32_v(dtypes_packed);
    u32 x_dtype = opaque_u32_v(dt_pk & 0xFFu);
    u32 out_dtype = opaque_u32_v((dt_pk >> 8u) & 0xFFu);
    u32 bias_dtype = opaque_u32_v((dt_pk >> 16u) & 0xFFu);
    u32 out_odd = opaque_u32_v((dt_pk >> 24u) & 1u);
    u32 cf_v = opaque_u32_v(call_flags);
    bool acc_mode = (cf_v & LSI4_MC_CALL_ACCUMULATE) != 0u;
    bool run_csr = (cf_v & LSI4_MC_CALL_INLINE_CSR) != 0u;
    u32 eff_stride = (out_row_stride >= out_odd + M) ? out_row_stride : (out_odd + M);

    const u32* row_sc_u32 = nullptr;
    u32 row_sc_dt = 0u;
    u32 st_flags = 0u;
    if (mc_plan_u32 != nullptr) {
        st_flags = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
        u32 cfg0 = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
        if ((st_flags & LSI4_MC_STATIC_HAS_COMPANION) != 0u
            && ((cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW
            && ((cfg0 >> 8u) & 0xFFu) == 0u) {
            row_sc_u32 = load_vptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_SCALE_PTR_LO);
            row_sc_dt = opaque_u32_v(cfg0 & 0xFFu);
        }
    }

    const StickySplitKPartI64* part_i64 = (const StickySplitKPartI64*)c_part_raw;
    const StickySplitKPartU128* part_u128 = (const StickySplitKPartU128*)c_part_raw;
    u32 k_chunks = split_k & 0xFFFFu;
    u32 num_fams = (split_k >> 16u) & 0xFFu;
    if (num_fams == 0u) num_fams = 1u;
    u32 i64_fam_mask = split_k >> 24u;
    u32 num_b64 = (K + 63u) >> 6u;

    bool is_f32_out = (out_dtype == LSI4_GPU_DTYPE_F32);
    u32 base_elem = is_f32_out ? gid : (gid * 2u);
    if (base_elem >= total_elems) return;
    u32 n_pair = is_f32_out ? 1u : ((base_elem + 1u < total_elems) ? 2u : 1u);
    u32 h0 = 0u, h1 = 0u, dst0 = 0u, dst1 = 0u;

    #pragma clang loop unroll(disable)
    for (u32 pk = 0u; pk < n_pair; ++pk) {
        u32 elem_idx = base_elem + pk;
        u32 rm = 0u;
        u32 tok_n = (N <= 1u) ? (rm = elem_idx, 0u) : divmod_u32_pure_int(elem_idx, M, rm);
        u32 dst_idx = tok_n * eff_stride + out_odd + rm;

        bool has_rsc = (row_sc_u32 != nullptr);
        u32 rsc_bits = has_rsc ? load_scale_val_f32_bits_int(row_sc_u32, rm, row_sc_dt) : 0x3F800000u;
        u64 comb_sig56 = 0ULL;
        i32 comb_exp = 0;
        u32 neg_scale = 0u, is_zero_sc = 0u, nf_sc_bits = 0u;
        combine_post_sig32_and_row_sc_int(
            ps_sig32, ps_exp_flags, has_rsc, rsc_bits,
            comb_sig56, comb_exp, neg_scale, is_zero_sc, nf_sc_bits);

        u32 sum_nonfin = 0u;
        u32 zero_neg128 = 0u;
        StickyAccI64 s64 = sticky_acc_i64_zero();
        StickySuperAccI128 s128 = sticky_superacc_i128_zero();

        // Single-merge-site state loop over (0: Split-K chunks, 1..2: CSR domains, 3: 56-bit post-scale, 4..5: bias/acc_mode):
        #pragma clang loop unroll(disable)
        for (u32 st_step = 0u; st_step < 6u; ++st_step) {
            if (st_step == 3u) {
                if constexpr (USE_U128) {
                    bool sz = ((s128.hi | s128.lo) == 0ULL);
                    if (sum_nonfin != 0u || nf_sc_bits != 0u) {
                        u32 lhs = (sum_nonfin != 0u) ? sum_nonfin : (sz ? 0u : (((s128.sign & 1u) << 31u) | 0x3F800000u));
                        u32 rhs = (nf_sc_bits != 0u) ? nf_sc_bits : ((is_zero_sc != 0u ? 0u : 0x3F800000u) | (neg_scale << 31u));
                        sum_nonfin = ieee_nonfin_mul_bits_int(lhs, rhs);
                        s128 = sticky_superacc_i128_zero();
                    } else if (sz || is_zero_sc != 0u) {
                        zero_neg128 = ((s128.sign & 1u) ^ neg_scale) & 1u;
                        s128 = sticky_superacc_i128_zero();
                    } else {
                        s128 = apply_int_post_scale_sig56_u128(s128, comb_sig56, comb_exp, neg_scale);
                    }
                }
                continue;
            }
            if (!USE_U128 && st_step >= 4u) continue;
            if ((st_step == 1u || st_step == 2u) && (!run_csr || mc_plan_u32 == nullptr)) continue;
            if (st_step == 4u && (bias_u32 == nullptr || bias_dtype == 0u)) continue;
            if (st_step == 5u && !acc_mode) continue;

            u32 iter_beg = 0u, iter_end = 1u;
            const u32* csr_ck = nullptr;
            const u32* csr_cv = nullptr;
            const u32* csr_xp = nullptr;
            u32 csr_xstr = K, csr_xdt = x_dtype;
            if (st_step == 0u) {
                iter_end = k_chunks * num_fams;
            } else if (st_step <= 2u) {
                bool is_h64 = (st_step == 1u);
                csr_xp = is_h64 ? (const u32*)x_h64_f32 : x_nat_raw_u32;
                bool act_c = is_h64 ? (((st_flags & LSI4_MC_STATIC_HAS_H64_CSR) != 0u) && csr_xp != nullptr)
                                    : (((st_flags & LSI4_MC_STATIC_HAS_NAT_CSR) != 0u) && csr_xp != nullptr);
                if (!act_c) continue;
                u32 ro_w = is_h64 ? LSI4_MC_WORD_H64_CSR_ROW_OFF_PTR_LO : LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO;
                const u32* ro = load_vptr_u32_v3(mc_plan_u32, ro_w);
                csr_ck = load_vptr_u32_v3(mc_plan_u32, ro_w + 2u);
                csr_cv = load_vptr_u32_v3(mc_plan_u32, ro_w + 4u);
                if (ro == nullptr || csr_ck == nullptr || csr_cv == nullptr) continue;
                csr_xstr = is_h64 ? (num_b64 * 64u) : K;
                csr_xdt  = is_h64 ? LSI4_GPU_DTYPE_F32 : x_dtype;
                iter_beg = ro[rm]; iter_end = ro[rm + 1u];
            }

            #pragma clang loop unroll(disable)
            for (u32 it = iter_beg; it < iter_end; ++it) {
                StickySuperAccI128 rhs128 = sticky_superacc_i128_zero();
                StickyAccI64 rhs64 = sticky_acc_i64_zero();
                u32 tnf = 0u;
                bool post_zero_add = false;
                u32 post_zero_sgn = 0u;

                if (st_step == 0u) {
                    u32 fm = 0u;
                    u32 kz = (num_fams <= 1u) ? (fm = 0u, it) : divmod_u32_pure_int(it, num_fams, fm);
                    u32 slot_idx = (fm * k_chunks + kz) * total_elems + elem_idx;
                    if constexpr (USE_U128) {
                        if (((i64_fam_mask >> fm) & 1u) != 0u) {
                            StickySplitKPartI64 p64 = *((const StickySplitKPartI64*)(part_u128 + slot_idx));
                            tnf = p64.nonfin_bits;
                            rhs128 = sticky_superacc_i128_from_i64(p64.acc, p64.exp2);
                        } else {
                            StickySplitKPartU128 p = part_u128[slot_idx];
                            tnf = p.nonfin_bits;
                            rhs128 = StickySuperAccI128{p.sign & 1u, 0u, p.hi, p.lo, p.exp2};
                        }
                    } else {
                        StickySplitKPartI64 p = part_i64[slot_idx];
                        tnf = p.nonfin_bits;
                        rhs64 = StickyAccI64{p.acc, p.exp2};
                    }
                } else if (st_step <= 2u) {
                    u32 col = csr_ck[it];
                    if (col >= csr_xstr) continue;
                    u32 xb = load_float_elem_f32_bits_int(csr_xp, tok_n * csr_xstr + col, csr_xdt);
                    u32 wb = csr_cv[it];
                    u32 xmag = xb & 0x7FFFFFFFu;
                    if (xmag >= 0x7F800000u) {
                        tnf = ((wb & 0x7FFFFFFFu) == 0u) ? 0x7FC00000u : ((xb ^ (wb & 0x80000000u)) | ((xmag > 0x7F800000u) ? 0x00400000u : 0u));
                    } else {
                        StickyAccI64 xs = unpack_ieee_f32_bits_to_sticky_i64(xb);
                        StickyAccI64 ws = unpack_ieee_f32_bits_to_sticky_i64(wb);
                        if (xs.acc != 0LL && ws.acc != 0LL) {
                            rhs64 = sticky_acc_i64_from_i64(ws.acc * xs.acc, ws.exp2 + xs.exp2);
                            rhs128 = sticky_superacc_i128_from_i64(ws.acc * xs.acc, ws.exp2 + xs.exp2);
                        }
                    }
                } else {
                    u32 ab = load_float_elem_f32_bits_int((st_step == 4u) ? bias_u32 : out_u32, (st_step == 4u) ? rm : dst_idx, (st_step == 4u) ? bias_dtype : out_dtype);
                    u32 amag = ab & 0x7FFFFFFFu;
                    if (amag >= 0x7F800000u) {
                        tnf = ab;
                    } else if (amag == 0u) {
                        post_zero_add = true;
                        post_zero_sgn = ab >> 31u;
                    } else {
                        StickyAccI64 at = unpack_ieee_f32_bits_to_sticky_i64(ab);
                        rhs128 = sticky_superacc_i128_from_i64(at.acc, at.exp2);
                    }
                }

                if constexpr (USE_U128) {
                    if (tnf != 0u || (st_step >= 4u && sum_nonfin != 0u)) {
                        u32 lhs = (sum_nonfin != 0u) ? sum_nonfin : (((s128.hi | s128.lo) == 0ULL) ? (zero_neg128 << 31u) : ((s128.sign != 0u) ? 0xBF800000u : 0x3F800000u));
                        sum_nonfin = (st_step < 4u && sum_nonfin == 0u) ? tnf : ieee_nonfin_add_bits_int(lhs, (tnf != 0u) ? tnf : (post_zero_sgn << 31u));
                    } else if (post_zero_add) {
                        if ((s128.hi | s128.lo) == 0ULL) zero_neg128 &= post_zero_sgn;
                    } else if ((rhs128.hi | rhs128.lo) != 0ULL) {
                        s128 = sticky_superacc_i128_merge(s128, rhs128);
                        if (st_step >= 4u && (s128.hi | s128.lo) == 0ULL) zero_neg128 = 0u;
                    }
                } else {
                    if (tnf != 0u) sum_nonfin = (sum_nonfin == 0u) ? tnf : ieee_nonfin_add_bits_int(sum_nonfin, tnf);
                    else if (rhs64.acc != 0LL) s64 = sticky_acc_i64_merge(s64, rhs64);
                }
            }
        }

        u32 val = 0u;
        if constexpr (USE_U128) {
            StickyAccI64 fin64 = sticky_superacc_i128_to_sticky_i64(s128);
            val = (sum_nonfin == 0u && fin64.acc == 0LL)
                ? ((zero_neg128 != 0u) ? ((out_dtype == LSI4_GPU_DTYPE_F32) ? 0x80000000u : 0x8000u) : 0u)
                : encode_sticky_or_nonfin_to_dtype_int(fin64, sum_nonfin, out_dtype);
        } else {
            u32 sum_was_zero = 1u, sum_neg_sign = 0u;
            StickyAccI64 scaled = sticky_acc_i64_zero();
            if (sum_nonfin == 0u && s64.acc != 0LL) {
                sum_was_zero = 0u;
                sum_neg_sign = (s64.acc < 0LL) ? 1u : 0u;
                if (nf_sc_bits == 0u && is_zero_sc == 0u) {
                    scaled = apply_int_post_scale_sig56_sticky_i64(s64, comb_sig56, comb_exp, neg_scale);
                }
            }
            val = finalize_sticky_epilogue_elem_int(
                scaled, sum_was_zero, sum_neg_sign, sum_nonfin, neg_scale, is_zero_sc, nf_sc_bits,
                bias_u32, bias_dtype, rm, acc_mode, out_u32, dst_idx, out_dtype);
        }

        if (pk == 0u) { h0 = val; dst0 = dst_idx; }
        else          { h1 = val; dst1 = dst_idx; }
    }

    if (is_f32_out) {
        out_u32[dst0] = h0;
        return;
    }
    if (n_pair == 2u && !acc_mode && ((dst0 & 1u) == 0u) && (dst1 == dst0 + 1u)) {
        out_u32[dst0 >> 1u] = pack_u16_pair_perm_07060302(h0, h1);
    } else {
        atomic_write_u16_slot_v3(out_u32, dst0, h0);
        if (n_pair == 2u) {
            atomic_write_u16_slot_v3(out_u32, dst1, h1);
        }
    }
}

#endif // LSI4_GPU_AMD_STICKY_INT128_ACCUMULATOR_HPP && !LSI4_GPU_AMD_SPLITK_REDUCE_STICKY_DEFINED
