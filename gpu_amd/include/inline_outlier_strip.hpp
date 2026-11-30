// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_INLINE_OUTLIER_STRIP_HPP
#define LSI4_GPU_AMD_INLINE_OUTLIER_STRIP_HPP

// gpu_amd/include/inline_outlier_strip.hpp — Shared Pure-Integer 32-Lane Dyadic Outlier Strip
// & Compressed Sparse Row Outlier Accumulation Helpers Across RDNA 4 (Wave32) & CDNA 3/4 (Wave64).
//
// What this module computes:
//   1. Pure-integer evaluation of 128-byte coalesced 32-lane dyadic integer outlier strips
//      (Lsi4DyadicOutlierStrip32: active bit 31, sign bit 30, row_in_tile [29:26], col_in_tile
//      [25:20], exp_biased_u8 [19:12], mant12_u16 [11:0], representing (-1)^sign * mant12 *
//      2^(exp_biased_u8 - 138)) directly into StickyAccI64.
//   2. Backward-compatible Compressed Sparse Row outlier accumulation and patch helpers executed
//      via pure-integer IEEE-754 bit unpacking (zero float math).
//
// Why its math is exact:
//   Multiplying 12-bit integer outlier significand mant12 by 24-bit integer-unpacked activation
//   significand sig24 yields an exact 36-bit unsigned integer product (< 2^36 << 2^62), which
//   merges into StickyAccI64 with zero intermediate float rounding.
//
// Used by:
//   - gpu_amd/rdna4/{gemm,gemv,moe,funnel}/*.hpp
//   - gpu_amd/cdna/{dyadic_swar_matrix_core_gemm, grouped_moe_matrix_core, exact_funnel_and_embed}.hpp
//
// Calls:
//   - Primitives in gpu_amd/include/{common_types, sticky_int64_accumulator,
//     integer_float_bijections}.hpp.

#include "integer_float_bijections.hpp"
#include "sticky_int64_accumulator.hpp"

// ============================================================================
// 1. Pure-Integer 32-Lane 4-Byte Dyadic Outlier Strip (Lsi4DyadicOutlierStrip32)
// ============================================================================

// Decode one 32-bit dyadic outlier lane word (from Lsi4DyadicOutlierStrip32::lanes[32], using
// LSI4_OUTLIER_WORD_* bitfields from include/lsi4_gpu_abi.h) and multiply against unpacked
// activation act_el, returning its exact StickyAccI64 contribution
// (sets any_nonfin = 1 if act_el is non-finite on an active non-zero outlier entry).
static __attribute__((always_inline)) StickyAccI64 eval_dyadic_outlier_word_x_act_i64(
    u32 lane_word,
    const u32* x_base_u32,
    u32 tile_k_col_base,
    u32 K_cols,
    u32 act_dtype,
    u32& row_in_tile_out,
    u32& any_nonfin
) {
    row_in_tile_out = (lane_word >> LSI4_OUTLIER_WORD_ROW_SHIFT) & LSI4_OUTLIER_WORD_ROW_MASK;
    if ((lane_word & LSI4_OUTLIER_WORD_ACTIVE_BIT) == 0u) {
        return sticky_acc_i64_zero();
    }
    u32 mant12 = lane_word & LSI4_OUTLIER_WORD_MANT12_MASK;
    u32 eb = (lane_word >> LSI4_OUTLIER_WORD_EXP8_SHIFT) & LSI4_OUTLIER_WORD_EXP8_MASK;
    u32 col_in_tile = (lane_word >> LSI4_OUTLIER_WORD_COL_SHIFT) & LSI4_OUTLIER_WORD_COL_MASK;
    u32 gk = tile_k_col_base + col_in_tile;
    if (mant12 == 0u || gk >= K_cols) {
        return sticky_acc_i64_zero();
    }
    ActDyadicElem x_el = unpack_act_elem_dyadic_int(x_base_u32, gk, act_dtype);
    if (x_el.nonfin != 0u) {
        any_nonfin = 1u;
        return sticky_acc_i64_zero();
    }
    if (x_el.sig24 == 0u) {
        return sticky_acc_i64_zero();
    }
    u32 w_sign = (lane_word >> LSI4_OUTLIER_WORD_SIGN_SHIFT) & 1u;
    u32 p_sign = w_sign ^ x_el.sign;
    u64 prod36 = (u64)mant12 * (u64)x_el.sig24;
    i32 exp2 = ((i32)eb - 138) + (x_el.exp_top - 23);
    i64 signed_prod = (p_sign != 0u) ? -(i64)prod36 : (i64)prod36;
    return StickyAccI64{signed_prod, exp2};
}

// Accumulate a range of Lsi4DyadicOutlierStrip32 strips [strip_beg .. strip_beg + strip_count)
// for a single target row_in_tile in [0, 15] and token x_tok_u32 into StickyAccI64 acc.
static __attribute__((always_inline)) StickyAccI64 accum_dyadic_outlier_strips_row_i64(
    StickyAccI64 acc,
    const u32* outlier_strips_u32,
    u32 strip_beg,
    u32 strip_count,
    u32 target_row_in_tile,
    u32 tile_k_col_base,
    const u32* x_tok_u32,
    u32 K_cols,
    u32 act_dtype,
    u32& any_nonfin
) {
    for (u32 s = 0u; s < strip_count; ++s) {
        const u32* sw = outlier_strips_u32 + (strip_beg + s) * 32u;
        for (u32 j = 0u; j < 32u; ++j) {
            u32 w = sw[j];
            if ((w & LSI4_OUTLIER_WORD_ACTIVE_BIT) != 0u) {
                u32 r_loc = (w >> LSI4_OUTLIER_WORD_ROW_SHIFT) & LSI4_OUTLIER_WORD_ROW_MASK;
                if (r_loc == target_row_in_tile) {
                    u32 dummy_r = 0u;
                    StickyAccI64 term = eval_dyadic_outlier_word_x_act_i64(
                        w, x_tok_u32, tile_k_col_base, K_cols, act_dtype, dummy_r, any_nonfin);
                    acc = sticky_acc_i64_merge(acc, term);
                }
            }
        }
    }
    return acc;
}

#if !defined(__gfx1200__) && !defined(__gfx1201__)
// Instinct CDNA generic-pointer NAT_CSR sticky row merger (RDNA 4 uses address_space(1) GPtr in
// moe_dyadic_strict_fallback.hpp::merge_moe_nat_csr_sticky_row_g_rdna4).
static __attribute__((always_inline)) void merge_moe_nat_csr_sticky_row_int(
    const u32* exp_table_u32,
    const i32* expert_ids_i32,
    const u32* expert_weights_u32,
    const u32* act_raw_u32,
    u32* sticky_out_u32,
    u32 r_slot,
    u32 rm,
    u32 out_rows,
    u32 k_cols,
    u32 dtypes_packed,
    u32 active_tier
) {
    exp_table_u32 = pin_ptr_to_vgpr(exp_table_u32);
    expert_ids_i32 = (const i32*)pin_ptr_to_vgpr(expert_ids_i32);
    expert_weights_u32 = pin_ptr_to_vgpr(expert_weights_u32);
    act_raw_u32 = pin_ptr_to_vgpr(act_raw_u32);
    sticky_out_u32 = (u32*)pin_ptr_to_vgpr(sticky_out_u32);

    u32 at_v = opaque_u32_v(active_tier);
    u32 num_experts = at_v & w64_vgpr_const(0x00FFFFFFu);
    u32 top_k = at_v >> 24u;
    if (top_k == 0u || num_experts == 0u || exp_table_u32 == nullptr
        || expert_ids_i32 == nullptr || act_raw_u32 == nullptr || sticky_out_u32 == nullptr) {
        return;
    }

    i32 eid = expert_ids_i32[r_slot];
    if (eid < 0 || (u32)eid >= num_experts) {
        return;
    }
    u32 ew_b = (expert_weights_u32 != nullptr) ? expert_weights_u32[r_slot] : 0x3F800000u;
    if ((ew_b & w64_vgpr_const(0x7FFFFFFFu)) == 0u) {
        return;
    }

    const u32* exp_w = pin_ptr_to_vgpr(exp_table_u32 + (u32)eid * LSI4_MOE_EXPERT_U32_WORDS);
    u32 exp_fl = opaque_u32_v(exp_w[LSI4_MOE_EXP_FLAGS_WORD]);
    if ((exp_fl & w64_vgpr_const(LSI4_MOE_EXPERT_FLAG_NATIVE_HIPBLASLT)) != 0u) {
        return;
    }

    u32 dt_v = opaque_u32_v(dtypes_packed);
    u32 act_dt = opaque_u32_v(dt_v & w64_vgpr_const(0xFFu));
    u32 proj_idx = opaque_u32_v((dt_v >> 8u) & 3u);
    u32 part_u128 = opaque_u32_v((dt_v >> 10u) & 1u);
    u32 act_elem_stride = opaque_u32_v((dt_v >> 11u) & 0xFu);

    const u32* pw = exp_w + proj_idx * LSI4_MOE_PROJ_U32_WORDS;
    const u32* mc_p = pin_ptr_to_vgpr(load_vptr_u32_v3(pw, LSI4_MOE_PROJ_MC_PLAN_LO));
    if (mc_p == nullptr) {
        return;
    }
    u32 st_flags = opaque_u32_v(mc_p[LSI4_MC_WORD_STATIC_FLAGS]);
    if ((st_flags & w64_vgpr_const(LSI4_MC_STATIC_HAS_NAT_CSR)) == 0u) {
        return;
    }

    u32 plan_row = pw[LSI4_MOE_PROJ_ROW_OFFSET] + rm;
    if (plan_row >= pw[LSI4_MOE_PROJ_M_TOTAL_ROWS]) {
        return;
    }

    const u32* ro = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_p, LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO));
    const u32* csr_ck = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_p, LSI4_MC_WORD_NAT_CSR_COL_IDX_PTR_LO));
    const u32* csr_cv = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_p, LSI4_MC_WORD_NAT_CSR_VALS_PTR_LO));
    if (ro == nullptr || csr_ck == nullptr || csr_cv == nullptr) {
        return;
    }

    u32 iter_beg = ro[plan_row];
    u32 iter_end = ro[plan_row + 1u];
    if (iter_beg >= iter_end) {
        return;
    }

    u32 tok = 0u;
    if (act_elem_stride == 0u) {
        u32 rem = opaque_u32_v(r_slot);
        u32 tk_v = opaque_u32_v(top_k);
        #pragma clang loop unroll(disable)
        for (i32 sh = 23; sh >= 0; --sh) {
            u32 u_sh = (u32)sh;
            u32 step = opaque_u32_v(tk_v << u_sh);
            if ((step >> u_sh) == tk_v && rem >= step) {
                rem -= step;
                tok |= (1u << u_sh);
            }
        }
    }

    u32 dst_idx = r_slot * out_rows + rm;
    StickyAccI64 s64 = sticky_acc_i64_zero();
    StickySuperAccI128 s128 = sticky_superacc_i128_zero();
    u32 nonfin = 0u;
    if (part_u128 != 0u) {
        StickySplitKPartU128 p = ((const StickySplitKPartU128*)sticky_out_u32)[dst_idx];
        s128 = StickySuperAccI128{p.sign & 1u, 0u, p.hi, p.lo, p.exp2};
        nonfin = p.nonfin_bits;
    } else {
        StickySplitKPartI64 p = ((const StickySplitKPartI64*)sticky_out_u32)[dst_idx];
        s64 = StickyAccI64{p.acc, p.exp2};
        nonfin = p.nonfin_bits;
    }

    u32 k_lim = opaque_u32_v(k_cols);
    #pragma clang loop unroll(disable)
    for (u32 it = iter_beg; it < iter_end; ++it) {
        u32 col = csr_ck[it];
        if (col >= k_lim) {
            continue;
        }
        u32 xb = (act_elem_stride == 0u)
            ? load_act_any_dtype_f32_bits_int(act_raw_u32, tok * k_lim + col, act_dt)
            : act_raw_u32[(r_slot * k_lim + col) * act_elem_stride];
        u32 wb = csr_cv[it];
        u32 xmag = xb & w64_vgpr_const(0x7FFFFFFFu);
        if (xmag >= w64_vgpr_const(0x7F800000u)) {
            u32 tnf = ((wb & w64_vgpr_const(0x7FFFFFFFu)) == 0u)
                ? 0x7FC00000u
                : ((xb ^ (wb & w64_vgpr_const(0x80000000u))) | ((xmag > w64_vgpr_const(0x7F800000u)) ? 0x00400000u : 0u));
            if (nonfin == 0u) {
                nonfin = tnf;
            } else {
                u32 ma = nonfin & w64_vgpr_const(0x7FFFFFFFu);
                u32 mb = tnf & w64_vgpr_const(0x7FFFFFFFu);
                nonfin = (ma > w64_vgpr_const(0x7F800000u)) ? (nonfin | 0x00400000u)
                       : ((mb > w64_vgpr_const(0x7F800000u)) ? (tnf | 0x00400000u)
                       : ((ma == w64_vgpr_const(0x7F800000u) && mb == w64_vgpr_const(0x7F800000u) && ((nonfin ^ tnf) >> 31u) != 0u)
                           ? 0x7FC00000u
                           : ((ma == w64_vgpr_const(0x7F800000u)) ? nonfin : tnf)));
            }
        } else {
            StickyAccI64 xs = unpack_ieee_f32_bits_to_sticky_i64(xb);
            StickyAccI64 ws = unpack_ieee_f32_bits_to_sticky_i64(wb);
            if (xs.acc != 0LL && ws.acc != 0LL) {
                i64 prod = ws.acc * xs.acc;
                i32 pexp = ws.exp2 + xs.exp2;
                if (part_u128 != 0u) {
                    s128 = sticky_superacc_i128_merge(s128, sticky_superacc_i128_from_i64(prod, pexp));
                } else {
                    s64 = sticky_acc_i64_merge(s64, sticky_acc_i64_from_i64(prod, pexp));
                }
            }
        }
    }

    if (part_u128 != 0u) {
        ((StickySplitKPartU128*)sticky_out_u32)[dst_idx] =
            StickySplitKPartU128{s128.hi, s128.lo, s128.exp2, s128.sign & 1u, nonfin, 0u};
    } else {
        ((StickySplitKPartI64*)sticky_out_u32)[dst_idx] =
            StickySplitKPartI64{s64.acc, s64.exp2, nonfin};
    }
}
#endif // !__gfx1200__ && !__gfx1201__

// ============================================================================
// 2. Compact Backward-Compatible Compressed Sparse Row Wrappers (Pre-3C.2/3C.4 f32 Callers)
// ============================================================================

static __attribute__((always_inline)) f32 accum_inline_h64_csr_row_f32(
    f32 acc_r,
    const u32* hro,
    const u32* hck,
    const f32* hval,
    const f32* x_h64_f32,
    u32 rm,
    u32 tok_n,
    u32 k_stride,
    u32 k_limit
) {
    u32 acc_b = f32_to_u32_bits(acc_r);
    const u32* hv_u32 = (const u32*)hval;
    const u32* xh_u32 = (const u32*)x_h64_f32;
    #pragma clang loop unroll(disable)
    for (u32 ci = hro[rm]; ci < hro[rm + 1u]; ++ci) {
        u32 ck = hck[ci];
        if (ck < k_limit) {
            acc_b = ieee_f32_add_bits_int(acc_b, ieee_f32_mul_bits_int(hv_u32[ci], xh_u32[tok_n * k_stride + ck]));
        }
    }
    return u32_to_f32(acc_b);
}

static __attribute__((always_inline)) f32 accum_inline_nat_csr_row_f32(
    f32 acc_r,
    const u32* nro,
    const u32* nck,
    const f32* nval,
    const u32* x_nat_u32,
    u32 rm,
    u32 tok_n,
    u32 K_cols,
    u32 x_dtype
) {
    u32 acc_b = f32_to_u32_bits(acc_r);
    const u32* nv_u32 = (const u32*)nval;
    #pragma clang loop unroll(disable)
    for (u32 ci = nro[rm]; ci < nro[rm + 1u]; ++ci) {
        u32 ck = nck[ci];
        if (ck < K_cols) {
            u32 xb = load_act_elem_f32_bits_int(x_nat_u32, tok_n * K_cols + ck, x_dtype);
            acc_b = ieee_f32_add_bits_int(acc_b, ieee_f32_mul_bits_int(nv_u32[ci], xb));
        }
    }
    return u32_to_f32(acc_b);
}

template <u32 WAVE_SIZE>
static __attribute__((always_inline)) f32 accum_strided_mc_csr_wave_f32(
    f32 lane_acc,
    const u32* mc_plan_u32,
    const u32* x_u32,
    const f32* x_h64_f32,
    f32 tensor_scale_s2,
    u32 row_m,
    u32 col_n,
    u32 K,
    u32 x_dtype,
    u32 lane
) {
    u32 mc_flags = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    u32 acc_b = f32_to_u32_bits(lane_acc);
    u32 s2_b = f32_to_u32_bits(tensor_scale_s2);
    const u32* xh_u32 = (const u32*)x_h64_f32;
    #pragma clang loop unroll(disable)
    for (u32 pass = 0u; pass < 2u; ++pass) {
        bool en = (pass == 0u)
            ? (((mc_flags & LSI4_MC_STATIC_HAS_H64_CSR) != 0u) && (xh_u32 != nullptr))
            : ((mc_flags & LSI4_MC_STATIC_HAS_NAT_CSR) != 0u);
        if (!en) {
            continue;
        }
        u32 ro_w = (pass == 0u) ? LSI4_MC_WORD_H64_CSR_ROW_OFF_PTR_LO : LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO;
        u32 ck_w = (pass == 0u) ? LSI4_MC_WORD_H64_CSR_COL_IDX_PTR_LO : LSI4_MC_WORD_NAT_CSR_COL_IDX_PTR_LO;
        u32 vl_w = (pass == 0u) ? LSI4_MC_WORD_H64_CSR_VALS_PTR_LO : LSI4_MC_WORD_NAT_CSR_VALS_PTR_LO;
        const u32* ro = load_vptr_u32_v3(mc_plan_u32, ro_w);
        const u32* ck_arr = load_vptr_u32_v3(mc_plan_u32, ck_w);
        const u32* val_u32 = load_vptr_u32_v3(mc_plan_u32, vl_w);
        if (ro != nullptr && ck_arr != nullptr && val_u32 != nullptr) {
            u32 beg = ro[row_m];
            u32 end = ro[row_m + 1u];
            #pragma clang loop unroll(disable)
            for (u32 ci = beg + lane; ci < end; ci += WAVE_SIZE) {
                u32 ck = ck_arr[ci];
                if (ck < K) {
                    u32 xb = (pass == 0u)
                        ? xh_u32[col_n * K + ck]
                        : load_act_elem_f32_bits_int(x_u32, col_n * K + ck, x_dtype);
                    u32 ws = ieee_f32_mul_bits_int(val_u32[ci], s2_b);
                    acc_b = ieee_f32_add_bits_int(acc_b, ieee_f32_mul_bits_int(ws, xb));
                }
            }
        }
    }
    return u32_to_f32(acc_b);
}

static __attribute__((always_inline)) void apply_h64_csr_block64_pair_f32(
    const u32* mc_plan_u32,
    u32 rg,
    u32 blk64_col,
    u32 k0,
    u32 k1,
    f32& w0,
    f32& w1,
    u32& blk_is_h64
) {
    const u32* hro = load_vptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_H64_CSR_ROW_OFF_PTR_LO);
    const u32* hck = load_vptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_H64_CSR_COL_IDX_PTR_LO);
    const u32* hv_u32 = load_vptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_H64_CSR_VALS_PTR_LO);
    if (hro != nullptr && hck != nullptr && hv_u32 != nullptr) {
        u32 w0_b = f32_to_u32_bits(w0);
        u32 w1_b = f32_to_u32_bits(w1);
        u32 beg = hro[rg];
        u32 end = hro[rg + 1u];
        u32 b_lo = blk64_col * 64u;
        u32 b_hi = (blk64_col + 1u) * 64u;
        #pragma clang loop unroll(disable)
        for (u32 ci = beg; ci < end; ++ci) {
            u32 ck = hck[ci];
            if (ck >= b_lo && ck < b_hi) {
                blk_is_h64 = 1u;
                if (ck == k0 || ck == k1) {
                    u32 cur = (ck == k0) ? w0_b : w1_b;
                    u32 upd = ieee_f32_add_bits_int(cur, hv_u32[ci]);
                    if (ck == k0) w0_b = upd; else w1_b = upd;
                }
            }
        }
        w0 = u32_to_f32(w0_b);
        w1 = u32_to_f32(w1_b);
    }
}

static __attribute__((always_inline)) void apply_h64_csr_block64_lane_f32(
    const u32* mc_plan_u32,
    u32 rg,
    u32 blk64_col,
    u32 kg,
    f32& wv,
    u32& blk_is_h64
) {
    const u32* hro = load_desc_ptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_H64_CSR_ROW_OFF_PTR_LO);
    const u32* hck = load_desc_ptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_H64_CSR_COL_IDX_PTR_LO);
    const u32* hv_u32 = load_desc_ptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_H64_CSR_VALS_PTR_LO);
    if (hro != nullptr && hck != nullptr && hv_u32 != nullptr) {
        u32 w_b = f32_to_u32_bits(wv);
        u32 beg = hro[rg];
        u32 end = hro[rg + 1u];
        u32 b_lo = blk64_col * 64u;
        u32 b_hi = (blk64_col + 1u) * 64u;
        #pragma clang loop unroll(disable)
        for (u32 ci = beg; ci < end; ++ci) {
            u32 ck = hck[ci];
            if (ck >= b_lo && ck < b_hi) {
                blk_is_h64 = 1u;
                if (ck == kg) w_b = ieee_f32_add_bits_int(w_b, hv_u32[ci]);
            }
        }
        wv = u32_to_f32(w_b);
    }
}

static __attribute__((always_inline)) void apply_plan_nat_csr_pair_f32(
    const u32* plan_desc_u32,
    u32 rg,
    u32 k0,
    u32 k1,
    f32 scale_mult,
    f32& w0,
    f32& w1
) {
    const u32* csr_ro = load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_CSR_ROW_OFF_PTR_LO);
    const u32* csr_ck = load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_CSR_COL_IDX_PTR_LO);
    const u32* csr_v = load_vptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_CSR_VALS_PTR_LO);
    if (csr_ro != nullptr && csr_ck != nullptr && csr_v != nullptr) {
        u32 sm_b = f32_to_u32_bits(scale_mult);
        u32 w0_b = f32_to_u32_bits(w0);
        u32 w1_b = f32_to_u32_bits(w1);
        u32 beg = csr_ro[rg];
        u32 end = csr_ro[rg + 1u];
        #pragma clang loop unroll(disable)
        for (u32 ci = beg; ci < end; ++ci) {
            u32 ck = csr_ck[ci];
            if (ck == k0 || ck == k1) {
                u32 cur = (ck == k0) ? w0_b : w1_b;
                u32 term = (sm_b == 0x3F800000u) ? csr_v[ci] : ieee_f32_mul_bits_int(csr_v[ci], sm_b);
                u32 upd = ieee_f32_add_bits_int(cur, term);
                if (ck == k0) w0_b = upd; else w1_b = upd;
            }
        }
        w0 = u32_to_f32(w0_b);
        w1 = u32_to_f32(w1_b);
    }
}

static __attribute__((always_inline)) void apply_plan_nat_csr_lane_f32(
    const u32* plan_desc_u32,
    u32 rg,
    u32 kg,
    f32 scale_mult,
    f32& wv
) {
    const u32* csr_ro = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_CSR_ROW_OFF_PTR_LO);
    const u32* csr_ck = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_CSR_COL_IDX_PTR_LO);
    const u32* csr_v = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_CSR_VALS_PTR_LO);
    if (csr_ro != nullptr && csr_ck != nullptr && csr_v != nullptr) {
        u32 sm_b = f32_to_u32_bits(scale_mult);
        u32 w_b = f32_to_u32_bits(wv);
        u32 beg = csr_ro[rg];
        u32 end = csr_ro[rg + 1u];
        #pragma clang loop unroll(disable)
        for (u32 ci = beg; ci < end; ++ci) {
            if (csr_ck[ci] == kg) {
                u32 term = (sm_b == 0x3F800000u) ? csr_v[ci] : ieee_f32_mul_bits_int(csr_v[ci], sm_b);
                w_b = ieee_f32_add_bits_int(w_b, term);
            }
        }
        wv = u32_to_f32(w_b);
    }
}

template <u32 WAVE_SIZE>
static __attribute__((always_inline)) void csr_patch_gemm_common(
    const u32* __restrict__ row_offsets,
    const u32* __restrict__ col_k_indices,
    const f32* __restrict__ vals_f32,
    const u32* __restrict__ x_u32,
    f32* __restrict__ c_out,
    u32 M,
    u32 N,
    u32 K,
    u32 x_dtype
) {
    u32 col_n = __builtin_amdgcn_workgroup_id_x();
    u32 row_m = __builtin_amdgcn_workgroup_id_y();
    u32 lane = __builtin_amdgcn_workitem_id_x();
    if (row_m >= M || col_n >= N) {
        return;
    }

    const u32* vals_u32 = (const u32*)vals_f32;
    u32* c_out_u32 = (u32*)c_out;
    u32 beg = row_offsets[row_m];
    u32 end = row_offsets[row_m + 1u];
    u32 acc_bits = 0u;
    for (u32 idx = beg + lane; idx < end; idx += 64u) {
        u32 k_idx = col_k_indices[idx];
        if (k_idx < K) {
            u32 xv = load_act_elem_f32_bits_int(x_u32, col_n * K + k_idx, x_dtype);
            acc_bits = ieee_f32_add_bits_int(acc_bits, ieee_f32_mul_bits_int(vals_u32[idx], xv));
        }
    }

    if constexpr (WAVE_SIZE == 32u) {
        __lds u32 s_red[2];
        u32 wave_id = lane >> 5u;
        u32 wlane = lane & 31u;
        #pragma unroll
        for (u32 off = 16u; off >= 1u; off >>= 1u) {
            u32 peer = (u32)__builtin_amdgcn_ds_bpermute((i32)((wlane ^ off) << 2u), (i32)acc_bits);
            acc_bits = ieee_f32_add_bits_int(acc_bits, peer);
        }
        if (wlane == 0u) {
            s_red[wave_id] = acc_bits;
        }
        _strict_barrier();
        if (lane == 0u) {
            u32 wg_sum = ieee_f32_add_bits_int(s_red[0], s_red[1]);
            u32 dst_idx = col_n * M + row_m;
            c_out_u32[dst_idx] = ieee_f32_add_bits_int(c_out_u32[dst_idx], wg_sum);
        }
    } else {
        #pragma unroll
        for (u32 off = 32u; off >= 1u; off >>= 1u) {
            u32 peer = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ off) << 2u), (i32)acc_bits);
            acc_bits = ieee_f32_add_bits_int(acc_bits, peer);
        }
        if (lane == 0u) {
            u32 dst_idx = col_n * M + row_m;
            c_out_u32[dst_idx] = ieee_f32_add_bits_int(c_out_u32[dst_idx], acc_bits);
        }
    }
}

#endif // LSI4_GPU_AMD_INLINE_OUTLIER_STRIP_HPP
