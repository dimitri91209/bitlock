// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/common/ieee754_chunk_epilogue.hpp — Canonical Single-Definition RDNA 4 (gfx1201,
// gfx1200, Wave32) 1-Cycle Hardware IEEE-754 Chunk Reduction Helpers (b64_seq4_alltree,
// b64_256_w8_tree), Coalesced LDS StickyAccI64 Accumulators, Inline Natural-CSR Residual
// Helpers, RNE BF16/FP16/FP32 Output Packers, and HIP-Graph-Safe Self-Resetting grid_z Split-K Epilogues.
//
// What this module computes:
//   Provides explicit non-contracted 1-cycle hardware IEEE-754 FP32 VALU primitives (v_add_f32,
//   v_sub_f32, v_mul_f32, v_ldexp_f32), deterministic pairwise chunk reductions (b64_seq4_alltree,
//   b64_256_w8_tree), zero-bank-conflict LDS StickyAccI64 accumulators, inline natural Compressed
//   Sparse Row residual accumulators, round-to-nearest-even BF16/FP16/FP32 output encoders/stores,
//   output encoders/stores, and self-resetting grid_z Split-K reductions.
//
// Why its math is exact:
//   Explicit inline assembly and #pragma clang fp contract(off) guarantee exact IEEE-754 single-op
//   rounding in fixed pairwise tree order (0 FMA contraction drift), while 62-bit StickyAccI64
//   preserves exact sticky bits across arbitrary non-FP32 K-splits before one final ties-to-even
//   round-to-nearest conversion.
//
// Used by:
//   - Included by gpu_amd/rdna4/{gemv,gemm,moe,funnel}/*.hpp modules.
//
// Calls:
//   - Primitives in gpu_amd/rdna4/common/raw_act_loaders.hpp and
//     gpu_amd/include/{inline_outlier_strip, splitk_epilogue_common}.hpp.

#include "raw_act_loaders.hpp"
#include "../../include/inline_outlier_strip.hpp"
#include "../../include/splitk_epilogue_common.hpp"

// ============================================================================
// 1. 1-Cycle Hardware IEEE-754 FP32 Primitives (Explicit Non-Fused VALU Ops)
// ============================================================================

static __attribute__((always_inline)) u32 ieee_f32_mul_rdna4(u32 a_bits, u32 b_bits) {
    f32 r;
    asm("v_mul_f32 %0, %1, %2" : "=v"(r) : "v"(u32_to_f32(a_bits)), "v"(u32_to_f32(b_bits)));
    return f32_to_u32_bits(r);
}

static __attribute__((always_inline)) u32 ieee_f32_add_rdna4(u32 a_bits, u32 b_bits) {
    f32 r;
    asm("v_add_f32 %0, %1, %2" : "=v"(r) : "v"(u32_to_f32(a_bits)), "v"(u32_to_f32(b_bits)));
    return f32_to_u32_bits(r);
}

static __attribute__((always_inline)) u32 ieee_f32_sub_rdna4(u32 a_bits, u32 b_bits) {
    f32 r;
    asm("v_sub_f32 %0, %1, %2" : "=v"(r) : "v"(u32_to_f32(a_bits)), "v"(u32_to_f32(b_bits)));
    return f32_to_u32_bits(r);
}

static __attribute__((always_inline)) f32 ieee_f32_ldexp_rdna4(f32 x, i32 exp2) {
    return __builtin_amdgcn_ldexpf(x, exp2);
}

static __attribute__((always_inline)) i32 ieee_pow2_bits_to_exp2_int(u32 bits, bool& is_zero) {
    u32 mag = bits & 0x7FFFFFFFu;
    is_zero = (mag == 0u);
    u32 eraw = opaque_u32_v(mag >> 23u);
    u32 safe_m = (mag != 0u) ? mag : 1u;
    i32 sub_e = -118 - (i32)__builtin_clz(safe_m);
    return (eraw != 0u) ? ((i32)eraw - 127) : sub_e;
}

static __attribute__((always_inline)) u32 const_sgpr_u32_rdna4(u32 v) {
    asm volatile("" : "+s"(v));
    return v;
}

static __attribute__((always_inline)) u32 mul24_u32_rdna4(u32 a, u32 b) {
    u32 r;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}

// ============================================================================
// 2. Canonical Chunk Reduction Helpers (b64_seq4_alltree & b64_256_w8_tree)
// ============================================================================

// Pairwise binary halving reduction (`alltree`, odd tail carried unmodified) over Wave-0 LDS f32 slots.
static __attribute__((always_inline)) u32 reduce_pq_lds_alltree_rdna4(
    __attribute__((address_space(3))) u32 (*buf)[16],
    u32 count,
    u32 lane,
    bool valid
) {
    u32 len = count;
    #pragma clang loop unroll(disable)
    while (len > 1u) {
        u32 next_len = (len + 1u) >> 1u;
        #pragma clang loop unroll(disable)
        for (u32 ti = 0u; ti < next_len; ++ti) {
            if (valid) {
                u32 a = buf[2u * ti][lane];
                buf[ti][lane] = (2u * ti + 1u < len)
                    ? ieee_f32_add_rdna4(a, buf[2u * ti + 1u][lane]) : a;
            }
            _wave32_lds_fence();
        }
        len = next_len;
    }
    return (valid && count > 0u) ? buf[0u][lane] : 0u;
}

// Intra-256-col 4-block pairwise tree ((b0 + b1) + (b2 + b3)) for `b64_256_w8_tree`.
static inline __attribute__((always_inline)) u32 b64_256_w8_tree_quad_rdna4(
    u32 b_f32_0,
    u32 b_f32_1,
    u32 b_f32_2,
    u32 b_f32_3
) {
    u32 x0 = b_f32_0, x1 = b_f32_1, x2 = b_f32_2, x3 = b_f32_3;
    #pragma unroll
    for (u32 ts = 0u; ts < 3u; ++ts) {
        u32 lhs = (ts == 0u) ? x0 : ((ts == 1u) ? x2 : x0);
        u32 rhs = (ts == 0u) ? x1 : ((ts == 1u) ? x3 : x1);
        u32 s = ieee_f32_add_rdna4(lhs, rhs);
        if (ts == 0u) x0 = s;
        else if (ts == 1u) x1 = s;
        else x0 = s;
    }
    return x0;
}

// Cross-wave 8-wave `b64_256_w8_tree` publish + Wave-0 binary tree reduction:
// ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7)).
static inline __attribute__((always_inline)) u32 b64_256_w8_tree_reduce_rdna4(
    __attribute__((address_space(3))) u32 (*chunk_f32)[16],
    u32 wave_id,
    u32 lane,
    bool valid_lane,
    u32 w_acc_f32
) {
    if (lane < 16u) {
        chunk_f32[wave_id][lane] = w_acc_f32;
    }
    _strict_barrier();
    if (wave_id != 0u) {
        return 0u;
    }
    return reduce_pq_lds_alltree_rdna4(chunk_f32, 8u, lane, valid_lane);
}

// Batch-finalizer for `b64_seq4_alltree` over up to 64 chunks per batch in `chunk_f32[0..64)`
// plus cross-batch `alltree` in `chunk_f32[64..80)`.
static __attribute__((always_inline)) void b64_seq4_alltree_finish_batch_rdna4(
    __attribute__((address_space(3))) u32 (*chunk_f32)[16],
    u32 wave_id,
    u32 c_base,
    u32 batch_chunks,
    bool is_last_batch,
    u32 lane,
    bool valid_lane,
    u32& acc_f32
) {
    _strict_barrier();
    if (wave_id == 0u) {
        u32 batch_sum = reduce_pq_lds_alltree_rdna4(chunk_f32, batch_chunks, lane, valid_lane);
        u32 b_idx = (c_base >> 6u) & 15u;
        if (!is_last_batch) {
            if (valid_lane) chunk_f32[64u + b_idx][lane] = batch_sum;
        } else if (b_idx > 0u) {
            if (valid_lane) chunk_f32[64u + b_idx][lane] = batch_sum;
            _wave32_lds_fence();
            acc_f32 = reduce_pq_lds_alltree_rdna4(&chunk_f32[64u], b_idx + 1u, lane, valid_lane);
        } else {
            acc_f32 = batch_sum;
        }
    }
    if (!is_last_batch) {
        _strict_barrier();
    }
}

// ============================================================================
// 3. Coalesced Zero-Bank-Conflict LDS Layouts & StickyAccI64 Helpers
// ============================================================================

template <bool IS_PREFILL, bool USE_U128>
static constexpr u32 rdna4_mc_r_step() {
    return IS_PREFILL ? (USE_U128 ? 2u : 4u) : 8u;
}

template <bool IS_PREFILL, bool USE_U128>
struct __attribute__((aligned(16))) Rdna4McSpecLds;

template <>
struct __attribute__((aligned(16))) Rdna4McSpecLds<false, false> {
    i64 acc_sig[8][32];
    u32 acc_exp_pk[4][32];
};

template <>
struct __attribute__((aligned(16))) Rdna4McSpecLds<true, false> {
    i64 acc_sig[4][128];
    u32 acc_exp_pk[2][128];
    u32 act[16][36];
};

static __attribute__((always_inline)) i32 unpack_exp16_slot(u32 pk, u32 hi_slot) {
    u32 raw16 = (pk >> (hi_slot * 16u)) & 0xFFFFu;
    return (i32)(raw16 ^ 0x8000u) - 0x8000;
}

static __attribute__((always_inline)) u32 write_exp16_slot(u32 pk, u32 hi_slot, i32 exp2) {
    u32 sh = hi_slot * 16u;
    i32 cl = (exp2 < -32768) ? -32768 : ((exp2 > 32767) ? 32767 : exp2);
    return (pk & ~(0xFFFFu << sh)) | (((u32)cl & 0xFFFFu) << sh);
}

template <bool USE_U128>
static __attribute__((always_inline)) void stage_rdna4_prefill_act_stride36(
    __attribute__((address_space(3))) Rdna4McSpecLds<true, USE_U128>& lds,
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
        const u32* g_rec = ptr_add_u32_masked(single_src, (gn * num_b64 + blk64) * ACT_TILE_U32_STRIDE);
        lds.act[c_loc][lane] = (gn < N) ? g_rec[lane] : 0u;
        if (lane < 4u) {
            lds.act[c_loc][32u + lane] = (gn < N) ? g_rec[LSI4_RDNA4_ACT_SCALE_X24_WORD + lane] : 0u;
        }
    }
    _strict_barrier();
}

template <bool IS_PREFILL, bool USE_U128>
static __attribute__((always_inline)) u32 load_act_meta_word_rdna4(
    __attribute__((address_space(3))) const Rdna4McSpecLds<IS_PREFILL, USE_U128>& lds,
    const u32* act_gmem,
    bool use_coop_lds,
    u32 id16,
    u32 lds_col,
    u32 gmem_word
) {
    if constexpr (IS_PREFILL) {
        return use_coop_lds ? lds.act[id16][lds_col] : act_gmem[gmem_word];
    } else {
        (void)lds; (void)use_coop_lds; (void)id16; (void)lds_col;
        return act_gmem[gmem_word];
    }
}

template <bool IS_PREFILL, bool USE_U128>
static __attribute__((always_inline)) i32x2 load_act_iu8_pair_rdna4(
    __attribute__((address_space(3))) const Rdna4McSpecLds<IS_PREFILL, USE_U128>& lds,
    const u32* act_gmem,
    bool use_coop_lds,
    u32 id16,
    u32 g,
    u32 half,
    u32 limb_idx
) {
    if constexpr (IS_PREFILL) {
        if (use_coop_lds) {
            u32 wo = limb_idx * 16u + (g * 2u + half) * 2u;
            return (i32x2){(i32)lds.act[id16][wo], (i32)lds.act[id16][wo + 1u]};
        }
    } else {
        (void)lds; (void)use_coop_lds; (void)id16;
    }
    u32 gmem_off = (limb_idx == 0u) ? LSI4_RDNA4_ACT_IU8_B2_OFF : LSI4_RDNA4_ACT_IU8_B1_OFF;
    return ((const i32x2*)ptr_add_u32_masked(act_gmem, gmem_off))[g * 2u + half];
}

static __attribute__((always_inline)) StickyAccI64 horner_i64_rem8_to_sticky_rdna4(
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

static __attribute__((always_inline)) u32 clz64_fast_rdna4(u64 x) {
    u32 hi = (u32)(x >> 32u);
    u32 lo = (u32)x;
    u32 c_hi = (u32)__builtin_clz(hi | 1u);
    u32 c_lo = (lo != 0u) ? (32u + (u32)__builtin_clz(lo | 1u)) : 64u;
    return (hi != 0u) ? c_hi : c_lo;
}

static __attribute__((always_inline)) u32 ctz64_fast_rdna4(u64 x) {
    u32 lo = (u32)x;
    u32 hi = (u32)(x >> 32u);
    u32 c_lo = (u32)__builtin_ctz(lo | 0x80000000u);
    u32 c_hi = (hi != 0u) ? (32u + (u32)__builtin_ctz(hi | 0x80000000u)) : 64u;
    return (lo != 0u) ? c_lo : c_hi;
}

static __attribute__((always_inline)) u32 udiv32_compact_rdna4(u32 num, u32 den) {
    if (den <= 1u) return num;
    if ((den & (den - 1u)) == 0u) return num >> (u32)__builtin_ctz(den);
    u32 q = 0u, r = 0u;
    #pragma clang loop unroll(disable)
    for (u32 b = 0u; b < 32u; ++b) {
        r = (r << 1u) | ((num >> (31u - b)) & 1u);
        if (r >= den) { r -= den; q |= (1u << (31u - b)); }
    }
    return q;
}

static __attribute__((always_inline)) StickyAccI64 merge_acc_i64_fused_rdna4(
    StickyAccI64 a,
    StickyAccI64 b
) {
    bool a_zero = (a.acc == 0LL);
    bool b_zero = (b.acc == 0LL);
    bool swap = a_zero || (!b_zero && (b.exp2 > a.exp2));
    StickyAccI64 hi = swap ? b : a;
    StickyAccI64 lo = swap ? a : b;
    StickyAccI64 res = hi;
    if (lo.acc != 0LL) {
        u64 mag_hi = u64_abs_i64(hi.acc);
        u32 msb_hi = 63u - clz64_fast_rdna4(mag_hi);
        u32 headroom = (msb_hi < 60u) ? (60u - msb_hi) : 0u;
        u32 d = (u32)(hi.exp2 - lo.exp2);
        bool fits = (d <= headroom);
        u32 sh_hi = fits ? d : (headroom + 1u);
        i32 e_out = fits ? lo.exp2 : (hi.exp2 - (i32)headroom - 1);
        u64 lo_m = u64_abs_i64(lo.acc);
        u32 sh_lo = fits ? 0u : (d - headroom - 1u);
        u32 sh_c = (sh_lo < 63u) ? sh_lo : 63u;
        u64 q_lo = (sh_lo >= 64u) ? 0ULL : (lo_m >> sh_c);
        u64 rem_mask = (sh_lo >= 64u) ? ~0ULL : ((1ULL << sh_c) - 1ULL);
        u64 st_lo = ((lo_m & rem_mask) != 0ULL) ? 1ULL : 0ULL;
        u64 lo_sm = q_lo | st_lo;
        i64 lo_aligned = fits ? lo.acc : ((lo.acc < 0LL) ? (i64)(0ULL - lo_sm) : (i64)lo_sm);
        i64 sum = shl_i64_safe(hi.acc, sh_hi) + lo_aligned;
        u64 abs_sum = u64_abs_i64(sum);
        bool ovf = (abs_sum >= (1ULL << 62u));
        u64 ovf_mag = (abs_sum >> 1u) | (abs_sum & 1ULL);
        i64 norm_sum = ovf ? ((sum < 0LL) ? (i64)(0ULL - ovf_mag) : (i64)ovf_mag) : sum;
        i32 norm_exp = (sum == 0LL) ? 0 : (ovf ? (e_out + 1) : e_out);
        res = StickyAccI64{norm_sum, norm_exp};
    }
    u32 tz = (res.acc != 0LL) ? ctz64_fast_rdna4((u64)res.acc) : 0u;
    return StickyAccI64{res.acc >> tz, (res.acc == 0LL) ? 0 : (res.exp2 + (i32)tz)};
}

static __attribute__((always_inline)) StickyAccI64 scale_i64_by_u32_rdna4(
    StickyAccI64 v,
    u32 sig32_u,
    i32 exp_sc,
    u32 neg_sc
) {
    StickyAccI64 res = sticky_acc_i64_zero();
    if (v.acc != 0LL && sig32_u != 0u) {
        u32 tz = (u32)__builtin_ctz(sig32_u);
        u32 u = sig32_u >> tz;
        u32 neg = ((v.acc < 0LL) ? 1u : 0u) ^ (neg_sc & 1u);
        u64 p_hi = 0ULL, p_lo = 0ULL;
        mul_u64_u32_to_u128(u64_abs_i64(v.acc), u, p_hi, p_lo);
        u64 out_mag = p_lo;
        i32 out_exp = v.exp2 + exp_sc + (i32)tz;
        if (p_hi != 0ULL || p_lo >= (1ULL << 62u)) {
            u32 shr = (p_hi != 0ULL) ? (34u - (u32)__builtin_clz((u32)p_hi | 1u)) : ((p_lo >= (1ULL << 63u)) ? 2u : 1u);
            u64 st = ((p_lo & ((1ULL << shr) - 1ULL)) != 0ULL) ? 1ULL : 0ULL;
            out_mag = (p_lo >> shr) | (p_hi << (64u - shr)) | st;
            out_exp += (i32)shr;
        }
        res = StickyAccI64{(neg != 0u) ? (i64)(0ULL - out_mag) : (i64)out_mag, out_exp};
    }
    return res;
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

// ============================================================================
// 4. Post-Scale, RNE Output Packers, Inline NAT_CSR & grid_z Split-K Epilogues
// ============================================================================

static __attribute__((always_inline)) u32 rne_i64_exp2_to_f32_fast_rdna4(i64 z, i32 exp2) {
    u64 mag = u64_abs_i64(z);
    u64 safe_mag = (mag != 0ULL) ? mag : 1ULL;
    u32 sign = (z < 0LL) ? 0x80000000u : 0u;
    u32 lz = clz64_fast_rdna4(safe_mag);
    u64 m64 = safe_mag << lz;
    u32 m31 = (u32)(m64 >> 33u) | (((m64 & 0x1FFFFFFFFULL) != 0ULL) ? 1u : 0u);
    i32 e_norm = exp2 + (190 - (i32)lz);
    u32 s = 7u + (u32)__builtin_elementwise_min(__builtin_elementwise_max(1 - e_norm, 0), 24);
    u32 rne_bias = ((1u << (s - 1u)) - 1u) + ((m31 >> s) & 1u);
    u32 q = (e_norm <= -24) ? 0u : ((m31 + rne_bias) >> s);
    u32 base_exp = (e_norm >= 1) ? ((u32)(e_norm - 1) << 23u) : 0u;
    u32 comb = base_exp + q;
    u32 clamped = (e_norm > 254 || comb >= 0x7F800000u) ? 0x7F800000u : comb;
    return (mag == 0ULL) ? 0u : (sign | clamped);
}

static __attribute__((always_inline)) u32 rne_sticky_to_out_fused_rdna4(
    StickyAccI64 acc,
    u32 nonfin_f32_bits,
    u32 zneg,
    u32 out_dtype
) {
    u32 s_odt = __builtin_amdgcn_readfirstlane(out_dtype);
    bool is_f32 = (s_odt == LSI4_GPU_DTYPE_F32);
    bool is_f16 = (s_odt == LSI4_GPU_DTYPE_F16);
    u32 sign_pos = is_f32 ? 0x80000000u : 0x8000u;
    u32 res = 0u;
    if (nonfin_f32_bits != 0u) {
        bool is_nan = (nonfin_f32_bits & 0x7FFFFFFFu) > 0x7F800000u;
        res = is_f32 ? nonfin_f32_bits
            : (is_f16
                ? (((nonfin_f32_bits >> 16u) & 0x8000u) | (is_nan ? 0x7E00u : 0x7C00u))
                : (((nonfin_f32_bits >> 16u) & 0xFFFFu) | (is_nan ? 0x0040u : 0u)));
    } else if (acc.acc == 0LL) {
        res = (zneg != 0u) ? sign_pos : 0u;
    } else {
        u32 e_bits = is_f16 ? 5u : 8u;
        u32 p_bits = is_f32 ? 23u : (is_f16 ? 10u : 7u);
        i32 bias = is_f16 ? 15 : 127;
        i32 max_ne = is_f16 ? 30 : 254;
        u32 sbit = (acc.acc < 0LL) ? sign_pos : 0u;
        u64 mag = u64_abs_i64(acc.acc);
        u32 lz = clz64_fast_rdna4(mag);
        u64 m64 = mag << lz;
        u32 m31 = (u32)(m64 >> 33u) | (((m64 & 0x1FFFFFFFFULL) != 0ULL) ? 1u : 0u);
        i32 e_norm = acc.exp2 + (63 - (i32)lz) + bias;
        u32 s = (30u - p_bits) + (u32)__builtin_elementwise_min(__builtin_elementwise_max(1 - e_norm, 0), (i32)p_bits + 1);
        u32 rne_bias = ((1u << (s - 1u)) - 1u) + ((m31 >> s) & 1u);
        u32 q_rne = (e_norm < -(i32)p_bits) ? 0u : ((m31 + rne_bias) >> s);
        u32 base_exp = (e_norm >= 1 && e_norm <= max_ne) ? ((u32)(e_norm - 1) << p_bits) : 0u;
        u32 inf_bits = ((1u << e_bits) - 1u) << p_bits;
        u32 comb = (e_norm > max_ne) ? inf_bits : (base_exp + q_rne);
        res = sbit | ((comb >= inf_bits) ? inf_bits : comb);
    }
    return res;
}

static __attribute__((always_inline)) u32 encode_f32_bits_to_out_rdna4(u32 u, u32 out_dtype) {
    u32 s_odt = __builtin_amdgcn_readfirstlane(out_dtype);
    if (s_odt == LSI4_GPU_DTYPE_F32) return u;
    if (s_odt == LSI4_GPU_DTYPE_F16) return f32_bits_to_f16_u16_rdna4(u);
    return f32_bits_to_bf16_u16_rdna4(u);
}

static __attribute__((always_inline)) f32 eval_post_scale_f32_rdna4(
    u32 ps_sig32,
    u32 ps_ef,
    bool& out_is_unit,
    bool& out_is_zero,
    u32& out_nf_bits
) {
    out_is_unit = (ps_sig32 == 0x80000000u && ps_ef == 1u);
    out_is_zero = false;
    out_nf_bits = 0u;
    if (out_is_unit) return 1.0f;
    u32 ps_fl = ps_ef >> 16u;
    i32 ps_ex = unpack_i16_from_lo16(ps_ef);
    u32 neg_bit = ((ps_fl & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 0x80000000u : 0u;
    if ((ps_fl & LSI4_POST_SCALE_RT_FLAG_NAN) != 0u) {
        out_nf_bits = 0x7FC00000u;
        return u32_to_f32(0x7FC00000u);
    }
    if ((ps_fl & LSI4_POST_SCALE_RT_FLAG_INF) != 0u) {
        out_nf_bits = neg_bit | 0x7F800000u;
        return u32_to_f32(out_nf_bits);
    }
    if ((ps_fl & LSI4_POST_SCALE_FLAG_ZERO) != 0u || ps_sig32 == 0u) {
        out_is_zero = true;
        return u32_to_f32(neg_bit);
    }
    f32 mag = __builtin_amdgcn_ldexpf((f32)(ps_sig32 >> 8u), ps_ex - 24);
    return (neg_bit != 0u) ? -mag : mag;
}

static __attribute__((always_inline)) u32 eval_post_scale_f32_bits_pq_rdna4(
    u32 ps_sig32,
    u32 ps_ef
) {
    if (ps_sig32 == 0x80000000u && ps_ef == 1u) return 0x3F800000u;
    u32 ps_flags = ps_ef >> 16u;
    i32 ps_exp2 = unpack_i16_from_lo16(ps_ef & 0xFFFFu);
    u32 ps_sgn = ((ps_flags & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 0x80000000u : 0u;
    if ((ps_flags & LSI4_POST_SCALE_RT_FLAG_NAN) != 0u) return 0x7FC00000u;
    if ((ps_flags & LSI4_POST_SCALE_RT_FLAG_INF) != 0u) return 0x7F800000u | ps_sgn;
    if ((ps_flags & LSI4_POST_SCALE_FLAG_ZERO) != 0u || ps_sig32 == 0u) return ps_sgn;
    return ps_sgn | rne_i64_exp2_to_f32_fast_rdna4((i64)(u64)ps_sig32, ps_exp2 - 32);
}

static __attribute__((always_inline)) void apply_post_scale_sticky_i64_nf_rdna4(
    StickyAccI64& my_acc,
    u32& nf_state,
    u32 ps_sig32,
    u32 ps_exp_flags
) {
    if (ps_sig32 == 0x80000000u && ps_exp_flags == 1u && nf_state == 0u) {
        return;
    }
    u32 ps_fl = ps_exp_flags >> 16u;
    i32 ps_ex = unpack_i16_from_lo16(ps_exp_flags);
    u32 neg_sc = ((ps_fl & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 1u : 0u;
    bool ps_nan = (ps_fl & LSI4_POST_SCALE_RT_FLAG_NAN) != 0u;
    bool ps_inf = (ps_fl & LSI4_POST_SCALE_RT_FLAG_INF) != 0u;
    bool ps_z = ((ps_fl & LSI4_POST_SCALE_FLAG_ZERO) != 0u) || (!ps_nan && !ps_inf && ps_sig32 == 0u);
    u32 nf_sc = ps_nan ? 0x7FC00000u : (ps_inf ? ((neg_sc << 31u) | 0x7F800000u) : 0u);
    u32 s_z = (my_acc.acc == 0LL) ? 1u : 0u;
    u32 s_n = (my_acc.acc < 0LL) ? 1u : 0u;
    if (nf_sc != 0u || nf_state > 1u) {
        u32 cur_nf = (nf_state > 1u) ? nf_state : 0u;
        u32 lhs_n = (cur_nf != 0u) ? (cur_nf >> 31u) : s_n;
        bool any_nan = ((cur_nf & 0x7FFFFFFFu) > 0x7F800000u) || ps_nan
                     || (cur_nf != 0u && ps_z) || (nf_sc != 0u && cur_nf == 0u && s_z != 0u);
        nf_state = any_nan ? 0x7FC00000u : (((lhs_n ^ neg_sc) << 31u) | 0x7F800000u);
        my_acc = sticky_acc_i64_zero();
    } else if (ps_z || s_z != 0u) {
        nf_state = (s_n ^ neg_sc) & 1u;
        my_acc = sticky_acc_i64_zero();
    } else {
        my_acc = scale_i64_by_u32_rdna4(my_acc, ps_sig32, ps_ex - 32, neg_sc);
    }
}

static __attribute__((always_inline)) void merge_bias_and_acc_sticky_i64_g_rdna4(
    StickyAccI64& my_acc,
    u32& nf_state,
    CGPtr<u32> bias_u32,
    u32 bi_dt,
    u32 rm,
    CGPtr<u32> out_ro_u32,
    u32 out_dtype,
    u32 dst_idx,
    bool acc_mode
) {
    #pragma unroll
    for (u32 add_i = 0u; add_i < 2u; ++add_i) {
        bool do_add = (add_i == 0u) ? (bias_u32 != nullptr && bi_dt != 0u) : acc_mode;
        if (do_add) {
            u32 fbits = load_float3_f32_bits_rdna4(
                (add_i == 0u) ? bias_u32 : out_ro_u32,
                (add_i == 0u) ? rm : dst_idx,
                (add_i == 0u) ? bi_dt : out_dtype);
            u32 fmag = fbits & 0x7FFFFFFFu;
            if (fmag >= 0x7F800000u) {
                u32 cur_nf = (nf_state > 1u) ? nf_state : 0u;
                u32 lhs = (cur_nf != 0u) ? cur_nf
                    : ((my_acc.acc == 0LL) ? ((nf_state & 1u) << 31u)
                    : ((my_acc.acc < 0LL) ? 0xBF800000u : 0x3F800000u));
                nf_state = ieee_nonfin_add_bits_int(lhs, fbits);
                my_acc = sticky_acc_i64_zero();
            } else if (fmag == 0u) {
                if (nf_state <= 1u && my_acc.acc == 0LL) nf_state &= (fbits >> 31u);
            } else if (nf_state <= 1u) {
                my_acc = merge_acc_i64_fused_rdna4(my_acc, unpack_ieee_f32_bits_to_sticky_i64(fbits));
                if (my_acc.acc == 0LL) nf_state = 0u;
            }
        }
    }
}

static __attribute__((always_inline)) void store_out_row16_dpp_g_rdna4(
    GPtr<u32> out_u32,
    u32 dst_idx,
    u32 enc,
    u32 out_dtype,
    u32 out_odd,
    bool acc_mode,
    u32 lane,
    u32 rm,
    u32 M
) {
    if (lane >= 16u || rm >= M) return;
    if (out_dtype == LSI4_GPU_DTYPE_F32) {
        out_u32[dst_idx] = enc;
        return;
    }
    u32 peer_enc = (u32)__builtin_amdgcn_update_dpp(0, (i32)enc, 0xB1, 0xF, 0xF, true);
    bool pair_ok = !acc_mode && (out_odd == 0u);
    if (pair_ok && ((lane & 1u) == 0u) && (rm + 1u < M)) {
        out_u32[dst_idx >> 1u] = pack_u16_pair_perm_07060302(enc, peer_enc);
    } else if (!pair_ok || (((lane & 1u) == 0u) && (rm + 1u == M))) {
        atomic_write_g_u16_slot_v3(out_u32, dst_idx, enc);
    }
}

template <u32 SLOT>
static __attribute__((always_inline)) void writelane_imm_pq_rdna4(u32& v_pack, u32 val) {
    u32 s = __builtin_amdgcn_readfirstlane(val);
    asm volatile("v_writelane_b32 %0, %1, %2" : "+v"(v_pack) : "s"(s), "n"(SLOT));
}

static __attribute__((always_inline)) u32 pack_pq_ep_scalars_rdna4(
    u32 lane,
    CGPtr<u32> bias_u32,
    GPtr<u32> out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 dt_pk,
    u32 fl_pk,
    u32 out_row_stride
) {
    (void)lane;
    u64 p_bi = (u64)bias_u32;
    u64 p_ou = (u64)out_u32;
    u32 v = 0u;
    asm volatile("" : "+v"(v));
    writelane_imm_pq_rdna4<0u>(v, (u32)p_bi);
    writelane_imm_pq_rdna4<1u>(v, (u32)(p_bi >> 32u));
    writelane_imm_pq_rdna4<2u>(v, (u32)p_ou);
    writelane_imm_pq_rdna4<3u>(v, (u32)(p_ou >> 32u));
    writelane_imm_pq_rdna4<4u>(v, ps_sig32);
    writelane_imm_pq_rdna4<5u>(v, ps_exp_flags);
    writelane_imm_pq_rdna4<6u>(v, dt_pk);
    writelane_imm_pq_rdna4<7u>(v, fl_pk);
    writelane_imm_pq_rdna4<8u>(v, out_row_stride);
    return v;
}

static __attribute__((always_inline)) u32 unpack_ep_lane_rdna4(u32 v_ep_pack, u32 slot) {
    u32 s = (u32)__builtin_amdgcn_readlane((i32)v_ep_pack, (i32)slot);
    asm volatile("" : "+s"(s));
    return s;
}

// Pre-loop SGPR cache of bucket 0 and bucket 1 descriptors from mc_plan_u32 when num_b_tot <= 2,
// eliminating dependent scalar global memory loads inside the blk64 tile_dir inner loop.
struct Rdna4HoistedMcBuckets2 {
    bool fast_le2;
    u32 b0_va_off;
    u32 b0_sc_off;
    u32 b0_aux_off;
    u32 b0_cfg4;
    u32 b1_va_off;
    u32 b1_sc_off;
    u32 b1_aux_off;
    u32 b1_cfg4;
};

static __attribute__((always_inline)) Rdna4HoistedMcBuckets2 hoist_mc_buckets2_sgpr_rdna4(
    CGPtr<u32> mc_plan_u32,
    u32 num_b_tot
) {
    Rdna4HoistedMcBuckets2 h = {false, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (num_b_tot <= 2u) {
        h.fast_le2 = true;
        if (num_b_tot >= 1u) {
            constexpr u32 B0 = LSI4_MC_HEADER_WORDS;
            u32 p0 = __builtin_amdgcn_readfirstlane(mc_plan_u32[B0 + LSI4_MC_BUCKET_PLANE_OFF]);
            h.b0_va_off  = p0 + __builtin_amdgcn_readfirstlane(mc_plan_u32[B0 + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF]);
            h.b0_sc_off  = p0 + __builtin_amdgcn_readfirstlane(mc_plan_u32[B0 + LSI4_MC_BUCKET_SCALE_REL_OFF]);
            h.b0_aux_off = p0 + __builtin_amdgcn_readfirstlane(mc_plan_u32[B0 + LSI4_MC_BUCKET_AUX_REL_OFF]);
            h.b0_cfg4    = __builtin_amdgcn_readfirstlane(mc_plan_u32[B0 + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
        }
        if (num_b_tot == 2u) {
            constexpr u32 B1 = LSI4_MC_HEADER_WORDS + LSI4_MC_BUCKET_WORDS;
            u32 p1 = __builtin_amdgcn_readfirstlane(mc_plan_u32[B1 + LSI4_MC_BUCKET_PLANE_OFF]);
            h.b1_va_off  = p1 + __builtin_amdgcn_readfirstlane(mc_plan_u32[B1 + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF]);
            h.b1_sc_off  = p1 + __builtin_amdgcn_readfirstlane(mc_plan_u32[B1 + LSI4_MC_BUCKET_SCALE_REL_OFF]);
            h.b1_aux_off = p1 + __builtin_amdgcn_readfirstlane(mc_plan_u32[B1 + LSI4_MC_BUCKET_AUX_REL_OFF]);
            h.b1_cfg4    = __builtin_amdgcn_readfirstlane(mc_plan_u32[B1 + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
        }
    }
    return h;
}

static __attribute__((always_inline)) void resolve_mc_bucket_ptrs_sgpr_rdna4(
    const Rdna4HoistedMcBuckets2& hb,
    CGPtr<u32> planes_u32,
    CGPtr<u32> mc_plan_u32,
    u32 bucket_idx,
    u32 t_idx,
    u32& out_cfg4,
    CGPtr<u32>& out_va_base_u32,
    CGPtr<u32>& out_sc_base_u32,
    CGPtr<u32>& out_aux_base_u32
) {
    u32 va_off = 0u, sc_off = 0u, aux_off = 0u, cfg4 = 0u;
    if (hb.fast_le2) {
        bool is_b1 = (bucket_idx != 0u);
        va_off  = is_b1 ? hb.b1_va_off  : hb.b0_va_off;
        sc_off  = is_b1 ? hb.b1_sc_off  : hb.b0_sc_off;
        aux_off = is_b1 ? hb.b1_aux_off : hb.b0_aux_off;
        cfg4    = is_b1 ? hb.b1_cfg4    : hb.b0_cfg4;
    } else {
        u32 s_bbase = __builtin_amdgcn_readfirstlane(LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS);
        u32 p_off   = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_PLANE_OFF]);
        va_off      = p_off + __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF]);
        sc_off      = p_off + __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_SCALE_REL_OFF]);
        aux_off     = p_off + __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_AUX_REL_OFF]);
        cfg4        = __builtin_amdgcn_readfirstlane(mc_plan_u32[s_bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
    }
    out_cfg4 = cfg4;
    u32 scf_0 = (cfg4 >> 8u) & 0xFFu;
    u32 va_slices = (cfg4 >> 16u) & 0xFFu;
    u32 aux_stride = ((cfg4 >> 24u) & 0xFFu) * 64u;
    u32 sc_stride = tile_scale_byte_stride(scf_0);
    out_va_base_u32  = ptr_add_g_u32_masked(planes_u32, __builtin_amdgcn_readfirstlane((va_off  + t_idx * va_slices * 256u) >> 2u));
    out_sc_base_u32  = ptr_add_g_u32_masked(planes_u32, __builtin_amdgcn_readfirstlane((sc_off  + t_idx * sc_stride) >> 2u));
    out_aux_base_u32 = ptr_add_g_u32_masked(planes_u32, __builtin_amdgcn_readfirstlane((aux_off + t_idx * aux_stride) >> 2u));
}

// Inline NAT_CSR strided scalar/wave residual accumulation (FP32 fastpath, 1-cycle IEEE ops).
static __attribute__((always_inline)) void accum_nat_csr_f32_strided_g_rdna4(
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> x_nat_raw_u32,
    u32 tok_base,
    u32 act_dt,
    u32 rm,
    u32 M,
    u32 K,
    u32 g_wave_init,
    u32 g_stride,
    f32& my_sum
) {
    if (rm >= M) return;
    CGPtr<u32> csr_ro = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO);
    CGPtr<u32> csr_ck = (csr_ro != nullptr) ? load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_COL_IDX_PTR_LO) : nullptr;
    CGPtr<u32> csr_cv = (csr_ck != nullptr) ? load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_VALS_PTR_LO) : nullptr;
    if (csr_cv == nullptr) return;
    u32 cbeg = csr_ro[rm], cend = csr_ro[rm + 1u];
    #pragma clang loop unroll(disable)
    for (u32 it = cbeg + g_wave_init; it < cend; it += g_stride) {
        u32 col = csr_ck[it];
        if (col < K) {
            f32 xv = u32_to_f32(load_float3_f32_bits_rdna4(x_nat_raw_u32, tok_base + col, act_dt));
            f32 wv = u32_to_f32(csr_cv[it]);
            my_sum = __builtin_fmaf(wv, xv, my_sum);
        }
    }
}

// Fast IEEE-754 activation scalar loader for inline Compressed Sparse Row outlier strips on RDNA 4
// (uses 1-cycle hardware v_dot2_f32_f16 with 0 True16 .l/.h ops on finite FP16 activations).
static __attribute__((always_inline)) f32 load_nat_csr_act_f32_fast_rdna4(
    CGPtr<u32> x_nat_raw_u32,
    u32 idx,
    u32 s_act_dt
) {
    if (s_act_dt == LSI4_GPU_DTYPE_F16) {
        u32 h16 = (x_nat_raw_u32[idx >> 1u] >> ((idx & 1u) << 4u)) & 0xFFFFu;
        if (__builtin_expect((h16 & 0x7FFFu) < 0x7C00u, 1)) {
            return (h16 == 0x8000u) ? -0.0f : fdot2_f32_f16_rdna4(h16, 0x00003C00u, 0.0f);
        }
        return u32_to_f32(f16_to_f32_bits_int(h16));
    }
    if (s_act_dt == LSI4_GPU_DTYPE_BF16) {
        u32 b16 = (x_nat_raw_u32[idx >> 1u] >> ((idx & 1u) << 4u)) & 0xFFFFu;
        return u32_to_f32(b16 << 16u);
    }
    return u32_to_f32(x_nat_raw_u32[idx]);
}

// Coalesced half-wave inline natural Compressed Sparse Row residual accumulation for 256-thread
// (8-Wave32) 16-row GEMV workgroups: maps each half-wave (wave_id, half) on kz_init == 0 to one
// row r_local = wave_id * 2 + half in [0, 15] so sub16 = lane & 15 reads 16 contiguous csr_ck /
// csr_cv words (64-byte cache line vs 16-row scattered gathers) and reduces across the 16 lanes
// via wave32_sum16_f32_zero_ds_rdna4 into csr_row_lds[r_local] (0 extra barriers).
static __attribute__((always_inline)) void accum_nat_csr_f32_wg256_coalesced_rdna4(
    __attribute__((address_space(3))) f32* csr_row_lds,
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> x_nat_raw_u32,
    u32 tok_base,
    u32 act_dt,
    u32 row_base,
    u32 M,
    u32 K,
    u32 wave_id,
    u32 lane
) {
    u32 sub16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 r_local = wave_id * 2u + half;
    u32 rm = row_base + r_local;
    u32 s_act_dt = __builtin_amdgcn_readfirstlane(act_dt);
    CGPtr<u32> csr_ro = uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO));
    CGPtr<u32> csr_ck = (csr_ro != nullptr)
        ? uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_COL_IDX_PTR_LO)) : nullptr;
    CGPtr<u32> csr_cv = (csr_ck != nullptr)
        ? uniform_g_ptr_u32_rdna4(load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_VALS_PTR_LO)) : nullptr;
    f32 lane_acc = 0.0f;
    if (csr_cv != nullptr && rm < M) {
        u32 cbeg = csr_ro[rm];
        u32 cend = csr_ro[rm + 1u];
        #pragma clang loop unroll(disable)
        for (u32 base = cbeg; base < cend; base += 16u) {
            u32 it = base + sub16;
            if (it < cend) {
                u32 col = csr_ck[it];
                u32 w_bits = csr_cv[it];
                if (col < K) {
                    f32 xv = load_nat_csr_act_f32_fast_rdna4(x_nat_raw_u32, tok_base + col, s_act_dt);
                    lane_acc = __builtin_fmaf(u32_to_f32(w_bits), xv, lane_acc);
                }
            }
        }
    }
    f32 row_sum = wave32_sum16_f32_zero_ds_rdna4(lane_acc);
    if (sub16 == 0u) {
        csr_row_lds[r_local] = row_sum;
    }
}

// Inline natural Compressed Sparse Row strided residual accumulation into StickyAccI64 + nf_state (strict-bitwise).
static __attribute__((always_inline)) void accum_nat_csr_sticky_i64_strided_g_rdna4(
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> x_nat_raw_u32,
    u32 tok_base,
    u32 act_dt,
    u32 rm,
    u32 M,
    u32 K,
    u32 g_wave_init,
    u32 g_stride,
    StickyAccI64& my_acc,
    u32& nf_state
) {
    if (rm >= M) return;
    CGPtr<u32> csr_ro = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO);
    CGPtr<u32> csr_ck = (csr_ro != nullptr) ? load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_COL_IDX_PTR_LO) : nullptr;
    CGPtr<u32> csr_cv = (csr_ck != nullptr) ? load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_VALS_PTR_LO) : nullptr;
    if (csr_cv == nullptr) return;
    u32 cbeg = csr_ro[rm], cend = csr_ro[rm + 1u];
    #pragma clang loop unroll(disable)
    for (u32 it = cbeg + g_wave_init; it < cend; it += g_stride) {
        u32 col = csr_ck[it];
        if (col < K) {
            u32 fbits = load_float3_f32_bits_rdna4(x_nat_raw_u32, tok_base + col, act_dt);
            u32 wbits = csr_cv[it];
            u32 fmag = fbits & 0x7FFFFFFFu, wmag = wbits & 0x7FFFFFFFu;
            if (fmag >= 0x7F800000u || wmag >= 0x7F800000u) {
                u32 r_nf = (fmag == 0u || wmag == 0u || fmag > 0x7F800000u || wmag > 0x7F800000u)
                    ? 0x7FC00000u : (0x7F800000u | ((fbits ^ wbits) & 0x80000000u));
                u32 cur_nf = (nf_state > 1u) ? nf_state : 0u;
                u32 lhs = (cur_nf != 0u) ? cur_nf
                    : ((my_acc.acc == 0LL) ? ((nf_state & 1u) << 31u)
                    : ((my_acc.acc < 0LL) ? 0xBF800000u : 0x3F800000u));
                nf_state = ieee_nonfin_add_bits_int(lhs, r_nf);
                my_acc = sticky_acc_i64_zero();
            } else if (fmag != 0u && wmag != 0u && nf_state <= 1u) {
                u32 fe = fmag >> 23u, we = wmag >> 23u;
                u32 fs24 = (fe == 0u) ? (fmag & 0x7FFFFFu) : (0x800000u | (fmag & 0x7FFFFFu));
                u32 ws24 = (we == 0u) ? (wmag & 0x7FFFFFu) : (0x800000u | (wmag & 0x7FFFFFu));
                i32 p_exp = ((fe == 0u) ? -149 : ((i32)fe - 150)) + ((we == 0u) ? -149 : ((i32)we - 150));
                u64 prod48 = (u64)fs24 * (u64)ws24;
                my_acc = merge_acc_i64_fused_rdna4(
                    my_acc,
                    StickyAccI64{(((fbits ^ wbits) >> 31u) != 0u) ? -(i64)prod48 : (i64)prod48, p_exp});
            }
        }
    }
}

// Wave-0 pre-quantized inline NAT_CSR residual accumulation in 1-cycle IEEE FP32 (`v_mul_f32` + `v_add_f32`).
static __attribute__((always_inline)) void accum_nat_csr_pq_wave0_f32_g_rdna4(
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> x_nat_raw_u32,
    u32 tok_base,
    u32 act_dtype,
    bool direct_exact_i8,
    i32 direct_exp_x8,
    u32 rm,
    u32 M,
    u32 K,
    u32& acc_f32
) {
    if (rm >= M) return;
    CGPtr<u32> csr_ro = load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_ROW_OFF_PTR_LO);
    CGPtr<u32> csr_ck = (csr_ro != nullptr) ? load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_COL_IDX_PTR_LO) : nullptr;
    CGPtr<u32> csr_cv = (csr_ck != nullptr) ? load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_NAT_CSR_VALS_PTR_LO) : nullptr;
    if (csr_cv == nullptr) return;
    u32 cbeg = csr_ro[rm], cend = csr_ro[rm + 1u];
    #pragma clang loop unroll(disable)
    for (u32 it = cbeg; it < cend; ++it) {
        u32 col = csr_ck[it];
        if (col < K) {
            u32 wb = csr_cv[it];
            u32 xb = 0u;
            if (direct_exact_i8) {
                i32 di = unpack_discrete_act_i8_g_rdna4(x_nat_raw_u32, tok_base + col, act_dtype);
                if (di != 0) {
                    xb = ((di < 0) ? 0x80000000u : 0u)
                        | rne_i64_exp2_to_f32_fast_rdna4((i64)((di < 0) ? -di : di), direct_exp_x8);
                }
            } else {
                xb = load_prequant_aux_f32_bits_rdna4(x_nat_raw_u32, tok_base + col, act_dtype);
            }
            acc_f32 = ieee_f32_add_rdna4(acc_f32, ieee_f32_mul_rdna4(wb, xb));
        }
    }
}

// HIP-Graph-safe self-resetting `grid_z` Split-K Wave-0 reduction (FP32 fastpath).
// Returns true on the final arriving workgroup (which reduces across `0..grid_z` and resets `sk_ws_u32[tile_m] = 0`).
static __attribute__((always_inline)) bool splitk_gridz_reduce_f32_row16_rdna4(
    GPtr<u32> sk_ws_u32,
    u32 tile_m,
    u32 grid_z,
    u32 kz_init,
    u32 lane,
    f32& acc
) {
    if (grid_z <= 1u) return true;
    if (lane < 16u) {
        GPtr<u32> sp = ptr_add_g_u32_masked_mut(sk_ws_u32, 256u + (tile_m * grid_z + kz_init) * 16u);
        __scoped_atomic_store_n(&sp[lane], f32_to_u32_bits(acc), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    u32 prev_cnt = (lane == 0u)
        ? __scoped_atomic_fetch_add(&sk_ws_u32[tile_m], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE)
        : 0u;
    if (__builtin_amdgcn_readfirstlane(prev_cnt) + 1u < grid_z) {
        return false;
    }
    f32 self_acc = acc;
    acc = 0.0f;
    if (lane < 16u) {
        if (grid_z == 2u) {
            u32 peer_kz = kz_init ^ 1u;
            CGPtr<u32> zp = ptr_add_g_u32_masked((CGPtr<u32>)sk_ws_u32, 256u + (tile_m * 2u + peer_kz) * 16u);
            f32 peer_acc = u32_to_f32(__scoped_atomic_load_n(&zp[lane], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
            acc = (kz_init == 0u) ? (self_acc + peer_acc) : (peer_acc + self_acc);
        } else {
            #pragma clang loop unroll(disable)
            for (u32 kz = 0u; kz < grid_z; ++kz) {
                if (kz == kz_init) {
                    acc += self_acc;
                } else {
                    CGPtr<u32> zp = ptr_add_g_u32_masked((CGPtr<u32>)sk_ws_u32, 256u + (tile_m * grid_z + kz) * 16u);
                    acc += u32_to_f32(__scoped_atomic_load_n(&zp[lane], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
                }
            }
        }
    }
    if (lane == 0u) {
        __scoped_atomic_store_n(&sk_ws_u32[tile_m], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    return true;
}

// HIP-Graph-safe self-resetting `grid_z` Split-K Wave-0 reduction (StickyAccI64 StrictBitwise).
static __attribute__((always_inline)) bool splitk_gridz_reduce_sticky_i64_row16_rdna4(
    GPtr<u32> sk_ws_u32,
    u32 tile_m,
    u32 grid_z,
    u32 kz_init,
    u32 lane,
    u32 rm,
    u32 M,
    StickyAccI64& my_acc,
    u32& nf_state
) {
    if (grid_z <= 1u) return true;
    if (lane < 16u) {
        GPtr<u32> sp = ptr_add_g_u32_masked_mut(sk_ws_u32, 256u + (tile_m * grid_z + kz_init) * 64u);
        u64 u_sig = (u64)my_acc.acc;
        __scoped_atomic_store_n(&sp[lane * 2u + 0u], (u32)u_sig, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        __scoped_atomic_store_n(&sp[lane * 2u + 1u], (u32)(u_sig >> 32u), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        __scoped_atomic_store_n(&sp[32u + lane], (u32)my_acc.exp2, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        __scoped_atomic_store_n(&sp[48u + lane], nf_state, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    u32 prev_cnt = (lane == 0u)
        ? __scoped_atomic_fetch_add(&sk_ws_u32[tile_m], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE)
        : 0u;
    if (__builtin_amdgcn_readfirstlane(prev_cnt) + 1u < grid_z) {
        return false;
    }
    my_acc = sticky_acc_i64_zero();
    nf_state = 0u;
    if (lane < 16u && rm < M) {
        #pragma clang loop unroll(disable)
        for (u32 kz = 0u; kz < grid_z; ++kz) {
            CGPtr<u32> zp = ptr_add_g_u32_masked((CGPtr<u32>)sk_ws_u32, 256u + (tile_m * grid_z + kz) * 64u);
            u32 slo = __scoped_atomic_load_n(&zp[lane * 2u + 0u], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            u32 shi = __scoped_atomic_load_n(&zp[lane * 2u + 1u], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            i64 wsig = (i64)(((u64)shi << 32u) | (u64)slo);
            i32 wexp = (i32)__scoped_atomic_load_n(&zp[32u + lane], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            u32 wnf  = __scoped_atomic_load_n(&zp[48u + lane], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            if (wnf > 1u) {
                u32 cur_nf = (nf_state > 1u) ? nf_state : 0u;
                u32 lhs = (cur_nf != 0u) ? cur_nf
                    : ((my_acc.acc == 0LL) ? ((nf_state & 1u) << 31u)
                    : ((my_acc.acc < 0LL) ? 0xBF800000u : 0x3F800000u));
                nf_state = ieee_nonfin_add_bits_int(lhs, wnf);
                my_acc = sticky_acc_i64_zero();
            } else if (nf_state <= 1u && wsig != 0LL) {
                my_acc = merge_acc_i64_fused_rdna4(my_acc, StickyAccI64{wsig, wexp});
            }
        }
    }
    if (lane == 0u) {
        __scoped_atomic_store_n(&sk_ws_u32[tile_m], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    return true;
}

// Apply integer post-scale, optional bias, and optional output accumulation to one 16-row Wave-0
// FP32 GEMV accumulator, then RNE-encode and DPP-pair-store into out_u32.
static __attribute__((always_inline)) void apply_post_scale_bias_and_store_row16_f32_rdna4(
    f32 acc,
    CGPtr<u32> bias_u32,
    GPtr<u32> out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 dt_pk,
    u32 call_flags,
    u32 tok_n,
    u32 out_row_stride,
    u32 lane,
    u32 rm,
    u32 M
) {
    bool ps_unit = false, ps_zero = false;
    u32 ps_nf = 0u;
    f32 ps_val = eval_post_scale_f32_rdna4(ps_sig32, ps_exp_flags, ps_unit, ps_zero, ps_nf);
    if (!ps_unit) {
        acc = ps_zero ? ((acc < 0.0f) ? -ps_val : ps_val) : (acc * ps_val);
    }
    u32 out_dtype  = (dt_pk >> 8u) & 0xFFu;
    u32 bi_dt      = (dt_pk >> 16u) & 0xFFu;
    u32 out_odd    = (dt_pk >> 24u) & 1u;
    u32 eff_stride = (out_row_stride >= out_odd + M) ? out_row_stride : (out_odd + M);
    u32 dst_idx    = tok_n * eff_stride + out_odd + rm;
    bool acc_mode  = (call_flags & LSI4_MC_CALL_ACCUMULATE) != 0u;
    if (bias_u32 != nullptr && bi_dt != 0u) {
        acc += u32_to_f32(load_float3_f32_bits_rdna4(bias_u32, rm, bi_dt));
    }
    if (acc_mode) {
        acc += u32_to_f32(load_float3_f32_bits_rdna4((CGPtr<u32>)out_u32, dst_idx, out_dtype));
    }
    u32 enc = encode_f32_bits_to_out_rdna4(f32_to_u32_bits(acc), out_dtype);
    store_out_row16_dpp_g_rdna4(out_u32, dst_idx, enc, out_dtype, out_odd, acc_mode, lane, rm, M);
}

// Shared multi-token (N > 1) 8-Wave32 GEMV inline CSR, balanced pairwise LDS wave reduction,
// post-scale, bias, and DPP output store across fast BF16 and FP16 dyadic GEMV kernels.
template <typename LdsT>
static __attribute__((always_inline)) void finish_fast_gemv_row16_out_rdna4(
    LdsT& lds,
    f32 my_sum,
    bool multi4,
    bool has_csr_wg,
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> x_nat_raw_u32,
    u32 tok_base,
    u32 act_dt,
    u32 tile_m,
    u32 rm,
    u32 M,
    u32 s_K,
    u32 wave_id,
    u32 lane,
    u32 r_sub_tile,
    u32 kw_id,
    u32 n_kw,
    CGPtr<u32> bias_u32,
    GPtr<u32> out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 s_dt_pk,
    u32 s_cf,
    u32 tok_n,
    u32 out_row_stride
) {
    if (has_csr_wg) {
        if (!multi4) {
            accum_nat_csr_f32_wg256_coalesced_rdna4(
                lds.csr_row, mc_plan_u32, x_nat_raw_u32, tok_base, act_dt,
                tile_m * 16u, M, s_K, wave_id, lane);
        } else if (lane < 16u) {
            accum_nat_csr_f32_strided_g_rdna4(
                mc_plan_u32, x_nat_raw_u32, tok_base, act_dt, rm, M, s_K, kw_id, n_kw, my_sum);
        }
    }

    if (lane < 16u) {
        lds.red_f32[wave_id][lane] = my_sum;
    }
    _strict_barrier();
    if (kw_id != 0u) return;

    if (lane < 16u && rm < M) {
        f32 acc = 0.0f;
        u32 w_base = r_sub_tile * n_kw;
        if (multi4) {
            acc = lds.red_f32[w_base][lane] + lds.red_f32[w_base + 1u][lane];
        } else {
            acc = ((lds.red_f32[0u][lane] + lds.red_f32[1u][lane]) + (lds.red_f32[2u][lane] + lds.red_f32[3u][lane]))
                + ((lds.red_f32[4u][lane] + lds.red_f32[5u][lane]) + (lds.red_f32[6u][lane] + lds.red_f32[7u][lane]));
            if (has_csr_wg) {
                acc += lds.csr_row[lane];
            }
        }
        apply_post_scale_bias_and_store_row16_f32_rdna4(
            acc, bias_u32, out_u32, ps_sig32, ps_exp_flags,
            s_dt_pk, s_cf, tok_n, out_row_stride, lane, rm, M);
    }
}

// Shared fast-inference 1-WMMA float8 GEMM / prefill epilogue (Split-K partial emission, inline
// natural CSR, per-row companion scale, integer post-scale, bias, and packed RNE output store)
// across gemm_bf16_fast_mc.hpp and gemm_fp16_fast_mc.hpp (zero v_movrel via shift-register peel).
static __attribute__((always_inline)) void finish_fast_float_wmma_epilogue_rdna4(
    float8 c_acc,
    u32 v_ep_pack,
    CGPtr<u32> mc_plan_u32,
    CGPtr<u32> x_nat_raw_u32,
    u32 tile_m,
    u32 half,
    u32 tok_n,
    bool tok_valid,
    u32 M,
    u32 N,
    u32 K,
    bool pre_csr_handled
) {
    if (tile_m * 16u >= M) {
        return;
    }

    CGPtr<u32> ep_bi = ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_ep_pack, 0u), unpack_ep_lane_rdna4(v_ep_pack, 1u));
    GPtr<u32> ep_ou  = mut_ptr_from_g_u32_pair_rdna4(unpack_ep_lane_rdna4(v_ep_pack, 2u), unpack_ep_lane_rdna4(v_ep_pack, 3u));
    u32 ep_ps_sig = unpack_ep_lane_rdna4(v_ep_pack, 4u);
    u32 ep_ps_ef  = unpack_ep_lane_rdna4(v_ep_pack, 5u);
    u32 ep_dt     = unpack_ep_lane_rdna4(v_ep_pack, 6u);
    u32 ep_cf     = unpack_ep_lane_rdna4(v_ep_pack, 7u);
    u32 ep_rstr   = unpack_ep_lane_rdna4(v_ep_pack, 8u);

    if (!tok_valid) {
        return;
    }

    u32 ep_act_dt  = ep_dt & 0xFFu;
    u32 raw_out_dt = (ep_dt >> 8u) & 0xFFu;
    u32 bias_dtype = (ep_dt >> 16u) & 0xFFu;
    u32 out_odd    = (ep_dt >> 24u) & 1u;
    u32 ep_kz      = __builtin_amdgcn_workgroup_id_z();

    bool is_splitk = ((ep_cf >> LSI4_MC_CALL_SPLITK_SHIFT) > 1u)
                  || ((ep_cf & LSI4_MC_CALL_WRITE_SPLITK_PART) != 0u);
    bool part_u128 = (ep_cf & LSI4_MC_CALL_SPLITK_U128) != 0u;
    bool acc_mode  = (ep_cf & LSI4_MC_CALL_ACCUMULATE) != 0u;
    bool write_rowmajor_typed = (ep_cf & LSI4_MC_CALL_WRITE_ROWMAJOR_TYPED) != 0u;
    u32 out_dtype = write_rowmajor_typed ? raw_out_dt : LSI4_GPU_DTYPE_F32;

    u32 st_flags = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    bool run_nat_csr = ((ep_cf & LSI4_MC_CALL_INLINE_CSR) != 0u)
                    && ((st_flags & LSI4_MC_STATIC_HAS_NAT_CSR) != 0u)
                    && !pre_csr_handled;
    u32 comp_cfg0 = __builtin_amdgcn_readfirstlane(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
    bool per_row_comp = ((st_flags & LSI4_MC_STATIC_HAS_COMPANION) != 0u)
                     && (((comp_cfg0 >> 16u) & 0xFFu) == LSI4_GPU_COMP_SCALE_PER_ROW)
                     && (((comp_cfg0 >> 8u) & 0xFFu) == 0u);
    CGPtr<u32> row_sc_u32 = per_row_comp ? load_desc_ptr_g_u32_v3(mc_plan_u32, LSI4_MC_WORD_SCALE_PTR_LO) : nullptr;
    u32 row_sc_dt = comp_cfg0 & 0xFFu;

    bool ps_unit = false, ps_zero = false;
    u32 ps_nf = 0u;
    f32 ps_val = eval_post_scale_f32_rdna4(ep_ps_sig, ep_ps_ef, ps_unit, ps_zero, ps_nf);

    u32 eff_stride = (ep_rstr >= out_odd + M) ? ep_rstr : (out_odd + M);
    u32 row_base = tile_m * 16u + half * 8u;
    u32 out_row_base = tok_n * eff_stride + out_odd + row_base;
    u32 tok_base = tok_n * K;
    u32 prev_lo16 = 0u;

    f32 d0 = c_acc[0], d1 = c_acc[1], d2 = c_acc[2], d3 = c_acc[3];
    f32 d4 = c_acc[4], d5 = c_acc[5], d6 = c_acc[6], d7 = c_acc[7];

    #pragma clang loop unroll(disable)
    for (u32 r = 0u; r < 8u; ++r) {
        f32 dr = d0;
        d0 = d1; d1 = d2; d2 = d3; d3 = d4; d4 = d5; d5 = d6; d6 = d7;
        u32 rm = row_base + r;
        if (rm >= M) continue;

        if (is_splitk) {
            u32 part_idx = (ep_kz * N + tok_n) * M + rm;
            u32 w_off = part_idx * (part_u128 ? 8u : 4u);
            u32 db = f32_to_u32_bits(dr);
            u32 nf = ((db & 0x7FFFFFFFu) >= 0x7F800000u) ? db : 0u;
            StickyAccI64 v = (nf != 0u) ? sticky_acc_i64_zero() : unpack_ieee_f32_bits_to_sticky_i64(db);
            u64 u_acc = (u64)v.acc;
            *(GPtr<u32x4>)ptr_add_g_u32_masked_mut(ep_ou, w_off) =
                (u32x4){(u32)u_acc, (u32)(u_acc >> 32u), (u32)v.exp2, nf};
            continue;
        }

        if (run_nat_csr) {
            accum_nat_csr_f32_strided_g_rdna4(mc_plan_u32, x_nat_raw_u32, tok_base, ep_act_dt, rm, M, K, 0u, 1u, dr);
        }
        if (row_sc_u32 != nullptr) {
            dr *= u32_to_f32(load_prequant_aux_f32_bits_rdna4(row_sc_u32, rm, row_sc_dt));
        }
        if (ps_nf != 0u) {
            dr = u32_to_f32(ieee_nonfin_mul_bits_int(f32_to_u32_bits(dr), ps_nf));
        } else if (!ps_unit) {
            u32 dr_neg = f32_to_u32_bits(dr) & 0x80000000u;
            dr = ps_zero ? u32_to_f32(dr_neg ^ f32_to_u32_bits(ps_val)) : (dr * ps_val);
        }
        u32 dst_idx = out_row_base + r;
        if (write_rowmajor_typed && ep_bi != nullptr && bias_dtype != 0u) {
            dr += u32_to_f32(load_float3_f32_bits_rdna4(ep_bi, rm, bias_dtype));
        }
        if (acc_mode) {
            dr += u32_to_f32(load_float3_f32_bits_rdna4((CGPtr<u32>)ep_ou, dst_idx, out_dtype));
        }
        u32 enc = encode_f32_bits_to_out_rdna4(f32_to_u32_bits(dr), out_dtype);
        if (out_dtype == LSI4_GPU_DTYPE_F32) {
            ep_ou[dst_idx] = enc;
        } else if (!acc_mode && ((out_row_base & 1u) == 0u) && ((rm | 1u) < M)) {
            if ((r & 1u) == 0u) prev_lo16 = enc;
            else ep_ou[(dst_idx - 1u) >> 1u] = pack_u16_pair_perm_07060302(prev_lo16, enc);
        } else {
            atomic_write_g_u16_slot_v3(ep_ou, dst_idx, enc);
        }
    }
}
