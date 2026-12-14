// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_CDNA_ACTIVATION_INTEGER_SLICER_HPP
#define LSI4_GPU_AMD_CDNA_ACTIVATION_INTEGER_SLICER_HPP

// gpu_amd/cdna/activation_integer_slicer.hpp — Stage 1 (Instinct CDNA 3/4 Wave64): Pure-Integer
// Online Orthogonal Activation Transform (H_64 / K_16) & Dtype-Matched Barrel-Shift Slicer.
//
// What this module computes:
//   Executes the first per-token runtime stage on AMD Instinct CDNA 3 (gfx942) and CDNA 4
//   (gfx950) in native 64-lane wavefront mode using 100% pure integer arithmetic (zero
//   floating-point instructions, zero v_rcp_f32, zero v_ldexp_f32, zero __builtin_rint, and zero
//   16-bit sub-register True16 instructions):
//     1. Unpacks BF16, FP16, FP32, FP8 (E4M3, E5M2), UE4M3, INT8, UINT8, NVFP4, INT4, and UINT4
//        activations via 32-bit integer bitfield extraction, sanitizing NaN/+-Inf inputs and
//        canonicalizing -0.0 -> +0.0.
//     2. Applies optional pure-integer 32-bit i32 64-point Walsh-Hadamard (H_64, exp_x -= 3) or
//        16-point Kronecker (C_4 x C_4, exp_x -= 2) Wave64 butterflies across descending 24-bit
//        peeling windows merged into StickyAccI64.
//     3. Reduces u32 e_max strictly inside 16-lane quarter-wavefronts (offsets 8, 4, 2, 1) before
//        combining across offsets 32 and 16, then slices activations via a single integer
//        barrel-shift + ties-to-even round-to-nearest-even step sized strictly to Policy A:
//          - W8A8 (INT8 / NVFP4 / explicit tier 0): 1-limb signed INT8 (b2; b1=0, b0=0)
//          - BF16 / NVFP4+BF16 / GPTQ+BF16(qz==0) (tier 1): 2-limb BFP16 (b2, b1; b0=0)
//          - FP16 / FP32 / out==FP32 / StrictBitwise / qz!=0 (tier 2): 3-limb BFP24 (b2, b1, b0)
//     4. Stores exact signed i32 16-element integer activation sums sum_x16[0..3] at [52..55],
//        per-16-element sub-block scales g_sx24[0..3] at [56..59] and g_sx16[0..3] at [60..63],
//        and exact signed i16 block exponent exp_x in bits [31:16] of [51].
//
// Why its math is exact:
//   Summing the exact sliced integer activations q_x in i32 guarantees the exact ring identity
//   dot(w - izp, q_x) == dot(w, q_x) - izp * sum_x16 in Z with zero floating-point rounding, while
//   26-bit sticky significand alignment guarantees single-step ties-to-even exactness and all-ones
//   mantissa overflow protection across normal and subnormal values alike.
//
// Used by:
//   - Included first by gpu_amd/lsi4_cdna_instinct.cpp
//   - Entrypoints lsi4_cdna_h64_quant_act_tiles and lsi4_cdna_h64_act_transform_f32 launched by
//     engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/linear_executor.rs
//
// Calls:
//   - Primitives in gpu_amd/include/{common_types, sticky_int128_accumulator,
//     integer_float_bijections, walsh_hadamard_integer}.hpp.

#include "../include/common_types.hpp"
#include "../include/sticky_int128_accumulator.hpp"
#include "../include/integer_float_bijections.hpp"
#include "../include/walsh_hadamard_integer.hpp"

#ifndef LSI4_CDNA_ACT_GROUP_SCALE_X24_OFF
#define LSI4_CDNA_ACT_GROUP_SCALE_X24_OFF 56u
#define LSI4_CDNA_ACT_GROUP_SCALE_X16_OFF 60u
#endif

// Order intra-wavefront 64-lane Local Data Share stores before subsequent reads within the same
// Instinct CDNA 3/4 Wave64 wavefront without stalling sibling wavefronts in a cooperative workgroup.
static __attribute__((always_inline)) void _wave64_lds_fence() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

// Normalized 26-bit sticky integer input to the Wave64 barrel-shift slicer:
// value = (-1)^sign * sig26 * 2^(exp_top - 25) when sig26 != 0 (sig26 in [2^25, 2^26 - 1]).
struct CdnaSliceLaneInt {
    u32 sign;
    u32 sig26;
    i32 exp_top;
    u32 nonfin;
    i32 direct_i8;
};

static __attribute__((always_inline)) CdnaSliceLaneInt cdna_slice_lane_from_dyadic(
    ActDyadicElem el,
    i32 direct_i8_val
) {
    return CdnaSliceLaneInt{
        el.sign,
        el.sig24 << 2u,
        el.exp_top,
        el.nonfin,
        direct_i8_val
    };
}

static __attribute__((always_inline)) CdnaSliceLaneInt cdna_slice_lane_from_sticky_i64(
    StickyAccI64 sa,
    u32 nf
) {
    if (nf != 0u) {
        return CdnaSliceLaneInt{0u, 0u, 0, 1u, 0};
    }
    if (sa.acc == 0LL) {
        return CdnaSliceLaneInt{0u, 0u, 0, 0u, 0};
    }
    u32 sgn = (sa.acc < 0LL) ? 1u : 0u;
    u64 mag = u64_abs_i64(sa.acc);
    u32 msb = 63u - clz64_u64(mag);
    i32 etop = sa.exp2 + (i32)msb;
    u32 s26 = (msb <= 25u)
        ? (u32)(mag << (25u - msb))
        : (u32)sticky_shr_u64(mag, msb - 25u);
    return CdnaSliceLaneInt{sgn, s26, etop, 0u, 0};
}

// Exact Wave64 pure-integer orthogonal transform (H_64 with exp_x -= 3, or K_16 with exp_x -= 2)
// over an arbitrary-range ActDyadicElem (1 element per lane across 64 lanes) via descending 24-bit
// i32 butterfly windows merged into StickyAccI64 (zero overflow, zero top-window cancellation loss).
static __attribute__((always_inline)) void wave64_transform_dyadic_lane_int(
    ActDyadicElem e,
    u32 lane,
    u32 tk,
    bool inverse,
    StickyAccI64& out_sa,
    u32& out_nonfin
) {
    bool is_k16 = (tk == LSI4_GPU_TRANSFORM_KRONECKER16_C4X4);
    u64 nf_mask = __builtin_amdgcn_ballot_w64(e.nonfin != 0u);
    if (is_k16) {
        u64 qmask = 0xFFFFULL << (lane & 48u);
        out_nonfin = ((nf_mask & qmask) != 0ULL) ? 1u : 0u;
    } else {
        out_nonfin = (nf_mask != 0ULL) ? 1u : 0u;
    }

    u32 rem = e.sig24;
    i32 et = e.exp_top;
    u32 sgn = e.sign;
    out_sa = sticky_acc_i64_zero();
    i32 exp_shift = is_k16 ? -2 : -3;

    while (__builtin_amdgcn_ballot_w64(rem != 0u) != 0ULL) {
        i32 em = (rem != 0u) ? et : -32768;
        #pragma unroll
        for (u32 o = 32u; o >= 1u; o >>= 1u) {
            i32 p = __builtin_amdgcn_ds_bpermute((i32)((lane ^ o) << 2u), em);
            if (p > em) em = p;
        }

        i32 z = 0;
        if (rem != 0u && (em - et) <= 23) {
            u32 d = (u32)(em - et);
            u32 take = rem >> d;
            u32 lo = (d == 0u) ? 0u : (rem & ((1u << d) - 1u));
            if (lo == 0u) {
                rem = 0u;
            } else {
                u32 lz = (u32)__builtin_clz(lo) - 8u;
                rem = lo << lz;
                et -= (i32)lz;
            }
            z = (sgn != 0u) ? -(i32)take : (i32)take;
        }

        z = is_k16
            ? wave64_k16_c4x4_lane_i32(z, lane, inverse)
            : wave64_h64_lane_i32_compact_loop(z, lane);

        i32 win_exp = (em - 23) + exp_shift;
        out_sa = sticky_acc_i64_merge(out_sa, sticky_acc_i64_from_i64((i64)z, win_exp));
    }
}

// Select runtime integer activation slice tier strictly from act_dtype and optional override bits
// [14:13] of transform_kind (1 -> W8A8 1-limb i8, 2 -> BFP16 2-limb, 3 -> BFP24 3-limb).
static __attribute__((always_inline)) u32 select_cdna_act_prec_tier(
    u32 act_dtype,
    u32 transform_kind,
    bool is_rotated,
    bool scale_is_unit,
    bool& out_direct_exact_i8
) {
    u32 ov = (transform_kind >> 13u) & 3u;
    bool natural_discrete_i8 = !is_rotated && scale_is_unit && (
        act_dtype == LSI4_GPU_DTYPE_I8 ||
        act_dtype == LSI4_GPU_DTYPE_NVFP4 ||
        act_dtype == LSI4_GPU_DTYPE_I4_PACKED ||
        act_dtype == LSI4_GPU_DTYPE_U4_PACKED
    );
    if (ov == 1u) {
        out_direct_exact_i8 = natural_discrete_i8;
        return LSI4_GPU_PREC_W8A8_I32_I64;
    }
    if (ov == 2u) {
        out_direct_exact_i8 = false;
        return LSI4_GPU_PREC_BFP16_STICKY_I64;
    }
    if (natural_discrete_i8) {
        out_direct_exact_i8 = true;
        return LSI4_GPU_PREC_W8A8_I32_I64;
    }
    if (ov == 3u || act_dtype == LSI4_GPU_DTYPE_F32 || act_dtype == LSI4_GPU_DTYPE_F16) {
        out_direct_exact_i8 = false;
        return LSI4_GPU_PREC_BFP24_STICKY_I128;
    }
    out_direct_exact_i8 = false;
    return LSI4_GPU_PREC_BFP16_STICKY_I64;
}

// Compute biased u32 e_max reduction key (> 0 iff non-zero finite) including all-ones mantissa
// rounding-overflow bump at target magnitude bit-width m_bits (6 for INT8, 14 for BFP16, 22 for BFP24).
static __attribute__((always_inline)) u32 compute_cdna_emax_key_for_lane_int(
    CdnaSliceLaneInt in_lane,
    u32 m_bits
) {
    if (in_lane.sig26 == 0u) {
        return 0u;
    }
    u32 s0 = 25u - m_bits;
    u32 qf = in_lane.sig26 >> s0;
    u32 rem = in_lane.sig26 & ((1u << s0) - 1u);
    u32 half = 1u << (s0 - 1u);
    u32 q0 = qf + ((rem > half || (rem == half && ((qf & 1u) != 0u))) ? 1u : 0u);
    i32 bump = (q0 >= (2u << m_bits)) ? 1 : 0;
    return (u32)((in_lane.exp_top + bump) + 16384);
}

static __attribute__((always_inline)) i32 cdna_exp_x_from_emax_key_int(
    u32 emax_key,
    u32 m_bits,
    i32 e_quantum_min
) {
    if (emax_key == 0u) {
        return 0;
    }
    i32 ex = ((i32)emax_key - 16384) - (i32)m_bits;
    return (ex < e_quantum_min) ? e_quantum_min : ex;
}

// Pack one 64-element Wave64 activation block (1 element per lane 0..63) into a 64-word (256-byte)
// Instinct CDNA Matrix-Core activation tile record rec[0..63] using 100% pure integer arithmetic.
static __attribute__((always_inline)) void pack_act_tile_record_cdna_int(
    u32* rec,
    CdnaSliceLaneInt in_lane,
    u32 lane,
    u32 k16_anchor,
    u32 prec_tier,
    bool direct_exact_i8,
    i32 direct_exp_x8,
    i32 e_quantum_min,
    bool single_tok,
    __attribute__((address_space(3))) i32* s_q24
) {
    u32 m_bits = (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128) ? 22u
               : ((prec_tier == LSI4_GPU_PREC_W8A8_I32_I64) ? 6u : 14u);
    i32 max_mag = (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128) ? 8388607
                : ((prec_tier == LSI4_GPU_PREC_W8A8_I32_I64) ? 127 : 32767);
    u32 align_sh = (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128) ? 0u
                 : ((prec_tier == LSI4_GPU_PREC_W8A8_I32_I64) ? 16u : 8u);
    i32 sx16_exp_off = (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128) ? 8
                     : ((prec_tier == LSI4_GPU_PREC_W8A8_I32_I64) ? -8 : 0);
    i32 sx24_exp_off = sx16_exp_off - 8;

    u32 any_nonfin = (__builtin_amdgcn_ballot_w64(in_lane.nonfin != 0u) != 0ULL) ? 1u : 0u;

    u32 mx16 = direct_exact_i8
        ? ((in_lane.direct_i8 != 0) ? 16384u : 0u)
        : compute_cdna_emax_key_for_lane_int(in_lane, m_bits);
    #pragma unroll
    for (u32 o = 8u; o >= 1u; o >>= 1u) {
        u32 pmx = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ o) << 2u), (i32)mx16);
        if (pmx > mx16) mx16 = pmx;
    }

    u32 mx64 = mx16;
    #pragma unroll
    for (u32 o = 32u; o >= 16u; o >>= 1u) {
        u32 pmx = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ o) << 2u), (i32)mx64);
        if (pmx > mx64) mx64 = pmx;
    }

    if (mx64 == 0u) {
        if (!single_tok || any_nonfin != 0u) {
            if (lane < 48u) {
                rec[lane] = 0u;
            }
        }
        if (lane < 16u) {
            u32 meta_w = 0u;
            if (any_nonfin != 0u) {
                if (lane == 0u) meta_w = 0x3F800000u;
                else if (lane == 1u) meta_w = 0x43800000u;
                else if (lane == 2u) meta_w = 0x7F800000u;
                else if (lane == 3u) meta_w = pack_u16_lo_i16_hi((1u << 2u) | (prec_tier << 4u), 0);
                else if (lane >= 8u) meta_w = (lane < 12u) ? 0x3F800000u : 0x43800000u;
            }
            rec[LSI4_CDNA_ACT_SCALE_X24_WORD + lane] = meta_w;
        }
        return;
    }

    u32 key_use = (k16_anchor != 0u) ? mx16 : mx64;
    i32 ex_g = 0;
    u32 sx24_g_b = 0u;
    u32 sx16_g_b = 0u;
    i32 q_lane = 0;
    if (key_use != 0u) {
        if (direct_exact_i8) {
            ex_g = direct_exp_x8;
            sx24_g_b = pow2_exp_to_ieee_f32_bits_int(direct_exp_x8 + sx24_exp_off);
            sx16_g_b = pow2_exp_to_ieee_f32_bits_int(direct_exp_x8 + sx16_exp_off);
            q_lane = in_lane.direct_i8;
        } else {
            ex_g = cdna_exp_x_from_emax_key_int(key_use, m_bits, e_quantum_min);
            sx24_g_b = pow2_exp_to_ieee_f32_bits_int(ex_g + sx24_exp_off);
            sx16_g_b = pow2_exp_to_ieee_f32_bits_int(ex_g + sx16_exp_off);
            q_lane = barrel_slice_sig26_rne_int(in_lane.sign, in_lane.sig26, in_lane.exp_top, ex_g);
            if (q_lane > max_mag) q_lane = max_mag;
            if (q_lane < -max_mag) q_lane = -max_mag;
        }
    }

    s_q24[lane] = shl_i32_safe(q_lane, align_sh);
    _wave64_lds_fence();

    u32 b1_w = 0u;
    u32 b0_w = 0u;
    if (lane < 16u) {
        u32 base = lane * 4u;
        u32 u0 = (u32)s_q24[base + 0u];
        u32 u1 = (u32)s_q24[base + 1u];
        u32 u2 = (u32)s_q24[base + 2u];
        u32 u3 = (u32)s_q24[base + 3u];
        u32 b2_w = ((u0 >> 16u) & 0xFFu)
                 | (((u1 >> 16u) & 0xFFu) << 8u)
                 | (((u2 >> 16u) & 0xFFu) << 16u)
                 | (((u3 >> 16u) & 0xFFu) << 24u);
        if (prec_tier != LSI4_GPU_PREC_W8A8_I32_I64) {
            b1_w = ((u0 >> 8u) & 0xFFu)
                 | (((u1 >> 8u) & 0xFFu) << 8u)
                 | (((u2 >> 8u) & 0xFFu) << 16u)
                 | (((u3 >> 8u) & 0xFFu) << 24u);
        }
        if (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128) {
            b0_w = (u0 & 0xFFu)
                 | ((u1 & 0xFFu) << 8u)
                 | ((u2 & 0xFFu) << 16u)
                 | ((u3 & 0xFFu) << 24u);
        }
        rec[LSI4_CDNA_ACT_IU8_B2_OFF + lane] = b2_w;
        rec[LSI4_CDNA_ACT_IU8_B1_OFF + lane] = b1_w;
    }

    u32 is_single_i8 = (prec_tier == LSI4_GPU_PREC_W8A8_I32_I64) ? 1u : 0u;
    u32 b1_mask16 = (u32)(__builtin_amdgcn_ballot_w64(lane < 16u && b1_w != 0u) & 0xFFFFULL);
    u32 b0_mask16 = (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128)
        ? (u32)(__builtin_amdgcn_ballot_w64(lane < 16u && b0_w != 0u) & 0xFFFFULL)
        : 0u;
    if ((b1_mask16 | b0_mask16) == 0u) {
        is_single_i8 = 1u;
    }
    if (lane < 16u && (!single_tok || b0_mask16 != 0u)) {
        rec[LSI4_CDNA_ACT_IU8_B0_OFF + lane] = b0_w;
    }
    u32 b0_g_flags = (((b0_mask16 & 0x000Fu) != 0u) ? (1u << 8u) : 0u)
                   | (((b0_mask16 & 0x00F0u) != 0u) ? (1u << 9u) : 0u)
                   | (((b0_mask16 & 0x0F00u) != 0u) ? (1u << 10u) : 0u)
                   | (((b0_mask16 & 0xF000u) != 0u) ? (1u << 11u) : 0u);
    u32 any_b0 = (b0_mask16 != 0u) ? 1u : 0u;

    // Exact associative i32 sub-block sums sum_x16[0..3] reduced strictly within each 16-lane group.
    i32 s16 = q_lane;
    #pragma unroll
    for (u32 o = 8u; o >= 1u; o >>= 1u) {
        s16 += __builtin_amdgcn_ds_bpermute((i32)((lane ^ o) << 2u), s16);
    }

    i32 exp_x_blk = ex_g;
    u32 sx24_blk_b = sx24_g_b;
    u32 sx16_blk_b = sx16_g_b;
    if (k16_anchor != 0u) {
        exp_x_blk = direct_exact_i8
            ? direct_exp_x8
            : cdna_exp_x_from_emax_key_int(mx64, m_bits, e_quantum_min);
        sx24_blk_b = pow2_exp_to_ieee_f32_bits_int(exp_x_blk + sx24_exp_off);
        sx16_blk_b = pow2_exp_to_ieee_f32_bits_int(exp_x_blk + sx16_exp_off);
    }

    u32 flags_lo16 = any_b0
                   | (any_nonfin << 2u)
                   | (is_single_i8 << 3u)
                   | (prec_tier << 4u)
                   | b0_g_flags;
    u32 flags_word = pack_u16_lo_i16_hi(flags_lo16, exp_x_blk);

    i32 mx_exp_biased = ((i32)mx64 - 16384) + 150;
    u32 mx_word = (any_nonfin != 0u) ? 0x7F800000u
                : ((mx_exp_biased <= 1) ? 1u : ((mx_exp_biased >= 0x7F7FFFFF) ? 0x7F7FFFFFu : (u32)mx_exp_biased));

    if ((lane & 15u) == 0u) {
        u32 grp = lane >> 4u;
        rec[LSI4_CDNA_ACT_SUM16_OFF + grp] = (u32)s16;
        rec[LSI4_CDNA_ACT_GROUP_SCALE_X24_OFF + grp] = sx24_g_b;
        rec[LSI4_CDNA_ACT_GROUP_SCALE_X16_OFF + grp] = sx16_g_b;
    }
    if (lane == 0u) {
        rec[LSI4_CDNA_ACT_SCALE_X24_WORD] = sx24_blk_b;
        rec[LSI4_CDNA_ACT_SCALE_X16_WORD] = sx16_blk_b;
        rec[LSI4_CDNA_ACT_MAX_ABS_BITS_WORD] = mx_word;
        rec[LSI4_CDNA_ACT_FLAGS_WORD] = flags_word;
    }
}

static __attribute__((always_inline)) i32 unpack_cdna_discrete_act_i8_val(
    const u32* x_u32,
    u32 idx,
    u32 act_dtype
) {
    if (act_dtype == LSI4_GPU_DTYPE_I8 || act_dtype == LSI4_GPU_DTYPE_U8) {
        u32 b = (x_u32[idx >> 2u] >> ((idx & 3u) << 3u)) & 0xFFu;
        return (act_dtype == LSI4_GPU_DTYPE_I8) ? sign_extend_i8(b) : (i32)b;
    }
    u32 nib = (x_u32[idx >> 3u] >> ((idx & 7u) << 2u)) & 0xFu;
    if (act_dtype == LSI4_GPU_DTYPE_NVFP4) return decode_e2m1_twice_i32(nib);
    if (act_dtype == LSI4_GPU_DTYPE_I4_PACKED) return sign_extend_i4(nib);
    return (i32)nib;
}

// Single-launch dual-output Wave64 pure-integer online orthogonal rotation + dtype-matched
// (INT8 / BFP16 / BFP24) integer activation tile slicer on Instinct CDNA 3/4.
// Grid: (ceil(K / 64), N_tokens, 1), Block: (64, 1, 1).
// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_h64_quant_act_tiles.
// Calls: unpack_act_elem_dyadic_int, scale_act_dyadic_elem_int, pack_act_tile_record_cdna_int,
//   wave64_transform_dyadic_lane_int, sign_flip_bit, rne_sticky_i64_to_f32_bits.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_h64_quant_act_tiles(
    const u32* __restrict__ x_in_u32,
    const u32* __restrict__ perm_k_u32,
    const u32* __restrict__ sign_mask_u32,
    u64 sign_seed_u64,
    u32* __restrict__ out_act_nat_tiles_u32,
    u32* __restrict__ out_act_h64_tiles_u32,
    f32* __restrict__ out_x_f32,
    f32 input_scale_inv,
    u32 N_tokens,
    u32 K,
    u32 act_dtype,
    u32 transform_kind
) {
    __lds i32 s_q24[68];

    x_in_u32 = pin_ptr_to_vgpr(x_in_u32);
    perm_k_u32 = pin_ptr_to_vgpr(perm_k_u32);
    sign_mask_u32 = pin_ptr_to_vgpr(sign_mask_u32);
    out_act_nat_tiles_u32 = (u32*)pin_ptr_to_vgpr(out_act_nat_tiles_u32);
    out_act_h64_tiles_u32 = (u32*)pin_ptr_to_vgpr(out_act_h64_tiles_u32);
    out_x_f32 = (f32*)pin_ptr_to_vgpr(out_x_f32);
    u32 s_lo = opaque_u32_v((u32)sign_seed_u64);
    u32 s_hi = opaque_u32_v((u32)(sign_seed_u64 >> 32u));
    sign_seed_u64 = ((u64)s_hi << 32u) | (u64)s_lo;

    u32 blk64 = __builtin_amdgcn_workgroup_id_x();
    u32 tok = __builtin_amdgcn_workgroup_id_y();
    u32 lane = __builtin_amdgcn_workitem_id_x();
    u32 num_b64 = (K + 63u) >> 6u;
    if (tok >= N_tokens || blk64 >= num_b64) {
        return;
    }

    u32 rec_off = (tok * num_b64 + blk64) * CDNA_ACT_TILE_U32_STRIDE;
    u32 kg = blk64 * 64u + lane;
    u32 src_k = (perm_k_u32 != nullptr && kg < K) ? perm_k_u32[kg] : kg;
    bool valid = (kg < K && src_k < K);

    u32 scale_bits = f32_to_u32_bits(input_scale_inv);
    bool scale_is_unit = (scale_bits == 0x3F800000u);

    ActDyadicElem el = valid
        ? scale_act_dyadic_elem_int(unpack_act_elem_dyadic_int(x_in_u32, tok * K + src_k, act_dtype), scale_bits)
        : act_dyadic_zero();

    u32 k16_anchor = (transform_kind >> 8u) & 1u;
    bool single_tok = (N_tokens == 1u);
    u32 tk = transform_kind & LSI4_GPU_TRANSFORM_KIND_MASK;
    i32 base_qmin = scale_is_unit ? min_subnormal_quantum_exp_for_dtype(act_dtype) : -149;

    bool need_rot_eval = (out_act_h64_tiles_u32 != nullptr || out_x_f32 != nullptr);
    bool is_rot = (tk != LSI4_GPU_TRANSFORM_NONE);
    i32 direct_exp8 = (act_dtype == LSI4_GPU_DTYPE_NVFP4) ? -1 : 0;

    bool nat_direct_i8 = false;
    u32 nat_tier = select_cdna_act_prec_tier(act_dtype, transform_kind, false, scale_is_unit, nat_direct_i8);
    i32 di_base = (nat_direct_i8 && valid) ? unpack_cdna_discrete_act_i8_val(x_in_u32, tok * K + src_k, act_dtype) : 0;

    CdnaSliceLaneInt rot_in = cdna_slice_lane_from_dyadic(el, di_base);
    i32 rot_qmin = base_qmin;

    if (need_rot_eval) {
        u32 out_f32_bits = 0u;
        if (is_rot) {
            ActDyadicElem r_el = el;
            if (kg < K && r_el.sig24 != 0u && sign_flip_bit(sign_mask_u32, sign_seed_u64, kg) != 0u) {
                r_el.sign ^= 1u;
            }
            StickyAccI64 sa;
            u32 nf = 0u;
            wave64_transform_dyadic_lane_int(r_el, lane, tk, false, sa, nf);
            rot_in = cdna_slice_lane_from_sticky_i64(sa, nf);
            rot_qmin = base_qmin - ((tk == LSI4_GPU_TRANSFORM_KRONECKER16_C4X4) ? 2 : 3);
            if (rot_qmin < -149) rot_qmin = -149;
            if (out_x_f32 != nullptr) {
                out_f32_bits = (nf != 0u) ? 0x7FC00000u : rne_sticky_i64_to_f32_bits(sa);
            }
        } else if (out_x_f32 != nullptr) {
            out_f32_bits = (el.nonfin != 0u) ? 0x7FC00000u
                : rne_u64_exp2_to_ieee_bits(el.sign << 31u, (u64)el.sig24, el.exp_top - 23, 8u, 23u, 127, 254);
        }
        if (out_x_f32 != nullptr) {
            ((u32*)out_x_f32)[tok * (num_b64 * 64u) + kg] = out_f32_bits;
        }
    }

    bool h64_direct_i8 = false;
    u32 h64_tier = select_cdna_act_prec_tier(act_dtype, transform_kind, is_rot, scale_is_unit, h64_direct_i8);

    #pragma clang loop unroll(disable)
    for (u32 pass = 0u; pass < 2u; ++pass) {
        u32* dst_tiles = (pass == 0u) ? out_act_nat_tiles_u32 : out_act_h64_tiles_u32;
        if (dst_tiles == nullptr) {
            continue;
        }
        if (pass == 1u && out_act_nat_tiles_u32 != nullptr) {
            _wave64_lds_fence();
        }
        CdnaSliceLaneInt p_in = (pass == 0u) ? cdna_slice_lane_from_dyadic(el, di_base) : rot_in;
        u32 p_anchor = (pass == 0u) ? k16_anchor : 0u;
        u32 p_tier = (pass == 0u) ? nat_tier : h64_tier;
        bool p_di8 = (pass == 0u) ? nat_direct_i8 : h64_direct_i8;
        i32 p_qmin = (pass == 0u) ? base_qmin : rot_qmin;
        pack_act_tile_record_cdna_int(
            dst_tiles + rec_off,
            p_in,
            lane,
            p_anchor,
            p_tier,
            p_di8,
            direct_exp8,
            p_qmin,
            single_tok,
            s_q24
        );
    }
}

// Standalone Wave64 pure-integer online 64-point Walsh-Hadamard / 16-point Kronecker activation
// transform writing IEEE-754 FP32 bit patterns via single-step integer RNE (zero float math).
// Grid: (ceil(K / 64), N_tokens, 1), Block: (64, 1, 1).
// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_h64_act_transform_f32.
// Calls: unpack_act_elem_dyadic_int, sign_flip_bit, wave64_transform_dyadic_lane_int,
//   rne_sticky_i64_to_f32_bits, load_act_any_dtype_f32_bits_int.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_h64_act_transform_f32(
    const u32* __restrict__ x_in_u32,
    const u32* __restrict__ sign_mask_u32,
    u64 sign_seed_u64,
    f32* __restrict__ out_f32,
    u32 N_tokens,
    u32 K,
    u32 K_out_stride,
    u32 act_dtype,
    u32 transform_kind
) {
    u32 blk64 = __builtin_amdgcn_workgroup_id_x();
    u32 tok = __builtin_amdgcn_workgroup_id_y();
    u32 lane = __builtin_amdgcn_workitem_id_x();
    if (tok >= N_tokens) {
        return;
    }

    u32 k = blk64 * 64u + lane;
    ActDyadicElem e = (k < K) ? unpack_act_elem_dyadic_int(x_in_u32, tok * K + k, act_dtype) : act_dyadic_zero();
    u32 tk = transform_kind & LSI4_GPU_TRANSFORM_KIND_MASK;
    u32 out_bits = 0u;
    if (tk != LSI4_GPU_TRANSFORM_NONE) {
        if (k < K && e.sig24 != 0u && sign_flip_bit(sign_mask_u32, sign_seed_u64, k) != 0u) {
            e.sign ^= 1u;
        }
        StickyAccI64 sa;
        u32 nf = 0u;
        wave64_transform_dyadic_lane_int(e, lane, tk, false, sa, nf);
        out_bits = (nf != 0u) ? 0x7FC00000u : rne_sticky_i64_to_f32_bits(sa);
    } else {
        out_bits = (k < K) ? load_act_any_dtype_f32_bits_int(x_in_u32, tok * K + k, act_dtype) : 0u;
    }

    if (k < K_out_stride) {
        ((u32*)out_f32)[tok * K_out_stride + k] = out_bits;
    }
}

#endif // LSI4_GPU_AMD_CDNA_ACTIVATION_INTEGER_SLICER_HPP
