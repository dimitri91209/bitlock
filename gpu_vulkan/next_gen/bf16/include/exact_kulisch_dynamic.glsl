// SPDX-License-Identifier: Apache-2.0
// Shared 20 x u32 (640-bit) Dynamic-Range Exact Kulisch Accumulator
//   - Used by standalone cold indirect `.comp` wrappers AND verified `INLINE-OK` hot shaders
//     (`§3.2.1` workgroup-uniform + optional LDS-aliasing via `NEXTGEN_KULISCH_ALIAS_LDS_ARRAY`).
//   - 100% Pure Integer Core Vulkan 1.3 (0 OpTypeFloat, 0 shaderInt64, 0 LUTs).
//   - Fixed base grid: exp2 = -298 (covers BF16xBF16 [-266..255], FP32xFP32 [-298..255],
//     and E8M0xBF16 [-260..254] up to K <= 65,536 inside signed [-2^639, 2^639 - 1]).
//   - Backed by proofs/BitLock/NextGenExactKulischFallback.lean & DecodeFusionProofs.lean:
//       * kulisch_640b_coverage_bounds
//       * deferred_sign_borrow_neg_exact (O(1): 2 atomics pos, <=3 atomics neg!)
//       * inline_kulisch_wg_uniform_barrier_and_lds_exact (workgroup-uniform gate prevents deadlock!)
#ifndef NEXTGEN_EXACT_KULISCH_DYNAMIC_GLSL
#define NEXTGEN_EXACT_KULISCH_DYNAMIC_GLSL

const int  KULISCH_BASE_EXP2 = -298;
const uint KULISCH_WORDS     = 20u;

// Optional LDS aliasing for `4 KB`/`6 KB` LDS-boundary `INLINE-OK` shaders (0 B extra LDS):
//   Before `#include "exact_kulisch_dynamic.glsl"`, define:
//     #define NEXTGEN_KULISCH_ALIAS_LDS_ARRAY  <dead_shared_uint_array>
//     #define NEXTGEN_KULISCH_ALIAS_LDS_OFFSET <base_u32_offset>   // optional, defaults to 0u
//   Requires >= 61 u32 (244 B) when WG gate is disabled, or >= 62 u32 (248 B) with WG gate enabled.
#ifdef NEXTGEN_KULISCH_ALIAS_LDS_ARRAY
#ifndef NEXTGEN_KULISCH_ALIAS_LDS_OFFSET
#define NEXTGEN_KULISCH_ALIAS_LDS_OFFSET 0u
#endif
#define NEXTGEN_KULISCH_ACC(i)    NEXTGEN_KULISCH_ALIAS_LDS_ARRAY[(NEXTGEN_KULISCH_ALIAS_LDS_OFFSET) + (i)]
#define NEXTGEN_KULISCH_CARRY(i)  NEXTGEN_KULISCH_ALIAS_LDS_ARRAY[(NEXTGEN_KULISCH_ALIAS_LDS_OFFSET) + 20u + (i)]
#define NEXTGEN_KULISCH_BORROW(i) NEXTGEN_KULISCH_ALIAS_LDS_ARRAY[(NEXTGEN_KULISCH_ALIAS_LDS_OFFSET) + 40u + (i)]
#define NEXTGEN_KULISCH_NONFIN    NEXTGEN_KULISCH_ALIAS_LDS_ARRAY[(NEXTGEN_KULISCH_ALIAS_LDS_OFFSET) + 60u]
#ifdef NEXTGEN_KULISCH_ENABLE_WG_GATE
#define NEXTGEN_KULISCH_WG_MASK   NEXTGEN_KULISCH_ALIAS_LDS_ARRAY[(NEXTGEN_KULISCH_ALIAS_LDS_OFFSET) + 61u]
#endif
#else
shared uint s_kulisch_acc[20u];
shared uint s_kulisch_carry[20u];
shared uint s_kulisch_borrow[20u];
shared uint s_kulisch_nonfin; // bit 0 = +Inf, bit 1 = -Inf, bit 2 = NaN
#define NEXTGEN_KULISCH_ACC(i)    s_kulisch_acc[(i)]
#define NEXTGEN_KULISCH_CARRY(i)  s_kulisch_carry[(i)]
#define NEXTGEN_KULISCH_BORROW(i) s_kulisch_borrow[(i)]
#define NEXTGEN_KULISCH_NONFIN    s_kulisch_nonfin
#ifdef NEXTGEN_KULISCH_ENABLE_WG_GATE
shared uint s_kulisch_wg_cold_row_mask;
#define NEXTGEN_KULISCH_WG_MASK   s_kulisch_wg_cold_row_mask
#endif
#endif

#ifdef NEXTGEN_KULISCH_ENABLE_WG_GATE
// Workgroup-uniform inline Kulisch gate helpers (`DF-R5`: NEVER guard kulisch_init/finalize with subgroupAny!).
void kulisch_wg_gate_reset(uint local_tid) {
    if (local_tid == 0u) {
        NEXTGEN_KULISCH_WG_MASK = 0u;
    }
}

void kulisch_wg_gate_mark_bit(uint bit_mask) {
    if (bit_mask != 0u) {
        atomicOr(NEXTGEN_KULISCH_WG_MASK, bit_mask);
    }
}

uint kulisch_wg_gate_read() {
    return NEXTGEN_KULISCH_WG_MASK;
}
#endif

void kulisch_init(uint local_tid) {
    if (local_tid < KULISCH_WORDS) {
        NEXTGEN_KULISCH_ACC(local_tid)    = 0u;
        NEXTGEN_KULISCH_CARRY(local_tid)  = 0u;
        NEXTGEN_KULISCH_BORROW(local_tid) = 0u;
    }
    if (local_tid == 0u) NEXTGEN_KULISCH_NONFIN = 0u;
    barrier();
}

// Unconditionally use full 640-bit Kulisch word range (0..19) so cold shaders require no max_exp hint.
uint kulisch_top_word_from_max_exp(uint max_exp_enc) {
    return 19u;
}

void kulisch_add_u32_at(uint word_idx, uint val, uint top_word) {
    if (word_idx <= top_word && val != 0u) {
        uint old_val = atomicAdd(NEXTGEN_KULISCH_ACC(word_idx), val);
        if ((old_val + val) < old_val && word_idx + 1u <= top_word) {
            atomicAdd(NEXTGEN_KULISCH_CARRY(word_idx + 1u), 1u);
        }
    }
}

// Exact O(1) addition of signed 32-bit value * 2^(exp2 - KULISCH_BASE_EXP2).
void kulisch_add_i32_exp(int signed_val, int exp2_val, uint top_word) {
    if (signed_val == 0) return;
    int rel_shift = exp2_val - KULISCH_BASE_EXP2;
    if (rel_shift < 0 || rel_shift >= 640) return;
    uint wi = uint(rel_shift) >> 5u;
    uint bi = uint(rel_shift) & 31u;
    uint u = uint(signed_val);
    if (signed_val > 0) {
        uint lo = u << bi;
        uint hi = (bi == 0u) ? 0u : (u >> (32u - bi));
        kulisch_add_u32_at(wi, lo, top_word);
        kulisch_add_u32_at(wi + 1u, hi, top_word);
    } else {
        // Exact deferred sign-borrow identity (deferred_sign_borrow_neg_exact):
        // lo + hi*2^32 - 2^64 == signed_val * 2^bi for all -2^31 <= signed_val < 0, 0 <= bi < 32.
        uint lo = u << bi;
        uint hi = (bi == 0u) ? 0xFFFFFFFFu : ((0xFFFFFFFFu << bi) | (u >> (32u - bi)));
        kulisch_add_u32_at(wi, lo, top_word);
        kulisch_add_u32_at(wi + 1u, hi, top_word);
        if (wi + 2u <= top_word) {
            atomicAdd(NEXTGEN_KULISCH_BORROW(wi + 2u), 1u);
        }
    }
}

// Exact O(1) addition of signed 64-bit magnitude (mag_lo, mag_hi) with sign bit at exp2.
void kulisch_add_mag64_exp(uvec2 mag, uint is_neg, int exp2_val, uint top_word) {
    if ((mag.x | mag.y) == 0u) return;
    if (is_neg == 0u) {
        kulisch_add_i32_exp(int(mag.x & 0x7FFFFFFFu), exp2_val, top_word);
        if ((mag.x & 0x80000000u) != 0u) kulisch_add_i32_exp(1, exp2_val + 31, top_word);
        if (mag.y != 0u) {
            kulisch_add_i32_exp(int(mag.y & 0x7FFFFFFFu), exp2_val + 32, top_word);
            if ((mag.y & 0x80000000u) != 0u) kulisch_add_i32_exp(1, exp2_val + 63, top_word);
        }
    } else {
        // Subtract unsigned magnitude using O(1) deferred sign-borrow at word wi+3 if needed.
        int rel_shift = exp2_val - KULISCH_BASE_EXP2;
        if (rel_shift < 0 || rel_shift >= 640) return;
        uint wi = uint(rel_shift) >> 5u;
        uint bi = uint(rel_shift) & 31u;
        // Two's complement negate 64-bit mag -> (n0, n1) - 2^64
        uint c0;
        uint n0 = uaddCarry(~mag.x, 1u, c0);
        uint n1 = (~mag.y) + c0;
        uint rsh = 32u - bi;
        uint w0 = n0 << bi;
        uint w1 = (bi == 0u) ? n1 : ((n1 << bi) | (n0 >> rsh));
        uint w2 = (bi == 0u) ? 0xFFFFFFFFu : ((0xFFFFFFFFu << bi) | (n1 >> rsh));
        kulisch_add_u32_at(wi, w0, top_word);
        kulisch_add_u32_at(wi + 1u, w1, top_word);
        kulisch_add_u32_at(wi + 2u, w2, top_word);
        if (wi + 3u <= top_word) atomicAdd(NEXTGEN_KULISCH_BORROW(wi + 3u), 1u);
    }
}

void kulisch_add_bf16_product(uint weight_u16, uint act_u16, uint top_word) {
    uint sw = (weight_u16 >> 15u) & 1u;
    uint ew = (weight_u16 >> 7u) & 0xFFu;
    uint mw = weight_u16 & 0x7Fu;
    uint sx = (act_u16 >> 15u) & 1u;
    uint ex = (act_u16 >> 7u) & 0xFFu;
    uint mx = act_u16 & 0x7Fu;
    bool w_nan = (ew == 0xFFu) && (mw != 0u);
    bool x_nan = (ex == 0xFFu) && (mx != 0u);
    bool w_inf = (ew == 0xFFu) && (mw == 0u);
    bool x_inf = (ex == 0xFFu) && (mx == 0u);
    bool w_z   = (ew == 0u) && (mw == 0u);
    bool x_z   = (ex == 0u) && (mx == 0u);
    if (w_nan || x_nan || (w_inf && x_z) || (x_inf && w_z)) {
        atomicOr(NEXTGEN_KULISCH_NONFIN, 4u);
        return;
    }
    if (w_inf || x_inf) {
        atomicOr(NEXTGEN_KULISCH_NONFIN, ((sw ^ sx) != 0u) ? 2u : 1u);
        return;
    }
    if (w_z || x_z) return;
    int sig_w = int((ew == 0u) ? mw : (0x80u | mw));
    int sig_x = int((ex == 0u) ? mx : (0x80u | mx));
    int prod  = sig_w * sig_x; // <= 65,025
    if ((sw ^ sx) != 0u) prod = -prod;
    int exp_p = ((ew == 0u) ? -133 : (int(ew) - 134)) + ((ex == 0u) ? -133 : (int(ex) - 134));
    kulisch_add_i32_exp(prod, exp_p, top_word);
}

void kulisch_add_bf16_bias(uint bf16_u16, uint top_word) {
    uint sign = (bf16_u16 >> 15u) & 1u;
    uint exp_f = (bf16_u16 >> 7u) & 0xFFu;
    uint mant = bf16_u16 & 0x7Fu;
    if (exp_f == 0xFFu) {
        atomicOr(NEXTGEN_KULISCH_NONFIN, (mant != 0u) ? 4u : ((sign != 0u) ? 2u : 1u));
        return;
    }
    if (exp_f == 0u && mant == 0u) return;
    int sig = int((exp_f == 0u) ? mant : (0x80u | mant));
    if (sign != 0u) sig = -sig;
    kulisch_add_i32_exp(sig, (exp_f == 0u) ? -133 : (int(exp_f) - 134), top_word);
}

void kulisch_add_fp32_bias(uint fp32_u32, uint top_word) {
    uint sign = fp32_u32 >> 31u;
    uint exp_f = (fp32_u32 >> 23u) & 0xFFu;
    uint mant = fp32_u32 & 0x7FFFFFu;
    if (exp_f == 0xFFu) {
        atomicOr(NEXTGEN_KULISCH_NONFIN, (mant != 0u) ? 4u : ((sign != 0u) ? 2u : 1u));
        return;
    }
    if (exp_f == 0u && mant == 0u) return;
    int sig = int((exp_f == 0u) ? mant : (0x800000u | mant));
    if (sign != 0u) sig = -sig;
    kulisch_add_i32_exp(sig, (exp_f == 0u) ? -149 : (int(exp_f) - 150), top_word);
}

// Single-lane exact carry/borrow normalization + single final IEEE-754 RNE cast.
// out_dtype: 0 = BF16, 1 = FP16, 2 = FP32.
uint kulisch_finalize_rne(uint local_tid, uint top_word, uint out_dtype) {
    barrier();
    if (local_tid != 0u) return 0u;

    uint nf = NEXTGEN_KULISCH_NONFIN;
    if (nf != 0u) {
        bool has_nan  = (nf & 4u) != 0u;
        bool has_pinf = (nf & 1u) != 0u;
        bool has_ninf = (nf & 2u) != 0u;
        if (has_nan || (has_pinf && has_ninf)) {
            return (out_dtype == 2u) ? 0x7FC00000u : ((out_dtype == 1u) ? 0x7E00u : 0x7FC0u);
        }
        uint inf_b = (out_dtype == 2u) ? 0x7F800000u : ((out_dtype == 1u) ? 0x7C00u : 0x7F80u);
        uint sgn_s = (out_dtype == 2u) ? 31u : 15u;
        return (has_pinf ? 0u : (1u << sgn_s)) | inf_b;
    }

    // 1. Fold deferred carries and deferred borrows in one exact pass mod 2^(32*(top_word+1)).
    int net_carry = 0;
    [[dont_unroll]] for (uint w = 0u; w <= top_word; ++w) {
        // Compute signed word delta = acc[w] + carry[w] - borrow[w] + net_carry using exact u32 ops.
        uint c1, c2;
        uint pos = uaddCarry(NEXTGEN_KULISCH_ACC(w), NEXTGEN_KULISCH_CARRY(w), c1);
        uint neg = NEXTGEN_KULISCH_BORROW(w);
        uint res_w, b1;
        res_w = usubBorrow(pos, neg, b1);
        int carry_adj = int(c1) - int(b1);
        if (net_carry > 0) {
            res_w = uaddCarry(res_w, uint(net_carry), c2);
            carry_adj += int(c2);
        } else if (net_carry < 0) {
            uint b2;
            res_w = usubBorrow(res_w, uint(-net_carry), b2);
            carry_adj -= int(b2);
        }
        NEXTGEN_KULISCH_ACC(w) = res_w;
        net_carry = carry_adj;
    }

    // 2. Determine sign and convert two's complement to unsigned magnitude in place.
    uint is_neg = NEXTGEN_KULISCH_ACC(top_word) >> 31u;
    if (is_neg != 0u) {
        uint c = 1u;
        [[dont_unroll]] for (uint w = 0u; w <= top_word; ++w) {
            uint nc;
            NEXTGEN_KULISCH_ACC(w) = uaddCarry(~NEXTGEN_KULISCH_ACC(w), c, nc);
            c = nc;
        }
    }

    // 3. Find exact MSB across [0..top_word].
    int msb = -1;
    [[dont_unroll]] for (int w = int(top_word); w >= 0; --w) {
        uint word = NEXTGEN_KULISCH_ACC(uint(w));
        if (word != 0u) {
            msb = (w << 5) + findMSB(word);
            break;
        }
    }
    if (msb < 0) return 0u;

    uint exp_bias = (out_dtype == 1u) ? 15u : 127u;
    uint exp_max  = (out_dtype == 1u) ? 31u : 255u;
    uint exp_sh   = (out_dtype == 2u) ? 23u : ((out_dtype == 1u) ? 10u : 7u);
    uint mant_msk = (1u << exp_sh) - 1u;
    uint inf_bits = exp_max << exp_sh;
    uint sgn_bits = is_neg << ((out_dtype == 2u) ? 31u : 15u);

    int biased = msb + KULISCH_BASE_EXP2 + int(exp_bias);
    if (biased >= int(exp_max)) return sgn_bits | inf_bits;

    int target_shift = msb - int(exp_sh);
    if (biased <= 0) {
        target_shift += (1 - biased);
        biased = 0;
    }

    uint sig = 0u;
    uint guard_bit = 0u;
    uint sticky_bit = 0u;
    if (target_shift > 0) {
        uint s = uint(target_shift);
        uint sw = s >> 5u;
        uint sb = s & 31u;
        if (sw <= top_word) {
            uint w0 = NEXTGEN_KULISCH_ACC(sw);
            uint w1 = (sw + 1u <= top_word) ? NEXTGEN_KULISCH_ACC(sw + 1u) : 0u;
            sig = (sb == 0u) ? w0 : ((w0 >> sb) | (w1 << (32u - sb)));
        }
        uint gi = s - 1u;
        uint gw = gi >> 5u;
        uint gb = gi & 31u;
        if (gw <= top_word) {
            uint gword = NEXTGEN_KULISCH_ACC(gw);
            guard_bit = (gword >> gb) & 1u;
            uint low_nz = (gb == 0u) ? 0u : (gword << (32u - gb));
            [[dont_unroll]] for (uint w = 0u; w < gw; ++w) low_nz |= NEXTGEN_KULISCH_ACC(w);
            sticky_bit = uint(low_nz != 0u);
        } else {
            uint low_nz = 0u;
            [[dont_unroll]] for (uint w = 0u; w <= top_word; ++w) low_nz |= NEXTGEN_KULISCH_ACC(w);
            sticky_bit = uint(low_nz != 0u);
        }
    } else {
        sig = NEXTGEN_KULISCH_ACC(0u) << uint(-target_shift);
    }

    uint round_up = guard_bit & (sticky_bit | (sig & 1u));
    sig += round_up;
    uint sub_ovf = mant_msk + 1u;
    if (biased == 0) {
        if (sig >= sub_ovf) {
            biased = 1;
            sig &= mant_msk;
        }
    } else {
        if (sig >= (sub_ovf << 1u)) {
            sig >>= 1u;
            biased += 1;
            if (biased >= int(exp_max)) return sgn_bits | inf_bits;
        }
        sig &= mant_msk;
    }
    return sgn_bits | (uint(biased) << exp_sh) | sig;
}

#endif // NEXTGEN_EXACT_KULISCH_DYNAMIC_GLSL
