// SPDX-License-Identifier: Apache-2.0
// Cold-ONLY NVFP4 Exact 640-Bit Kulisch Finalizer (with exact 24-bit global scale & bias merge)
//   - NEVER #include in hot shaders (only in cold_kulisch_nvfp4_*.comp wrappers).
//   - Handles g_e2 = -149 subnormal global scale without underflow (21-word = 672-bit product).
//   - 100% Pure Integer Core Vulkan 1.3 (`0 OpTypeFloat`, `0 shaderInt64`).
#ifndef NEXTGEN_NVFP4_KULISCH_FINALIZE_GLSL
#define NEXTGEN_NVFP4_KULISCH_FINALIZE_GLSL

#include "exact_kulisch_dynamic.glsl"

shared uint s_prod21[21u];

uint nvfp4_kulisch_finalize_scaled_bias(
    uint local_tid,
    bool has_gscale,
    uint gscale_bits,
    bool has_bias,
    uint bias_raw16,
    bool is_fp16_act,
    uint out_dtype
) {
    barrier();
    if (local_tid != 0u) return 0u;

    uint exp_bias = (out_dtype == 1u) ? 15u : 127u;
    uint exp_max  = (out_dtype == 1u) ? 31u : 255u;
    uint exp_sh   = (out_dtype == 2u) ? 23u : ((out_dtype == 1u) ? 10u : 7u);
    uint mant_msk = (1u << exp_sh) - 1u;
    uint inf_bits = exp_max << exp_sh;
    uint nan_bits = (out_dtype == 2u) ? 0x7FC00000u : ((out_dtype == 1u) ? 0x7E00u : 0x7FC0u);
    uint sgn_sh   = (out_dtype == 2u) ? 31u : 15u;

    int net_carry = 0;
    [[dont_unroll]] for (uint w = 0u; w < 20u; ++w) {
        uint c1, c2, b1;
        uint pos = uaddCarry(s_kulisch_acc[w], s_kulisch_carry[w], c1);
        uint res_w = usubBorrow(pos, s_kulisch_borrow[w], b1);
        int carry_adj = int(c1) - int(b1);
        if (net_carry > 0) {
            res_w = uaddCarry(res_w, uint(net_carry), c2);
            carry_adj += int(c2);
        } else if (net_carry < 0) {
            uint b2;
            res_w = usubBorrow(res_w, uint(-net_carry), b2);
            carry_adj -= int(b2);
        }
        s_kulisch_acc[w] = res_w;
        net_carry = carry_adj;
    }
    uint is_neg = s_kulisch_acc[19u] >> 31u;
    if (is_neg != 0u) {
        uint c = 1u;
        [[dont_unroll]] for (uint w = 0u; w < 20u; ++w) {
            uint nc;
            s_kulisch_acc[w] = uaddCarry(~s_kulisch_acc[w], c, nc);
            c = nc;
        }
    }
    bool acc_nz = false;
    [[dont_unroll]] for (uint w = 0u; w < 20u; ++w) {
        if (s_kulisch_acc[w] != 0u) acc_nz = true;
    }

    uint g_sig24 = 0x00800000u;
    int  g_e2    = -23;
    uint g_sign  = 0u;
    bool g_nan   = false;
    bool g_inf   = false;
    bool g_zero  = false;
    if (has_gscale) {
        g_sign = gscale_bits >> 31u;
        uint g_exp  = (gscale_bits >> 23u) & 0xFFu;
        uint g_mant = gscale_bits & 0x007FFFFFu;
        g_nan  = (g_exp == 0xFFu) && (g_mant != 0u);
        g_inf  = (g_exp == 0xFFu) && (g_mant == 0u);
        g_zero = (g_exp == 0u) && (g_mant == 0u);
        g_sig24 = (g_exp == 0u) ? g_mant : (0x00800000u | g_mant);
        g_e2    = (g_exp == 0u) ? -149 : (int(g_exp) - 150);
    }

    uint nf = s_kulisch_nonfin;
    bool p_nan  = ((nf & 4u) != 0u) || ((nf & 3u) == 3u) || g_nan || (g_inf && nf == 0u && !acc_nz) || (g_zero && (nf & 3u) != 0u);
    bool p_pinf = !p_nan && (((nf & 1u) != 0u && g_sign == 0u) || ((nf & 2u) != 0u && g_sign != 0u) || (g_inf && (is_neg ^ g_sign) == 0u));
    bool p_ninf = !p_nan && (((nf & 1u) != 0u && g_sign != 0u) || ((nf & 2u) != 0u && g_sign == 0u) || (g_inf && (is_neg ^ g_sign) != 0u));

    uint b_sign = 0u;
    uint b_sig  = 0u;
    int  b_e2   = 0;
    bool b_nan  = false;
    bool b_inf  = false;
    bool b_nz   = false;
    if (has_bias) {
        b_sign = (bias_raw16 >> 15u) & 1u;
        uint be = is_fp16_act ? ((bias_raw16 >> 10u) & 0x1Fu) : ((bias_raw16 >> 7u) & 0xFFu);
        uint bm = is_fp16_act ? (bias_raw16 & 0x3FFu) : (bias_raw16 & 0x7Fu);
        uint bmax = is_fp16_act ? 31u : 255u;
        b_nan = (be == bmax) && (bm != 0u);
        b_inf = (be == bmax) && (bm == 0u);
        b_nz  = (be | bm) != 0u;
        if (is_fp16_act) {
            b_sig = (be == 0u) ? bm : (0x400u | bm);
            b_e2  = (be == 0u) ? -24 : (int(be) - 25);
        } else {
            b_sig = (be == 0u) ? bm : (0x80u | bm);
            b_e2  = (be == 0u) ? -133 : (int(be) - 134);
        }
    }

    if (p_nan || b_nan || (p_pinf && b_inf && b_sign != 0u) || (p_ninf && b_inf && b_sign == 0u)) return nan_bits;
    if (p_pinf || (b_inf && b_sign == 0u)) return inf_bits;
    if (p_ninf || (b_inf && b_sign != 0u)) return (1u << sgn_sh) | inf_bits;

    uint out_neg = is_neg ^ g_sign;
    int  base_e2 = KULISCH_BASE_EXP2;
    if (!acc_nz || g_zero) {
        [[dont_unroll]] for (uint w = 0u; w < 21u; ++w) s_prod21[w] = 0u;
        out_neg = 0u;
    } else if (has_gscale && gscale_bits != 0x3F800000u) {
        uint carry = 0u;
        [[dont_unroll]] for (uint w = 0u; w < 20u; ++w) {
            uint hi, lo, c1;
            umulExtended(s_kulisch_acc[w], g_sig24, hi, lo);
            uint sum = uaddCarry(lo, carry, c1);
            s_prod21[w] = sum;
            carry = hi + c1;
        }
        s_prod21[20u] = carry;
        base_e2 += g_e2;
    } else {
        [[dont_unroll]] for (uint w = 0u; w < 20u; ++w) s_prod21[w] = s_kulisch_acc[w];
        s_prod21[20u] = 0u;
    }

    int tail_dir = 0;
    bool p_nz = acc_nz && !g_zero;
    if (has_bias && b_nz) {
        if (!p_nz) {
            s_prod21[0u] = b_sig;
            out_neg = b_sign;
            base_e2 = b_e2;
        } else {
            // Mathematically base_e2 <= -194 and b_e2 >= -133, so diff = b_e2 - base_e2 >= 61 > 0.
            int diff = b_e2 - base_e2;
            if (diff >= 0 && diff < 672) {
                uint wi = uint(diff) >> 5u;
                uint bi = uint(diff) & 31u;
                uint w0 = b_sig << bi;
                uint w1 = (bi == 0u) ? 0u : (b_sig >> (32u - bi));
                if (b_sign == out_neg) {
                    uint c = 0u;
                    [[dont_unroll]] for (uint w = wi; w < 21u; ++w) {
                        uint add_v = (w == wi) ? w0 : ((w == wi + 1u) ? w1 : 0u);
                        if (add_v == 0u && c == 0u) break;
                        uint c1, c2;
                        uint t = uaddCarry(s_prod21[w], add_v, c1);
                        s_prod21[w] = uaddCarry(t, c, c2);
                        c = c1 + c2;
                    }
                } else {
                    int cmp = 0;
                    for (int w = 20; w >= 0; --w) {
                        uint bv = (uint(w) == wi) ? w0 : ((uint(w) == wi + 1u) ? w1 : 0u);
                        if (s_prod21[uint(w)] != bv) {
                            cmp = (s_prod21[uint(w)] > bv) ? 1 : -1;
                            break;
                        }
                    }
                    if (cmp == 0) {
                        [[dont_unroll]] for (uint w = 0u; w < 21u; ++w) s_prod21[w] = 0u;
                    } else if (cmp > 0) {
                        uint br = 0u;
                        [[dont_unroll]] for (uint w = wi; w < 21u; ++w) {
                            uint sub_v = (w == wi) ? w0 : ((w == wi + 1u) ? w1 : 0u);
                            if (sub_v == 0u && br == 0u) break;
                            uint b1, b2;
                            uint t = usubBorrow(s_prod21[w], sub_v, b1);
                            s_prod21[w] = usubBorrow(t, br, b2);
                            br = b1 + b2;
                        }
                    } else {
                        out_neg = b_sign;
                        uint br = 0u;
                        [[dont_unroll]] for (uint w = 0u; w < 21u; ++w) {
                            uint bv = (w == wi) ? w0 : ((w == wi + 1u) ? w1 : 0u);
                            uint b1, b2;
                            uint t = usubBorrow(bv, s_prod21[w], b1);
                            s_prod21[w] = usubBorrow(t, br, b2);
                            br = b1 + b2;
                        }
                    }
                }
            } else {
                tail_dir = (b_sign == out_neg) ? 1 : -1;
                [[dont_unroll]] for (uint w = 0u; w < 21u; ++w) s_prod21[w] = 0u;
                s_prod21[0u] = b_sig;
                out_neg = b_sign;
                base_e2 = b_e2;
            }
        }
    }

    int msb = -1;
    [[dont_unroll]] for (int w = 20; w >= 0; --w) {
        uint word = s_prod21[uint(w)];
        if (word != 0u) { msb = (w << 5) + findMSB(word); break; }
    }
    if (msb < 0) return 0u;

    uint sgn_bits = out_neg << sgn_sh;
    int biased = msb + base_e2 + int(exp_bias);
    if (biased >= int(exp_max)) return sgn_bits | inf_bits;

    int target_shift = msb - int(exp_sh);
    if (biased <= 0) { target_shift += (1 - biased); biased = 0; }

    uint extra_sticky = (tail_dir > 0) ? 1u : 0u;
    if (tail_dir < 0) {
        uint br = 1u;
        [[dont_unroll]] for (uint w = 0u; w < 21u && br != 0u; ++w) {
            uint nb;
            s_prod21[w] = usubBorrow(s_prod21[w], br, nb);
            br = nb;
        }
        extra_sticky = 1u;
        int new_msb = -1;
        [[dont_unroll]] for (int w = 20; w >= 0; --w) {
            if (s_prod21[uint(w)] != 0u) { new_msb = (w << 5) + findMSB(s_prod21[uint(w)]); break; }
        }
        if (new_msb < 0) return 0u;
        if (new_msb != msb) {
            msb = new_msb;
            biased = msb + base_e2 + int(exp_bias);
            target_shift = msb - int(exp_sh);
            if (biased <= 0) { target_shift += (1 - biased); biased = 0; }
        }
    }

    uint sig = 0u;
    uint guard_bit = 0u;
    uint sticky_bit = extra_sticky;
    if (target_shift > 0) {
        uint s = uint(target_shift);
        uint sw = s >> 5u;
        uint sb = s & 31u;
        if (sw < 21u) {
            uint w0 = s_prod21[sw];
            uint w1 = (sw + 1u < 21u) ? s_prod21[sw + 1u] : 0u;
            sig = (sb == 0u) ? w0 : ((w0 >> sb) | (w1 << (32u - sb)));
        }
        uint gi = s - 1u;
        uint gw = gi >> 5u;
        uint gb = gi & 31u;
        if (gw < 21u) {
            uint gword = s_prod21[gw];
            guard_bit = (gword >> gb) & 1u;
            uint low_nz = (gb == 0u) ? 0u : (gword << (32u - gb));
            [[dont_unroll]] for (uint w = 0u; w < gw; ++w) low_nz |= s_prod21[w];
            sticky_bit |= uint(low_nz != 0u);
        } else {
            uint low_nz = 0u;
            [[dont_unroll]] for (uint w = 0u; w < 21u; ++w) low_nz |= s_prod21[w];
            sticky_bit |= uint(low_nz != 0u);
        }
    } else if (target_shift > -32) {
        sig = s_prod21[0u] << uint(-target_shift);
    }

    uint round_up = guard_bit & (sticky_bit | (sig & 1u));
    sig += round_up;
    uint sub_ovf = mant_msk + 1u;
    if (biased == 0) {
        if (sig >= sub_ovf) { biased = 1; sig &= mant_msk; }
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

#endif // NEXTGEN_NVFP4_KULISCH_FINALIZE_GLSL
