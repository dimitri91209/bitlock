// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//
// Canonical Single-Definition Pure-32-Bit-Integer Bit-Exact BF16 SwiGLU (`silu(g) * u -> BF16`)
//   (`0 OpTypeFloat`, `0 OpCapability Int64`, `0` GPU LUTs, `0 OpUDiv`, `0` shift>=32 UB)
//   Used by: Wave 2 fused `M2` (`GateUp + Pure-Integer 0-ULP SwiGLU`) Draft/Direct shaders across
//            `bf16`, `fp8`, `int8`, `gptq_int4`, and `nvfp4`.
//   Calls:   Pure 32-bit GLSL integer intrinsics only (`umulExtended`, `imulExtended`, `findMSB`).
//   Proofs:  proofs/BitLock/DecodeFusionProofs.lean
//              (`nextgen_silu_bf16_exact_int_bounds_and_no_shift_ub`,
//               `nextgen_bf16_mul_canonical_zero_exact_int_bounds`)
//   Verified: 0 / 65,536 mismatches on all BF16 `g` inputs and 0 / 739,600 corner `(g, u)` pairs
//             against `eval_swiglu_rounded_f32_bits_vk(g, u, BF16 | TORCH_STAGE_RNE)`.
#ifndef NEXTGEN_SWIGLU_BF16_EXACT_INT_GLSL
#define NEXTGEN_SWIGLU_BF16_EXACT_INT_GLSL

uint nextgen_rne_u32_exp2_to_bf16(uint sign_bit_u16, uint magnitude_u32, int exponent_base2) {
    uint mag_nz = (magnitude_u32 != 0u) ? magnitude_u32 : 1u;
    uint msb = uint(findMSB(mag_nz));
    int biased_exp = exponent_base2 + int(msb) + 127;
    int rsh = (biased_exp >= 1) ? (int(msb) - 7) : ((1 - 127 - 7) - exponent_base2);
    uint lsh = (rsh < 0 && rsh > -32) ? uint(-rsh) : 0u;
    uint csh = (rsh >= 1 && rsh <= 31) ? uint(rsh) : 1u;
    uint quot = mag_nz >> csh;
    uint rem = mag_nz & ((1u << csh) - 1u);
    uint half_ulp = 1u << (csh - 1u);
    uint r_shifted = quot + ((rem > half_ulp || (rem == half_ulp && ((quot & 1u) != 0u))) ? 1u : 0u);
    uint r_sh32 = (mag_nz > 0x80000000u) ? 1u : 0u;
    uint r_mant = (rsh <= 0)
        ? ((rsh <= -32) ? 0u : (mag_nz << lsh))
        : ((rsh >= 33) ? 0u : ((rsh == 32) ? r_sh32 : r_shifted));
    uint base_e = (biased_exp >= 1 && biased_exp <= 254) ? (uint(biased_exp - 1) << 7u) : 0u;
    uint comb = (biased_exp > 254) ? 0x7F80u : (base_e + r_mant);
    uint clamped = (comb >= 0x7F80u) ? 0x7F80u : comb;
    return (magnitude_u32 == 0u) ? sign_bit_u16 : (sign_bit_u16 | clamped);
}

int nextgen_smul_q30(int lhs, int rhs) {
    int hi_s, lo_s;
    imulExtended(lhs, rhs, hi_s, lo_s);
    return int((uint(hi_s) << 2u) | (uint(lo_s) >> 30u));
}

uint nextgen_umul_q31(uint lhs, uint rhs) {
    uint hi_u, lo_u;
    umulExtended(lhs, rhs, hi_u, lo_u);
    return (hi_u << 1u) | (lo_u >> 31u);
}

uint nextgen_silu_bf16_exact_int(uint g_bf16) {
    uint sign_u16 = g_bf16 & 0x8000u;
    uint abs16 = g_bf16 & 0x7FFFu;
    if (abs16 > 0x7F80u) return 0x7FC0u;
    if (abs16 == 0u) return sign_u16;
    if (abs16 == 0x7F80u) return (sign_u16 == 0u) ? 0x7F80u : 0u;
    if (sign_u16 == 0u && abs16 >= 0x4190u) return g_bf16;
    if (sign_u16 != 0u && abs16 >= 0x42B2u) return 0u;

    uint exp_raw = abs16 >> 7u;
    uint mant8 = (exp_raw == 0u) ? (abs16 & 0x7Fu) : (0x80u | (abs16 & 0x7Fu));
    int eff_exp = (exp_raw == 0u) ? 1 : int(exp_raw);
    if (eff_exp <= 117) {
        return nextgen_rne_u32_exp2_to_bf16(sign_u16, mant8, eff_exp - 135);
    }

    int sh = eff_exp - 110;
    uint abs_g_q24 = (sh >= 0) ? (mant8 << uint(sh)) : (mant8 >> uint(-sh));
    uint hi_l, lo_l;
    umulExtended(abs_g_q24, 0x5C551D95u, hi_l, lo_l);
    uint k_abs = (hi_l + 0x00200000u) >> 22u;
    int k = (sign_u16 == 0u) ? -int(k_abs) : int(k_abs);

    uint kln2_hi, kln2_lo;
    umulExtended(k_abs, 0xB17217F8u, kln2_hi, kln2_lo);
    int r_q32_abs = int((abs_g_q24 << 8u) - kln2_lo);
    int r_q32 = (sign_u16 == 0u) ? -r_q32_abs : r_q32_abs;
    int r_q30 = r_q32 >> 2;

    int poly = 1491308;
    poly = nextgen_smul_q30(poly, r_q30) + 8947849;
    poly = nextgen_smul_q30(poly, r_q30) + 44739243;
    poly = nextgen_smul_q30(poly, r_q30) + 178956971;
    poly = nextgen_smul_q30(poly, r_q30) + 536870912;
    poly = nextgen_smul_q30(poly, r_q30) + 1073741824;
    uint exp_r_q30 = uint(nextgen_smul_q30(poly, r_q30) + 1073741824);

    uint sum_u;
    int d_exp2;
    if (k >= 0) {
        uint one_sh = (k < 30) ? (1u << uint(30 - k)) : 0u;
        sum_u = exp_r_q30 + one_sh;
        d_exp2 = k - 30;
    } else {
        uint nk = uint(-k);
        uint exp_sh = (nk < 30u) ? (exp_r_q30 >> nk) : 0u;
        sum_u = 0x40000000u + exp_sh;
        d_exp2 = -30;
    }

    uint msb = uint(findMSB(sum_u));
    uint lsh = 31u - msb;
    uint d_q31 = sum_u << lsh;
    int e_d = d_exp2 - int(lsh) + 31;

    uint hi_i, lo_i;
    umulExtended(d_q31, 0x7C570A3Eu, hi_i, lo_i);
    uint r_q31 = 0xBA82799Au - hi_i;
    [[dont_unroll]] for (uint nr_it = 0u; nr_it < 4u; ++nr_it) {
        uint prod_q31 = nextgen_umul_q31(d_q31, r_q31);
        uint two_minus = 0u - prod_q31;
        r_q31 = nextgen_umul_q31(r_q31, two_minus);
    }

    uint hi_p, lo_p;
    umulExtended(mant8, r_q31, hi_p, lo_p);
    uint q_hi = (hi_p << 24u) | (lo_p >> 8u);
    uint sticky = ((lo_p & 0xFFu) != 0u) ? 1u : 0u;
    return nextgen_rne_u32_exp2_to_bf16(sign_u16, q_hi | sticky, (eff_exp - 157) - e_d);
}

uint nextgen_bf16_mul_canonical_zero_exact_int(uint a_bf16, uint b_bf16) {
    uint a_abs = a_bf16 & 0x7FFFu;
    uint b_abs = b_bf16 & 0x7FFFu;
    if (a_abs > 0x7F80u || b_abs > 0x7F80u) return 0x7FC0u;
    if (a_abs == 0x7F80u || b_abs == 0x7F80u) {
        if (a_abs == 0u || b_abs == 0u) return 0x7FC0u;
        return ((a_bf16 ^ b_bf16) & 0x8000u) | 0x7F80u;
    }
    if (a_abs == 0u || b_abs == 0u) return 0u;
    uint a_er = a_abs >> 7u;
    uint b_er = b_abs >> 7u;
    uint a_m8 = (a_er == 0u) ? (a_abs & 0x7Fu) : (0x80u | (a_abs & 0x7Fu));
    uint b_m8 = (b_er == 0u) ? (b_abs & 0x7Fu) : (0x80u | (b_abs & 0x7Fu));
    int a_e = (a_er == 0u) ? 1 : int(a_er);
    int b_e = (b_er == 0u) ? 1 : int(b_er);
    uint res = nextgen_rne_u32_exp2_to_bf16((a_bf16 ^ b_bf16) & 0x8000u, a_m8 * b_m8, (a_e + b_e) - 268);
    return ((res & 0x7FFFu) == 0u) ? 0u : res;
}

uint nextgen_swiglu_bf16_exact_int(uint g_bf16, uint u_bf16) {
    if ((g_bf16 & 0x7FFFu) > 0x7F80u || (u_bf16 & 0x7FFFu) > 0x7F80u) return 0x7FC0u;
    uint s_bf16 = nextgen_silu_bf16_exact_int(g_bf16);
    return nextgen_bf16_mul_canonical_zero_exact_int(s_bf16, u_bf16);
}

#endif // NEXTGEN_SWIGLU_BF16_EXACT_INT_GLSL
