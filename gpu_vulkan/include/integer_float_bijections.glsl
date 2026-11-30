// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_INTEGER_FLOAT_BIJECTIONS_GLSL
#define LSI4_GPU_VULKAN_INTEGER_FLOAT_BIJECTIONS_GLSL

// gpu_vulkan/include/integer_float_bijections.glsl — Pure-Integer IEEE-754 & Micro-Format Bit
// Bijections, NVFP4 E2M1 LUTs (0x66643210 / 0x62000000), FP8/UE4M3/E8M0/NF4 Decoders,
// Count-Leading-Zeros Octave Bijections, and Barrel-Shift Activation Slicers (0 Float Ops).
//
// What this module computes:
//   Exact vendor-neutral GLSL mirror of gpu_amd/include/integer_float_bijections.hpp using 100%
//   32-bit / 64-bit integer bitfield arithmetic (0 OpTypeFloat, 0 OpFDiv, 0 Fma):
//     1. Sign extension (INT4/INT8) and carry-ripple byte coalescing.
//     2. Count-leading-zeros octave bijections recovering exact BF16 and FP32 bit patterns.
//     3. NVFP4 (E2M1) in-register LUT decoders (0xC8643210u, 0x66643210u / 0x62000000u).
//     4. Pure-integer IEEE-754 FP32 add/mul/pow2/RNE and BF16/FP16/FP8/UE4M3/E8M0/NF4 codecs.
//     5. Pure-integer ActDyadicElem unpackers, scale multiplier, and 26-bit barrel-shift slicer.
//
// Used by:
//   - gpu_vulkan/include/{walsh_hadamard_integer, inline_outlier_strip, exact_funnel_bounds,
//     splitk_epilogue_common}.glsl
//   - gpu_vulkan/common/{storage_accessors, packed_float_unpack, ieee754_chunk_epilogue}.glsl
//   - All compute shaders under gpu_vulkan/.
//
// Calls:
//   - Primitives in gpu_vulkan/include/common_types.glsl ONLY.

#include "common_types.glsl"

// ============================================================================
// 1. Sub-Byte Two's-Complement Sign Extension & Carry-Rippled Slice Coalescing
// ============================================================================

int sign_extend_i4(uint nib) {
    return int(((nib & 0xFu) ^ 8u) - 8u);
}

int sign_extend_i8(uint byte_val) {
    return int(((byte_val & 0xFFu) ^ 0x80u) - 0x80u);
}

uint carry_ripple_coalesce_byte(inout int q_rem) {
    uint low_byte = uint(q_rem) & 0xFFu;
    int carry = (q_rem >> 7) & 1;
    q_rem = (q_rem >> 8) + carry;
    return low_byte;
}

// ============================================================================
// 2. Count-Leading-Zeros Octave Bijections (BF16 & FP32)
// ============================================================================

uint clz_recover_bf16_hi16(uint e_max, int q_val) {
    if (q_val == 0) {
        return 0u;
    }
    uint sign = (q_val < 0) ? 1u : 0u;
    uint abs_q = (q_val < 0) ? (0u - uint(q_val)) : uint(q_val);
    uint clz = clz32_u32(abs_q);
    uint k = (31u - clz) - 7u;
    uint e = e_max - (3u - k);
    uint m = (abs_q >> k) - 128u;
    return (sign << 31u) | (e << 23u) | (m << 16u);
}

uint clz_recover_f32_bits(uint e_max, int q_val) {
    if (q_val == 0) {
        return 0u;
    }
    uint sign = (q_val < 0) ? 1u : 0u;
    uint abs_q = (q_val < 0) ? (0u - uint(q_val)) : uint(q_val);
    uint clz = clz32_u32(abs_q);
    uint k = (31u - clz) - 23u;
    uint e = e_max - (3u - k);
    uint m = (abs_q >> k) - (1u << 23u);
    return (sign << 31u) | (e << 23u) | m;
}

// ============================================================================
// 3. NVFP4 (E2M1) In-Register LUT Unpackers
// ============================================================================

// Decode 4-bit E2M1 nibble in [0..15] to exact signed 2 * E2M1 in [-12, +12].
int decode_e2m1_twice_i32(uint nib) {
    int mag2 = int((0xC8643210u >> ((nib & 7u) << 2u)) & 0xFu);
    int smask = -int((nib >> 3u) & 1u);
    return (mag2 ^ smask) - smask;
}

// Decode 4-bit E2M1 nibble in [0..15] to its primary signed INT4 slice `q_a` in [-6, +6]
// (`0x66643210u`; equals `2 * E2M1` whenever `(nib & 7u) < 6u`, i.e., `q_b == 0`).
int decode_e2m1_qa_i32(uint nib) {
    int mag_a = int((0x66643210u >> ((nib & 7u) << 2u)) & 0xFu);
    int smask = -int((nib >> 3u) & 1u);
    return (mag_a ^ smask) - smask;
}

// Return true iff at least one of the 8 packed E2M1 nibbles in `packed8` has magnitude >= 6
// (requiring a non-zero `q_b` residual slice in `2 * E2M1 = q_a + q_b`).
// Certified by `VulkanPortableRuntime.lean::vulkan_nvfp4_swar_qb_ballot_skip_exact`.
bool nvfp4_packed8_has_qb_swar(uint packed8) {
    return ((packed8 & 0x44444444u) & ((packed8 << 1u) & 0x44444444u)) != 0u;
}

// Split 8 packed E2M1 nibbles into two packed signed INT4 words (qa + qb == 2 * E2M1),
// skipping `qb` LUT extraction whenever `nvfp4_packed8_has_qb_swar(packed8)` is false.
void unpack_nvfp4_u32_to_dual_i4(uint packed8, out uint qa_u32, out uint qb_u32) {
    bool need_qb = nvfp4_packed8_has_qb_swar(packed8);
    uint qa_out = 0u;
    uint qb_out = 0u;
    for (uint j = 0u; j < 8u; ++j) {
        uint nib = (packed8 >> (4u * j)) & 0xFu;
        uint mag = nib & 7u;
        uint qa_pos = (0x66643210u >> (4u * mag)) & 0xFu;
        if ((nib & 8u) != 0u) {
            qa_pos = uint(0 - int(qa_pos)) & 0xFu;
        }
        qa_out |= (qa_pos << (4u * j));
        if (need_qb) {
            uint qb_pos = (0x62000000u >> (4u * mag)) & 0xFu;
            if ((nib & 8u) != 0u) {
                qb_pos = uint(0 - int(qb_pos)) & 0xFu;
            }
            qb_out |= (qb_pos << (4u * j));
        }
    }
    qa_u32 = qa_out;
    qb_u32 = qb_out;
}

// Convert 4 E2M1 nibbles placed in the low nibble of each byte of n4 into 4 packed i8 (2 * E2M1).
int unpack_nvfp4_n4_to_2e2m1_i8x4(uint n4) {
    uint out_w = 0u;
    for (uint j = 0u; j < 4u; ++j) {
        uint nib = (n4 >> (8u * j)) & 0xFu;
        uint b = uint(decode_e2m1_twice_i32(nib)) & 0xFFu;
        out_w |= (b << (8u * j));
    }
    return int(out_w);
}

// ============================================================================
// 4. Pure-Integer IEEE-754 FP32 Arithmetic & Format Bijections (0 Float Ops)
// ============================================================================

uint pow2_exp_to_ieee_f32_bits_int(int exp2) {
    uint norm = (exp2 >= -126 && exp2 <= 127) ? (uint(exp2 + 127) << 23u) : 0u;
    uint sub_sh = (exp2 >= -149 && exp2 < -126) ? uint(exp2 + 149) : 0u;
    uint sub = (exp2 >= -149 && exp2 < -126) ? (1u << sub_sh) : 0u;
    return (exp2 > 127) ? 0x7F800000u : ((exp2 >= -126) ? norm : sub);
}

// Exact IEEE-754 FP32 bits for bounded signed integer x (|x| < 2^24) * 2^exp2 (|exp2| <= 102).
uint small_i32_exp2_to_f32_bits_int(int x, int exp2) {
    if (x == 0) {
        return 0u;
    }
    uint sign = (x < 0) ? 0x80000000u : 0u;
    uint mag = u32_abs_i32(x);
    uint lz = clz32_u32(mag);
    uint e_biased = uint((158 + exp2) - int(lz));
    uint frac = (mag << (lz - 8u)) & 0x007FFFFFu;
    return sign | (e_biased << 23u) | frac;
}

uint rne_i32_exp2_to_f32_bits_int(int z, int exp2) {
    if (z == 0) {
        return 0u;
    }
    uint sign = (z < 0) ? 0x80000000u : 0u;
    uint mag = u32_abs_i32(z);
    uint lz = clz32_u32(mag);
    uint m32 = mag << lz;
    uint m31 = (m32 >> 1u) | (m32 & 1u);
    int e_norm = exp2 + (158 - int(lz));
    uint s = 7u + uint(min(max(1 - e_norm, 0), 24));
    uint rne_bias = ((1u << (s - 1u)) - 1u) + ((m31 >> s) & 1u);
    uint q = (e_norm <= -24) ? 0u : ((m31 + rne_bias) >> s);
    uint base_exp = (e_norm >= 1) ? (uint(e_norm - 1) << 23u) : 0u;
    uint comb = base_exp + q;
    uint clamped = (e_norm > 254 || comb >= 0x7F800000u) ? 0x7F800000u : comb;
    return sign | clamped;
}

uint rne_i64_exp2_to_f32_bits_int(Lsi4I64 z, int exp2) {
    Lsi4U64 mag = lsi4_u64_abs_i64(z);
    if (lsi4_u64_is_zero(mag)) {
        return 0u;
    }
    uint sign = lsi4_i64_is_neg(z) ? 0x80000000u : 0u;
    uint lz = lsi4_clz64(mag);
    Lsi4U64 m64 = lsi4_u64_shl(mag, lz);
    uint rem_nz = ((lsi4_u64_lo32(m64) != 0u) || ((lsi4_u64_hi32(m64) & 1u) != 0u)) ? 1u : 0u;
    uint m31 = (lsi4_u64_hi32(m64) >> 1u) | rem_nz;
    int e_norm = exp2 + (190 - int(lz));
    uint s = 7u + uint(min(max(1 - e_norm, 0), 24));
    uint rne_bias = ((1u << (s - 1u)) - 1u) + ((m31 >> s) & 1u);
    uint q = (e_norm <= -24) ? 0u : ((m31 + rne_bias) >> s);
    uint base_exp = (e_norm >= 1) ? (uint(e_norm - 1) << 23u) : 0u;
    uint comb = base_exp + q;
    uint clamped = (e_norm > 254 || comb >= 0x7F800000u) ? 0x7F800000u : comb;
    return sign | clamped;
}

uint mul_norm_sig24_to_f32_mag_int(uint sa, int ea, uint sb, int eb) {
    uint ua = sa << 8u;
    uint ub = sb << 8u;
    uint p_hi, p_lo;
    umulExtended(ua, ub, p_hi, p_lo);
    uint hi_bit = p_hi >> 31u;
    uint p31 = (p_hi >> 1u) | (p_hi & 1u) | ((p_lo != 0u) ? 1u : 0u);

    int e_norm = ea + eb + 127 + int(hi_bit);
    uint sub_clamped = uint(min(max(1 - e_norm, 0), 24));
    uint s = 6u + hi_bit + sub_clamped;
    uint rne_bias = ((1u << (s - 1u)) - 1u) + ((p31 >> s) & 1u);
    uint q = (e_norm <= -24) ? 0u : ((p31 + rne_bias) >> s);
    uint base_exp = (e_norm < 1) ? 0u : (uint(e_norm - 1) << 23u);
    uint comb = base_exp + q;
    return (e_norm > 254 || comb >= 0x7F800000u) ? 0x7F800000u : comb;
}

uint ieee_f32_mul_bits_int(uint a_bits, uint b_bits) {
    uint sign = (a_bits ^ b_bits) & 0x80000000u;
    uint ma = a_bits & 0x7FFFFFFFu;
    uint mb = b_bits & 0x7FFFFFFFu;

    uint fa = ma & 0x007FFFFFu;
    uint lza = clz32_u32(fa | 1u) - 8u;
    uint sa = (ma < 0x00800000u) ? (fa << lza) : (0x00800000u | fa);
    int ea = (ma < 0x00800000u) ? (-126 - int(lza)) : (int(ma >> 23u) - 127);

    uint fb = mb & 0x007FFFFFu;
    uint lzb = clz32_u32(fb | 1u) - 8u;
    uint sb = (mb < 0x00800000u) ? (fb << lzb) : (0x00800000u | fb);
    int eb = (mb < 0x00800000u) ? (-126 - int(lzb)) : (int(mb >> 23u) - 127);

    uint finite_mag = mul_norm_sig24_to_f32_mag_int(sa, ea, sb, eb);
    uint m_min = min(ma, mb);
    uint m_max = max(ma, mb);
    uint fin_or_z = (m_min == 0u) ? sign : (sign | finite_mag);
    uint inf_res = (m_min == 0u) ? 0x7FC00000u : (sign | 0x7F800000u);
    uint res = (m_max == 0x7F800000u) ? inf_res : fin_or_z;
    return (m_max > 0x7F800000u) ? (((ma > 0x7F800000u) ? a_bits : b_bits) | 0x00400000u) : res;
}

uint ieee_f32_add_bits_int(uint a_bits, uint b_bits) {
    uint ma0 = a_bits & 0x7FFFFFFFu;
    uint mb0 = b_bits & 0x7FFFFFFFu;
    uint hi = (ma0 < mb0) ? b_bits : a_bits;
    uint lo = (ma0 < mb0) ? a_bits : b_bits;
    uint m_hi = hi & 0x7FFFFFFFu;
    uint m_lo = lo & 0x7FFFFFFFu;
    uint s_hi = hi & 0x80000000u;
    uint diff_sign = (hi ^ lo) >> 31u;

    uint sig_hi = ((m_hi < 0x00800000u) ? (m_hi & 0x007FFFFFu) : (0x00800000u | (m_hi & 0x007FFFFFu))) << 3u;
    uint sig_lo_raw = ((m_lo < 0x00800000u) ? (m_lo & 0x007FFFFFu) : (0x00800000u | (m_lo & 0x007FFFFFu))) << 3u;
    int e_hi = (m_hi < 0x00800000u) ? -126 : (int(m_hi >> 23u) - 127);
    int e_lo = (m_lo < 0x00800000u) ? -126 : (int(m_lo >> 23u) - 127);
    uint d = uint(e_hi - e_lo);

    uint d_clamp = min(d, 31u);
    uint shifted_lo = (d >= 31u) ? 0u : (sig_lo_raw >> d_clamp);
    uint rem_mask = (d == 0u) ? 0u : ((d >= 31u) ? 0xFFFFFFFFu : ((1u << d_clamp) - 1u));
    uint sig_lo = shifted_lo | (((sig_lo_raw & rem_mask) != 0u) ? 1u : 0u);

    uint sum = (diff_sign != 0u) ? (sig_hi - sig_lo) : (sig_hi + sig_lo);
    uint lz = clz32_u32(sum | 1u);

    uint need_lsh = uint(max(int(lz) - 5, 0));
    uint max_lsh = uint(max(e_hi + 126, 0));
    uint lsh = min(need_lsh, max_lsh);
    uint sum27 = (lz == 4u) ? ((sum >> 1u) | (sum & 1u)) : (sum << lsh);
    int e_res = (lz == 4u) ? (e_hi + 1) : (e_hi - int(lsh));

    uint q24 = (sum27 + 3u + ((sum27 >> 3u) & 1u)) >> 3u;
    uint exp_add = (e_res >= -126 && e_res <= 127) ? (uint(e_res + 126) << 23u) : 0u;
    uint comb = exp_add + q24;
    uint finite_mag = (e_res > 127 || comb >= 0x7F800000u) ? 0x7F800000u : comb;

    uint zero_bits = (diff_sign != 0u) ? 0u : (a_bits & b_bits & 0x80000000u);
    uint fin_res = (sum == 0u) ? zero_bits : (s_hi | finite_mag);
    uint inf_res = (m_lo == 0x7F800000u && diff_sign != 0u) ? 0x7FC00000u : hi;
    uint res = (m_hi == 0x7F800000u) ? inf_res : fin_res;
    return (m_hi > 0x7F800000u) ? (((ma0 > 0x7F800000u) ? a_bits : b_bits) | 0x00400000u) : res;
}

uint bf16_to_f32_bits_int(uint b16) {
    return (b16 & 0xFFFFu) << 16u;
}

uint f32_bits_to_bf16_rne_int(uint u) {
    uint nan16 = ((u >> 16u) | 0x0040u) & 0xFFFFu;
    uint rne16 = ((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u) & 0xFFFFu;
    return ((u & 0x7FFFFFFFu) > 0x7F800000u) ? nan16 : rne16;
}

uint f16_to_f32_bits_int(uint h) {
    uint h_hi = (h & 0xFFFFu) << 16u;
    uint sign = h_hi & 0x80000000u;
    uint exp_hi = h_hi & 0x7C000000u;
    uint mant = h & 0x3FFu;
    uint lz = clz32_u32(mant | 1u);
    uint nz_m = (mant != 0u) ? 0xFFFFFFFFu : 0u;
    uint sub_mag = nz_m & (((134u - lz) << 23u) | ((mant << (lz - 8u)) & 0x007FFFFFu));
    uint norm_mag = ((((h >> 10u) & 0x1Fu) + 112u) << 23u) | (mant << 13u);
    uint inf_nan_mag = 0x7F800000u | (nz_m & 0x00400000u) | (mant << 13u);
    return sign | ((exp_hi == 0u) ? sub_mag : ((exp_hi == 0x7C000000u) ? inf_nan_mag : norm_mag));
}

uint f32_bits_to_f16_rne_int(uint u) {
    uint sign16 = (u >> 16u) & 0x8000u;
    uint mag = u & 0x7FFFFFFFu;
    uint exp32 = mag >> 23u;
    uint sig24 = 0x00800000u | (mag & 0x007FFFFFu);
    uint s = (mag >= 0x38800000u) ? 13u : min(126u - exp32, 25u);
    uint q = (sig24 + ((1u << (s - 1u)) - 1u) + ((sig24 >> s) & 1u)) >> s;
    uint fin16 = ((mag >= 0x38800000u) ? ((exp32 - 113u) << 10u) : 0u) + q;
    uint res16 = (mag >= 0x477FF000u) ? 0x7C00u : fin16;
    return sign16 | ((mag > 0x7F800000u) ? (0x7E00u | ((mag >> 13u) & 0x01FFu)) : res16);
}

uint round_f32_bits_to_dtype_f32_bits_int(uint u_bits, uint target_dtype) {
    if (target_dtype == LSI4_GPU_DTYPE_BF16) {
        return bf16_to_f32_bits_int(f32_bits_to_bf16_rne_int(u_bits));
    }
    if (target_dtype == LSI4_GPU_DTYPE_F16) {
        return f16_to_f32_bits_int(f32_bits_to_f16_rne_int(u_bits));
    }
    return u_bits;
}

int lift_f8e4m3_to_dyadic_i32(uint bval, out uint is_nan) {
    uint mag7 = bval & 0x7Fu;
    is_nan = (mag7 == 0x7Fu) ? 1u : 0u;
    if (mag7 == 0u || mag7 == 0x7Fu) {
        return 0;
    }
    uint exp = mag7 >> 3u;
    uint mant = mag7 & 7u;
    uint nz = (exp != 0u) ? 1u : 0u;
    int z = int((mant | (nz << 3u)) << (exp - nz));
    return ((bval & 0x80u) != 0u) ? -z : z;
}

uint lift_ue4m3_to_dyadic_u32(uint bval, out uint is_nan) {
    uint mag7 = bval & 0x7Fu;
    is_nan = (mag7 == 0x7Fu) ? 1u : 0u;
    if (mag7 == 0u || mag7 == 0x7Fu) {
        return 0u;
    }
    uint exp = mag7 >> 3u;
    uint mant = mag7 & 7u;
    uint nz = (exp != 0u) ? 1u : 0u;
    return (mant | (nz << 3u)) << (exp - nz);
}

uint decode_f8e4m3_to_f32_bits_int(uint bval) {
    uint b_hi = (bval & 0xFFu) << 24u;
    uint sign = b_hi & 0x80000000u;
    uint mag_hi = b_hi & 0x7F000000u;
    uint mag = bval & 0x7Fu;
    uint exp = mag >> 3u;
    uint mant = mag & 7u;
    uint nz = (mag + 0x78u) >> 7u;
    uint z = (mant | (nz << 3u)) << (exp - nz);
    uint lz = clz32_u32(z | 1u);
    uint nz_z = (z != 0u) ? 0xFFFFFFFFu : 0u;
    uint fin_mag = nz_z & (((149u - lz) << 23u) | ((z << (lz - 8u)) & 0x007FFFFFu));
    return sign | ((mag_hi == 0x7F000000u) ? 0x7FC00000u : fin_mag);
}

uint decode_f8e5m2_to_f32_bits_int(uint bval) {
    uint b_hi = (bval & 0xFFu) << 24u;
    uint sign = b_hi & 0x80000000u;
    uint exp_hi = b_hi & 0x7C000000u;
    uint exp = (bval >> 2u) & 0x1Fu;
    uint mant = bval & 3u;
    uint sh = (3u - mant) >> 1u;
    uint nz_m = (mant != 0u) ? 0xFFFFFFFFu : 0u;
    uint sub_mag = nz_m & (((112u - sh) << 23u) | (((mant << sh) << 22u) & 0x00400000u));
    uint norm_mag = ((exp + 112u) << 23u) | (mant << 21u);
    uint inf_nan_mag = 0x7F800000u | (nz_m & 0x00400000u) | (mant << 21u);
    return sign | ((exp_hi == 0u) ? sub_mag : ((exp_hi == 0x7C000000u) ? inf_nan_mag : norm_mag));
}

uint decode_ue4m3_to_f32_bits_int(uint bval) {
    return decode_f8e4m3_to_f32_bits_int(bval & 0x7Fu);
}

uint decode_e8m0_to_f32_bits_int(uint bval) {
    uint shifted = (bval & 0xFFu) << 23u;
    uint b = bval & 0xFFu;
    if (b == 0u) return 0x00400000u;
    if (b == 0xFFu) return 0x7FC00000u;
    return shifted;
}

uint decode_nf4_exact_to_f32_bits_int(uint nib) {
    uint idx = nib & 0xFu;
    uint p01 = ((idx & 1u) == 0u) ? 0xBF800000u : 0xBF3239B1u;
    uint p23 = ((idx & 1u) == 0u) ? 0xBF066B30u : 0xBECA32A0u;
    uint p45 = ((idx & 1u) == 0u) ? 0xBE91A24Du : 0xBE3D353Fu;
    uint p67 = ((idx & 1u) == 0u) ? 0xBDBA7871u : 0x00000000u;
    uint p89 = ((idx & 1u) == 0u) ? 0x3DA2FAFFu : 0x3E24CAE3u;
    uint pab = ((idx & 1u) == 0u) ? 0x3E7C04DDu : 0x3EAD033Au;
    uint pcd = ((idx & 1u) == 0u) ? 0x3EE1A4B8u : 0x3F1007ABu;
    uint pef = ((idx & 1u) == 0u) ? 0x3F3913B3u : 0x3F800000u;
    uint q0 = ((idx & 2u) == 0u) ? p01 : p23;
    uint q1 = ((idx & 2u) == 0u) ? p45 : p67;
    uint q2 = ((idx & 2u) == 0u) ? p89 : pab;
    uint q3 = ((idx & 2u) == 0u) ? pcd : pef;
    uint r0 = ((idx & 4u) == 0u) ? q0 : q1;
    uint r1 = ((idx & 4u) == 0u) ? q2 : q3;
    return ((idx & 8u) == 0u) ? r0 : r1;
}

int decode_nf4_q16_level_i32(uint idx) {
    uint u = idx & 0xFu;
    uint pos_i = (u < 8u) ? (7u - u) : (u - 8u);
    uint packed = (pos_i < 4u)
        ? (0x291D1106u >> (pos_i * 8u))
        : (0x775A4637u >> ((pos_i - 4u) * 8u));
    int mag = int(packed & 0xFFu);
    return (u < 8u) ? -mag : mag;
}

uint raw32_bits_to_f32_bits_by_dtype_int(uint raw, uint dt) {
    if (dt == LSI4_GPU_DTYPE_BF16) return bf16_to_f32_bits_int(raw & 0xFFFFu);
    if (dt == LSI4_GPU_DTYPE_F16) return f16_to_f32_bits_int(raw & 0xFFFFu);
    if (dt == LSI4_GPU_DTYPE_F32) return raw;
    return (dt == LSI4_GPU_DTYPE_F8_E5M2)
        ? decode_f8e5m2_to_f32_bits_int(raw & 0xFFu)
        : decode_f8e4m3_to_f32_bits_int(raw & 0xFFu);
}

// ============================================================================
// 5. Pure-Integer Activation Unpacking & 26-Bit Barrel-Shift Slicer
// ============================================================================

struct ActDyadicElem {
    uint sign;
    uint sig24;
    int exp_top;
    uint nonfin;
};

ActDyadicElem act_dyadic_zero() {
    return ActDyadicElem(0u, 0u, 0, 0u);
}

ActDyadicElem unpack_f32_bits_to_dyadic_int(uint u) {
    uint s = u >> 31u;
    uint mag = u & 0x7FFFFFFFu;
    uint e = mag >> 23u;
    uint m = mag & 0x007FFFFFu;
    uint lz = clz32_u32(m | 1u) - 8u;
    bool is_nonfin = (e == 0xFFu);
    bool is_zero = (mag == 0u);
    uint sig24 = (is_nonfin || is_zero) ? 0u : ((e == 0u) ? (m << lz) : (0x00800000u | m));
    int et = (is_nonfin || is_zero) ? 0 : ((e == 0u) ? (-126 - int(lz)) : (int(e) - 127));
    return ActDyadicElem((sig24 != 0u) ? s : 0u, sig24, et, is_nonfin ? 1u : 0u);
}

ActDyadicElem unpack_word_to_dyadic_int(uint raw_word, uint sub_idx, uint act_dtype) {
    ActDyadicElem o = act_dyadic_zero();
    if (act_dtype == LSI4_GPU_DTYPE_BF16) {
        uint h = (raw_word >> ((sub_idx & 1u) << 4u)) & 0xFFFFu;
        uint s = (h >> 15u) & 1u;
        uint e = (h >> 7u) & 0xFFu;
        uint m = h & 0x7Fu;
        if (e == 0xFFu) {
            o.nonfin = 1u;
        } else if (e != 0u) {
            o.sign = s;
            o.sig24 = (0x80u | m) << 16u;
            o.exp_top = int(e) - 127;
        } else if (m != 0u) {
            uint lz = clz32_u32(m) - 24u;
            o.sign = s;
            o.sig24 = (m << lz) << 16u;
            o.exp_top = -126 - int(lz);
        }
        return o;
    }
    if (act_dtype == LSI4_GPU_DTYPE_F16) {
        uint h = (raw_word >> ((sub_idx & 1u) << 4u)) & 0xFFFFu;
        uint s = (h >> 15u) & 1u;
        uint e = (h >> 10u) & 0x1Fu;
        uint m = h & 0x3FFu;
        if (e == 31u) {
            o.nonfin = 1u;
        } else if (e != 0u) {
            o.sign = s;
            o.sig24 = (0x400u | m) << 13u;
            o.exp_top = int(e) - 15;
        } else if (m != 0u) {
            uint lz = clz32_u32(m) - 21u;
            o.sign = s;
            o.sig24 = (m << lz) << 13u;
            o.exp_top = -14 - int(lz);
        }
        return o;
    }
    if (act_dtype == LSI4_GPU_DTYPE_F32) {
        return unpack_f32_bits_to_dyadic_int(raw_word);
    }
    if (act_dtype == LSI4_GPU_DTYPE_F8_E4M3 || act_dtype == LSI4_GPU_DTYPE_UE4M3) {
        uint b = (raw_word >> ((sub_idx & 3u) << 3u)) & 0xFFu;
        uint mag7 = b & 0x7Fu;
        uint e = mag7 >> 3u;
        uint m = mag7 & 7u;
        if (mag7 == 0x7Fu) {
            o.nonfin = 1u;
        } else if (e != 0u) {
            o.sign = (act_dtype == LSI4_GPU_DTYPE_UE4M3) ? 0u : ((b >> 7u) & 1u);
            o.sig24 = (8u | m) << 20u;
            o.exp_top = int(e) - 7;
        } else if (m != 0u) {
            uint lz = clz32_u32(m) - 28u;
            o.sign = (act_dtype == LSI4_GPU_DTYPE_UE4M3) ? 0u : ((b >> 7u) & 1u);
            o.sig24 = (m << lz) << 20u;
            o.exp_top = -6 - int(lz);
        }
        return o;
    }
    if (act_dtype == LSI4_GPU_DTYPE_F8_E5M2) {
        uint b = (raw_word >> ((sub_idx & 3u) << 3u)) & 0xFFu;
        uint s = (b >> 7u) & 1u;
        uint e = (b >> 2u) & 0x1Fu;
        uint m = b & 3u;
        if (e == 31u) {
            o.nonfin = 1u;
        } else if (e != 0u) {
            o.sign = s;
            o.sig24 = (4u | m) << 21u;
            o.exp_top = int(e) - 15;
        } else if (m != 0u) {
            uint lz = clz32_u32(m) - 29u;
            o.sign = s;
            o.sig24 = (m << lz) << 21u;
            o.exp_top = -14 - int(lz);
        }
        return o;
    }
    bool is8 = (act_dtype == LSI4_GPU_DTYPE_I8 || act_dtype == LSI4_GPU_DTYPE_U8);
    int vi = 0;
    int e_off = 0;
    if (is8) {
        uint b = (raw_word >> ((sub_idx & 3u) << 3u)) & 0xFFu;
        vi = (act_dtype == LSI4_GPU_DTYPE_I8) ? sign_extend_i8(b) : int(b);
    } else {
        uint nib = (raw_word >> ((sub_idx & 7u) << 2u)) & 0xFu;
        if (act_dtype == LSI4_GPU_DTYPE_NVFP4) {
            vi = decode_e2m1_twice_i32(nib);
            e_off = -1;
        } else if (act_dtype == LSI4_GPU_DTYPE_I4_PACKED) {
            vi = sign_extend_i4(nib);
        } else {
            vi = int(nib);
        }
    }
    if (vi != 0) {
        o.sign = (vi < 0) ? 1u : 0u;
        uint mag = u32_abs_i32(vi);
        uint lz = clz32_u32(mag);
        o.sig24 = mag << (lz - 8u);
        o.exp_top = (31 - int(lz)) + e_off;
    }
    return o;
}

ActDyadicElem scale_act_dyadic_elem_int(ActDyadicElem el, uint scale_bits) {
    if (scale_bits == 0x3F800000u) {
        return el;
    }
    uint s_mag = scale_bits & 0x7FFFFFFFu;
    uint s_sgn = (scale_bits >> 31u) & 1u;
    if (el.nonfin != 0u || s_mag >= 0x7F800000u) {
        el.nonfin = 1u;
        el.sig24 = 0u;
        el.exp_top = 0;
        return el;
    }
    if (el.sig24 == 0u || s_mag == 0u) {
        return act_dyadic_zero();
    }
    uint s_eraw = s_mag >> 23u;
    uint s_frac = s_mag & 0x007FFFFFu;
    uint s_sig24 = 0u;
    int s_etop = 0;
    if (s_eraw == 0u) {
        uint lz = clz32_u32(s_frac) - 8u;
        s_sig24 = s_frac << lz;
        s_etop = -126 - int(lz);
    } else {
        s_sig24 = 0x00800000u | s_frac;
        s_etop = int(s_eraw) - 127;
    }
    Lsi4U64 prod48 = lsi4_u64_mul_u32_u32(el.sig24, s_sig24);
    uint hi_bit = lsi4_u64_lo32(lsi4_u64_shr(prod48, 47u)) & 1u;
    uint shr = 23u + hi_bit;
    Lsi4U64 qf = lsi4_u64_shr(prod48, shr);
    Lsi4U64 rem_mask = lsi4_u64_sub(lsi4_u64_shl(lsi4_u64_one(), shr), lsi4_u64_one());
    Lsi4U64 rem = lsi4_u64_and(prod48, rem_mask);
    Lsi4U64 half_v = lsi4_u64_shl(lsi4_u64_one(), shr - 1u);
    bool qf_odd = (lsi4_u64_lo32(qf) & 1u) != 0u;
    uint q = lsi4_u64_lo32(qf) + ((lsi4_u64_gt(rem, half_v) || (lsi4_u64_eq(rem, half_v) && qf_odd)) ? 1u : 0u);
    int etop = el.exp_top + s_etop + int(hi_bit);
    if (q >= (1u << 24u)) {
        q >>= 1u;
        etop += 1;
    }
    el.sign ^= s_sgn;
    el.sig24 = q;
    el.exp_top = etop;
    return el;
}

int min_subnormal_quantum_exp_for_dtype(uint act_dtype) {
    if (act_dtype == LSI4_GPU_DTYPE_BF16) return -133;
    if (act_dtype == LSI4_GPU_DTYPE_F16) return -24;
    if (act_dtype == LSI4_GPU_DTYPE_F8_E4M3 || act_dtype == LSI4_GPU_DTYPE_UE4M3) return -9;
    if (act_dtype == LSI4_GPU_DTYPE_F8_E5M2) return -16;
    if (act_dtype == LSI4_GPU_DTYPE_NVFP4) return -1;
    if (act_dtype == LSI4_GPU_DTYPE_I8 || act_dtype == LSI4_GPU_DTYPE_U8
        || act_dtype == LSI4_GPU_DTYPE_I4_PACKED || act_dtype == LSI4_GPU_DTYPE_U4_PACKED) return 0;
    return -149;
}

int barrel_slice_sig26_rne_int(uint sign, uint sig26, int exp_top, int exp_x) {
    if (sig26 == 0u) {
        return 0;
    }
    int total_shr = (25 - exp_top) + exp_x;
    uint q_mag = 0u;
    if (total_shr <= 0) {
        q_mag = sig26 << uint(-total_shr);
    } else if (total_shr < 27) {
        uint s = uint(total_shr);
        uint qf = sig26 >> s;
        uint rem = sig26 & ((1u << s) - 1u);
        uint half_v = 1u << (s - 1u);
        q_mag = qf + ((rem > half_v || (rem == half_v && ((qf & 1u) != 0u))) ? 1u : 0u);
    }
    return (sign != 0u) ? -int(q_mag) : int(q_mag);
}

int round_ieee_f32_bits_to_i32_rne_int(uint bits) {
    uint smask = uint(int(bits) >> 31);
    uint mag = bits & 0x7FFFFFFFu;
    uint exp_c = min(max(mag >> 23u, 125u), 150u);
    uint s_clamp = 151u - exp_c;
    uint sig25 = 0x01000000u | ((mag & 0x007FFFFFu) << 1u);
    uint bias = ((1u << (s_clamp - 1u)) - 1u) + ((sig25 >> s_clamp) & 1u);
    uint q = (sig25 + bias) >> s_clamp;
    return int((q ^ smask) - smask);
}

#endif // LSI4_GPU_VULKAN_INTEGER_FLOAT_BIJECTIONS_GLSL
