// SPDX-License-Identifier: Apache-2.0
// Dedicated Vulkan 1.3+ / SPIR-V 1.6 ABI & Exact Integer Helpers for Format 9
// (`FormatId::Nvfp4E2M1Delta4Scales = 9`, 0 OpTypeFloat, 0 Int64, 0 u128).
//
// Used by: gpu_vulkan/next_gen/nvfp4/{gemv,gemm,epilogue}/*.comp
// Calls:   common_abi.glsl, sticky_i64_uvec2.glsl (when NEXTGEN_NVFP4_NEED_STICKY64 is defined)
// Proofs:  proofs/BitLock/NextGenNvfp4E2M1Delta4ScalesSpec.lean
#ifndef NEXTGEN_NVFP4_E2M1_DELTA4_SCALES_ABI_GLSL
#define NEXTGEN_NVFP4_E2M1_DELTA4_SCALES_ABI_GLSL

#define NEXTGEN_CUSTOM_PUSH_CONSTANT_BLOCK
#include "common_abi.glsl"

// Dedicated 112 B (28 x u32 <= 128 B) Push Constants for FormatId::Nvfp4E2M1Delta4Scales = 9.
// Zero hijacked slots, zero reserved_pad / reserved_zero.
layout(push_constant) uniform Nvfp4Delta4PushConstants {
    // +0..+12
    uint M;
    uint N;
    uint K;
    uint num_blk64;
    // +16..+28
    uint flags;
    uint split_k_slices;
    uint split_k_tiles_per_slice;
    uint num_experts_or_survivors;
    // +32..+44
    uint buf1_tiles_data_u32;
    uint wide_scale_bitmap_u32;
    uint wide_scale_table_u32;
    uint wide_scale_exception_count;
    // +48..+60
    uint buf2_tiles_data_u32;
    uint weight_global_scale_inv_f32_bits;
    uint act_b1_or_rem_u32;
    uint act_xT_u32;
    // +64..+76
    uint out_row_stride_u32;
    uint bias_word_offset;
    uint activation_pair_index;
    uint moe_expert_desc_u32;
    // +80..+92
    uint num_m_tiles;
    uint recip_num_blk64_mul;
    uint recip_num_blk64_shift;
    uint nvfp4_header_flags;
    // +96..+108
    uint funnel_norms_word_off;
    uint aux_word_offset;
    uint token_offset;
    uint group_k_blocks;
} pc;

uint pc_out_dtype()       { return flags_out_dtype(pc.flags); }
uint pc_act_dtype()       { return flags_act_dtype(pc.flags); }
uint pc_format_id()       { return flags_format_id(pc.flags); }
uint pc_act_layout_mode() { return flags_act_layout_mode(pc.flags); }

const uint FMT_NVFP4_E2M1_DELTA4_SCALES = 9u;
const uint NVFP4_BUF1_TILE_STRIDE_U32   = 108u;
const uint NVFP4_BUF2_TILE_STRIDE_U32   = 32u;
const uint NVFP4_FLAG_HAS_WIDE_SCALES   = 1u << 0u;
const uint NVFP4_FLAG_HAS_GLOBAL_SCALE  = 1u << 1u;
const uint NVFP4_FLAG_IS_RAGGED_SHAPE   = 1u << 2u;
// Set on 3D [E, M, K] MoE slabs: `pc.moe_expert_desc_u32` holds the Buffer 1 word offset of the
// per-expert effective direct F32 global scale table (`expert_effective_global_scale[E]`).
const uint NVFP4_FLAG_IS_MOE_3D         = 1u << 3u;
// Set when the source checkpoint stores direct global scale (`modelopt` `weight_scale_2`) rather
// than inverse global scale (`compressed-tensors` `weight_global_scale`).
const uint NVFP4_FLAG_GLOBAL_SCALE_IS_DIRECT = 1u << 4u;

// Decode 4-bit E2M1 nibble in [0..15] to exact signed 2 * E2M1 in [-12, +12].
int nvfp4_decode_e2m1_twice(uint nib) {
    int mag2  = int((0xC8643210u >> ((nib & 7u) << 2u)) & 0xFu);
    int smask = -int((nib >> 3u) & 1u);
    return (mag2 ^ smask) - smask;
}

// Pack 4 E2M1 nibbles (starting at element offset `elem_off` in 0,4,8,12 of a 16-col group)
// into a packed SINT8x4 u32 word holding `2 * E2M1 in [-12, +12]` for OpSDot / SWAR.
uint nvfp4_pack4_e2m1_twice_s8(uint p1a_word, uint p1b_half16, uint p2_half16, uint elem_off) {
    uint packed = 0u;
    [[unroll]] for (uint lane = 0u; lane < 4u; ++lane) {
        uint idx  = elem_off + lane;
        uint p1a  = (p1a_word >> (idx << 1u)) & 3u;
        uint p1b  = (p1b_half16 >> idx) & 1u;
        uint p2   = (p2_half16 >> idx) & 1u;
        uint nib  = (p1a << 2u) | (p1b << 1u) | p2;
        int  val  = nvfp4_decode_e2m1_twice(nib);
        packed   |= (uint(val) & 0xFFu) << (lane << 3u);
    }
    return packed;
}

// Decode 3-bit Draft `(p1a = (s,e1), p1b = e0)` into `4 * E2M1_draft in {±1, ±5, ±10, ±20}`
// and pack 4 consecutive elements into a packed SINT8x4 u32 word.
uint nvfp4_pack4_e2m1_draft_quad_s8(uint p1a_word, uint p1b_half16, uint elem_off) {
    uint packed = 0u;
    [[unroll]] for (uint lane = 0u; lane < 4u; ++lane) {
        uint idx  = elem_off + lane;
        uint p1a  = (p1a_word >> (idx << 1u)) & 3u;
        uint p1b  = (p1b_half16 >> idx) & 1u;
        uint e2   = ((p1a & 1u) << 1u) | p1b;
        int  mag4 = int((0x140A0501u >> (e2 << 3u)) & 0xFFu);
        int  sm   = -int(p1a >> 1u);
        int  val  = (mag4 ^ sm) - sm;
        packed   |= (uint(val) & 0xFFu) << (lane << 3u);
    }
    return packed;
}

// Portable Core-1.3 pure-integer SWAR signed 4x8-bit dot product (0 OpSDot dependency).
int nvfp4_swar_sdot4(uint a_s8x4, uint b_s8x4) {
    int a0 = bitfieldExtract(int(a_s8x4),  0, 8);
    int a1 = bitfieldExtract(int(a_s8x4),  8, 8);
    int a2 = bitfieldExtract(int(a_s8x4), 16, 8);
    int a3 = bitfieldExtract(int(a_s8x4), 24, 8);
    int b0 = bitfieldExtract(int(b_s8x4),  0, 8);
    int b1 = bitfieldExtract(int(b_s8x4),  8, 8);
    int b2 = bitfieldExtract(int(b_s8x4), 16, 8);
    int b3 = bitfieldExtract(int(b_s8x4), 24, 8);
    return a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}

// Unpack one row's 24-bit compact Delta-4 scale word from Plane 1C (3 words per 4 rows).
uint nvfp4_extract_row_scale24(uint w0, uint w1, uint w2, uint sub_row) {
    if (sub_row == 0u) return w0 & 0x00FFFFFFu;
    if (sub_row == 1u) return (w0 >> 24u) | ((w1 & 0xFFFFu) << 8u);
    if (sub_row == 2u) return (w1 >> 16u) | ((w2 & 0xFFu) << 16u);
    return w2 >> 8u;
}

// Unpack 4 F8_E4M3 scale bytes from a 24-bit Delta-4 compact word into packed u32 (s0|s1<<8|s2<<16|s3<<24).
uint nvfp4_unpack_delta4_to_raw4(uint word24) {
    uint anc = word24 & 0xFu;
    uint out4 = 0u;
    [[unroll]] for (uint grp = 0u; grp < 4u; ++grp) {
        uint code  = (word24 >> (4u + grp * 5u)) & 0x1Fu;
        uint delta = code >> 3u;
        uint mant  = code & 7u;
        uint sbyte = ((anc - delta) << 3u) | mant;
        out4 |= (sbyte << (grp << 3u));
    }
    return out4;
}

// Decode one F8_E4M3 / UE4M3 scale byte into exact (sign_bit, sig4 in 0..15, eff_exp in 1..15)
// such that `scale = (-1)^sign_bit * sig4 * 2^(eff_exp - 10)`.
void nvfp4_decode_f8_e4m3_scale(uint sbyte, out uint sign_bit, out uint sig4, out int eff_exp) {
    sign_bit = (sbyte >> 7u) & 1u;
    uint raw_exp = (sbyte >> 3u) & 0xFu;
    uint mant3   = sbyte & 7u;
    if (raw_exp == 0u) {
        sig4    = mant3;
        eff_exp = 1;
    } else {
        sig4    = 8u | mant3;
        eff_exp = int(raw_exp);
    }
}

#ifdef NEXTGEN_NVFP4_NEED_STICKY64
// Exact pure-integer post-scale of `StickyAccI64` by an IEEE-754 FP32 scalar (`f32_bits`),
// using `umulExtended` (`u64 x u32 -> 62-bit StickyAccI64`, `0` u128 state, full IEEE-754 ±Inf/NaN/0).
StickyAccI64 nvfp4_apply_f32_scale_sticky_i64(StickyAccI64 acc, uint f32_bits) {
    if (f32_bits == 0x3F800000u) return acc;

    uint f_sign   = f32_bits >> 31u;
    uint f_exp    = (f32_bits >> 23u) & 0xFFu;
    uint f_mant   = f32_bits & 0x007FFFFFu;
    uint acc_sign = ((acc.flags & STICKY64_FLAG_NEG_INF) != 0u) ? 1u : (acc.flags & STICKY64_FLAG_SIGN);
    uint out_sign = acc_sign ^ f_sign;

    if ((acc.flags & (STICKY64_FLAG_NAN | STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF)) != 0u
        || f_exp == 0xFFu) {
        if ((acc.flags & STICKY64_FLAG_NAN) != 0u || (f_exp == 0xFFu && f_mant != 0u)) {
            StickyAccI64 r = sticky_i64_zero();
            r.flags = STICKY64_FLAG_NAN;
            return r;
        }
        bool acc_is_zero = ((acc.flags & STICKY64_FLAG_NONZERO) == 0u)
            && ((acc.flags & (STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF)) == 0u);
        bool f_is_zero = (f_exp == 0u && f_mant == 0u);
        if (acc_is_zero || f_is_zero) {
            StickyAccI64 r = sticky_i64_zero();
            r.flags = STICKY64_FLAG_NAN;
            return r;
        }
        StickyAccI64 r = sticky_i64_zero();
        r.flags = (out_sign != 0u) ? (STICKY64_FLAG_NEG_INF | STICKY64_FLAG_SIGN) : STICKY64_FLAG_POS_INF;
        return r;
    }
    if ((acc.flags & STICKY64_FLAG_NONZERO) == 0u || (f_exp | f_mant) == 0u) {
        StickyAccI64 r = sticky_i64_zero();
        r.flags = out_sign;
        return r;
    }
    uint f_sig24 = (f_exp == 0u) ? f_mant : (0x00800000u | f_mant);
    int  f_e2    = (f_exp == 0u) ? -149 : (int(f_exp) - 150);

    // 62-bit mag * 24-bit f_sig24 -> up to 86 bits in (p_hi_u32, p_mid_u32, p_lo_u32)
    uint lo_hi, lo_lo;
    umulExtended(acc.mag.x, f_sig24, lo_hi, lo_lo);
    uint hi_hi, hi_lo;
    umulExtended(acc.mag.y, f_sig24, hi_hi, hi_lo);
    uint c1;
    uint mid = uaddCarry(lo_hi, hi_lo, c1);
    uint top = hi_hi + c1; // <= 24 bits (since acc.mag < 2^62 and f_sig24 < 2^24 -> product < 2^86)

    uvec2 out_mag;
    int   out_exp = acc.exp2 + f_e2;
    if (top != 0u) {
        int  msb_top = findMSB(top); // 0..23
        uint shr     = uint(msb_top + 3); // shift right by (64 + msb_top - 61) = msb_top + 3 in [3..26]
        uint dropped = lo_lo << (32u - shr);
        out_mag.x    = (lo_lo >> shr) | (mid << (32u - shr));
        out_mag.y    = (mid >> shr) | (top << (32u - shr));
        out_mag.x   |= uint(dropped != 0u);
        out_exp     += int(shr);
    } else if ((mid >> 30u) != 0u) {
        uint shr   = ((mid >> 31u) != 0u) ? 2u : 1u;
        uint drop  = lo_lo << (32u - shr);
        out_mag.x  = (lo_lo >> shr) | (mid << (32u - shr));
        out_mag.y  = mid >> shr;
        out_mag.x |= uint(drop != 0u);
        out_exp   += int(shr);
    } else {
        out_mag = uvec2(lo_lo, mid);
    }

    StickyAccI64 res;
    res.mag   = out_mag;
    res.exp2  = out_exp;
    res.flags = ((acc.flags & STICKY64_FLAG_SIGN) ^ f_sign) | STICKY64_FLAG_NONZERO;
    return res;
}

// Convert exact StickyAccI64 to BF16 (u16) via single final IEEE-754 RNE cast.
uint nvfp4_sticky_i64_to_bf16_rne(StickyAccI64 acc) {
    return sticky_i64_to_bf16_rne(acc);
}
#endif // NEXTGEN_NVFP4_NEED_STICKY64

#endif // NEXTGEN_NVFP4_E2M1_DELTA4_SCALES_ABI_GLSL
