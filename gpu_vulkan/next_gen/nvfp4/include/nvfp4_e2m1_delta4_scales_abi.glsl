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
// Canonical 16-bit NVFP4 CoopMat slice-accumulator metadata packers (`10`-bit biased exp2 +
// `5`-bit low flags + `1`-bit DIRTY flag; backed by Lean `meta16_13_dirty_and_nvfp4_meta16_dirty_sound`
// and `tracked_meta16_err_enc_upper_bound_sound`).
// Used by: gpu_vulkan/next_gen/nvfp4/tier_a_coopmat/{gemm,moe}/*.comp (Core Rule 2).
uint nvfp4_pack_slice_meta16_tracked(int exp2_val, uint flags_val, inout uint tracked_max_err_enc) {
    if ((flags_val & STICKY64_FLAG_DIRTY) != 0u) {
        uint slot_err_enc = (flags_val >> STICKY64_ERR_EXP_SHIFT) & STICKY64_EXP_MASK;
        tracked_max_err_enc = max(tracked_max_err_enc, (slot_err_enc != 0u) ? slot_err_enc : 1023u);
    }
    uint biased_exp2 = uint(exp2_val + 512) & 0x03FFu;
    uint low_flags   = (flags_val & 0x1Fu) << 10u;
    uint dirty_bit   = ((flags_val & STICKY64_FLAG_DIRTY) != 0u) ? 0x8000u : 0u;
    return biased_exp2 | low_flags | dirty_bit;
}

uint nvfp4_unpack_slice_meta16_flags_tracked(uint packed_meta16, uint tracked_max_err_enc) {
    uint low_flags = (packed_meta16 >> 10u) & 0x1Fu;
    if ((packed_meta16 & 0x8000u) == 0u) {
        return low_flags;
    }
    uint eff_err_enc = (tracked_max_err_enc != 0u) ? tracked_max_err_enc : 1023u;
    return low_flags | STICKY64_FLAG_DIRTY | (eff_err_enc << STICKY64_ERR_EXP_SHIFT);
}

int nvfp4_unpack_slice_meta16_exp2(uint packed_meta16) {
    return int(packed_meta16 & 0x03FFu) - 512;
}

// Exact pure-integer post-scale of `StickyAccI64` by an IEEE-754 FP32 scalar (`f32_bits`),
// using `umulExtended` (`u64 x u32 -> 62-bit StickyAccI64`, `0` u128 state, full IEEE-754 ±Inf/NaN/0).
StickyAccI64 nvfp4_apply_f32_scale_sticky_i64(StickyAccI64 acc, uint f32_bits) {
    if (f32_bits == 0x3F800000u) return acc;

    uint scale_sign = f32_bits >> 31u;
    uint scale_exp  = (f32_bits >> 23u) & 0xFFu;
    uint scale_mant = f32_bits & 0x007FFFFFu;
    uint acc_sign   = ((acc.flags & STICKY64_FLAG_NEG_INF) != 0u) ? 1u : (acc.flags & STICKY64_FLAG_SIGN);
    uint out_sign   = acc_sign ^ scale_sign;

    bool acc_is_nonfin = (acc.flags & (STICKY64_FLAG_NAN | STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF)) != 0u;
    if (acc_is_nonfin || scale_exp == 0xFFu) {
        if ((acc.flags & STICKY64_FLAG_NAN) != 0u || (scale_exp == 0xFFu && scale_mant != 0u)) {
            StickyAccI64 nan_acc = sticky_i64_zero();
            nan_acc.flags = STICKY64_FLAG_NAN;
            return nan_acc;
        }
        // Bug S4b: +/-Inf scale * finite DIRTY accumulator must force cold 640-bit Kulisch
        // because the true pre-rounded sum may be zero (0 * Inf -> NaN) or opposite-signed.
        if (scale_exp == 0xFFu && !acc_is_nonfin && (acc.flags & STICKY64_FLAG_DIRTY) != 0u) {
            StickyAccI64 cold_acc = sticky_i64_zero();
            cold_acc.flags = out_sign | STICKY64_FORCE_COLD_FLAGS;
            return cold_acc;
        }
        bool acc_is_zero   = ((acc.flags & STICKY64_FLAG_NONZERO) == 0u) && !acc_is_nonfin;
        bool scale_is_zero = (scale_exp == 0u && scale_mant == 0u);
        if (acc_is_zero || scale_is_zero) {
            StickyAccI64 nan_acc = sticky_i64_zero();
            nan_acc.flags = STICKY64_FLAG_NAN;
            return nan_acc;
        }
        StickyAccI64 inf_acc = sticky_i64_zero();
        inf_acc.flags = (out_sign != 0u) ? (STICKY64_FLAG_NEG_INF | STICKY64_FLAG_SIGN) : STICKY64_FLAG_POS_INF;
        return inf_acc;
    }
    // Exact +/-0.0 scale * finite accumulator -> clean zero (all RNE outputs canonicalize zero).
    if ((scale_exp | scale_mant) == 0u) {
        StickyAccI64 zero_acc = sticky_i64_zero();
        zero_acc.flags = out_sign;
        return zero_acc;
    }
    // Bug S4a: finite non-zero scale * dirty zero must preserve DIRTY + force-cold flags.
    if ((acc.flags & STICKY64_FLAG_NONZERO) == 0u) {
        StickyAccI64 zero_acc = sticky_i64_zero();
        zero_acc.flags = ((acc.flags & STICKY64_FLAG_DIRTY) != 0u)
            ? (out_sign | STICKY64_FORCE_COLD_FLAGS)
            : out_sign;
        return zero_acc;
    }
    uint scale_sig24 = (scale_exp == 0u) ? scale_mant : (0x00800000u | scale_mant);
    int  scale_exp2  = (scale_exp == 0u) ? -149 : (int(scale_exp) - 150);

    // 62-bit mag * 24-bit scale_sig24 -> up to 86 bits in (top_word, mid_word, low_lo)
    uint low_hi, low_lo;
    umulExtended(acc.mag.x, scale_sig24, low_hi, low_lo);
    uint high_hi, high_lo;
    umulExtended(acc.mag.y, scale_sig24, high_hi, high_lo);
    uint carry_mid;
    uint mid_word = uaddCarry(low_hi, high_lo, carry_mid);
    uint top_word = high_hi + carry_mid; // <= 24 bits (acc.mag < 2^62, scale_sig24 < 2^24 -> product < 2^86)

    uvec2 out_mag;
    int   out_exp = acc.exp2 + scale_exp2;
    bool  dropped_nz = false;
    if (top_word != 0u) {
        int  msb_top = findMSB(top_word); // 0..23
        uint shift_bits = uint(msb_top + 3); // shift right by (64 + msb_top - 61) in [3..26]
        uint dropped = low_lo << (32u - shift_bits);
        dropped_nz   = (dropped != 0u);
        out_mag.x    = (low_lo >> shift_bits) | (mid_word << (32u - shift_bits));
        out_mag.y    = (mid_word >> shift_bits) | (top_word << (32u - shift_bits));
        out_mag.x   |= uint(dropped_nz);
        out_exp     += int(shift_bits);
    } else if ((mid_word >> 30u) != 0u) {
        uint shift_bits = ((mid_word >> 31u) != 0u) ? 2u : 1u;
        uint dropped    = low_lo << (32u - shift_bits);
        dropped_nz = (dropped != 0u);
        out_mag.x  = (low_lo >> shift_bits) | (mid_word << (32u - shift_bits));
        out_mag.y  = mid_word >> shift_bits;
        out_mag.x |= uint(dropped_nz);
        out_exp   += int(shift_bits);
    } else {
        out_mag = uvec2(low_lo, mid_word);
    }

    uint old_err_enc = (acc.flags >> STICKY64_ERR_EXP_SHIFT) & STICKY64_EXP_MASK;
    uint dirty_flag  = acc.flags & STICKY64_FLAG_DIRTY;
    uint new_err_enc = (old_err_enc == 0u || old_err_enc == 1023u)
        ? old_err_enc
        : sticky64_encode_exp(sticky64_decode_exp(old_err_enc) + scale_exp2 + 24);
    if (dropped_nz) {
        dirty_flag  = STICKY64_FLAG_DIRTY;
        new_err_enc = max(new_err_enc, sticky64_encode_exp(out_exp));
    }

    StickyAccI64 scaled_acc;
    scaled_acc.mag   = out_mag;
    scaled_acc.exp2  = out_exp;
    scaled_acc.flags = ((acc.flags & STICKY64_FLAG_SIGN) ^ scale_sign) | STICKY64_FLAG_NONZERO
                     | dirty_flag
                     | (new_err_enc << STICKY64_ERR_EXP_SHIFT);
    return scaled_acc;
}

// Convert exact StickyAccI64 to BF16 (u16) via single final IEEE-754 RNE cast.
uint nvfp4_sticky_i64_to_bf16_rne(StickyAccI64 acc) {
    return sticky_i64_to_bf16_rne(acc);
}
#endif // NEXTGEN_NVFP4_NEED_STICKY64

#endif // NEXTGEN_NVFP4_E2M1_DELTA4_SCALES_ABI_GLSL
