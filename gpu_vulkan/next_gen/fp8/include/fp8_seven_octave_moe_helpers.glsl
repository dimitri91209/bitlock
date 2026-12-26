// SPDX-License-Identifier: Apache-2.0
// Shared Exact Pure-Integer FP8 E4M3 Decode & StickyAccI64 Product Helpers for 3D MoE Shaders
//   Used by: gpu_vulkan/next_gen/fp8/moe/moe_gemm_3d_fp8_seven_octave_coop.comp,
//            gpu_vulkan/next_gen/fp8/include/fp8_seven_octave_moe_tier_bc.glsl
//   Calls:   fp8_seven_octave_abi.glsl, sticky_i64_uvec2.glsl
//   Proofs:  proofs/BitLock/NextGenFp8SevenOctaveSpec.lean
//   Core Rules 2, 4, 14: single-definition exact helpers, 0 OpTypeFloat, 0 Int64, 0 u128.
#ifndef NEXTGEN_FP8_SEVEN_OCTAVE_MOE_HELPERS_GLSL
#define NEXTGEN_FP8_SEVEN_OCTAVE_MOE_HELPERS_GLSL

// Reconstruct the raw 8-bit F8_E4M3FN byte at (row_local, col_local) inside tile (t1_base, t2_base).
// Used solely by rare deep-weight overflow and non-finite activation exact fallback paths.
uint fp8_moe_reconstruct_byte_at(
    uint tile_buf1_base,
    uint tile_buf2_base,
    uint row_anchor_exp,
    uint row_local,
    uint col_local,
    uint escape_rank_halfrow
) {
    uint k_half       = col_local >> 5u;
    uint col_in_half  = col_local & 31u;
    uint half_row_idx = (k_half << 4u) + row_local;
    uint nib_word_idx = col_in_half >> 3u;
    uint nib_lane_idx = col_in_half & 7u;
    uint nib_word     = primary_weight_buf.data[
        tile_buf1_base + FP8_BUF1_OFF_NIB4_U32 + (half_row_idx << 2u) + nib_word_idx
    ];
    uint nibble4      = (nib_word >> (nib_lane_idx << 2u)) & 0xFu;
    uint exp_code     = nibble4 >> 1u;
    uint mant_bit2    = nibble4 & 1u;
    uint sign_bit     = (primary_weight_buf.data[tile_buf1_base + FP8_BUF1_OFF_SIGN_U32 + half_row_idx] >> col_in_half) & 1u;
    uint mant_low_w   = secondary_weight_buf.data[tile_buf2_base + FP8_BUF2_OFF_M10_U32 + (half_row_idx << 1u) + (col_in_half >> 4u)];
    uint mant_low2    = (mant_low_w >> ((col_in_half & 15u) << 1u)) & 3u;
    uint mant3        = (mant_bit2 << 2u) | mant_low2;

    uint raw_exp;
    if (exp_code < 7u) {
        raw_exp = row_anchor_exp - exp_code;
    } else {
        uint prior_escapes = 0u;
        [[dont_unroll]] for (uint word_i = 0u; word_i < 4u; ++word_i) {
            uint word  = primary_weight_buf.data[tile_buf1_base + FP8_BUF1_OFF_NIB4_U32 + (half_row_idx << 2u) + word_i];
            uint limit = (word_i < nib_word_idx) ? 8u : ((word_i == nib_word_idx) ? nib_lane_idx : 0u);
            [[dont_unroll]] for (uint slot_i = 0u; slot_i < limit; ++slot_i) {
                if (((word >> (slot_i << 2u)) & 0xEu) == 0xEu) {
                    prior_escapes += 1u;
                }
            }
        }
        uint esc_rank = escape_rank_halfrow + prior_escapes;
        uint esc_word = secondary_weight_buf.data[tile_buf2_base + FP8_BUF2_OFF_ESC_EXP_U32 + (esc_rank >> 3u)];
        raw_exp       = (esc_word >> ((esc_rank & 7u) << 2u)) & 0xFu;
    }
    return (sign_bit << 7u) | (raw_exp << 3u) | mant3;
}

// Merge an exact signed-byte * 2^weight_exp2 times finite BF16 activation product into StickyAccI64.
void fp8_moe_merge_exact_sint8_bf16_product(
    inout StickyAccI64 acc,
    int weight_sint8,
    int weight_exp2,
    uint act_bf16_bits
) {
    uint act_sign, act_sig8, act_nonfin;
    int  act_exp2;
    fp8_decode_bf16_exact(act_bf16_bits, act_sign, act_sig8, act_exp2, act_nonfin);
    if (act_nonfin != 0u || act_sig8 == 0u || weight_sint8 == 0) {
        return;
    }
    int product = weight_sint8 * int(act_sig8);
    if (act_sign != 0u) {
        product = -product;
    }
    acc = sticky_merge_i64(acc, sticky_i64_from_s64(s64_from_i32(product), weight_exp2 + act_exp2));
}

// Merge an exact F8_E4M3FN byte times BF16 activation product (including +/-Inf and NaN) into StickyAccI64.
void fp8_moe_merge_exact_fp8_bf16_product(
    inout StickyAccI64 acc,
    uint fp8_byte,
    uint act_bf16_bits
) {
    uint w_sign, w_sig4, act_sign, act_sig8, act_nonfin;
    int  w_exp2, act_exp2;
    bool w_is_nan;
    fp8_decode_e4m3_exact(fp8_byte, w_sign, w_sig4, w_exp2, w_is_nan);
    fp8_decode_bf16_exact(act_bf16_bits, act_sign, act_sig8, act_exp2, act_nonfin);

    if (w_is_nan || act_nonfin == 2u) {
        acc.flags |= STICKY64_FLAG_NAN;
        return;
    }
    if (act_nonfin == 1u) {
        if (w_sig4 == 0u) {
            acc.flags |= STICKY64_FLAG_NAN;
        } else {
            uint prod_sign = w_sign ^ act_sign;
            uint inf_flag  = (prod_sign != 0u) ? STICKY64_FLAG_NEG_INF : STICKY64_FLAG_POS_INF;
            uint opp_flag  = (prod_sign != 0u) ? STICKY64_FLAG_POS_INF : STICKY64_FLAG_NEG_INF;
            if ((acc.flags & opp_flag) != 0u) {
                acc.flags |= STICKY64_FLAG_NAN;
            } else {
                acc.flags |= inf_flag;
            }
        }
        return;
    }
    if (w_sig4 == 0u || act_sig8 == 0u) {
        return;
    }
    int product = int(w_sig4 * act_sig8);
    if ((w_sign ^ act_sign) != 0u) {
        product = -product;
    }
    acc = sticky_merge_i64(acc, sticky_i64_from_s64(s64_from_i32(product), w_exp2 + act_exp2));
}

// Compute popcount of escape lanes (exp_code == 7) in one packed 8-nibble word.
uint fp8_count_escape_nibbles_in_word(uint nib_word) {
    uint bit3 = (nib_word >> 3u) & 0x11111111u;
    uint bit2 = (nib_word >> 2u) & 0x11111111u;
    uint bit1 = (nib_word >> 1u) & 0x11111111u;
    return uint(bitCount(bit3 & bit2 & bit1));
}

#endif // NEXTGEN_FP8_SEVEN_OCTAVE_MOE_HELPERS_GLSL
