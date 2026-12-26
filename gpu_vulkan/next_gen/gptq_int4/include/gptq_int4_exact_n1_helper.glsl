// SPDX-License-Identifier: Apache-2.0
// Single-Definition Exact N=1 64-Col Block Decode & OpSDot Helper for Format 13
// (`FormatId::GptqInt4SplitThreeBitCore`).
//   - Decodes each quad inline right before `dotPacked4x8EXT` and consumes rare `has_deep`
//     columns immediately from the live `w_quad` VGPR (`0` `w_exact[8]` array!).
//   - Pure integer (`0 OpTypeFloat`, `0 Int64`, `0 u128`, `0` Div/Mod).
//
// Used by: gemv_gptq_int4_exact_n1.comp, moe_gemv_3d_gptq_int4_exact_n1.comp
// Calls:   gptq_int4_split_core_abi.glsl, sticky_i64_uvec2.glsl, gptq_int4_tile_decode.glsl
#ifndef NEXTGEN_GPTQ_INT4_EXACT_N1_HELPER_GLSL
#define NEXTGEN_GPTQ_INT4_EXACT_N1_HELPER_GLSL

// Compute one half-row's (32 cols) exact contribution for one 64-col GPTQ block into `lane_acc`.
// Preconditions: `primary_weight_buf`, `secondary_weight_buf`, `activation_buf` are declared
// in the calling `.comp` entrypoint before including this header.
void gptq_exact_n1_accumulate_half_row(
    uint w0,
    uint w1,
    uint w2,
    uint esc_stream_base,
    uint bit_cursor,
    uint lane_esc,
    uint act_base,
    uint act_flags,
    uint half_idx,
    int  scale_m11,
    int  scale_exp2,
    int  zero_point,
    bool is_fp16_act,
    inout StickyAccI64 lane_acc
) {
    uvec4 esc_words = preload_lane_esc_words(esc_stream_base, bit_cursor, lane_esc);
    uint  rel_bit   = bit_cursor & 31u;
    uint  zp_packed = uint(zero_point) * 0x01010101u;

    uint a0_base   = act_base + GPTQ_VERIFY_ACT_OFF_A0_S8 + (half_idx << 3u);
    uint a1_base   = act_base + GPTQ_VERIFY_ACT_OFF_A1_S8 + (half_idx << 3u);
    uint a2_base   = act_base + GPTQ_VERIFY_ACT_OFF_A2_S8 + (half_idx << 3u);
    uint a3_base   = act_base + GPTQ_VERIFY_ACT_OFF_A3_S8 + (half_idx << 3u);
    bool has_a23   = (act_flags & GPTQ_ACT_FLAG_HAS_A23) != 0u;
    bool has_deep  = (act_flags & GPTQ_ACT_FLAG_HAS_DEEP) != 0u;
    uint deep_mask = has_deep
        ? activation_buf.data[act_base + ((half_idx == 0u) ? GPTQ_VERIFY_ACT_OFF_DEEP_LO : GPTQ_VERIFY_ACT_OFF_DEEP_HI)]
        : 0u;

    int dot_a0 = 0;
    int dot_a1 = 0;
    int dot_a2 = 0;
    int dot_a3 = 0;
    [[dont_unroll]] for (uint quad_idx = 0u; quad_idx < 8u; ++quad_idx) {
        uint src_w   = (quad_idx < 4u) ? w0 : w1;
        uint shift_s = quad_idx & 3u;
        uint q3_quad = ((src_w >> (shift_s << 1u)) & 0x03030303u) | (((w2 >> quad_idx) & 0x01010101u) << 2u);
        uint w_quad  = decode_quad_exact_s8_preloaded(q3_quad, zp_packed, zero_point, esc_words, rel_bit);

        dot_a0 += dotPacked4x8EXT(int(w_quad), int(activation_buf.data[a0_base + quad_idx]));
        dot_a1 += dotPacked4x8EXT(int(w_quad), int(activation_buf.data[a1_base + quad_idx]));
        if (has_a23) {
            dot_a2 += dotPacked4x8EXT(int(w_quad), int(activation_buf.data[a2_base + quad_idx]));
            dot_a3 += dotPacked4x8EXT(int(w_quad), int(activation_buf.data[a3_base + quad_idx]));
        }

        // Consume any rare delta >= 14 deep activations immediately from live `w_quad` (0 array!).
        uint quad_deep = (deep_mask >> (quad_idx << 2u)) & 0xFu;
        [[dont_unroll]] while (quad_deep != 0u) {
            uint byte_idx = uint(findLSB(quad_deep));
            quad_deep &= (quad_deep - 1u);
            uint col_in_blk = (half_idx << 5u) + (quad_idx << 2u) + byte_idx;
            int  weight_s8  = bitfieldExtract(int(w_quad), int(byte_idx << 3u), 8);
            uint raw_word   = activation_buf.data[act_base + GPTQ_VERIFY_ACT_OFF_DEEP_BF16 + (col_in_blk >> 1u)];
            uint raw16      = (raw_word >> ((col_in_blk & 1u) << 4u)) & 0xFFFFu;
            gptq_merge_deep_or_nonfinite_i64(weight_s8, scale_m11, scale_exp2, raw16, is_fp16_act, lane_acc);
        }
    }

    int act_exp  = int(activation_buf.data[act_base + GPTQ_VERIFY_ACT_OFF_EXP]);
    int dot_01   = (dot_a0 << 7) + dot_a1;
    int dot_all  = has_a23 ? ((dot_01 << (is_fp16_act ? 4u : 7u)) + (dot_a2 << 7) + dot_a3) : dot_01;
    int exp_bias = is_fp16_act ? (has_a23 ? -32 : -28) : (has_a23 ? -147 : -140);
    if (dot_all != 0) {
        uvec2 prod64 = s64_mul_i32_i32(dot_all, scale_m11);
        lane_acc = sticky_merge_i64(lane_acc, sticky_i64_from_s64(prod64, (act_exp + exp_bias) + scale_exp2));
    }
}

#endif // NEXTGEN_GPTQ_INT4_EXACT_N1_HELPER_GLSL
