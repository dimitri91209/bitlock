// SPDX-License-Identifier: Apache-2.0
// Single-Definition Exact [16 x 64] Tile Decoder for FormatId::GptqInt4SplitThreeBitCore
//   - Reconstructs exact signed int8 weights w = q - zp in [-16..+14] from Buffer 1 (core3) + Buffer 2 (esc3)
//   - Preloads all per-lane escape words (<= 4 u32) ONCE before the q = 0..7 loop -> 0 VMEM loads in inner loop!
//   - Pure integer (0 OpTypeFloat, 0 Int64, 0 u128), subgroup-agnostic across S in {8, 16, 32, 64}
//
// Used by: gemm_gptq_int4_verify_coop.comp, gemm_gptq_int4_verify_sdot.comp, gemm_gptq_int4_verify_swar.comp
// Calls:   gptq_int4_split_core_abi.glsl
#ifndef NEXTGEN_GPTQ_INT4_TILE_DECODE_GLSL
#define NEXTGEN_GPTQ_INT4_TILE_DECODE_GLSL

// Exact 4-byte SWAR escape mask: bit (8*b) is 1 iff q3_b in {0, 7} (i.e. b0 == b1 == b2).
uint quad_escape_mask(uint q3_quad) {
    return (~(q3_quad ^ (q3_quad >> 1u))) & (~((q3_quad >> 1u) ^ (q3_quad >> 2u))) & 0x01010101u;
}

// Count total escapes across all 32 weights owned by one logical lane (w0, w1, w2).
uint count_lane32_escapes(uint w0, uint w1, uint w2) {
    uint total = 0u;
    [[unroll]] for (uint s = 0u; s < 4u; ++s) {
        uint q3_lo = ((w0 >> (s << 1u)) & 0x03030303u) | (((w2 >> s) & 0x01010101u) << 2u);
        uint q3_hi = ((w1 >> (s << 1u)) & 0x03030303u) | (((w2 >> (s + 4u)) & 0x01010101u) << 2u);
        total += uint(bitCount(quad_escape_mask(q3_lo))) + uint(bitCount(quad_escape_mask(q3_hi)));
    }
    return total;
}

// Preload all escape stream u32 words needed by one lane's 32 weights (<= 4 words, 0 VMEM loads in q=0..7 loop).
uvec4 preload_lane_esc_words(uint esc_stream_base, uint bit_cursor, uint lane_esc) {
    uint w_base = bit_cursor >> 5u;
    uint total_bits = (bit_cursor & 31u) + lane_esc * 3u;
    uvec4 ew = uvec4(0u);
    if (lane_esc > 0u) {
        ew.x = secondary_weight_buf.data[esc_stream_base + w_base];
        if (total_bits > 32u) ew.y = secondary_weight_buf.data[esc_stream_base + w_base + 1u];
        if (total_bits > 64u) ew.z = secondary_weight_buf.data[esc_stream_base + w_base + 2u];
        if (total_bits > 96u) ew.w = secondary_weight_buf.data[esc_stream_base + w_base + 3u];
    }
    return ew;
}

// Reconstruct one exact packed4x8 signed int8 quad (w = q - zp) from q3_quad using preloaded ew (0 VMEM loads!).
uint decode_quad_exact_s8_preloaded(
    uint q3_quad,
    uint zp_packed,
    int  zp,
    uvec4 ew,
    inout uint rel_bit
) {
    // Non-escaped SWAR base in 3 instructions (0 cross-byte borrow since q3 + 0x84 - zp in [117..138]):
    uint out_packed = ((q3_quad + 0x84848484u) - zp_packed) ^ 0x80808080u;
    uint esc_m = quad_escape_mask(q3_quad);
    while (esc_m != 0u) {
        uint bit_pos = uint(findLSB(esc_m));
        esc_m &= (esc_m - 1u);
        uint q3 = (q3_quad >> bit_pos) & 7u;
        uint wi = rel_bit >> 5u;
        uint bi = rel_bit & 31u;
        uint lo = (wi == 0u) ? ew.x : ((wi == 1u) ? ew.y : ((wi == 2u) ? ew.z : ew.w));
        uint hi = (wi == 0u) ? ew.y : ((wi == 1u) ? ew.z : ew.w);
        uint esc3 = read_3bits_from_pair(lo, hi, bi);
        rel_bit += 3u;
        uint q4 = (q3 == 0u) ? (4u - esc3) : (11u + esc3);
        uint byte_val = uint(int(q4) - zp) & 0xFFu;
        out_packed = (out_packed & ~(0xFFu << bit_pos)) | (byte_val << bit_pos);
    }
    return out_packed;
}

#ifndef NEXTGEN_EXACT_KULISCH_DYNAMIC_GLSL
// Exact IEEE-754 merge of one deep or non-finite activation element (`raw16` BF16/FP16) times
// `weight_s8 * scale_m11 * 2^scale_exp2` into `acc` (`0` OpTypeFloat, handles `±Inf`, `NaN`, `0*Inf->NaN`).
void gptq_merge_deep_or_nonfinite_i64(
    int weight_s8,
    int scale_m11,
    int scale_exp2,
    uint raw16,
    bool is_fp16_act,
    inout StickyAccI64 acc
) {
    bool is_nf = is_fp16_act
        ? (((raw16 >> 10u) & 0x1Fu) == 31u)
        : (((raw16 >> 7u) & 0xFFu) == 255u);
    if (is_nf) {
        bool is_nan = is_fp16_act ? ((raw16 & 0x3FFu) != 0u) : ((raw16 & 0x7Fu) != 0u);
        if (is_nan || weight_s8 == 0 || scale_m11 == 0) {
            acc.flags |= STICKY64_FLAG_NAN;
        } else {
            uint neg = (uint(weight_s8 < 0) ^ uint(scale_m11 < 0) ^ ((raw16 >> 15u) & 1u)) & 1u;
            uint opp = (neg != 0u) ? STICKY64_FLAG_POS_INF : STICKY64_FLAG_NEG_INF;
            if ((acc.flags & opp) != 0u) {
                acc.flags |= STICKY64_FLAG_NAN;
            } else if (neg != 0u) {
                acc.flags |= (STICKY64_FLAG_NEG_INF | STICKY64_FLAG_SIGN);
            } else {
                acc.flags = (acc.flags & ~STICKY64_FLAG_SIGN) | STICKY64_FLAG_POS_INF;
            }
        }
        return;
    }
    int act_mant, act_exp2;
    decode_act16_signed_exact(raw16, is_fp16_act, act_mant, act_exp2);
    int deep_term = weight_s8 * act_mant * scale_m11;
    if (deep_term != 0) {
        acc = sticky_merge_i64(acc, sticky_i64_from_s64(s64_from_i32(deep_term), act_exp2 + scale_exp2));
    }
}
#endif

#endif // NEXTGEN_GPTQ_INT4_TILE_DECODE_GLSL
