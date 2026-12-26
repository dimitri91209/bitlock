// SPDX-License-Identifier: Apache-2.0
// Single-Definition Unbiased Draft q3 Decode & OpSDot Helper for Format 13
// (`FormatId::GptqInt4SplitThreeBitCore`).
//   - Reads ONLY Buffer 1 (`core3_tiles` + `scales_fp16` + optional `qzeros`).
//   - Unbiased SWAR draft map: q3_adj = q3 + 1 + (q3==7) - (q3==0) in [0..9].
//   - Pure 32-bit integer inner dot (`0 i64`, `0 u128`, `0 OpTypeFloat`).
//
// Used by: moe_gemv_3d_gptq_int4_draft_n1.comp
// Calls:   gptq_int4_split_core_abi.glsl
#ifndef NEXTGEN_GPTQ_INT4_DRAFT_HELPER_GLSL
#define NEXTGEN_GPTQ_INT4_DRAFT_HELPER_GLSL

// Map 4 packed 3-bit `q3` lanes into unbiased draft integers `q3_adj in [0..9]`.
uint adjust_gptq_draft_q3_quad(uint q3_quad) {
    uint b0 = q3_quad & 0x01010101u;
    uint b1 = (q3_quad >> 1u) & 0x01010101u;
    uint b2 = (q3_quad >> 2u) & 0x01010101u;
    return q3_quad + 0x01010101u + (b0 & b1 & b2) - ((~(b0 | b1 | b2)) & 0x01010101u);
}

// Accumulate one 32-col half-row draft dot product against pre-sliced `int8` activations.
int gptq_draft_dot_half_s8(uint w0, uint w1, uint w2, uint act_quad_base) {
    int dot_q3 = 0;
    [[unroll]] for (uint shift_idx = 0u; shift_idx < 4u; ++shift_idx) {
        uint q3_quad = ((w0 >> (shift_idx << 1u)) & 0x03030303u) | (((w2 >> shift_idx) & 0x01010101u) << 2u);
        uint q3_adj  = adjust_gptq_draft_q3_quad(q3_quad);
        dot_q3 += dotPacked4x8EXT(int(q3_adj), int(activation_buf.data[act_quad_base + shift_idx]));
    }
    [[unroll]] for (uint shift_idx = 0u; shift_idx < 4u; ++shift_idx) {
        uint q3_quad = ((w1 >> (shift_idx << 1u)) & 0x03030303u) | (((w2 >> (shift_idx + 4u)) & 0x01010101u) << 2u);
        uint q3_adj  = adjust_gptq_draft_q3_quad(q3_quad);
        dot_q3 += dotPacked4x8EXT(int(q3_adj), int(activation_buf.data[act_quad_base + 4u + shift_idx]));
    }
    return dot_q3;
}

#endif // NEXTGEN_GPTQ_INT4_DRAFT_HELPER_GLSL
