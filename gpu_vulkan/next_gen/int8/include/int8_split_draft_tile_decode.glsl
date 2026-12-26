// SPDX-License-Identifier: Apache-2.0
// Exact [16 x 32] Half-Tile INT8 Decoder to Wave-Private LDS for Format 7
//   (Int8Centered7BitSwarTile / Split-Draft INT8, Universal SG in {16, 32, 64})
//   Used by: gemm_int8_split_draft_dual_window_verify_coop.comp,
//            gemm_int8_split_draft_n16_verify_coop.comp
//   Calls:   int8_split_draft_common.glsl (int8_split_escape_mask8)
//   Proofs:  proofs/BitLock/NextGenInt8SplitDraftSpec.lean
//   Architecture (Core Rules 2, 4, 14, 16):
//     - Decodes one [16 x 32] half-tile (`k_half in {0, 1}`) into `shared_pool[wave_w_lds_base .. +127]`
//       (RowMajor, stride 8 u32 = 32 x int8 per row) from:
//         * Buffer 1: `code4 in [0..15]` (fixed-stride 64 u32/half-tile)
//         * Buffer 2 `low3`: `r3 in [0..7]` (`3` bitplanes x `16` rows = 48 u32/half-tile)
//         * Buffer 2 `esc_data`: packed 4-bit `esc4 in [0..8]` in `(k_half, chunk16, row_local, col_in_16)` order.
//     - Zero `#ifdef` subgroup variants: `num_passes = (SPEC_SG_SIZE == 16u) ? 2u : 1u`,
//       `subgroupExclusiveAdd` + `subgroupAdd` produces exact nibble offsets across `SG in {16, 32, 64}`.
#ifndef NEXTGEN_INT8_SPLIT_DRAFT_TILE_DECODE_GLSL
#define NEXTGEN_INT8_SPLIT_DRAFT_TILE_DECODE_GLSL

void decode_int8_split_draft_half_tile_to_lds(
    uint buf1_half_base,
    uint buf2_low3_half_base,
    uint buf2_esc_data_base,
    uint buf2_last_word,
    uint lane_idx,
    uint wave_w_lds_base,
    uint row_limit,
    uint half_col_limit,
    inout uint esc_nibble_cursor
) {
    uint num_passes = (SPEC_SG_SIZE == 16u) ? 2u : 1u;

    [[dont_unroll]] for (uint pass_idx = 0u; pass_idx < num_passes; ++pass_idx) {
        bool lane_active = (SPEC_SG_SIZE == 16u) ? true : (lane_idx < 32u);
        uint chunk16     = (SPEC_SG_SIZE == 16u) ? pass_idx : ((lane_idx >> 4u) & 1u);
        uint row_local   = lane_idx & 15u;

        uint nib_lo      = 0u;
        uint nib_hi      = 0u;
        uint b0_16       = 0u;
        uint b1_16       = 0u;
        uint b2_16       = 0u;
        uint esc_mask16  = 0u;
        uint lane_esc_cnt = 0u;

        if (lane_active) {
            uint row_b1_base = buf1_half_base + row_local * 4u + chunk16 * 2u;
            nib_lo = primary_weight_buf.data[row_b1_base + 0u];
            nib_hi = primary_weight_buf.data[row_b1_base + 1u];

            uint row_l3_base = buf2_low3_half_base + row_local * 3u;
            uint half_shift  = chunk16 << 4u;
            b0_16 = (secondary_weight_buf.data[row_l3_base + 0u] >> half_shift) & 0xFFFFu;
            b1_16 = (secondary_weight_buf.data[row_l3_base + 1u] >> half_shift) & 0xFFFFu;
            b2_16 = (secondary_weight_buf.data[row_l3_base + 2u] >> half_shift) & 0xFFFFu;

            esc_mask16   = int8_split_escape_mask8(nib_lo) | (int8_split_escape_mask8(nib_hi) << 8u);
            lane_esc_cnt = uint(bitCount(esc_mask16));
        }

        uint lane_esc_off = esc_nibble_cursor + subgroupExclusiveAdd(lane_esc_cnt);
        esc_nibble_cursor += subgroupAdd(lane_esc_cnt);

        if (lane_active) {
            uint col_base16 = chunk16 * 16u;
            uint lds_row_off = wave_w_lds_base + row_local * 8u + chunk16 * 4u;

            [[dont_unroll]] for (uint w4 = 0u; w4 < 4u; ++w4) {
                uint nib_src = (w4 < 2u) ? (nib_lo >> ((w4 & 1u) << 4u)) : (nib_hi >> ((w4 & 1u) << 4u));
                uint packed4 = 0u;
                uint c4_base = w4 * 4u;

                [[unroll]] for (uint bi = 0u; bi < 4u; ++bi) {
                    uint c16   = c4_base + bi;
                    uint code4 = (nib_src >> (bi << 2u)) & 0xFu;
                    uint r3    = ((b0_16 >> c16) & 1u)
                               | (((b1_16 >> c16) & 1u) << 1u)
                               | (((b2_16 >> c16) & 1u) << 2u);
                    int q_val;
                    if (code4 == 0u || code4 == 15u) {
                        uint esc_word_idx = min(buf2_esc_data_base + (lane_esc_off >> 3u), buf2_last_word);
                        uint esc4         = (secondary_weight_buf.data[esc_word_idx] >> ((lane_esc_off & 7u) << 2u)) & 0xFu;
                        lane_esc_off     += 1u;
                        q_val             = (code4 == 0u) ? (-8 - int(esc4)) : (7 + int(esc4));
                    } else {
                        q_val = int(code4) - 8;
                    }
                    int w_i8 = (row_local < row_limit && (col_base16 + c16) < half_col_limit)
                        ? ((q_val << 3) | int(r3))
                        : 0;
                    packed4 |= (uint(w_i8) & 0xFFu) << (bi << 3u);
                }
                shared_pool[lds_row_off + w4] = packed4;
            }
        }
    }
    subgroupMemoryBarrierShared();
}

#endif // NEXTGEN_INT8_SPLIT_DRAFT_TILE_DECODE_GLSL
