// SPDX-License-Identifier: Apache-2.0
// Shared BitNest-1R Verify Pass-1 Tile Preload, 2-Lane/Half-Row Transposed Decode & Sparse A2 OpSDot
// (Spec 04 §2.1–2.2, §3, Core Rules 2 & 4, Lean 4 Theorem 9 `bitnest1r_sparse_a2_opsdot_half32_exact`)
//   - Single canonical definition shared by all 3 BitNest-1R Verify CoopMat shaders:
//     * `gemm_bitnest1r_colpacked_a0a1_verify_coop.comp` (`5 <= N <= 8`)
//     * `gemm_bitnest1r_colpacked_a0a1a2_verify_coop.comp` (`N <= 4`)
//     * `gemm_bitnest1r_n16_verify_coop.comp` (`9 <= N <= 16`)
//   - 2-Lane-Per-Half-Row Transposed Decode (`16` weights = `4` SINT8x4 quads per lane, `32/32` lanes active):
//     * Lane `lane_idx` owns `row_local = lane_idx >> 1` (`0..15`), `col_half = lane_idx & 1` (`0..15` / `16..31`),
//       matching the exact ascending `(half_row, col)` stream order of both `escape_code6` and `w0[5:0]`.
//     * Cuts Wave32 DPP prefix scans by `16x` (`2` `subgroupInclusiveAdd` per tile instead of `32`),
//       eliminates all `32` per-row `subgroupAny`/`subgroupBallot` scans and all `128` `subgroupShuffleXor`
//       byte-packs, and streams `w0[5:0]` via a 2-word register sliding window (`1.0x` fetch, `0` over-fetch,
//       `0` LDS staging, `0` shift UB, `0 OpTypeFloat`).
//
// Used by: `gemm_bitnest1r_{colpacked_a0a1,colpacked_a0a1a2,n16}_verify_coop.comp` (included after
//          `primary_weight_buf`, `secondary_weight_buf`, `activation_buf`, and `shared_pool` declarations).
// Calls: `bitnest1r_escape_code6.glsl` (`extract_escape_code6`, `draft_q6_from_escape_code6`).
#ifndef NEXTGEN_BITNEST1R_VERIFY_TILE_DECODE_GLSL
#define NEXTGEN_BITNEST1R_VERIFY_TILE_DECODE_GLSL

#include "bitnest1r_escape_code6.glsl"

// Carry-free 3-op SWAR signed-byte add of 4 packed SINT8 lanes (`w1 + w0` in `[-128, +127]`).
// Backed by Lean 4 theorem `swar_carry_free_sint8x4_add_exact`.
uint swar_add_sint8x4_carry_free(uint packed_left, uint packed_right) {
    return ((packed_left & 0x7F7F7F7Fu) + (packed_right & 0x7F7F7F7Fu))
         ^ ((packed_left ^ packed_right) & 0x80808080u);
}

// Wave-preloaded [16 x 64] BitNest-1R tile bitplanes (1 lane = 1 half-row, 8 coalesced 128 B loads).
struct BitNest1RTilePreload {
    uint bitplane_word_0;
    uint bitplane_word_1;
    uint bitplane_word_2;
    uint bitplane_word_3;
    uint bitplane_word_4;
    uint high_lsb_word;
    uint low_neg_word;
    uint escape_preload_word;
    uint primary_escape_base_word;
    uint secondary_stream_base_word;
    uint secondary_last_word;
};

// Preload all 7 coalesced 128 B bitplanes + 128 B escape tail for tile `tile_idx`.
BitNest1RTilePreload bitnest1r_preload_tile(uint tile_idx, bool tile_has_header, uint lane_idx) {
    uint tile_word_base = pc.buf1_tiles_data_u32
                        + subgroupBroadcastFirst(primary_weight_buf.data[pc.buf1_tile_off_u32 + tile_idx]);
    uint primary_body_base = tile_word_base + (tile_has_header ? 4u : 0u);
    uint primary_escape_base = primary_body_base + 160u;
    uint secondary_tile_base = pc.buf2_tiles_data_u32
                             + subgroupBroadcastFirst(secondary_weight_buf.data[pc.buf2_tile_off_u32 + tile_idx]);

    uint primary_last_word   = uint(primary_weight_buf.data.length()) - 1u;
    uint secondary_last_word = uint(secondary_weight_buf.data.length()) - 1u;

    BitNest1RTilePreload preload;
    preload.bitplane_word_0            = primary_weight_buf.data[primary_body_base + 0u   + lane_idx];
    preload.bitplane_word_1            = primary_weight_buf.data[primary_body_base + 32u  + lane_idx];
    preload.bitplane_word_2            = primary_weight_buf.data[primary_body_base + 64u  + lane_idx];
    preload.bitplane_word_3            = primary_weight_buf.data[primary_body_base + 96u  + lane_idx];
    preload.bitplane_word_4            = primary_weight_buf.data[primary_body_base + 128u + lane_idx];
    preload.high_lsb_word              = secondary_weight_buf.data[secondary_tile_base + lane_idx];
    preload.low_neg_word               = secondary_weight_buf.data[secondary_tile_base + 32u + lane_idx];
    preload.escape_preload_word        = primary_weight_buf.data[min(primary_escape_base + lane_idx, primary_last_word)];
    preload.primary_escape_base_word   = primary_escape_base;
    preload.secondary_stream_base_word = secondary_tile_base + 64u;
    preload.secondary_last_word        = secondary_last_word;
    return preload;
}

// Decode one [16 x 32] half-tile (`k_half` in {0, 1}) of BitNest-1R weights into `shared_pool`:
//   - `wave_high_lds_base`:   128 u32 packed SINT8x4 `radix128_high` (`w1`)
//   - `wave_low_lds_base`:    128 u32 packed SINT8x4 `radix128_low`  (`w0`)
//   - `wave_stream_lds_base`: 32 u32 scratch window used to stage `escape_preload_word` when escapes exist
// Each lane decodes 16 contiguous columns (`row_local = lane_idx >> 1`, `col_half = lane_idx & 1`,
// LDS word base = `lane_idx << 2`) using 1 escape scan and 1 w0 scan per `k_half`.
void bitnest1r_decode_half_tile_to_shared(
    BitNest1RTilePreload preload,
    uint k_half,
    bool use_w0_b6_tight,
    uint lane_idx,
    uint wave_high_lds_base,
    uint wave_low_lds_base,
    uint wave_stream_lds_base,
    inout uint escape_cursor_bits,
    inout uint w0_cursor_bits
) {
    uint half_row_idx = (k_half << 4u) | (lane_idx >> 1u);
    uint half_shift   = (lane_idx & 1u) << 4u;

    uint bits_plane_0  = (subgroupShuffle(preload.bitplane_word_0, half_row_idx) >> half_shift) & 0xFFFFu;
    uint bits_plane_1  = (subgroupShuffle(preload.bitplane_word_1, half_row_idx) >> half_shift) & 0xFFFFu;
    uint bits_plane_2  = (subgroupShuffle(preload.bitplane_word_2, half_row_idx) >> half_shift) & 0xFFFFu;
    uint bits_plane_3  = (subgroupShuffle(preload.bitplane_word_3, half_row_idx) >> half_shift) & 0xFFFFu;
    uint bits_plane_4  = (subgroupShuffle(preload.bitplane_word_4, half_row_idx) >> half_shift) & 0xFFFFu;
    uint bits_high_lsb = (subgroupShuffle(preload.high_lsb_word,   half_row_idx) >> half_shift) & 0xFFFFu;
    uint bits_low_neg  = (subgroupShuffle(preload.low_neg_word,    half_row_idx) >> half_shift) & 0xFFFFu;

    // Precompute per-lane 16-weight escape offset in 1 Wave32 scan; stage preload_esc once into LDS.
    uint escape_mask_16   = bits_plane_4 & ~(bits_plane_0 | bits_plane_1 | bits_plane_2 | bits_plane_3);
    uint escape_bits_16   = bitCount(escape_mask_16) * 6u;
    uint escape_incl_bits = subgroupInclusiveAdd(escape_bits_16);
    uint lane_escape_bit  = escape_cursor_bits + (escape_incl_bits - escape_bits_16);
    uint half_escape_bits = subgroupBroadcast(escape_incl_bits, min(31u, gl_SubgroupSize - 1u));
    escape_cursor_bits   += half_escape_bits;
    bool escape_fits_lds  = (escape_cursor_bits <= 992u);

    if (half_escape_bits != 0u) {
        shared_pool[wave_stream_lds_base + lane_idx] = preload.escape_preload_word;
        subgroupMemoryBarrierShared();
    }

    // Pack 16-bit bitplane pairs into 32-bit VGPRs to minimize live registers across Phase 1.
    uint packed_planes_01  = bits_plane_0 | (bits_plane_1 << 16u);
    uint packed_planes_23  = bits_plane_2 | (bits_plane_3 << 16u);
    uint packed_plane4_lsb = bits_plane_4 | (bits_high_lsb << 16u);

    uint w0_bits_16      = 0u;
    uint nbits_packed_lo = 0u; // 8 x 3-bit low_limb_mag_bits for cols 0..7 (24 bits)
    uint nbits_packed_hi = 0u; // 8 x 3-bit low_limb_mag_bits for cols 8..15 (24 bits)
    uint packed_high_4   = 0u;

    // Phase 1: Decode 16 weights' radix128_high (4 SINT8x4 words -> LDS) + pack 16 x 3-bit w0 widths.
    [[dont_unroll]] for (uint bit_pos = 0u; bit_pos < 16u; ++bit_pos) {
        uint bit0     = (packed_planes_01  >> bit_pos) & 1u;
        uint bit1     = (packed_planes_01  >> (bit_pos + 16u)) & 1u;
        uint bit2     = (packed_planes_23  >> bit_pos) & 1u;
        uint bit3     = (packed_planes_23  >> (bit_pos + 16u)) & 1u;
        uint bit4     = (packed_plane4_lsb >> bit_pos) & 1u;
        int  draft_q6 = int(bit0 | (bit1 << 1u) | (bit2 << 2u) | (bit3 << 3u)) - int(bit4 << 4u);

        if (draft_q6 == -16) {
            uint escape_rel_word  = lane_escape_bit >> 5u;
            uint escape_bit_shift = lane_escape_bit & 31u;
            lane_escape_bit      += 6u;
            uint escape_word_lo;
            uint escape_word_hi;
            if (escape_fits_lds) {
                escape_word_lo = shared_pool[wave_stream_lds_base + escape_rel_word];
                escape_word_hi = shared_pool[wave_stream_lds_base + escape_rel_word + 1u];
            } else {
                escape_word_lo = (escape_rel_word < 32u)
                    ? shared_pool[wave_stream_lds_base + escape_rel_word]
                    : primary_weight_buf.data[preload.primary_escape_base_word + escape_rel_word];
                uint escape_next_rel = escape_rel_word + 1u;
                escape_word_hi = (escape_next_rel < 32u)
                    ? shared_pool[wave_stream_lds_base + escape_next_rel]
                    : primary_weight_buf.data[preload.primary_escape_base_word + escape_next_rel];
            }
            uint escape_code6 = extract_escape_code6(escape_word_lo, escape_word_hi, escape_bit_shift);
            draft_q6          = draft_q6_from_escape_code6(escape_code6);
        }

        uint high_limb_lsb    = (packed_plane4_lsb >> (bit_pos + 16u)) & 1u;
        uint low_limb_neg     = (bits_low_neg >> bit_pos) & 1u;
        int  high_limb_adjust = (high_limb_lsb != 0u) ? ((low_limb_neg != 0u) ? 1 : -1) : 0;
        int  radix128_high    = (draft_q6 << 1) + high_limb_adjust;
        packed_high_4         = (packed_high_4 >> 8u) | ((uint(radix128_high) & 0xFFu) << 24u);

        int  abs_high          = abs(radix128_high);
        uint same_sign_flag    = use_w0_b6_tight ? uint(low_limb_neg == uint(radix128_high < 0)) : 0u;
        uint findmsb_arg       = uint(abs_high - 1 + int(same_sign_flag)) | 1u;
        uint low_limb_mag_bits = (abs_high == 0) ? 0u : uint(6 - findMSB(findmsb_arg));
        w0_bits_16            += low_limb_mag_bits;

        if (bit_pos < 8u) {
            nbits_packed_lo |= low_limb_mag_bits << (bit_pos * 3u);
        } else {
            nbits_packed_hi |= low_limb_mag_bits << ((bit_pos - 8u) * 3u);
        }
        if ((bit_pos & 3u) == 3u) {
            shared_pool[wave_high_lds_base + (lane_idx << 2u) + (bit_pos >> 2u)] = packed_high_4;
        }
    }

    // Phase 2: 1 Wave32 scan computes every lane's exact starting bit offset in Buffer 2 w0[5:0].
    uint w0_incl_bits   = subgroupInclusiveAdd(w0_bits_16);
    uint lane_w0_bit    = w0_cursor_bits + (w0_incl_bits - w0_bits_16);
    w0_cursor_bits     += subgroupBroadcast(w0_incl_bits, min(31u, gl_SubgroupSize - 1u));
    subgroupBarrier();

    // Phase 3: Stream 16 weights of w0[5:0] directly from a 2-word register sliding window (1.0x fetch, 0 LDS).
    uint w0_word_cursor = preload.secondary_stream_base_word + (lane_w0_bit >> 5u);
    uint w0_bit_pos     = lane_w0_bit & 31u;
    uint w0_word_curr   = secondary_weight_buf.data[min(w0_word_cursor,      preload.secondary_last_word)];
    uint w0_word_next   = secondary_weight_buf.data[min(w0_word_cursor + 1u, preload.secondary_last_word)];
    w0_word_cursor     += 2u;
    uint packed_low_4   = 0u;

    [[dont_unroll]] for (uint bit_pos = 0u; bit_pos < 16u; ++bit_pos) {
        uint low_limb_mag_bits = (bit_pos < 8u)
            ? ((nbits_packed_lo >> (bit_pos * 3u)) & 7u)
            : ((nbits_packed_hi >> ((bit_pos - 8u) * 3u)) & 7u);
        uint w0_raw_bits = (w0_bit_pos == 0u)
            ? w0_word_curr
            : ((w0_word_curr >> w0_bit_pos) | (w0_word_next << (32u - w0_bit_pos)));
        uint low_limb_u6 = (low_limb_mag_bits == 0u)
            ? 0u
            : ((w0_raw_bits << (6u - low_limb_mag_bits)) & 0x3Fu);
        w0_bit_pos += low_limb_mag_bits;
        if (w0_bit_pos >= 32u) {
            w0_bit_pos  -= 32u;
            w0_word_curr = w0_word_next;
            w0_word_next = secondary_weight_buf.data[min(w0_word_cursor, preload.secondary_last_word)];
            w0_word_cursor += 1u;
        }
        uint low_limb_neg = (bits_low_neg >> bit_pos) & 1u;
        int  radix128_low = int(low_limb_u6) - int(low_limb_neg << 6u);
        packed_low_4      = (packed_low_4 >> 8u) | ((uint(radix128_low) & 0xFFu) << 24u);
        if ((bit_pos & 3u) == 3u) {
            shared_pool[wave_low_lds_base + (lane_idx << 2u) + (bit_pos >> 2u)] = packed_low_4;
        }
    }
    subgroupMemoryBarrierShared();
}

// Compute the exact 32-column half-tile A2 dot product for all 16 rows in parallel via OpSDot,
// reusing the already-decoded `radix128_high` (`wave_high_lds_base`) and `radix128_low`
// (`wave_low_lds_base`) in `shared_pool` (`0` weight re-decode!).
// Backed by Lean 4 theorem `bitnest1r_sparse_a2_opsdot_half32_exact` (`NextGenBitNest1RKaratsuba.lean`
// Theorem 9): uses unsigned 32-bit wrapping arithmetic for `16384*dHH + 128*(dHL + dLH) + dLL` so
// all-`+8160` boundary inputs (`16384*dHH = +2^31`) remain 100% UB-free while `|total| <= 2,130,739,200 < 2^31`.
// Returns the exact 32-column SINT32 dot product for `row_local = lane_idx >> 1` (valid on both lanes
// of each row pair after `subgroupShuffleXor(..., 1u)`).
int bitnest1r_dot_sparse_a2_half_tile(
    uint wave_high_lds_base,
    uint wave_low_lds_base,
    uint act_a2_base_word,
    uint k_half,
    uint lane_idx
) {
    uint dot_row_local     = lane_idx >> 1u;
    uint dot_half_in_32    = lane_idx & 1u;
    uint weight_row_offset = dot_row_local * 8u + dot_half_in_32 * 4u;
    uint act_a2_offset     = act_a2_base_word + k_half * 8u + dot_half_in_32 * 4u;

    int dot_high_high = 0;
    int dot_high_low  = 0;
    int dot_low_high  = 0;
    int dot_low_low   = 0;
    [[unroll]] for (uint word_step = 0u; word_step < 4u; ++word_step) {
        uint weight_high_packed = shared_pool[wave_high_lds_base + weight_row_offset + word_step];
        uint weight_low_packed  = shared_pool[wave_low_lds_base  + weight_row_offset + word_step];
        uint act_high_packed    = activation_buf.data[act_a2_offset + word_step];
        uint act_low_packed     = activation_buf.data[act_a2_offset + 16u + word_step];
        dot_high_high += dotPacked4x8EXT(int(weight_high_packed), int(act_high_packed));
        dot_high_low  += dotPacked4x8EXT(int(weight_high_packed), int(act_low_packed));
        dot_low_high  += dotPacked4x8EXT(int(weight_low_packed),  int(act_high_packed));
        dot_low_low   += dotPacked4x8EXT(int(weight_low_packed),  int(act_low_packed));
    }
    dot_high_high += subgroupShuffleXor(dot_high_high, 1u);
    dot_high_low  += subgroupShuffleXor(dot_high_low,  1u);
    dot_low_high  += subgroupShuffleXor(dot_low_high,  1u);
    dot_low_low   += subgroupShuffleXor(dot_low_low,   1u);

    uint wrapped_total = (uint(dot_high_high) << 14u)
                       + (uint(dot_high_low + dot_low_high) << 7u)
                       + uint(dot_low_low);
    return int(wrapped_total);
}

#endif // NEXTGEN_BITNEST1R_VERIFY_TILE_DECODE_GLSL
