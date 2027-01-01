// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//
// Canonical Single-Definition Ultra-VGPR-Lean Phase-Fenced Prefill Half-Tile Decoder
// for Format 10 (BF16 SubtractiveSevenOctave)
//   Used by: gpu_vulkan/next_gen/bf16/tier_a_coopmat/gemm/gemm_bf16_prefill_32x64_5wmma_coop.comp,
//            gpu_vulkan/next_gen/bf16/tier_a_coopmat/moe/moe_bf16_gemm_3d_prefill_coop.comp
//   Calls:   subtractive_seven_octave_tile_decode.glsl (`build_subtractive_packed_nibble_masks_and_raw`,
//            `decode_subtractive_high_quad_no_escape`, `decode_subtractive_low_diff_quad_packed`,
//            `advance_subtractive_half_tile_cursors_only`, `decode_subtractive_half_tile_quad_swar_to_lds_no_diff`)
//   Proofs:  proofs/BitLock/NextGenSubtractiveSevenOctaveSpec.lean,
//            proofs/BitLock/PrefillMathProofs.lean
//   Architecture (Core Rules 2, 4, 14, 16):
//     - Designed for BM=32 x BN=64 3-acc 5-WMMA direct-RNE prefill where `slice_mag[8]` stays
//       register-resident across the K-loop under locked Pre-Sched VGPRs <= 72:
//       1. Single-half-tile ownership per Wave32 wave packs cursors into 2 u32s (`packed_c432`, `packed_clp`).
//       2. Phase A decodes `qh0..1` and `qh2..3` straight to LDS + `subgroupBarrier()` to kill Phase A temps.
//       3. Phase B reloads residual words from L1 and runs serialized stream preloads + rolled 4-quad decode.
//     - 100% Pure-ALU 0-LUT, 0 OpTypeFloat, 0 Int64, 0 OpUDiv, dynamic SpecId 0..5.
#ifndef NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_PREFILL_DECODE_GLSL
#define NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_PREFILL_DECODE_GLSL

void advance_subtractive_half_tile_cursors_lean(
    uint k_half,
    uint buf1_body,
    uint buf2_base,
    uint lane_idx,
    uint last_lane,
    inout uint c_esc,
    inout uint c_b4,
    inout uint c_b3,
    inout uint c_b2,
    inout uint c_lp
) {
    if (SPEC_SG_SIZE == 32u) {
        uint q_off = buf1_body + k_half * 64u + (lane_idx << 1u);
        uint r_off = buf2_base + 1u + k_half * 64u + (lane_idx << 1u);
        uint pm, b4, b3, b2, lp, esc;
        uint cnt432 = 0u, cnt_pe = 0u;
        [[dont_unroll]] for (uint w = 0u; w < 2u; ++w) {
            build_subtractive_packed_nibble_masks_and_raw(
                primary_weight_buf.data[q_off + w],
                secondary_weight_buf.data[r_off + w],
                pm, b4, b3, b2, lp, esc
            );
            cnt432 += uint(bitCount(b4)) | (uint(bitCount(b3)) << 10u) | (uint(bitCount(b2)) << 20u);
            cnt_pe += (uint(bitCount(lp)) << 1u) | ((uint(bitCount(esc)) * 5u) << 11u);
        }
        uint tot432 = subgroupAdd(cnt432);
        uint tot_pe = subgroupAdd(cnt_pe);
        c_b4  += tot432 & 0x3FFu;
        c_b3  += (tot432 >> 10u) & 0x3FFu;
        c_b2  += (tot432 >> 20u) & 0x3FFu;
        c_lp  += tot_pe & 0x7FFu;
        c_esc += tot_pe >> 11u;
    } else {
        advance_subtractive_half_tile_cursors_only(
            k_half, buf1_body, buf2_base, lane_idx, last_lane, c_esc, c_b4, c_b3, c_b2, c_lp
        );
    }
}

void decode_subtractive_half_tile_prefill_ultra_lean_to_lds(
    uint k_half,
    uint buf1_body,
    uint esc_base,
    uint esc_end_word,
    uint buf2_base,
    uint bit4_base,
    uint bit3_base,
    uint bit2_base,
    uint low_pair_base,
    uint low_pair_end_word,
    uint lane_idx,
    uint last_lane,
    uint wave_high_lds_base,
    uint wave_low_lds_base,
    uint c_esc,
    uint c_b4,
    uint c_b3,
    uint c_b2,
    uint c_lp
) {
    if (SPEC_SG_SIZE == 32u) {
        uint quotient_off = buf1_body + k_half * 64u + (lane_idx << 1u);
        uint residual_off = buf2_base + 1u + k_half * 64u + (lane_idx << 1u);
        uint sign_off     = buf1_body + 128u + k_half * 16u + (lane_idx >> 1u);

        uint packed_c432 = (c_b4 & 0x3FFu) | ((c_b3 & 0x3FFu) << 10u) | ((c_b2 & 0x3FFu) << 20u);
        uint packed_clp  = c_lp;

        // PHASE A: Decode qh0..1 & qh2..3 straight to LDS before escape scan (-4 live VGPRs)
        uint sign_bits16 = (primary_weight_buf.data[sign_off] >> ((lane_idx & 1u) << 4u)) & 0xFFFFu;
        uint pm_lo, pm_hi, esc_lo_m, esc_hi_m;
        uint b4_t, b3_t, b2_t, lp_t;
        uint my_b432, my_lp;
        {
            uint q_lo = primary_weight_buf.data[quotient_off];
            uint r_lo = secondary_weight_buf.data[residual_off];
            build_subtractive_packed_nibble_masks_and_raw(q_lo, r_lo, pm_lo, b4_t, b3_t, b2_t, lp_t, esc_lo_m);
            my_b432 = uint(bitCount(b4_t)) | (uint(bitCount(b3_t)) << 10u) | (uint(bitCount(b2_t)) << 20u);
            my_lp   = uint(bitCount(lp_t)) << 1u;
            shared_pool[wave_high_lds_base + (lane_idx << 2u) + 0u] =
                decode_subtractive_high_quad_no_escape(q_lo & 0xFFFFu, r_lo & 0xFFFFu, sign_bits16 & 0xFu);
            shared_pool[wave_high_lds_base + (lane_idx << 2u) + 1u] =
                decode_subtractive_high_quad_no_escape(q_lo >> 16u,    r_lo >> 16u,    (sign_bits16 >> 4u) & 0xFu);
            subgroupBarrier();
        }
        {
            uint q_hi = primary_weight_buf.data[quotient_off + 1u];
            uint r_hi = secondary_weight_buf.data[residual_off + 1u];
            build_subtractive_packed_nibble_masks_and_raw(q_hi, r_hi, pm_hi, b4_t, b3_t, b2_t, lp_t, esc_hi_m);
            my_b432 += uint(bitCount(b4_t)) | (uint(bitCount(b3_t)) << 10u) | (uint(bitCount(b2_t)) << 20u);
            my_lp   += uint(bitCount(lp_t)) << 1u;
            shared_pool[wave_high_lds_base + (lane_idx << 2u) + 2u] =
                decode_subtractive_high_quad_no_escape(q_hi & 0xFFFFu, r_hi & 0xFFFFu, (sign_bits16 >> 8u) & 0xFu);
            shared_pool[wave_high_lds_base + (lane_idx << 2u) + 3u] =
                decode_subtractive_high_quad_no_escape(q_hi >> 16u,    r_hi >> 16u,    sign_bits16 >> 12u);
            subgroupBarrier();
        }

        uint esc_nib_all = esc_lo_m | (esc_hi_m << 1u);
        uint my_esc_bits = uint(bitCount(esc_nib_all)) * 5u;
        uint inc_esc     = subgroupInclusiveAdd(my_esc_bits);
        uint exc_esc     = inc_esc - my_esc_bits;
        uint tot_esc     = subgroupBroadcast(inc_esc, last_lane);

        if (tot_esc != 0u) {
            uint esc_cap     = esc_end_word - 1u;
            uint preload_esc = primary_weight_buf.data[min(esc_base + (c_esc >> 5u) + lane_idx, esc_cap)];
            uint rel_esc     = (c_esc & 31u) + exc_esc;
            uint w_esc       = rel_esc >> 5u;
            uint e_lo        = subgroupShuffle(preload_esc, min(w_esc, last_lane));
            uint e_hi        = subgroupShuffle(preload_esc, min(w_esc + 1u, last_lane));
            uint bits_esc    = extract_unaligned_u32_window(e_lo, e_hi, rel_esc - (w_esc << 5u));
            uint escape_bit  = c_esc + exc_esc;
            if (((c_esc & 31u) + tot_esc) > 1024u && esc_nib_all != 0u) {
                uint ew = esc_base + (escape_bit >> 5u);
                bits_esc = extract_unaligned_u32_window(
                    primary_weight_buf.data[ew], primary_weight_buf.data[ew + 1u], escape_bit & 31u
                );
            }
            if (esc_nib_all != 0u) {
                uint rem_esc = collapse_eight_nibble_lsb_to_byte(esc_nib_all & 0x11111111u)
                             | (collapse_eight_nibble_lsb_to_byte((esc_nib_all >> 1u) & 0x11111111u) << 8u);
                uint slots_rem = 6u;
                [[dont_unroll]] while (rem_esc != 0u) {
                    if (slots_rem == 0u) {
                        escape_bit += 30u;
                        uint rw = esc_base + (escape_bit >> 5u);
                        bits_esc = extract_unaligned_u32_window(
                            primary_weight_buf.data[rw], primary_weight_buf.data[rw + 1u], escape_bit & 31u
                        );
                        slots_rem = 6u;
                    }
                    uint wi   = uint(findLSB(rem_esc));
                    rem_esc  &= (rem_esc - 1u);
                    uint esc5 = bits_esc & 0x1Fu;
                    bits_esc >>= 5u;
                    slots_rem -= 1u;
                    uint bsh  = (wi & 3u) << 3u;
                    uint qi   = wi >> 2u;
                    uint addr = wave_high_lds_base + (lane_idx << 2u) + qi;
                    uint ow   = shared_pool[addr];
                    uint d8   = (((sign_bits16 >> wi) & 1u) != 0u) ? (0u - (esc5 << 2u)) : (esc5 << 2u);
                    shared_pool[addr] = (ow & ~(0xFFu << bsh)) | (((((ow >> bsh) & 0xFFu) + d8) & 0xFFu) << bsh);
                }
            }
        }
        uint lds_base = lane_idx << 2u;

        // Kill Phase A temps before Phase B
        subgroupBarrier();

        // PHASE B: Serialized stream preloads + L1 residual reload + rolled 4-quad low decode
        uint inc_b432 = subgroupInclusiveAdd(my_b432);
        uint exc_b432 = inc_b432 - my_b432;
        uint tot_b432 = subgroupBroadcast(inc_b432, last_lane);
        uint inc_lp   = subgroupInclusiveAdd(my_lp);
        uint exc_lp   = inc_lp - my_lp;
        uint tot_lp   = subgroupBroadcast(inc_lp, last_lane);

        uint bits_b4 = 0u, bits_b3 = 0u, bits_b2 = 0u, bits_lp = 0u;
        uint tot_b4  = tot_b432 & 0x3FFu;
        if (tot_b4 != 0u) {
            uint cb = packed_c432 & 0x3FFu;
            uint p  = secondary_weight_buf.data[min(bit4_base + (cb >> 5u) + lane_idx, bit3_base - 1u)];
            uint r  = (cb & 31u) + (exc_b432 & 0x3FFu);
            uint w  = r >> 5u;
            bits_b4 = extract_unaligned_u32_window(subgroupShuffle(p, w), subgroupShuffle(p, w + 1u), r - (w << 5u));
            subgroupBarrier();
        }
        if (((tot_b432 >> 10u) & 0x3FFu) != 0u) {
            uint cb = (packed_c432 >> 10u) & 0x3FFu;
            uint p  = secondary_weight_buf.data[min(bit3_base + (cb >> 5u) + lane_idx, bit2_base - 1u)];
            uint r  = (cb & 31u) + ((exc_b432 >> 10u) & 0x3FFu);
            uint w  = r >> 5u;
            bits_b3 = extract_unaligned_u32_window(subgroupShuffle(p, w), subgroupShuffle(p, w + 1u), r - (w << 5u));
            subgroupBarrier();
        }
        if (((tot_b432 >> 20u) & 0x3FFu) != 0u) {
            uint cb = (packed_c432 >> 20u) & 0x3FFu;
            uint p  = secondary_weight_buf.data[min(bit2_base + (cb >> 5u) + lane_idx, low_pair_base - 1u)];
            uint r  = (cb & 31u) + ((exc_b432 >> 20u) & 0x3FFu);
            uint w  = r >> 5u;
            bits_b2 = extract_unaligned_u32_window(subgroupShuffle(p, w), subgroupShuffle(p, w + 1u), r - (w << 5u));
            subgroupBarrier();
        }
        if (tot_lp != 0u) {
            uint lp_cap = low_pair_end_word - 1u;
            uint p  = secondary_weight_buf.data[min(low_pair_base + (packed_clp >> 5u) + lane_idx, lp_cap)];
            uint r  = (packed_clp & 31u) + exc_lp;
            uint w  = r >> 5u;
            uint l_lo = subgroupShuffle(p, w);
            uint l_hi = subgroupShuffle(p, min(w + 1u, last_lane));
            if (((packed_clp & 31u) + tot_lp) > 1024u && w == last_lane) {
                l_hi = secondary_weight_buf.data[min(low_pair_base + (packed_clp >> 5u) + 32u, lp_cap)];
            }
            bits_lp = extract_unaligned_u32_window(l_lo, l_hi, r - (w << 5u));
            subgroupBarrier();
        }

        // Reload residual from L1 and decode 1 quad per iteration (-4 VGPRs & -1.5 KB ISA)
        bool has_any = (tot_b4 != 0u);
        [[dont_unroll]] for (uint q = 0u; q < 4u; ++q) {
            uint rw  = secondary_weight_buf.data[residual_off + (q >> 1u)];
            uint rh  = ((q & 1u) == 0u) ? (rw & 0xFFFFu) : (rw >> 16u);
            uint pm  = ((q >> 1u) == 0u) ? pm_lo : pm_hi;
            uint pmh = ((q & 1u) == 0u) ? (pm & 0xFFFFu) : (pm >> 16u);
            decode_subtractive_low_diff_quad_packed(
                rh, (sign_bits16 >> (q << 2u)) & 0xFu, pmh,
                0u, wave_low_lds_base + lds_base + q, 0u, has_any, false,
                bits_b4, bits_b3, bits_b2, bits_lp
            );
        }
        subgroupMemoryBarrierShared();
    } else {
        uint ce = c_esc, c4 = c_b4, c3 = c_b3, c2 = c_b2, cl = c_lp;
        decode_subtractive_half_tile_quad_swar_to_lds_no_diff(
            k_half, buf1_body, esc_base, esc_end_word, buf2_base,
            bit4_base, bit3_base, bit2_base, low_pair_base, low_pair_end_word,
            lane_idx, last_lane,
            wave_high_lds_base, wave_low_lds_base,
            ce, c4, c3, c2, cl
        );
    }
}

#endif // NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_PREFILL_DECODE_GLSL
