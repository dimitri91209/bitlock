// SPDX-License-Identifier: Apache-2.0
// Shared Pure-Integer Tier-A CoopMat Decode & Row-Fast Deep-Weight Staging for Format 14
//   Used by: gpu_vulkan/next_gen/fp8/tier_a_coopmat/gemm/gemm_fp8_seven_octave_verify_coop.comp,
//            gpu_vulkan/next_gen/fp8/include/fp8_seven_octave_verify_splitk_coop_body.glsl,
//            gpu_vulkan/next_gen/fp8/tier_a_coopmat/moe/moe_fp8_gemm_3d_seven_octave_coop.comp
//   Calls:   fp8_seven_octave_abi.glsl, sticky_i64_uvec2.glsl
//   Proofs:  proofs/BitLock/NextGenFp8SevenOctaveSpec.lean
//   Architecture (Core Rules 2, 4, 14, 16):
//     - Packs row_fast[16] strictly inside SH_DEEP_STRIDE = 72u (LDS = 9,216 B at lx=128/S=32,
//       zero RDNA 4 LDS occupancy cliff):
//         [0]      = deep_cnt
//         [1..48]  = packed deep entries ((row_local << 14) | (col_loc << 8) | fp8_byte)
//         [49]     = deep_ovf flag -> STICKY64_FORCE_COLD_FLAGS
//         [50..65] = row_fast[16] (0=none, 0x80000000|entry=single, 0x40000000=multi)
//     - Uses concurrent atomicCompSwap + atomicExchange on row_fast[row_local] for idempotent
//       sticky multi-flag updates (0 lost entries across parallel Wave32 half-row lanes).
//     - Uses single-word m10_sel load on Wave32 and cached escape-word reads (esc_w_cur).
#ifndef NEXTGEN_FP8_SEVEN_OCTAVE_COOP_DECODE_GLSL
#define NEXTGEN_FP8_SEVEN_OCTAVE_COOP_DECODE_GLSL

// Dynamic SpecId-sized LDS (9,216 B at lx=128/S=32, 15,360 B at lx=128/S=16, 7,168 B at lx=128/S=64):
//   [0    ..  255]  B_x_hi  (2 k_halves x 16 tokens x 8 u32)
//   [256  ..  511]  B_x_lo  (2 k_halves x 16 tokens x 8 u32)
//   [512  ..  767]  B_x_lo2 (2 k_halves x 16 tokens x 8 u32, dx in 7..13)
//   [768  ..  831]  act_meta: [0..15] max_exp, [16..31] deep_lo, [32..47] deep_hi, [48..63] flags
//   [832  ..     ]  MAX_WG_SUBGROUPS x 256 u32: wave-private w_hi[128] + w_lo[128] (reused as 16x16 i32 Fold)
//   [...         ]  MAX_WG_SUBGROUPS x 32 u32: wave-private esc_prefix
//   [...         ]  MAX_WG_SUBGROUPS x 72 u32: wave-private row_deep_72 ([0]=cnt,[1..48]=list,[49]=ovf,[50..65]=row_fast)
const uint RAW_WG_SUBGROUPS       = SPEC_LOCAL_SIZE_X / SPEC_SG_SIZE;
const uint MAX_WG_SUBGROUPS       = (RAW_WG_SUBGROUPS > 8u) ? 8u : RAW_WG_SUBGROUPS;
const uint SH_X_HI_BASE           = 0u;
const uint SH_X_LO_BASE           = 256u;
const uint SH_X_LO2_BASE          = 512u;
const uint SH_ACT_EXP_BASE        = 768u;
const uint SH_ACT_DLO_BASE        = 784u;
const uint SH_ACT_DHI_BASE        = 800u;
const uint SH_ACT_FLG_BASE        = 816u;
const uint SH_W_BASE              = 832u;
const uint SH_W_STRIDE            = 256u;
const uint SH_ESC_BASE            = SH_W_BASE + MAX_WG_SUBGROUPS * SH_W_STRIDE;
const uint SH_DEEP_BASE           = SH_ESC_BASE + MAX_WG_SUBGROUPS * 32u;
const uint SH_DEEP_STRIDE         = 72u;
const uint SH_DEEP_CAP            = 48u;
const uint SH_DEEP_OVF_OFF        = 49u;
const uint SH_DEEP_ROW_FAST_OFF   = 50u;
shared uint shared_pool[SH_DEEP_BASE + MAX_WG_SUBGROUPS * SH_DEEP_STRIDE];

const uint CM_M_SUBS  = (SPEC_CM_M == 8u) ? 2u : 1u;
const uint CM_N_SUBS  = (SPEC_CM_N == 8u) ? 2u : 1u;
const uint CM_K_STEPS = (SPEC_CM_K == 32u) ? 1u : 2u;

uint fp8_coop_count_escape_nibbles(uint nib_word) {
    uint bit3 = (nib_word >> 3u) & 0x11111111u;
    uint bit2 = (nib_word >> 2u) & 0x11111111u;
    uint bit1 = (nib_word >> 1u) & 0x11111111u;
    return uint(bitCount(bit3 & bit2 & bit1));
}

void fp8_coop_init_deep_state(uint lane_idx, uint wave_deep_base) {
    if (lane_idx == 0u) {
        shared_pool[wave_deep_base]                   = 0u;
        shared_pool[wave_deep_base + SH_DEEP_OVF_OFF] = 0u;
    }
    if (lane_idx < 16u) {
        shared_pool[wave_deep_base + SH_DEEP_ROW_FAST_OFF + lane_idx] = 0u;
    }
}

void fp8_coop_build_escape_prefix(uint lane_idx, uint t1_base, uint wave_esc_base) {
    if (SPEC_SG_SIZE == 32u) {
        uint cnt = 0u;
        if (lane_idx < 32u) {
            [[unroll]] for (uint word_i = 0u; word_i < 4u; ++word_i) {
                cnt += fp8_coop_count_escape_nibbles(
                    primary_weight_buf.data[t1_base + FP8_BUF1_OFF_NIB4_U32 + (lane_idx << 2u) + word_i]
                );
            }
        }
        uint pref = subgroupExclusiveAdd(cnt);
        if (lane_idx < 32u) {
            shared_pool[wave_esc_base + lane_idx] = pref;
        }
        subgroupBarrier();
    } else {
        [[dont_unroll]] for (uint hr = lane_idx; hr < 32u; hr += SPEC_SG_SIZE) {
            uint cnt = 0u;
            [[unroll]] for (uint word_i = 0u; word_i < 4u; ++word_i) {
                cnt += fp8_coop_count_escape_nibbles(
                    primary_weight_buf.data[t1_base + FP8_BUF1_OFF_NIB4_U32 + (hr << 2u) + word_i]
                );
            }
            shared_pool[wave_esc_base + hr] = cnt;
        }
        subgroupBarrier();
        if (lane_idx == 0u) {
            uint run = 0u;
            [[dont_unroll]] for (uint hr = 0u; hr < 32u; ++hr) {
                uint c_val = shared_pool[wave_esc_base + hr];
                shared_pool[wave_esc_base + hr] = run;
                run += c_val;
            }
        }
        subgroupBarrier();
    }
}

void fp8_coop_decode_halfrow_weights_range(
    uint row_local,
    uint k_half,
    uint q_start,
    uint q_end,
    uint row_anchor,
    uvec4 nib_words,
    uint sign_word,
    uint m10_w0,
    uint m10_w1,
    uint esc_base_u32,
    uint esc_rank_start,
    uint out_w_hi_lds,
    uint out_w_lo_lds,
    uint wave_deep_base
) {
    uint esc_rank  = esc_rank_start;
    uint esc_w_idx = 0xFFFFFFFFu;
    uint esc_w_cur = 0u;

    [[dont_unroll]] for (uint q = q_start; q < q_end; ++q) {
        uint nw = (q < 2u) ? nib_words.x : ((q < 4u) ? nib_words.y : ((q < 6u) ? nib_words.z : nib_words.w));
        uint nib_half16 = ((q & 1u) != 0u) ? (nw >> 16u) : (nw & 0xFFFFu);
        uint m10_w      = (q < 4u) ? m10_w0 : m10_w1;
        uint m10_byte   = (m10_w >> ((q & 3u) << 3u)) & 0xFFu;
        uint s_nib4     = (sign_word >> (q << 2u)) & 0xFu;

        uint hi_quad = 0u;
        uint lo_quad = 0u;
        [[dont_unroll]] for (uint lane_i = 0u; lane_i < 4u; ++lane_i) {
            uint nib      = (nib_half16 >> (lane_i << 2u)) & 0xFu;
            uint exp_code = nib >> 1u;
            uint mant2    = nib & 1u;
            uint mant10   = (m10_byte >> (lane_i << 1u)) & 3u;
            uint mant3    = (mant2 << 2u) | mant10;
            uint sign_bit = (s_nib4 >> lane_i) & 1u;
            int  sign_m   = -int(sign_bit);

            int w_hi = 0;
            int w_lo = 0;
            if (exp_code < 4u) {
                uint mag = (8u | mant3) << (3u - exp_code);
                w_hi = (int(mag) ^ sign_m) - sign_m;
            } else if (exp_code < 7u) {
                uint mag = (8u | mant3) << (7u - exp_code);
                w_lo = (int(mag) ^ sign_m) - sign_m;
            } else {
                uint want_idx = esc_rank >> 3u;
                if (want_idx != esc_w_idx) {
                    esc_w_idx = want_idx;
                    esc_w_cur = secondary_weight_buf.data[esc_base_u32 + esc_w_idx];
                }
                uint raw_exp = (esc_w_cur >> ((esc_rank & 7u) << 2u)) & 0xFu;
                esc_rank += 1u;
                bool is_zero = (raw_exp == 0u && mant3 == 0u);
                bool is_nan  = (raw_exp == 15u && mant3 == 7u);
                if (!is_zero) {
                    if (!is_nan && raw_exp >= 1u && row_anchor >= raw_exp && (row_anchor - raw_exp) == 7u) {
                        uint mag = 8u | mant3;
                        w_lo = (int(mag) ^ sign_m) - sign_m;
                    } else {
                        uint col_loc = (k_half << 5u) + (q << 2u) + lane_i;
                        uint fp8_b   = (sign_bit << 7u) | (raw_exp << 3u) | mant3;
                        uint r_entry = (col_loc << 8u) | fp8_b;
                        uint idx     = atomicAdd(shared_pool[wave_deep_base], 1u);
                        if (idx < SH_DEEP_CAP) {
                            shared_pool[wave_deep_base + 1u + idx] = (row_local << 14u) | r_entry;
                        } else {
                            shared_pool[wave_deep_base + SH_DEEP_OVF_OFF] = 1u;
                        }
                        uint prev_rf = atomicCompSwap(
                            shared_pool[wave_deep_base + SH_DEEP_ROW_FAST_OFF + row_local],
                            0u,
                            0x80000000u | r_entry
                        );
                        if (prev_rf != 0u) {
                            atomicExchange(
                                shared_pool[wave_deep_base + SH_DEEP_ROW_FAST_OFF + row_local],
                                0x40000000u
                            );
                        }
                    }
                }
            }
            hi_quad |= (uint(w_hi) & 0xFFu) << (lane_i << 3u);
            lo_quad |= (uint(w_lo) & 0xFFu) << (lane_i << 3u);
        }
        shared_pool[out_w_hi_lds + q] = hi_quad;
        shared_pool[out_w_lo_lds + q] = lo_quad;
    }
}

void fp8_coop_decode_khalf_weights(
    uint lane_idx,
    uint k_half,
    uint t1_base,
    uint t2_base,
    uint anc0,
    uint anc1,
    uint wave_esc_base,
    uint wave_w_hi_base,
    uint wave_w_lo_base,
    uint wave_deep_base
) {
    if (SPEC_SG_SIZE == 32u) {
        // All 32 lanes decode 16 rows x 2 quad-halves in parallel with single m10_sel load.
        uint r_loc      = lane_idx & 15u;
        uint half_hi    = lane_idx >> 4u;
        uint hr         = (k_half << 4u) + r_loc;
        uint row_anchor = fp8_extract_row_anchor_exp(anc0, anc1, r_loc);
        uint nib_off    = t1_base + FP8_BUF1_OFF_NIB4_U32 + (hr << 2u);
        uvec4 nib_w     = uvec4(
            primary_weight_buf.data[nib_off + 0u],
            primary_weight_buf.data[nib_off + 1u],
            primary_weight_buf.data[nib_off + 2u],
            primary_weight_buf.data[nib_off + 3u]
        );
        uint sign_w     = primary_weight_buf.data[t1_base + FP8_BUF1_OFF_SIGN_U32 + hr];
        uint m10_sel    = secondary_weight_buf.data[t2_base + FP8_BUF2_OFF_M10_U32 + (hr << 1u) + half_hi];
        uint esc_r0     = shared_pool[wave_esc_base + hr];
        if (half_hi != 0u) {
            esc_r0 += fp8_coop_count_escape_nibbles(nib_w.x)
                    + fp8_coop_count_escape_nibbles(nib_w.y);
        }
        fp8_coop_decode_halfrow_weights_range(
            r_loc, k_half, half_hi * 4u, half_hi * 4u + 4u, row_anchor, nib_w, sign_w, m10_sel, m10_sel,
            t2_base + FP8_BUF2_OFF_ESC_EXP_U32, esc_r0,
            wave_w_hi_base + r_loc * 8u, wave_w_lo_base + r_loc * 8u,
            wave_deep_base
        );
    } else {
        [[dont_unroll]] for (uint r_loc = lane_idx; r_loc < 16u; r_loc += SPEC_SG_SIZE) {
            uint hr         = (k_half << 4u) + r_loc;
            uint row_anchor = fp8_extract_row_anchor_exp(anc0, anc1, r_loc);
            uint nib_off    = t1_base + FP8_BUF1_OFF_NIB4_U32 + (hr << 2u);
            uvec4 nib_w     = uvec4(
                primary_weight_buf.data[nib_off + 0u],
                primary_weight_buf.data[nib_off + 1u],
                primary_weight_buf.data[nib_off + 2u],
                primary_weight_buf.data[nib_off + 3u]
            );
            uint sign_w     = primary_weight_buf.data[t1_base + FP8_BUF1_OFF_SIGN_U32 + hr];
            uint m10_w0     = secondary_weight_buf.data[t2_base + FP8_BUF2_OFF_M10_U32 + (hr << 1u) + 0u];
            uint m10_w1     = secondary_weight_buf.data[t2_base + FP8_BUF2_OFF_M10_U32 + (hr << 1u) + 1u];
            uint esc_r0     = shared_pool[wave_esc_base + hr];
            fp8_coop_decode_halfrow_weights_range(
                r_loc, k_half, 0u, 8u, row_anchor, nib_w, sign_w, m10_w0, m10_w1,
                t2_base + FP8_BUF2_OFF_ESC_EXP_U32, esc_r0,
                wave_w_hi_base + r_loc * 8u, wave_w_lo_base + r_loc * 8u,
                wave_deep_base
            );
        }
    }
    subgroupBarrier();
}

void fp8_coop_merge_exact_sint8_bf16_product(inout StickyAccI64 acc, int weight_sint8, int weight_exp2, uint bf16_u16) {
    uint xs, xsig, xnf;
    int  xexp;
    fp8_decode_bf16_exact(bf16_u16, xs, xsig, xexp, xnf);
    if (xnf != 0u || xsig == 0u || weight_sint8 == 0) {
        return;
    }
    int prod = weight_sint8 * int(xsig);
    if (xs != 0u) prod = -prod;
    acc = sticky_merge_i64(acc, sticky_i64_from_s64(s64_from_i32(prod), weight_exp2 + xexp));
}

void fp8_coop_merge_exact_fp8_bf16_product(inout StickyAccI64 acc, uint fp8_byte, uint bf16_u16) {
    uint ws, wsig, xs, xsig, xnf;
    int  wexp, xexp;
    bool wnan;
    fp8_decode_e4m3_exact(fp8_byte, ws, wsig, wexp, wnan);
    fp8_decode_bf16_exact(bf16_u16, xs, xsig, xexp, xnf);

    if (wnan || xnf == 2u) {
        acc.flags |= STICKY64_FLAG_NAN;
        return;
    }
    if (xnf == 1u) {
        if (wsig == 0u) {
            acc.flags |= STICKY64_FLAG_NAN;
        } else {
            uint ps = ws ^ xs;
            uint inf_flag = (ps != 0u) ? STICKY64_FLAG_NEG_INF : STICKY64_FLAG_POS_INF;
            uint opp_flag = (ps != 0u) ? STICKY64_FLAG_POS_INF : STICKY64_FLAG_NEG_INF;
            if ((acc.flags & opp_flag) != 0u) {
                acc.flags |= STICKY64_FLAG_NAN;
            } else {
                acc.flags |= inf_flag;
            }
        }
        return;
    }
    if (wsig == 0u || xsig == 0u) {
        return;
    }
    int prod = int(wsig * xsig);
    if ((ws ^ xs) != 0u) prod = -prod;
    acc = sticky_merge_i64(acc, sticky_i64_from_s64(s64_from_i32(prod), wexp + xexp));
}

// Single-site deep-weight merger handling BOTH fast row_deep_72 LDS staging (deep_ovf == 0)
// and zero-overflow exact escape re-walk (deep_ovf != 0) without duplicating sticky_merge_i64
// or forcing cold 640-bit Kulisch on high-deep-weight tiles (e.g. Layer 0 q_proj/k_proj).
void fp8_coop_merge_row_deep_weights(
    inout StickyAccI64 acc,
    uint r_loc,
    uint blk,
    uint raw_tok_base,
    uint t1_base,
    uint t2_base,
    uint row_anchor,
    uint wave_esc_base,
    uint wave_deep_base,
    uint deep_cnt,
    uint deep_ovf
) {
    uint rf = shared_pool[wave_deep_base + SH_DEEP_ROW_FAST_OFF + r_loc];
    if (rf == 0u) {
        return;
    }

    bool is_single  = ((rf & 0x80000000u) != 0u);
    bool use_rewalk = (!is_single && deep_ovf != 0u);

    uint list_idx    = 0u;
    uint list_end    = is_single ? 1u : deep_cnt;
    uint rw_word_idx = 0u;
    uint rw_esc_mask = 0u;
    uint rw_nib_w    = 0u;
    uint rw_sign_w   = 0u;
    uint rw_m10_w    = 0u;
    uint rw_esc_rank = 0u;
    uint rw_esc_widx = 0xFFFFFFFFu;
    uint rw_esc_wcur = 0u;

    [[dont_unroll]] for (;;) {
        bool have_deep = false;
        uint col_loc   = 0u;
        uint fp8_byte  = 0u;

        if (!use_rewalk) {
            if (list_idx >= list_end) {
                break;
            }
            uint packed = is_single
                ? ((r_loc << 14u) | (rf & 0x3FFFu))
                : shared_pool[wave_deep_base + 1u + list_idx];
            list_idx += 1u;
            if ((packed >> 14u) == r_loc) {
                col_loc   = (packed >> 8u) & 63u;
                fp8_byte  = packed & 0xFFu;
                have_deep = true;
            }
        } else {
            [[dont_unroll]] while (rw_esc_mask == 0u && rw_word_idx < 8u) {
                uint kh = rw_word_idx >> 2u;
                uint wi = rw_word_idx & 3u;
                uint hr = (kh << 4u) + r_loc;
                if (wi == 0u) {
                    rw_esc_rank = shared_pool[wave_esc_base + hr];
                    rw_sign_w   = primary_weight_buf.data[t1_base + FP8_BUF1_OFF_SIGN_U32 + hr];
                }
                rw_nib_w    = primary_weight_buf.data[t1_base + FP8_BUF1_OFF_NIB4_U32 + (hr << 2u) + wi];
                rw_esc_mask = ((rw_nib_w >> 3u) & (rw_nib_w >> 2u) & (rw_nib_w >> 1u)) & 0x11111111u;
                if (rw_esc_mask != 0u) {
                    rw_m10_w = secondary_weight_buf.data[t2_base + FP8_BUF2_OFF_M10_U32 + (hr << 1u) + (wi >> 1u)];
                }
                rw_word_idx += 1u;
            }
            if (rw_esc_mask == 0u) {
                break;
            }

            uint bit_pos   = uint(findLSB(rw_esc_mask));
            rw_esc_mask   &= (rw_esc_mask - 1u);
            uint elem_in_w = bit_pos >> 2u;
            uint prev_widx = rw_word_idx - 1u;
            uint kh        = prev_widx >> 2u;
            uint wi        = prev_widx & 3u;
            uint c32       = (wi << 3u) + elem_in_w;

            uint want_idx = rw_esc_rank >> 3u;
            if (want_idx != rw_esc_widx) {
                rw_esc_widx = want_idx;
                rw_esc_wcur = secondary_weight_buf.data[t2_base + FP8_BUF2_OFF_ESC_EXP_U32 + rw_esc_widx];
            }
            uint raw_exp = (rw_esc_wcur >> ((rw_esc_rank & 7u) << 2u)) & 0xFu;
            rw_esc_rank += 1u;

            uint nib      = (rw_nib_w >> (elem_in_w << 2u)) & 0xFu;
            uint mant2    = nib & 1u;
            uint q_in_m10 = ((wi & 1u) << 3u) + elem_in_w;
            uint mant10   = (rw_m10_w >> (q_in_m10 << 1u)) & 3u;
            uint mant3    = (mant2 << 2u) | mant10;
            uint sign_bit = (rw_sign_w >> c32) & 1u;
            bool is_zero  = (raw_exp == 0u && mant3 == 0u);
            bool is_nan   = (raw_exp == 15u && mant3 == 7u);
            if (!is_zero && !(!is_nan && raw_exp >= 1u && row_anchor >= raw_exp && (row_anchor - raw_exp) == 7u)) {
                col_loc   = (kh << 5u) + c32;
                fp8_byte  = (sign_bit << 7u) | (raw_exp << 3u) | mant3;
                have_deep = true;
            }
        }

        if (have_deep) {
            uint col_g = (blk << 6u) + col_loc;
            if (col_g < pc.K) {
                uint raw_w  = raw_act_buf.data[raw_tok_base + (col_g >> 1u)];
                uint bf16_x = (raw_w >> ((col_g & 1u) << 4u)) & 0xFFFFu;
                if (((bf16_x >> 7u) & 0xFFu) != 0xFFu) {
                    fp8_coop_merge_exact_fp8_bf16_product(acc, fp8_byte, bf16_x);
                }
            }
        }
    }
}

#endif // NEXTGEN_FP8_SEVEN_OCTAVE_COOP_DECODE_GLSL
