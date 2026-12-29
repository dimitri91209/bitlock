// SPDX-License-Identifier: Apache-2.0
// Universal Subgroup-Agnostic Tier B (OpSDot) / Tier C (Core-1.3 SWAR) Exact Verify GEMM Body
// for Format 14 (Fp8E4M3SevenOctaveSplitDraft) across S in {8, 16, 32, 64}.
// Included by: gemm_fp8_seven_octave_verify_{sdot,swar}.comp (Core Rule 16).
#include "sticky_i64_uvec2.glsl"
#include "fp8_seven_octave_abi.glsl"

NEXTGEN_DECLARE_LOCAL_SIZE_1D();

layout(std430, binding = 0) readonly  buffer PrimaryWeightBuffer    { uint  data[]; } primary_weight_buf;
layout(std430, binding = 1) readonly  buffer SecondaryWeightBuffer  { uint  data[]; } secondary_weight_buf;
layout(std430, binding = 2) readonly  buffer SlicedActivationBuffer { uint  data[]; } activation_buf;
layout(std430, binding = 3) readonly  buffer RawActBuffer           { uint  data[]; } raw_act_buf;
layout(std430, binding = 4)           buffer OutputOrPartialsBuffer { uint  data[]; } out_buf;
layout(std430, binding = 4)           buffer PartialsU4Buffer       { uvec4 data[]; } partials_u4_buf;
layout(std430, binding = 5) readonly  buffer BiasBuffer             { uint  data[]; } bias_buf;
layout(std430, binding = 6)           buffer KulischColdBuffer      { uint  data[]; } kulisch_buf;

// 7,184 B LDS (<= 16,384 B): weights + 1-deep LDS cache + 16-token cached activations
shared uint smem_esc_prefix[32];
shared uint smem_esc_local[32];
shared uint smem_sg_tot[4];
shared uint smem_w_deep_mask[32];
shared uint smem_w_deep_packed[32]; // bit31=has_fast1, bits15..8=c32, bits7..0=fp8_b (when popcnt(w_dp_mask)==1)
shared uint smem_w_hi[256];
shared uint smem_w_lo[256];
shared uint smem_x_hi[256];
shared uint smem_x_lo[256];
shared uint smem_x_lo2[256];
shared uint smem_act_exp[16];
shared uint smem_act_dlo[16];
shared uint smem_act_dhi[16];
shared uint smem_act_flg[16];
shared uint smem_out_bf16[256];

int fp8_verify_dot4(uint w_quad, uint x_quad) {
#if defined(FP8_VERIFY_USE_SDOT)
    return dotPacked4x8EXT(int(w_quad), int(x_quad));
#else
    return fp8_swar_sdot4_i8(w_quad, x_quad);
#endif
}

uint reconstruct_fp8_byte_bc(
    uint t1_base,
    uint t2_base,
    uint row_anchor,
    uint row_local,
    uint col_local,
    uint esc_rank_halfrow
) {
    uint kh      = col_local >> 5u;
    uint c32     = col_local & 31u;
    uint hr      = (kh << 4u) + row_local;
    uint nw_idx  = c32 >> 3u;
    uint nib_idx = c32 & 7u;
    uint nib     = (primary_weight_buf.data[t1_base + FP8_BUF1_OFF_NIB4_U32 + (hr << 2u) + nw_idx] >> (nib_idx << 2u)) & 0xFu;
    uint c       = nib >> 1u;
    uint m2      = nib & 1u;
    uint s_bit   = (primary_weight_buf.data[t1_base + FP8_BUF1_OFF_SIGN_U32 + hr] >> c32) & 1u;
    uint m10_w   = secondary_weight_buf.data[t2_base + FP8_BUF2_OFF_M10_U32 + (hr << 1u) + (c32 >> 4u)];
    uint m10     = (m10_w >> ((c32 & 15u) << 1u)) & 3u;
    uint m3      = (m2 << 2u) | m10;

    uint raw_exp;
    if (c < 7u) {
        raw_exp = row_anchor - c;
    } else {
        uint prior_esc = 0u;
        [[dont_unroll]] for (uint w = 0u; w < 4u; ++w) {
            uint word  = primary_weight_buf.data[t1_base + FP8_BUF1_OFF_NIB4_U32 + (hr << 2u) + w];
            uint limit = (w < nw_idx) ? 8u : ((w == nw_idx) ? nib_idx : 0u);
            [[dont_unroll]] for (uint j = 0u; j < limit; ++j) {
                if (((word >> (j << 2u)) & 0xEu) == 0xEu) prior_esc += 1u;
            }
        }
        uint rank = esc_rank_halfrow + prior_esc;
        uint ew   = secondary_weight_buf.data[t2_base + FP8_BUF2_OFF_ESC_EXP_U32 + (rank >> 3u)];
        raw_exp   = (ew >> ((rank & 7u) << 2u)) & 0xFu;
    }
    return (s_bit << 7u) | (raw_exp << 3u) | m3;
}

void merge_exact_fp8_bf16_prod_bc(inout StickyAccI64 acc, uint fp8_byte, uint bf16_u16) {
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
            if ((acc.flags & opp_flag) != 0u) acc.flags |= STICKY64_FLAG_NAN;
            else acc.flags |= inf_flag;
        }
        return;
    }
    if (wsig == 0u || xsig == 0u) return;
    int prod = int(wsig * xsig);
    if ((ws ^ xs) != 0u) prod = -prod;
    acc = sticky_merge_i64(acc, sticky_i64_from_s64(s64_from_i32(prod), wexp + xexp));
}

void main() {
    uint row_tile_idx    = gl_WorkGroupID.x;
    uint split_k_slice   = gl_WorkGroupID.y;
    uint token_tile_idx  = gl_WorkGroupID.z;
    if (row_tile_idx >= pc.num_m_tiles) return;

    uint token_base = token_tile_idx * 16u;
    if (token_base >= pc.N) return;
    uint valid_toks = min(16u, pc.N - token_base);

    uint tid       = gl_LocalInvocationID.x;
    uint r_loc     = tid >> 4u;
    uint tok_loc   = tid & 15u;
    bool active_el = (tid < 256u) && (tok_loc < valid_toks) && (((row_tile_idx << 4u) + r_loc) < pc.M);

    bool is_split_k = (pc.flags & PC_FLAG_IS_SPLIT_K_PASS1) != 0u;
    uint blk_start  = is_split_k ? (split_k_slice * pc.split_k_tiles_per_slice) : 0u;
    uint blk_end    = is_split_k ? min(blk_start + pc.split_k_tiles_per_slice, pc.num_blk64) : pc.num_blk64;

    StickyAccI64 acc = sticky_i64_zero();
    if (tid < 32u) {
        smem_w_deep_mask[tid]   = 0u;
        smem_w_deep_packed[tid] = 0u;
    }
    barrier();

    [[dont_unroll]] for (uint blk = blk_start; blk < blk_end; ++blk) {
        uint tile_idx = row_tile_idx * pc.num_blk64 + blk;
        uint t1_base  = pc.buf1_tiles_data_u32 + tile_idx * FP8_BUF1_TILE_STRIDE_U32;
        uint t2_off   = secondary_weight_buf.data[pc.buf2_tile_off_u32 + tile_idx];
        uint t2_base  = pc.buf2_tiles_data_u32 + t2_off;
        uint anc0     = primary_weight_buf.data[t1_base + 0u];
        uint anc1     = primary_weight_buf.data[t1_base + 1u];

        // Stage 16-token activations into LDS (all 256 threads in parallel -> 16x less global BW!).
        if (tid < 256u) {
            uint t_loc = tid >> 4u;
            uint q16   = tid & 15u;
            if (t_loc < valid_toks) {
                uint ab = pc.act_sliced_base_u32 + ((token_base + t_loc) * pc.num_blk64 + blk) * FP8_ACT_BLK_STRIDE_U32;
                smem_x_hi[tid]  = activation_buf.data[ab + FP8_ACT_OFF_X_HI_U32  + q16];
                smem_x_lo[tid]  = activation_buf.data[ab + FP8_ACT_OFF_X_LO_U32  + q16];
                smem_x_lo2[tid] = activation_buf.data[ab + FP8_ACT_OFF_X_LO2_U32 + q16];
            } else {
                smem_x_hi[tid]  = 0u;
                smem_x_lo[tid]  = 0u;
                smem_x_lo2[tid] = 0u;
            }
        }
        if (tid < 16u) {
            if (tid < valid_toks) {
                uint ab = pc.act_sliced_base_u32 + ((token_base + tid) * pc.num_blk64 + blk) * FP8_ACT_BLK_STRIDE_U32;
                smem_act_exp[tid] = activation_buf.data[ab + FP8_ACT_OFF_MAX_EXP_U32];
                smem_act_dlo[tid] = activation_buf.data[ab + FP8_ACT_OFF_DEEP_LO_U32];
                smem_act_dhi[tid] = activation_buf.data[ab + FP8_ACT_OFF_DEEP_HI_U32];
                smem_act_flg[tid] = activation_buf.data[ab + FP8_ACT_OFF_FLAGS_U32];
            } else {
                smem_act_exp[tid] = 0u;
                smem_act_dlo[tid] = 0u;
                smem_act_dhi[tid] = 0u;
                smem_act_flg[tid] = FP8_ACT_FLAG_ALL_ZERO;
            }
        }

        // Unified Tier-1 64-thread parallel weight decode + subgroup-parallel escape prefix sum across SG in {8, 16, 32, 64}.
        // Wave/threads 0..31 decode q=0..3, threads 32..63 decode q=4..7; 0 redundant nib4 reloads, 1-deep LDS cache active for all SG!
        uint  hr             = tid & 31u;
        uint  half_hi        = tid >> 5u;
        uvec4 nib_w          = uvec4(0u);
        uint  cnt_lo         = 0u;
        uint  cnt_hi         = 0u;
        uint  esc_rank_start = 0u;

        if (tid < 64u) {
            uint nib_off = t1_base + FP8_BUF1_OFF_NIB4_U32 + (hr << 2u);
            nib_w = uvec4(
                primary_weight_buf.data[nib_off + 0u],
                primary_weight_buf.data[nib_off + 1u],
                primary_weight_buf.data[nib_off + 2u],
                primary_weight_buf.data[nib_off + 3u]
            );
            cnt_lo = bitCount(((nib_w.x >> 3u) & (nib_w.x >> 2u) & (nib_w.x >> 1u)) & 0x11111111u)
                   + bitCount(((nib_w.y >> 3u) & (nib_w.y >> 2u) & (nib_w.y >> 1u)) & 0x11111111u);
            cnt_hi = bitCount(((nib_w.z >> 3u) & (nib_w.z >> 2u) & (nib_w.z >> 1u)) & 0x11111111u)
                   + bitCount(((nib_w.w >> 3u) & (nib_w.w >> 2u) & (nib_w.w >> 1u)) & 0x11111111u);
            uint cnt = cnt_lo + cnt_hi;
            if (SPEC_SG_SIZE == 32u) {
                esc_rank_start = subgroupExclusiveAdd(cnt);
                if (half_hi == 0u) {
                    smem_esc_prefix[hr] = esc_rank_start;
                }
            } else if (SPEC_SG_SIZE == 64u) {
                uint scanned = subgroupExclusiveAdd((half_hi == 0u) ? cnt : 0u);
                esc_rank_start = subgroupShuffle(scanned, hr);
                if (half_hi == 0u) {
                    smem_esc_prefix[hr] = esc_rank_start;
                }
            } else {
                // SPEC_SG_SIZE in {8, 16}: subgroup-parallel local scan (no serial 32-step loop)
                if (half_hi == 0u) {
                    uint loc_excl = subgroupExclusiveAdd(cnt);
                    uint sg_tot   = subgroupAdd(cnt);
                    smem_esc_local[hr] = loc_excl;
                    if (gl_SubgroupInvocationID == 0u) {
                        uint sg_shift = (SPEC_SG_SIZE == 8u) ? 3u : 4u;
                        smem_sg_tot[hr >> sg_shift] = sg_tot;
                    }
                }
            }
        }
        if (SPEC_SG_SIZE < 32u) {
            barrier();
            if (tid < 64u) {
                uint sg_shift = (SPEC_SG_SIZE == 8u) ? 3u : 4u;
                uint hr_sg    = hr >> sg_shift;
                uint sg_off   = 0u;
                [[dont_unroll]] for (uint s = 0u; s < hr_sg; ++s) {
                    sg_off += smem_sg_tot[s];
                }
                esc_rank_start = smem_esc_local[hr] + sg_off;
                if (half_hi == 0u) {
                    smem_esc_prefix[hr] = esc_rank_start;
                }
            }
        }

        if (tid < 64u) {
            uint kh         = hr >> 4u;
            uint r          = hr & 15u;
            uint row_anchor = fp8_extract_row_anchor_exp(anc0, anc1, r);
            uint sign_w     = primary_weight_buf.data[t1_base + FP8_BUF1_OFF_SIGN_U32 + hr];
            uint m10_w      = secondary_weight_buf.data[t2_base + FP8_BUF2_OFF_M10_U32 + (hr << 1u) + half_hi];
            uint esc_base   = t2_base + FP8_BUF2_OFF_ESC_EXP_U32;
            uint esc_rank   = esc_rank_start + ((half_hi != 0u) ? cnt_lo : 0u);
            uint half_cnt   = (half_hi != 0u) ? cnt_hi : cnt_lo;
            uint esc_w0_idx = esc_rank >> 3u;
            uint esc_w0     = (half_cnt != 0u) ? secondary_weight_buf.data[esc_base + esc_w0_idx] : 0u;
            uint w_dp_mask  = 0u;
            uint w_dp_cnt   = 0u;
            uint w_dp_fast  = 0u;
            uint q_base     = half_hi << 2u;

            [[dont_unroll]] for (uint qi = 0u; qi < 4u; ++qi) {
                uint q          = q_base + qi;
                uint nw         = (half_hi == 0u) ? ((qi < 2u) ? nib_w.x : nib_w.y) : ((qi < 2u) ? nib_w.z : nib_w.w);
                uint nib_half16 = ((qi & 1u) != 0u) ? (nw >> 16u) : (nw & 0xFFFFu);
                uint m10_byte   = (m10_w >> (qi << 3u)) & 0xFFu;
                uint s_nib4     = (sign_w >> (q << 2u)) & 0xFu;

                uint hi_q = 0u;
                uint lo_q = 0u;
                [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                    uint nib = (nib_half16 >> (i << 2u)) & 0xFu;
                    uint c   = nib >> 1u;
                    uint m2  = nib & 1u;
                    uint m10 = (m10_byte >> (i << 1u)) & 3u;
                    uint m3  = (m2 << 2u) | m10;
                    uint sb  = (s_nib4 >> i) & 1u;
                    int  sm  = -int(sb);
                    int wh = 0;
                    int wl = 0;
                    if (c < 4u) {
                        wh = (int((8u | m3) << (3u - c)) ^ sm) - sm;
                    } else if (c < 7u) {
                        wl = (int((8u | m3) << (7u - c)) ^ sm) - sm;
                    } else {
                        uint ew_idx  = esc_rank >> 3u;
                        uint ew      = (ew_idx == esc_w0_idx) ? esc_w0 : secondary_weight_buf.data[esc_base + ew_idx];
                        uint raw_exp = (ew >> ((esc_rank & 7u) << 2u)) & 0xFu;
                        esc_rank += 1u;
                        bool is_zero = (raw_exp == 0u && m3 == 0u);
                        bool is_nan  = (raw_exp == 15u && m3 == 7u);
                        if (!is_zero) {
                            if (!is_nan && raw_exp >= 1u && row_anchor >= raw_exp && (row_anchor - raw_exp) == 7u) {
                                wl = (int(8u | m3) ^ sm) - sm;
                            } else {
                                uint c32_loc = (q << 2u) + i;
                                w_dp_mask |= (1u << c32_loc);
                                if (w_dp_cnt == 0u) {
                                    w_dp_fast = 0x80000000u | (c32_loc << 8u) | (sb << 7u) | (raw_exp << 3u) | m3;
                                }
                                w_dp_cnt += 1u;
                            }
                        }
                    }
                    hi_q |= (uint(wh) & 0xFFu) << (i << 3u);
                    lo_q |= (uint(wl) & 0xFFu) << (i << 3u);
                }
                uint dst = r * 16u + (kh << 3u) + q;
                smem_w_hi[dst] = hi_q;
                smem_w_lo[dst] = lo_q;
            }
            if (w_dp_mask != 0u) {
                atomicOr(smem_w_deep_mask[hr], w_dp_mask);
                if (w_dp_cnt == 1u) {
                    uint prev = atomicCompSwap(smem_w_deep_packed[hr], 0u, w_dp_fast);
                    if (prev != 0u) {
                        atomicExchange(smem_w_deep_packed[hr], 0x40000000u); // >1 deep across both halves
                    }
                } else {
                    atomicExchange(smem_w_deep_packed[hr], 0x40000000u);
                }
            }
        }
        barrier();

        if (active_el) {
            uint a_flg   = smem_act_flg[tok_loc];
            uint row_anc = fp8_extract_row_anchor_exp(anc0, anc1, r_loc);
            uint x_base  = tok_loc << 4u;
            uint w_base  = r_loc << 4u;

            if ((a_flg & FP8_ACT_FLAG_ALL_ZERO) == 0u) {
                int p_hh = 0;
                int p_hl = 0;
                int p_lh = 0;
                int p_ll = 0;
                int p_h2 = 0;
                int p_l2 = 0;
                bool has_xlo2 = ((a_flg & FP8_ACT_FLAG_HAS_X_LO2) != 0u);
                [[dont_unroll]] for (uint q = 0u; q < 16u; q += 4u) {
                    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                        uint qj = q + j;
                        uint wh = smem_w_hi[w_base + qj];
                        uint wl = smem_w_lo[w_base + qj];
                        uint xh = smem_x_hi[x_base + qj];
                        uint xl = smem_x_lo[x_base + qj];
                        p_hh += fp8_verify_dot4(wh, xh);
                        p_lh += fp8_verify_dot4(wl, xh);
                        p_hl += fp8_verify_dot4(wh, xl);
                        p_ll += fp8_verify_dot4(wl, xl);
                        if (has_xlo2) {
                            uint x2 = smem_x_lo2[x_base + qj];
                            p_h2 += fp8_verify_dot4(wh, x2);
                            p_l2 += fp8_verify_dot4(wl, x2);
                        }
                    }
                }
                int act_exp = int(smem_act_exp[tok_loc]);
                int s_tile = (((p_hh * 16 + p_lh) * 8 + p_hl) * 16 + p_ll);
                if (s_tile != 0) {
                    acc = sticky_merge_i64(acc, sticky_i64_from_s64(s64_from_i32(s_tile), int(row_anc) + act_exp - 157));
                }
                if (has_xlo2) {
                    int s_lo2 = p_h2 * 16 + p_l2;
                    if (s_lo2 != 0) {
                        acc = sticky_merge_i64(acc, sticky_i64_from_s64(s64_from_i32(s_lo2), int(row_anc) + act_exp - 164));
                    }
                }
            }

            // Disjoint rare deep weights / deep activations / non-finite exact StickyAccI64 merge.
            uint d_lo    = smem_act_dlo[tok_loc];
            uint d_hi    = smem_act_dhi[tok_loc];
            bool tok_nf  = ((a_flg & FP8_ACT_FLAG_HAS_NONFIN) != 0u);
            uint raw_tok = pc.act_raw_bf16_base_u32 + (pc.token_offset + token_base + tok_loc) * pc.raw_act_token_stride_u32;

            [[dont_unroll]] for (uint kh = 0u; kh < 2u; ++kh) {
                uint hr      = (kh << 4u) + r_loc;
                uint x_dmask = (kh == 0u) ? d_lo : d_hi;
                uint w_dmask = smem_w_deep_mask[hr];
                uint w_fast  = smem_w_deep_packed[hr];
                if ((w_fast & 0x80000000u) != 0u && x_dmask == 0u && !tok_nf) {
                    // 1-deep LDS fast-path (96%+ of half-rows: 0 global weight re-reads, 0 escape scan!)
                    uint c32   = (w_fast >> 8u) & 31u;
                    uint col_g = (blk << 6u) + (kh << 5u) + c32;
                    if (col_g < pc.K) {
                        uint raw_w  = raw_act_buf.data[raw_tok + (col_g >> 1u)];
                        uint bf16_x = (raw_w >> ((col_g & 1u) << 4u)) & 0xFFFFu;
                        merge_exact_fp8_bf16_prod_bc(acc, w_fast & 0xFFu, bf16_x);
                    }
                } else {
                    uint check_m = x_dmask | w_dmask | (tok_nf ? 0xFFFFFFFFu : 0u);
                    if (check_m != 0u) {
                        uint esc_r0 = smem_esc_prefix[hr];
                        [[dont_unroll]] while (check_m != 0u) {
                            uint c32 = uint(findLSB(check_m));
                            check_m &= (check_m - 1u);
                            uint col_loc = (kh << 5u) + c32;
                            uint col_g   = (blk << 6u) + col_loc;
                            if (col_g >= pc.K) break;

                            uint raw_w   = raw_act_buf.data[raw_tok + (col_g >> 1u)];
                            uint bf16_x  = (raw_w >> ((col_g & 1u) << 4u)) & 0xFFFFu;
                            bool is_x_nf = (((bf16_x >> 7u) & 0xFFu) == 0xFFu);
                            bool is_x_dp = ((x_dmask & (1u << c32)) != 0u);
                            bool is_w_dp = ((w_dmask & (1u << c32)) != 0u);
                            if (is_w_dp || is_x_dp || is_x_nf) {
                                uint fp8_b = reconstruct_fp8_byte_bc(t1_base, t2_base, row_anc, r_loc, col_loc, esc_r0);
                                merge_exact_fp8_bf16_prod_bc(acc, fp8_b, bf16_x);
                            }
                        }
                    }
                }
            }
        }
        barrier();
        if (tid < 32u) {
            smem_w_deep_mask[tid]   = 0u;
            smem_w_deep_packed[tid] = 0u;
        }
        barrier();
    }

    if (is_split_k) {
        if (active_el) {
            uint row_g   = (row_tile_idx << 4u) + r_loc;
            uint out_idx = split_k_slice * pc.split_k_output_stride_u32 + (token_base + tok_loc) * pc.M + row_g;
            partials_u4_buf.data[out_idx] = uvec4(acc.mag.x, acc.mag.y, uint(acc.exp2), acc.flags);
        }
    } else {
        bool out_f32 = (pc_out_dtype() == DTYPE_FP32);
        uint enc     = 0u;
        if (active_el) {
            uint row_g       = (row_tile_idx << 4u) + r_loc;
            StickyAccI64 tot = fp8_apply_bf16_weight_scale_sticky_i64(acc, pc.weight_scale_bf16_u32 & 0xFFFFu);
            if ((pc.flags & PC_FLAG_HAS_BIAS) != 0u) {
                uint bw   = bias_buf.data[pc.bias_word_offset + (row_g >> 1u)];
                uint bu16 = (bw >> ((row_g & 1u) << 4u)) & 0xFFFFu;
                tot = sticky_merge_i64(tot, sticky_i64_from_bf16_bits(bu16));
            }
            if (out_f32) {
                uint tok_out_base = (pc.token_offset + token_base + tok_loc) * pc.out_row_stride_u32;
                out_buf.data[tok_out_base + row_g] = sticky_i64_to_fp32_rne(tot);
            } else {
                enc = sticky_i64_to_bf16_rne(tot);
            }
            uint slot_idx    = ((pc.flags & PC_FLAG_KULISCH_SLOT_1) != 0u) ? 1u : 0u;
            uint k_log2_ceil = (pc.K <= 1u) ? 0u : uint(findMSB(pc.K - 1u) + 1);
            if (sticky64_interval_needs_cold(tot, k_log2_ceil, out_f32 ? 2u : 0u)) {
                uint worklist_idx      = atomicAdd(kulisch_buf.data[slot_idx * 64u], 1u);
                uint worklist_word_off = 128u + (worklist_idx << 2u);
                kulisch_buf.data[worklist_word_off + 0u] = row_g;
                kulisch_buf.data[worklist_word_off + 1u] = token_base + tok_loc;
                kulisch_buf.data[worklist_word_off + 2u] = 1023u;
                kulisch_buf.data[worklist_word_off + 3u] = (tot.flags >> STICKY64_ERR_EXP_SHIFT) & STICKY64_EXP_MASK;
            }
        }
        if (!out_f32) {
            if (tid < 256u) smem_out_bf16[tid] = enc;
            barrier();
            if (tid < 128u) {
                uint r_pair  = (tid >> 4u) << 1u;
                uint t_loc   = tid & 15u;
                uint row_g   = (row_tile_idx << 4u) + r_pair;
                if (t_loc < valid_toks && row_g < pc.M) {
                    uint lo16 = smem_out_bf16[r_pair * 16u + t_loc] & 0xFFFFu;
                    uint hi16 = ((row_g + 1u) < pc.M) ? (smem_out_bf16[(r_pair + 1u) * 16u + t_loc] & 0xFFFFu) : 0u;
                    uint tok_out_base = (pc.token_offset + token_base + t_loc) * pc.out_row_stride_u32;
                    out_buf.data[tok_out_base + (row_g >> 1u)] = lo16 | (hi16 << 16u);
                }
            }
        }
    }
    if (!is_split_k && gl_WorkGroupID == uvec3(0u) && tid == 0u) {
        uint partner_slot = ((pc.flags & PC_FLAG_KULISCH_SLOT_1) != 0u) ? 0u : 1u;
        kulisch_buf.data[partner_slot * 64u] = 0u;
    }
}
