// SPDX-License-Identifier: Apache-2.0
// Shared Universal Subgroup-Agnostic (S in {8, 16, 64}) Exact N = 1 OpSDot GEMV Helper
// for Format 14 (Fp8E4M3SevenOctaveSplitDraft) — Dense 2D and 3D MoE
//   Used by: gpu_vulkan/next_gen/fp8/tier_b_sdot/gemv/gemv_fp8_exact_n1_sdot.comp,
//            gpu_vulkan/next_gen/fp8/tier_b_sdot/moe/moe_fp8_gemv_3d_exact_n1_sdot.comp
//   Calls:   sticky_i64_uvec2.glsl, fp8_seven_octave_abi.glsl, fp8_seven_octave_moe_helpers.glsl
//   Proofs:  proofs/BitLock/NextGenFp8SevenOctaveSpec.lean
//   Architecture (Core Rules 2, 4, 14, 16):
//     - Organizes threads into 32-lane virtual tile workers (`tile_worker = tid >> 5u`,
//       `lane32 = tid & 31u`) so each worker processes one [16 x 64] tile with exact 32-lane
//       escape prefix sums and inline exact BF16 Stage-A.
//     - At SPEC_SG_SIZE == 64u: 2 independent 32-lane tile workers share 1 Wave64 using
//       32-lane-scoped XOR butterflies (1..16), half-wave ballot masks (.x vs .y), and
//       half-wave exclusive-add subtraction (`raw_excl - subgroupShuffle(raw_excl, 32u)`),
//       with zero cross-worker bleed and zero WG barriers inside the K-loop.
//     - At SPEC_SG_SIZE in {8, 16}: uniform `num_iters` K-loop with `smem_sg_meta[32]`
//       LDS reductions for max_exp, nonfin, deep masks, x_lo2, and 32-lane escape prefix sums.
//     - Tight VGPR live ranges (on-demand nibble/m10 loads, unified deep-mask fallback,
//       zero cross-phase hoisting) keep post-RA VGPRs <= 48 and Pre-Sched VGPRs <= 48
//       across S in {8, 16, 64} with 0 spills and ISA < 24 KB.
#ifndef NEXTGEN_FP8_SEVEN_OCTAVE_EXACT_N1_UNIVERSAL_GLSL
#define NEXTGEN_FP8_SEVEN_OCTAVE_EXACT_N1_UNIVERSAL_GLSL

// 512 B subgroup-reduction scratch (only referenced when SPEC_SG_SIZE < 32u; dead-eliminated at S=32/64).
shared uvec4 smem_sg_meta[32u];

void run_fp8_exact_n1_universal_sdot(
    uint row_tile_idx,
    uint assign_idx,
    uint act_tok_base,
    uint row_tile_base_idx,
    uint scale_u16,
    uint out_tok_base,
    uint bias_u16_for_tid,
    bool has_bias_flag,
    bool is_first_wg
) {
    uint tid              = gl_LocalInvocationID.x;
    uint tile_worker      = tid >> 5u;
    uint lane32           = tid & 31u;
    uint row_local        = lane32 & 15u;
    uint k_half           = lane32 >> 4u;
    uint num_tile_workers = min(max(SPEC_LOCAL_SIZE_X >> 5u, 1u), 8u);
    bool worker_active    = (tile_worker < num_tile_workers);
    uint num_iters        = (pc.num_blk64 + num_tile_workers - 1u) >> uint(findLSB(num_tile_workers));
    uint sg_shift         = uint(findLSB(SPEC_SG_SIZE));
    uint sgs_per_tile     = (SPEC_SG_SIZE < 32u) ? (32u >> sg_shift) : 1u;
    bool is_hi_half64     = ((gl_SubgroupInvocationID & 32u) != 0u);

    StickyAccI64 acc = sticky_i64_zero();

    [[dont_unroll]] for (uint iter = 0u; iter < num_iters; ++iter) {
        uint blk       = tile_worker + iter * num_tile_workers;
        bool blk_valid = worker_active && (blk < pc.num_blk64);

        // Phase 1: Inline exact BF16 Stage-A for this 64-col block (32 lanes x 2 BF16 = 64 cols).
        uint col0     = (blk << 6u) + (lane32 << 1u);
        uint raw_pair = (blk_valid && col0 < pc.K) ? raw_act_buf.data[act_tok_base + (blk << 5u) + lane32] : 0u;
        uint raw0     = raw_pair & 0xFFFFu;
        uint raw1     = (blk_valid && (col0 + 1u) < pc.K) ? (raw_pair >> 16u) : 0u;
        if (worker_active) {
            smem_act_raw[(tile_worker << 5u) + lane32] = raw0 | (raw1 << 16u);
        }

        int  exp0 = -1000000;
        int  exp1 = -1000000;
        uint sig0 = 0u;
        uint sig1 = 0u;
        bool nf0  = false;
        bool nf1  = false;
        {
            uint re0 = (raw0 >> 7u) & 0xFFu;
            uint rm0 = raw0 & 0x7Fu;
            if (re0 == 0xFFu) {
                nf0 = true;
            } else if ((re0 | rm0) != 0u) {
                if (re0 == 0u) {
                    int msb = findMSB(rm0);
                    exp0 = msb - 6;
                    sig0 = rm0 << uint(7 - msb);
                } else {
                    exp0 = int(re0);
                    sig0 = 0x80u | rm0;
                }
            }
            uint re1 = (raw1 >> 7u) & 0xFFu;
            uint rm1 = raw1 & 0x7Fu;
            if (re1 == 0xFFu) {
                nf1 = true;
            } else if ((re1 | rm1) != 0u) {
                if (re1 == 0u) {
                    int msb = findMSB(rm1);
                    exp1 = msb - 6;
                    sig1 = rm1 << uint(7 - msb);
                } else {
                    exp1 = int(re1);
                    sig1 = 0x80u | rm1;
                }
            }
        }

        int  blk_max_exp;
        bool any_nf;
        if (SPEC_SG_SIZE == 64u) {
            int max_e = max(exp0, exp1);
            max_e = max(max_e, subgroupShuffleXor(max_e, 1u));
            max_e = max(max_e, subgroupShuffleXor(max_e, 2u));
            max_e = max(max_e, subgroupShuffleXor(max_e, 4u));
            max_e = max(max_e, subgroupShuffleXor(max_e, 8u));
            if (gl_SubgroupSize >= 32u) {
                max_e = max(max_e, subgroupShuffleXor(max_e, 16u));
            }
            blk_max_exp = max_e;
            uvec4 nf_bal = subgroupBallot(nf0 || nf1);
            any_nf = (is_hi_half64 ? nf_bal.y : nf_bal.x) != 0u;
        } else {
            int  sg_max_e = subgroupMax(max(exp0, exp1));
            uint sg_nf    = subgroupAny(nf0 || nf1) ? 1u : 0u;
            if (gl_SubgroupInvocationID == 0u) {
                smem_sg_meta[gl_SubgroupID] = uvec4(uint(sg_max_e), sg_nf, 0u, 0u);
            }
            barrier();
            blk_max_exp = -1000000;
            uint nf_or  = 0u;
            uint sg_tb  = tile_worker * sgs_per_tile;
            [[dont_unroll]] for (uint s = 0u; s < sgs_per_tile; ++s) {
                uvec4 meta = smem_sg_meta[sg_tb + s];
                blk_max_exp = max(blk_max_exp, int(meta.x));
                nf_or |= meta.y;
            }
            any_nf = (nf_or != 0u);
        }
        bool all_zero = (blk_max_exp == -1000000);

        uint xhi0 = 0u, xlo0 = 0u, xlo2_0 = 0u;
        uint xhi1 = 0u, xlo1 = 0u, xlo2_1 = 0u;
        uint deep_pair_bits = 0u;
        if (!all_zero) {
            if (sig0 != 0u) {
                int diff0 = blk_max_exp - exp0;
                int sm    = -int((raw0 >> 15u) & 1u);
                if (diff0 <= 6) {
                    uint mag14 = sig0 << uint(6 - diff0);
                    xhi0 = uint((int(mag14 >> 7u) ^ sm) - sm) & 0xFFu;
                    xlo0 = uint((int(mag14 & 0x7Fu) ^ sm) - sm) & 0xFFu;
                } else if (diff0 <= 13) {
                    uint mag14 = sig0 << uint(13 - diff0);
                    xlo0   = uint((int(mag14 >> 7u) ^ sm) - sm) & 0xFFu;
                    xlo2_0 = uint((int(mag14 & 0x7Fu) ^ sm) - sm) & 0xFFu;
                } else {
                    deep_pair_bits |= 1u;
                }
            }
            if (sig1 != 0u) {
                int diff1 = blk_max_exp - exp1;
                int sm    = -int((raw1 >> 15u) & 1u);
                if (diff1 <= 6) {
                    uint mag14 = sig1 << uint(6 - diff1);
                    xhi1 = uint((int(mag14 >> 7u) ^ sm) - sm) & 0xFFu;
                    xlo1 = uint((int(mag14 & 0x7Fu) ^ sm) - sm) & 0xFFu;
                } else if (diff1 <= 13) {
                    uint mag14 = sig1 << uint(13 - diff1);
                    xlo1   = uint((int(mag14 >> 7u) ^ sm) - sm) & 0xFFu;
                    xlo2_1 = uint((int(mag14 & 0x7Fu) ^ sm) - sm) & 0xFFu;
                } else {
                    deep_pair_bits |= 2u;
                }
            }
        }
        uint hi_p16  = xhi0 | (xhi1 << 8u);
        uint lo_p16  = xlo0 | (xlo1 << 8u);
        uint lo2_p16 = xlo2_0 | (xlo2_1 << 8u);
        uint hi_q32  = hi_p16 | (subgroupShuffleXor(hi_p16, 1u) << 16u);
        uint lo_q32  = lo_p16 | (subgroupShuffleXor(lo_p16, 1u) << 16u);
        uint lo2_q32 = lo2_p16 | (subgroupShuffleXor(lo2_p16, 1u) << 16u);
        if (worker_active && (lane32 & 1u) == 0u) {
            uint dst_idx = (tile_worker << 4u) + (lane32 >> 1u);
            smem_act_x_hi[dst_idx]  = hi_q32;
            smem_act_x_lo[dst_idx]  = lo_q32;
            smem_act_x_lo2[dst_idx] = lo2_q32;
        }

        uint dlo32;
        uint dhi32;
        bool any_x_lo2;
        if (SPEC_SG_SIZE == 64u) {
            uvec4 bal_lo = subgroupBallot((deep_pair_bits & 1u) != 0u);
            uvec4 bal_hi = subgroupBallot((deep_pair_bits & 2u) != 0u);
            uvec4 bal_l2 = subgroupBallot(lo2_p16 != 0u);
            dlo32     = is_hi_half64 ? bal_lo.y : bal_lo.x;
            dhi32     = is_hi_half64 ? bal_hi.y : bal_hi.x;
            any_x_lo2 = (is_hi_half64 ? bal_l2.y : bal_l2.x) != 0u;
            subgroupMemoryBarrierShared();
            subgroupBarrier();
        } else {
            uint sg_dlo = subgroupOr(((deep_pair_bits & 1u) != 0u) ? (1u << lane32) : 0u);
            uint sg_dhi = subgroupOr(((deep_pair_bits & 2u) != 0u) ? (1u << lane32) : 0u);
            uint sg_l2  = subgroupAny(lo2_p16 != 0u) ? 1u : 0u;
            barrier();
            if (gl_SubgroupInvocationID == 0u) {
                smem_sg_meta[gl_SubgroupID] = uvec4(sg_dlo, sg_dhi, sg_l2, 0u);
            }
            barrier();
            dlo32 = 0u;
            dhi32 = 0u;
            uint l2_or = 0u;
            uint sg_tb = tile_worker * sgs_per_tile;
            [[dont_unroll]] for (uint s = 0u; s < sgs_per_tile; ++s) {
                uvec4 meta = smem_sg_meta[sg_tb + s];
                dlo32 |= meta.x;
                dhi32 |= meta.y;
                l2_or |= meta.z;
            }
            any_x_lo2 = (l2_or != 0u);
        }

        // Phase 2: Exact 32-lane escape prefix sum across all 32 half-rows of this [16 x 64] tile.
        uint tile_idx = row_tile_base_idx + blk;
        uint t1_base  = pc.buf1_tiles_data_u32 + tile_idx * FP8_BUF1_TILE_STRIDE_U32;
        uint nib_off  = t1_base + FP8_BUF1_OFF_NIB4_U32 + (lane32 << 2u);
        uint esc_cnt  = 0u;
        if (blk_valid) {
            [[dont_unroll]] for (uint w = 0u; w < 4u; ++w) {
                esc_cnt += fp8_count_escape_nibbles_in_word(primary_weight_buf.data[nib_off + w]);
            }
        }
        uint esc_rank_start;
        if (SPEC_SG_SIZE == 64u) {
            uint raw_excl = subgroupExclusiveAdd(esc_cnt);
            uint hi_base  = subgroupShuffle(raw_excl, 32u);
            esc_rank_start = is_hi_half64 ? (raw_excl - hi_base) : raw_excl;
        } else {
            uint esc_in_sg  = subgroupExclusiveAdd(esc_cnt);
            uint sg_esc_sum = subgroupAdd(esc_cnt);
            barrier();
            if (gl_SubgroupInvocationID == 0u) {
                smem_sg_meta[gl_SubgroupID].x = sg_esc_sum;
            }
            barrier();
            uint sub_in_tile = lane32 >> sg_shift;
            uint sg_tb       = tile_worker * sgs_per_tile;
            uint prior_sgs   = 0u;
            [[dont_unroll]] for (uint s = 0u; s < sub_in_tile; ++s) {
                prior_sgs += smem_sg_meta[sg_tb + s].x;
            }
            esc_rank_start = prior_sgs + esc_in_sg;
        }

        // Phase 3: Unpack 8 quads -> OpSDot + exact fallback for rare deep weights / deep or nonfin acts.
        if (blk_valid) {
            uint t2_off     = secondary_weight_buf.data[pc.buf2_tile_off_u32 + tile_idx];
            uint t2_base    = pc.buf2_tiles_data_u32 + t2_off;
            uint anc_word   = primary_weight_buf.data[t1_base + (row_local >> 3u)];
            uint row_anchor = (anc_word >> ((row_local & 7u) << 2u)) & 0xFu;
            uint sign_w     = primary_weight_buf.data[t1_base + FP8_BUF1_OFF_SIGN_U32 + lane32];
            uint esc_rank   = esc_rank_start;

            int  prod_hh = 0;
            int  prod_lh = 0;
            int  prod_hl = 0;
            int  prod_ll = 0;
            int  prod_h2 = 0;
            int  prod_l2 = 0;
            uint w_deep_mask = 0u;
            uint act_qbase   = (tile_worker << 4u) + (k_half << 3u);

            [[dont_unroll]] for (uint qi = 0u; qi < 8u; ++qi) {
                uint nib_word   = primary_weight_buf.data[nib_off + (qi >> 1u)];
                uint nib_half16 = ((qi & 1u) != 0u) ? (nib_word >> 16u) : (nib_word & 0xFFFFu);
                uint m10_word   = secondary_weight_buf.data[t2_base + FP8_BUF2_OFF_M10_U32 + (lane32 << 1u) + (qi >> 2u)];
                uint m10_byte   = (m10_word >> ((qi & 3u) << 3u)) & 0xFFu;
                uint sign_nib4  = (sign_w >> (qi << 2u)) & 0xFu;

                uint hi_quad = 0u;
                uint lo_quad = 0u;
                [[unroll]] for (uint lane_i = 0u; lane_i < 4u; ++lane_i) {
                    uint nibble4  = (nib_half16 >> (lane_i << 2u)) & 0xFu;
                    uint exp_code = nibble4 >> 1u;
                    uint mant3    = ((nibble4 & 1u) << 2u) | ((m10_byte >> (lane_i << 1u)) & 3u);
                    int  sign_m   = -int((sign_nib4 >> lane_i) & 1u);

                    int w_hi = 0;
                    int w_lo = 0;
                    if (exp_code < 4u) {
                        w_hi = (int((8u | mant3) << (3u - exp_code)) ^ sign_m) - sign_m;
                    } else if (exp_code < 7u) {
                        w_lo = (int((8u | mant3) << (7u - exp_code)) ^ sign_m) - sign_m;
                    } else {
                        uint ew      = secondary_weight_buf.data[t2_base + FP8_BUF2_OFF_ESC_EXP_U32 + (esc_rank >> 3u)];
                        uint raw_exp = (ew >> ((esc_rank & 7u) << 2u)) & 0xFu;
                        esc_rank += 1u;
                        bool is_zero = (raw_exp == 0u && mant3 == 0u);
                        bool is_nan  = (raw_exp == 15u && mant3 == 7u);
                        if (!is_zero) {
                            if (!is_nan && raw_exp >= 1u && row_anchor >= raw_exp && (row_anchor - raw_exp) == 7u) {
                                w_lo = (int(8u | mant3) ^ sign_m) - sign_m;
                            } else {
                                w_deep_mask |= (1u << ((qi << 2u) + lane_i));
                            }
                        }
                    }
                    hi_quad |= (uint(w_hi) & 0xFFu) << (lane_i << 3u);
                    lo_quad |= (uint(w_lo) & 0xFFu) << (lane_i << 3u);
                }
                if (!all_zero) {
                    uint xh = smem_act_x_hi[act_qbase + qi];
                    uint xl = smem_act_x_lo[act_qbase + qi];
                    prod_hh += dotPacked4x8EXT(int(hi_quad), int(xh));
                    prod_lh += dotPacked4x8EXT(int(lo_quad), int(xh));
                    prod_hl += dotPacked4x8EXT(int(hi_quad), int(xl));
                    prod_ll += dotPacked4x8EXT(int(lo_quad), int(xl));
                    if (any_x_lo2) {
                        uint x2 = smem_act_x_lo2[act_qbase + qi];
                        prod_h2 += dotPacked4x8EXT(int(hi_quad), int(x2));
                        prod_l2 += dotPacked4x8EXT(int(lo_quad), int(x2));
                    }
                }
            }

            if (w_deep_mask != 0u || (dlo32 | dhi32) != 0u || any_nf) {
                uint k_half_rbase = k_half << 4u;
                uint x_deep_half  = 0u;
                if ((dlo32 | dhi32) != 0u) {
                    uint dlo = (dlo32 >> k_half_rbase) & 0xFFFFu;
                    uint dhi = (dhi32 >> k_half_rbase) & 0xFFFFu;
                    [[dont_unroll]] while ((dlo | dhi) != 0u) {
                        if (dlo != 0u) {
                            uint b = uint(findLSB(dlo));
                            dlo &= (dlo - 1u);
                            x_deep_half |= (1u << (b << 1u));
                        }
                        if (dhi != 0u) {
                            uint b = uint(findLSB(dhi));
                            dhi &= (dhi - 1u);
                            x_deep_half |= (1u << ((b << 1u) + 1u));
                        }
                    }
                }
                uint merge_mask = w_deep_mask | x_deep_half | (any_nf ? 0xFFFFFFFFu : 0u);
                [[dont_unroll]] while (merge_mask != 0u) {
                    uint col_in_half = uint(findLSB(merge_mask));
                    merge_mask &= (merge_mask - 1u);
                    uint col_g = (blk << 6u) + (k_half << 5u) + col_in_half;
                    if (col_g >= pc.K) {
                        break;
                    }
                    uint raw_pair_x = smem_act_raw[(tile_worker << 5u) + k_half_rbase + (col_in_half >> 1u)];
                    uint bf16_act   = (raw_pair_x >> ((col_in_half & 1u) << 4u)) & 0xFFFFu;
                    bool is_x_nf    = (((bf16_act >> 7u) & 0xFFu) == 0xFFu);
                    bool is_x_dp    = ((x_deep_half & (1u << col_in_half)) != 0u);
                    bool is_w_dp    = ((w_deep_mask & (1u << col_in_half)) != 0u);
                    if (is_w_dp || is_x_dp || is_x_nf) {
                        uint fp8_byte = fp8_moe_reconstruct_byte_at(
                            t1_base, t2_base, row_anchor, row_local, (k_half << 5u) + col_in_half, esc_rank_start
                        );
                        fp8_moe_merge_exact_fp8_bf16_product(acc, fp8_byte, bf16_act);
                    }
                }
            }

            if (!all_zero) {
                int sum_half = (((prod_hh * 16 + prod_lh) * 8 + prod_hl) * 16 + prod_ll);
                if (SPEC_SG_SIZE == 64u) {
                    int sum_tile = (gl_SubgroupSize >= 32u) ? (sum_half + subgroupShuffleXor(sum_half, 16u)) : sum_half;
                    if (k_half == 0u && sum_tile != 0) {
                        acc = sticky_merge_i64(acc, sticky_i64_from_s64(s64_from_i32(sum_tile), int(row_anchor) + blk_max_exp - 157));
                    }
                    if (any_x_lo2) {
                        int sum_lo2_half = prod_h2 * 16 + prod_l2;
                        int sum_lo2_tile = (gl_SubgroupSize >= 32u) ? (sum_lo2_half + subgroupShuffleXor(sum_lo2_half, 16u)) : sum_lo2_half;
                        if (k_half == 0u && sum_lo2_tile != 0) {
                            acc = sticky_merge_i64(acc, sticky_i64_from_s64(s64_from_i32(sum_lo2_tile), int(row_anchor) + blk_max_exp - 164));
                        }
                    }
                } else {
                    if (sum_half != 0) {
                        acc = sticky_merge_i64(acc, sticky_i64_from_s64(s64_from_i32(sum_half), int(row_anchor) + blk_max_exp - 157));
                    }
                    if (any_x_lo2) {
                        int sum_lo2_half = prod_h2 * 16 + prod_l2;
                        if (sum_lo2_half != 0) {
                            acc = sticky_merge_i64(acc, sticky_i64_from_s64(s64_from_i32(sum_lo2_half), int(row_anchor) + blk_max_exp - 164));
                        }
                    }
                }
            }
        }

        if (SPEC_SG_SIZE < 32u) {
            barrier();
        } else {
            subgroupMemoryBarrierShared();
            subgroupBarrier();
        }
    }

    // Merge the two k_half lanes' StickyAccI64 into smem_acc[tile_worker * 16 + row_local].
    if (SPEC_SG_SIZE == 64u) {
        if (gl_SubgroupSize >= 32u) {
            uvec4 other = uvec4(
                subgroupShuffleXor(acc.mag.x, 16u),
                subgroupShuffleXor(acc.mag.y, 16u),
                subgroupShuffleXor(uint(acc.exp2), 16u),
                subgroupShuffleXor(acc.flags, 16u)
            );
            if (worker_active && k_half == 0u) {
                acc = sticky_merge_i64(acc, sticky_i64_unpack_uvec4(other));
            }
        }
        if (worker_active && k_half == 0u) {
            smem_acc[tile_worker * 16u + row_local] = uvec4(acc.mag.x, acc.mag.y, uint(acc.exp2), acc.flags);
        }
        barrier();
    } else {
        if (worker_active && k_half == 0u) {
            smem_acc[tile_worker * 16u + row_local] = uvec4(acc.mag.x, acc.mag.y, uint(acc.exp2), acc.flags);
        }
        barrier();
        if (worker_active && k_half == 1u) {
            StickyAccI64 merged = sticky_merge_i64(
                sticky_i64_unpack_uvec4(smem_acc[tile_worker * 16u + row_local]),
                acc
            );
            smem_acc[tile_worker * 16u + row_local] = uvec4(merged.mag.x, merged.mag.y, uint(merged.exp2), merged.flags);
        }
        barrier();
    }

    if (tid < 16u) {
        uint row_g    = (row_tile_idx << 4u) + tid;
        uint out_bits = 0u;
        if (row_g < pc.M) {
            StickyAccI64 total = sticky_i64_zero();
            [[dont_unroll]] for (uint tw = 0u; tw < num_tile_workers; ++tw) {
                total = sticky_merge_i64(total, sticky_i64_unpack_uvec4(smem_acc[tw * 16u + tid]));
            }
            total = fp8_apply_bf16_weight_scale_sticky_i64(total, scale_u16);
            if (has_bias_flag) {
                total = sticky_merge_i64(total, sticky_i64_from_bf16_bits(bias_u16_for_tid));
            }
            uint out_dtype_id = (pc_out_dtype() == DTYPE_FP32) ? 2u : 0u;
            out_bits = (out_dtype_id == 2u)
                ? sticky_i64_to_fp32_rne(total)
                : sticky_i64_to_bf16_rne(total);
            uint slot_idx    = ((pc.flags & PC_FLAG_KULISCH_SLOT_1) != 0u) ? 1u : 0u;
            uint k_log2_ceil = (pc.K <= 1u) ? 0u : uint(findMSB(pc.K - 1u) + 1);
            if (sticky64_interval_needs_cold(total, k_log2_ceil, out_dtype_id)) {
                uint worklist_idx      = atomicAdd(kulisch_buf.data[slot_idx * 64u], 1u);
                uint worklist_word_off = 128u + (worklist_idx << 2u);
                kulisch_buf.data[worklist_word_off + 0u] = row_g;
                kulisch_buf.data[worklist_word_off + 1u] = assign_idx;
                kulisch_buf.data[worklist_word_off + 2u] = 1023u;
                kulisch_buf.data[worklist_word_off + 3u] = (total.flags >> STICKY64_ERR_EXP_SHIFT) & STICKY64_EXP_MASK;
            }
        }
        if (pc_out_dtype() == DTYPE_FP32) {
            if (row_g < pc.M) {
                out_buf.data[out_tok_base + row_g] = out_bits;
            }
        } else {
            uint partner = subgroupShuffleXor(out_bits, 1u);
            if ((tid & 1u) == 0u && row_g < pc.M) {
                out_buf.data[out_tok_base + (row_g >> 1u)] = (out_bits & 0xFFFFu) | ((partner & 0xFFFFu) << 16u);
            }
        }
    }
    if (is_first_wg && tid == 0u) {
        uint partner_slot = ((pc.flags & PC_FLAG_KULISCH_SLOT_1) != 0u) ? 0u : 1u;
        kulisch_buf.data[partner_slot * 64u] = 0u;
    }
}

#endif // NEXTGEN_FP8_SEVEN_OCTAVE_EXACT_N1_UNIVERSAL_GLSL
