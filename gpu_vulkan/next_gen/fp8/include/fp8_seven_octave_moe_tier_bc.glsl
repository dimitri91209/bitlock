// SPDX-License-Identifier: Apache-2.0
// Universal Subgroup-Agnostic Tier B (OpSDot) / Tier C (Core-1.3 SWAR) 3D MoE Body
//   for Format 14 (Fp8E4M3SevenOctaveSplitDraft) across SG in {8, 16, 32, 64}.
//   Used by: gpu_vulkan/next_gen/fp8/moe/moe_gemm_3d_fp8_seven_octave_{sdot,swar}.comp
//   Calls:   sticky_i64_uvec2.glsl, fp8_seven_octave_abi.glsl, fp8_seven_octave_moe_helpers.glsl
//   Proofs:  proofs/BitLock/NextGenFp8SevenOctaveSpec.lean
//   Core Rules 2, 4, 14, 16:
//     - Direct-route over `{act_tok, expert_id}` pairs in binding 5 (`aux_routes_buf`),
//       one workgroup per `(row_tile_idx, assign_idx)` -> zero write conflicts, zero host sync.
//     - Exact per-expert BF16 weight_scale read from `primary_weight_buf[moe_expert_desc_u32 + (eid>>1)]`
//       when `moe_expert_desc_u32 != 0xFFFFFFFFu`, else `pc.weight_scale_bf16_u32`.
//     - Reuses shared Stage-A `act_preslice_fp8_bf16_verify` output (`activation_buf`),
//       62-bit StickyAccI64 cross-tile merge, single final RNE cast (0 OpTypeFloat, 0 Int64).
#ifndef NEXTGEN_FP8_SEVEN_OCTAVE_MOE_TIER_BC_GLSL
#define NEXTGEN_FP8_SEVEN_OCTAVE_MOE_TIER_BC_GLSL

#include "sticky_i64_uvec2.glsl"
#include "fp8_seven_octave_abi.glsl"

NEXTGEN_DECLARE_LOCAL_SIZE_1D();

// Layout E (7 SSBOs; binding 6 = kulisch_buf)
layout(std430, binding = 0) readonly  buffer PrimaryWeightBuffer    { uint  data[]; } primary_weight_buf;
layout(std430, binding = 1) readonly  buffer SecondaryWeightBuffer  { uint  data[]; } secondary_weight_buf;
layout(std430, binding = 2) readonly  buffer SlicedActivationBuffer { uint  data[]; } activation_buf;
layout(std430, binding = 3) readonly  buffer RawActBuffer           { uint  data[]; } raw_act_buf;
layout(std430, binding = 4) writeonly buffer OutputBuffer           { uint  data[]; } out_buf;
layout(std430, binding = 5) readonly  buffer AuxRoutesBuffer        { uint  data[]; } aux_routes_buf;
layout(std430, binding = 6)           buffer KulischColdBuffer      { uint  data[]; } kulisch_buf;

#include "fp8_seven_octave_moe_helpers.glsl"

// 5,456 B LDS (<= 16,384 B): 1 token x 16 weight rows, 1-deep LDS fast-path for all SG in {8, 16, 32, 64}.
shared uint smem_esc_prefix[32];
shared uint smem_esc_local[32];
shared uint smem_sg_tot[4];
shared uint smem_w_deep_mask[32];
shared uint smem_w_deep_packed[32];
shared uint smem_w_hi[256];
shared uint smem_w_lo[256];
shared uint smem_x_hi[16];
shared uint smem_x_lo[16];
shared uint smem_x_lo2[16];
shared uint smem_act_meta[4]; // [0]=max_exp, [1]=deep_lo, [2]=deep_hi, [3]=flags
shared uint smem_out_bf16[16];

int fp8_moe_dot4(uint weight_quad, uint act_quad) {
#if defined(FP8_MOE_USE_SDOT)
    return dotPacked4x8EXT(int(weight_quad), int(act_quad));
#else
    return fp8_swar_sdot4_i8(weight_quad, act_quad);
#endif
}

void main() {
    uint row_tile_idx = gl_WorkGroupID.x;
    uint assign_idx   = gl_WorkGroupID.y;
    if (row_tile_idx >= pc.num_m_tiles || assign_idx >= pc.N) return;

    uint route_base = pc.aux_word_offset + (assign_idx << 1u);
    uint act_tok    = aux_routes_buf.data[route_base + 0u];
    uint expert_id  = aux_routes_buf.data[route_base + 1u];
    if (expert_id >= pc.num_experts_or_survivors) {
        if (row_tile_idx == 0u && assign_idx == 0u && gl_LocalInvocationID.x == 0u) {
            uint partner_slot = ((pc.flags & PC_FLAG_KULISCH_SLOT_1) != 0u) ? 0u : 1u;
            kulisch_buf.data[partner_slot * 64u] = 0u;
        }
        return;
    }

    uint tid           = gl_LocalInvocationID.x;
    uint row_local     = tid;
    uint row_global    = (row_tile_idx << 4u) + row_local;
    bool row_active    = (tid < 16u) && (row_global < pc.M);
    uint tiles_per_exp = pc.num_m_tiles * pc.num_blk64;
    uint exp_tile_base = expert_id * tiles_per_exp;
    uint row_tile_base = exp_tile_base + row_tile_idx * pc.num_blk64;
    uint raw_tok_base  = pc.act_raw_bf16_base_u32 + act_tok * pc.raw_act_token_stride_u32;

    StickyAccI64 row_acc = sticky_i64_zero();
    if (tid < 32u) {
        smem_w_deep_mask[tid]   = 0u;
        smem_w_deep_packed[tid] = 0u;
    }
    barrier();

    [[dont_unroll]] for (uint blk = 0u; blk < pc.num_blk64; ++blk) {
        uint tile_idx       = row_tile_base + blk;
        uint tile_buf1_base = pc.buf1_tiles_data_u32 + tile_idx * FP8_BUF1_TILE_STRIDE_U32;
        uint tile_buf2_off  = secondary_weight_buf.data[pc.buf2_tile_off_u32 + tile_idx];
        uint tile_buf2_base = pc.buf2_tiles_data_u32 + tile_buf2_off;
        uint anchor_word0   = primary_weight_buf.data[tile_buf1_base + 0u];
        uint anchor_word1   = primary_weight_buf.data[tile_buf1_base + 1u];

        // Stage single routed token's 64-col activation slices into LDS.
        if (tid < 16u) {
            uint act_base = pc.act_sliced_base_u32 + (act_tok * pc.num_blk64 + blk) * FP8_ACT_BLK_STRIDE_U32;
            smem_x_hi[tid]  = activation_buf.data[act_base + FP8_ACT_OFF_X_HI_U32  + tid];
            smem_x_lo[tid]  = activation_buf.data[act_base + FP8_ACT_OFF_X_LO_U32  + tid];
            smem_x_lo2[tid] = activation_buf.data[act_base + FP8_ACT_OFF_X_LO2_U32 + tid];
            if (tid < 4u) {
                smem_act_meta[tid] = activation_buf.data[act_base + FP8_ACT_OFF_MAX_EXP_U32 + tid];
            }
        }

        // Parallel 64-thread weight decode with subgroup-assisted escape prefix scan (SG in {8, 16, 32, 64}).
        uint  half_row_idx   = tid & 31u;
        uint  half_hi        = tid >> 5u;
        uvec4 nib_words      = uvec4(0u);
        uint  cnt_lo         = 0u;
        uint  cnt_hi         = 0u;
        uint  esc_rank_start = 0u;

        if (tid < 64u) {
            uint nib_off = tile_buf1_base + FP8_BUF1_OFF_NIB4_U32 + (half_row_idx << 2u);
            nib_words = uvec4(
                primary_weight_buf.data[nib_off + 0u],
                primary_weight_buf.data[nib_off + 1u],
                primary_weight_buf.data[nib_off + 2u],
                primary_weight_buf.data[nib_off + 3u]
            );
            cnt_lo = fp8_count_escape_nibbles_in_word(nib_words.x)
                   + fp8_count_escape_nibbles_in_word(nib_words.y);
            cnt_hi = fp8_count_escape_nibbles_in_word(nib_words.z)
                   + fp8_count_escape_nibbles_in_word(nib_words.w);
            uint half_total = cnt_lo + cnt_hi;
            if (SPEC_SG_SIZE == 32u) {
                esc_rank_start = subgroupExclusiveAdd(half_total);
                if (half_hi == 0u) {
                    smem_esc_prefix[half_row_idx] = esc_rank_start;
                }
            } else if (SPEC_SG_SIZE == 64u) {
                uint scanned = subgroupExclusiveAdd((half_hi == 0u) ? half_total : 0u);
                esc_rank_start = subgroupShuffle(scanned, half_row_idx);
                if (half_hi == 0u) {
                    smem_esc_prefix[half_row_idx] = esc_rank_start;
                }
            } else {
                if (half_hi == 0u) {
                    uint local_excl = subgroupExclusiveAdd(half_total);
                    uint sg_total   = subgroupAdd(half_total);
                    smem_esc_local[half_row_idx] = local_excl;
                    if (gl_SubgroupInvocationID == 0u) {
                        uint sg_shift = (SPEC_SG_SIZE == 8u) ? 3u : 4u;
                        smem_sg_tot[half_row_idx >> sg_shift] = sg_total;
                    }
                }
            }
        }
        if (SPEC_SG_SIZE < 32u) {
            barrier();
            if (tid < 64u) {
                uint sg_shift = (SPEC_SG_SIZE == 8u) ? 3u : 4u;
                uint hr_sg    = half_row_idx >> sg_shift;
                uint sg_off   = 0u;
                [[dont_unroll]] for (uint sg_i = 0u; sg_i < hr_sg; ++sg_i) {
                    sg_off += smem_sg_tot[sg_i];
                }
                esc_rank_start = smem_esc_local[half_row_idx] + sg_off;
                if (half_hi == 0u) {
                    smem_esc_prefix[half_row_idx] = esc_rank_start;
                }
            }
        }

        if (tid < 64u) {
            uint k_half     = half_row_idx >> 4u;
            uint row_in_t   = half_row_idx & 15u;
            uint row_anchor = fp8_extract_row_anchor_exp(anchor_word0, anchor_word1, row_in_t);
            uint sign_word  = primary_weight_buf.data[tile_buf1_base + FP8_BUF1_OFF_SIGN_U32 + half_row_idx];
            uint m10_word   = secondary_weight_buf.data[tile_buf2_base + FP8_BUF2_OFF_M10_U32 + (half_row_idx << 1u) + half_hi];
            uint esc_base   = tile_buf2_base + FP8_BUF2_OFF_ESC_EXP_U32;
            uint esc_rank   = esc_rank_start + ((half_hi != 0u) ? cnt_lo : 0u);
            uint half_cnt   = (half_hi != 0u) ? cnt_hi : cnt_lo;
            uint esc_w0_idx = esc_rank >> 3u;
            uint esc_w0     = (half_cnt != 0u) ? secondary_weight_buf.data[esc_base + esc_w0_idx] : 0u;
            uint deep_mask  = 0u;
            uint deep_cnt   = 0u;
            uint deep_fast  = 0u;
            uint quad_base  = half_hi << 2u;

            [[dont_unroll]] for (uint qi = 0u; qi < 4u; ++qi) {
                uint quad_idx   = quad_base + qi;
                uint nib_word   = (half_hi == 0u) ? ((qi < 2u) ? nib_words.x : nib_words.y)
                                                  : ((qi < 2u) ? nib_words.z : nib_words.w);
                uint nib_half16 = ((qi & 1u) != 0u) ? (nib_word >> 16u) : (nib_word & 0xFFFFu);
                uint m10_byte   = (m10_word >> (qi << 3u)) & 0xFFu;
                uint sign_nib4  = (sign_word >> (quad_idx << 2u)) & 0xFu;

                uint hi_quad = 0u;
                uint lo_quad = 0u;
                [[unroll]] for (uint lane_i = 0u; lane_i < 4u; ++lane_i) {
                    uint nibble4  = (nib_half16 >> (lane_i << 2u)) & 0xFu;
                    uint exp_code = nibble4 >> 1u;
                    uint mant2    = nibble4 & 1u;
                    uint mant10   = (m10_byte >> (lane_i << 1u)) & 3u;
                    uint mant3    = (mant2 << 2u) | mant10;
                    uint sign_bit = (sign_nib4 >> lane_i) & 1u;
                    int  sign_m   = -int(sign_bit);
                    int  w_hi     = 0;
                    int  w_lo     = 0;
                    if (exp_code < 4u) {
                        w_hi = (int((8u | mant3) << (3u - exp_code)) ^ sign_m) - sign_m;
                    } else if (exp_code < 7u) {
                        w_lo = (int((8u | mant3) << (7u - exp_code)) ^ sign_m) - sign_m;
                    } else {
                        uint ew_idx  = esc_rank >> 3u;
                        uint ew      = (ew_idx == esc_w0_idx) ? esc_w0 : secondary_weight_buf.data[esc_base + ew_idx];
                        uint raw_exp = (ew >> ((esc_rank & 7u) << 2u)) & 0xFu;
                        esc_rank += 1u;
                        bool is_zero = (raw_exp == 0u && mant3 == 0u);
                        bool is_nan  = (raw_exp == 15u && mant3 == 7u);
                        if (!is_zero) {
                            if (!is_nan && raw_exp >= 1u && row_anchor >= raw_exp && (row_anchor - raw_exp) == 7u) {
                                w_lo = (int(8u | mant3) ^ sign_m) - sign_m;
                            } else {
                                uint col_in_half = (quad_idx << 2u) + lane_i;
                                deep_mask |= (1u << col_in_half);
                                if (deep_cnt == 0u) {
                                    deep_fast = 0x80000000u | (col_in_half << 8u) | (sign_bit << 7u) | (raw_exp << 3u) | mant3;
                                }
                                deep_cnt += 1u;
                            }
                        }
                    }
                    hi_quad |= (uint(w_hi) & 0xFFu) << (lane_i << 3u);
                    lo_quad |= (uint(w_lo) & 0xFFu) << (lane_i << 3u);
                }
                uint lds_dst = row_in_t * 16u + (k_half << 3u) + quad_idx;
                smem_w_hi[lds_dst] = hi_quad;
                smem_w_lo[lds_dst] = lo_quad;
            }
            if (deep_mask != 0u) {
                atomicOr(smem_w_deep_mask[half_row_idx], deep_mask);
                if (deep_cnt == 1u) {
                    uint prev = atomicCompSwap(smem_w_deep_packed[half_row_idx], 0u, deep_fast);
                    if (prev != 0u) {
                        atomicExchange(smem_w_deep_packed[half_row_idx], 0x40000000u);
                    }
                } else {
                    atomicExchange(smem_w_deep_packed[half_row_idx], 0x40000000u);
                }
            }
        }
        barrier();

        if (row_active) {
            uint act_flags  = smem_act_meta[3];
            uint row_anchor = fp8_extract_row_anchor_exp(anchor_word0, anchor_word1, row_local);
            uint w_base     = row_local << 4u;

            if ((act_flags & FP8_ACT_FLAG_ALL_ZERO) == 0u) {
                int  prod_hh = 0;
                int  prod_hl = 0;
                int  prod_lh = 0;
                int  prod_ll = 0;
                int  prod_h2 = 0;
                int  prod_l2 = 0;
                bool has_lo2 = ((act_flags & FP8_ACT_FLAG_HAS_X_LO2) != 0u);
                [[dont_unroll]] for (uint q_base = 0u; q_base < 16u; q_base += 4u) {
                    [[unroll]] for (uint step = 0u; step < 4u; ++step) {
                        uint qi = q_base + step;
                        uint wh = smem_w_hi[w_base + qi];
                        uint wl = smem_w_lo[w_base + qi];
                        uint xh = smem_x_hi[qi];
                        uint xl = smem_x_lo[qi];
                        prod_hh += fp8_moe_dot4(wh, xh);
                        prod_lh += fp8_moe_dot4(wl, xh);
                        prod_hl += fp8_moe_dot4(wh, xl);
                        prod_ll += fp8_moe_dot4(wl, xl);
                        if (has_lo2) {
                            uint x2 = smem_x_lo2[qi];
                            prod_h2 += fp8_moe_dot4(wh, x2);
                            prod_l2 += fp8_moe_dot4(wl, x2);
                        }
                    }
                }
                int act_exp = int(smem_act_meta[0]);
                int sum_primary = (((prod_hh * 16 + prod_lh) * 8 + prod_hl) * 16 + prod_ll);
                if (sum_primary != 0) {
                    row_acc = sticky_merge_i64(
                        row_acc,
                        sticky_i64_from_s64(s64_from_i32(sum_primary), int(row_anchor) + act_exp - 157)
                    );
                }
                if (has_lo2) {
                    int sum_lo2 = prod_h2 * 16 + prod_l2;
                    if (sum_lo2 != 0) {
                        row_acc = sticky_merge_i64(
                            row_acc,
                            sticky_i64_from_s64(s64_from_i32(sum_lo2), int(row_anchor) + act_exp - 164)
                        );
                    }
                }
            }

            // Disjoint rare deep weights / deep activations / non-finite exact StickyAccI64 merge.
            uint deep_lo   = smem_act_meta[1];
            uint deep_hi   = smem_act_meta[2];
            bool tok_nf    = ((act_flags & FP8_ACT_FLAG_HAS_NONFIN) != 0u);
            [[dont_unroll]] for (uint k_half = 0u; k_half < 2u; ++k_half) {
                uint half_row_idx = (k_half << 4u) + row_local;
                uint x_deep_mask  = (k_half == 0u) ? deep_lo : deep_hi;
                uint w_deep_mask  = smem_w_deep_mask[half_row_idx];
                uint w_fast       = smem_w_deep_packed[half_row_idx];
                if ((w_fast & 0x80000000u) != 0u && x_deep_mask == 0u && !tok_nf) {
                    uint col_in_half = (w_fast >> 8u) & 31u;
                    uint col_global  = (blk << 6u) + (k_half << 5u) + col_in_half;
                    if (col_global < pc.K) {
                        uint raw_word = raw_act_buf.data[raw_tok_base + (col_global >> 1u)];
                        uint bf16_act = (raw_word >> ((col_global & 1u) << 4u)) & 0xFFFFu;
                        fp8_moe_merge_exact_fp8_bf16_product(row_acc, w_fast & 0xFFu, bf16_act);
                    }
                } else {
                    uint check_mask = x_deep_mask | w_deep_mask | (tok_nf ? 0xFFFFFFFFu : 0u);
                    if (check_mask != 0u) {
                        uint esc_r0 = smem_esc_prefix[half_row_idx];
                        [[dont_unroll]] while (check_mask != 0u) {
                            uint col_in_half = uint(findLSB(check_mask));
                            check_mask &= (check_mask - 1u);
                            uint col_local  = (k_half << 5u) + col_in_half;
                            uint col_global = (blk << 6u) + col_local;
                            if (col_global >= pc.K) break;

                            uint raw_word = raw_act_buf.data[raw_tok_base + (col_global >> 1u)];
                            uint bf16_act = (raw_word >> ((col_global & 1u) << 4u)) & 0xFFFFu;
                            bool is_x_nf  = (((bf16_act >> 7u) & 0xFFu) == 0xFFu);
                            bool is_x_dp  = ((x_deep_mask & (1u << col_in_half)) != 0u);
                            bool is_w_dp  = ((w_deep_mask & (1u << col_in_half)) != 0u);
                            if (is_w_dp || is_x_dp || is_x_nf) {
                                uint fp8_byte = fp8_moe_reconstruct_byte_at(
                                    tile_buf1_base, tile_buf2_base, row_anchor, row_local, col_local, esc_r0
                                );
                                fp8_moe_merge_exact_fp8_bf16_product(row_acc, fp8_byte, bf16_act);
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

    uint scale_u16 = (pc.moe_expert_desc_u32 != FP8_EXPERT_DESC_ABSENT_U32)
        ? fp8_extract_expert_scale_bf16(
            primary_weight_buf.data[pc.moe_expert_desc_u32 + (expert_id >> 1u)],
            expert_id
        )
        : (pc.weight_scale_bf16_u32 & 0xFFFFu);
    bool out_f32 = (pc_out_dtype() == DTYPE_FP32);
    uint enc     = 0u;
    if (row_active) {
        StickyAccI64 scaled_acc = fp8_apply_bf16_weight_scale_sticky_i64(row_acc, scale_u16);
        if (out_f32) {
            out_buf.data[assign_idx * pc.out_row_stride_u32 + row_global] = sticky_i64_to_fp32_rne(scaled_acc);
        } else {
            enc = sticky_i64_to_bf16_rne(scaled_acc);
        }
        uint slot_idx    = ((pc.flags & PC_FLAG_KULISCH_SLOT_1) != 0u) ? 1u : 0u;
        uint k_log2_ceil = (pc.K <= 1u) ? 0u : uint(findMSB(pc.K - 1u) + 1);
        if (sticky64_interval_needs_cold(scaled_acc, k_log2_ceil, out_f32 ? 2u : 0u)) {
            uint worklist_idx      = atomicAdd(kulisch_buf.data[slot_idx * 64u], 1u);
            uint worklist_word_off = 128u + (worklist_idx << 2u);
            kulisch_buf.data[worklist_word_off + 0u] = row_global;
            kulisch_buf.data[worklist_word_off + 1u] = assign_idx;
            kulisch_buf.data[worklist_word_off + 2u] = 1023u;
            kulisch_buf.data[worklist_word_off + 3u] = (scaled_acc.flags >> STICKY64_ERR_EXP_SHIFT) & STICKY64_EXP_MASK;
        }
    }
    if (!out_f32) {
        if (tid < 16u) {
            smem_out_bf16[tid] = enc;
        }
        barrier();
        if (tid < 8u) {
            uint row_even = (row_tile_idx << 4u) + (tid << 1u);
            if (row_even < pc.M) {
                uint lo16 = smem_out_bf16[tid << 1u] & 0xFFFFu;
                uint hi16 = ((row_even + 1u) < pc.M) ? (smem_out_bf16[(tid << 1u) + 1u] & 0xFFFFu) : 0u;
                out_buf.data[assign_idx * pc.out_row_stride_u32 + (row_even >> 1u)] = lo16 | (hi16 << 16u);
            }
        }
    }
    if (row_tile_idx == 0u && assign_idx == 0u && tid == 0u) {
        uint partner_slot = ((pc.flags & PC_FLAG_KULISCH_SLOT_1) != 0u) ? 0u : 1u;
        kulisch_buf.data[partner_slot * 64u] = 0u;
    }
}

#endif // NEXTGEN_FP8_SEVEN_OCTAVE_MOE_TIER_BC_GLSL
