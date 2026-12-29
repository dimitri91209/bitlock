// SPDX-License-Identifier: Apache-2.0
// Universal Subgroup-Agnostic Tier B (OpSDot) / Tier C (Core-1.3 SWAR) 3D MoE Body
//   for Format 7 (Int8Centered7BitSwarTile / Split-Draft INT8) across SG in {8, 16, 32, 64}.
//   Used by: gpu_vulkan/next_gen/int8/moe/moe_gemm_3d_int8_split_draft_{sdot,swar}.comp
//   Calls:   int8_split_draft_abi.glsl, sticky_i64_uvec2.glsl, subtractive_radix128_common.glsl,
//            int8_split_draft_common.glsl, int8_split_draft_tier_bc.glsl
//   Proofs:  proofs/BitLock/NextGenInt8SplitDraftSpec.lean
//   Core Rules 2, 4, 14, 16:
//     - Reuses shared BF16 Stage A (`act_preslice_subtractive_seven_octave.comp`,
//       `ACT_LAYOUT_MODE_MOE_PER_TOKEN`) across all active `cur_pair` windows (462 octaves).
//     - Direct-route over `{act_tok, expert_id}` pairs in binding 5 (`aux_routes_buf`).
//     - Applies per-expert per-row BF16 `row_scale[expert_id * M + row]` directly inside
//       62-bit StickyAccI64 with single final RNE cast (0 epilogue launch, 0 OpTypeFloat, 0 Int64).
#ifndef NEXTGEN_INT8_SPLIT_DRAFT_MOE_TIER_BC_GLSL
#define NEXTGEN_INT8_SPLIT_DRAFT_MOE_TIER_BC_GLSL

NEXTGEN_DECLARE_LOCAL_SIZE_1D();

// Layout E (7 SSBOs: binding 6 = kulisch_buf cold-failover worklist)
layout(std430, binding = 0) readonly  buffer PrimaryWeightBuffer    { uint data[]; } primary_weight_buf;
layout(std430, binding = 1) readonly  buffer SecondaryWeightBuffer  { uint data[]; } secondary_weight_buf;
layout(std430, binding = 2) readonly  buffer SlicedActivationBuffer { uint data[]; } activation_buf;
layout(std430, binding = 3) readonly  buffer RowScaleBuffer         { uint data[]; } row_scale_buf;
layout(std430, binding = 4) writeonly buffer OutputBuffer           { uint data[]; } out_buf;
layout(std430, binding = 5) readonly  buffer AuxRoutesBuffer        { uint data[]; } aux_routes_buf;
layout(std430, binding = 6)           buffer KulischColdBuffer      { uint data[]; } kulisch_buf;

// 1,616 B LDS (<= 16,384 B): [0..127] A_high/A_low, [128..255] decoded [16 x 32] int8 weight half-tile,
// smem_sg_esc[4] for SG in {8, 16}, smem_out_bf16[16] for packed BF16 pair stores.
shared uint smem_act_hi[64u];
shared uint smem_act_lo[64u];
shared uint smem_weight_half[128u];
shared uint smem_sg_esc[4u];
shared uint smem_out_bf16[16u];

void main() {
    uint row_tile_idx = gl_WorkGroupID.x;
    uint assign_idx   = gl_WorkGroupID.y;
    if (row_tile_idx >= pc.num_m_tiles || assign_idx >= pc.N) return;

    uint slot_idx   = ((pc.flags & PC_FLAG_KULISCH_SLOT_1) != 0u) ? 1u : 0u;
    uint route_base = pc.aux_word_offset + (assign_idx << 1u);
    uint act_tok    = aux_routes_buf.data[route_base + 0u];
    uint expert_id  = aux_routes_buf.data[route_base + 1u];
    if (expert_id >= pc.num_experts_or_survivors) {
        if (row_tile_idx == 0u && assign_idx == 0u && gl_LocalInvocationIndex == 0u) {
            kulisch_buf.data[(slot_idx ^ 1u) * 64u] = 0u;
        }
        return;
    }

    uint tid              = gl_LocalInvocationIndex;
    uint row_limit        = min(16u, pc.M - (row_tile_idx << 4u));
    bool row_active       = (tid < row_limit);
    uint tiles_per_expert = pc.num_m_tiles * pc.num_blk64;
    uint row_tile_base    = expert_id * tiles_per_expert + row_tile_idx * pc.num_blk64;
    uint act_tok_stride   = pc.num_blk64 * ACT_BLK_STRIDE_U32;
    uint buf2_last_word   = max(uint(secondary_weight_buf.data.length()), 1u) - 1u;
    uint dec_sg_count     = (SPEC_SG_SIZE < 32u) ? (32u >> uint(findLSB(SPEC_SG_SIZE))) : 1u;

    StickyAccI64 row_acc = sticky_i64_zero();

    [[dont_unroll]] for (uint blk_idx = 0u; blk_idx < pc.num_blk64; ++blk_idx) {
        uint tok_blk_base = act_tok * act_tok_stride + blk_idx * ACT_BLK_STRIDE_U32;
        uint act_flags    = activation_buf.data[tok_blk_base + ACT_OFF_HDR_U32 + 1u];
        if ((act_flags & ACT_FLAG_IS_ALL_ZERO) != 0u) {
            continue;
        }
        int  tok_exp        = int(activation_buf.data[tok_blk_base + ACT_OFF_HDR_U32 + 0u]);
        uint deep_pair_mask = activation_buf.data[tok_blk_base + SUBTRACTIVE_ACT_OFF_DEEP_PAIR_MASK_U32];
        bool pending_pair0  = true;
        uint rem_deep_mask  = deep_pair_mask;

        uint tile_idx       = row_tile_base + blk_idx;
        uint col_limit      = min(64u, pc.K - (blk_idx << 6u));
        uint esc_tile_start = secondary_weight_buf.data[pc.buf2_esc_tile_off_u32 + tile_idx];

        [[dont_unroll]] while (pending_pair0 || (rem_deep_mask != 0u)) {
            uint cur_pair;
            uint pair_bit = 0u;
            if (pending_pair0) {
                cur_pair      = 0u;
                pending_pair0 = false;
            } else {
                pair_bit       = uint(findLSB(rem_deep_mask));
                cur_pair       = pair_bit + 1u;
                rem_deep_mask &= (rem_deep_mask - 1u);
            }

            int  acc_hi_a0      = 0;
            int  acc_hi_a1      = 0;
            int  acc_lo_a0      = 0;
            int  acc_lo_a1      = 0;
            uint esc_nib_cursor = esc_tile_start;

            [[dont_unroll]] for (uint k_half = 0u; k_half < 2u; ++k_half) {
                // Stage 16 activation words (sub_win 0..1 x 8 quads) for this k_half.
                if (tid < 16u) {
                    uint sub_win     = tid >> 3u;
                    uint quad8       = tid & 7u;
                    uint packed_high = 0u;
                    uint packed_low  = 0u;
                    if (cur_pair == 0u) {
                        uint win_base = tok_blk_base + SUBTRACTIVE_ACT_OFF_MOE_A0_HIGH_U32
                                      + (sub_win << 5u) + (k_half << 3u) + quad8;
                        packed_high   = activation_buf.data[win_base];
                        packed_low    = activation_buf.data[win_base + 16u];
                    } else {
                        int  win_delta_lo = int((cur_pair * 2u + sub_win) * 7u);
                        int  win_delta_hi = win_delta_lo + 6;
                        uint entries_off  = tok_blk_base + SUBTRACTIVE_ACT_OFF_DEEP_ENTRIES_U32
                                          + (k_half << 5u) + (quad8 << 2u);
                        [[dont_unroll]] for (uint byte_i = 0u; byte_i < 4u; ++byte_i) {
                            accumulate_deep_norm_entry_lane(
                                activation_buf.data[entries_off + byte_i],
                                win_delta_lo, win_delta_hi, byte_i << 3u,
                                packed_high, packed_low
                            );
                        }
                    }
                    uint dst = (sub_win << 3u) + quad8;
                    smem_act_hi[dst] = packed_high;
                    smem_act_lo[dst] = packed_low;
                }

                // Cooperative subgroup-accelerated decode of [16 x 32] weight half-tile.
                uint buf1_half_base = pc.buf1_tiles_data_u32 + tile_idx * INT8_BUF1_TILE_STRIDE_U32 + k_half * INT8_BUF1_HALF_STRIDE_U32;
                uint buf2_l3_base   = pc.buf2_low3_data_u32  + tile_idx * INT8_BUF2_LOW3_STRIDE_U32 + k_half * INT8_BUF2_LOW3_HALF_U32;
                uint half_col_lim   = (col_limit > (k_half << 5u)) ? min(32u, col_limit - (k_half << 5u)) : 0u;

                uint nib_lo = 0u, nib_hi = 0u, b0_16 = 0u, b1_16 = 0u, b2_16 = 0u;
                uint esc_mask16 = 0u, lane_esc_cnt = 0u;
                if (tid < 32u) {
                    uint chunk16     = tid >> 4u;
                    uint dec_row     = tid & 15u;
                    uint row_b1_base = buf1_half_base + (dec_row << 2u) + (chunk16 << 1u);
                    nib_lo = primary_weight_buf.data[row_b1_base + 0u];
                    nib_hi = primary_weight_buf.data[row_b1_base + 1u];
                    uint row_l3_base = buf2_l3_base + dec_row * 3u;
                    uint half_shift  = chunk16 << 4u;
                    b0_16 = (secondary_weight_buf.data[row_l3_base + 0u] >> half_shift) & 0xFFFFu;
                    b1_16 = (secondary_weight_buf.data[row_l3_base + 1u] >> half_shift) & 0xFFFFu;
                    b2_16 = (secondary_weight_buf.data[row_l3_base + 2u] >> half_shift) & 0xFFFFu;
                    esc_mask16   = int8_split_escape_mask8(nib_lo) | (int8_split_escape_mask8(nib_hi) << 8u);
                    lane_esc_cnt = uint(bitCount(esc_mask16));
                }

                uint esc_start_off = esc_nib_cursor;
                if (SPEC_SG_SIZE >= 32u) {
                    esc_start_off   = esc_nib_cursor + subgroupExclusiveAdd(lane_esc_cnt);
                    esc_nib_cursor += subgroupAdd(lane_esc_cnt);
                } else {
                    uint sg_ex  = subgroupExclusiveAdd(lane_esc_cnt);
                    uint sg_tot = subgroupAdd(lane_esc_cnt);
                    uint dec_sg = gl_SubgroupID;
                    if (tid < 32u && gl_SubgroupInvocationID == 0u) {
                        smem_sg_esc[dec_sg] = sg_tot;
                    }
                    barrier();
                    uint sg_prefix = 0u;
                    uint half_tot  = 0u;
                    [[unroll]] for (uint sg_i = 0u; sg_i < 4u; ++sg_i) {
                        if (sg_i < dec_sg_count) {
                            uint c_val = smem_sg_esc[sg_i];
                            if (sg_i < dec_sg) sg_prefix += c_val;
                            half_tot += c_val;
                        }
                    }
                    esc_start_off   = esc_nib_cursor + sg_prefix + sg_ex;
                    esc_nib_cursor += half_tot;
                }

                if (tid < 32u) {
                    uint chunk16     = tid >> 4u;
                    uint dec_row     = tid & 15u;
                    uint col_base16  = chunk16 << 4u;
                    uint lds_row_off = (dec_row << 3u) + (chunk16 << 2u);
                    bool dec_row_ok  = (dec_row < row_limit);

                    uint esc_base_w   = pc.buf2_esc_data_u32 + (esc_start_off >> 3u);
                    uint esc_w0       = (lane_esc_cnt != 0u)
                        ? secondary_weight_buf.data[min(esc_base_w, buf2_last_word)] : 0u;
                    uint esc_w1       = (lane_esc_cnt > (8u - (esc_start_off & 7u)))
                        ? secondary_weight_buf.data[min(esc_base_w + 1u, buf2_last_word)] : 0u;
                    uint lane_esc_off = esc_start_off;

                    [[dont_unroll]] for (uint w4 = 0u; w4 < 4u; ++w4) {
                        uint nib_src = (w4 < 2u) ? (nib_lo >> ((w4 & 1u) << 4u)) : (nib_hi >> ((w4 & 1u) << 4u));
                        uint c4_base = w4 << 2u;
                        uint b0_4 = (b0_16 >> c4_base) & 0xFu;
                        uint b1_4 = (b1_16 >> c4_base) & 0xFu;
                        uint b2_4 = (b2_16 >> c4_base) & 0xFu;
                        uint w_b0 = ((((nib_src & 0xFu) - 8u) << 3u) | (b0_4 & 1u) | ((b1_4 & 1u) << 1u) | ((b2_4 & 1u) << 2u)) & 0xFFu;
                        uint w_b1 = (((((nib_src >> 4u) & 0xFu) - 8u) << 3u) | ((b0_4 >> 1u) & 1u) | (((b1_4 >> 1u) & 1u) << 1u) | (((b2_4 >> 1u) & 1u) << 2u)) & 0xFFu;
                        uint w_b2 = (((((nib_src >> 8u) & 0xFu) - 8u) << 3u) | ((b0_4 >> 2u) & 1u) | (((b1_4 >> 2u) & 1u) << 1u) | (((b2_4 >> 2u) & 1u) << 2u)) & 0xFFu;
                        uint w_b3 = (((((nib_src >> 12u) & 0xFu) - 8u) << 3u) | ((b0_4 >> 3u) & 1u) | (((b1_4 >> 3u) & 1u) << 1u) | (((b2_4 >> 3u) & 1u) << 2u)) & 0xFFu;
                        uint packed4 = w_b0 | (w_b1 << 8u) | (w_b2 << 16u) | (w_b3 << 24u);

                        uint esc_quad = (esc_mask16 >> c4_base) & 0xFu;
                        [[dont_unroll]] while (esc_quad != 0u) {
                            uint bi      = uint(findLSB(esc_quad));
                            esc_quad    &= esc_quad - 1u;
                            uint code4   = (nib_src >> (bi << 2u)) & 0xFu;
                            uint nib_pos = (esc_start_off & 7u) + (lane_esc_off - esc_start_off);
                            uint esc4;
                            if (nib_pos < 8u) {
                                esc4 = (esc_w0 >> (nib_pos << 2u)) & 0xFu;
                            } else if (nib_pos < 16u) {
                                esc4 = (esc_w1 >> ((nib_pos - 8u) << 2u)) & 0xFu;
                            } else {
                                uint ew = min(pc.buf2_esc_data_u32 + (lane_esc_off >> 3u), buf2_last_word);
                                esc4 = (secondary_weight_buf.data[ew] >> ((lane_esc_off & 7u) << 2u)) & 0xFu;
                            }
                            lane_esc_off += 1u;
                            uint q_u8  = (code4 == 0u) ? uint(-8 - int(esc4)) : uint(7 + int(esc4));
                            uint sh    = bi << 3u;
                            uint r3    = (packed4 >> sh) & 7u;
                            uint w_esc = ((q_u8 << 3u) | r3) & 0xFFu;
                            packed4    = (packed4 & ~(0xFFu << sh)) | (w_esc << sh);
                        }

                        if (!dec_row_ok) {
                            packed4 = 0u;
                        } else if ((col_base16 + c4_base + 3u) >= half_col_lim) {
                            uint valid_n   = (half_col_lim > (col_base16 + c4_base)) ? (half_col_lim - (col_base16 + c4_base)) : 0u;
                            uint keep_mask = (valid_n == 0u) ? 0u : ((1u << (valid_n << 3u)) - 1u);
                            packed4       &= keep_mask;
                        }
                        smem_weight_half[lds_row_off + w4] = packed4;
                    }
                }
                barrier();

                if (row_active) {
                    uint w_base = tid << 3u;
                    [[unroll]] for (uint k4 = 0u; k4 < 8u; ++k4) {
                        uint ww = smem_weight_half[w_base + k4];
                        acc_hi_a0 += int8_dot4_tier_bc(ww, smem_act_hi[k4]);
                        acc_hi_a1 += int8_dot4_tier_bc(ww, smem_act_hi[8u + k4]);
                        acc_lo_a0 += int8_dot4_tier_bc(ww, smem_act_lo[k4]);
                        acc_lo_a1 += int8_dot4_tier_bc(ww, smem_act_lo[8u + k4]);
                    }
                }
                barrier();
            }

            if (row_active) {
                int   v_hi    = (acc_hi_a0 << 7) + acc_hi_a1;
                int   v_lo    = (acc_lo_a0 << 7) + acc_lo_a1;
                uvec2 total64 = s64_add(s64_shl_small(s64_from_i32(v_hi), 7u), s64_from_i32(v_lo));
                if ((total64.x | total64.y) != 0u) {
                    row_acc = sticky_merge_i64(
                        row_acc,
                        sticky_i64_from_s64(total64, tok_exp - 147 - 14 * int(cur_pair))
                    );
                }
            }
        }
    }

    bool out_f32 = (pc_out_dtype() == DTYPE_FP32);
    uint enc     = 0u;
    if (row_active) {
        uint row_global = (row_tile_idx << 4u) + tid;
        if ((pc.flags & PC_FLAG_HAS_ROW_SCALE) != 0u) {
            uint scale_idx  = expert_id * pc.M + row_global;
            uint scale_word = row_scale_buf.data[pc.row_scale_word_offset + (scale_idx >> 1u)];
            uint scale_bf16 = (scale_word >> ((scale_idx & 1u) << 4u)) & 0xFFFFu;
            row_acc = sticky_i64_mul_bf16_scale(row_acc, scale_bf16);
        }
        if (out_f32) {
            out_buf.data[assign_idx * pc.out_row_stride_u32 + row_global] = sticky_i64_to_fp32_rne(row_acc);
        } else {
            enc = sticky_i64_to_bf16_rne(row_acc);
        }
        uint out_dtype_id = out_f32 ? 2u : 0u;
        uint k_log2_ceil  = (pc.K <= 1u) ? 0u : uint(findMSB(pc.K - 1u) + 1);
        if (sticky64_interval_needs_cold(row_acc, k_log2_ceil, out_dtype_id)) {
            uint worklist_idx      = atomicAdd(kulisch_buf.data[slot_idx * 64u], 1u);
            uint worklist_word_off = 128u + (worklist_idx << 2u);
            kulisch_buf.data[worklist_word_off + 0u] = row_global;
            kulisch_buf.data[worklist_word_off + 1u] = assign_idx;
            kulisch_buf.data[worklist_word_off + 2u] = 1023u;
            kulisch_buf.data[worklist_word_off + 3u] = (row_acc.flags >> STICKY64_ERR_EXP_SHIFT) & STICKY64_EXP_MASK;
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
        kulisch_buf.data[(slot_idx ^ 1u) * 64u] = 0u;
    }
}

#endif // NEXTGEN_INT8_SPLIT_DRAFT_MOE_TIER_BC_GLSL
