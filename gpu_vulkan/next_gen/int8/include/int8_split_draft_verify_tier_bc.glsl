// SPDX-License-Identifier: Apache-2.0
// Universal Tier B (OpSDot) & Tier C (SWAR) Verify GEMM Body for Format 7 (Int8Centered7BitSwarTile)
//   Subgroup-agnostic across SG in {8, 16, 32, 64}, local_x in {64, 128, 256}.
//   Reuses BF16 Stage A (`act_preslice_subtractive_seven_octave.comp`, DUAL_COLPACK, N <= 8/tile).
//   Tier-1 Elevation:
//     - Subgroup-assisted escape prefix sum: 1-cycle `subgroupExclusiveAdd` with 0 extra barrier
//       at `SG >= 32` (2 barriers/k_half!), and O(2..4) subgroup-total scan at `SG in {8, 16}`.
//     - Branchless SWAR in-range decode + preloaded `esc_w0`/`esc_w1` sparse escape patching
//       (0 VMEM stalls inside `w4=0..3`!).
//   Core Rules 2, 4, 14, 16: single body, 0 #ifdef wave/WG variants, 0 OpTypeFloat, 0 Int64.
#ifndef NEXTGEN_INT8_SPLIT_DRAFT_VERIFY_TIER_BC_GLSL
#define NEXTGEN_INT8_SPLIT_DRAFT_VERIFY_TIER_BC_GLSL

NEXTGEN_DECLARE_LOCAL_SIZE_1D();

layout(std430, binding = 0) readonly  buffer PrimaryWeightBuffer    { uint  data[]; } primary_weight_buf;
layout(std430, binding = 1) readonly  buffer SecondaryWeightBuffer  { uint  data[]; } secondary_weight_buf;
layout(std430, binding = 2) readonly  buffer SlicedActivationBuffer { uint  data[]; } activation_buf;
layout(std430, binding = 3) readonly  buffer ActMetaBuffer          { uint  data[]; } act_meta_buf;
layout(std430, binding = 4) writeonly buffer PartialsOutputBuffer   { uvec4 data[]; } partials_out_buf;
layout(std430, binding = 5) readonly  buffer RowScaleBuffer         { uint  data[]; } row_scale_buf;

// 1,552 B LDS: [0..255] Stage A A_high/A_low; [256..383] decoded [16 x 32] int8 weight half-tile;
//              smem_sg_esc[4]: subgroup escape totals for SG in {8, 16} (unused at SG >= 32).
shared uint smem_act_w[384u];
shared uint smem_sg_esc[4u];

void main() {
    uint row_tile_idx      = gl_WorkGroupID.x;
    uint split_k_slice_idx = gl_WorkGroupID.y;
    uint token_tile_idx    = gl_WorkGroupID.z;
    if (row_tile_idx >= pc.num_m_tiles) return;

    uint token_base = token_tile_idx * 8u;
    if (token_base >= pc.N) return;
    uint valid_token_count = min(8u, pc.N - token_base);
    uint num_token_tiles   = (pc.N + 7u) >> 3u;

    uint tid         = gl_LocalInvocationIndex;
    uint row_local   = tid >> 3u;
    uint tok_local   = tid & 7u;
    uint row_limit   = min(16u, pc.M - row_tile_idx * 16u);
    bool cell_active = (tid < 128u) && (row_local < row_limit) && (tok_local < valid_token_count);

    bool is_split_k          = (pc.flags & PC_FLAG_IS_SPLIT_K_PASS1) != 0u;
    uint blk_start           = is_split_k ? (split_k_slice_idx * pc.split_k_tiles_per_slice) : 0u;
    uint blk_end             = is_split_k ? min(blk_start + pc.split_k_tiles_per_slice, pc.num_blk64) : pc.num_blk64;
    uint split_k_slice_count = is_split_k ? pc.split_k_slices : 1u;
    uint group_k_blocks      = max(pc.group_k_blocks, 1u);
    uint group_shift         = uint(findLSB(group_k_blocks));
    uint buf2_last_word      = uint(secondary_weight_buf.data.length()) - 1u;
    uint dec_sg_count        = (SPEC_SG_SIZE < 32u) ? (32u >> uint(findLSB(SPEC_SG_SIZE))) : 1u;

    StickyAccI64 cell_acc = sticky_i64_zero();

    [[dont_unroll]] for (uint group_start = blk_start; group_start < blk_end; ) {
        uint group_hdr_blk = group_start & ~(group_k_blocks - 1u);
        uint group_end     = min(group_hdr_blk + group_k_blocks, blk_end);
        uint group_idx     = group_hdr_blk >> group_shift;
        uint meta_base     = INT8_ACT_META_BASE_U32
                           + (group_idx * num_token_tiles + token_tile_idx) * INT8_ACT_META_GROUP_STRIDE_U32;

        uint deep_pair_mask = act_meta_buf.data[meta_base + 0u];
        uint pair0_nz_mask  = act_meta_buf.data[meta_base + 2u];
        uint deep_blk_mask  = act_meta_buf.data[meta_base + 3u];
        bool pending_pair0  = (pair0_nz_mask != 0u);
        uint rem_deep_mask  = (deep_blk_mask != 0u) ? deep_pair_mask : 0u;
        if (!pending_pair0 && (rem_deep_mask == 0u)) {
            group_start = group_end;
            continue;
        }

        int tok_exp = (tok_local < valid_token_count)
            ? int(act_meta_buf.data[meta_base + 4u + tok_local]) : 0;

        [[dont_unroll]] while (pending_pair0 || (rem_deep_mask != 0u)) {
            uint cur_pair;
            uint active_blk_mask;
            if (pending_pair0) {
                cur_pair        = 0u;
                pending_pair0   = false;
                active_blk_mask = pair0_nz_mask;
            } else {
                uint bit_pos    = uint(findLSB(rem_deep_mask));
                cur_pair        = bit_pos + 1u;
                rem_deep_mask  &= (rem_deep_mask - 1u);
                active_blk_mask = deep_blk_mask;
            }

            int acc_hi_a0 = 0;
            int acc_hi_a1 = 0;
            int acc_lo_a0 = 0;
            int acc_lo_a1 = 0;

            [[dont_unroll]] for (uint blk_idx = group_start; blk_idx < group_end; ++blk_idx) {
                uint blk_local = blk_idx - group_hdr_blk;
                if (blk_local < 32u && (((active_blk_mask >> blk_local) & 1u) == 0u)) {
                    continue;
                }
                uint tile_idx       = row_tile_idx * pc.num_blk64 + blk_idx;
                uint col_limit      = min(64u, pc.K - blk_idx * 64u);
                uint esc_nib_cursor = secondary_weight_buf.data[pc.buf2_esc_tile_off_u32 + tile_idx];

                [[dont_unroll]] for (uint k_half = 0u; k_half < 2u; ++k_half) {
                    uint btile_base = pc.act_b1_or_rem_u32
                                    + ((cur_pair * num_token_tiles + token_tile_idx) * pc.num_blk64 + blk_idx) * 768u
                                    + (k_half << 3u);
                    [[dont_unroll]] for (uint load_idx = tid; load_idx < 256u; load_idx += SPEC_LOCAL_SIZE_X) {
                        uint plane    = load_idx >> 7u;
                        uint in_plane = load_idx & 127u;
                        uint col_slot = in_plane >> 3u;
                        uint quad8    = in_plane & 7u;
                        smem_act_w[load_idx] = activation_buf.data[btile_base + (plane << 8u) + (col_slot << 4u) + quad8];
                    }

                    // Subgroup-accelerated cooperative decode of [16 x 32] weight half-tile
                    uint buf1_half_base = pc.buf1_tiles_data_u32 + tile_idx * INT8_BUF1_TILE_STRIDE_U32 + k_half * INT8_BUF1_HALF_STRIDE_U32;
                    uint buf2_l3_base   = pc.buf2_low3_data_u32  + tile_idx * INT8_BUF2_LOW3_STRIDE_U32 + k_half * INT8_BUF2_LOW3_HALF_U32;
                    uint half_col_lim   = (col_limit > k_half * 32u) ? min(32u, col_limit - k_half * 32u) : 0u;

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
                        // All tid < 32 live in subgroup 0: 1-cycle prefix sum, 0 extra barrier!
                        esc_start_off  = esc_nib_cursor + subgroupExclusiveAdd(lane_esc_cnt);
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
                        [[unroll]] for (uint s = 0u; s < 4u; ++s) {
                            if (s < dec_sg_count) {
                                uint c = smem_sg_esc[s];
                                if (s < dec_sg) sg_prefix += c;
                                half_tot += c;
                            }
                        }
                        esc_start_off  = esc_nib_cursor + sg_prefix + sg_ex;
                        esc_nib_cursor += half_tot;
                    }

                    if (tid < 32u) {
                        uint chunk16     = tid >> 4u;
                        uint dec_row     = tid & 15u;
                        uint col_base16  = chunk16 << 4u;
                        uint lds_row_off = 256u + (dec_row << 3u) + (chunk16 << 2u);
                        bool dec_row_ok  = (dec_row < row_limit);

                        // Preload up to 2 escape u32 words ONCE per k_half (0 VMEM stalls in w4 loop!)
                        uint esc_base_w   = pc.buf2_esc_data_u32 + (esc_start_off >> 3u);
                        uint esc_w0       = (lane_esc_cnt != 0u)
                            ? secondary_weight_buf.data[min(esc_base_w, buf2_last_word)] : 0u;
                        uint esc_w1       = (lane_esc_cnt > (8u - (esc_start_off & 7u)))
                            ? secondary_weight_buf.data[min(esc_base_w + 1u, buf2_last_word)] : 0u;
                        uint lane_esc_off = esc_start_off;

                        [[dont_unroll]] for (uint w4 = 0u; w4 < 4u; ++w4) {
                            uint nib_src = (w4 < 2u) ? (nib_lo >> ((w4 & 1u) << 4u)) : (nib_hi >> ((w4 & 1u) << 4u));
                            uint c4_base = w4 << 2u;

                            // Branchless SWAR in-range decode for all 4 elements
                            uint b0_4 = (b0_16 >> c4_base) & 0xFu;
                            uint b1_4 = (b1_16 >> c4_base) & 0xFu;
                            uint b2_4 = (b2_16 >> c4_base) & 0xFu;
                            uint w_b0 = ((((nib_src & 0xFu) - 8u) << 3u)
                                      | (b0_4 & 1u) | ((b1_4 & 1u) << 1u) | ((b2_4 & 1u) << 2u)) & 0xFFu;
                            uint w_b1 = (((((nib_src >> 4u) & 0xFu) - 8u) << 3u)
                                      | ((b0_4 >> 1u) & 1u) | (((b1_4 >> 1u) & 1u) << 1u) | (((b2_4 >> 1u) & 1u) << 2u)) & 0xFFu;
                            uint w_b2 = (((((nib_src >> 8u) & 0xFu) - 8u) << 3u)
                                      | ((b0_4 >> 2u) & 1u) | (((b1_4 >> 2u) & 1u) << 1u) | (((b2_4 >> 2u) & 1u) << 2u)) & 0xFFu;
                            uint w_b3 = (((((nib_src >> 12u) & 0xFu) - 8u) << 3u)
                                      | ((b0_4 >> 3u) & 1u) | (((b1_4 >> 3u) & 1u) << 1u) | (((b2_4 >> 3u) & 1u) << 2u)) & 0xFFu;
                            uint packed4 = w_b0 | (w_b1 << 8u) | (w_b2 << 16u) | (w_b3 << 24u);

                            // Sparse escape patching from preloaded esc_w0/esc_w1 registers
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
                                uint valid_n = (half_col_lim > (col_base16 + c4_base))
                                    ? (half_col_lim - (col_base16 + c4_base)) : 0u;
                                uint keep_mask = (valid_n == 0u) ? 0u : ((1u << (valid_n << 3u)) - 1u);
                                packed4 &= keep_mask;
                            }
                            smem_act_w[lds_row_off + w4] = packed4;
                        }
                    }
                    barrier();

                    if (cell_active) {
                        uint w_base   = 256u + (row_local << 3u);
                        uint a0_hi_b  = tok_local << 3u;
                        uint a1_hi_b  = (tok_local + 8u) << 3u;
                        uint a0_lo_b  = 128u + a0_hi_b;
                        uint a1_lo_b  = 128u + a1_hi_b;
                        [[unroll]] for (uint k4 = 0u; k4 < 8u; ++k4) {
                            uint ww = smem_act_w[w_base + k4];
                            acc_hi_a0 += int8_dot4_tier_bc(ww, smem_act_w[a0_hi_b + k4]);
                            acc_hi_a1 += int8_dot4_tier_bc(ww, smem_act_w[a1_hi_b + k4]);
                            acc_lo_a0 += int8_dot4_tier_bc(ww, smem_act_w[a0_lo_b + k4]);
                            acc_lo_a1 += int8_dot4_tier_bc(ww, smem_act_w[a1_lo_b + k4]);
                        }
                    }
                    barrier();
                }
            }

            if (cell_active) {
                int v_hi      = (acc_hi_a0 << 7) + acc_hi_a1;
                int v_lo      = (acc_lo_a0 << 7) + acc_lo_a1;
                uvec2 total64 = s64_add(s64_shl_small(s64_from_i32(v_hi), 7u), s64_from_i32(v_lo));
                if ((total64.x | total64.y) != 0u) {
                    StickyAccI64 term = sticky_i64_from_s64(total64, tok_exp - 147 - 14 * int(cur_pair));
                    cell_acc = sticky_merge_i64(cell_acc, term);
                }
            }
        }
        group_start = group_end;
    }

    if (cell_active) {
        uint target_row = row_tile_idx * 16u + row_local;
        uint out_slice  = is_split_k ? split_k_slice_idx : 0u;
        uint out_idx    = (target_row * split_k_slice_count + out_slice) * pc.N + (token_base + tok_local);
        partials_out_buf.data[out_idx] = sticky_i64_pack_uvec4(cell_acc);
    }
}

#endif // NEXTGEN_INT8_SPLIT_DRAFT_VERIFY_TIER_BC_GLSL
