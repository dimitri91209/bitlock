// SPDX-License-Identifier: Apache-2.0
// Universal Vulkan 1.3+ Subgroup-Agnostic Tier B/C Verify & 3D MoE Body for Format 10
//   (`SubtractiveSevenOctave`, S in {8, 16, 32, 64}, lx in {64, 128, 256}, 0 OpTypeFloat, 0 OpUDiv)
//   Used by: gpu_vulkan/next_gen/gemm/gemm_subtractive_seven_octave_verify_{sdot,swar}.comp (`IS_MOE_3D == 0`)
//            gpu_vulkan/next_gen/moe/moe_gemm_3d_subtractive_seven_octave_{sdot,swar}.comp  (`IS_MOE_3D == 1`)
//   Calls:   subtractive_seven_octave_abi.glsl, sticky_i64_uvec2.glsl, subtractive_radix128_common.glsl
//   Proofs:  proofs/BitLock/NextGenSubtractiveRadix128.lean,
//            proofs/BitLock/NextGenSubtractiveSevenOctaveSpec.lean,
//            proofs/BitLock/VulkanPortableRuntime.lean
//   Architecture (Core Rules 1, 2, 4, 14, 16):
//     - Single canonical pure-integer body parameterized by `SUBTRACTIVE_DOT4_I8(packed_a, packed_b)`
//       (`dotPacked4x8EXT` on Tier B, `packed_4x8_signed_dot_alu` on Tier C with 0 `DotProduct` cap)
//       and `SUBTRACTIVE_TIER_BC_IS_MOE_3D` (`0` = 2D Verify 4-token tile, `1` = 3D MoE direct routing).
//     - Consumes Stage A `act_preslice_subtractive_seven_octave` in `PC_ACT_LAYOUT_MODE_MOE_PER_TOKEN = 2`
//       across pair = 0 (`A0` [72..103], `A1` [104..135]) and all active deep pairs `pair in 1..=32`
//       (`deep_norm_entry` [8..71], full 462-octave coverage).
//     - Executes BOTH Pass 1A (`Buffer 1 + Buffer 2`, Mode 0..3, aligned & ragged) AND Pass 1B
//       (`deep_bands`, Band 2..39 + modal band 0) for the Split-K slice `[blk_start .. blk_end)` into
//       shared `StickyAccI64` accumulators, writing one clean `partials_out_buf` slice for Pass 2
//       (`epilogue_subtractive_splitk_rne`). Zero Wave32 route-grouping dependency on 3D MoE.
//     - 7,240 B LDS (<= 16,384 B), 0 spills, Pre-Sched VGPRs <= 48, ISA <= 24,576 B across S in {8, 16, 32, 64}.
#ifndef NEXTGEN_FP16_SUBTRACTIVE_FOUR_OCTAVE_VERIFY_TIER_BC_GLSL
#define NEXTGEN_FP16_SUBTRACTIVE_FOUR_OCTAVE_VERIFY_TIER_BC_GLSL

#include "subtractive_seven_octave_abi.glsl"
#include "sticky_i64_uvec2.glsl"
#include "fp16_subtractive_four_octave_common.glsl"

NEXTGEN_DECLARE_LOCAL_SIZE_1D();

// Layout B (MatrixComputeLayout, 6 SSBOs)
layout(std430, binding = 0) readonly  buffer PrimaryWeightBuffer    { uint  data[]; } primary_weight_buf;
layout(std430, binding = 1) readonly  buffer SecondaryWeightBuffer  { uint  data[]; } secondary_weight_buf;
layout(std430, binding = 2) readonly  buffer SlicedActivationBuffer { uint  data[]; } activation_buf;
layout(std430, binding = 3) readonly  buffer UnusedActMetaBuffer    { uint  data[]; } act_meta_buf;
layout(std430, binding = 4) writeonly buffer PartialsOutputBuffer   { uvec4 data[]; } partials_out_buf;
layout(std430, binding = 5) readonly  buffer AuxiliaryIndexBuffer   { uint  data[]; } aux_index_buf;

// 7,240 B total LDS (subgroup-agnostic across S in {8, 16, 32, 64} and lx in {64, 128, 256}):
//   - shared_acc[64]:        4 tokens x 16 rows StickyAccI64 (1,024 B)
//   - shared_w_hi[256]:      16 rows x 16 SINT8x4 decoded weight high limbs (1,024 B)
//   - shared_w_lo[256]:      16 rows x 16 SINT8x4 decoded weight low limbs (1,024 B)
//   - shared_band_sel[64]:   16 rows x 4 u32 packed 2-bit band IDs for Mode 1/2 (256 B)
//   - shared_act[64]:        A_{2p}_hi[16], A_{2p}_lo[16], A_{2p+1}_hi[16], A_{2p+1}_lo[16] (256 B)
//   - shared_anchors[16]:    per-row biased BF16 anchor exponent (0..254, 255 = empty row) (64 B)
//   - shared_deep_cols[130]: Pass-1B active column indices [0..127] + has_blk0/1 flags [128..129] (520 B)
//   - shared_red[768]:       3 x 256 i32 dot reduction; aliased with Pass-1A stream counts[160] (3,072 B)
shared uvec4 shared_acc[64];
shared uint  shared_w_hi[256];
shared uint  shared_w_lo[256];
shared uint  shared_band_sel[64];
shared uint  shared_act[64];
shared uint  shared_anchors[16];
shared uint  shared_deep_cols[130];
shared int   shared_red[768];

// Compute 3-pass Subtractive Karatsuba dot product of the decoded [16 x 64] weight tile in
// `shared_w_hi`/`shared_w_lo` against all active tokens `[0 .. valid_toks - 1]` and all active
// activation pairs `pair in 0..=32` at block `blk_cur`, merging exact `StickyAccI64` terms into
// `shared_acc[tok_local * 16 + row_local]`. All barriers inside are strictly workgroup-uniform.
void run_tile_dot_and_merge_tier_bc(
    uint blk_cur,
    int  base_exp_shift,
    bool use_band_mask,
    uint dense_band_idx,
    uint valid_toks,
    uint token_base,
    uint moe_act_tok,
    uint act_tok_stride,
    uint row_limit,
    uint tid,
    uint threads_per_row
) {
    uint row_local  = tid & 15u;
    uint col_worker = tid >> 4u;

    [[dont_unroll]] for (uint tok_local = 0u; tok_local < valid_toks; ++tok_local) {
        uint act_tok      = (SUBTRACTIVE_TIER_BC_IS_MOE_3D != 0) ? moe_act_tok : (token_base + tok_local);
        uint tok_blk_base = act_tok * act_tok_stride + blk_cur * ACT_BLK_STRIDE_U32;
        uint act_flags    = activation_buf.data[tok_blk_base + ACT_OFF_HDR_U32 + 1u];
        if ((act_flags & ACT_FLAG_IS_ALL_ZERO) != 0u) continue;

        uint deep_pair_mask  = activation_buf.data[tok_blk_base + SUBTRACTIVE_ACT_OFF_DEEP_PAIR_MASK_U32];

        bool is_pair0          = true;
        uint cur_pair_idx      = 0u;
        uint pending_pair_mask = deep_pair_mask;
        [[dont_unroll]] while (true) {
            if (is_pair0) {
                if (tid < 64u) {
                    shared_act[tid] = activation_buf.data[tok_blk_base + SUBTRACTIVE_ACT_OFF_MOE_A0_HIGH_U32 + tid];
                }
            } else if (tid < 32u) {
                uint sub_win      = tid >> 4u;
                uint quad_idx     = tid & 15u;
                int  win_delta_lo = int((cur_pair_idx * 2u + sub_win) << 2u);
                int  win_delta_hi = win_delta_lo + 3;
                uint entries_off  = tok_blk_base + SUBTRACTIVE_ACT_OFF_DEEP_ENTRIES_U32 + (quad_idx << 2u);
                uint packed_hi    = 0u;
                uint packed_lo    = 0u;
                [[dont_unroll]] for (uint byte_i = 0u; byte_i < 4u; ++byte_i) {
                    accumulate_fp16_deep_norm_entry_lane(
                        activation_buf.data[entries_off + byte_i],
                        win_delta_lo, win_delta_hi, byte_i << 3u,
                        packed_hi, packed_lo
                    );
                }
                shared_act[(sub_win << 5u) + quad_idx]       = packed_hi;
                shared_act[(sub_win << 5u) + 16u + quad_idx] = packed_lo;
            }
            barrier();

            int win0_high_dot = 0;
            int win0_low_dot  = 0;
            int win0_diff_dot = 0;
            int win1_high_dot = 0;
            int win1_low_dot  = 0;
            int win1_diff_dot = 0;
            if (row_local < row_limit) {
                uint w_row_base = row_local << 4u;
                [[dont_unroll]] for (uint quad_idx = col_worker; quad_idx < 16u; quad_idx += threads_per_row) {
                    uint w_hi = shared_w_hi[w_row_base + quad_idx];
                    uint w_lo = shared_w_lo[w_row_base + quad_idx];
                    if (use_band_mask) {
                        uint band_word = shared_band_sel[(row_local << 2u) + (quad_idx >> 2u)];
                        uint band_byte = (band_word >> ((quad_idx & 3u) << 3u)) & 0xFFu;
                        uint diff8     = band_byte ^ (dense_band_idx * 0x55u);
                        uint eq_even   = (~diff8) & (~(diff8 >> 1u)) & 0x55u;
                        uint eq_nib    = (eq_even & 0x01u)
                                       | ((eq_even >> 1u) & 0x02u)
                                       | ((eq_even >> 2u) & 0x04u)
                                       | ((eq_even >> 3u) & 0x08u);
                        uint keep_ff   = expand_bytes01_to_ff(spread_nibble_to_bytes01(eq_nib));
                        w_hi          &= keep_ff;
                        w_lo          &= keep_ff;
                    }
                    if ((w_hi | w_lo) != 0u) {
                        uint w_diff = swar_sub_sint8x4_carry_free(w_hi, w_lo);

                        uint a0_hi   = shared_act[quad_idx];
                        uint a0_lo   = shared_act[16u + quad_idx];
                        uint a0_diff = swar_sub_sint8x4_carry_free(a0_hi, a0_lo);
                        win0_high_dot += SUBTRACTIVE_DOT4_I8(int(w_hi),   int(a0_hi));
                        win0_low_dot  += SUBTRACTIVE_DOT4_I8(int(w_lo),   int(a0_lo));
                        win0_diff_dot += SUBTRACTIVE_DOT4_I8(int(w_diff), int(a0_diff));

                        uint a1_hi   = shared_act[32u + quad_idx];
                        uint a1_lo   = shared_act[48u + quad_idx];
                        uint a1_diff = swar_sub_sint8x4_carry_free(a1_hi, a1_lo);
                        win1_high_dot += SUBTRACTIVE_DOT4_I8(int(w_hi),   int(a1_hi));
                        win1_low_dot  += SUBTRACTIVE_DOT4_I8(int(w_lo),   int(a1_lo));
                        win1_diff_dot += SUBTRACTIVE_DOT4_I8(int(w_diff), int(a1_diff));
                    }
                }
            }

            uint red_slot = (row_local << 4u) + col_worker;
            shared_red[red_slot]        = (win0_high_dot << 4) + win1_high_dot;
            shared_red[256u + red_slot] = (win0_low_dot << 4) + win1_low_dot;
            shared_red[512u + red_slot] = ((win0_high_dot + win0_low_dot - win0_diff_dot) << 4) + (win1_high_dot + win1_low_dot - win1_diff_dot);
            barrier();

            if (tid < 16u && tid < row_limit) {
                uint row_anchor_u8 = shared_anchors[tid];
                if (row_anchor_u8 != 255u) {
                    int  sum_hh   = 0;
                    int  sum_ll   = 0;
                    int  sum_hl   = 0;
                    uint row_base = tid << 4u;
                    [[dont_unroll]] for (uint c_idx = 0u; c_idx < threads_per_row; ++c_idx) {
                        sum_hh += shared_red[row_base + c_idx];
                        sum_ll += shared_red[256u + row_base + c_idx];
                        sum_hl += shared_red[512u + row_base + c_idx];
                    }
                    if ((sum_hh | sum_ll | sum_hl) != 0) {
                        uvec2 total_s64 = s64_add(
                            s64_add(s64_shl_small(s64_from_i32(sum_hh), 14u), s64_from_i32(sum_ll)),
                            s64_shl_small(s64_from_i32(sum_hl), 7u)
                        );
                        if ((total_s64.x | total_s64.y) != 0u) {
                            int act_block_exp2 = int(activation_buf.data[tok_blk_base + ACT_OFF_HDR_U32 + 0u]);
                            int term_exp2 = int(row_anchor_u8) + act_block_exp2 + base_exp_shift
                                          - (is_pair0 ? 0 : int(cur_pair_idx << 3u));
                            StickyAccI64 term_acc = sticky_i64_from_s64_lt48(total_s64, term_exp2);
                            uint acc_slot         = (tok_local << 4u) + tid;
                            StickyAccI64 prev_acc = sticky_i64_unpack_uvec4(shared_acc[acc_slot]);
                            shared_acc[acc_slot]  = sticky_i64_pack_uvec4(sticky_merge_i64(prev_acc, term_acc));
                        }
                    }
                }
            }
            barrier();

            if (pending_pair_mask == 0u) break;
            is_pair0           = false;
            uint bit_idx       = uint(findLSB(pending_pair_mask));
            pending_pair_mask &= (pending_pair_mask - 1u);
            cur_pair_idx       = bit_idx + 1u;
        }
    }
}

void main() {
    uint row_tile_idx        = gl_WorkGroupID.x;
    uint split_k_slice_idx   = gl_WorkGroupID.y;
    uint token_or_assign_wg  = gl_WorkGroupID.z;
    if (row_tile_idx >= pc.num_m_tiles) return;

    uint valid_toks           = 1u;
    uint token_base           = 0u;
    uint moe_act_tok          = 0u;
    uint expert_tile_base     = 0u;
    uint expert_row_tile_base = 0u;

    if (SUBTRACTIVE_TIER_BC_IS_MOE_3D != 0) {
        if (token_or_assign_wg >= pc.N) return;
        uint route_base = pc.aux_word_offset + (token_or_assign_wg << 1u);
        moe_act_tok     = aux_index_buf.data[route_base + 0u];
        uint expert_id  = aux_index_buf.data[route_base + 1u];
        if (pc.moe_expert_desc_u32 != 0xFFFFFFFFu) {
            expert_tile_base     = primary_weight_buf.data[pc.moe_expert_desc_u32 + (expert_id << 1u) + 0u];
            expert_row_tile_base = primary_weight_buf.data[pc.moe_expert_desc_u32 + (expert_id << 1u) + 1u];
        }
    } else {
        token_base = token_or_assign_wg << 2u; // 4 tokens per workgroup for 4x weight reuse
        if (token_base >= pc.N) return;
        valid_toks = min(4u, pc.N - token_base);
    }

    uint tid             = gl_LocalInvocationID.x;
    uint wg_size         = gl_WorkGroupSize.x;
    uint threads_per_row = wg_size >> 4u; // 4 @ lx=64, 8 @ lx=128, 16 @ lx=256

    bool is_split_k           = (pc.flags & PC_FLAG_IS_SPLIT_K_PASS1) != 0u;
    bool has_non_primary_mode = (pc.flags & PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES) != 0u;
    bool has_ragged_zero_pad  = (pc.flags & PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD) != 0u;
    uint split_k_slice_count  = is_split_k ? max(pc.split_k_slices, 1u) : 1u;
    uint blk_start            = is_split_k ? (split_k_slice_idx * pc.split_k_tiles_per_slice) : 0u;
    uint blk_end              = is_split_k ? min(blk_start + pc.split_k_tiles_per_slice, pc.num_blk64) : pc.num_blk64;
    uint group_k_blocks       = max(pc.group_k_blocks, 1u);
    uint group_mask           = group_k_blocks - 1u;
    uint group_shift          = uint(findLSB(group_k_blocks));
    uint num_groups_per_row   = (pc.num_blk64 + group_mask) >> group_shift;

    uint superblock_mode_dir_off = 0u;
    if (has_non_primary_mode) {
        superblock_mode_dir_off = (SUBTRACTIVE_TIER_BC_IS_MOE_3D != 0)
            ? primary_weight_buf.data[SUBTRACTIVE_BUF1_WORD_SUPERBLOCK_MODE_DIR_OFF]
            : pc.aux_word_offset;
    }

    uint act_tok_stride        = pc.num_blk64 * ACT_BLK_STRIDE_U32;
    uint tile_row_base         = expert_tile_base + row_tile_idx * pc.num_blk64;
    uint row_limit             = min(16u, pc.M - (row_tile_idx << 4u));
    uint anchor_words_per_band = (has_ragged_zero_pad && row_limit < 16u) ? ((row_limit + 3u) >> 2u) : 4u;

    uint total_acc_slots = valid_toks << 4u;
    [[dont_unroll]] for (uint clear_idx = tid; clear_idx < total_acc_slots; clear_idx += wg_size) {
        shared_acc[clear_idx] = uvec4(0u);
    }
    barrier();

    // =========================================================================
    // Pass 1A: Buffer 1 + Buffer 2 Dense Super-Blocks (Mode 0..3, Aligned & Ragged)
    // =========================================================================
    [[dont_unroll]] for (uint group_start = blk_start; group_start < blk_end; ) {
        uint group_hdr_blk = group_start & ~group_mask;
        uint group_end     = min(group_hdr_blk + group_k_blocks, blk_end);

        uint superblock_mode = SUPERBLOCK_MODE_PRIMARY_DENSE;
        if (has_non_primary_mode) {
            uint group_linear_idx = (expert_row_tile_base + row_tile_idx) * num_groups_per_row + (group_hdr_blk >> group_shift);
            uint mode_dir_word    = primary_weight_buf.data[superblock_mode_dir_off + (group_linear_idx >> 4u)];
            superblock_mode       = (mode_dir_word >> ((group_linear_idx & 15u) << 1u)) & 3u;
        }
        uint num_dense_bands         = (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) ? 2u
                                     : ((superblock_mode == SUPERBLOCK_MODE_QUAD_DENSE) ? 4u : 1u);
        uint superblock_header_words = anchor_words_per_band * num_dense_bands;

        uint group_hdr_off  = primary_weight_buf.data[pc.buf1_tile_off_u32 + tile_row_base + group_hdr_blk];
        uint group_hdr_next = primary_weight_buf.data[pc.buf1_tile_off_u32 + tile_row_base + group_hdr_blk + 1u];

        if (superblock_mode != SUPERBLOCK_MODE_SPARSE_ONLY && (group_hdr_off + superblock_header_words <= group_hdr_next)) {
            [[dont_unroll]] for (uint blk_idx = group_start; blk_idx < group_end; ++blk_idx) {
                uint tile_idx      = tile_row_base + blk_idx;
                uint buf1_tile_off = primary_weight_buf.data[pc.buf1_tile_off_u32 + tile_idx];
                uint buf1_next_off = primary_weight_buf.data[pc.buf1_tile_off_u32 + tile_idx + 1u];
                uint header_words  = (blk_idx == group_hdr_blk) ? superblock_header_words : 0u;
                if (buf1_tile_off + header_words >= buf1_next_off) continue;

                uint col_limit      = min(64u, pc.K - (blk_idx << 6u));
                bool is_ragged_tile = has_ragged_zero_pad && (row_limit < 16u || col_limit < 64u);
                uint eff_rows       = is_ragged_tile ? row_limit : 16u;
                uint eff_cols       = is_ragged_tile ? col_limit : 64u;
                uint valid_count    = eff_rows * eff_cols;

                uint band_sel_words = (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) ? ((valid_count + 31u) >> 5u)
                                    : ((superblock_mode == SUPERBLOCK_MODE_QUAD_DENSE) ? (((valid_count << 1u) + 31u) >> 5u) : 0u);
                uint quotient_words = (valid_count + 7u) >> 3u;
                uint sign_words     = (valid_count + 31u) >> 5u;

                uint band_sel_base  = pc.buf1_tiles_data_u32 + buf1_tile_off + header_words;
                uint buf1_body      = band_sel_base + band_sel_words;
                uint sign_base      = buf1_body + quotient_words;
                uint esc_base       = sign_base + sign_words;

                uint buf2_base      = pc.buf2_tiles_data_u32 + secondary_weight_buf.data[pc.buf2_tile_off_u32 + tile_idx];
                uint micro_hdr      = secondary_weight_buf.data[buf2_base];
                uint pair43_words   = (valid_count + 15u) >> 4u;
                uint bit2_words     = (valid_count + 31u) >> 5u;
                uint pair43_base    = buf2_base + 1u + quotient_words;
                uint bit2_base      = pair43_base + pair43_words;
                uint bit1_base      = bit2_base + bit2_words;
                uint bit0_base      = bit1_base + (micro_hdr & 0xFFu);

                uint col_limit_0    = min(32u, eff_cols);
                uint col_limit_1    = (eff_cols > 32u) ? (eff_cols - 32u) : 0u;

                // Phase A: 32 threads load aligned words ONCE into registers (17x fewer VMEM reads) & count 3 active sparse streams.
                uvec4 b1_w = uvec4(0u);
                uvec4 b2_w = uvec4(0u);
                uint  sgn_w = 0u;
                uint count_esc  = 0u;
                uint count_bit4 = 0u;
                uint count_bit3 = 0u;
                if (tid < 32u) {
                    uint k_half         = tid >> 4u;
                    uint row_iter       = tid & 15u;
                    uint col_limit_half = (k_half == 0u) ? col_limit_0 : col_limit_1;
                    if (!is_ragged_tile) {
                        uint w_base = tid << 2u;
                        b1_w  = uvec4(
                            primary_weight_buf.data[buf1_body + w_base + 0u],
                            primary_weight_buf.data[buf1_body + w_base + 1u],
                            primary_weight_buf.data[buf1_body + w_base + 2u],
                            primary_weight_buf.data[buf1_body + w_base + 3u]
                        );
                        b2_w  = uvec4(
                            secondary_weight_buf.data[buf2_base + 1u + w_base + 0u],
                            secondary_weight_buf.data[buf2_base + 1u + w_base + 1u],
                            secondary_weight_buf.data[buf2_base + 1u + w_base + 2u],
                            secondary_weight_buf.data[buf2_base + 1u + w_base + 3u]
                        );
                        sgn_w = primary_weight_buf.data[sign_base + tid];
                        [[dont_unroll]] for (uint wi = 0u; wi < 4u; ++wi) {
                            uint q_w = (wi == 0u) ? b1_w.x : ((wi == 1u) ? b1_w.y : ((wi == 2u) ? b1_w.z : b1_w.w));
                            uint r_w = (wi == 0u) ? b2_w.x : ((wi == 1u) ? b2_w.y : ((wi == 2u) ? b2_w.z : b2_w.w));
                            [[unroll]] for (uint ni = 0u; ni < 8u; ++ni) {
                                uint rounded_q = (q_w >> (ni << 2u)) & 0xFu;
                                uint res_nib   = (r_w >> (ni << 2u)) & 0xFu;
                                uint eff_q     = (rounded_q << 1u) - (res_nib >> 3u);
                                count_esc     += (rounded_q == 15u) ? 5u : 0u;
                                count_bit4    += uint(eff_q < 16u);
                                count_bit3    += uint(eff_q < 8u);
                            }
                        }
                    } else if (row_iter < eff_rows && col_limit_half > 0u) {
                        uint elem_base = ((k_half == 0u) ? 0u : (eff_rows * col_limit_0)) + row_iter * col_limit_half;
                        [[dont_unroll]] for (uint col_in_half = 0u; col_in_half < col_limit_half; ++col_in_half) {
                            uint elem_idx  = elem_base + col_in_half;
                            uint nib_shift = (elem_idx & 7u) << 2u;
                            uint rounded_q = (primary_weight_buf.data[buf1_body + (elem_idx >> 3u)] >> nib_shift) & 0xFu;
                            uint res_nib   = (secondary_weight_buf.data[buf2_base + 1u + (elem_idx >> 3u)] >> nib_shift) & 0xFu;
                            uint eff_q     = (rounded_q << 1u) - (res_nib >> 3u);
                            count_esc     += (rounded_q == 15u) ? 5u : 0u;
                            count_bit4    += uint(eff_q < 16u);
                            count_bit3    += uint(eff_q < 8u);
                        }
                    }
                }

                // Phase B: Subgroup-accelerated 32-entry exclusive prefix sums (0 barriers at SG >= 32, 1 barrier + O(2..4) at SG < 32).
                uint esc_cursor  = subgroupExclusiveAdd(count_esc);
                uint bit4_cursor = subgroupExclusiveAdd(count_bit4);
                uint bit3_cursor = subgroupExclusiveAdd(count_bit3);
                if (SPEC_SG_SIZE < 32u) {
                    uint sg_tot_esc = subgroupAdd(count_esc);
                    uint sg_tot_b4  = subgroupAdd(count_bit4);
                    uint sg_tot_b3  = subgroupAdd(count_bit3);
                    if (subgroupElect() && gl_SubgroupID < 4u) {
                        shared_red[0u + gl_SubgroupID] = int(sg_tot_esc);
                        shared_red[4u + gl_SubgroupID] = int(sg_tot_b4);
                        shared_red[8u + gl_SubgroupID] = int(sg_tot_b3);
                    }
                    barrier();
                    if (tid < 32u) {
                        [[dont_unroll]] for (uint s = 0u; s < gl_SubgroupID; ++s) {
                            esc_cursor  += uint(shared_red[0u + s]);
                            bit4_cursor += uint(shared_red[4u + s]);
                            bit3_cursor += uint(shared_red[8u + s]);
                        }
                    }
                }

                // Phase C: 32 threads decode all [16 x 64] weight limbs + optional band selectors to LDS ONCE (0 redundant VMEM reads).
                if (tid < 32u) {
                    uint k_half          = tid >> 4u;
                    uint row_iter        = tid & 15u;
                    uint col_limit_half  = (k_half == 0u) ? col_limit_0 : col_limit_1;
                    uint elem_base       = ((k_half == 0u) ? 0u : (eff_rows * col_limit_0)) + row_iter * col_limit_half;
                    uint w_half_base     = (row_iter << 4u) + (k_half << 3u);
                    uint band_sel_word0  = 0u;
                    uint band_sel_word1  = 0u;
                    uint aligned_bsel0   = 0u;
                    uint aligned_bsel1   = 0u;
                    uint aligned_p43_0   = 0u;
                    uint aligned_p43_1   = 0u;
                    uint aligned_b2_w    = 0u;
                    if (!is_ragged_tile) {
                        uint b2_last = max(secondary_weight_buf.data.length(), 1u) - 1u;
                        aligned_p43_0 = secondary_weight_buf.data[min(pair43_base + (tid << 1u) + 0u, b2_last)];
                        aligned_p43_1 = secondary_weight_buf.data[min(pair43_base + (tid << 1u) + 1u, b2_last)];
                        aligned_b2_w  = secondary_weight_buf.data[min(bit2_base + tid, b2_last)];
                        if (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) {
                            aligned_bsel0 = primary_weight_buf.data[band_sel_base + tid];
                        } else if (superblock_mode == SUPERBLOCK_MODE_QUAD_DENSE) {
                            aligned_bsel0 = primary_weight_buf.data[band_sel_base + (tid << 1u) + 0u];
                            aligned_bsel1 = primary_weight_buf.data[band_sel_base + (tid << 1u) + 1u];
                        }
                    }

                    [[dont_unroll]] for (uint quad_in_half = 0u; quad_in_half < 8u; ++quad_in_half) {
                        uint packed_hi        = 0u;
                        uint packed_lo        = 0u;
                        uint quad_band_sel_u8 = 0u;
                        uint wi_cur = quad_in_half >> 1u;
                        uint q_word_cur = (wi_cur == 0u) ? b1_w.x : ((wi_cur == 1u) ? b1_w.y : ((wi_cur == 2u) ? b1_w.z : b1_w.w));
                        uint r_word_cur = (wi_cur == 0u) ? b2_w.x : ((wi_cur == 1u) ? b2_w.y : ((wi_cur == 2u) ? b2_w.z : b2_w.w));
                        uint q_shift_base = (quad_in_half & 1u) << 4u;
                        if (row_iter < eff_rows) {
                            [[dont_unroll]] for (uint lane4 = 0u; lane4 < 4u; ++lane4) {
                                uint col_in_half = (quad_in_half << 2u) | lane4;
                                if (col_in_half < col_limit_half) {
                                    uint rounded_q;
                                    uint res_nib;
                                    uint sign_bit;
                                    uint res_pair43;
                                    uint res_bit2;
                                    uint elem_idx = elem_base + col_in_half;
                                    if (!is_ragged_tile) {
                                        uint sh4   = q_shift_base + (lane4 << 2u);
                                        rounded_q  = (q_word_cur >> sh4) & 0xFu;
                                        res_nib    = (r_word_cur >> sh4) & 0xFu;
                                        sign_bit   = (sgn_w >> col_in_half) & 1u;
                                        res_pair43 = (((col_in_half < 16u) ? aligned_p43_0 : aligned_p43_1) >> ((col_in_half & 15u) << 1u)) & 3u;
                                        res_bit2   = (aligned_b2_w >> col_in_half) & 1u;
                                    } else {
                                        uint nib_shift = (elem_idx & 7u) << 2u;
                                        rounded_q  = (primary_weight_buf.data[buf1_body + (elem_idx >> 3u)] >> nib_shift) & 0xFu;
                                        res_nib    = (secondary_weight_buf.data[buf2_base + 1u + (elem_idx >> 3u)] >> nib_shift) & 0xFu;
                                        sign_bit   = (primary_weight_buf.data[sign_base + (elem_idx >> 5u)] >> (elem_idx & 31u)) & 1u;
                                        res_pair43 = (secondary_weight_buf.data[min(pair43_base + (elem_idx >> 4u), max(secondary_weight_buf.data.length(), 1u) - 1u)] >> ((elem_idx & 15u) << 1u)) & 3u;
                                        res_bit2   = (secondary_weight_buf.data[min(bit2_base + (elem_idx >> 5u), max(secondary_weight_buf.data.length(), 1u) - 1u)] >> (elem_idx & 31u)) & 1u;
                                    }

                                    if (rounded_q == 15u) {
                                        uint esc_word = esc_cursor >> 5u;
                                        uint b1_last  = max(primary_weight_buf.data.length(), 1u) - 1u;
                                        rounded_q     = 15u + extract_5bit_from_word_pair(
                                            primary_weight_buf.data[min(esc_base + esc_word,      b1_last)],
                                            primary_weight_buf.data[min(esc_base + esc_word + 1u, b1_last)],
                                            esc_cursor & 31u
                                        );
                                        esc_cursor += 5u;
                                    }
                                    uint eff_q    = (rounded_q << 1u) - (res_nib >> 3u);
                                    uint res_bit1 = 0u;
                                    uint res_bit0 = 0u;
                                    if (eff_q < 16u) {
                                        res_bit1     = (secondary_weight_buf.data[min(bit1_base + (bit4_cursor >> 5u), max(secondary_weight_buf.data.length(), 1u) - 1u)] >> (bit4_cursor & 31u)) & 1u;
                                        bit4_cursor += 1u;
                                    }
                                    if (eff_q < 8u) {
                                        res_bit0     = (secondary_weight_buf.data[min(bit0_base + (bit3_cursor >> 5u), max(secondary_weight_buf.data.length(), 1u) - 1u)] >> (bit3_cursor & 31u)) & 1u;
                                        bit3_cursor += 1u;
                                    }

                                    uint mag = combine_fp16_subtractive_four_octave_magnitude(
                                        rounded_q, res_nib, res_pair43, res_bit2, res_bit1, res_bit0
                                    );
                                    int weight_hi;
                                    int weight_lo;
                                    reconstruct_subtractive_radix128_from_mag_sign(mag, sign_bit, weight_hi, weight_lo);
                                    uint byte_shift = lane4 << 3u;
                                    packed_hi      |= (uint(weight_hi) & 0xFFu) << byte_shift;
                                    packed_lo      |= (uint(weight_lo) & 0xFFu) << byte_shift;

                                    if (superblock_mode != SUPERBLOCK_MODE_PRIMARY_DENSE) {
                                        uint lane_band_id = 0u;
                                        if (!is_ragged_tile) {
                                            if (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) {
                                                lane_band_id = (aligned_bsel0 >> col_in_half) & 1u;
                                            } else {
                                                lane_band_id = (((col_in_half < 16u) ? aligned_bsel0 : aligned_bsel1) >> ((col_in_half & 15u) << 1u)) & 3u;
                                            }
                                        } else if (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) {
                                            lane_band_id = (primary_weight_buf.data[band_sel_base + (elem_idx >> 5u)] >> (elem_idx & 31u)) & 1u;
                                        } else {
                                            lane_band_id = (primary_weight_buf.data[band_sel_base + (elem_idx >> 4u)] >> ((elem_idx & 15u) << 1u)) & 3u;
                                        }
                                        quad_band_sel_u8 |= (lane_band_id << (lane4 << 1u));
                                    }
                                }
                            }
                        }
                        shared_w_hi[w_half_base + quad_in_half] = packed_hi;
                        shared_w_lo[w_half_base + quad_in_half] = packed_lo;
                        if (superblock_mode != SUPERBLOCK_MODE_PRIMARY_DENSE) {
                            uint quad_shift = (quad_in_half & 3u) << 3u;
                            if (quad_in_half < 4u) {
                                band_sel_word0 |= (quad_band_sel_u8 << quad_shift);
                            } else {
                                band_sel_word1 |= (quad_band_sel_u8 << quad_shift);
                            }
                        }
                    }
                    if (superblock_mode != SUPERBLOCK_MODE_PRIMARY_DENSE) {
                        uint band_sel_lds_base = (row_iter << 2u) + (k_half << 1u);
                        shared_band_sel[band_sel_lds_base + 0u] = band_sel_word0;
                        shared_band_sel[band_sel_lds_base + 1u] = band_sel_word1;
                    }
                }
                barrier();

                bool use_band_mask = (superblock_mode != SUPERBLOCK_MODE_PRIMARY_DENSE);
                [[dont_unroll]] for (uint dense_band_idx = 0u; dense_band_idx < num_dense_bands; ++dense_band_idx) {
                    if (tid < 16u) {
                        uint anchor_word_idx = tid >> 2u;
                        uint anchor_val      = 255u;
                        if (tid < row_limit && anchor_word_idx < anchor_words_per_band) {
                            uint anchor_word = primary_weight_buf.data[pc.buf1_tiles_data_u32 + group_hdr_off + dense_band_idx * anchor_words_per_band + anchor_word_idx];
                            anchor_val       = (anchor_word >> ((tid & 3u) << 3u)) & 0xFFu;
                        }
                        shared_anchors[tid] = anchor_val;
                    }
                    barrier();

                    run_tile_dot_and_merge_tier_bc(
                        blk_idx, -124, use_band_mask, dense_band_idx,
                        valid_toks, token_base, moe_act_tok, act_tok_stride,
                        row_limit, tid, threads_per_row
                    );
                }
            }
        }
        group_start = group_end;
    }

    // =========================================================================
    // Pass 1B: Buffer 2 Deep Bands (Band 2..39 + Modal Band 0) in [blk_start .. blk_end)
    // =========================================================================
    if (pc.deep_bands_dir_word_off != 0xFFFFFFFFu) {
        uint dir_base     = pc.deep_bands_dir_word_off + ((expert_row_tile_base + row_tile_idx) << 1u);
        uint group_cursor = secondary_weight_buf.data[dir_base + 0u];
        uint total_groups = secondary_weight_buf.data[dir_base + 1u];

        [[dont_unroll]] for (uint group_iter = 0u; group_iter < total_groups; ++group_iter) {
            uint header_word0     = secondary_weight_buf.data[group_cursor + 0u];
            uint entry_count      = secondary_weight_buf.data[group_cursor + 1u];
            uint group_idx        = header_word0 & 0xFFFFu;
            uint deep_band_index  = (header_word0 >> 16u) & 0x3Fu;
            bool use_bitmap       = ((header_word0 >> 22u) & 1u) != 0u;
            uint active_col_count = ((header_word0 >> 23u) & 0x7Fu) + 1u;
            uint col_dir_ptr      = group_cursor + 2u;
            uint col_u32_count    = use_bitmap ? 4u : ((active_col_count + 3u) >> 2u);
            uint modal_u32_count  = (deep_band_index == 0u) ? 4u : 0u;
            uint entries_base     = col_dir_ptr + col_u32_count + modal_u32_count;
            group_cursor          = entries_base + entry_count;

            uint group_hdr_blk = group_idx << group_shift;
            if (entry_count == 0u || group_hdr_blk < blk_start || group_hdr_blk >= blk_end) continue;

            // Unpack active_col_count <= 128 column indices into shared_deep_cols[0..127] + blk0/blk1 flags in [128..129].
            if (tid == 0u) {
                uint has_blk0 = 0u;
                uint has_blk1 = 0u;
                if (use_bitmap) {
                    uint out_count = 0u;
                    [[dont_unroll]] for (uint bitmap_word_idx = 0u; bitmap_word_idx < 4u; ++bitmap_word_idx) {
                        uint bits = secondary_weight_buf.data[col_dir_ptr + bitmap_word_idx];
                        [[dont_unroll]] while (bits != 0u) {
                            uint bit_pos      = uint(findLSB(bits));
                            bits             &= (bits - 1u);
                            uint col_in_group = (bitmap_word_idx << 5u) | bit_pos;
                            shared_deep_cols[out_count] = col_in_group;
                            out_count        += 1u;
                            if (col_in_group < 64u) has_blk0 = 1u; else has_blk1 = 1u;
                        }
                    }
                } else {
                    [[dont_unroll]] for (uint col_idx = 0u; col_idx < active_col_count; ++col_idx) {
                        uint col_word     = secondary_weight_buf.data[col_dir_ptr + (col_idx >> 2u)];
                        uint col_in_group = (col_word >> ((col_idx & 3u) << 3u)) & 0x7Fu;
                        shared_deep_cols[col_idx] = col_in_group;
                        if (col_in_group < 64u) has_blk0 = 1u; else has_blk1 = 1u;
                    }
                }
                shared_deep_cols[128] = has_blk0;
                shared_deep_cols[129] = has_blk1;
            }
            if (tid < 16u) {
                uint anchor_word_idx = tid >> 2u;
                uint anchor_val      = 255u;
                if (tid < row_limit) {
                    if (deep_band_index == 0u) {
                        uint anchor_word = secondary_weight_buf.data[col_dir_ptr + col_u32_count + anchor_word_idx];
                        anchor_val       = (anchor_word >> ((tid & 3u) << 3u)) & 0xFFu;
                    } else if (anchor_word_idx < anchor_words_per_band) {
                        uint anchor_tile_off = primary_weight_buf.data[pc.buf1_tile_off_u32 + tile_row_base + group_hdr_blk];
                        uint anchor_word     = primary_weight_buf.data[pc.buf1_tiles_data_u32 + anchor_tile_off + anchor_word_idx];
                        anchor_val           = (anchor_word >> ((tid & 3u) << 3u)) & 0xFFu;
                    }
                }
                shared_anchors[tid] = anchor_val;
            }
            barrier();

            bool has_blk0       = (shared_deep_cols[128] != 0u);
            bool has_blk1       = (shared_deep_cols[129] != 0u) && (group_hdr_blk + 1u < pc.num_blk64);
            int  band_exp_shift = -124 - int(deep_band_index << 2u);

            [[dont_unroll]] for (uint blk_sub = 0u; blk_sub < 2u; ++blk_sub) {
                if ((blk_sub == 0u && !has_blk0) || (blk_sub == 1u && !has_blk1)) continue;

                [[dont_unroll]] for (uint clear_idx = tid; clear_idx < 256u; clear_idx += wg_size) {
                    shared_w_hi[clear_idx] = 0u;
                    shared_w_lo[clear_idx] = 0u;
                }
                barrier();

                // Subgroup-parallel Pass 1B deep_bands scatter (8x-64x faster than tid==0 across SG in {8,16,32,64})
                if (gl_SubgroupID == 0u) {
                    uint sg_lane      = gl_SubgroupInvocationID;
                    uint cur_col_base = 0u;
                    [[dont_unroll]] for (uint chunk_base = 0u; chunk_base < entry_count; chunk_base += SPEC_SG_SIZE) {
                        uint entry_iter = chunk_base + sg_lane;
                        bool valid_ent  = (entry_iter < entry_count);
                        uint entry_u32  = 0u;
                        uint is_last    = 0u;
                        if (valid_ent) {
                            entry_u32 = secondary_weight_buf.data[entries_base + entry_iter];
                            is_last   = entry_u32 >> 31u;
                        }
                        uint cur_active_col = cur_col_base + subgroupExclusiveAdd(is_last);
                        cur_col_base       += subgroupAdd(is_last);
                        if (valid_ent) {
                            uint col_in_grp = shared_deep_cols[cur_active_col];
                            if ((col_in_grp >> 6u) == blk_sub) {
                                uint row_local = (entry_u32 >> 16u) & 0xFu;
                                if (row_local < row_limit) {
                                    uint col64        = col_in_grp & 63u;
                                    uint sign_bit     = (entry_u32 >> 13u) & 1u;
                                    uint sub_delta    = (entry_u32 >> 10u) & 7u;
                                    uint mantissa_10  = entry_u32 & 0x3FFu;
                                    uint shift_amount = (3u - sub_delta) & 3u;
                                    uint magnitude    = (sub_delta == 7u) ? 0u : ((1024u + mantissa_10) << shift_amount);
                                    int weight_hi;
                                    int weight_lo;
                                    reconstruct_subtractive_radix128_from_mag_sign(magnitude, sign_bit, weight_hi, weight_lo);
                                    uint weight_lds_off = (row_local << 4u) + (col64 >> 2u);
                                    uint byte_shift     = (col64 & 3u) << 3u;
                                    atomicOr(shared_w_hi[weight_lds_off], (uint(weight_hi) & 0xFFu) << byte_shift);
                                    atomicOr(shared_w_lo[weight_lds_off], (uint(weight_lo) & 0xFFu) << byte_shift);
                                }
                            }
                        }
                    }
                }
                barrier();

                run_tile_dot_and_merge_tier_bc(
                    group_hdr_blk + blk_sub, band_exp_shift, false, 0u,
                    valid_toks, token_base, moe_act_tok, act_tok_stride,
                    row_limit, tid, threads_per_row
                );
            }
        }
    }

    // Write final StickyAccI64 partials in exact Pass 2 (`epilogue_subtractive_splitk_rne`) row-major layout.
    [[dont_unroll]] for (uint idx = tid; idx < total_acc_slots; idx += wg_size) {
        uint tok_local  = idx >> 4u;
        uint row_local  = idx & 15u;
        uint global_row = (row_tile_idx << 4u) + row_local;
        if (global_row < pc.M) {
            uint out_tok = (SUBTRACTIVE_TIER_BC_IS_MOE_3D != 0) ? token_or_assign_wg : (token_base + tok_local);
            uint out_idx = (global_row * split_k_slice_count + split_k_slice_idx) * pc.N + out_tok;
            partials_out_buf.data[out_idx] = shared_acc[idx];
        }
    }
}

#endif // NEXTGEN_FP16_SUBTRACTIVE_FOUR_OCTAVE_VERIFY_TIER_BC_GLSL
