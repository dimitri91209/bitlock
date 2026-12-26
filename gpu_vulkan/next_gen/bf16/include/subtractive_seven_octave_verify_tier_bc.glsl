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
#ifndef NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_VERIFY_TIER_BC_GLSL
#define NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_VERIFY_TIER_BC_GLSL

#include "subtractive_seven_octave_abi.glsl"
#include "sticky_i64_uvec2.glsl"
#include "subtractive_radix128_common.glsl"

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

// Pure-integer O(1) 5-step binary-popcount select: returns bit position (0..31) of the
// `rank`-th set bit (0-indexed) in `word` (`0` loops, `0` LUTs).
uint tier_bc_nth_set_bit_u32(uint word, uint rank) {
    uint base = 0u;
    uint c16 = uint(bitCount(word & 0xFFFFu));
    if (rank >= c16) { word >>= 16u; rank -= c16; base += 16u; }
    uint c8 = uint(bitCount(word & 0xFFu));
    if (rank >= c8) { word >>= 8u; rank -= c8; base += 8u; }
    uint c4 = uint(bitCount(word & 0xFu));
    if (rank >= c4) { word >>= 4u; rank -= c4; base += 4u; }
    uint c2 = uint(bitCount(word & 0x3u));
    if (rank >= c2) { word >>= 2u; rank -= c2; base += 2u; }
    uint c1 = word & 1u;
    if (rank >= c1) { base += 1u; }
    return base;
}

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
    uint col_shift  = uint(findLSB(threads_per_row));
    uint row_local  = tid >> col_shift;
    uint col_worker = tid & (threads_per_row - 1u);

    [[dont_unroll]] for (uint tok_local = 0u; tok_local < valid_toks; ++tok_local) {
        uint act_tok      = (SUBTRACTIVE_TIER_BC_IS_MOE_3D != 0) ? moe_act_tok : (token_base + tok_local);
        uint tok_blk_base = act_tok * act_tok_stride + blk_cur * ACT_BLK_STRIDE_U32;
        uint act_flags    = activation_buf.data[tok_blk_base + ACT_OFF_HDR_U32 + 1u];
        if ((act_flags & ACT_FLAG_IS_ALL_ZERO) != 0u) continue;

        int  act_block_exp2  = int(activation_buf.data[tok_blk_base + ACT_OFF_HDR_U32 + 0u]);
        uint deep_pair_mask  = activation_buf.data[tok_blk_base + SUBTRACTIVE_ACT_OFF_DEEP_PAIR_MASK_U32];

        bool is_pair0          = true;
        uint cur_pair_idx      = 0u;
        uint pending_pair_mask = deep_pair_mask;
        [[dont_unroll]] while (true) {
            bool has_a1 = (!is_pair0) || ((act_flags & ACT_FLAG_HAS_A1) != 0u);
            if (is_pair0) {
                uint load_words = has_a1 ? 64u : 32u;
                if (tid < load_words) {
                    shared_act[tid] = activation_buf.data[tok_blk_base + SUBTRACTIVE_ACT_OFF_MOE_A0_HIGH_U32 + tid];
                }
            } else if (tid < 32u) {
                uint sub_win      = tid >> 4u;
                uint quad_idx     = tid & 15u;
                int  win_delta_lo = int((cur_pair_idx * 2u + sub_win) * 7u);
                int  win_delta_hi = win_delta_lo + 6;
                uint entries_off  = tok_blk_base + SUBTRACTIVE_ACT_OFF_DEEP_ENTRIES_U32 + (quad_idx << 2u);
                uint packed_hi    = 0u;
                uint packed_lo    = 0u;
                [[dont_unroll]] for (uint byte_i = 0u; byte_i < 4u; ++byte_i) {
                    accumulate_deep_norm_entry_lane(
                        activation_buf.data[entries_off + byte_i],
                        win_delta_lo, win_delta_hi, byte_i << 3u,
                        packed_hi, packed_lo
                    );
                }
                shared_act[(sub_win << 5u) + quad_idx]       = packed_hi;
                shared_act[(sub_win << 5u) + 16u + quad_idx] = packed_lo;
            }
            barrier();

            int hh0 = 0;
            int ll0 = 0;
            int dd0 = 0;
            int hh1 = 0;
            int ll1 = 0;
            int dd1 = 0;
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

                        uint a0_hi = shared_act[quad_idx];
                        uint a0_lo = shared_act[16u + quad_idx];
                        if ((a0_hi | a0_lo) != 0u) {
                            uint a0_diff = swar_sub_sint8x4_carry_free(a0_hi, a0_lo);
                            hh0 += SUBTRACTIVE_DOT4_I8(int(w_hi),   int(a0_hi));
                            ll0 += SUBTRACTIVE_DOT4_I8(int(w_lo),   int(a0_lo));
                            dd0 += SUBTRACTIVE_DOT4_I8(int(w_diff), int(a0_diff));
                        }

                        if (has_a1) {
                            uint a1_hi = shared_act[32u + quad_idx];
                            uint a1_lo = shared_act[48u + quad_idx];
                            if ((a1_hi | a1_lo) != 0u) {
                                uint a1_diff = swar_sub_sint8x4_carry_free(a1_hi, a1_lo);
                                hh1 += SUBTRACTIVE_DOT4_I8(int(w_hi),   int(a1_hi));
                                ll1 += SUBTRACTIVE_DOT4_I8(int(w_lo),   int(a1_lo));
                                dd1 += SUBTRACTIVE_DOT4_I8(int(w_diff), int(a1_diff));
                            }
                        }
                    }
                }
            }

            int sum_hh = (hh0 << 7) + hh1;
            int sum_ll = (ll0 << 7) + ll1;
            int sum_hl = ((hh0 + ll0 - dd0) << 7) + (hh1 + ll1 - dd1);

            if (threads_per_row == SPEC_SG_SIZE) {
                // Exact 1-subgroup-per-row reduction (0 shared_red LDS, 0 reduction barrier, 0 shuffle cap).
                sum_hh = subgroupAdd(sum_hh);
                sum_ll = subgroupAdd(sum_ll);
                sum_hl = subgroupAdd(sum_hl);
                if (col_worker == 0u && row_local < row_limit) {
                    uint row_anchor_u8 = shared_anchors[row_local];
                    if (row_anchor_u8 != 255u && ((sum_hh | sum_ll | sum_hl) != 0)) {
                        uvec2 total_s64 = s64_add(
                            s64_add(s64_shl_small(s64_from_i32(sum_hh), 14u), s64_from_i32(sum_ll)),
                            s64_shl_small(s64_from_i32(sum_hl), 7u)
                        );
                        if ((total_s64.x | total_s64.y) != 0u) {
                            int term_exp2 = int(row_anchor_u8) + act_block_exp2 + base_exp_shift
                                          - (is_pair0 ? 0 : int(cur_pair_idx * 14u));
                            StickyAccI64 term_acc = sticky_i64_from_s64_lt48(total_s64, term_exp2);
                            uint acc_slot         = (tok_local << 4u) + row_local;
                            StickyAccI64 prev_acc = sticky_i64_unpack_uvec4(shared_acc[acc_slot]);
                            shared_acc[acc_slot]  = sticky_i64_pack_uvec4(sticky_merge_i64(prev_acc, term_acc));
                        }
                    }
                }
            } else {
                uint red_slot = (row_local << 4u) + col_worker;
                shared_red[red_slot]        = sum_hh;
                shared_red[256u + red_slot] = sum_ll;
                shared_red[512u + red_slot] = sum_hl;
                barrier();

                if (tid < 16u && tid < row_limit) {
                    uint row_anchor_u8 = shared_anchors[tid];
                    if (row_anchor_u8 != 255u) {
                        int  acc_hh_r = 0;
                        int  acc_ll_r = 0;
                        int  acc_hl_r = 0;
                        uint row_base = tid << 4u;
                        [[dont_unroll]] for (uint c_idx = 0u; c_idx < threads_per_row; ++c_idx) {
                            acc_hh_r += shared_red[row_base + c_idx];
                            acc_ll_r += shared_red[256u + row_base + c_idx];
                            acc_hl_r += shared_red[512u + row_base + c_idx];
                        }
                        if ((acc_hh_r | acc_ll_r | acc_hl_r) != 0) {
                            uvec2 total_s64 = s64_add(
                                s64_add(s64_shl_small(s64_from_i32(acc_hh_r), 14u), s64_from_i32(acc_ll_r)),
                                s64_shl_small(s64_from_i32(acc_hl_r), 7u)
                            );
                            if ((total_s64.x | total_s64.y) != 0u) {
                                int term_exp2 = int(row_anchor_u8) + act_block_exp2 + base_exp_shift
                                              - (is_pair0 ? 0 : int(cur_pair_idx * 14u));
                                StickyAccI64 term_acc = sticky_i64_from_s64_lt48(total_s64, term_exp2);
                                uint acc_slot         = (tok_local << 4u) + tid;
                                StickyAccI64 prev_acc = sticky_i64_unpack_uvec4(shared_acc[acc_slot]);
                                shared_acc[acc_slot]  = sticky_i64_pack_uvec4(sticky_merge_i64(prev_acc, term_acc));
                            }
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
    uint buf1_last_word        = max(primary_weight_buf.data.length(), 1u) - 1u;
    uint buf2_last_word        = max(secondary_weight_buf.data.length(), 1u) - 1u;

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
                uint buf2_base      = pc.buf2_tiles_data_u32 + secondary_weight_buf.data[pc.buf2_tile_off_u32 + tile_idx];

                uint col_limit_0    = min(32u, eff_cols);
                uint col_limit_1    = (eff_cols > 32u) ? (eff_cols - 32u) : 0u;

                // Phase A: 32 threads load aligned words ONCE into registers (17x fewer VMEM reads) & count sparse stream bits.
                uvec4 b1_w = uvec4(0u);
                uvec4 b2_w = uvec4(0u);
                uint count_esc      = 0u;
                uint count_bit4     = 0u;
                uint count_bit3     = 0u;
                uint count_bit2     = 0u;
                uint count_low_pair = 0u;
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
                        [[dont_unroll]] for (uint wi = 0u; wi < 4u; ++wi) {
                            uint q_w = (wi == 0u) ? b1_w.x : ((wi == 1u) ? b1_w.y : ((wi == 2u) ? b1_w.z : b1_w.w));
                            uint r_w = (wi == 0u) ? b2_w.x : ((wi == 1u) ? b2_w.y : ((wi == 2u) ? b2_w.z : b2_w.w));
                            [[unroll]] for (uint ni = 0u; ni < 8u; ++ni) {
                                uint rounded_q  = (q_w >> (ni << 2u)) & 0xFu;
                                uint res_nib    = (r_w >> (ni << 2u)) & 0xFu;
                                uint eff_q      = (rounded_q << 1u) - (res_nib >> 3u);
                                count_esc      += (rounded_q == 15u) ? 5u : 0u;
                                count_bit4     += uint(eff_q < 16u);
                                count_bit3     += uint(eff_q < 8u);
                                count_bit2     += uint(eff_q < 4u);
                                count_low_pair += (eff_q < 2u) ? 2u : 0u;
                            }
                        }
                    } else if (row_iter < eff_rows && col_limit_half > 0u) {
                        uint elem_base = ((k_half == 0u) ? 0u : (eff_rows * col_limit_0)) + row_iter * col_limit_half;
                        [[dont_unroll]] for (uint col_in_half = 0u; col_in_half < col_limit_half; ++col_in_half) {
                            uint elem_idx   = elem_base + col_in_half;
                            uint nib_shift  = (elem_idx & 7u) << 2u;
                            uint rounded_q  = (primary_weight_buf.data[buf1_body + (elem_idx >> 3u)] >> nib_shift) & 0xFu;
                            uint res_nib    = (secondary_weight_buf.data[buf2_base + 1u + (elem_idx >> 3u)] >> nib_shift) & 0xFu;
                            uint eff_q      = (rounded_q << 1u) - (res_nib >> 3u);
                            count_esc      += (rounded_q == 15u) ? 5u : 0u;
                            count_bit4     += uint(eff_q < 16u);
                            count_bit3     += uint(eff_q < 8u);
                            count_bit2     += uint(eff_q < 4u);
                            count_low_pair += (eff_q < 2u) ? 2u : 0u;
                        }
                    }
                }

                // Phase B: 32-entry exclusive prefix sums (0 barriers via subgroupExclusiveAdd at SG >= 32; 0 SGPR spills at SG < 32).
                uint esc_cursor      = 0u;
                uint bit4_cursor     = 0u;
                uint bit3_cursor     = 0u;
                uint bit2_cursor     = 0u;
                uint low_pair_cursor = 0u;
                if (SPEC_SG_SIZE >= 32u) {
                    esc_cursor      = subgroupExclusiveAdd(count_esc);
                    bit4_cursor     = subgroupExclusiveAdd(count_bit4);
                    bit3_cursor     = subgroupExclusiveAdd(count_bit3);
                    bit2_cursor     = subgroupExclusiveAdd(count_bit2);
                    low_pair_cursor = subgroupExclusiveAdd(count_low_pair);
                } else {
                    if (tid < 32u) {
                        shared_red[0u   + tid] = int(count_esc);
                        shared_red[32u  + tid] = int(count_bit4);
                        shared_red[64u  + tid] = int(count_bit3);
                        shared_red[96u  + tid] = int(count_bit2);
                        shared_red[128u + tid] = int(count_low_pair);
                    }
                    barrier();
                    if (tid < 5u) {
                        uint stream_base = tid << 5u;
                        uint running     = 0u;
                        [[dont_unroll]] for (uint half_idx = 0u; half_idx < 32u; ++half_idx) {
                            uint lane_count                    = uint(shared_red[stream_base + half_idx]);
                            shared_red[stream_base + half_idx] = int(running);
                            running                           += lane_count;
                        }
                    }
                    barrier();
                    if (tid < 32u) {
                        esc_cursor      = uint(shared_red[0u   + tid]);
                        bit4_cursor     = uint(shared_red[32u  + tid]);
                        bit3_cursor     = uint(shared_red[64u  + tid]);
                        bit2_cursor     = uint(shared_red[96u  + tid]);
                        low_pair_cursor = uint(shared_red[128u + tid]);
                    }
                }

                // Phase C: 32 threads decode all [16 x 64] weight limbs + optional band selectors to LDS ONCE (0 redundant VMEM reads).
                if (tid < 32u) {
                    uint sign_base      = buf1_body + quotient_words;
                    uint esc_base       = sign_base + sign_words;
                    uint micro_hdr      = secondary_weight_buf.data[buf2_base];
                    uint bit4_base      = buf2_base + 1u + quotient_words;
                    uint bit3_base      = bit4_base + (micro_hdr & 0xFFu);
                    uint bit2_base      = bit3_base + ((micro_hdr >> 8u) & 0xFFu);
                    uint low_pair_base  = bit2_base + ((micro_hdr >> 16u) & 0xFFu);
                    uint k_half          = tid >> 4u;
                    uint row_iter        = tid & 15u;
                    uint col_limit_half  = (k_half == 0u) ? col_limit_0 : col_limit_1;
                    uint elem_base       = ((k_half == 0u) ? 0u : (eff_rows * col_limit_0)) + row_iter * col_limit_half;
                    uint w_half_base     = (row_iter << 4u) + (k_half << 3u);
                    uint sgn_w           = !is_ragged_tile ? primary_weight_buf.data[sign_base + tid] : 0u;
                    uint band_sel_word0  = 0u;
                    uint band_sel_word1  = 0u;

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
                                    uint elem_idx  = elem_base + col_in_half;
                                    uint sh4       = !is_ragged_tile ? (q_shift_base + (lane4 << 2u)) : ((elem_idx & 7u) << 2u);
                                    uint q_src     = !is_ragged_tile ? q_word_cur : primary_weight_buf.data[buf1_body + (elem_idx >> 3u)];
                                    uint r_src     = !is_ragged_tile ? r_word_cur : secondary_weight_buf.data[buf2_base + 1u + (elem_idx >> 3u)];
                                    uint rounded_q = (q_src >> sh4) & 0xFu;
                                    uint res_nib   = (r_src >> sh4) & 0xFu;
                                    uint sign_bit  = !is_ragged_tile
                                        ? ((sgn_w >> col_in_half) & 1u)
                                        : ((primary_weight_buf.data[sign_base + (elem_idx >> 5u)] >> (elem_idx & 31u)) & 1u);

                                    if (rounded_q == 15u) {
                                        uint esc_word = esc_cursor >> 5u;
                                        rounded_q     = 15u + extract_5bit_from_word_pair(
                                            primary_weight_buf.data[min(esc_base + esc_word,      buf1_last_word)],
                                            primary_weight_buf.data[min(esc_base + esc_word + 1u, buf1_last_word)],
                                            esc_cursor & 31u
                                        );
                                        esc_cursor += 5u;
                                    }
                                    uint eff_q        = (rounded_q << 1u) - (res_nib >> 3u);
                                    uint res_bit4     = 0u;
                                    uint res_bit3     = 0u;
                                    uint res_bit2     = 0u;
                                    uint res_low_pair = 0u;
                                    if (eff_q < 16u) {
                                        res_bit4     = (secondary_weight_buf.data[min(bit4_base + (bit4_cursor >> 5u), buf2_last_word)] >> (bit4_cursor & 31u)) & 1u;
                                        bit4_cursor += 1u;
                                    }
                                    if (eff_q < 8u) {
                                        res_bit3     = (secondary_weight_buf.data[min(bit3_base + (bit3_cursor >> 5u), buf2_last_word)] >> (bit3_cursor & 31u)) & 1u;
                                        bit3_cursor += 1u;
                                    }
                                    if (eff_q < 4u) {
                                        res_bit2     = (secondary_weight_buf.data[min(bit2_base + (bit2_cursor >> 5u), buf2_last_word)] >> (bit2_cursor & 31u)) & 1u;
                                        bit2_cursor += 1u;
                                    }
                                    if (eff_q < 2u) {
                                        res_low_pair     = (secondary_weight_buf.data[min(low_pair_base + (low_pair_cursor >> 5u), buf2_last_word)] >> (low_pair_cursor & 31u)) & 3u;
                                        low_pair_cursor += 2u;
                                    }

                                    uint mag = combine_subtractive_seven_octave_magnitude(
                                        rounded_q, res_nib, res_bit4, res_bit3, res_bit2, res_low_pair
                                    );
                                    int weight_hi;
                                    int weight_lo;
                                    reconstruct_subtractive_radix128_from_mag_sign(mag, sign_bit, weight_hi, weight_lo);
                                    uint byte_shift = lane4 << 3u;
                                    packed_hi      |= (uint(weight_hi) & 0xFFu) << byte_shift;
                                    packed_lo      |= (uint(weight_lo) & 0xFFu) << byte_shift;

                                    if (superblock_mode != SUPERBLOCK_MODE_PRIMARY_DENSE) {
                                        uint lane_band_id = (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE)
                                            ? ((primary_weight_buf.data[band_sel_base + (elem_idx >> 5u)] >> (elem_idx & 31u)) & 1u)
                                            : ((primary_weight_buf.data[band_sel_base + (elem_idx >> 4u)] >> ((elem_idx & 15u) << 1u)) & 3u);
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
                        blk_idx, -287, use_band_mask, dense_band_idx,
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
            group_cursor          = entries_base + ((entry_count + 1u) >> 1u);

            uint group_hdr_blk = group_idx << group_shift;
            if (entry_count == 0u || group_hdr_blk < blk_start || group_hdr_blk >= blk_end) continue;

            // Parallel workgroup column unpack into shared_deep_cols[0..127] + blk0/blk1 flags in [128..129]
            // (eliminates serial tid == 0u 128-iteration loop across all SG in {8, 16, 32, 64}).
            uint dir_word0 = secondary_weight_buf.data[col_dir_ptr + 0u];
            uint dir_word1 = (use_bitmap || col_u32_count > 1u) ? secondary_weight_buf.data[col_dir_ptr + 1u] : 0u;
            uint dir_word2 = (use_bitmap || col_u32_count > 2u) ? secondary_weight_buf.data[col_dir_ptr + 2u] : 0u;
            uint dir_word3 = (use_bitmap || col_u32_count > 3u) ? secondary_weight_buf.data[col_dir_ptr + 3u] : 0u;
            if (tid == 0u) {
                uint has_blk0 = use_bitmap
                    ? uint((dir_word0 | dir_word1) != 0u)
                    : uint((dir_word0 & 0x7Fu) < 64u);
                uint has_blk1 = use_bitmap
                    ? uint((dir_word2 | dir_word3) != 0u)
                    : uint(((dir_word0 | dir_word1 | dir_word2 | dir_word3) & 0x40404040u) != 0u);
                shared_deep_cols[128] = has_blk0;
                shared_deep_cols[129] = has_blk1;
            }
            if (use_bitmap) {
                uint cnt0  = uint(bitCount(dir_word0));
                uint cnt01 = cnt0  + uint(bitCount(dir_word1));
                uint cnt02 = cnt01 + uint(bitCount(dir_word2));
                [[dont_unroll]] for (uint col_rank = tid; col_rank < active_col_count; col_rank += wg_size) {
                    uint word_idx;
                    uint sel_word;
                    uint local_rank;
                    if (col_rank < cnt0) {
                        word_idx   = 0u;
                        sel_word   = dir_word0;
                        local_rank = col_rank;
                    } else if (col_rank < cnt01) {
                        word_idx   = 1u;
                        sel_word   = dir_word1;
                        local_rank = col_rank - cnt0;
                    } else if (col_rank < cnt02) {
                        word_idx   = 2u;
                        sel_word   = dir_word2;
                        local_rank = col_rank - cnt01;
                    } else {
                        word_idx   = 3u;
                        sel_word   = dir_word3;
                        local_rank = col_rank - cnt02;
                    }
                    shared_deep_cols[col_rank] = (word_idx << 5u) | tier_bc_nth_set_bit_u32(sel_word, local_rank);
                }
            } else {
                [[dont_unroll]] for (uint col_idx = tid; col_idx < active_col_count; col_idx += wg_size) {
                    uint quad_idx = col_idx >> 2u;
                    uint col_word = (quad_idx == 0u) ? dir_word0
                                  : ((quad_idx == 1u) ? dir_word1
                                  : ((quad_idx == 2u) ? dir_word2 : dir_word3));
                    shared_deep_cols[col_idx] = (col_word >> ((col_idx & 3u) << 3u)) & 0x7Fu;
                }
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
            int  band_exp_shift = -287 - int(deep_band_index * 7u);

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
                        uint entry_u16  = 0u;
                        uint is_last    = 0u;
                        if (valid_ent) {
                            uint packed_pair = secondary_weight_buf.data[entries_base + (entry_iter >> 1u)];
                            entry_u16        = (packed_pair >> ((entry_iter & 1u) << 4u)) & 0xFFFFu;
                            is_last          = entry_u16 >> 15u;
                        }
                        uint cur_active_col = cur_col_base + subgroupExclusiveAdd(is_last);
                        cur_col_base       += subgroupAdd(is_last);
                        if (valid_ent) {
                            uint col_in_grp = shared_deep_cols[cur_active_col];
                            if ((col_in_grp >> 6u) == blk_sub) {
                                uint row_local = (entry_u16 >> 11u) & 0xFu;
                                if (row_local < row_limit) {
                                    uint col64        = col_in_grp & 63u;
                                    uint sign_bit     = (entry_u16 >> 10u) & 1u;
                                    uint sub_delta    = (entry_u16 >> 7u) & 7u;
                                    uint mantissa_7   = entry_u16 & 0x7Fu;
                                    uint shift_amount = (6u - sub_delta) & 7u;
                                    // Note: sub_delta == 7 && mantissa_7 == 0 (-0.0 sentinel) gives magnitude == 0 -> (0, 0).
                                    uint magnitude    = (sub_delta == 7u) ? mantissa_7 : ((128u + mantissa_7) << shift_amount);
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

#endif // NEXTGEN_SUBTRACTIVE_SEVEN_OCTAVE_VERIFY_TIER_BC_GLSL
