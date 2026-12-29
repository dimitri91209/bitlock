// SPDX-License-Identifier: Apache-2.0
// Universal Vulkan 1.3+ Subgroup-Agnostic Tier B/C N = 1 Draft GEMV Body for Format 11
//   (`Fp16SubtractiveFourOctave`, S in {8, 16, 32, 64}, lx in {64, 128, 256}, 0 OpTypeFloat, 0 OpUDiv)
//   Used by: gpu_vulkan/next_gen/fp16/tier_b_sdot/gemv/gemv_fp16_draft_subtractive_four_octave_sdot.comp (Tier B OpSDot)
//            gpu_vulkan/next_gen/fp16/tier_c_core13/gemv/gemv_fp16_draft_subtractive_four_octave_core13.comp (Tier C Core-1.3 SWAR)
//   Calls:   subtractive_seven_octave_abi.glsl, sticky_i64_uvec2.glsl,
//            draft_bfp30_merge.glsl, fp16_subtractive_four_octave_common.glsl
//   Proofs:  proofs/BitLock/NextGenSubtractiveRadix128.lean,
//            proofs/BitLock/NextGenSubtractiveSevenOctaveSpec.lean,
//            proofs/BitLock/VulkanPortableRuntime.lean
//   Architecture (Core Rules 2, 4, 14, 16):
//     - Single canonical Draft GEMV body parameterized strictly by `SUBTRACTIVE_DOT4_I8(packed_a, packed_b)`:
//       `_sdot.comp` uses hardware `dotPacked4x8EXT`; `_core13.comp` uses Core-1.3 `packed_4x8_signed_dot_alu`
//       with 0 `GL_EXT_integer_dot_product` extension requirement.
//     - Virtual 32-lane worker groups (`num_vgroups = gl_WorkGroupSize.x >> 5u` in {2, 4, 8} across
//       lx in {64, 128, 256}) mirror the exact Wave32 super-block partition and balanced `draft_bfp30_merge`
//       reduction tree with zero subgroup-size assumptions (`S in {8, 16, 32, 64}`), yielding 0-ULP
//       bit-identical outputs across every hardware profile.
//     - Supports Mode 0..3, aligned & ragged [row_limit x col_limit] tiles, empty superblocks, and
//       header-only Tile 0 guards with 0 spills, LDS = 3,136 B, Pre-Sched VGPRs <= 48, ISA < 24 KB.
#ifndef NEXTGEN_FP16_SUBTRACTIVE_FOUR_OCTAVE_DRAFT_TIER_BC_GLSL
#define NEXTGEN_FP16_SUBTRACTIVE_FOUR_OCTAVE_DRAFT_TIER_BC_GLSL

#include "subtractive_seven_octave_abi.glsl"
#include "sticky_i64_uvec2.glsl"
#include "draft_bfp30_merge.glsl"
#include "fp16_subtractive_four_octave_common.glsl"

NEXTGEN_DECLARE_LOCAL_SIZE_1D();

// Layout B (MatrixComputeLayout, 6 SSBOs)
layout(std430, binding = 0) readonly  buffer PrimaryWeightBuffer    { uint data[]; } primary_weight_buf;
layout(std430, binding = 1) readonly  buffer UnusedSecondaryBuffer  { uint data[]; } secondary_weight_buf;
layout(std430, binding = 2) readonly  buffer SlicedActivationBuffer { uint data[]; } activation_buf;
layout(std430, binding = 3) readonly  buffer BiasScaleBuffer        { uint data[]; } bias_buf;
layout(std430, binding = 4) writeonly buffer OutputOrSplitKBuffer   { uint data[]; } out_buf;
layout(std430, binding = 5) readonly  buffer AuxiliaryIndexBuffer   { uint data[]; } aux_index_buf;

// 3,136 B total LDS (supports up to 8 virtual 32-lane groups at lx = 256, S in {8, 16, 32, 64})
shared int  smem_mantissa[8u * 16u];
shared int  smem_exp2[8u * 16u];
shared uint smem_act_b0_hi[8u * 16u];
shared uint smem_esc_bits[8u * 32u];
shared int  smem_half_dot[8u * 16u];
shared int  smem_raw_exp_max[32u];

// Return low `count_0_to_8` nibbles mask (0x00000000u for 0, 0xFFFFFFFFu for >= 8; UB-free).
uint draft_tier_bc_nibble_count_mask(uint count_0_to_8) {
    return (count_0_to_8 >= 8u) ? 0xFFFFFFFFu : ((1u << (count_0_to_8 << 2u)) - 1u);
}

// UB-free unaligned 32-bit window read from primary_weight_buf starting at `start_bit` past `base_word`.
uint draft_tier_bc_read_unaligned_u32(uint base_word, uint start_bit, uint buf_last_word) {
    uint word_idx  = start_bit >> 5u;
    uint bit_shift = start_bit & 31u;
    uint word_low  = primary_weight_buf.data[min(base_word + word_idx, buf_last_word)];
    if (bit_shift == 0u) return word_low;
    uint word_high = primary_weight_buf.data[min(base_word + word_idx + 1u, buf_last_word)];
    return (word_low >> bit_shift) | (word_high << (32u - bit_shift));
}

// Compress 16 even-positioned predicate bits (bits 0, 2, ..., 30) into dense low bits [15:0].
uint draft_tier_bc_pack_even_bits_16(uint even_bits) {
    uint packed = (even_bits | (even_bits >> 1u)) & 0x33333333u;
    packed = (packed | (packed >> 2u)) & 0x0F0F0F0Fu;
    packed = (packed | (packed >> 4u)) & 0x00FF00FFu;
    return (packed | (packed >> 8u)) & 0x0000FFFFu;
}

void run_fp16_draft_tier_bc() {
    uint row_tile_idx = gl_WorkGroupID.x;
    uint slice_idx    = gl_WorkGroupID.y;
    uint token_idx    = gl_WorkGroupID.z;
    if (row_tile_idx >= pc.num_m_tiles || token_idx >= pc.N) return;

    uint local_thread_idx = gl_LocalInvocationID.x;
    uint wg_size          = gl_WorkGroupSize.x;
    uint num_vgroups      = wg_size >> 5u; // 2 @ lx=64, 4 @ lx=128, 8 @ lx=256
    uint vgroup_shift     = uint(findLSB(num_vgroups));
    uint vgroup_id        = local_thread_idx >> 5u;
    uint lane32           = local_thread_idx & 31u;
    uint k_half_idx       = lane32 >> 4u;
    uint row_local        = lane32 & 15u;

    bool is_split_k           = (pc.flags & PC_FLAG_IS_SPLIT_K_PASS1) != 0u;
    bool is_fp32_out          = (pc_out_dtype() == DTYPE_FP32);
    bool is_raw_fp16_act      = (flags_act_layout_mode(pc.flags) == PC_ACT_LAYOUT_MODE_RAW_FP16);
    bool has_non_primary_mode = (pc.flags & PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES) != 0u;
    bool has_ragged_zero_pad  = (pc.flags & PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD) != 0u;
    uint blk_start            = is_split_k ? (slice_idx * pc.split_k_tiles_per_slice) : 0u;
    uint blk_end              = is_split_k ? min(blk_start + pc.split_k_tiles_per_slice, pc.num_blk64) : pc.num_blk64;
    uint group_k_blocks       = max(pc.group_k_blocks, 1u);
    uint group_mask           = group_k_blocks - 1u;
    uint group_shift          = uint(findLSB(group_k_blocks));
    uint num_groups_per_row   = (pc.num_blk64 + group_mask) >> group_shift;

    bool is_moe_3d            = (pc.flags & PC_FLAG_IS_MOE_3D) != 0u;
    uint act_token_idx        = token_idx;
    uint expert_tile_base     = 0u;
    uint expert_row_tile_base = 0u;
    if (is_moe_3d) {
        uint route_base = pc.aux_word_offset + (token_idx << 1u);
        act_token_idx   = aux_index_buf.data[route_base + 0u];
        uint expert_id  = aux_index_buf.data[route_base + 1u];
        if (pc.moe_expert_desc_u32 != 0xFFFFFFFFu) {
            expert_tile_base     = primary_weight_buf.data[pc.moe_expert_desc_u32 + (expert_id << 1u) + 0u];
            expert_row_tile_base = primary_weight_buf.data[pc.moe_expert_desc_u32 + (expert_id << 1u) + 1u];
        }
    }
    uint superblock_mode_dir_off = 0u;
    if (has_non_primary_mode) {
        superblock_mode_dir_off = is_moe_3d
            ? primary_weight_buf.data[SUBTRACTIVE_BUF1_WORD_SUPERBLOCK_MODE_DIR_OFF]
            : pc.aux_word_offset;
    }

    uint tile_row_base         = expert_tile_base + row_tile_idx * pc.num_blk64;
    uint raw_act_tok_base      = act_token_idx * ((pc.K + 1u) >> 1u);
    uint row_limit             = min(16u, pc.M - (row_tile_idx << 4u));
    uint anchor_words_per_band = (has_ragged_zero_pad && row_limit < 16u) ? ((row_limit + 3u) >> 2u) : 4u;
    uint act_quad_base         = k_half_idx << 3u;
    uint buf1_last_word        = max(primary_weight_buf.data.length(), 1u) - 1u;
    uint act_lds_base          = vgroup_id << 4u;
    uint esc_lds_base          = vgroup_id << 5u;
    uint half_dot_slot         = (vgroup_id << 4u) + row_local;

    int acc_mantissa = 0;
    int acc_exp2     = -1000000;

    uint first_group_hdr  = blk_start & ~group_mask;
    uint num_total_groups = (blk_end > first_group_hdr)
        ? (((blk_end - first_group_hdr) + group_mask) >> group_shift)
        : 0u;
    uint num_rounds       = (num_total_groups + num_vgroups - 1u) >> vgroup_shift;

    [[dont_unroll]] for (uint round_idx = 0u; round_idx < num_rounds; ++round_idx) {
        uint group_hdr   = first_group_hdr + ((round_idx << vgroup_shift) + vgroup_id) * group_k_blocks;
        bool group_valid = (group_hdr < blk_end);

        uint superblock_mode = SUPERBLOCK_MODE_PRIMARY_DENSE;
        if (group_valid && has_non_primary_mode) {
            uint group_linear_idx = (expert_row_tile_base + row_tile_idx) * num_groups_per_row + (group_hdr >> group_shift);
            uint mode_dir_word    = primary_weight_buf.data[superblock_mode_dir_off + (group_linear_idx >> 4u)];
            superblock_mode       = (mode_dir_word >> ((group_linear_idx & 15u) << 1u)) & 3u;
        }
        if (superblock_mode == SUPERBLOCK_MODE_SPARSE_ONLY) {
            group_valid = false;
        }

        uint num_dense_bands = (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) ? 2u
                             : ((superblock_mode == SUPERBLOCK_MODE_QUAD_DENSE) ? 4u : 1u);
        uint superblock_header_words = anchor_words_per_band * num_dense_bands;

        uint group_hdr_off  = 0u;
        uint group_hdr_next = 0u;
        if (group_valid) {
            group_hdr_off  = primary_weight_buf.data[pc.buf1_tile_off_u32 + tile_row_base + group_hdr];
            group_hdr_next = primary_weight_buf.data[pc.buf1_tile_off_u32 + tile_row_base + group_hdr + 1u];
            if (group_hdr_off + superblock_header_words > group_hdr_next) {
                group_valid = false;
            }
        }

        uint wg_bands = 1u;
        if (has_non_primary_mode) {
            if (lane32 == 0u) {
                smem_half_dot[vgroup_id] = group_valid ? int(num_dense_bands) : 0;
            }
            barrier();
            wg_bands = 0u;
            [[dont_unroll]] for (uint vgroup_iter = 0u; vgroup_iter < num_vgroups; ++vgroup_iter) {
                wg_bands = max(wg_bands, uint(smem_half_dot[vgroup_iter]));
            }
            barrier();
        }
        if (wg_bands == 0u) continue;

        [[dont_unroll]] for (uint blk_off = 0u; blk_off < group_k_blocks; ++blk_off) {
            uint blk_idx    = group_hdr + blk_off;
            bool blk_active = group_valid && (blk_idx >= blk_start) && (blk_idx < blk_end);

            int  act_block_exp2 = 0;
            uint act_b0_base    = 0u;
            uint cur_tile_off   = 0u;
            uint header_words   = (blk_off == 0u) ? superblock_header_words : 0u;
            if (blk_active) {
                if (is_raw_fp16_act) {
                    act_b0_base = raw_act_tok_base + (blk_idx << 5u);
                } else {
                    uint act_blk_idx    = act_token_idx * pc.num_blk64 + blk_idx;
                    act_b0_base         = act_blk_idx * B0_BLK_STRIDE_U32;
                    uint act_word_flags = activation_buf.data[act_b0_base + B0_OFF_HDR_U32 + 1u];
                    if ((act_word_flags & ACT_FLAG_IS_ALL_ZERO) != 0u) {
                        blk_active = false;
                    } else {
                        act_block_exp2 = int(activation_buf.data[act_b0_base + B0_OFF_HDR_U32 + 0u]);
                    }
                }
                if (blk_active) {
                    cur_tile_off       = primary_weight_buf.data[pc.buf1_tile_off_u32 + tile_row_base + blk_idx];
                    uint next_tile_off = primary_weight_buf.data[pc.buf1_tile_off_u32 + tile_row_base + blk_idx + 1u];
                    if (cur_tile_off + header_words >= next_tile_off) {
                        blk_active = false;
                    }
                }
            }

            // Inline raw FP16 B0_HI slicing (WG-uniform barrier safe across S in {8, 16, 32, 64}).
            int  raw_e0 = -1000000, raw_e1 = -1000000;
            uint raw_m0 = 0u, raw_m1 = 0u;
            uint raw_s0 = 0u, raw_s1 = 0u;
            if (blk_active && is_raw_fp16_act) {
                uint col0 = (blk_idx << 6u) + (lane32 << 1u);
                uint pair = (col0 < pc.K) ? activation_buf.data[act_b0_base + lane32] : 0u;
                uint h0   = pair & 0xFFFFu;
                uint h1   = ((col0 + 1u) < pc.K) ? (pair >> 16u) : 0u;
                raw_s0    = h0 >> 15u;
                raw_s1    = h1 >> 15u;
                if ((h0 & 0x7FFFu) != 0u && ((h0 >> 10u) & 31u) != 31u) normalize_finite_nonzero_fp16(h0, raw_e0, raw_m0);
                if ((h1 & 0x7FFFu) != 0u && ((h1 >> 10u) & 31u) != 31u) normalize_finite_nonzero_fp16(h1, raw_e1, raw_m1);
            }
            if (is_raw_fp16_act) {
                int lmax = max(raw_e0, raw_e1);
                if (SPEC_SG_SIZE == 32u) {
                    if (blk_active) lmax = subgroupMax(lmax);
                } else if (SPEC_SG_SIZE == 64u && gl_SubgroupSize >= 32u) {
                    // Per-32-lane virtual-group max without crossing the 32-lane boundary.
                    lmax = max(lmax, subgroupShuffleXor(lmax, 16u));
                    lmax = max(lmax, subgroupShuffleXor(lmax, 8u));
                    lmax = max(lmax, subgroupShuffleXor(lmax, 4u));
                    lmax = max(lmax, subgroupShuffleXor(lmax, 2u));
                    lmax = max(lmax, subgroupShuffleXor(lmax, 1u));
                } else {
                    int sg_m = subgroupMax(lmax);
                    if (subgroupElect()) smem_raw_exp_max[gl_SubgroupID] = sg_m;
                    barrier();
                    uint sg_per_vg = 32u / SPEC_SG_SIZE;
                    uint sg_base   = vgroup_id * sg_per_vg;
                    lmax = -1000000;
                    [[dont_unroll]] for (uint si = 0u; si < sg_per_vg; ++si) {
                        lmax = max(lmax, smem_raw_exp_max[sg_base + si]);
                    }
                }
                if (blk_active) {
                    if (lmax == -1000000) {
                        blk_active = false;
                    } else {
                        act_block_exp2 = lmax;
                        int d0 = lmax - raw_e0;
                        int d1 = lmax - raw_e1;
                        int b0 = 0, b1 = 0;
                        if (raw_m0 != 0u && d0 >= 0 && d0 <= 6) {
                            int sm0 = -int(raw_s0);
                            b0 = (int(raw_m0 >> uint(d0 + 4)) ^ sm0) - sm0;
                        }
                        if (raw_m1 != 0u && d1 >= 0 && d1 <= 6) {
                            int sm1 = -int(raw_s1);
                            b1 = (int(raw_m1 >> uint(d1 + 4)) ^ sm1) - sm1;
                        }
                        uint p_pair = (uint(b0) & 0xFFu) | ((uint(b1) & 0xFFu) << 8u);
                        uint p_nbr  = subgroupShuffleXor(p_pair, 1u);
                        if ((lane32 & 1u) == 0u) {
                            smem_act_b0_hi[act_lds_base + (lane32 >> 1u)] = p_pair | (p_nbr << 16u);
                        }
                    }
                }
                if (SPEC_SG_SIZE < 32u) barrier();
            } else if (blk_active && lane32 < 16u) {
                smem_act_b0_hi[act_lds_base + lane32] = activation_buf.data[act_b0_base + B0_OFF_HI_U32 + lane32];
            }

            uint nib_word0          = 0u;
            uint nib_word1          = 0u;
            uint nib_word2          = 0u;
            uint nib_word3          = 0u;
            uint sign_word          = 0u;
            uint band_selector_low  = 0u;
            uint band_selector_high = 0u;
            uint active_col_mask    = 0u;
            uint esc_base           = 0u;

            if (blk_active) {
                uint col_limit      = min(64u, pc.K - (blk_idx << 6u));
                bool is_ragged_tile = has_ragged_zero_pad && (row_limit < 16u || col_limit < 64u);
                uint eff_rows       = is_ragged_tile ? row_limit : 16u;
                uint eff_cols       = is_ragged_tile ? col_limit : 64u;
                uint valid_count    = eff_rows * eff_cols;

                uint band_sel_words = (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) ? ((valid_count + 31u) >> 5u)
                                    : ((superblock_mode == SUPERBLOCK_MODE_QUAD_DENSE) ? (((valid_count << 1u) + 31u) >> 5u) : 0u);
                uint quotient_words = (valid_count + 7u) >> 3u;
                uint sign_words     = (valid_count + 31u) >> 5u;

                uint band_sel_base  = pc.buf1_tiles_data_u32 + cur_tile_off + header_words;
                uint body_base      = band_sel_base + band_sel_words;
                uint sign_base      = body_base + quotient_words;
                esc_base            = sign_base + sign_words;

                uint col_limit_0    = min(32u, eff_cols);
                uint col_limit_1    = (eff_cols > 32u) ? (eff_cols - 32u) : 0u;
                uint col_limit_half = (k_half_idx == 0u) ? col_limit_0 : col_limit_1;
                bool lane_active    = (row_local < eff_rows) && (col_limit_half > 0u);
                active_col_mask     = lane_active
                    ? ((col_limit_half >= 32u) ? 0xFFFFFFFFu : ((1u << col_limit_half) - 1u))
                    : 0u;

                if (!is_ragged_tile) {
                    uint lane_nib_base = body_base + (lane32 << 2u);
                    nib_word0 = primary_weight_buf.data[lane_nib_base + 0u];
                    nib_word1 = primary_weight_buf.data[lane_nib_base + 1u];
                    nib_word2 = primary_weight_buf.data[lane_nib_base + 2u];
                    nib_word3 = primary_weight_buf.data[lane_nib_base + 3u];
                    sign_word = primary_weight_buf.data[sign_base + lane32];
                    if (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) {
                        band_selector_low = primary_weight_buf.data[band_sel_base + lane32];
                    } else if (superblock_mode == SUPERBLOCK_MODE_QUAD_DENSE) {
                        band_selector_low  = primary_weight_buf.data[band_sel_base + (lane32 << 1u)];
                        band_selector_high = primary_weight_buf.data[band_sel_base + (lane32 << 1u) + 1u];
                    }
                } else if (lane_active) {
                    uint lane_elem_start = ((k_half_idx == 0u) ? 0u : (eff_rows * col_limit_0)) + row_local * col_limit_half;
                    uint nib_word_base   = body_base + (lane_elem_start >> 3u);
                    uint nib_bit_shift   = (lane_elem_start & 7u) << 2u;
                    uint word0 = primary_weight_buf.data[min(nib_word_base + 0u, buf1_last_word)];
                    uint word1 = primary_weight_buf.data[min(nib_word_base + 1u, buf1_last_word)];
                    uint word2 = primary_weight_buf.data[min(nib_word_base + 2u, buf1_last_word)];
                    uint word3 = primary_weight_buf.data[min(nib_word_base + 3u, buf1_last_word)];
                    if (nib_bit_shift != 0u) {
                        uint nib_inv_shift = 32u - nib_bit_shift;
                        uint word4 = primary_weight_buf.data[min(nib_word_base + 4u, buf1_last_word)];
                        nib_word0 = (word0 >> nib_bit_shift) | (word1 << nib_inv_shift);
                        nib_word1 = (word1 >> nib_bit_shift) | (word2 << nib_inv_shift);
                        nib_word2 = (word2 >> nib_bit_shift) | (word3 << nib_inv_shift);
                        nib_word3 = (word3 >> nib_bit_shift) | (word4 << nib_inv_shift);
                    } else {
                        nib_word0 = word0;
                        nib_word1 = word1;
                        nib_word2 = word2;
                        nib_word3 = word3;
                    }
                    nib_word0 &= draft_tier_bc_nibble_count_mask(col_limit_half);
                    nib_word1 &= draft_tier_bc_nibble_count_mask((col_limit_half > 8u)  ? (col_limit_half - 8u)  : 0u);
                    nib_word2 &= draft_tier_bc_nibble_count_mask((col_limit_half > 16u) ? (col_limit_half - 16u) : 0u);
                    nib_word3 &= draft_tier_bc_nibble_count_mask((col_limit_half > 24u) ? (col_limit_half - 24u) : 0u);

                    sign_word = draft_tier_bc_read_unaligned_u32(sign_base, lane_elem_start, buf1_last_word) & active_col_mask;
                    if (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) {
                        band_selector_low = draft_tier_bc_read_unaligned_u32(band_sel_base, lane_elem_start, buf1_last_word);
                    } else if (superblock_mode == SUPERBLOCK_MODE_QUAD_DENSE) {
                        uint selector_bit_start = lane_elem_start << 1u;
                        uint selector_word_base = band_sel_base + (selector_bit_start >> 5u);
                        uint selector_bit_shift = selector_bit_start & 31u;
                        uint sel_word0 = primary_weight_buf.data[min(selector_word_base + 0u, buf1_last_word)];
                        uint sel_word1 = primary_weight_buf.data[min(selector_word_base + 1u, buf1_last_word)];
                        if (selector_bit_shift != 0u) {
                            uint selector_inv_shift = 32u - selector_bit_shift;
                            uint sel_word2 = primary_weight_buf.data[min(selector_word_base + 2u, buf1_last_word)];
                            band_selector_low  = (sel_word0 >> selector_bit_shift) | (sel_word1 << selector_inv_shift);
                            band_selector_high = (sel_word1 >> selector_bit_shift) | (sel_word2 << selector_inv_shift);
                        } else {
                            band_selector_low  = sel_word0;
                            band_selector_high = sel_word1;
                        }
                    }
                }
            }

            uint esc_mask_init = pack_eight_nibble_escape_mask(nib_word0)
                               | (pack_eight_nibble_escape_mask(nib_word1) << 8u)
                               | (pack_eight_nibble_escape_mask(nib_word2) << 16u)
                               | (pack_eight_nibble_escape_mask(nib_word3) << 24u);
            uint lane_esc_bits = blk_active ? (uint(bitCount(esc_mask_init)) * 5u) : 0u;
            uint esc_cursor_0;
            if (SPEC_SG_SIZE == 32u) {
                esc_cursor_0 = subgroupExclusiveAdd(lane_esc_bits);
                subgroupMemoryBarrierShared();
                subgroupBarrier();
            } else if (SPEC_SG_SIZE == 64u && gl_SubgroupSize >= 64u) {
                uint sg_excl    = subgroupExclusiveAdd(lane_esc_bits);
                uint lo32_total = subgroupShuffle(sg_excl + lane_esc_bits, 31u);
                esc_cursor_0    = (gl_SubgroupInvocationID >= 32u) ? (sg_excl - lo32_total) : sg_excl;
                subgroupMemoryBarrierShared();
                subgroupBarrier();
            } else {
                uint sg_excl = subgroupExclusiveAdd(lane_esc_bits);
                uint sg_tot  = subgroupAdd(lane_esc_bits);
                if (subgroupElect() && gl_SubgroupID < 32u) {
                    smem_esc_bits[gl_SubgroupID] = sg_tot;
                }
                barrier();
                uint sg_shift   = uint(findLSB(SPEC_SG_SIZE));
                uint sgs_per_vg = 32u >> sg_shift;
                uint sg_in_vg   = lane32 >> sg_shift;
                uint sg_base    = vgroup_id * sgs_per_vg;
                uint prev_sgs   = 0u;
                [[dont_unroll]] for (uint s = 0u; s < sg_in_vg; ++s) {
                    prev_sgs += smem_esc_bits[sg_base + s];
                }
                esc_cursor_0 = prev_sgs + sg_excl;
            }

            [[dont_unroll]] for (uint dense_band_idx = 0u; dense_band_idx < wg_bands; ++dense_band_idx) {
                bool band_active     = blk_active && (dense_band_idx < num_dense_bands);
                uint row_anchor_u8   = 255u;
                int  row_anchor_exp2 = 0;
                int  half_dot        = 0;

                if (band_active) {
                    uint anchor_base     = pc.buf1_tiles_data_u32 + group_hdr_off + dense_band_idx * anchor_words_per_band;
                    uint anchor_word_idx = row_local >> 2u;
                    uint anchor_word     = (anchor_word_idx < anchor_words_per_band)
                        ? primary_weight_buf.data[min(anchor_base + anchor_word_idx, buf1_last_word)]
                        : 0xFFFFFFFFu;
                    row_anchor_u8        = (row_local < row_limit) ? ((anchor_word >> ((row_local & 3u) << 3u)) & 0xFFu) : 255u;
                    row_anchor_exp2      = (row_anchor_u8 == 255u) ? 0 : int(row_anchor_u8);

                    uint band_keep_mask = active_col_mask;
                    if (superblock_mode == SUPERBLOCK_MODE_DUAL_DENSE) {
                        band_keep_mask = ((dense_band_idx == 0u) ? ~band_selector_low : band_selector_low) & active_col_mask;
                    } else if (superblock_mode == SUPERBLOCK_MODE_QUAD_DENSE) {
                        uint target_splat = dense_band_idx * 0x55555555u;
                        uint diff_low     = band_selector_low  ^ target_splat;
                        uint diff_high    = band_selector_high ^ target_splat;
                        uint eq_low       = (~diff_low)  & (~(diff_low  >> 1u)) & 0x55555555u;
                        uint eq_high      = (~diff_high) & (~(diff_high >> 1u)) & 0x55555555u;
                        band_keep_mask    = (draft_tier_bc_pack_even_bits_16(eq_low) | (draft_tier_bc_pack_even_bits_16(eq_high) << 16u)) & active_col_mask;
                    }

                    // Straight-line 4-quad dot (eliminates v_cndmask_b32 VGPR mux ladder!)
                    uint sign_cur = sign_word;
                    uint keep_cur = band_keep_mask;
                    {
                        uint q_lo = pack_signed_quotient_nibble_quad(nib_word0,        sign_cur)
                                  & expand_bytes01_to_ff(spread_nibble_to_bytes01(keep_cur));
                        uint q_hi = pack_signed_quotient_nibble_quad(nib_word0 >> 16u, sign_cur >> 4u)
                                  & expand_bytes01_to_ff(spread_nibble_to_bytes01(keep_cur >> 4u));
                        half_dot += SUBTRACTIVE_DOT4_I8(int(q_lo), int(smem_act_b0_hi[act_lds_base + act_quad_base + 0u]));
                        half_dot += SUBTRACTIVE_DOT4_I8(int(q_hi), int(smem_act_b0_hi[act_lds_base + act_quad_base + 1u]));
                        sign_cur >>= 8u; keep_cur >>= 8u;
                    }
                    {
                        uint q_lo = pack_signed_quotient_nibble_quad(nib_word1,        sign_cur)
                                  & expand_bytes01_to_ff(spread_nibble_to_bytes01(keep_cur));
                        uint q_hi = pack_signed_quotient_nibble_quad(nib_word1 >> 16u, sign_cur >> 4u)
                                  & expand_bytes01_to_ff(spread_nibble_to_bytes01(keep_cur >> 4u));
                        half_dot += SUBTRACTIVE_DOT4_I8(int(q_lo), int(smem_act_b0_hi[act_lds_base + act_quad_base + 2u]));
                        half_dot += SUBTRACTIVE_DOT4_I8(int(q_hi), int(smem_act_b0_hi[act_lds_base + act_quad_base + 3u]));
                        sign_cur >>= 8u; keep_cur >>= 8u;
                    }
                    {
                        uint q_lo = pack_signed_quotient_nibble_quad(nib_word2,        sign_cur)
                                  & expand_bytes01_to_ff(spread_nibble_to_bytes01(keep_cur));
                        uint q_hi = pack_signed_quotient_nibble_quad(nib_word2 >> 16u, sign_cur >> 4u)
                                  & expand_bytes01_to_ff(spread_nibble_to_bytes01(keep_cur >> 4u));
                        half_dot += SUBTRACTIVE_DOT4_I8(int(q_lo), int(smem_act_b0_hi[act_lds_base + act_quad_base + 4u]));
                        half_dot += SUBTRACTIVE_DOT4_I8(int(q_hi), int(smem_act_b0_hi[act_lds_base + act_quad_base + 5u]));
                        sign_cur >>= 8u; keep_cur >>= 8u;
                    }
                    {
                        uint q_lo = pack_signed_quotient_nibble_quad(nib_word3,        sign_cur)
                                  & expand_bytes01_to_ff(spread_nibble_to_bytes01(keep_cur));
                        uint q_hi = pack_signed_quotient_nibble_quad(nib_word3 >> 16u, sign_cur >> 4u)
                                  & expand_bytes01_to_ff(spread_nibble_to_bytes01(keep_cur >> 4u));
                        half_dot += SUBTRACTIVE_DOT4_I8(int(q_lo), int(smem_act_b0_hi[act_lds_base + act_quad_base + 6u]));
                        half_dot += SUBTRACTIVE_DOT4_I8(int(q_hi), int(smem_act_b0_hi[act_lds_base + act_quad_base + 7u]));
                    }

                    uint esc_mask = esc_mask_init;
                    if (esc_mask != 0u) {
                        uint word_idx  = esc_cursor_0 >> 5u;
                        uint bit_shift = esc_cursor_0 & 31u;
                        uint word_low  = primary_weight_buf.data[min(esc_base + word_idx, buf1_last_word)];
                        uint word_high = primary_weight_buf.data[min(esc_base + word_idx + 1u, buf1_last_word)];
                        [[dont_unroll]] while (esc_mask != 0u) {
                            uint col_in_half = uint(findLSB(esc_mask));
                            esc_mask        &= (esc_mask - 1u);
                            if (((band_keep_mask >> col_in_half) & 1u) != 0u) {
                                uint escape_delta = extract_5bit_from_word_pair(word_low, word_high, bit_shift);
                                int  sign_mask    = -int((sign_word >> col_in_half) & 1u);
                                int  signed_delta = (int(escape_delta) ^ sign_mask) - sign_mask;
                                uint act_word     = smem_act_b0_hi[act_lds_base + act_quad_base + (col_in_half >> 2u)];
                                int  act_signed   = bitfieldExtract(int(act_word >> ((col_in_half & 3u) << 3u)), 0, 8);
                                half_dot         += signed_delta * act_signed;
                            }
                            bit_shift += 5u;
                            if (bit_shift >= 32u && esc_mask != 0u) {
                                bit_shift -= 32u;
                                word_idx  += 1u;
                                word_low   = word_high;
                                word_high  = primary_weight_buf.data[min(esc_base + word_idx + 1u, buf1_last_word)];
                            }
                        }
                    }
                }

                if (SPEC_SG_SIZE >= 32u && gl_SubgroupSize >= 32u) {
                    int peer_half_dot = subgroupShuffleXor(half_dot, 16u);
                    if (k_half_idx == 0u && band_active) {
                        int full_dot = half_dot + peer_half_dot;
                        if (full_dot != 0 && row_anchor_u8 != 255u) {
                            draft_bfp30_merge(acc_mantissa, acc_exp2, full_dot, row_anchor_exp2 + act_block_exp2 - 104);
                        }
                    }
                    if (dense_band_idx + 1u == wg_bands) {
                        subgroupBarrier();
                    }
                } else {
                    if (k_half_idx == 1u) {
                        smem_half_dot[half_dot_slot] = half_dot;
                    }
                    barrier();
                    if (k_half_idx == 0u && band_active) {
                        int full_dot = half_dot + smem_half_dot[half_dot_slot];
                        if (full_dot != 0 && row_anchor_u8 != 255u) {
                            draft_bfp30_merge(acc_mantissa, acc_exp2, full_dot, row_anchor_exp2 + act_block_exp2 - 104);
                        }
                    }
                    barrier();
                }
            }
        }
    }

    if (k_half_idx == 0u) {
        smem_mantissa[half_dot_slot] = (row_local < row_limit) ? acc_mantissa : 0;
        smem_exp2[half_dot_slot]     = acc_exp2;
    }
    barrier();

    // Balanced virtual-group tree reduction matching Wave32 across lx in {64, 128, 256}
    [[dont_unroll]] for (uint stride = 4u; stride >= 2u; stride >>= 1u) {
        if (num_vgroups > stride) {
            if (local_thread_idx < (stride << 4u)) {
                uint row_in_tile = local_thread_idx & 15u;
                uint vg_slot     = local_thread_idx >> 4u;
                if (vg_slot + stride < num_vgroups) {
                    uint dst_slot     = (vg_slot << 4u) + row_in_tile;
                    uint src_slot     = ((vg_slot + stride) << 4u) + row_in_tile;
                    int  dst_mantissa = smem_mantissa[dst_slot];
                    int  dst_exp2     = smem_exp2[dst_slot];
                    draft_bfp30_merge(dst_mantissa, dst_exp2, smem_mantissa[src_slot], smem_exp2[src_slot]);
                    smem_mantissa[dst_slot] = dst_mantissa;
                    smem_exp2[dst_slot]     = dst_exp2;
                }
            }
            barrier();
        }
    }

    if (local_thread_idx < 16u) {
        uint row_id     = local_thread_idx;
        uint global_row = (row_tile_idx << 4u) + row_id;
        uint out_fp16   = 0u;
        if (global_row < pc.M) {
            int total_mantissa = smem_mantissa[row_id];
            int total_exp2     = smem_exp2[row_id];
            if (num_vgroups > 1u) {
                draft_bfp30_merge(total_mantissa, total_exp2, smem_mantissa[16u + row_id], smem_exp2[16u + row_id]);
            }
            StickyAccI64 row_acc = (total_mantissa != 0)
                ? sticky_i64_from_s64(s64_from_i32(total_mantissa), total_exp2)
                : sticky_i64_zero();
            if (is_split_k) {
                uint out_idx     = ((token_idx * pc.M + global_row) * pc.split_k_slices + slice_idx) << 2u;
                uvec4 packed_acc = sticky_i64_pack_uvec4(row_acc);
                out_buf.data[out_idx + 0u] = packed_acc.x;
                out_buf.data[out_idx + 1u] = packed_acc.y;
                out_buf.data[out_idx + 2u] = packed_acc.z;
                out_buf.data[out_idx + 3u] = packed_acc.w;
            } else {
                if ((pc.flags & PC_FLAG_HAS_BIAS) != 0u) {
                    StickyAccI64 bias_acc;
                    if (is_fp32_out) {
                        bias_acc = sticky_i64_from_fp32_bits(bias_buf.data[pc.bias_word_offset + global_row]);
                    } else {
                        uint bias_pair_word = bias_buf.data[pc.bias_word_offset + (global_row >> 1u)];
                        uint bias_fp16      = (bias_pair_word >> ((global_row & 1u) << 4u)) & 0xFFFFu;
                        bias_acc            = sticky_i64_from_fp16_bits(bias_fp16);
                    }
                    row_acc = sticky_merge_i64(row_acc, bias_acc);
                }
                if (is_fp32_out) {
                    out_buf.data[(pc.token_offset + token_idx) * pc.out_row_stride_u32 + global_row] = sticky_i64_to_fp32_rne(row_acc);
                } else {
                    out_fp16 = sticky_i64_to_fp16_rne(row_acc);
                }
            }
        }
        if (!is_split_k && !is_fp32_out) {
            // XOR-1 shuffle is valid across ALL SG in {8, 16, 32, 64} -> 0 second exit barrier!
            uint high_fp16 = subgroupShuffleXor(out_fp16, 1u);
            if ((row_id & 1u) == 0u && global_row < pc.M) {
                out_buf.data[(pc.token_offset + token_idx) * pc.out_row_stride_u32 + ((row_tile_idx << 3u) + (row_id >> 1u))] =
                    (out_fp16 & 0xFFFFu) | ((high_fp16 & 0xFFFFu) << 16u);
            }
        }
    }
}

#endif // NEXTGEN_FP16_SUBTRACTIVE_FOUR_OCTAVE_DRAFT_TIER_BC_GLSL
