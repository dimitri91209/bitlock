// SPDX-License-Identifier: Apache-2.0
// Single-Definition Universal Tier B (OpSDot) / Tier C (Core-1.3 SWAR) Direct-Route 3D MoE
// GEMM body for `FormatId::GptqInt4SplitThreeBitCore = 13`.
//   - Subgroup-agnostic across `SG in {8, 16, 32, 64}` and `SpecId 5` `local_size_x in {64, 128, 256}`.
//   - Supports BOTH `BF16` (`14`-oct `A0..A3`) and `FP16` (`8`-oct `A0..A3`, Lean-proved in
//     `gptq_fp16_verify_8oct_fold_exact_and_i32_no_overflow`) activations + exact `deep_raw16` fallback
//     + single final `RNE` cast to `BF16`, `FP16`, or `FP32`.
//   - Pure integer (`0 OpTypeFloat`, `0 Int64`, `0 u128`, `0` Div/Mod).
//
// Used by: moe_gemm_3d_gptq_int4_sdot.comp, moe_gemm_3d_gptq_int4_swar.comp
// Calls:   gptq_int4_split_core_abi.glsl, sticky_i64_uvec2.glsl, gptq_int4_tile_decode.glsl
#include "gptq_int4_split_core_abi.glsl"
#include "sticky_i64_uvec2.glsl"

NEXTGEN_DECLARE_LOCAL_SIZE_1D();

// Layout B (MatrixComputeLayout, 6 SSBOs)
layout(std430, binding = 0) readonly  buffer PrimaryWeightBuffer    { uint data[]; } primary_weight_buf;
layout(std430, binding = 1) readonly  buffer SecondaryWeightBuffer  { uint data[]; } secondary_weight_buf;
layout(std430, binding = 2) readonly  buffer SlicedActivationBuffer { uint data[]; } activation_buf;
layout(std430, binding = 3)           buffer KulischColdBuf         { uint data[]; } kulisch_buf;
layout(std430, binding = 4) writeonly buffer OutputBuffer           { uint data[]; } out_buf;
layout(std430, binding = 5) readonly  buffer AuxiliaryRouteBuffer   { uint data[]; } aux_index_buf;

#include "gptq_int4_tile_decode.glsl"

// 2,240 B LDS exact (<< 16,384 B)
shared uint  shared_escape_counts[32];
shared uvec4 shared_lane_partials[128];
shared uint  shared_output_bits16[16];

void main() {
    uint row_tile_idx = gl_WorkGroupID.x;
    uint assign_idx   = gl_WorkGroupID.z;
    if (row_tile_idx >= gpc.num_m_tiles || assign_idx >= gpc.num_tokens) return;

    uint route_base = gpc.aux_word_offset + (assign_idx << 1u);
    uint act_token  = aux_index_buf.data[route_base + 0u];
    uint expert_id  = aux_index_buf.data[route_base + 1u];

    uint local_tid    = gl_LocalInvocationID.x;
    uint slot_idx     = ((gpc.flags & GPTQ_PC_FLAG_KULISCH_SLOT_1) != 0u) ? 1u : 0u;
    if (row_tile_idx == 0u && assign_idx == 0u && local_tid == 0u) {
        kulisch_buf.data[(slot_idx ^ 1u) * 64u] = 0u;
    }
    uint num_rg       = min(SPEC_LOCAL_SIZE_X >> 5u, 4u);
    uint num_rg_shift = uint(findLSB(max(num_rg, 1u)));
    uint rg           = local_tid >> 5u;
    uint lane32       = local_tid & 31u;
    uint row_local    = lane32 & 15u;
    uint half_idx     = lane32 >> 4u;
    uint global_row   = (row_tile_idx << 4u) + row_local;

    uint group_blk_shift = uint(findLSB(max(gpc.group_size >> 6u, 1u)));
    bool uniform_qz      = (gpc.flags & GPTQ_PC_FLAG_UNIFORM_QZEROS) != 0u;
    bool qz_plus1        = (gpc.flags & GPTQ_PC_FLAG_QZEROS_PLUS_ONE) != 0u;
    bool is_fp16_act     = (gptq_act_dtype() == DTYPE_FP16);

    uint expert_core_base  = gpc.core3_tiles_word_off  + expert_id * gpc.tiles_per_expert * GPTQ_CORE3_TILE_WORDS_U32;
    uint expert_scale_base = gpc.scales_fp16_word_off  + expert_id * gpc.scales_per_expert_u32;
    uint expert_qz_base    = gpc.qzeros_word_off       + expert_id * gpc.qzeros_per_expert_u32;
    uint expert_dir_base   = gpc.tile_esc_dir_word_off + expert_id * gpc.esc_dir_per_expert_u32;

    uint core_row_base  = expert_core_base  + row_tile_idx * gpc.num_blk64 * GPTQ_CORE3_TILE_WORDS_U32;
    uint scale_row_base = expert_scale_base + row_tile_idx * gpc.num_groups * GPTQ_SCALE_GROUP_TILE_WORDS_U32;
    uint qz_row_base    = expert_qz_base    + row_tile_idx * gpc.num_groups * GPTQ_QZERO_GROUP_TILE_WORDS_U32;
    uint dir_row_base   = expert_dir_base   + row_tile_idx * gpc.num_blk64;

    StickyAccI64 lane_acc = sticky_i64_zero();

    uint num_iters = (gpc.num_blk64 + num_rg - 1u) >> num_rg_shift;
    [[dont_unroll]] for (uint iter_idx = 0u; iter_idx < num_iters; ++iter_idx) {
        uint blk_idx    = iter_idx * num_rg + rg;
        bool active_blk = (blk_idx < gpc.num_blk64) && (rg < num_rg);
        uint w0 = 0u, w1 = 0u, w2 = 0u;
        uint lane_esc = 0u;

        if (active_blk) {
            uint tile_base = core_row_base + blk_idx * GPTQ_CORE3_TILE_WORDS_U32;
            w0 = primary_weight_buf.data[tile_base +  0u + lane32];
            w1 = primary_weight_buf.data[tile_base + 32u + lane32];
            w2 = primary_weight_buf.data[tile_base + 64u + lane32];
            lane_esc = count_lane32_escapes(w0, w1, w2);
        }

        uint esc_prefix = 0u;
        if (SPEC_SG_SIZE == 32u) {
            esc_prefix = subgroupExclusiveAdd(lane_esc);
        } else if (SPEC_SG_SIZE == 64u && gl_SubgroupSize >= 64u) {
            uint sg_excl    = subgroupExclusiveAdd(lane_esc);
            uint lo32_total = subgroupShuffle(sg_excl + lane_esc, 31u);
            esc_prefix      = (gl_SubgroupInvocationID >= 32u) ? (sg_excl - lo32_total) : sg_excl;
        } else {
            uint sg_excl = subgroupExclusiveAdd(lane_esc);
            uint sg_tot  = subgroupAdd(lane_esc);
            if (subgroupElect() && gl_SubgroupID < 32u) {
                shared_escape_counts[gl_SubgroupID] = sg_tot;
            }
            barrier();
            uint sg_shift   = uint(findLSB(SPEC_SG_SIZE));
            uint sgs_per_rg = 32u >> sg_shift;
            uint sg_in_rg   = lane32 >> sg_shift;
            uint sg_base    = rg * sgs_per_rg;
            uint prev_sgs   = 0u;
            [[dont_unroll]] for (uint sg_i = 0u; sg_i < sg_in_rg; ++sg_i) {
                prev_sgs += shared_escape_counts[sg_base + sg_i];
            }
            esc_prefix = prev_sgs + sg_excl;
        }

        if (active_blk && global_row < gpc.num_rows) {
            uint act_base  = (act_token * gpc.num_blk64 + blk_idx) * GPTQ_VERIFY_ACT_BLK_STRIDE_U32;
            uint act_flags = activation_buf.data[act_base + GPTQ_VERIFY_ACT_OFF_FLAGS];
            if ((act_flags & GPTQ_ACT_FLAG_ALL_ZERO) == 0u) {
                uint grp_idx    = blk_idx >> group_blk_shift;
                uint scale_word = primary_weight_buf.data[scale_row_base + grp_idx * GPTQ_SCALE_GROUP_TILE_WORDS_U32 + (row_local >> 1u)];
                uint scale_fp16 = (scale_word >> ((row_local & 1u) << 4u)) & 0xFFFFu;
                int scale_m11, scale_exp2;
                decode_fp16_exact(scale_fp16, scale_m11, scale_exp2);

                if (scale_m11 != 0 || (act_flags & GPTQ_ACT_FLAG_HAS_DEEP) != 0u) {
                    int zero_point = int(gpc.uniform_zero_point);
                    if (!uniform_qz) {
                        uint qz_word = primary_weight_buf.data[qz_row_base + grp_idx * GPTQ_QZERO_GROUP_TILE_WORDS_U32 + (row_local >> 3u)];
                        zero_point = int((qz_word >> ((row_local & 7u) << 2u)) & 0xFu) + (qz_plus1 ? 1 : 0);
                    }
                    uint bit_cursor = esc_prefix * 3u;
                    uint esc_base   = gpc.esc_stream_word_off + secondary_weight_buf.data[dir_row_base + blk_idx];
                    uvec4 esc_words = preload_lane_esc_words(esc_base, bit_cursor, lane_esc);
                    uint rel_bit    = bit_cursor & 31u;
                    uint zp_packed  = uint(zero_point) * 0x01010101u;

                    uint a0_base  = act_base + GPTQ_VERIFY_ACT_OFF_A0_S8 + (half_idx << 3u);
                    uint a1_base  = act_base + GPTQ_VERIFY_ACT_OFF_A1_S8 + (half_idx << 3u);
                    uint a2_base  = act_base + GPTQ_VERIFY_ACT_OFF_A2_S8 + (half_idx << 3u);
                    uint a3_base  = act_base + GPTQ_VERIFY_ACT_OFF_A3_S8 + (half_idx << 3u);
                    bool has_a23  = (act_flags & GPTQ_ACT_FLAG_HAS_A23) != 0u;
                    bool has_deep = (act_flags & GPTQ_ACT_FLAG_HAS_DEEP) != 0u;

                    int dot_a0 = 0, dot_a1 = 0, dot_a2 = 0, dot_a3 = 0;
                    uint w_exact[8];
                    [[dont_unroll]] for (uint quad_idx = 0u; quad_idx < 8u; ++quad_idx) {
                        uint src_w   = (quad_idx < 4u) ? w0 : w1;
                        uint shift_s = quad_idx & 3u;
                        uint q3_quad = ((src_w >> (shift_s << 1u)) & 0x03030303u) | (((w2 >> quad_idx) & 0x01010101u) << 2u);
                        uint w_quad  = decode_quad_exact_s8_preloaded(q3_quad, zp_packed, zero_point, esc_words, rel_bit);
                        w_exact[quad_idx] = w_quad;
                        dot_a0 += GPTQ_MOE_DOT4_I8(w_quad, activation_buf.data[a0_base + quad_idx]);
                        dot_a1 += GPTQ_MOE_DOT4_I8(w_quad, activation_buf.data[a1_base + quad_idx]);
                        if (has_a23) {
                            dot_a2 += GPTQ_MOE_DOT4_I8(w_quad, activation_buf.data[a2_base + quad_idx]);
                            dot_a3 += GPTQ_MOE_DOT4_I8(w_quad, activation_buf.data[a3_base + quad_idx]);
                        }
                    }

                    int act_exp  = int(activation_buf.data[act_base + GPTQ_VERIFY_ACT_OFF_EXP]);
                    int dot_01   = (dot_a0 << 7) + dot_a1;
                    int dot_all  = has_a23 ? ((dot_01 << (is_fp16_act ? 4u : 7u)) + (dot_a2 << 7) + dot_a3) : dot_01;
                    int exp_bias = is_fp16_act ? (has_a23 ? -32 : -28) : (has_a23 ? -147 : -140);
                    if (dot_all != 0) {
                        uvec2 prod64 = s64_mul_i32_i32(dot_all, scale_m11);
                        lane_acc = sticky_merge_i64(lane_acc, sticky_i64_from_s64(prod64, (act_exp + exp_bias) + scale_exp2));
                    }

                    if (has_deep) {
                        uint deep_mask = activation_buf.data[act_base + ((half_idx == 0u) ? GPTQ_VERIFY_ACT_OFF_DEEP_LO : GPTQ_VERIFY_ACT_OFF_DEEP_HI)];
                        [[dont_unroll]] while (deep_mask != 0u) {
                            uint local_col = uint(findLSB(deep_mask));
                            deep_mask &= (deep_mask - 1u);
                            uint col_in_blk = (half_idx << 5u) + local_col;
                            int w_s8 = bitfieldExtract(int(w_exact[local_col >> 2u]), int((local_col & 3u) << 3u), 8);
                            uint raw_word = activation_buf.data[act_base + GPTQ_VERIFY_ACT_OFF_DEEP_BF16 + (col_in_blk >> 1u)];
                            uint raw16 = (raw_word >> ((col_in_blk & 1u) << 4u)) & 0xFFFFu;
                            gptq_merge_deep_or_nonfinite_i64(w_s8, scale_m11, scale_exp2, raw16, is_fp16_act, lane_acc);
                        }
                    }
                }
            }
        }
        if (SPEC_SG_SIZE < 32u) {
            barrier();
        }
    }

    if (local_tid < 128u) {
        shared_lane_partials[local_tid] = uvec4(lane_acc.mag.x, lane_acc.mag.y, uint(lane_acc.exp2), lane_acc.flags);
    }
    barrier();

    uint out_dt = gptq_out_dtype();
    if (local_tid < 16u) {
        uint row_local_out = local_tid;
        uint out_row = (row_tile_idx << 4u) + row_local_out;
        StickyAccI64 row_acc = sticky_i64_zero();
        if (out_row < gpc.num_rows) {
            uint total_parts = num_rg << 1u;
            [[dont_unroll]] for (uint pi = 0u; pi < total_parts; ++pi) {
                uvec4 p = shared_lane_partials[(pi << 4u) + row_local_out];
                row_acc = sticky_merge_i64(row_acc, StickyAccI64(p.xy, int(p.z), p.w));
            }
            if (out_dt == DTYPE_FP32) {
                uint out_tok_base = (gpc.token_offset + assign_idx) * gpc.out_row_stride_u32;
                out_buf.data[out_tok_base + out_row] = sticky_i64_to_fp32_rne(row_acc);
            } else {
                shared_output_bits16[row_local_out] = (out_dt == DTYPE_FP16)
                    ? sticky_i64_to_fp16_rne(row_acc)
                    : sticky_i64_to_bf16_rne(row_acc);
            }
            uint k_log2_ceil = (gpc.num_cols <= 1u) ? 0u : uint(findMSB(gpc.num_cols - 1u) + 1);
            uint out_dt_id   = (out_dt == DTYPE_FP32) ? 2u : ((out_dt == DTYPE_FP16) ? 1u : 0u);
            if (sticky64_interval_needs_cold(row_acc, k_log2_ceil, out_dt_id)) {
                uint wl_idx = atomicAdd(kulisch_buf.data[slot_idx * 64u], 1u);
                uint wl_off = 128u + (wl_idx << 2u);
                kulisch_buf.data[wl_off + 0u] = out_row;
                kulisch_buf.data[wl_off + 1u] = assign_idx;
                kulisch_buf.data[wl_off + 2u] = 1023u;
                kulisch_buf.data[wl_off + 3u] = (row_acc.flags >> STICKY64_ERR_EXP_SHIFT) & STICKY64_EXP_MASK;
            }
        } else {
            shared_output_bits16[row_local_out] = 0u;
        }
    }
    barrier();

    if (out_dt != DTYPE_FP32 && local_tid < 8u) {
        uint out_row_pair = (row_tile_idx << 4u) + (local_tid << 1u);
        if (out_row_pair < gpc.num_rows) {
            uint out_tok_base = (gpc.token_offset + assign_idx) * gpc.out_row_stride_u32;
            out_buf.data[out_tok_base + (out_row_pair >> 1u)] =
                shared_output_bits16[local_tid << 1u] | (shared_output_bits16[(local_tid << 1u) + 1u] << 16u);
        }
    }
}
