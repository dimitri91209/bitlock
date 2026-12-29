// SPDX-License-Identifier: Apache-2.0
// Shared Split-K-Only Tier-A CoopMat Verify GEMM Body for FP8 E4M3 Seven-Octave Format 14
//   Used by: gpu_vulkan/next_gen/fp8/tier_a_coopmat/gemm/gemm_fp8_seven_octave_verify_splitk_{n4,n8,n16}_coop.comp
//   Calls:   fp8_seven_octave_abi.glsl, fp8_seven_octave_coop_decode.glsl, sticky_i64_uvec2.glsl
//   Proofs:  proofs/BitLock/NextGenFp8SevenOctaveSpec.lean
//   Architecture (Core Rules 1, 2, 4, 13, 14, 16):
//     - Compile-time FP8_SPLITK_MAX_TOK in {4u, 8u, 16u} shrinks slot_acc VGPRs and eliminates
//       SIMT lane waste at N <= 4 / N <= 8 with zero wave/WG #ifdefs (Core Rule 16).
//     - Strictly Split-K Pass 1 only (writes 16 B uvec4 StickyAccI64 partials; host dispatches
//       gemm_fp8_seven_octave_verify_coop whenever desired_slices == 1).
//     - Zero-extra-barrier inline x_deep + row_deep_72 w_deep (LDS = 9,216 B at lx=128/S=32,
//       VGPRs <= 96, Pre-Sched <= 72, ISA <= 24 KB, 0 spills, 0 OpTypeFloat, 0 Int64, 0 LUTs).
#ifndef NEXTGEN_FP8_SEVEN_OCTAVE_VERIFY_SPLITK_COOP_BODY_GLSL
#define NEXTGEN_FP8_SEVEN_OCTAVE_VERIFY_SPLITK_COOP_BODY_GLSL

#extension GL_KHR_shader_subgroup_basic                : require
#extension GL_KHR_shader_subgroup_vote                 : require
#extension GL_KHR_shader_subgroup_ballot               : require
#extension GL_KHR_shader_subgroup_arithmetic           : require
#extension GL_KHR_shader_subgroup_shuffle              : require
#extension GL_KHR_memory_scope_semantics               : require
#extension GL_KHR_cooperative_matrix                   : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_control_flow_attributes              : require

#include "sticky_i64_uvec2.glsl"
#include "fp8_seven_octave_abi.glsl"

NEXTGEN_DECLARE_LOCAL_SIZE_1D();

// Layout E subset (bindings 0..4 used by Split-K Pass 1; bindings 5..6 unused in Split-K Pass 1).
layout(std430, binding = 0) readonly  buffer PrimaryWeightBuffer    { uint  data[]; } primary_weight_buf;
layout(std430, binding = 1) readonly  buffer SecondaryWeightBuffer  { uint  data[]; } secondary_weight_buf;
layout(std430, binding = 2) readonly  buffer SlicedActivationBuffer { uint  data[]; } activation_buf;
layout(std430, binding = 3) readonly  buffer RawActBuffer           { uint  data[]; } raw_act_buf;
layout(std430, binding = 4) writeonly buffer PartialsU4Buffer       { uvec4 data[]; } partials_u4_buf;

#include "fp8_seven_octave_coop_decode.glsl"

const uint SWEEP_COUNT     = (SPEC_SG_SIZE == 16u) ? 2u : 1u;
const uint MAX_SLOTS       = (SPEC_SG_SIZE == 64u) ? (FP8_SPLITK_MAX_TOK / 4u) : (FP8_SPLITK_MAX_TOK / 2u);
const uint TOK_MASK        = FP8_SPLITK_MAX_TOK - 1u;
const uint TOK_SHIFT       = (FP8_SPLITK_MAX_TOK == 4u) ? 2u : ((FP8_SPLITK_MAX_TOK == 8u) ? 3u : 4u);
const uint SWEEP_ELEM_STEP = 8u * FP8_SPLITK_MAX_TOK;

void main() {
    uint subgroup_idx            = subgroupBroadcastFirst(gl_SubgroupID);
    uint active_subgroups        = min(subgroupBroadcastFirst(gl_NumSubgroups), 8u);
    uint workgroup_row_tile_base = gl_WorkGroupID.x * active_subgroups;
    uint split_k_slice_idx       = gl_WorkGroupID.y;
    uint token_tile_idx          = gl_WorkGroupID.z;
    if (workgroup_row_tile_base >= pc.num_m_tiles) return;

    uint token_base = token_tile_idx * FP8_SPLITK_MAX_TOK;
    if (token_base >= pc.N) return;
    uint valid_token_count = min(FP8_SPLITK_MAX_TOK, pc.N - token_base);

    uint tid          = gl_LocalInvocationID.x;
    uint lane_idx     = gl_SubgroupInvocationID;
    uint row_tile_idx = workgroup_row_tile_base + subgroup_idx;
    bool sg_active    = (subgroup_idx < active_subgroups) && (row_tile_idx < pc.num_m_tiles);

    uint blk_start = split_k_slice_idx * pc.split_k_tiles_per_slice;
    uint blk_end   = min(blk_start + pc.split_k_tiles_per_slice, pc.num_blk64);

    uint wave_w_hi_base    = SH_W_BASE + subgroup_idx * SH_W_STRIDE;
    uint wave_w_lo_base    = wave_w_hi_base + 128u;
    uint wave_esc_base     = SH_ESC_BASE + subgroup_idx * 32u;
    uint wave_deep_base    = SH_DEEP_BASE + subgroup_idx * SH_DEEP_STRIDE;
    uint row_tile_base_idx = row_tile_idx * pc.num_blk64;

    [[dont_unroll]] for (uint sweep = 0u; sweep < SWEEP_COUNT; ++sweep) {
        uint sweep_elem_base = sweep * SWEEP_ELEM_STEP;
        StickyAccI64 slot_acc[MAX_SLOTS];
        [[unroll]] for (uint s = 0u; s < MAX_SLOTS; ++s) {
            slot_acc[s] = sticky_i64_zero();
        }

        [[dont_unroll]] for (uint blk = blk_start; blk < blk_end; ++blk) {
            [[dont_unroll]] for (uint idx = tid; idx < 256u; idx += SPEC_LOCAL_SIZE_X) {
                uint tok_loc = idx >> 4u;
                uint q16     = idx & 15u;
                uint kh      = q16 >> 3u;
                uint q8      = q16 & 7u;
                uint dst     = kh * 128u + tok_loc * 8u + q8;
                if (tok_loc < valid_token_count) {
                    uint act_b = pc.act_sliced_base_u32 + ((token_base + tok_loc) * pc.num_blk64 + blk) * FP8_ACT_BLK_STRIDE_U32;
                    shared_pool[SH_X_HI_BASE  + dst] = activation_buf.data[act_b + FP8_ACT_OFF_X_HI_U32  + q16];
                    shared_pool[SH_X_LO_BASE  + dst] = activation_buf.data[act_b + FP8_ACT_OFF_X_LO_U32  + q16];
                    shared_pool[SH_X_LO2_BASE + dst] = activation_buf.data[act_b + FP8_ACT_OFF_X_LO2_U32 + q16];
                } else {
                    shared_pool[SH_X_HI_BASE  + dst] = 0u;
                    shared_pool[SH_X_LO_BASE  + dst] = 0u;
                    shared_pool[SH_X_LO2_BASE + dst] = 0u;
                }
            }
            if (tid < 16u) {
                if (tid < valid_token_count) {
                    uint act_b = pc.act_sliced_base_u32 + ((token_base + tid) * pc.num_blk64 + blk) * FP8_ACT_BLK_STRIDE_U32;
                    shared_pool[SH_ACT_EXP_BASE + tid] = activation_buf.data[act_b + FP8_ACT_OFF_MAX_EXP_U32];
                    shared_pool[SH_ACT_DLO_BASE + tid] = activation_buf.data[act_b + FP8_ACT_OFF_DEEP_LO_U32];
                    shared_pool[SH_ACT_DHI_BASE + tid] = activation_buf.data[act_b + FP8_ACT_OFF_DEEP_HI_U32];
                    shared_pool[SH_ACT_FLG_BASE + tid] = activation_buf.data[act_b + FP8_ACT_OFF_FLAGS_U32];
                } else {
                    shared_pool[SH_ACT_EXP_BASE + tid] = 0u;
                    shared_pool[SH_ACT_DLO_BASE + tid] = 0u;
                    shared_pool[SH_ACT_DHI_BASE + tid] = 0u;
                    shared_pool[SH_ACT_FLG_BASE + tid] = FP8_ACT_FLAG_ALL_ZERO;
                }
            }
            barrier();

            if (sg_active) {
                uint any_x_lo   = 0u;
                uint any_x_lo2  = 0u;
                uint any_x_deep = 0u;
                uint any_x_nf   = 0u;
                uint all_x_zero = 1u;
                [[dont_unroll]] for (uint t = 0u; t < valid_token_count; ++t) {
                    uint flg = shared_pool[SH_ACT_FLG_BASE + t];
                    if ((flg & FP8_ACT_FLAG_ALL_ZERO) == 0u) all_x_zero = 0u;
                    if ((flg & FP8_ACT_FLAG_HAS_X_LO) != 0u) any_x_lo = 1u;
                    if ((flg & FP8_ACT_FLAG_HAS_X_LO2) != 0u) any_x_lo2 = 1u;
                    if ((flg & FP8_ACT_FLAG_HAS_DEEP) != 0u) any_x_deep = 1u;
                    if ((flg & FP8_ACT_FLAG_HAS_NONFIN) != 0u) any_x_nf = 1u;
                }

                uint tile_idx = row_tile_base_idx + blk;
                uint t1_base  = subgroupBroadcastFirst(pc.buf1_tiles_data_u32 + tile_idx * FP8_BUF1_TILE_STRIDE_U32);
                uint t2_off   = subgroupBroadcastFirst(secondary_weight_buf.data[pc.buf2_tile_off_u32 + tile_idx]);
                uint t2_base  = subgroupBroadcastFirst(pc.buf2_tiles_data_u32 + t2_off);
                uint anc0     = subgroupBroadcastFirst(primary_weight_buf.data[t1_base + 0u]);
                uint anc1     = subgroupBroadcastFirst(primary_weight_buf.data[t1_base + 1u]);

                fp8_coop_init_deep_state(lane_idx, wave_deep_base);
                fp8_coop_build_escape_prefix(lane_idx, t1_base, wave_esc_base);

                // Single-accumulator Horner 4-pass (+ optional 2-pass x_lo2) CoopMat per k_half.
                [[dont_unroll]] for (uint kh = 0u; kh < 2u; ++kh) {
                    fp8_coop_decode_khalf_weights(
                        lane_idx, kh, t1_base, t2_base, anc0, anc1,
                        wave_esc_base, wave_w_hi_base, wave_w_lo_base, wave_deep_base
                    );

                    // Fast zero-reread x_deep merge using w_hi/w_lo already in LDS.
                    if (any_x_deep != 0u) {
                        [[dont_unroll]] for (uint s = 0u; s < MAX_SLOTS; ++s) {
                            uint elem    = sweep_elem_base + lane_idx + s * SPEC_SG_SIZE;
                            uint r_loc   = elem >> TOK_SHIFT;
                            uint tok_loc = elem & TOK_MASK;
                            if (tok_loc < valid_token_count) {
                                uint x_dmask = (kh == 0u) ? shared_pool[SH_ACT_DLO_BASE + tok_loc] : shared_pool[SH_ACT_DHI_BASE + tok_loc];
                                if (x_dmask != 0u) {
                                    int  row_anc      = int(fp8_extract_row_anchor_exp(anc0, anc1, r_loc));
                                    uint raw_tok_base = pc.act_raw_bf16_base_u32 + (pc.token_offset + token_base + tok_loc) * pc.raw_act_token_stride_u32;
                                    [[dont_unroll]] while (x_dmask != 0u) {
                                        uint c32 = uint(findLSB(x_dmask));
                                        x_dmask &= (x_dmask - 1u);
                                        uint col_g = (blk << 6u) + (kh << 5u) + c32;
                                        if (col_g >= pc.K) break;
                                        int wh = bitfieldExtract(int(shared_pool[wave_w_hi_base + r_loc * 8u + (c32 >> 2u)]), int((c32 & 3u) << 3u), 8);
                                        int wl = bitfieldExtract(int(shared_pool[wave_w_lo_base + r_loc * 8u + (c32 >> 2u)]), int((c32 & 3u) << 3u), 8);
                                        if ((wh | wl) != 0) {
                                            uint raw_w  = raw_act_buf.data[raw_tok_base + (col_g >> 1u)];
                                            uint bf16_x = (raw_w >> ((col_g & 1u) << 4u)) & 0xFFFFu;
                                            int  w_sel  = (wh != 0) ? wh : wl;
                                            int  w_exp  = (wh != 0) ? (row_anc - 13) : (row_anc - 17);
                                            fp8_coop_merge_exact_sint8_bf16_product(slot_acc[s], w_sel, w_exp, bf16_x);
                                        }
                                    }
                                }
                            }
                        }
                        subgroupBarrier();
                    }

                    if (all_x_zero == 0u) {
                        uint x_hi_kh  = SH_X_HI_BASE  + kh * 128u;
                        uint x_lo_kh  = SH_X_LO_BASE  + kh * 128u;
                        uint x_lo2_kh = SH_X_LO2_BASE + kh * 128u;
                        coopmat<int, gl_ScopeSubgroup, SPEC_CM_M, SPEC_CM_N, gl_MatrixUseAccumulator> c_lo2[CM_M_SUBS * CM_N_SUBS];
                        [[unroll]] for (uint ms = 0u; ms < CM_M_SUBS; ++ms) {
                            uint r_off = ms * SPEC_CM_M;
                            [[unroll]] for (uint ns = 0u; ns < CM_N_SUBS; ++ns) {
                                uint n_off = ns * SPEC_CM_N;
                                uint sub_i = ms * CM_N_SUBS + ns;
                                c_lo2[sub_i] = coopmat<int, gl_ScopeSubgroup, SPEC_CM_M, SPEC_CM_N, gl_MatrixUseAccumulator>(0);
                                if (any_x_lo2 != 0u) {
                                    [[unroll]] for (uint ks = 0u; ks < CM_K_STEPS; ++ks) {
                                        coopmat<int8_t, gl_ScopeSubgroup, SPEC_CM_M, SPEC_CM_K, gl_MatrixUseA> a_hi;
                                        coopmat<int8_t, gl_ScopeSubgroup, SPEC_CM_K, SPEC_CM_N, gl_MatrixUseB> b_lo2;
                                        coopMatLoad(a_hi, shared_pool, wave_w_hi_base + r_off * 8u + ks * 4u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                                        coopMatLoad(b_lo2, shared_pool, x_lo2_kh + n_off * 8u + ks * 4u, 8u, gl_CooperativeMatrixLayoutColumnMajor);
                                        c_lo2[sub_i] = coopMatMulAdd(a_hi, b_lo2, c_lo2[sub_i]);
                                    }
                                    c_lo2[sub_i] = c_lo2[sub_i] * int(16);
                                    [[unroll]] for (uint ks = 0u; ks < CM_K_STEPS; ++ks) {
                                        coopmat<int8_t, gl_ScopeSubgroup, SPEC_CM_M, SPEC_CM_K, gl_MatrixUseA> a_lo;
                                        coopmat<int8_t, gl_ScopeSubgroup, SPEC_CM_K, SPEC_CM_N, gl_MatrixUseB> b_lo2;
                                        coopMatLoad(a_lo, shared_pool, wave_w_lo_base + r_off * 8u + ks * 4u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                                        coopMatLoad(b_lo2, shared_pool, x_lo2_kh + n_off * 8u + ks * 4u, 8u, gl_CooperativeMatrixLayoutColumnMajor);
                                        c_lo2[sub_i] = coopMatMulAdd(a_lo, b_lo2, c_lo2[sub_i]);
                                    }
                                }
                            }
                        }

                        [[unroll]] for (uint ms = 0u; ms < CM_M_SUBS; ++ms) {
                            uint r_off = ms * SPEC_CM_M;
                            [[unroll]] for (uint ns = 0u; ns < CM_N_SUBS; ++ns) {
                                uint n_off = ns * SPEC_CM_N;
                                coopmat<int, gl_ScopeSubgroup, SPEC_CM_M, SPEC_CM_N, gl_MatrixUseAccumulator> c_acc =
                                    coopmat<int, gl_ScopeSubgroup, SPEC_CM_M, SPEC_CM_N, gl_MatrixUseAccumulator>(0);
                                [[unroll]] for (uint ks = 0u; ks < CM_K_STEPS; ++ks) {
                                    coopmat<int8_t, gl_ScopeSubgroup, SPEC_CM_M, SPEC_CM_K, gl_MatrixUseA> a_hi;
                                    coopmat<int8_t, gl_ScopeSubgroup, SPEC_CM_K, SPEC_CM_N, gl_MatrixUseB> b_hi;
                                    coopMatLoad(a_hi, shared_pool, wave_w_hi_base + r_off * 8u + ks * 4u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                                    coopMatLoad(b_hi, shared_pool, x_hi_kh + n_off * 8u + ks * 4u, 8u, gl_CooperativeMatrixLayoutColumnMajor);
                                    c_acc = coopMatMulAdd(a_hi, b_hi, c_acc);
                                }
                                c_acc = c_acc * int(16);
                                [[unroll]] for (uint ks = 0u; ks < CM_K_STEPS; ++ks) {
                                    coopmat<int8_t, gl_ScopeSubgroup, SPEC_CM_M, SPEC_CM_K, gl_MatrixUseA> a_lo;
                                    coopmat<int8_t, gl_ScopeSubgroup, SPEC_CM_K, SPEC_CM_N, gl_MatrixUseB> b_hi;
                                    coopMatLoad(a_lo, shared_pool, wave_w_lo_base + r_off * 8u + ks * 4u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                                    coopMatLoad(b_hi, shared_pool, x_hi_kh + n_off * 8u + ks * 4u, 8u, gl_CooperativeMatrixLayoutColumnMajor);
                                    c_acc = coopMatMulAdd(a_lo, b_hi, c_acc);
                                }
                                c_acc = c_acc * int(8);
                                if (any_x_lo != 0u) {
                                    [[unroll]] for (uint ks = 0u; ks < CM_K_STEPS; ++ks) {
                                        coopmat<int8_t, gl_ScopeSubgroup, SPEC_CM_M, SPEC_CM_K, gl_MatrixUseA> a_hi;
                                        coopmat<int8_t, gl_ScopeSubgroup, SPEC_CM_K, SPEC_CM_N, gl_MatrixUseB> b_lo;
                                        coopMatLoad(a_hi, shared_pool, wave_w_hi_base + r_off * 8u + ks * 4u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                                        coopMatLoad(b_lo, shared_pool, x_lo_kh + n_off * 8u + ks * 4u, 8u, gl_CooperativeMatrixLayoutColumnMajor);
                                        c_acc = coopMatMulAdd(a_hi, b_lo, c_acc);
                                    }
                                }
                                c_acc = c_acc * int(16);
                                if (any_x_lo != 0u) {
                                    [[unroll]] for (uint ks = 0u; ks < CM_K_STEPS; ++ks) {
                                        coopmat<int8_t, gl_ScopeSubgroup, SPEC_CM_M, SPEC_CM_K, gl_MatrixUseA> a_lo;
                                        coopmat<int8_t, gl_ScopeSubgroup, SPEC_CM_K, SPEC_CM_N, gl_MatrixUseB> b_lo;
                                        coopMatLoad(a_lo, shared_pool, wave_w_lo_base + r_off * 8u + ks * 4u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                                        coopMatLoad(b_lo, shared_pool, x_lo_kh + n_off * 8u + ks * 4u, 8u, gl_CooperativeMatrixLayoutColumnMajor);
                                        c_acc = coopMatMulAdd(a_lo, b_lo, c_acc);
                                    }
                                }
                                subgroupBarrier();
                                coopMatStore(c_acc, shared_pool, wave_w_hi_base + r_off * 16u + n_off, 16u, gl_CooperativeMatrixLayoutRowMajor);
                            }
                        }
                        subgroupBarrier();

                        uint merge_passes = (any_x_lo2 != 0u) ? 2u : 1u;
                        [[dont_unroll]] for (uint mp = 0u; mp < merge_passes; ++mp) {
                            if (mp == 1u) {
                                [[unroll]] for (uint ms = 0u; ms < CM_M_SUBS; ++ms) {
                                    uint r_off = ms * SPEC_CM_M;
                                    [[unroll]] for (uint ns = 0u; ns < CM_N_SUBS; ++ns) {
                                        uint n_off = ns * SPEC_CM_N;
                                        coopMatStore(c_lo2[ms * CM_N_SUBS + ns], shared_pool, wave_w_hi_base + r_off * 16u + n_off, 16u, gl_CooperativeMatrixLayoutRowMajor);
                                    }
                                }
                                subgroupBarrier();
                            }
                            int exp_bias = (mp == 0u) ? -157 : -164;
                            [[dont_unroll]] for (uint s = 0u; s < MAX_SLOTS; ++s) {
                                uint elem    = sweep_elem_base + lane_idx + s * SPEC_SG_SIZE;
                                uint r_loc   = elem >> TOK_SHIFT;
                                uint tok_loc = elem & TOK_MASK;
                                if (tok_loc < valid_token_count) {
                                    int s_val = int(shared_pool[wave_w_hi_base + (r_loc << 4u) + tok_loc]);
                                    if (s_val != 0) {
                                        int row_anc = int(fp8_extract_row_anchor_exp(anc0, anc1, r_loc));
                                        int act_exp = int(shared_pool[SH_ACT_EXP_BASE + tok_loc]);
                                        slot_acc[s] = sticky_merge_i64(
                                            slot_acc[s],
                                            sticky_i64_from_s64(s64_from_i32(s_val), row_anc + act_exp + exp_bias)
                                        );
                                    }
                                }
                            }
                            subgroupBarrier();
                        }
                    }
                }

                // Row-fast LDS deep-weight path + zero-overflow exact re-walk on deep_ovf != 0.
                subgroupBarrier();
                uint deep_cnt = shared_pool[wave_deep_base];
                uint deep_ovf = shared_pool[wave_deep_base + SH_DEEP_OVF_OFF];
                if (deep_cnt != 0u) {
                    [[dont_unroll]] for (uint s = 0u; s < MAX_SLOTS; ++s) {
                        uint elem    = sweep_elem_base + lane_idx + s * SPEC_SG_SIZE;
                        uint r_loc   = elem >> TOK_SHIFT;
                        uint tok_loc = elem & TOK_MASK;
                        if (tok_loc < valid_token_count) {
                            uint raw_tok_base = pc.act_raw_bf16_base_u32 + (pc.token_offset + token_base + tok_loc) * pc.raw_act_token_stride_u32;
                            uint row_anchor   = fp8_extract_row_anchor_exp(anc0, anc1, r_loc);
                            fp8_coop_merge_row_deep_weights(
                                slot_acc[s], r_loc, blk, raw_tok_base, t1_base, t2_base,
                                row_anchor, wave_esc_base, wave_deep_base, deep_cnt, deep_ovf
                            );
                        }
                    }
                }
                subgroupBarrier();

                // Force cold 640-bit Kulisch strictly on non-finite activation (deep_ovf handled exact above).
                if (any_x_nf != 0u) {
                    [[dont_unroll]] for (uint slot_idx_i = 0u; slot_idx_i < MAX_SLOTS; ++slot_idx_i) {
                        uint elem    = sweep_elem_base + lane_idx + slot_idx_i * SPEC_SG_SIZE;
                        uint tok_loc = elem & TOK_MASK;
                        if (tok_loc < valid_token_count) {
                            bool tok_has_nonfin = ((shared_pool[SH_ACT_FLG_BASE + tok_loc] & FP8_ACT_FLAG_HAS_NONFIN) != 0u);
                            if (tok_has_nonfin) {
                                slot_acc[slot_idx_i].flags |= STICKY64_FORCE_COLD_FLAGS;
                            }
                        }
                    }
                }
            }
            barrier();
        }

        if (sg_active) {
            uint slice_base = split_k_slice_idx * pc.split_k_output_stride_u32;
            [[unroll]] for (uint s = 0u; s < MAX_SLOTS; ++s) {
                uint elem    = sweep_elem_base + lane_idx + s * SPEC_SG_SIZE;
                uint r_loc   = elem >> TOK_SHIFT;
                uint tok_loc = elem & TOK_MASK;
                uint row_g   = (row_tile_idx << 4u) + r_loc;
                if (tok_loc < valid_token_count && row_g < pc.M) {
                    uint out_idx = slice_base + (token_base + tok_loc) * pc.M + row_g;
                    partials_u4_buf.data[out_idx] = uvec4(
                        slot_acc[s].mag.x,
                        slot_acc[s].mag.y,
                        uint(slot_acc[s].exp2),
                        slot_acc[s].flags
                    );
                }
            }
        }
        barrier();
    }
}

#endif // NEXTGEN_FP8_SEVEN_OCTAVE_VERIFY_SPLITK_COOP_BODY_GLSL
