// SPDX-License-Identifier: Apache-2.0
// Universal Tier B (OpSDot) & Tier C (Core-1.3 SWAR) N = 1 Draft GEMV Body for Format 7
//   (Int8Centered7BitSwarTile / Split-Draft INT8, Subgroup-Agnostic SG in {8, 16, 32, 64})
//   Used by: gemv_int8_split_draft_n1_{sdot,core13}.comp
//   Calls:   int8_split_draft_abi.glsl, sticky_i64_uvec2.glsl, draft_bfp30_merge.glsl,
//            int8_split_draft_common.glsl, int8_split_draft_tier_bc.glsl
//   Architecture (Core Rules 2, 4, 14, 16):
//     - Single shared body across Tier B (OpSDot) and Tier C (SWAR), 0 duplicated shader code.
//     - LDS-cached activation loading (16 rows share 1 cooperative 16-word load per blk64,
//       eliminating 16x redundant global activation reloads).
//     - 2x Cross-Tile Ping-Pong VMEM prefetch (`uvec4` k_half=0 + `uvec4` k_half=1) pinned above
//       current-tile `int8_dot4_tier_bc` (anti-nir_opt_sink).
//     - Subgroup-safe single-barrier exit via `subgroupShuffleXor(out_bits, 1u)` (`SG >= 8`).
//     - 0 OpTypeFloat, 0 OpUDiv, 0 Int64, 0 spills, Pre-Sched VGPRs <= 48, ISA < 24 KB.
#ifndef NEXTGEN_INT8_SPLIT_DRAFT_DRAFT_TIER_BC_GLSL
#define NEXTGEN_INT8_SPLIT_DRAFT_DRAFT_TIER_BC_GLSL

NEXTGEN_DECLARE_LOCAL_SIZE_1D();

layout(std430, binding = 0) readonly  buffer PrimaryWeightBuffer    { uint data[]; } primary_weight_buf;
layout(std430, binding = 1) readonly  buffer UnusedSecondaryBuffer  { uint data[]; } secondary_weight_buf;
layout(std430, binding = 2) readonly  buffer SlicedActivationBuffer { uint data[]; } activation_buf;
layout(std430, binding = 3) readonly  buffer BiasBuffer             { uint data[]; } bias_buf;
layout(std430, binding = 4) writeonly buffer OutputBuffer           { uint data[]; } out_buf;
layout(std430, binding = 5) readonly  buffer RowScaleBuffer         { uint data[]; } row_scale_buf;

// 3,072 B worst-case LDS at lx = 256 (1,536 B at lx = 128, 768 B at lx = 64):
//   smem_act[16 * 16]: per-k_worker cached 16-word B0_HI activation tile
//   smem_m / smem_e[16 * 16]: per-k_worker BFP30 partial sums across 16 rows
shared uint smem_act[16u * 16u];
shared int  smem_m[16u * 16u];
shared int  smem_e[16u * 16u];
#ifdef INT8_DRAFT_INLINE_RAW_BF16
shared int  smem_act_max_e[32u];

int int8_draft_bf16_norm_exp(uint h16, out uint m_out) {
    uint re = (h16 >> 7u) & 0xFFu;
    uint rm = h16 & 0x7Fu;
    if (re > 0u && re < 0xFFu) {
        m_out = 0x80u | rm;
        return int(re);
    }
    if (re == 0u && rm != 0u) {
        int msb = findMSB(rm);
        m_out = 0x80u | ((rm << uint(7 - msb)) & 0x7Fu);
        return msb - 6;
    }
    m_out = 0u;
    return -1000000;
}

uint int8_draft_bf16_quant_s8(uint h16, int e_val, uint m_val, int blk_max_e) {
    uint d = uint(max(blk_max_e - e_val, 0));
    uint q = (m_val != 0u && d <= 6u) ? (m_val >> (1u + d)) : 0u;
    int  v = ((h16 & 0x8000u) != 0u) ? -int(q) : int(q);
    return uint(v) & 0xFFu;
}
#endif

void int8_split_draft_n1_tier_bc_main() {
    uint row_tile_idx = gl_WorkGroupID.x;
    uint tok_idx      = gl_WorkGroupID.y;
    if (row_tile_idx >= pc.num_m_tiles || tok_idx >= pc.N) return;

    uint tid         = gl_LocalInvocationIndex;
    uint row_local   = tid & 15u;
    uint k_worker    = tid >> 4u;
    uint k_workers   = max(SPEC_LOCAL_SIZE_X >> 4u, 1u);
    uint row_global  = row_tile_idx * 16u + row_local;
    bool row_valid   = (row_global < pc.M);

    uint act_lds_base   = k_worker << 4u;
    uint tiles_row_base = pc.buf1_tiles_data_u32 + row_tile_idx * pc.num_blk64 * INT8_BUF1_TILE_STRIDE_U32;
#ifdef INT8_DRAFT_INLINE_RAW_BF16
    bool is_raw_bf16_act = (pc_act_layout_mode() == PC_ACT_LAYOUT_MODE_RAW_FP16);
    uint raw_tok_base    = (pc.token_offset + tok_idx) * (pc.K >> 1u);
#endif
    uint act_tok_base   = tok_idx * pc.num_blk64;
    uint num_iters      = (pc.num_blk64 + k_workers - 1u) >> uint(findLSB(k_workers));

    int acc_m = 0;
    int acc_e = 0;

    // Ping-pong prologue: issue first tile's k_half=0 weight uvec4 load
    uint blk_cur = k_worker;
    uint w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    if (blk_cur < pc.num_blk64 && row_valid) {
        uint cur_h0 = tiles_row_base + blk_cur * INT8_BUF1_TILE_STRIDE_U32 + (row_local << 2u);
        w0 = primary_weight_buf.data[cur_h0 + 0u];
        w1 = primary_weight_buf.data[cur_h0 + 1u];
        w2 = primary_weight_buf.data[cur_h0 + 2u];
        w3 = primary_weight_buf.data[cur_h0 + 3u];
    }

    [[dont_unroll]] for (uint iter = 0u; iter < num_iters; ++iter) {
        bool blk_valid = (blk_cur < pc.num_blk64);
        uint w4 = 0u, w5 = 0u, w6 = 0u, w7 = 0u;
        if (blk_valid && row_valid) {
            uint cur_h1 = tiles_row_base + blk_cur * INT8_BUF1_TILE_STRIDE_U32
                        + INT8_BUF1_HALF_STRIDE_U32 + (row_local << 2u);
            w4 = primary_weight_buf.data[cur_h1 + 0u];
            w5 = primary_weight_buf.data[cur_h1 + 1u];
            w6 = primary_weight_buf.data[cur_h1 + 2u];
            w7 = primary_weight_buf.data[cur_h1 + 3u];
        }

        uint blk_next = blk_cur + k_workers;
        uint nw0 = 0u, nw1 = 0u, nw2 = 0u, nw3 = 0u;
        if (blk_next < pc.num_blk64 && row_valid) {
            uint nxt_h0 = tiles_row_base + blk_next * INT8_BUF1_TILE_STRIDE_U32 + (row_local << 2u);
            nw0 = primary_weight_buf.data[nxt_h0 + 0u];
            nw1 = primary_weight_buf.data[nxt_h0 + 1u];
            nw2 = primary_weight_buf.data[nxt_h0 + 2u];
            nw3 = primary_weight_buf.data[nxt_h0 + 3u];
        }

        // Pin next-tile VMEM prefetch above current-tile dot loop (anti-nir_opt_sink)
        [[dont_flatten]] if (pc.N == 0u) {
            out_buf.data[tid] = nw0 ^ nw1 ^ nw2 ^ nw3;
        }

        bool act_nz   = false;
        int  act_exp2 = 0;
#ifdef INT8_DRAFT_INLINE_RAW_BF16
        if (is_raw_bf16_act) {
            uint h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
            uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
            int  e0 = -1000000, e1 = -1000000, e2 = -1000000, e3 = -1000000;
            if (blk_valid) {
                uint col0 = (blk_cur << 6u) + (row_local << 2u);
                if (col0 < pc.K) {
                    uint rw0 = activation_buf.data[raw_tok_base + (col0 >> 1u)];
                    h0 = rw0 & 0xFFFFu;
                    h1 = ((col0 + 1u) < pc.K) ? (rw0 >> 16u) : 0u;
                    e0 = int8_draft_bf16_norm_exp(h0, m0);
                    e1 = int8_draft_bf16_norm_exp(h1, m1);
                }
                if ((col0 + 2u) < pc.K) {
                    uint rw1 = activation_buf.data[raw_tok_base + ((col0 + 2u) >> 1u)];
                    h2 = rw1 & 0xFFFFu;
                    h3 = ((col0 + 3u) < pc.K) ? (rw1 >> 16u) : 0u;
                    e2 = int8_draft_bf16_norm_exp(h2, m2);
                    e3 = int8_draft_bf16_norm_exp(h3, m3);
                }
            }
            int e_loc = max(max(e0, e1), max(e2, e3));
            if (SPEC_SG_SIZE >= 16u) {
                int mx = e_loc;
                mx = max(mx, subgroupShuffleXor(mx, 1u));
                mx = max(mx, subgroupShuffleXor(mx, 2u));
                mx = max(mx, subgroupShuffleXor(mx, 4u));
                mx = max(mx, subgroupShuffleXor(mx, 8u));
                act_exp2 = mx;
            } else {
                int sg_m = subgroupMax(e_loc);
                if (gl_SubgroupInvocationID == 0u) smem_act_max_e[gl_SubgroupID] = sg_m;
                barrier();
                uint sg_pair = k_worker << 1u;
                act_exp2 = max(smem_act_max_e[sg_pair], smem_act_max_e[sg_pair + 1u]);
            }
            act_nz = blk_valid && (act_exp2 > -999999);
            if (act_nz) {
                uint b0 = int8_draft_bf16_quant_s8(h0, e0, m0, act_exp2);
                uint b1 = int8_draft_bf16_quant_s8(h1, e1, m1, act_exp2);
                uint b2 = int8_draft_bf16_quant_s8(h2, e2, m2, act_exp2);
                uint b3 = int8_draft_bf16_quant_s8(h3, e3, m3, act_exp2);
                smem_act[act_lds_base + row_local] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            }
        } else
#endif
        if (blk_valid) {
            uint b0_base = (act_tok_base + blk_cur) * B0_BLK_STRIDE_U32;
            uint wf      = activation_buf.data[b0_base + B0_OFF_HDR_U32 + 1u];
            act_nz       = ((wf & ACT_FLAG_IS_ALL_ZERO) == 0u);
            if (act_nz) {
                act_exp2 = int(activation_buf.data[b0_base + B0_OFF_HDR_U32 + 0u]);
                // Cooperative 16-lane load of B0_HI[0..15] into per-k_worker LDS (16x less global BW)
                smem_act[act_lds_base + row_local] = activation_buf.data[b0_base + B0_OFF_HI_U32 + row_local];
            }
        }
        if (SPEC_SG_SIZE >= 16u) {
            subgroupMemoryBarrierShared();
            subgroupBarrier();
        } else {
            barrier();
        }

        if (blk_valid && row_valid && act_nz) {
            int dot_i32 = 0;
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w0 & 0xFFFFu), smem_act[act_lds_base + 0u]);
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w0 >> 16u),    smem_act[act_lds_base + 1u]);
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w1 & 0xFFFFu), smem_act[act_lds_base + 2u]);
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w1 >> 16u),    smem_act[act_lds_base + 3u]);
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w2 & 0xFFFFu), smem_act[act_lds_base + 4u]);
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w2 >> 16u),    smem_act[act_lds_base + 5u]);
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w3 & 0xFFFFu), smem_act[act_lds_base + 6u]);
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w3 >> 16u),    smem_act[act_lds_base + 7u]);
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w4 & 0xFFFFu), smem_act[act_lds_base + 8u]);
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w4 >> 16u),    smem_act[act_lds_base + 9u]);
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w5 & 0xFFFFu), smem_act[act_lds_base + 10u]);
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w5 >> 16u),    smem_act[act_lds_base + 11u]);
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w6 & 0xFFFFu), smem_act[act_lds_base + 12u]);
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w6 >> 16u),    smem_act[act_lds_base + 13u]);
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w7 & 0xFFFFu), smem_act[act_lds_base + 14u]);
            dot_i32 += int8_dot4_tier_bc(unpack_int8_draft_quad_swar(w7 >> 16u),    smem_act[act_lds_base + 15u]);
            draft_bfp30_merge(acc_m, acc_e, dot_i32, act_exp2 - 131);
        }

        if (SPEC_SG_SIZE < 16u) {
            barrier();
        }
        blk_cur = blk_next;
        w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
    }

    smem_m[act_lds_base + row_local] = acc_m;
    smem_e[act_lds_base + row_local] = acc_e;
    barrier();

    if (tid < 16u) {
        uint target_row = row_tile_idx * 16u + tid;
        int  total_m    = smem_m[tid];
        int  total_e    = smem_e[tid];
        [[dont_unroll]] for (uint kw = 1u; kw < k_workers; ++kw) {
            draft_bfp30_merge(total_m, total_e, smem_m[(kw << 4u) + tid], smem_e[(kw << 4u) + tid]);
        }

        uint out_bits = 0u;
        if (target_row < pc.M) {
            StickyAccI64 row_acc = sticky_i64_from_s64(s64_from_i32(total_m), total_e);
            if ((pc.flags & PC_FLAG_HAS_ROW_SCALE) != 0u) {
                uint sw = row_scale_buf.data[pc.row_scale_word_offset + (target_row >> 1u)];
                row_acc = sticky_i64_mul_bf16_scale(row_acc, (sw >> ((target_row & 1u) << 4u)) & 0xFFFFu);
            }
            if ((pc.flags & PC_FLAG_HAS_BIAS) != 0u) {
                StickyAccI64 bias_acc = (pc_out_dtype() == DTYPE_FP32)
                    ? sticky_i64_from_fp32_bits(bias_buf.data[pc.bias_word_offset + target_row])
                    : sticky_i64_from_bf16_bits((bias_buf.data[pc.bias_word_offset + (target_row >> 1u)] >> ((target_row & 1u) << 4u)) & 0xFFFFu);
                row_acc = sticky_merge_i64(row_acc, bias_acc);
            }
            out_bits = (pc_out_dtype() == DTYPE_FP32)
                ? sticky_i64_to_fp32_rne(row_acc)
                : sticky_i64_to_bf16_rne(row_acc);
        }

        uint out_base = (pc.token_offset + tok_idx) * pc.out_row_stride_u32;
        if (pc_out_dtype() == DTYPE_FP32) {
            if (target_row < pc.M) {
                out_buf.data[out_base + target_row] = out_bits;
            }
        } else {
            // XOR-1 shuffle is valid across ALL SG in {8, 16, 32, 64} -> 0 second exit barrier!
            uint peer_bits = subgroupShuffleXor(out_bits, 1u);
            if ((tid & 1u) == 0u && target_row < pc.M) {
                out_buf.data[out_base + (target_row >> 1u)] =
                    (out_bits & 0xFFFFu) | ((peer_bits & 0xFFFFu) << 16u);
            }
        }
    }
}

#endif // NEXTGEN_INT8_SPLIT_DRAFT_DRAFT_TIER_BC_GLSL
