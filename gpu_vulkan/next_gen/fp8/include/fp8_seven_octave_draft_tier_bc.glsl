// SPDX-License-Identifier: Apache-2.0
// Universal Subgroup-Agnostic Tier B (OpSDot) / Tier C (Core-1.3 SWAR) N = 1 Draft GEMV Body
// for Format 14 (Fp8E4M3SevenOctaveSplitDraft) across S in {8, 16, 32, 64}.
// Used by: gemv_fp8_draft_seven_octave_{sdot,core13}.comp (Core Rules 2 & 16).
// Calls:   sticky_i64_uvec2.glsl, draft_bfp30_merge.glsl, fp8_seven_octave_abi.glsl.
//   Tier-1 Elevation:
//     - 100% thread utilization: all `num_k_workers` (`lx / 16`) process distinct `blk64` tiles
//       concurrently (8x parallelism vs 16/128 threads previously!).
//     - Zero workgroup `barrier()` inside the K-loop on `SG in {16, 32, 64}` (`subgroupShuffleXor`
//       16-lane max + 4-BF16/lane direct `s8x4` LDS pack + `subgroupBarrier()`); uniform 2-SG LDS
//       reduction on `SG == 8`.
//     - 2x Cross-Tile Ping-Pong VMEM prefetch (`uvec4` `nib_w` + `sign_w` + `anc0/anc1`) pinned
//       above `fp8_draft_dot4` (anti-nir_opt_sink).
//     - Single-barrier exit via `subgroupShuffleXor(enc, 1u)` (`SG in {8, 16, 32, 64}`).
//     - 0 OpTypeFloat, 0 OpUDiv, 0 Int64, 0 spills, Pre-Sched VGPRs <= 48, ISA < 24 KB.
#include "sticky_i64_uvec2.glsl"
#include "draft_bfp30_merge.glsl"
#include "fp8_seven_octave_abi.glsl"

NEXTGEN_DECLARE_LOCAL_SIZE_1D();

layout(std430, binding = 0) readonly  buffer PrimaryWeightBuffer { uint data[]; } primary_weight_buf;
layout(std430, binding = 1) readonly  buffer UnusedSecondaryBuf  { uint data[]; } secondary_weight_buf;
layout(std430, binding = 2) readonly  buffer RawBf16ActBuffer    { uint data[]; } raw_act_buf;
layout(std430, binding = 3) readonly  buffer BiasBuffer          { uint data[]; } bias_buf;
layout(std430, binding = 4) writeonly buffer OutputBuffer        { uint data[]; } out_buf;
layout(std430, binding = 5) readonly  buffer AuxControlBuffer    { uint data[]; } aux_buf;

// 3,200 B worst-case LDS at lx = 256 (1,664 B at lx = 128, 896 B at lx = 64):
//   smem_act_max_exp[32]: SG=8 2-subgroup max reduction (unused at SG >= 16)
//   smem_act_x_hi[16 * 16]: per-k_worker 16-word SINT8 activation slice
//   smem_red_m / smem_red_e[16 * 16]: per-k_worker BFP30 partial sums across 16 rows
shared int  smem_act_max_exp[32];
shared uint smem_act_x_hi[16u * 16u];
shared int  smem_red_m[16u * 16u];
shared int  smem_red_e[16u * 16u];

int fp8_draft_dot4(uint w_quad, uint x_quad) {
#if defined(FP8_DRAFT_USE_SDOT)
    return dotPacked4x8EXT(int(w_quad), int(x_quad));
#else
    return fp8_swar_sdot4_i8(w_quad, x_quad);
#endif
}

uint decode_fp8_draft_quad_s8x4_bc(uint nib_half16, uint sign_nibble4) {
    uint out_quad = 0u;
    [[unroll]] for (uint i = 0u; i < 4u; ++i) {
        uint nib = (nib_half16 >> (i << 2u)) & 0xFu;
        uint mag = (nib < 14u) ? ((76u + ((nib & 1u) << 5u)) >> (nib >> 1u)) : 0u;
        int  sm  = -int((sign_nibble4 >> i) & 1u);
        int  sv  = (int(mag) ^ sm) - sm;
        out_quad |= (uint(sv) & 0xFFu) << (i << 3u);
    }
    return out_quad;
}

int bf16_norm_exp_or_neginf(uint h16) {
    uint re = (h16 >> 7u) & 0xFFu;
    return (re != 0u && re != 0xFFu) ? int(re) : -1000000;
}

uint quant_bf16_to_draft_s8(uint h16, int e_val, int blk_max_e) {
    int d  = blk_max_e - e_val;
    int sm = -int((h16 >> 15u) & 1u);
    int xv = (e_val != -1000000 && d <= 6)
        ? ((int((0x80u | (h16 & 0x7Fu)) >> uint(d + 1)) ^ sm) - sm)
        : 0;
    return uint(xv) & 0xFFu;
}

void run_fp8_draft_seven_octave_tier_bc() {
    uint row_tile_idx = gl_WorkGroupID.x;
    uint row_base     = row_tile_idx << 4u;
    if (row_base >= pc.M || pc.num_blk64 == 0u) return;

    uint tid           = gl_LocalInvocationID.x;
    uint sg_id         = gl_SubgroupID;
    uint sg_lid        = gl_SubgroupInvocationID;
    uint row_local     = tid & 15u;
    uint k_worker      = tid >> 4u;
    uint num_k_workers = max(SPEC_LOCAL_SIZE_X >> 4u, 1u);
    bool row_valid     = ((row_base + row_local) < pc.M);

    uint act_lds_base  = k_worker << 4u;
    uint act_tok_base  = pc.act_raw_bf16_base_u32 + pc.token_offset * pc.raw_act_token_stride_u32;
    uint row_tile_base = pc.buf1_tiles_data_u32 + (row_tile_idx * pc.num_blk64) * FP8_BUF1_TILE_STRIDE_U32;
    uint num_iters     = (pc.num_blk64 + num_k_workers - 1u) >> uint(findLSB(num_k_workers));

    int acc_m = 0;
    int acc_e = -1000000;

    // Ping-pong prologue: prefetch k_half=0 weight words + anchors for first blk
    uint blk_cur = k_worker;
    uint cur_anc = 0u;
    uint cur_s0  = 0u;
    uvec4 cur_n0 = uvec4(0u);
    if (blk_cur < pc.num_blk64 && row_valid) {
        uint t_base = row_tile_base + blk_cur * FP8_BUF1_TILE_STRIDE_U32;
        uint anc_w  = primary_weight_buf.data[t_base + (row_local >> 3u)];
        cur_anc     = (anc_w >> ((row_local & 7u) << 2u)) & 0xFu;
        cur_s0      = primary_weight_buf.data[t_base + FP8_BUF1_OFF_SIGN_U32 + row_local];
        uint nb0    = t_base + FP8_BUF1_OFF_NIB4_U32 + (row_local << 2u);
        cur_n0      = uvec4(
            primary_weight_buf.data[nb0 + 0u],
            primary_weight_buf.data[nb0 + 1u],
            primary_weight_buf.data[nb0 + 2u],
            primary_weight_buf.data[nb0 + 3u]
        );
    }

    [[dont_unroll]] for (uint iter = 0u; iter < num_iters; ++iter) {
        bool blk_valid = (blk_cur < pc.num_blk64);

        // Issue k_half=1 loads for cur tile + k_half=0 prefetch for next tile BEFORE activation slicing
        uint cur_s1  = 0u;
        uvec4 cur_n1 = uvec4(0u);
        if (blk_valid && row_valid) {
            uint t_base = row_tile_base + blk_cur * FP8_BUF1_TILE_STRIDE_U32;
            uint hr1    = 16u + row_local;
            cur_s1      = primary_weight_buf.data[t_base + FP8_BUF1_OFF_SIGN_U32 + hr1];
            uint nb1    = t_base + FP8_BUF1_OFF_NIB4_U32 + (hr1 << 2u);
            cur_n1      = uvec4(
                primary_weight_buf.data[nb1 + 0u],
                primary_weight_buf.data[nb1 + 1u],
                primary_weight_buf.data[nb1 + 2u],
                primary_weight_buf.data[nb1 + 3u]
            );
        }

        uint blk_next = blk_cur + num_k_workers;
        uint nxt_anc  = 0u;
        uint nxt_s0   = 0u;
        uvec4 nxt_n0  = uvec4(0u);
        if (blk_next < pc.num_blk64 && row_valid) {
            uint nt_base = row_tile_base + blk_next * FP8_BUF1_TILE_STRIDE_U32;
            uint nanc_w  = primary_weight_buf.data[nt_base + (row_local >> 3u)];
            nxt_anc      = (nanc_w >> ((row_local & 7u) << 2u)) & 0xFu;
            nxt_s0       = primary_weight_buf.data[nt_base + FP8_BUF1_OFF_SIGN_U32 + row_local];
            uint nnb0    = nt_base + FP8_BUF1_OFF_NIB4_U32 + (row_local << 2u);
            nxt_n0       = uvec4(
                primary_weight_buf.data[nnb0 + 0u],
                primary_weight_buf.data[nnb0 + 1u],
                primary_weight_buf.data[nnb0 + 2u],
                primary_weight_buf.data[nnb0 + 3u]
            );
        }

        // Pin next-tile VMEM prefetch above current-tile compute (anti-nir_opt_sink)
        [[dont_flatten]] if (pc.N == 0u) {
            out_buf.data[tid] = nxt_anc ^ nxt_s0 ^ nxt_n0.x ^ nxt_n0.y ^ nxt_n0.z ^ nxt_n0.w;
        }

        // Inline 16-lane cooperative BF16 slicing per k_worker (each lane loads 4 BF16 -> 1 packed s8x4!)
        uint h0 = 0u, h1 = 0u, h2 = 0u, h3 = 0u;
        int  e0 = -1000000, e1 = -1000000, e2 = -1000000, e3 = -1000000;
        if (blk_valid) {
            uint col0 = (blk_cur << 6u) + (row_local << 2u);
            if (col0 < pc.K) {
                uint rw0 = raw_act_buf.data[act_tok_base + (col0 >> 1u)];
                h0 = rw0 & 0xFFFFu;
                h1 = ((col0 + 1u) < pc.K) ? (rw0 >> 16u) : 0u;
                e0 = bf16_norm_exp_or_neginf(h0);
                e1 = bf16_norm_exp_or_neginf(h1);
            }
            if ((col0 + 2u) < pc.K) {
                uint rw1 = raw_act_buf.data[act_tok_base + ((col0 + 2u) >> 1u)];
                h2 = rw1 & 0xFFFFu;
                h3 = ((col0 + 3u) < pc.K) ? (rw1 >> 16u) : 0u;
                e2 = bf16_norm_exp_or_neginf(h2);
                e3 = bf16_norm_exp_or_neginf(h3);
            }
        }
        int e_loc = max(max(e0, e1), max(e2, e3));
        int blk_max_e;
        if (SPEC_SG_SIZE >= 16u) {
            int m = e_loc;
            m = max(m, subgroupShuffleXor(m, 1u));
            m = max(m, subgroupShuffleXor(m, 2u));
            m = max(m, subgroupShuffleXor(m, 4u));
            m = max(m, subgroupShuffleXor(m, 8u));
            blk_max_e = m;
        } else {
            int sg_m = subgroupMax(e_loc);
            if (sg_lid == 0u) smem_act_max_exp[sg_id] = sg_m;
            barrier();
            uint sg_pair = k_worker << 1u;
            blk_max_e = max(smem_act_max_exp[sg_pair], smem_act_max_exp[sg_pair + 1u]);
        }

        if (blk_valid && blk_max_e != -1000000) {
            uint b0 = quant_bf16_to_draft_s8(h0, e0, blk_max_e);
            uint b1 = quant_bf16_to_draft_s8(h1, e1, blk_max_e);
            uint b2 = quant_bf16_to_draft_s8(h2, e2, blk_max_e);
            uint b3 = quant_bf16_to_draft_s8(h3, e3, blk_max_e);
            smem_act_x_hi[act_lds_base + row_local] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        if (SPEC_SG_SIZE >= 16u) {
            subgroupMemoryBarrierShared();
            subgroupBarrier();
        } else {
            barrier();
        }

        if (blk_valid && row_valid && blk_max_e != -1000000) {
            int tile_dot = 0;
            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n0.x & 0xFFFFu, (cur_s0 >> 0u)  & 0xFu), smem_act_x_hi[act_lds_base + 0u]);
            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n0.x >> 16u,    (cur_s0 >> 4u)  & 0xFu), smem_act_x_hi[act_lds_base + 1u]);
            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n0.y & 0xFFFFu, (cur_s0 >> 8u)  & 0xFu), smem_act_x_hi[act_lds_base + 2u]);
            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n0.y >> 16u,    (cur_s0 >> 12u) & 0xFu), smem_act_x_hi[act_lds_base + 3u]);
            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n0.z & 0xFFFFu, (cur_s0 >> 16u) & 0xFu), smem_act_x_hi[act_lds_base + 4u]);
            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n0.z >> 16u,    (cur_s0 >> 20u) & 0xFu), smem_act_x_hi[act_lds_base + 5u]);
            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n0.w & 0xFFFFu, (cur_s0 >> 24u) & 0xFu), smem_act_x_hi[act_lds_base + 6u]);
            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n0.w >> 16u,    (cur_s0 >> 28u) & 0xFu), smem_act_x_hi[act_lds_base + 7u]);

            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n1.x & 0xFFFFu, (cur_s1 >> 0u)  & 0xFu), smem_act_x_hi[act_lds_base + 8u]);
            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n1.x >> 16u,    (cur_s1 >> 4u)  & 0xFu), smem_act_x_hi[act_lds_base + 9u]);
            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n1.y & 0xFFFFu, (cur_s1 >> 8u)  & 0xFu), smem_act_x_hi[act_lds_base + 10u]);
            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n1.y >> 16u,    (cur_s1 >> 12u) & 0xFu), smem_act_x_hi[act_lds_base + 11u]);
            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n1.z & 0xFFFFu, (cur_s1 >> 16u) & 0xFu), smem_act_x_hi[act_lds_base + 12u]);
            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n1.z >> 16u,    (cur_s1 >> 20u) & 0xFu), smem_act_x_hi[act_lds_base + 13u]);
            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n1.w & 0xFFFFu, (cur_s1 >> 24u) & 0xFu), smem_act_x_hi[act_lds_base + 14u]);
            tile_dot += fp8_draft_dot4(decode_fp8_draft_quad_s8x4_bc(cur_n1.w >> 16u,    (cur_s1 >> 28u) & 0xFu), smem_act_x_hi[act_lds_base + 15u]);

            if (tile_dot != 0) {
                draft_bfp30_merge(acc_m, acc_e, tile_dot, int(cur_anc) + blk_max_e - 146);
            }
        }

        if (SPEC_SG_SIZE < 16u) {
            barrier();
        }
        blk_cur = blk_next;
        cur_anc = nxt_anc;
        cur_s0  = nxt_s0;
        cur_n0  = nxt_n0;
    }

    smem_red_m[act_lds_base + row_local] = acc_m;
    smem_red_e[act_lds_base + row_local] = acc_e;
    barrier();

    if (tid < 16u) {
        uint row_g = row_base + tid;
        uint enc   = 0u;
        if (row_g < pc.M) {
            StickyAccI64 total = sticky_i64_zero();
            [[dont_unroll]] for (uint kw = 0u; kw < num_k_workers; ++kw) {
                int mw = smem_red_m[(kw << 4u) + tid];
                if (mw != 0) {
                    int ew = smem_red_e[(kw << 4u) + tid];
                    total = sticky_merge_i64(total, sticky_i64_from_s64(s64_from_i32(mw), ew));
                }
            }
            total = fp8_apply_bf16_weight_scale_sticky_i64(total, pc.weight_scale_bf16_u32 & 0xFFFFu);
            if ((pc.flags & PC_FLAG_HAS_BIAS) != 0u) {
                uint bw   = bias_buf.data[pc.bias_word_offset + (row_g >> 1u)];
                uint bu16 = (bw >> ((row_g & 1u) << 4u)) & 0xFFFFu;
                total = sticky_merge_i64(total, sticky_i64_from_bf16_bits(bu16));
            }
            enc = (pc_out_dtype() == DTYPE_FP32)
                ? sticky_i64_to_fp32_rne(total)
                : sticky_i64_to_bf16_rne(total);
        }

        uint out_tok_base = pc.token_offset * pc.out_row_stride_u32;
        if (pc_out_dtype() == DTYPE_FP32) {
            if (row_g < pc.M) {
                out_buf.data[out_tok_base + row_g] = enc;
            }
        } else {
            // XOR-1 shuffle is valid across ALL SG in {8, 16, 32, 64} -> 0 second exit barrier!
            uint partner = subgroupShuffleXor(enc, 1u);
            if ((tid & 1u) == 0u && row_g < pc.M) {
                out_buf.data[out_tok_base + (row_g >> 1u)] =
                    (enc & 0xFFFFu) | ((partner & 0xFFFFu) << 16u);
            }
        }
    }
}
