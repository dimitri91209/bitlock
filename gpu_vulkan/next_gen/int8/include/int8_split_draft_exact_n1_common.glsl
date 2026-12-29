// SPDX-License-Identifier: Apache-2.0
// Shared Pure-Integer Exact N = 1 GEMV & 3D MoE Accumulation for Format 7
//   (Int8Centered7BitSwarTile / Split-Draft INT8, Tier B OpSDot, Universal SG in {8, 16, 32, 64})
//   Used by: gpu_vulkan/next_gen/int8/tier_b_sdot/gemv/gemv_int8_split_exact_n1_sdot.comp,
//            gpu_vulkan/next_gen/int8/tier_b_sdot/moe/moe_int8_gemv_3d_exact_n1_sdot.comp
//   Calls:   int8_split_draft_abi.glsl, sticky_i64_uvec2.glsl, subtractive_radix128_common.glsl,
//            int8_split_draft_common.glsl
//   Proofs:  proofs/BitLock/NextGenInt8SplitDraftSpec.lean
//   Architecture (Core Rules 2, 4, 14, 16):
//     - Single shared LDS pool (`smem_act`, `smem_raw`, `smem_red`; <= 6,144 B at lx = 256,
//       3,072 B at lx = 128, 1,536 B at lx = 64) used by both the `SPEC_SG_SIZE == 32u`
//       fast path (2x ping-pong VMEM prefetch + Wave32 subgroup shuffles) and the universal
//       `SPEC_SG_SIZE != 32u` path (virtual 32-lane teams with workgroup-uniform `barrier()`
//       reductions across SG in {8, 16, 64}, 0 subgroup-width assumptions).
//     - Exact inline BF16 64-col block preslicing into 7-octave A0 (high/low) + A1 (high/low)
//       SINT8 words in LDS, plus exact StickyAccI64 fallback for >14-octave deep tails or non-finite.
//     - 0 OpTypeFloat, 0 OpUDiv, 0 Int64, 0 u128, 0 spills, ISA < 24 KB.
#ifndef NEXTGEN_INT8_SPLIT_DRAFT_EXACT_N1_COMMON_GLSL
#define NEXTGEN_INT8_SPLIT_DRAFT_EXACT_N1_COMMON_GLSL

// 6,144 B worst-case LDS at lx = 256 (3,072 B at lx = 128, 1,536 B at lx = 64):
//   Per 32-lane team / subgroup (up to 8):
//     smem_act[team * 64 + 0..63]:  A0_hi[16], A0_lo[16], A1_hi[16], A1_lo[16]
//     smem_raw[team * 32 + 0..31]:  raw BF16 pairs (used on >14-octave deep tails & universal preslice)
//     smem_red[team * 16 + 0..15]:  StickyAccI64 (uvec4) reduction per row (also scratch during universal loop)
shared uint  smem_act[8u * 64u];
shared uint  smem_raw[8u * 32u];
shared uvec4 smem_red[8u * 16u];

// Exact inline preslice of 64 raw BF16 activations into A0_hi/A0_lo/A1_hi/A1_lo in smem_act
// for the Wave32 (`SPEC_SG_SIZE == 32u`) fast path.
int preslice_exact_bf16_block64_wave32(
    uint raw_tok_base,
    uint blk_idx,
    uint lane_idx,
    uint sg_act_base,
    uint sg_raw_base,
    out bool block_nonzero,
    out bool has_a1,
    out uint deep_pair_mask
) {
    uint col_pair = blk_idx * 32u + lane_idx;
    uint col0     = col_pair * 2u;
    uint raw_pair = (col0 < pc.K) ? activation_buf.data[raw_tok_base + col_pair] : 0u;
    uint h0       = raw_pair & 0xFFFFu;
    uint h1       = ((col0 + 1u) < pc.K) ? (raw_pair >> 16u) : 0u;

    int  e0 = -1000000;
    int  e1 = -1000000;
    uint m0 = 0u;
    uint m1 = 0u;
    uint s0 = (h0 >> 15u) & 1u;
    uint s1 = (h1 >> 15u) & 1u;
    bool nf0 = (((h0 >> 7u) & 0xFFu) == 0xFFu);
    bool nf1 = (((h1 >> 7u) & 0xFFu) == 0xFFu);

    if (!nf0 && (h0 & 0x7FFFu) != 0u) {
        normalize_finite_nonzero_bf16(h0, e0, m0);
    }
    if (!nf1 && (h1 & 0x7FFFu) != 0u) {
        normalize_finite_nonzero_bf16(h1, e1, m1);
    }

    int block_max_exp = subgroupMax(max(e0, e1));
    bool any_nf       = subgroupAny(nf0 || nf1);
    block_nonzero     = (block_max_exp > -999999) || any_nf;
    if (!block_nonzero) {
        has_a1         = false;
        deep_pair_mask = 0u;
        return 0;
    }

    int d0 = (m0 != 0u) ? (block_max_exp - e0) : -1;
    int d1 = (m1 != 0u) ? (block_max_exp - e1) : -1;
    bool lane_a1   = ((d0 >= 7 && d0 <= 13) || (d1 >= 7 && d1 <= 13));
    bool lane_deep = (d0 >= 14) || (d1 >= 14) || nf0 || nf1;
    has_a1         = subgroupAny(lane_a1);
    deep_pair_mask = subgroupBallot(lane_deep).x;

    if (lane_deep) {
        smem_raw[sg_raw_base + lane_idx] = (h0 & 0xFFFFu) | ((h1 & 0xFFFFu) << 16u);
    }

    // Window 0 (d in 0..6): upshift = 6 - d, mag = m << upshift -> (hi, lo)
    int a0_hi0 = 0, a0_lo0 = 0, a0_hi1 = 0, a0_lo1 = 0;
    if (d0 >= 0 && d0 <= 6) {
        reconstruct_subtractive_radix128_from_mag_sign(m0 << uint(6 - d0), s0, a0_hi0, a0_lo0);
    }
    if (d1 >= 0 && d1 <= 6) {
        reconstruct_subtractive_radix128_from_mag_sign(m1 << uint(6 - d1), s1, a0_hi1, a0_lo1);
    }
    uint p_a0_hi = (uint(a0_hi0) & 0xFFu) | ((uint(a0_hi1) & 0xFFu) << 8u);
    uint p_a0_lo = (uint(a0_lo0) & 0xFFu) | ((uint(a0_lo1) & 0xFFu) << 8u);
    uint peer_hi = subgroupShuffleXor(p_a0_hi, 1u);
    uint peer_lo = subgroupShuffleXor(p_a0_lo, 1u);
    if ((lane_idx & 1u) == 0u) {
        uint word_i = lane_idx >> 1u;
        smem_act[sg_act_base + 0u  + word_i] = p_a0_hi | (peer_hi << 16u);
        smem_act[sg_act_base + 16u + word_i] = p_a0_lo | (peer_lo << 16u);
    }

    if (has_a1) {
        int a1_hi0 = 0, a1_lo0 = 0, a1_hi1 = 0, a1_lo1 = 0;
        if (d0 >= 7 && d0 <= 13) {
            reconstruct_subtractive_radix128_from_mag_sign(m0 << uint(13 - d0), s0, a1_hi0, a1_lo0);
        }
        if (d1 >= 7 && d1 <= 13) {
            reconstruct_subtractive_radix128_from_mag_sign(m1 << uint(13 - d1), s1, a1_hi1, a1_lo1);
        }
        uint p_a1_hi = (uint(a1_hi0) & 0xFFu) | ((uint(a1_hi1) & 0xFFu) << 8u);
        uint p_a1_lo = (uint(a1_lo0) & 0xFFu) | ((uint(a1_lo1) & 0xFFu) << 8u);
        uint peer1_h = subgroupShuffleXor(p_a1_hi, 1u);
        uint peer1_l = subgroupShuffleXor(p_a1_lo, 1u);
        if ((lane_idx & 1u) == 0u) {
            uint word_i = lane_idx >> 1u;
            smem_act[sg_act_base + 32u + word_i] = p_a1_hi | (peer1_h << 16u);
            smem_act[sg_act_base + 48u + word_i] = p_a1_lo | (peer1_l << 16u);
        }
    }
    subgroupMemoryBarrierShared();
    return block_max_exp;
}

// Decode 4 exact signed INT8 weights for `w4` in [0..3] from Buffer 1 (`nib_src`),
// Buffer 2 low3 (`b0_16`, `b1_16`, `b2_16`), and preloaded escape words (`esc_w0`, `esc_w1`),
// applying row/col tail masking.
uint decode_int8_split_exact_quad(
    uint nib_src,
    uint b0_16,
    uint b1_16,
    uint b2_16,
    uint esc_mask16,
    uint c4_base,
    uint esc_start_off,
    inout uint lane_esc_off,
    uint esc_w0,
    uint esc_w1,
    uint buf2_last_word,
    bool row_ok,
    uint col_base16,
    uint half_col_lim
) {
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

    if (!row_ok) {
        packed4 = 0u;
    } else if ((col_base16 + c4_base + 3u) >= half_col_lim) {
        uint valid_n   = (half_col_lim > (col_base16 + c4_base))
            ? (half_col_lim - (col_base16 + c4_base))
            : 0u;
        uint keep_mask = (valid_n == 0u) ? 0u : ((1u << (valid_n << 3u)) - 1u);
        packed4       &= keep_mask;
    }
    return packed4;
}

// Accumulate rare >14-octave deep-tail or non-finite BF16 activations for 4 packed INT8 weights.
// `quad_pair2` bits [0..1] gate each BF16 pair so unwritten `smem_raw` slots on sparse Wave32
// blocks are never read.
void accumulate_int8_deep_tail_quad(
    uint packed4,
    uint team_raw_base,
    uint col_quad_base,
    uint quad_pair2,
    int act_max_exp,
    inout StickyAccI64 row_acc
) {
    [[dont_unroll]] for (uint bi = 0u; bi < 4u; ++bi) {
        if (((quad_pair2 >> (bi >> 1u)) & 1u) == 0u) continue;
        int w_i8 = bitfieldExtract(int(packed4), int(bi << 3u), 8);
        if (w_i8 != 0) {
            uint col_in_64 = col_quad_base + bi;
            uint raw_w     = smem_raw[team_raw_base + (col_in_64 >> 1u)];
            uint raw16     = (raw_w >> ((col_in_64 & 1u) << 4u)) & 0xFFFFu;
            uint re        = (raw16 >> 7u) & 0xFFu;
            StickyAccI64 term = sticky_i64_zero();
            bool has_term = false;
            if (re == 0xFFu) {
                term = sticky_i64_from_bf16_bits(raw16);
                if (w_i8 < 0) { term.flags ^= STICKY64_FLAG_SIGN; }
                has_term = true;
            } else if ((raw16 & 0x7FFFu) != 0u) {
                int  ne;
                uint nm;
                normalize_finite_nonzero_bf16(raw16, ne, nm);
                if ((act_max_exp - ne) >= 14) {
                    int prod = w_i8 * (((raw16 & 0x8000u) != 0u) ? -int(nm) : int(nm));
                    term = sticky_i64_from_s64(s64_from_i32(prod), ne - 134);
                    has_term = true;
                }
            }
            if (has_term) {
                row_acc = sticky_merge_i64(row_acc, term);
            }
        }
    }
}

// Wave32 (`SPEC_SG_SIZE == 32u`) fast-path accumulation with 2x ping-pong VMEM prefetch.
// Leaves per-subgroup StickyAccI64 partial sums in `smem_red[0 .. active_subgroups * 16 - 1]`
// and returns `active_subgroups` after `barrier()`.
uint int8_split_exact_n1_accumulate_wave32(
    uint row_tile_base,
    uint raw_tok_base,
    uint row_limit,
    uint buf2_last_word
) {
    uint subgroup_idx     = subgroupBroadcastFirst(gl_SubgroupID);
    uint active_subgroups = min(subgroupBroadcastFirst(gl_NumSubgroups), 8u);
    uint lane_idx         = gl_SubgroupInvocationID;
    uint chunk16          = lane_idx >> 4u;
    uint row_local        = lane_idx & 15u;

    uint sg_act_base = subgroup_idx * 64u;
    uint sg_raw_base = subgroup_idx * 32u;

    StickyAccI64 row_acc = sticky_i64_zero();
    bool row_ok     = (row_local < row_limit);
    uint half_shift = chunk16 << 4u;
    uint col_base16 = chunk16 * 16u;

    uint blk_cur = subgroup_idx;
    if (blk_cur < pc.num_blk64 && subgroup_idx < active_subgroups) {
        uint tile_idx       = row_tile_base + blk_cur;
        uint esc_nib_cursor = subgroupBroadcastFirst(
            secondary_weight_buf.data[pc.buf2_esc_tile_off_u32 + tile_idx]
        );
        uint b1_t0   = pc.buf1_tiles_data_u32 + tile_idx * INT8_BUF1_TILE_STRIDE_U32 + row_local * 4u + chunk16 * 2u;
        uint l3_t0   = pc.buf2_low3_data_u32  + tile_idx * INT8_BUF2_LOW3_STRIDE_U32 + row_local * 3u;
        uint nib0_lo = primary_weight_buf.data[b1_t0 + 0u];
        uint nib0_hi = primary_weight_buf.data[b1_t0 + 1u];
        uint l30_0   = secondary_weight_buf.data[l3_t0 + 0u];
        uint l30_1   = secondary_weight_buf.data[l3_t0 + 1u];
        uint l30_2   = secondary_weight_buf.data[l3_t0 + 2u];

        [[dont_unroll]] while (blk_cur < pc.num_blk64) {
            uint cur_tile = row_tile_base + blk_cur;
            uint b1_t1    = pc.buf1_tiles_data_u32 + cur_tile * INT8_BUF1_TILE_STRIDE_U32 + INT8_BUF1_HALF_STRIDE_U32 + row_local * 4u + chunk16 * 2u;
            uint l3_t1    = pc.buf2_low3_data_u32  + cur_tile * INT8_BUF2_LOW3_STRIDE_U32 + INT8_BUF2_LOW3_HALF_U32  + row_local * 3u;
            uint nib1_lo  = primary_weight_buf.data[b1_t1 + 0u];
            uint nib1_hi  = primary_weight_buf.data[b1_t1 + 1u];
            uint l31_0    = secondary_weight_buf.data[l3_t1 + 0u];
            uint l31_1    = secondary_weight_buf.data[l3_t1 + 1u];
            uint l31_2    = secondary_weight_buf.data[l3_t1 + 2u];

            uint blk_next = blk_cur + active_subgroups;
            uint n_esc    = 0u;
            uint n_nib0_lo = 0u, n_nib0_hi = 0u, n_l30_0 = 0u, n_l30_1 = 0u, n_l30_2 = 0u;
            if (blk_next < pc.num_blk64) {
                uint n_tile = row_tile_base + blk_next;
                n_esc       = subgroupBroadcastFirst(
                    secondary_weight_buf.data[pc.buf2_esc_tile_off_u32 + n_tile]
                );
                uint nb1_t0 = pc.buf1_tiles_data_u32 + n_tile * INT8_BUF1_TILE_STRIDE_U32 + row_local * 4u + chunk16 * 2u;
                uint nl3_t0 = pc.buf2_low3_data_u32  + n_tile * INT8_BUF2_LOW3_STRIDE_U32 + row_local * 3u;
                n_nib0_lo   = primary_weight_buf.data[nb1_t0 + 0u];
                n_nib0_hi   = primary_weight_buf.data[nb1_t0 + 1u];
                n_l30_0     = secondary_weight_buf.data[nl3_t0 + 0u];
                n_l30_1     = secondary_weight_buf.data[nl3_t0 + 1u];
                n_l30_2     = secondary_weight_buf.data[nl3_t0 + 2u];
            }

            // Pin next-tile VMEM prefetch above current-tile preslice & OpSDot (anti-nir_opt_sink).
            [[dont_flatten]] if (pc.N == 0u) {
                out_buf.data[lane_idx] = n_esc ^ n_nib0_lo ^ n_nib0_hi ^ n_l30_0 ^ n_l30_1 ^ n_l30_2;
            }

            bool blk_nz, has_a1;
            uint deep_pair_mask;
            int  act_max_exp = preslice_exact_bf16_block64_wave32(
                raw_tok_base, blk_cur, lane_idx, sg_act_base, sg_raw_base,
                blk_nz, has_a1, deep_pair_mask
            );

            if (blk_nz) {
                uint col_limit = min(64u, pc.K - (blk_cur << 6u));
                int dot_a0_hi  = 0;
                int dot_a0_lo  = 0;
                int dot_a1_hi  = 0;
                int dot_a1_lo  = 0;

                [[dont_unroll]] for (uint k_half = 0u; k_half < 2u; ++k_half) {
                    uint half_col_lim = (col_limit > (k_half << 5u)) ? min(32u, col_limit - (k_half << 5u)) : 0u;
                    uint nib_lo       = (k_half == 0u) ? nib0_lo : nib1_lo;
                    uint nib_hi       = (k_half == 0u) ? nib0_hi : nib1_hi;
                    uint b0_16        = (((k_half == 0u) ? l30_0 : l31_0) >> half_shift) & 0xFFFFu;
                    uint b1_16        = (((k_half == 0u) ? l30_1 : l31_1) >> half_shift) & 0xFFFFu;
                    uint b2_16        = (((k_half == 0u) ? l30_2 : l31_2) >> half_shift) & 0xFFFFu;

                    uint esc_mask16    = int8_split_escape_mask8(nib_lo) | (int8_split_escape_mask8(nib_hi) << 8u);
                    uint lane_esc_cnt  = uint(bitCount(esc_mask16));
                    uint esc_start_off = esc_nib_cursor + subgroupExclusiveAdd(lane_esc_cnt);
                    esc_nib_cursor    += subgroupAdd(lane_esc_cnt);
                    uint lane_esc_off  = esc_start_off;

                    uint esc_base_w = pc.buf2_esc_data_u32 + (esc_start_off >> 3u);
                    uint esc_w0     = (lane_esc_cnt != 0u)
                        ? secondary_weight_buf.data[min(esc_base_w, buf2_last_word)] : 0u;
                    uint esc_w1     = (lane_esc_cnt > (8u - (esc_start_off & 7u)))
                        ? secondary_weight_buf.data[min(esc_base_w + 1u, buf2_last_word)] : 0u;
                    uint act_w_off  = k_half * 8u + chunk16 * 4u;

                    [[dont_unroll]] for (uint w4 = 0u; w4 < 4u; ++w4) {
                        uint nib_src = (w4 < 2u) ? (nib_lo >> ((w4 & 1u) << 4u)) : (nib_hi >> ((w4 & 1u) << 4u));
                        uint c4_base = w4 << 2u;
                        uint packed4 = decode_int8_split_exact_quad(
                            nib_src, b0_16, b1_16, b2_16, esc_mask16, c4_base,
                            esc_start_off, lane_esc_off, esc_w0, esc_w1, buf2_last_word,
                            row_ok, col_base16, half_col_lim
                        );

                        dot_a0_hi += dotPacked4x8EXT(int(packed4), int(smem_act[sg_act_base + 0u  + act_w_off + w4]));
                        dot_a0_lo += dotPacked4x8EXT(int(packed4), int(smem_act[sg_act_base + 16u + act_w_off + w4]));
                        if (has_a1) {
                            dot_a1_hi += dotPacked4x8EXT(int(packed4), int(smem_act[sg_act_base + 32u + act_w_off + w4]));
                            dot_a1_lo += dotPacked4x8EXT(int(packed4), int(smem_act[sg_act_base + 48u + act_w_off + w4]));
                        }
                        uint quad_pair2 = (deep_pair_mask >> ((k_half << 4u) + ((col_base16 + c4_base) >> 1u))) & 3u;
                        if (quad_pair2 != 0u && packed4 != 0u) {
                            accumulate_int8_deep_tail_quad(
                                packed4, sg_raw_base, (k_half << 5u) + col_base16 + c4_base,
                                quad_pair2, act_max_exp, row_acc
                            );
                        }
                    }
                }

                if (gl_SubgroupSize >= 32u) {
                    dot_a0_hi += subgroupShuffleXor(dot_a0_hi, 16u);
                    dot_a0_lo += subgroupShuffleXor(dot_a0_lo, 16u);
                    if (has_a1) {
                        dot_a1_hi += subgroupShuffleXor(dot_a1_hi, 16u);
                        dot_a1_lo += subgroupShuffleXor(dot_a1_lo, 16u);
                    }
                }

                if (chunk16 == 0u && row_ok) {
                    int   v_hi    = (dot_a0_hi << 7) + dot_a1_hi;
                    int   v_lo    = (dot_a0_lo << 7) + dot_a1_lo;
                    uvec2 total64 = s64_add(s64_shl_small(s64_from_i32(v_hi), 7u), s64_from_i32(v_lo));
                    if ((total64.x | total64.y) != 0u) {
                        row_acc = sticky_merge_i64(row_acc, sticky_i64_from_s64(total64, act_max_exp - 147));
                    }
                }
            }

            blk_cur        = blk_next;
            esc_nib_cursor = n_esc;
            nib0_lo = n_nib0_lo; nib0_hi = n_nib0_hi;
            l30_0   = n_l30_0;   l30_1   = n_l30_1;   l30_2   = n_l30_2;
        }
    }

    if (gl_SubgroupSize >= 32u) {
        uvec4 r_pk = sticky_i64_pack_uvec4(row_acc);
        uvec4 p_pk = uvec4(
            subgroupShuffleXor(r_pk.x, 16u),
            subgroupShuffleXor(r_pk.y, 16u),
            subgroupShuffleXor(r_pk.z, 16u),
            subgroupShuffleXor(r_pk.w, 16u)
        );
        if (chunk16 == 0u) {
            StickyAccI64 peer_acc = sticky_i64_unpack_uvec4(p_pk);
            if (peer_acc.flags != 0u) {
                row_acc = sticky_merge_i64(row_acc, peer_acc);
            }
        }
    }

    if (chunk16 == 0u && subgroup_idx < active_subgroups) {
        smem_red[subgroup_idx * 16u + row_local] = sticky_i64_pack_uvec4(row_acc);
    }
    barrier();
    return active_subgroups;
}

// Quantize one BF16 activation into Window 0 (d in 0..6) and Window 1 (d in 7..13) bytes,
// setting `quad_flags` bit 0 if in Window 1 and bit 1 if deep tail (d >= 14) or non-finite.
void preslice_exact_bf16_elem_universal(
    uint raw_bf16,
    int block_max_exp,
    out uint a0_hi_byte,
    out uint a0_lo_byte,
    out uint a1_hi_byte,
    out uint a1_lo_byte,
    inout uint quad_flags
) {
    a0_hi_byte = 0u;
    a0_lo_byte = 0u;
    a1_hi_byte = 0u;
    a1_lo_byte = 0u;

    bool is_nf = (((raw_bf16 >> 7u) & 0xFFu) == 0xFFu);
    if (is_nf) {
        quad_flags |= 2u;
        return;
    }
    if ((raw_bf16 & 0x7FFFu) == 0u) {
        return;
    }
    int  exp_val;
    uint norm_mant;
    normalize_finite_nonzero_bf16(raw_bf16, exp_val, norm_mant);
    uint sign_bit = (raw_bf16 >> 15u) & 1u;
    int  delta    = block_max_exp - exp_val;
    if (delta >= 0 && delta <= 6) {
        int hi_v, lo_v;
        reconstruct_subtractive_radix128_from_mag_sign(norm_mant << uint(6 - delta), sign_bit, hi_v, lo_v);
        a0_hi_byte = uint(hi_v) & 0xFFu;
        a0_lo_byte = uint(lo_v) & 0xFFu;
    } else if (delta >= 7 && delta <= 13) {
        int hi_v, lo_v;
        reconstruct_subtractive_radix128_from_mag_sign(norm_mant << uint(13 - delta), sign_bit, hi_v, lo_v);
        a1_hi_byte = uint(hi_v) & 0xFFu;
        a1_lo_byte = uint(lo_v) & 0xFFu;
        quad_flags |= 1u;
    } else if (delta >= 14) {
        quad_flags |= 2u;
    }
}

// Universal subgroup-agnostic (`SG in {8, 16, 64}`) exact accumulation using virtual 32-lane teams
// and workgroup-uniform `barrier()` reductions (`0` subgroup shuffles/scans/reductions).
// Leaves per-team StickyAccI64 partial sums in `smem_red[0 .. num_teams * 16 - 1]` and returns
// `num_teams` after `barrier()`.
uint int8_split_exact_n1_accumulate_universal(
    uint row_tile_base,
    uint raw_tok_base,
    uint row_limit,
    uint buf2_last_word
) {
    uint tid           = gl_LocalInvocationID.x;
    uint num_teams     = min(SPEC_LOCAL_SIZE_X >> 5u, 8u);
    uint team_idx      = tid >> 5u;
    uint lane_in_32    = tid & 31u;
    uint chunk16       = lane_in_32 >> 4u;
    uint row_local     = lane_in_32 & 15u;
    bool team_valid    = (team_idx < num_teams);

    uint team_act_base = team_idx * 64u;
    uint team_raw_base = team_idx * 32u;
    uint team_red_base = team_idx * 16u;

    StickyAccI64 row_acc = sticky_i64_zero();
    bool row_ok     = (row_local < row_limit);
    uint half_shift = chunk16 << 4u;
    uint col_base16 = chunk16 * 16u;

    // Workgroup-uniform outer loop keeps every `barrier()` safe across all SG in {8, 16, 64}.
    [[dont_unroll]] for (uint blk_base = 0u; blk_base < pc.num_blk64; blk_base += num_teams) {
        uint blk_cur     = blk_base + team_idx;
        bool team_active = team_valid && (blk_cur < pc.num_blk64);

        // Phase 1: load 64 BF16 activations per team into smem_raw and record per-lane max exponent.
        if (team_active) {
            uint col_pair = blk_cur * 32u + lane_in_32;
            uint col0     = col_pair * 2u;
            uint raw_pair = (col0 < pc.K) ? activation_buf.data[raw_tok_base + col_pair] : 0u;
            uint h0       = raw_pair & 0xFFFFu;
            uint h1       = ((col0 + 1u) < pc.K) ? (raw_pair >> 16u) : 0u;
            smem_raw[team_raw_base + lane_in_32] = h0 | (h1 << 16u);

            int  e0 = -1000000;
            int  e1 = -1000000;
            uint m0 = 0u;
            uint m1 = 0u;
            bool nf0 = (((h0 >> 7u) & 0xFFu) == 0xFFu);
            bool nf1 = (((h1 >> 7u) & 0xFFu) == 0xFFu);
            if (!nf0 && (h0 & 0x7FFFu) != 0u) {
                normalize_finite_nonzero_bf16(h0, e0, m0);
            }
            if (!nf1 && (h1 & 0x7FFFu) != 0u) {
                normalize_finite_nonzero_bf16(h1, e1, m1);
            }
            uint lane_max_e = uint(max(e0, e1));
            uint lane_nf    = uint(nf0 || nf1);
            if (chunk16 == 0u) {
                smem_red[team_red_base + row_local].x = lane_max_e;
                smem_red[team_red_base + row_local].y = lane_nf;
            } else {
                smem_red[team_red_base + row_local].z = lane_max_e;
                smem_red[team_red_base + row_local].w = lane_nf;
            }
        }
        barrier();

        // Phase 2: team-local max exponent + non-finite reduction in lane_in_32 == 0.
        if (team_active && lane_in_32 == 0u) {
            int  max_e  = -1000000;
            uint any_nf = 0u;
            [[dont_unroll]] for (uint i = 0u; i < 16u; ++i) {
                uvec4 v = smem_red[team_red_base + i];
                max_e   = max(max_e, max(int(v.x), int(v.z)));
                any_nf |= v.y | v.w;
            }
            smem_red[team_red_base + 0u] = uvec4(uint(max_e), any_nf, 0u, 0u);
        }
        barrier();

        // Phase 3: even lanes preslice 4 consecutive BF16s into A0_hi/A0_lo/A1_hi/A1_lo in smem_act.
        int  act_max_exp = team_active ? int(smem_red[team_red_base + 0u].x) : -1000000;
        bool blk_nz      = team_active && ((act_max_exp > -999999) || (smem_red[team_red_base + 0u].y != 0u));
        if (blk_nz && (lane_in_32 & 1u) == 0u) {
            uint word_i     = lane_in_32 >> 1u;
            uint p0         = smem_raw[team_raw_base + lane_in_32];
            uint p1         = smem_raw[team_raw_base + lane_in_32 + 1u];
            uint a0_hi_pack = 0u;
            uint a0_lo_pack = 0u;
            uint a1_hi_pack = 0u;
            uint a1_lo_pack = 0u;
            uint q_flags              = 0u;
            uint local_deep_pair_bits = 0u;
            [[dont_unroll]] for (uint ei = 0u; ei < 4u; ++ei) {
                uint raw_w        = (ei < 2u) ? p0 : p1;
                uint h16          = (raw_w >> ((ei & 1u) << 4u)) & 0xFFFFu;
                uint b0h, b0l, b1h, b1l;
                uint elem_q_flags = 0u;
                preslice_exact_bf16_elem_universal(h16, act_max_exp, b0h, b0l, b1h, b1l, elem_q_flags);
                q_flags |= elem_q_flags;
                if ((elem_q_flags & 2u) != 0u) {
                    local_deep_pair_bits |= (1u << ((word_i << 1u) + (ei >> 1u)));
                }
                uint sh     = ei << 3u;
                a0_hi_pack |= (b0h << sh);
                a0_lo_pack |= (b0l << sh);
                a1_hi_pack |= (b1h << sh);
                a1_lo_pack |= (b1l << sh);
            }
            smem_act[team_act_base + 0u  + word_i] = a0_hi_pack;
            smem_act[team_act_base + 16u + word_i] = a0_lo_pack;
            smem_act[team_act_base + 32u + word_i] = a1_hi_pack;
            smem_act[team_act_base + 48u + word_i] = a1_lo_pack;
            if ((q_flags & 1u) != 0u) {
                atomicOr(smem_red[team_red_base + 0u].z, 1u);
            }
            if (local_deep_pair_bits != 0u) {
                atomicOr(smem_red[team_red_base + 0u].w, local_deep_pair_bits);
            }
        }
        barrier();

        uint blk_flags      = blk_nz ? smem_red[team_red_base + 0u].z : 0u;
        uint deep_pair_mask = blk_nz ? smem_red[team_red_base + 0u].w : 0u;
        bool has_a1         = ((blk_flags & 1u) != 0u);
        barrier();

        uint cur_tile       = row_tile_base + blk_cur;
        uint esc_nib_cursor = blk_nz
            ? secondary_weight_buf.data[pc.buf2_esc_tile_off_u32 + cur_tile]
            : 0u;
        uint col_limit = blk_nz ? min(64u, pc.K - (blk_cur << 6u)) : 0u;
        int  dot_a0_hi = 0;
        int  dot_a0_lo = 0;
        int  dot_a1_hi = 0;
        int  dot_a1_lo = 0;

        // Phase 4: workgroup-uniform k_half loop with team-local LDS escape prefix sum.
        [[dont_unroll]] for (uint k_half = 0u; k_half < 2u; ++k_half) {
            uint nib_lo       = 0u;
            uint nib_hi       = 0u;
            uint b0_16        = 0u;
            uint b1_16        = 0u;
            uint b2_16        = 0u;
            uint esc_mask16   = 0u;
            uint lane_esc_cnt = 0u;

            if (blk_nz) {
                uint b1_off = pc.buf1_tiles_data_u32
                    + cur_tile * INT8_BUF1_TILE_STRIDE_U32
                    + k_half * INT8_BUF1_HALF_STRIDE_U32
                    + row_local * 4u + chunk16 * 2u;
                uint l3_off = pc.buf2_low3_data_u32
                    + cur_tile * INT8_BUF2_LOW3_STRIDE_U32
                    + k_half * INT8_BUF2_LOW3_HALF_U32
                    + row_local * 3u;
                nib_lo       = primary_weight_buf.data[b1_off + 0u];
                nib_hi       = primary_weight_buf.data[b1_off + 1u];
                b0_16        = (secondary_weight_buf.data[l3_off + 0u] >> half_shift) & 0xFFFFu;
                b1_16        = (secondary_weight_buf.data[l3_off + 1u] >> half_shift) & 0xFFFFu;
                b2_16        = (secondary_weight_buf.data[l3_off + 2u] >> half_shift) & 0xFFFFu;
                esc_mask16   = int8_split_escape_mask8(nib_lo) | (int8_split_escape_mask8(nib_hi) << 8u);
                lane_esc_cnt = uint(bitCount(esc_mask16));
                if (chunk16 == 0u) {
                    smem_red[team_red_base + row_local].x = lane_esc_cnt;
                } else {
                    smem_red[team_red_base + row_local].y = lane_esc_cnt;
                }
            }
            barrier();

            if (blk_nz && lane_in_32 == 0u) {
                uint running = 0u;
                [[dont_unroll]] for (uint i = 0u; i < 16u; ++i) {
                    uint c = smem_red[team_red_base + i].x;
                    smem_red[team_red_base + i].x = running;
                    running += c;
                }
                [[dont_unroll]] for (uint i = 0u; i < 16u; ++i) {
                    uint c = smem_red[team_red_base + i].y;
                    smem_red[team_red_base + i].y = running;
                    running += c;
                }
                smem_red[team_red_base + 0u].z = running;
            }
            barrier();

            if (blk_nz) {
                uint lane_prefix   = (chunk16 == 0u)
                    ? smem_red[team_red_base + row_local].x
                    : smem_red[team_red_base + row_local].y;
                uint esc_start_off = esc_nib_cursor + lane_prefix;
                esc_nib_cursor    += smem_red[team_red_base + 0u].z;
                uint lane_esc_off  = esc_start_off;

                uint esc_base_w   = pc.buf2_esc_data_u32 + (esc_start_off >> 3u);
                uint esc_w0       = (lane_esc_cnt != 0u)
                    ? secondary_weight_buf.data[min(esc_base_w, buf2_last_word)] : 0u;
                uint esc_w1       = (lane_esc_cnt > (8u - (esc_start_off & 7u)))
                    ? secondary_weight_buf.data[min(esc_base_w + 1u, buf2_last_word)] : 0u;
                uint half_col_lim = (col_limit > (k_half << 5u)) ? min(32u, col_limit - (k_half << 5u)) : 0u;
                uint act_w_off    = k_half * 8u + chunk16 * 4u;

                [[dont_unroll]] for (uint w4 = 0u; w4 < 4u; ++w4) {
                    uint nib_src = (w4 < 2u) ? (nib_lo >> ((w4 & 1u) << 4u)) : (nib_hi >> ((w4 & 1u) << 4u));
                    uint c4_base = w4 << 2u;
                    uint packed4 = decode_int8_split_exact_quad(
                        nib_src, b0_16, b1_16, b2_16, esc_mask16, c4_base,
                        esc_start_off, lane_esc_off, esc_w0, esc_w1, buf2_last_word,
                        row_ok, col_base16, half_col_lim
                    );

                    dot_a0_hi += dotPacked4x8EXT(int(packed4), int(smem_act[team_act_base + 0u  + act_w_off + w4]));
                    dot_a0_lo += dotPacked4x8EXT(int(packed4), int(smem_act[team_act_base + 16u + act_w_off + w4]));
                    if (has_a1) {
                        dot_a1_hi += dotPacked4x8EXT(int(packed4), int(smem_act[team_act_base + 32u + act_w_off + w4]));
                        dot_a1_lo += dotPacked4x8EXT(int(packed4), int(smem_act[team_act_base + 48u + act_w_off + w4]));
                    }
                    uint quad_pair2 = (deep_pair_mask >> ((k_half << 4u) + ((col_base16 + c4_base) >> 1u))) & 3u;
                    if (quad_pair2 != 0u && packed4 != 0u) {
                        accumulate_int8_deep_tail_quad(
                            packed4, team_raw_base, (k_half << 5u) + col_base16 + c4_base,
                            quad_pair2, act_max_exp, row_acc
                        );
                    }
                }
            }
            barrier();
        }

        // Phase 5: combine chunk16=1 dot products into chunk16=0 via smem_red.
        if (blk_nz && chunk16 == 1u) {
            smem_red[team_red_base + row_local] = uvec4(
                uint(dot_a0_hi), uint(dot_a0_lo), uint(dot_a1_hi), uint(dot_a1_lo)
            );
        }
        barrier();

        if (blk_nz && chunk16 == 0u && row_ok) {
            uvec4 peer = smem_red[team_red_base + row_local];
            dot_a0_hi += int(peer.x);
            dot_a0_lo += int(peer.y);
            if (has_a1) {
                dot_a1_hi += int(peer.z);
                dot_a1_lo += int(peer.w);
            }
            int   v_hi    = (dot_a0_hi << 7) + dot_a1_hi;
            int   v_lo    = (dot_a0_lo << 7) + dot_a1_lo;
            uvec2 total64 = s64_add(s64_shl_small(s64_from_i32(v_hi), 7u), s64_from_i32(v_lo));
            if ((total64.x | total64.y) != 0u) {
                row_acc = sticky_merge_i64(row_acc, sticky_i64_from_s64(total64, act_max_exp - 147));
            }
        }
        barrier();
    }

    // Merge chunk16=1 deep-tail contributions into chunk16=0 via smem_red.
    if (team_valid && chunk16 == 1u) {
        smem_red[team_red_base + row_local] = sticky_i64_pack_uvec4(row_acc);
    }
    barrier();

    if (team_valid && chunk16 == 0u) {
        StickyAccI64 peer_acc = sticky_i64_unpack_uvec4(smem_red[team_red_base + row_local]);
        if (peer_acc.flags != 0u) {
            row_acc = sticky_merge_i64(row_acc, peer_acc);
        }
        smem_red[team_red_base + row_local] = sticky_i64_pack_uvec4(row_acc);
    }
    barrier();
    return num_teams;
}

#endif // NEXTGEN_INT8_SPLIT_DRAFT_EXACT_N1_COMMON_GLSL
