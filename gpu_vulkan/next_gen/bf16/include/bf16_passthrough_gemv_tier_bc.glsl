// SPDX-License-Identifier: Apache-2.0
// Single-Definition Shared Tier B (`OpSDot`) / Tier C (Core-1.3 SWAR) Pure-Integer Dual-BFP16
// Exact BF16 Passthrough GEMV Body (`bf16_passthrough_gemv_tier_bc.glsl`).
//   Used by: tier_b_sdot/gemv/gemv_bf16_passthrough_sdot.comp (`PASSTHROUGH_DOT4_I8 = dotPacked4x8EXT`)
//            tier_c_core13/gemv/gemv_bf16_passthrough_core13.comp (`PASSTHROUGH_DOT4_I8 = packed_4x8_signed_dot_alu`)
//   Calls:   common_abi.glsl, bf16_dual_bfp16_exact.glsl (sticky_i64_uvec2.glsl, centered_radix128.glsl)
//
// Invariants:
//   - Format 0 Verbatim BF16, Layout B (6 SSBOs), 112 B MatrixPushConstants, SpecId 0..5 (Core Rule 16, 0 #ifdef)
//   - 100% Pure Integer (0 OpTypeFloat, 0 OpUDiv, 0 Int64)
//   - 128-elem coalesced block (16 threads/row x 8 BF16/thread, dynamic WG in {64, 128, 256}):
//     * Activations loaded & sliced ONCE by tid < 16 into shared `s_act_*` (16x less activation work)
//     * Signed-magnitude radix-128 `PASSTHROUGH_DOT4_I8` + 1 `sticky_merge_i64` per 128 elems
//   - Mathematically 100% bit-identical to `ExactSticky64` + 0-D2H cold 640-bit LDS Kulisch failover

#ifndef NEXTGEN_BF16_PASSTHROUGH_GEMV_TIER_BC_GLSL
#define NEXTGEN_BF16_PASSTHROUGH_GEMV_TIER_BC_GLSL

#include "common_abi.glsl"
#include "bf16_dual_bfp16_exact.glsl"

NEXTGEN_DECLARE_LOCAL_SIZE_1D();

layout(std430, binding = 0) readonly  buffer WeightRawBuf   { uint data[]; } w_buf;
layout(std430, binding = 1) readonly  buffer UnusedBuf1     { uint data[]; } unused_buf1;
layout(std430, binding = 2) readonly  buffer ActRawBuf      { uint data[]; } act_buf;
layout(std430, binding = 3) readonly  buffer BiasScaleBuf   { uint data[]; } bias_buf;
layout(std430, binding = 4) writeonly buffer OutOrSplitK    { uint data[]; } out_buf;
layout(std430, binding = 5)           buffer KulischColdBuf { uint data[]; } kulisch_buf;

// 4,096 B + 640 B + 64 B = 4,800 B LDS (16 Wave32s/SIMD max occupancy)
shared uvec4 smem_acc[256];
shared uint  s_act_xh0[16];
shared uint  s_act_xl0[16];
shared uint  s_act_xh1[16];
shared uint  s_act_xl1[16];
shared uint  s_act_t01[16]; // low 4 bits: xt0, bits 4..7: xt1
shared uvec4 s_act_raw[16]; // raw BF16 pairs for exact tail fallback (0 second global act read)
shared uint  s_act_ex;
shared uint  smem_out16[16];

// Load a single BF16 halfword with column-bounds clamping to +0.0.
uint load_bf16_safe(uint is_act, uint base_u32, uint col, uint col_limit) {
    if (col >= col_limit) return 0u;
    uint word = (is_act == 0u) ? w_buf.data[base_u32 + (col >> 1u)] : act_buf.data[base_u32 + (col >> 1u)];
    return (word >> ((col & 1u) << 4u)) & 0xFFFFu;
}

// Coalesced 128-bit load of 8 BF16 elements (4 u32 words), falling back to element-wise bounds clamping at K-tail.
uvec4 load8_bf16_safe(uint is_act, uint base_u32, uint col0, uint col_limit) {
    if (col0 + 7u < col_limit) {
        uint idx = base_u32 + (col0 >> 1u);
        if (is_act == 0u) {
            return uvec4(w_buf.data[idx], w_buf.data[idx + 1u], w_buf.data[idx + 2u], w_buf.data[idx + 3u]);
        } else {
            return uvec4(act_buf.data[idx], act_buf.data[idx + 1u], act_buf.data[idx + 2u], act_buf.data[idx + 3u]);
        }
    }
    uint pair0 = load_bf16_safe(is_act, base_u32, col0 + 0u, col_limit) | (load_bf16_safe(is_act, base_u32, col0 + 1u, col_limit) << 16u);
    uint pair1 = load_bf16_safe(is_act, base_u32, col0 + 2u, col_limit) | (load_bf16_safe(is_act, base_u32, col0 + 3u, col_limit) << 16u);
    uint pair2 = load_bf16_safe(is_act, base_u32, col0 + 4u, col_limit) | (load_bf16_safe(is_act, base_u32, col0 + 5u, col_limit) << 16u);
    uint pair3 = load_bf16_safe(is_act, base_u32, col0 + 6u, col_limit) | (load_bf16_safe(is_act, base_u32, col0 + 7u, col_limit) << 16u);
    return uvec4(pair0, pair1, pair2, pair3);
}

// 16-lane butterfly max across a row group (valid when SPEC_SG_SIZE >= 16).
uint row16_max_u32(uint val) {
    val = max(val, subgroupShuffleXor(val, 8u));
    val = max(val, subgroupShuffleXor(val, 4u));
    val = max(val, subgroupShuffleXor(val, 2u));
    val = max(val, subgroupShuffleXor(val, 1u));
    return val;
}

// 16-lane butterfly sum across a row group (valid when SPEC_SG_SIZE >= 16).
int row16_add_i32(int val) {
    val += subgroupShuffleXor(val, 8u);
    val += subgroupShuffleXor(val, 4u);
    val += subgroupShuffleXor(val, 2u);
    val += subgroupShuffleXor(val, 1u);
    return val;
}

void main() {
    uint m_tile  = gl_WorkGroupID.x;
    uint slice_s = gl_WorkGroupID.y;
    uint tok     = gl_WorkGroupID.z;
    if (m_tile >= pc.num_m_tiles || tok >= pc.N) return;

    uint tid           = gl_LocalInvocationID.x;
    uint slot_idx      = (pc.flags & PC_FLAG_KULISCH_SLOT_1) != 0u ? 1u : 0u;
    uint rows_per_pass = SPEC_LOCAL_SIZE_X >> 4u; // 16 @ WG=256 (1 pass), 8 @ WG=128 (2 passes), 4 @ WG=64 (4 passes)
    uint row_in_pass   = tid >> 4u;
    uint lane_grp      = tid & 15u;

    bool is_split_k  = (pc.flags & PC_FLAG_IS_SPLIT_K_PASS1) != 0u;
    bool is_fp32_out = (pc_out_dtype() == DTYPE_FP32);

    uint blk_start = is_split_k ? (slice_s * pc.split_k_tiles_per_slice) : 0u;
    uint blk_end   = is_split_k ? min(blk_start + pc.split_k_tiles_per_slice, pc.num_blk64) : pc.num_blk64;
    uint k_start   = blk_start << 6u;
    uint k_end     = min(blk_end << 6u, pc.K);

    uint w_row_stride_u32 = (pc.K + 1u) >> 1u;
    uint a_row_stride_u32 = (pc.act_xT_u32 != 0u) ? pc.act_xT_u32 : w_row_stride_u32;
    uint a_base = (pc.token_offset + tok) * a_row_stride_u32;

    [[dont_unroll]] for (uint row_base = 0u; row_base < 16u; row_base += rows_per_pass) {
        uint local_row  = row_base + row_in_pass;
        uint global_row = (m_tile << 4u) + local_row;
        bool row_valid  = (local_row < 16u) && (global_row < pc.M);
        uint w_base     = pc.buf1_tiles_data_u32 + global_row * w_row_stride_u32;

        StickyAccI64 my_acc = sticky_i64_zero();

        // 128-element blocks (16 threads x 8 BF16/thread): 16x less act slicing & 2x fewer sticky_merge_i64s
        [[dont_unroll]] for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
            uint col0 = k0 + (lane_grp << 3u);

            // Step 1: Slice 128 activation elements ONCE across tid < 16 into shared memory
            if (SPEC_SG_SIZE >= 16u) {
                if (tid < 16u) {
                    uvec4 ap = load8_bf16_safe(1u, a_base, col0, k_end);
                    uint ex_l = max(max(bf16_pair_max_exp(ap.x), bf16_pair_max_exp(ap.y)),
                                    max(bf16_pair_max_exp(ap.z), bf16_pair_max_exp(ap.w)));
                    uint ex = row16_max_u32(ex_l);
                    uint xh0, xl0, xt0, xh1, xl1, xt1;
                    bf16_slice4_signed_mag_r128(ap.x, ap.y, ex, xh0, xl0, xt0);
                    bf16_slice4_signed_mag_r128(ap.z, ap.w, ex, xh1, xl1, xt1);
                    s_act_xh0[tid] = xh0;
                    s_act_xl0[tid] = xl0;
                    s_act_xh1[tid] = xh1;
                    s_act_xl1[tid] = xl1;
                    s_act_t01[tid] = xt0 | (xt1 << 4u);
                    s_act_raw[tid] = ap;
                    if (tid == 0u) s_act_ex = ex;
                }
                barrier();
            } else {
                if (tid < 16u) {
                    uvec4 ap = load8_bf16_safe(1u, a_base, col0, k_end);
                    uint ex_l = max(max(bf16_pair_max_exp(ap.x), bf16_pair_max_exp(ap.y)),
                                    max(bf16_pair_max_exp(ap.z), bf16_pair_max_exp(ap.w)));
                    s_act_raw[tid] = ap;
                    s_act_t01[tid] = ex_l;
                }
                barrier();
                if (tid == 0u) {
                    uint ex = 0u;
                    [[dont_unroll]] for (uint i = 0u; i < 16u; ++i) ex = max(ex, s_act_t01[i]);
                    s_act_ex = ex;
                }
                barrier();
                if (tid < 16u) {
                    uvec4 ap = s_act_raw[tid];
                    uint ex  = s_act_ex;
                    uint xh0, xl0, xt0, xh1, xl1, xt1;
                    bf16_slice4_signed_mag_r128(ap.x, ap.y, ex, xh0, xl0, xt0);
                    bf16_slice4_signed_mag_r128(ap.z, ap.w, ex, xh1, xl1, xt1);
                    s_act_xh0[tid] = xh0;
                    s_act_xl0[tid] = xl0;
                    s_act_xh1[tid] = xh1;
                    s_act_xl1[tid] = xl1;
                    s_act_t01[tid] = xt0 | (xt1 << 4u);
                }
                barrier();
            }

            // Step 2: All 16 rows load 8 BF16 weights coalesced (128-bit), slice W ONLY, and dot against s_act
            uvec4 wp = row_valid ? load8_bf16_safe(0u, w_base, col0, k_end) : uvec4(0u);
            uint ew = max(max(bf16_pair_max_exp(wp.x), bf16_pair_max_exp(wp.y)),
                          max(bf16_pair_max_exp(wp.z), bf16_pair_max_exp(wp.w)));
            if (SPEC_SG_SIZE >= 16u) {
                ew = row16_max_u32(ew);
            } else {
                smem_acc[tid] = uvec4(ew, 0u, 0u, 0u);
                barrier();
                uint rb = row_in_pass << 4u;
                ew = 0u;
                [[dont_unroll]] for (uint i = 0u; i < 16u; ++i) ew = max(ew, smem_acc[rb + i].x);
                barrier();
            }

            uint wh0, wl0, wt0, wh1, wl1, wt1;
            bf16_slice4_signed_mag_r128(wp.x, wp.y, ew, wh0, wl0, wt0);
            bf16_slice4_signed_mag_r128(wp.z, wp.w, ew, wh1, wl1, wt1);

            uint xt01 = s_act_t01[lane_grp];
            uint m0   = wt0 | (xt01 & 0xFu);
            uint m1   = wt1 | (xt01 >> 4u);
            if ((m0 | m1) != 0u && row_valid) {
                uvec4 ap = s_act_raw[lane_grp];
                if (m0 != 0u) {
                    wh0 = mask_out_tail_bytes4(wh0, m0);
                    wl0 = mask_out_tail_bytes4(wl0, m0);
                    my_acc = merge_bf16_tail4(my_acc, wp.x, wp.y, ap.x, ap.y, m0);
                }
                if (m1 != 0u) {
                    wh1 = mask_out_tail_bytes4(wh1, m1);
                    wl1 = mask_out_tail_bytes4(wl1, m1);
                    my_acc = merge_bf16_tail4(my_acc, wp.z, wp.w, ap.z, ap.w, m1);
                }
            }

            int xh0 = int(s_act_xh0[lane_grp]);
            int xl0 = int(s_act_xl0[lane_grp]);
            int xh1 = int(s_act_xh1[lane_grp]);
            int xl1 = int(s_act_xl1[lane_grp]);
            int p_hh = PASSTHROUGH_DOT4_I8(int(wh0), xh0) + PASSTHROUGH_DOT4_I8(int(wh1), xh1);
            int p_hl = PASSTHROUGH_DOT4_I8(int(wh0), xl0) + PASSTHROUGH_DOT4_I8(int(wl0), xh0)
                     + PASSTHROUGH_DOT4_I8(int(wh1), xl1) + PASSTHROUGH_DOT4_I8(int(wl1), xh1);
            int p_ll = PASSTHROUGH_DOT4_I8(int(wl0), xl0) + PASSTHROUGH_DOT4_I8(int(wl1), xl1);

            if (SPEC_SG_SIZE >= 16u) {
                p_hh = row16_add_i32(p_hh);
                p_hl = row16_add_i32(p_hl);
                p_ll = row16_add_i32(p_ll);
            } else {
                smem_acc[tid] = uvec4(uint(p_hh), uint(p_hl), uint(p_ll), 0u);
                barrier();
                if (lane_grp == 0u) {
                    uint rb = row_in_pass << 4u;
                    p_hh = 0; p_hl = 0; p_ll = 0;
                    [[dont_unroll]] for (uint i = 0u; i < 16u; ++i) {
                        uvec4 partial = smem_acc[rb + i];
                        p_hh += int(partial.x);
                        p_hl += int(partial.y);
                        p_ll += int(partial.z);
                    }
                }
                barrier();
            }

            if (lane_grp == 0u && row_valid && (p_hh != 0 || p_hl != 0 || p_ll != 0)) {
                uvec2 s64 = s64_add(
                    s64_add(s64_shl_small(s64_from_i32(p_hh), 14u), s64_shl_small(s64_from_i32(p_hl), 7u)),
                    s64_from_i32(p_ll)
                );
                my_acc = sticky_merge_i64(my_acc, sticky_i64_from_s64(s64, int(ew) + int(s_act_ex) - 278));
            }
            barrier();
        }

        smem_acc[tid] = sticky_i64_pack_uvec4(my_acc);
        barrier();

        if (row_valid && lane_grp == 0u) {
            StickyAccI64 acc = sticky_i64_unpack_uvec4(smem_acc[tid]);
            [[dont_unroll]] for (uint i = 1u; i < 16u; ++i) {
                uvec4 pv = smem_acc[tid + i];
                if (pv.w != 0u) {
                    acc = sticky_merge_i64(acc, sticky_i64_unpack_uvec4(pv));
                }
            }
            if (is_split_k) {
                uint out_idx = ((tok * pc.M + global_row) * pc.split_k_slices + slice_s) << 2u;
                uvec4 pv = sticky_i64_pack_uvec4(acc);
                out_buf.data[out_idx + 0u] = pv.x;
                out_buf.data[out_idx + 1u] = pv.y;
                out_buf.data[out_idx + 2u] = pv.z;
                out_buf.data[out_idx + 3u] = pv.w;
            } else {
                if ((pc.flags & PC_FLAG_HAS_BIAS) != 0u) {
                    StickyAccI64 b_acc;
                    if (is_fp32_out) {
                        b_acc = sticky_i64_from_fp32_bits(bias_buf.data[pc.bias_word_offset + global_row]);
                    } else {
                        uint bw = bias_buf.data[pc.bias_word_offset + (global_row >> 1u)];
                        b_acc = sticky_i64_from_bf16_bits((bw >> ((global_row & 1u) << 4u)) & 0xFFFFu);
                    }
                    acc = sticky_merge_i64(acc, b_acc);
                }
                if (is_fp32_out) {
                    out_buf.data[(pc.token_offset + tok) * pc.out_row_stride_u32 + global_row] = sticky_i64_to_fp32_rne(acc);
                } else {
                    smem_out16[local_row] = sticky_i64_to_bf16_rne(acc);
                }
                uint k_log2_ceil = (pc.K <= 1u) ? 0u : uint(findMSB(pc.K - 1u) + 1);
                uint out_dt_id   = is_fp32_out ? 2u : 0u;
                if (sticky64_interval_needs_cold(acc, k_log2_ceil, out_dt_id)) {
                    uint wl_idx = atomicAdd(kulisch_buf.data[slot_idx * 64u], 1u);
                    uint wl_off = 128u + (wl_idx << 2u);
                    kulisch_buf.data[wl_off + 0u] = global_row;
                    kulisch_buf.data[wl_off + 1u] = tok;
                    kulisch_buf.data[wl_off + 2u] = 1023u;
                    kulisch_buf.data[wl_off + 3u] = (acc.flags >> STICKY64_ERR_EXP_SHIFT) & STICKY64_EXP_MASK;
                }
            }
        }
        if (row_base + rows_per_pass < 16u) {
            barrier();
        }
    }

    if (!is_split_k && !is_fp32_out) {
        barrier();
        if (tid < 8u) {
            uint row0 = (m_tile << 4u) + (tid << 1u);
            if (row0 < pc.M) {
                uint lo16 = smem_out16[tid << 1u];
                uint hi16 = (row0 + 1u < pc.M) ? smem_out16[(tid << 1u) | 1u] : 0u;
                out_buf.data[(pc.token_offset + tok) * pc.out_row_stride_u32 + (m_tile << 3u) + tid] = lo16 | (hi16 << 16u);
            }
        }
    }

    if (!is_split_k && m_tile == 0u && slice_s == 0u && tok == 0u && tid == 0u) {
        // Clear ping-pong partner indirect count at end of main() to preserve ACO VOPD pairing in K-loop.
        // Split-K Pass 1 never touches kulisch_buf (Pass 2 reduction owns its own ping-pong slot).
        kulisch_buf.data[(slot_idx ^ 1u) * 64u] = 0u;
    }
}

#endif // NEXTGEN_BF16_PASSTHROUGH_GEMV_TIER_BC_GLSL
