// SPDX-License-Identifier: Apache-2.0
// Single-Definition Universal Tier B (OpSDot) / Tier C (Core-1.3 SWAR) Direct-Route 3D MoE
// GEMM body for `FormatId::Nvfp4E2M1Delta4Scales = 9`.
//   - Subgroup-agnostic across `SG in {8, 16, 32, 64}` and `SpecId 5` `local_size_x in {64, 128, 256}`
//     (`0` `#if` on SG/WG, `0` subgroup-shuffle dependency for reductions or BF16 packing!).
//   - Pure integer (`0 OpTypeFloat`, `0 Int64`, `0 u128`, `0` Div/Mod): reads `B0/B1/XT` Stage A
//     activation records indexed by `act_tok = aux_index_buf[aux_word_offset + 2 * assign]`,
//     selects expert tiles via `expert_id = aux_index_buf[aux_word_offset + 2 * assign + 1]`,
//     applies per-expert direct `F32` global scale from `primary_weight_buf[moe_expert_desc_u32 + expert_id]`
//     in `StickyAccI64`, and emits packed `BF16` directly to `out_buf` (`0` Split-K partials, `0` epilogue).
//   - Exact IEEE-754 `0.0 * ±Inf/NaN -> NaN` handling under `cold_mask`.
//
// Used by: moe_gemm_3d_nvfp4_e2m1_delta4_direct_sdot.comp,
//          moe_gemm_3d_nvfp4_e2m1_delta4_direct_swar.comp
// Calls:   sticky_i64_uvec2.glsl, nvfp4_e2m1_delta4_scales_abi.glsl
#include "sticky_i64_uvec2.glsl"
#define NEXTGEN_NVFP4_NEED_STICKY64
#include "nvfp4_e2m1_delta4_scales_abi.glsl"

NEXTGEN_DECLARE_LOCAL_SIZE_1D();

// Layout E (7 SSBOs)
layout(std430, binding = 0) readonly  buffer PrimaryWeightBuffer    { uint data[]; } primary_weight_buf;
layout(std430, binding = 1) readonly  buffer SecondaryWeightBuffer  { uint data[]; } secondary_weight_buf;
layout(std430, binding = 2) readonly  buffer SlicedActivationBuffer { uint data[]; } activation_buf;
layout(std430, binding = 3) readonly  buffer BiasScaleBuffer        { uint data[]; } bias_buf;
layout(std430, binding = 4) writeonly buffer OutputBuffer           { uint data[]; } out_buf;
layout(std430, binding = 5) readonly  buffer AuxiliaryRouteBuffer   { uint data[]; } aux_index_buf;
layout(std430, binding = 6)           buffer KulischColdBuf         { uint data[]; } kulisch_buf;

// 2,112 B LDS exact (<< 16,384 B): k-slot reduction + subgroup-agnostic packed BF16 row staging.
shared uvec4 shared_k_slot_acc[8u * 16u];
shared uint  shared_output_bf16[16u];

uint lookup_wide_scale_row_in_buf1(uint global_tile_idx, uint row_local) {
    uint key = (global_tile_idx << 4u) | row_local;
    uint lo  = 0u;
    uint hi  = pc.wide_scale_exception_count;
    [[dont_unroll]] while (lo < hi) {
        uint mid = lo + ((hi - lo) >> 1u);
        uint entry_key = primary_weight_buf.data[pc.wide_scale_table_u32 + (mid << 1u)];
        if (entry_key == key) {
            return primary_weight_buf.data[pc.wide_scale_table_u32 + (mid << 1u) + 1u];
        }
        if (entry_key < key) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return 0xFFFFFFFFu;
}

void main() {
    uint row_tile_idx = gl_WorkGroupID.x;
    uint assign_idx   = gl_WorkGroupID.z;
    if (row_tile_idx >= pc.num_m_tiles || assign_idx >= pc.N) return;

    uint route_base = pc.aux_word_offset + (assign_idx << 1u);
    uint act_token  = aux_index_buf.data[route_base + 0u];
    uint expert_id  = aux_index_buf.data[route_base + 1u];
    uint tiles_per_expert = pc.num_m_tiles * pc.num_blk64;
    uint expert_tile_base = expert_id * tiles_per_expert;

    uint local_tid    = gl_LocalInvocationID.x;
    uint slot_idx     = ((pc.flags & PC_FLAG_KULISCH_SLOT_1) != 0u) ? 1u : 0u;
    if (row_tile_idx == 0u && assign_idx == 0u && local_tid == 0u) {
        kulisch_buf.data[(slot_idx ^ 1u) * 64u] = 0u;
    }
    uint num_k_slots  = max(SPEC_LOCAL_SIZE_X >> 5u, 1u);
    uint k_slot       = local_tid >> 5u;
    uint lane32       = local_tid & 31u;
    uint k_half       = lane32 >> 4u;
    uint row_local    = lane32 & 15u;
    uint global_row   = row_tile_idx * 16u + row_local;
    bool row_valid    = (global_row < pc.M);
    bool has_wide     = (pc.nvfp4_header_flags & NVFP4_FLAG_HAS_WIDE_SCALES) != 0u;
    bool has_bias     = (pc.flags & PC_FLAG_HAS_BIAS) != 0u;

    uint row_tile_base = expert_tile_base + row_tile_idx * pc.num_blk64;
    uint act_tok_blk_base = act_token * pc.num_blk64;

    uvec3 acc_packed = uvec3(0u, 0u, 0u);

    [[dont_unroll]] for (uint blk_idx = k_slot; blk_idx < pc.num_blk64; blk_idx += num_k_slots) {
        if (!row_valid) continue;

        uint act_blk_idx = act_tok_blk_base + blk_idx;
        uint act_b0_base = act_blk_idx * B0_BLK_STRIDE_U32;
        uint act_flags   = activation_buf.data[act_b0_base + B0_OFF_HDR_U32 + 1u];
        if ((act_flags & ACT_FLAG_IS_ALL_ZERO) != 0u) continue;

        int  act_exp  = int(activation_buf.data[act_b0_base + B0_OFF_HDR_U32 + 0u]);
        bool has_b1   = (act_flags & ACT_FLAG_HAS_B1) != 0u;
        bool has_cold = (act_flags & ACT_FLAG_HAS_COLD) != 0u;

        uint global_tile_idx = row_tile_base + blk_idx;
        uint tile_buf1_base  = pc.buf1_tiles_data_u32 + global_tile_idx * NVFP4_BUF1_TILE_STRIDE_U32;
        uint tile_buf2_base  = pc.buf2_tiles_data_u32 + global_tile_idx * NVFP4_BUF2_TILE_STRIDE_U32;

        uint half_row_off = k_half * 16u + row_local;
        uint plane1a_base = tile_buf1_base + (half_row_off << 1u);
        uint plane1a_g0   = primary_weight_buf.data[plane1a_base + 0u];
        uint plane1a_g1   = primary_weight_buf.data[plane1a_base + 1u];
        uint plane1b_word = primary_weight_buf.data[tile_buf1_base + 64u + half_row_off];
        uint plane2_word  = secondary_weight_buf.data[tile_buf2_base + half_row_off];

        uint raw_four_scales = 0xFFFFFFFFu;
        if (has_wide) {
            uint bitmap_word = primary_weight_buf.data[pc.wide_scale_bitmap_u32 + (global_tile_idx >> 5u)];
            if (((bitmap_word >> (global_tile_idx & 31u)) & 1u) != 0u) {
                raw_four_scales = lookup_wide_scale_row_in_buf1(global_tile_idx, row_local);
            }
        }
        if (raw_four_scales == 0xFFFFFFFFu) {
            uint row_quad   = row_local >> 2u;
            uint scale_base = tile_buf1_base + 96u + row_quad * 3u;
            uint word24     = nvfp4_extract_row_scale24(
                primary_weight_buf.data[scale_base + 0u],
                primary_weight_buf.data[scale_base + 1u],
                primary_weight_buf.data[scale_base + 2u],
                row_local & 3u
            );
            raw_four_scales = nvfp4_unpack_delta4_to_raw4(word24);
        }

        uint act_b1_base = pc.act_b1_or_rem_u32 + act_blk_idx * B1_BLK_STRIDE_U32;
        uint act_xt_base = pc.act_xT_u32 + act_blk_idx * XT_BLK_STRIDE_U32 + XT_OFF_RAW16_U32;

        [[dont_unroll]] for (uint grp_in_half = 0u; grp_in_half < 2u; ++grp_in_half) {
            uint grp_idx    = (k_half << 1u) + grp_in_half;
            uint scale_byte = (raw_four_scales >> (grp_idx << 3u)) & 0xFFu;
            uint scale_sign, scale_sig4;
            int  scale_eff_exp;
            nvfp4_decode_f8_e4m3_scale(scale_byte, scale_sign, scale_sig4, scale_eff_exp);
            if (scale_sig4 == 0u) continue;

            uint plane1a_word = (grp_in_half == 0u) ? plane1a_g0 : plane1a_g1;
            uint plane1b_half = (plane1b_word >> (grp_in_half << 4u)) & 0xFFFFu;
            uint plane2_half  = (plane2_word  >> (grp_in_half << 4u)) & 0xFFFFu;

            uint w_quad0 = nvfp4_pack4_e2m1_twice_s8(plane1a_word, plane1b_half, plane2_half,  0u);
            uint w_quad1 = nvfp4_pack4_e2m1_twice_s8(plane1a_word, plane1b_half, plane2_half,  4u);
            uint w_quad2 = nvfp4_pack4_e2m1_twice_s8(plane1a_word, plane1b_half, plane2_half,  8u);
            uint w_quad3 = nvfp4_pack4_e2m1_twice_s8(plane1a_word, plane1b_half, plane2_half, 12u);

            uint grp_word_off = (k_half << 3u) + (grp_in_half << 2u);
            int dot_hi = NVFP4_MOE_DOT4_I8(w_quad0, activation_buf.data[act_b0_base + B0_OFF_HI_U32 + grp_word_off + 0u])
                       + NVFP4_MOE_DOT4_I8(w_quad1, activation_buf.data[act_b0_base + B0_OFF_HI_U32 + grp_word_off + 1u])
                       + NVFP4_MOE_DOT4_I8(w_quad2, activation_buf.data[act_b0_base + B0_OFF_HI_U32 + grp_word_off + 2u])
                       + NVFP4_MOE_DOT4_I8(w_quad3, activation_buf.data[act_b0_base + B0_OFF_HI_U32 + grp_word_off + 3u]);
            int dot_lo = NVFP4_MOE_DOT4_I8(w_quad0, activation_buf.data[act_b0_base + B0_OFF_LO_U32 + grp_word_off + 0u])
                       + NVFP4_MOE_DOT4_I8(w_quad1, activation_buf.data[act_b0_base + B0_OFF_LO_U32 + grp_word_off + 1u])
                       + NVFP4_MOE_DOT4_I8(w_quad2, activation_buf.data[act_b0_base + B0_OFF_LO_U32 + grp_word_off + 2u])
                       + NVFP4_MOE_DOT4_I8(w_quad3, activation_buf.data[act_b0_base + B0_OFF_LO_U32 + grp_word_off + 3u]);
            int scaled_band0 = ((dot_hi << 8) + dot_lo) * int(scale_sig4);
            if (scale_sign != 0u) scaled_band0 = -scaled_band0;
            uvec2 val64 = s64_from_i32(scaled_band0);
            int term_exp = scale_eff_exp + act_exp - 152;
            if (has_b1) {
                int b1_dot_hi = NVFP4_MOE_DOT4_I8(w_quad0, activation_buf.data[act_b1_base + B1_OFF_HI_U32 + grp_word_off + 0u])
                              + NVFP4_MOE_DOT4_I8(w_quad1, activation_buf.data[act_b1_base + B1_OFF_HI_U32 + grp_word_off + 1u])
                              + NVFP4_MOE_DOT4_I8(w_quad2, activation_buf.data[act_b1_base + B1_OFF_HI_U32 + grp_word_off + 2u])
                              + NVFP4_MOE_DOT4_I8(w_quad3, activation_buf.data[act_b1_base + B1_OFF_HI_U32 + grp_word_off + 3u]);
                int b1_dot_lo = NVFP4_MOE_DOT4_I8(w_quad0, activation_buf.data[act_b1_base + B1_OFF_LO_U32 + grp_word_off + 0u])
                              + NVFP4_MOE_DOT4_I8(w_quad1, activation_buf.data[act_b1_base + B1_OFF_LO_U32 + grp_word_off + 1u])
                              + NVFP4_MOE_DOT4_I8(w_quad2, activation_buf.data[act_b1_base + B1_OFF_LO_U32 + grp_word_off + 2u])
                              + NVFP4_MOE_DOT4_I8(w_quad3, activation_buf.data[act_b1_base + B1_OFF_LO_U32 + grp_word_off + 3u]);
                int scaled_band1 = ((b1_dot_hi << 8) + b1_dot_lo) * int(scale_sig4);
                if (scale_sign != 0u) scaled_band1 = -scaled_band1;
                val64 = s64_add(s64_shl_small(val64, 8u), s64_from_i32(scaled_band1));
                term_exp -= 8;
            }
            uvec3 next_packed;
            if (sticky_i64_try_merge_signed_fast(acc_packed, val64, term_exp, (val64.x | val64.y) != 0u, next_packed)) {
                acc_packed = sticky_i64_pack_uvec3(sticky_merge_i64(
                    sticky_i64_unpack_any_uvec3(acc_packed),
                    sticky_i64_from_s64_lt48(val64, term_exp)
                ));
            } else {
                acc_packed = next_packed;
            }

            if (has_cold) {
                uint cold_mask32 = activation_buf.data[act_b0_base + B0_OFF_HDR_U32 + 2u + k_half];
                uint cold_mask16 = (cold_mask32 >> (grp_in_half << 4u)) & 0xFFFFu;
                [[dont_unroll]] while (cold_mask16 != 0u) {
                    uint elem = uint(findLSB(cold_mask16));
                    cold_mask16 &= (cold_mask16 - 1u);
                    int w_twice = nvfp4_decode_e2m1_twice(
                        (((plane1a_word >> (elem << 1u)) & 3u) << 2u)
                        | (((plane1b_half >> elem) & 1u) << 1u)
                        | ((plane2_half >> elem) & 1u)
                    );
                    uint col_in_blk = (grp_idx << 4u) + elem;
                    uint raw_pair   = activation_buf.data[act_xt_base + (col_in_blk >> 1u)];
                    uint x_bf16     = (raw_pair >> ((col_in_blk & 1u) << 4u)) & 0xFFFFu;
                    uint x_exp      = (x_bf16 >> 7u) & 0xFFu;
                    uint x_mant     = x_bf16 & 0x7Fu;
                    if (w_twice == 0) {
                        if (x_exp == 0xFFu) {
                            StickyAccI64 cur = sticky_i64_unpack_any_uvec3(acc_packed);
                            cur.flags |= STICKY64_FLAG_NAN;
                            acc_packed = sticky_i64_pack_uvec3(cur);
                        }
                        continue;
                    }
                    if (x_exp == 0u && x_mant == 0u) continue;
                    int w_scaled = w_twice * int(scale_sig4);
                    if (scale_sign != 0u) w_scaled = -w_scaled;
                    uint w_neg = uint(w_scaled < 0);
                    uint w_mag = uint(abs(w_scaled));
                    StickyAccI64 cur = sticky_i64_unpack_any_uvec3(acc_packed);
                    StickyAccI64 cold_term;
                    if (x_exp == 0xFFu) {
                        cold_term = sticky_i64_from_bf16_bits(x_bf16);
                        if (w_neg != 0u && ((cold_term.flags & (STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF)) != 0u)) {
                            cold_term.flags ^= (STICKY64_FLAG_POS_INF | STICKY64_FLAG_NEG_INF);
                        }
                    } else {
                        uint x_sig = (x_exp == 0u) ? x_mant : (0x80u | x_mant);
                        int  x_e2  = (x_exp == 0u) ? -133 : (int(x_exp) - 134);
                        cold_term.mag   = uvec2(w_mag * x_sig, 0u);
                        cold_term.exp2  = (scale_eff_exp - 11) + x_e2;
                        cold_term.flags = (w_neg ^ ((x_bf16 >> 15u) & 1u)) | STICKY64_FLAG_NONZERO;
                    }
                    cur = sticky_merge_i64(cur, cold_term);
                    acc_packed = sticky_i64_pack_uvec3(cur);
                }
            }
        }
    }

    // Reduce across k_half (2 -> 1) and k_slot (num_k_slots -> 1) in LDS (0 SG-size assumptions).
    StickyAccI64 lane_acc = sticky_i64_unpack_any_uvec3(acc_packed);
    if (k_half == 1u) {
        shared_k_slot_acc[k_slot * 16u + row_local] = uvec4(lane_acc.mag.x, lane_acc.mag.y, uint(lane_acc.exp2), lane_acc.flags);
    }
    barrier();
    if (k_half == 0u) {
        uvec4 hi_half = shared_k_slot_acc[k_slot * 16u + row_local];
        lane_acc = sticky_merge_i64(lane_acc, StickyAccI64(hi_half.xy, int(hi_half.z), hi_half.w));
        shared_k_slot_acc[k_slot * 16u + row_local] = uvec4(lane_acc.mag.x, lane_acc.mag.y, uint(lane_acc.exp2), lane_acc.flags);
    }
    barrier();

    if (local_tid < 16u) {
        uvec4 first_slot = shared_k_slot_acc[local_tid];
        StickyAccI64 total = StickyAccI64(first_slot.xy, int(first_slot.z), first_slot.w);
        [[dont_unroll]] for (uint slot_idx = 1u; slot_idx < num_k_slots; ++slot_idx) {
            uvec4 slot_part = shared_k_slot_acc[slot_idx * 16u + local_tid];
            total = sticky_merge_i64(total, StickyAccI64(slot_part.xy, int(slot_part.z), slot_part.w));
        }
        uint out_row = row_tile_idx * 16u + local_tid;
        uint out_u16 = 0u;
        if (out_row < pc.M) {
            uint expert_scale_bits = ((pc.nvfp4_header_flags & NVFP4_FLAG_IS_MOE_3D) != 0u)
                ? primary_weight_buf.data[pc.moe_expert_desc_u32 + expert_id]
                : pc.weight_global_scale_inv_f32_bits;
            total = nvfp4_apply_f32_scale_sticky_i64(total, expert_scale_bits);
            if (has_bias) {
                uint bias_word = bias_buf.data[pc.bias_word_offset + (out_row >> 1u)];
                uint bias_u16  = (bias_word >> ((out_row & 1u) << 4u)) & 0xFFFFu;
                total = sticky_merge_i64(total, sticky_i64_from_bf16_bits(bias_u16));
            }
            out_u16 = nvfp4_sticky_i64_to_bf16_rne(total);
            uint k_log2_ceil = (pc.K <= 1u) ? 0u : uint(findMSB(pc.K - 1u) + 1);
            if (sticky64_interval_needs_cold(total, k_log2_ceil, 0u)) {
                uint wl_idx = atomicAdd(kulisch_buf.data[slot_idx * 64u], 1u);
                uint wl_off = 128u + (wl_idx << 2u);
                kulisch_buf.data[wl_off + 0u] = out_row;
                kulisch_buf.data[wl_off + 1u] = assign_idx;
                kulisch_buf.data[wl_off + 2u] = 1023u;
                kulisch_buf.data[wl_off + 3u] = (total.flags >> STICKY64_ERR_EXP_SHIFT) & STICKY64_EXP_MASK;
            }
        }
        shared_output_bf16[local_tid] = out_u16;
    }
    barrier();

    if (local_tid < 8u) {
        uint pair_idx = row_tile_idx * 8u + local_tid;
        if ((pair_idx << 1u) < pc.M) {
            out_buf.data[(pc.token_offset + assign_idx) * pc.out_row_stride_u32 + pair_idx] =
                (shared_output_bf16[local_tid << 1u] & 0xFFFFu)
                | ((shared_output_bf16[(local_tid << 1u) + 1u] & 0xFFFFu) << 16u);
        }
    }
}
