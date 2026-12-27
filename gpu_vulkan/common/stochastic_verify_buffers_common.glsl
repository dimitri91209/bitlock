// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef BITLOCK_GPU_VULKAN_STOCHASTIC_VERIFY_BUFFERS_COMMON_GLSL
#define BITLOCK_GPU_VULKAN_STOCHASTIC_VERIFY_BUFFERS_COMMON_GLSL

// gpu_vulkan/common/stochastic_verify_buffers_common.glsl — Single-Definition Shared LDS,
// EOS Check, Commit-Only History Update & Coalesced CDF Tile-Walk for Stochastic Verify Shaders.
//
// What this header defines (0 `OpTypeFloat`, 0 `OpCapability Int64`, 0 `subgroupShuffle`, 0 `u128`):
//   - Dynamic `SpecId 5` workgroup-sized shared scratch (`shared_subgroup_sum`,
//     `shared_winning_tile_weights[BITLOCK_VK_SPEC_LOCAL_SIZE_X]`, `shared_tile_sum_or_winner`).
//   - `is_eos_token(...)`: multi-EOS check against `SamplingControlBlock.eos_token_ids[0..eos_count]`.
//   - `commit_token_history(...)`: commit-only update of `seen_token_bitmap`, optional permuted
//     `seen_row_bitmap` via `inv_fiber_perm`, and `recent_counts` (guarded by `SCTRL_FLAG_HAS_FREQ_PENALTY`).
//   - `verify_cdf_reduce_and_pick_tile(...)`: workgroup-parallel `subgroupAdd` tile-sum +
//     `lid`-ordered winning-tile CDF scan (`100%` subgroup-topology invariant).
//
// Precondition (declared by the including verify `.comp` shader prior to `#include`):
//   - `recent_counts` (`binding = 2`), `inv_fiber_perm` (`binding = 3`), `spec_buf` (`binding = 4`),
//     plus `#include "stochastic_verify_common.glsl"` and `BITLOCK_VK_DECLARE_LOCAL_SIZE_1D()`.
//
// Used by:
//   - `gpu_vulkan/backbone/spec_verify_reject_and_kv_rollback.comp`
//   - `gpu_vulkan/backbone/spec_verify_reject_and_kv_rollback_tree.comp`
//
// Calls:
//   - `gpu_vulkan/common/stochastic_verify_common.glsl` (constants)

shared uint shared_subgroup_sum[BITLOCK_VK_SPEC_SG_RED_SLOTS];
shared uint shared_winning_tile_weights[BITLOCK_VK_SPEC_LOCAL_SIZE_X];
shared uint shared_tile_sum_or_winner;

bool is_eos_token(uint token_id, uint ctrl_base, uint eos_count) {
    uint clamped_count = min(eos_count, SCTRL_MAX_DEVICE_EOS_IDS);
    [[dont_unroll]]
    for (uint eos_idx = 0u; eos_idx < clamped_count; ++eos_idx) {
        if (spec_buf.data[ctrl_base + SCTRL_OFF_EOS_IDS_BASE + eos_idx] == token_id) {
            return true;
        }
    }
    return false;
}

void commit_token_history(
    uint token_id,
    uint vocab_size,
    uint ctrl_flags,
    uint seen_tok_bitmap_off,
    uint seen_row_bitmap_off
) {
    if (token_id >= vocab_size) return;
    spec_buf.data[seen_tok_bitmap_off + (token_id >> 5u)] |= (1u << (token_id & 31u));
    if (seen_row_bitmap_off != seen_tok_bitmap_off) {
        uint physical_row = inv_fiber_perm.data[token_id];
        if (physical_row < vocab_size) {
            spec_buf.data[seen_row_bitmap_off + (physical_row >> 5u)] |= (1u << (physical_row & 31u));
        }
    }
    if ((ctrl_flags & SCTRL_FLAG_HAS_FREQ_PENALTY) != 0u) {
        recent_counts.data[token_id] += 1u;
    }
}

// Workgroup-parallel tile reduction + `lid`-ordered winning-tile CDF scan.
// Returns `true` and sets `picked_tok` when the winning tile is reached; otherwise accumulates
// `tile_sum` into `running_cum` and returns `false`.
bool verify_cdf_reduce_and_pick_tile(
    uint weight_q30,
    uint tile_base,
    uint vocab_size,
    uint wg_size,
    uint lid,
    uint threshold_u32,
    uint fallback_tok,
    inout uint running_cum,
    out uint picked_tok
) {
    uint sg_tile_sum = subgroupAdd(weight_q30);
    if (subgroupElect()) {
        shared_subgroup_sum[gl_SubgroupID] = sg_tile_sum;
    }
    barrier();
    if (lid == 0u) {
        uint tile_sum = 0u;
        [[dont_unroll]]
        for (uint sg_idx = 0u; sg_idx < gl_NumSubgroups; ++sg_idx) {
            tile_sum += shared_subgroup_sum[sg_idx];
        }
        shared_tile_sum_or_winner = tile_sum;
    }
    barrier();

    uint tile_sum = shared_tile_sum_or_winner;
    if (running_cum + tile_sum > threshold_u32) {
        shared_winning_tile_weights[lid] = weight_q30;
        barrier();
        if (lid == 0u) {
            uint walk_cum = running_cum;
            uint tile_limit = min(wg_size, vocab_size - tile_base);
            uint winner = fallback_tok;
            [[dont_unroll]]
            for (uint lane_idx = 0u; lane_idx < tile_limit; ++lane_idx) {
                uint lane_weight = shared_winning_tile_weights[lane_idx];
                if (lane_weight > 0u) {
                    winner = tile_base + lane_idx;
                    walk_cum += lane_weight;
                    if (walk_cum > threshold_u32) {
                        break;
                    }
                }
            }
            shared_tile_sum_or_winner = winner;
        }
        barrier();
        picked_tok = shared_tile_sum_or_winner;
        return true;
    }
    running_cum += tile_sum;
    picked_tok = fallback_tok;
    return false;
}

#endif // BITLOCK_GPU_VULKAN_STOCHASTIC_VERIFY_BUFFERS_COMMON_GLSL
