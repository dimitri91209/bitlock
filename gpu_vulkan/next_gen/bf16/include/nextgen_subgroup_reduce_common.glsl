// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//
// Canonical Single-Definition Subgroup-Agnostic (`SG in {8, 16, 32, 64}`) Reduction & Ballot Helpers
//   Used by: gpu_vulkan/next_gen/{bf16,fp16,fp32,fp8,int8,gptq_int4,nvfp4}/**
//   Calls:   nextgen_spec_and_abi_common.glsl, GL_KHR_shader_subgroup_{basic,arithmetic,ballot,shuffle}
//   Proofs:  proofs/BitLock/VulkanPortableRuntime.lean (`vulkan_spec_const_dynamic_sizing_and_soa_exact`)
//   Architecture (Core Rules 2, 4, 16):
//     - Zero `#if` / `#ifdef` branching on `SPEC_SG_SIZE` or `SPEC_LOCAL_SIZE_X`.
//     - Every `subgroupShuffleXor` stride is guarded by `SPEC_SG_SIZE >= (2 * stride)` so Wave8/Wave16
//       hardware never executes out-of-bounds lane shuffles.
//     - Zero hidden `shared` memory declarations (caller-owned scratch for cross-subgroup fallback).
#ifndef NEXTGEN_SUBGROUP_REDUCE_COMMON_GLSL
#define NEXTGEN_SUBGROUP_REDUCE_COMMON_GLSL

#include "nextgen_spec_and_abi_common.glsl"

// Compile-time constant-folded log2(SPEC_SG_SIZE) across SG in {8, 16, 32, 64}.
uint nextgen_spec_sg_shift() {
    return (SPEC_SG_SIZE == 64u) ? 6u : ((SPEC_SG_SIZE == 32u) ? 5u : ((SPEC_SG_SIZE == 16u) ? 4u : 3u));
}

// Compile-time constant-folded subgroup count per workgroup (`SPEC_LOCAL_SIZE_X / SPEC_SG_SIZE`).
uint nextgen_spec_num_subgroups() {
    return SPEC_LOCAL_SIZE_X >> nextgen_spec_sg_shift();
}

// Low 32-bit ballot mask of lanes within the subgroup where `predicate_val != 0u`.
// Requires `#extension GL_KHR_shader_subgroup_ballot : require` in the including shader.
uint subgroup_or_low32_u32(uint predicate_val) {
    return subgroupBallot(predicate_val != 0u).x;
}

// Portable 0-LUT, 0-OpUDiv index of the `target_rank`-th set bit (0-based) in `bitmask`.
// Returns 32u if fewer than `target_rank + 1u` bits are set.
uint nth_set_bit_index_u32(uint bitmask, uint target_rank) {
    uint remaining = bitmask;
    uint seen      = 0u;
    [[dont_unroll]] while (remaining != 0u) {
        uint bit_idx = uint(findLSB(remaining));
        if (seen == target_rank) {
            return bit_idx;
        }
        remaining &= (remaining - 1u);
        seen += 1u;
    }
    return 32u;
}

// Pack four consecutive lanes' low 8 bits into one u32 on lanes `(lane & 3u) == 0u`.
// Valid across all `SG in {8, 16, 32, 64}` (`lane ^ {1,2,3}` stays inside the same 4-lane quad).
uint pack_four_lanes_u8_to_u32(uint lane_byte) {
    uint byte0 = lane_byte & 0xFFu;
    uint byte1 = subgroupShuffleXor(byte0, 1u);
    uint byte2 = subgroupShuffleXor(byte0, 2u);
    uint byte3 = subgroupShuffleXor(byte0, 3u);
    return byte0 | (byte1 << 8u) | (byte2 << 16u) | (byte3 << 24u);
}

// Subgroup-local XOR butterfly sum across `active_width` contiguous power-of-two lanes (`<= SPEC_SG_SIZE`).
int subgroup_butterfly_sum_i32(int value, uint active_width) {
    int sum = value;
    if (active_width >= 2u)                                                            sum += subgroupShuffleXor(sum, 1u);
    if (active_width >= 4u)                                                            sum += subgroupShuffleXor(sum, 2u);
    if (active_width >= 8u)                                                            sum += subgroupShuffleXor(sum, 4u);
    if (active_width >= 16u && SPEC_SG_SIZE >= 16u && gl_SubgroupSize >= 16u)          sum += subgroupShuffleXor(sum, 8u);
    if (active_width >= 32u && SPEC_SG_SIZE >= 32u && gl_SubgroupSize >= 32u)          sum += subgroupShuffleXor(sum, 16u);
    if (active_width >= 64u && SPEC_SG_SIZE >= 64u && gl_SubgroupSize >= 64u)          sum += subgroupShuffleXor(sum, 32u);
    return sum;
}

// Subgroup-local XOR butterfly maximum across `active_width` contiguous power-of-two lanes (`<= SPEC_SG_SIZE`).
int subgroup_butterfly_max_i32(int value, uint active_width) {
    int acc = value;
    if (active_width >= 2u)                                                            acc = max(acc, subgroupShuffleXor(acc, 1u));
    if (active_width >= 4u)                                                            acc = max(acc, subgroupShuffleXor(acc, 2u));
    if (active_width >= 8u)                                                            acc = max(acc, subgroupShuffleXor(acc, 4u));
    if (active_width >= 16u && SPEC_SG_SIZE >= 16u && gl_SubgroupSize >= 16u)          acc = max(acc, subgroupShuffleXor(acc, 8u));
    if (active_width >= 32u && SPEC_SG_SIZE >= 32u && gl_SubgroupSize >= 32u)          acc = max(acc, subgroupShuffleXor(acc, 16u));
    if (active_width >= 64u && SPEC_SG_SIZE >= 64u && gl_SubgroupSize >= 64u)          acc = max(acc, subgroupShuffleXor(acc, 32u));
    return acc;
}

// Define a row-contiguous i32 reduction helper backed by a caller-owned `shared int` scratch array
// (used only when `threads_per_row > SPEC_SG_SIZE`, e.g., `local_size_x = 256, SG = 8` -> 2 subgroups/row).
// Zero LDS traffic and zero `barrier()` when `threads_per_row <= SPEC_SG_SIZE` (`SG in {16, 32, 64}`).
#define NEXTGEN_DEFINE_REDUCE_CONTIGUOUS_ROW_I32(FN_NAME, SHARED_RED_ARRAY)                           \
int FN_NAME(int val, uint row_local, uint col_worker, uint threads_per_row, uint red_slot_off) {      \
    int sum = subgroup_butterfly_sum_i32(val, min(threads_per_row, SPEC_SG_SIZE));                    \
    if (threads_per_row > SPEC_SG_SIZE) {                                                             \
        uint sg_in_row = col_worker >> nextgen_spec_sg_shift();                                       \
        uint sg_mask   = SPEC_SG_SIZE - 1u;                                                           \
        if ((col_worker & sg_mask) == 0u) {                                                           \
            SHARED_RED_ARRAY[red_slot_off + (row_local << 1u) + sg_in_row] = sum;                     \
        }                                                                                             \
        barrier();                                                                                    \
        if (col_worker == 0u) {                                                                       \
            sum = SHARED_RED_ARRAY[red_slot_off + (row_local << 1u)]                                  \
                + SHARED_RED_ARRAY[red_slot_off + (row_local << 1u) + 1u];                            \
        }                                                                                             \
    }                                                                                                 \
    return sum;                                                                                       \
}

#endif // NEXTGEN_SUBGROUP_REDUCE_COMMON_GLSL
