// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_SUBGROUP_OPS_GLSL
#define LSI4_GPU_VULKAN_SUBGROUP_OPS_GLSL

// gpu_vulkan/common/subgroup_ops.glsl — Subgroup-Size-Agnostic (8 / 16 / 32 / 64 / 128)
// Butterfly, Ballot, Inclusive Scan & Two-Level Workgroup Reduction Primitives.
//
// Required extensions in caller .comp (before #include):
//   #extension GL_KHR_shader_subgroup_basic      : require
//   #extension GL_KHR_shader_subgroup_arithmetic : require
//   #extension GL_KHR_shader_subgroup_shuffle    : require
//   #extension GL_KHR_shader_subgroup_ballot     : require
//
// What this module computes:
//   Implements exact two-level subgroup + shared-memory reductions for every power-of-two Vulkan
//   subgroup size S in {8, 16, 32, 64, 128} and workgroup size W in {64, 128, 256}, formally
//   certified in proofs/LosslessSparseInt4/VulkanPortableRuntime.lean::
//   vulkan_subgroup_reduce_agnostic_exact. Never hardcodes Wave32 or Wave64 lane counts.
//
// Used by:
//   - gpu_vulkan/{epilogue,gemv,gemm,moe,funnel}/*.comp
//
// Calls:
//   - Primitives in gpu_vulkan/include/common_types.glsl and GL_KHR_shader_subgroup_*.

#include "common_types.glsl"

// Upper bound on both specialized/unpinned subgroup count (LSI4_VK_SPEC_NUM_SUBGROUPS =
// LSI4_VK_SPEC_LOCAL_SIZE_X / LSI4_VK_SPEC_SUBGROUP_SIZE for S in {8, 16, 32, 64, 128}) and
// 32-lane virtual-wave slots (LSI4_VK_SPEC_K_SPLITS = LSI4_VK_SPEC_LOCAL_SIZE_X >> 5u);
// evaluates to 32 at W = 256, 16 at W = 128, and 8 at W = 64 (Core Rule 16).
const uint LSI4_VK_SPEC_SG_RED_SLOTS =
    (LSI4_VK_SPEC_SUBGROUP_SIZE < 8u)
        ? LSI4_VK_SPEC_NUM_SUBGROUPS
        : (LSI4_VK_SPEC_LOCAL_SIZE_X >> 3u);
shared int s_sg_red_i32[LSI4_VK_SPEC_SG_RED_SLOTS];
shared uint s_sg_red_u32[LSI4_VK_SPEC_SG_RED_SLOTS];

bool vk_subgroup_any(bool cond) {
    return any(notEqual(subgroupBallot(cond), uvec4(0u)));
}

uint vk_subgroup_ballot_count(bool cond) {
    return subgroupBallotBitCount(subgroupBallot(cond));
}

uint vk_subgroup_ballot_exclusive_count(bool cond) {
    return subgroupBallotExclusiveBitCount(subgroupBallot(cond));
}

// Two-level workgroup-wide exact signed i32 sum across all invocations (S in {8,16,32,64,128}).
int vk_wg_reduce_sum_i32(int val, uint lid) {
    int sg_sum = subgroupAdd(val);
    uint sg_id = gl_SubgroupID;
    uint sg_cnt = gl_NumSubgroups;
    if (subgroupElect()) {
        s_sg_red_i32[sg_id] = sg_sum;
    }
    barrier();
    int total = 0;
    if (lid < sg_cnt) {
        total = s_sg_red_i32[lid];
    }
    if (sg_cnt <= gl_SubgroupSize) {
        total = subgroupAdd(total);
        if (lid == 0u) {
            s_sg_red_i32[0] = total;
        }
    } else if (lid == 0u) {
        int acc = 0;
        for (uint i = 0u; i < sg_cnt; ++i) {
            acc += s_sg_red_i32[i];
        }
        s_sg_red_i32[0] = acc;
    }
    barrier();
    return s_sg_red_i32[0];
}

// Two-level workgroup-wide exact unsigned u32 max across all invocations (S in {8,16,32,64,128}).
uint vk_wg_reduce_max_u32(uint val, uint lid) {
    uint sg_max = subgroupMax(val);
    uint sg_id = gl_SubgroupID;
    uint sg_cnt = gl_NumSubgroups;
    if (subgroupElect()) {
        s_sg_red_u32[sg_id] = sg_max;
    }
    barrier();
    if (lid == 0u) {
        uint best = 0u;
        for (uint i = 0u; i < sg_cnt; ++i) {
            best = max(best, s_sg_red_u32[i]);
        }
        s_sg_red_u32[0] = best;
    }
    barrier();
    return s_sg_red_u32[0];
}

// Two-level workgroup-wide exact unsigned u32 bitwise-OR across all invocations.
uint vk_wg_reduce_or_u32(uint val, uint lid) {
    uint sg_or = subgroupOr(val);
    uint sg_id = gl_SubgroupID;
    uint sg_cnt = gl_NumSubgroups;
    if (subgroupElect()) {
        s_sg_red_u32[sg_id] = sg_or;
    }
    barrier();
    if (lid == 0u) {
        uint acc = 0u;
        for (uint i = 0u; i < sg_cnt; ++i) {
            acc |= s_sg_red_u32[i];
        }
        s_sg_red_u32[0] = acc;
    }
    barrier();
    return s_sg_red_u32[0];
}

// Two-level workgroup-wide exact unsigned u32 inclusive prefix sum (S in {8,16,32,64,128}).
uint vk_wg_inclusive_scan_u32(uint val, uint lid) {
    uint sg_inc = subgroupInclusiveAdd(val);
    uint sg_id = gl_SubgroupID;
    uint sg_cnt = gl_NumSubgroups;
    if (gl_SubgroupInvocationID == gl_SubgroupSize - 1u) {
        s_sg_red_u32[sg_id] = sg_inc;
    }
    barrier();
    if (lid == 0u) {
        uint run = 0u;
        for (uint i = 0u; i < sg_cnt; ++i) {
            uint cur = s_sg_red_u32[i];
            s_sg_red_u32[i] = run;
            run += cur;
        }
    }
    barrier();
    return sg_inc + s_sg_red_u32[sg_id];
}

#endif // LSI4_GPU_VULKAN_SUBGROUP_OPS_GLSL
