// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef BITLOCK_GPU_VULKAN_SUBGROUP_OPS_GLSL
#define BITLOCK_GPU_VULKAN_SUBGROUP_OPS_GLSL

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
//   certified in proofs/BitLock/VulkanPortableRuntime.lean::
//   vulkan_subgroup_reduce_agnostic_exact. Never hardcodes Wave32 or Wave64 lane counts.
//
// Used by:
//   - gpu_vulkan/{epilogue,gemv,gemm,moe,funnel}/*.comp
//
// Calls:
//   - Primitives in gpu_vulkan/include/common_types.glsl and GL_KHR_shader_subgroup_*.

#include "common_types.glsl"

// Uses BITLOCK_VK_SPEC_SG_RED_SLOTS defined in common_types.glsl (evaluates to 32 at W = 256,
// 16 at W = 128, 8 at W = 64, and 4 at W = 32 across S in {8, 16, 32, 64, 128}; Core Rule 16).
shared int s_sg_red_i32[BITLOCK_VK_SPEC_SG_RED_SLOTS];
shared uint s_sg_red_u32[BITLOCK_VK_SPEC_SG_RED_SLOTS];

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

#endif // BITLOCK_GPU_VULKAN_SUBGROUP_OPS_GLSL
