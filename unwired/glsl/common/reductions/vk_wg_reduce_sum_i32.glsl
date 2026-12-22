// SPDX-License-Identifier: Apache-2.0
// Rescued unwired helper (`A15-011`, originally in `gpu_vulkan/common/subgroup_ops.glsl:46-73`).
// Two-level workgroup-wide exact signed i32 sum across all invocations (S in {8,16,32,64,128}).
//
// Requires: `shared int s_sg_red_i32[...]` (declared in `gpu_vulkan/common/subgroup_ops.glsl`),
//           `GL_KHR_shader_subgroup_basic`, `GL_KHR_shader_subgroup_arithmetic`.
// Note:     0 OpTypeFloat, 0 OpUDiv/OpUMod, 0 OpCapability Int64.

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
