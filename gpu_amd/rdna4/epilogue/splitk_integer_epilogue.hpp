// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/epilogue/splitk_integer_epilogue.hpp — Stage 4 (RDNA 4 Wave32): Coalesced Split-K
// Reduction & Typed Round-to-Nearest-Even Output Epilogue Kernels.
//
// What this module computes:
//   Exports the four AMD RDNA 4 (gfx1201, gfx1200) Split-K partial-sum reduction and typed output
//   epilogue entrypoints (lsi4_splitk_reduce_epilogue, lsi4_epilogue_f32_to_out,
//   lsi4_splitk_reduce_sticky_epilogue, lsi4_splitk_reduce_sticky_fp32_epilogue).
//
// Why its math is exact:
//   Merging StickySplitKPartI64 (non-FP32) and StickySplitKPartU128 (FP32) slices in ascending
//   partition order preserves the exact sticky bit across arbitrary Split-K counts before one
//   ties-to-even IEEE-754 conversion to BF16, FP16, or FP32 via 32-bit v_perm_b32(0x07060302).
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Launched by engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/linear_executor.rs.
//
// Calls:
//   - splitk_reduce_epilogue_common, epilogue_f32_to_out_common, and
//     splitk_reduce_sticky_epilogue_common in gpu_amd/include/splitk_epilogue_common.hpp.

#include "../common/fp32_u128_epilogue.hpp"
#include "../../include/splitk_epilogue_common.hpp"

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_splitk_reduce_epilogue.
// Calls: splitk_reduce_epilogue_common.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_splitk_reduce_epilogue(
    const f32* __restrict__ c_part_f32,
    const u32* __restrict__ mc_plan_u32,
    const u32* __restrict__ bias_u32,
    u32* __restrict__ out_u32,
    f32 tot_post,
    u32 M,
    u32 N,
    u32 split_k,
    u32 dtypes_packed,
    u32 call_flags
) {
    splitk_reduce_epilogue_common(
        c_part_f32, mc_plan_u32, bias_u32, out_u32, tot_post, M, N, split_k, dtypes_packed, call_flags);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_epilogue_f32_to_out.
// Calls: epilogue_f32_to_out_common.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_epilogue_f32_to_out(
    const f32* __restrict__ c_acc,
    const u32* __restrict__ bias_u32,
    u32* __restrict__ out_u32,
    f32 post_scale_f32,
    u32 M,
    u32 N,
    u32 bias_dtype,
    u32 out_dtype,
    u32 c_is_row_major
) {
    epilogue_f32_to_out_common(
        c_acc, bias_u32, out_u32, post_scale_f32, M, N, bias_dtype, out_dtype, c_is_row_major);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_splitk_reduce_sticky_epilogue.
// Calls: splitk_reduce_sticky_epilogue_common<false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_splitk_reduce_sticky_epilogue(
    const void* __restrict__ c_part_raw,
    const u32* __restrict__ mc_plan_u32,
    const u32* __restrict__ x_nat_raw_u32,
    const f32* __restrict__ x_h64_f32,
    const u32* __restrict__ bias_u32,
    u32* __restrict__ out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 split_k,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride
) {
    splitk_reduce_sticky_epilogue_common<false>(
        c_part_raw, mc_plan_u32, x_nat_raw_u32, x_h64_f32, bias_u32, out_u32,
        ps_sig32, ps_exp_flags, M, N, K, split_k, dtypes_packed, call_flags, out_row_stride);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_splitk_reduce_sticky_fp32_epilogue.
// Calls: splitk_reduce_sticky_epilogue_common<true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_splitk_reduce_sticky_fp32_epilogue(
    const void* __restrict__ c_part_raw,
    const u32* __restrict__ mc_plan_u32,
    const u32* __restrict__ x_nat_raw_u32,
    const f32* __restrict__ x_h64_f32,
    const u32* __restrict__ bias_u32,
    u32* __restrict__ out_u32,
    u32 ps_sig32,
    u32 ps_exp_flags,
    u32 M,
    u32 N,
    u32 K,
    u32 split_k,
    u32 dtypes_packed,
    u32 call_flags,
    u32 out_row_stride
) {
    splitk_reduce_sticky_epilogue_common<true>(
        c_part_raw, mc_plan_u32, x_nat_raw_u32, x_h64_f32, bias_u32, out_u32,
        ps_sig32, ps_exp_flags, M, N, K, split_k, dtypes_packed, call_flags, out_row_stride);
}
