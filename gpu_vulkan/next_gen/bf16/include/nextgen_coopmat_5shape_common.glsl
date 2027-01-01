// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//
// Canonical Single-Definition 5-Shape Tier A Cooperative Matrix Subgrid & L2 Swizzle Header
//   Used by: gpu_vulkan/next_gen/{bf16,fp16,fp32,fp8,int8,gptq_int4,nvfp4}/tier_a_coopmat/**
//   Calls:   nextgen_spec_and_abi_common.glsl
//   Proofs:  proofs/BitLock/VulkanPortableRuntime.lean (`vulkan_spec_const_dynamic_sizing_and_soa_exact`),
//            proofs/BitLock/PrefillMathProofs.lean (`group_m_swizzle_in_bounds_and_left_inverse`)
//   Architecture (Core Rules 2, 4, 16):
//     - Dynamically derives all sub-tile counts across all 5 `INT8_PRIORITY` shapes:
//       `(16,16,32)`, `(16,16,16)`, `(8,16,32)`, `(8,8,32)`, `(8,16,16)` x `SG in {16, 32, 64}`.
//     - Constant-folded via `OpSpecConstantOp` / driver specialization (`0` `#if`, `0 OpUDiv`).
#ifndef NEXTGEN_COOPMAT_5SHAPE_COMMON_GLSL
#define NEXTGEN_COOPMAT_5SHAPE_COMMON_GLSL

#include "nextgen_spec_and_abi_common.glsl"

// Canonical sub-tile counts for a logical 16 x 16 output tile across all 5 INT8_PRIORITY shapes.
const uint COOPMAT_M_SUBTILES          = (SPEC_CM_M == 8u) ? 2u : 1u;
const uint COOPMAT_N_SUBTILES          = (SPEC_CM_N == 8u) ? 2u : 1u;
const uint COOPMAT_TOTAL_SUBTILES_16X16 = COOPMAT_M_SUBTILES * COOPMAT_N_SUBTILES;
const uint COOPMAT_N_SUBTILES_SHIFT    = (SPEC_CM_N == 8u) ? 1u : 0u;
const uint COOPMAT_N_SUBTILES_MASK     = COOPMAT_N_SUBTILES - 1u;

// K-dimension step counts & packed 4xINT8 word stride per K-step (`K=16 -> 4 words`, `K=32 -> 8 words`).
const uint COOPMAT_K_STEP_WORDS        = SPEC_CM_K >> 2u;
const uint COOPMAT_K_STEPS_PER_HALF32  = (SPEC_CM_K == 32u) ? 1u : 2u;
const uint COOPMAT_K_STEPS_PER_BLK64   = (SPEC_CM_K == 32u) ? 2u : 4u;

// Subgroup-dependent accumulator element count & SG=16 32-lane virtual sweep factor.
const uint COOPMAT_SG_SHIFT            = (SPEC_SG_SIZE == 64u) ? 6u : ((SPEC_SG_SIZE == 32u) ? 5u : 4u);
const uint COOPMAT_ELEMS_PER_SUBTILE   = (SPEC_CM_M * SPEC_CM_N) >> COOPMAT_SG_SHIFT;
const uint COOPMAT_SG16_SWEEP_COUNT    = (SPEC_SG_SIZE == 16u) ? 2u : 1u;

// Power-of-two sub-tile count for an arbitrary logical tile extent (8, 16, 32, 64, 128) along `cm_dim`.
uint coopmat_subtiles_for_extent(uint logical_extent, uint cm_dim) {
    return logical_extent >> uint(findLSB(cm_dim));
}

// Decompose a flat sub-tile index in `0 .. COOPMAT_TOTAL_SUBTILES_16X16 - 1` into `(m_sub, n_sub)` (0 OpUDiv).
uint coopmat_subtile_m_index_16x16(uint flat_subtile_idx) {
    return flat_subtile_idx >> COOPMAT_N_SUBTILES_SHIFT;
}

uint coopmat_subtile_n_index_16x16(uint flat_subtile_idx) {
    return flat_subtile_idx & COOPMAT_N_SUBTILES_MASK;
}

// Zero-OpUDiv `GROUP_M` vertical workgroup swizzle (for `group_m_shift in {2u (GROUP_M=4), 3u (GROUP_M=8)}`).
// Grid layout: `(1u << group_m_shift, num_n_tiles, ceil(num_m_tiles / (1u << group_m_shift)))`.
// Backed by Lean 4 theorems `group_m_swizzle_in_bounds_and_left_inverse` & `group_m_swizzle_right_inverse`.
uint coopmat_swizzled_m_tile_id(uint group_m_shift) {
    return (gl_WorkGroupID.z << group_m_shift) + gl_WorkGroupID.x;
}

#endif // NEXTGEN_COOPMAT_5SHAPE_COMMON_GLSL
