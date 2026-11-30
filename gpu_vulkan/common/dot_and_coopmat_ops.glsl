// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_DOT_AND_COOPMAT_OPS_GLSL
#define LSI4_GPU_VULKAN_DOT_AND_COOPMAT_OPS_GLSL

// gpu_vulkan/common/dot_and_coopmat_ops.glsl — 3-Tier Cross-Vendor Packed Integer Dot Product
// (Tier B GL_EXT_integer_dot_product OpSDot/OpSUDot/OpUDot & Tier C Pure-Integer SWAR Fallback)
// and Dynamic (M, N, K) Cooperative-Matrix Tiling Helpers (Tier A VK_KHR_cooperative_matrix).
//
// What this module computes:
//   1. Tier B hardware 4x8-bit packed dot products (`dotPacked4x8EXT`, SPIR-V OpSDot/OpSUDot/OpUDot)
//      and bit-identical Tier C pure-u32/i32 fallback (`vk_dot4_{ss,su,us,uu}_i32`, `vk_dot8_iu4_*`)
//      formally certified in VulkanPortableRuntime.lean::vulkan_opsdot_eq_vdot4_exact.
//   2. Dynamic cooperative-matrix tile-count helpers (`vk_coopmat_m_tiles`, `vk_coopmat_k_tiles`)
//      for M_c in {8, 16} and K_c in {8, 16, 32, 64} dividing [16 x 64] V3LT tiles bijectively,
//      formally certified in VulkanPortableRuntime.lean::vulkan_coopmat_mnk_tiling_bijection.
//
// Used by:
//   - gpu_vulkan/{gemv,gemm,moe,funnel}/*.comp
//
// Calls:
//   - Primitives in gpu_vulkan/include/common_types.glsl (and GL_EXT_integer_dot_product when
//     LSI4_VK_USE_INT_DOT == 1).

#include "common_types.glsl"

#ifndef LSI4_VK_USE_INT_DOT
#define LSI4_VK_USE_INT_DOT 0
#endif

// ============================================================================
// 1. Packed 4x8-Bit Integer Dot Products (Tier B OpSDot/OpSUDot/OpUDot & Tier C SWAR)
// ============================================================================

int vk_dot4_ss_i32(uint a_packed, uint b_packed, int acc) {
#if LSI4_VK_USE_INT_DOT == 1
    return dotPacked4x8EXT(int(a_packed), int(b_packed)) + acc;
#else
    int a0 = bitfieldExtract(int(a_packed), 0, 8);
    int a1 = bitfieldExtract(int(a_packed), 8, 8);
    int a2 = bitfieldExtract(int(a_packed), 16, 8);
    int a3 = bitfieldExtract(int(a_packed), 24, 8);
    int b0 = bitfieldExtract(int(b_packed), 0, 8);
    int b1 = bitfieldExtract(int(b_packed), 8, 8);
    int b2 = bitfieldExtract(int(b_packed), 16, 8);
    int b3 = bitfieldExtract(int(b_packed), 24, 8);
    return acc + (a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3);
#endif
}

int vk_dot4_su_i32(uint a_signed_packed, uint b_unsigned_packed, int acc) {
#if LSI4_VK_USE_INT_DOT == 1
    return dotPacked4x8EXT(int(a_signed_packed), b_unsigned_packed) + acc;
#else
    int a0 = bitfieldExtract(int(a_signed_packed), 0, 8);
    int a1 = bitfieldExtract(int(a_signed_packed), 8, 8);
    int a2 = bitfieldExtract(int(a_signed_packed), 16, 8);
    int a3 = bitfieldExtract(int(a_signed_packed), 24, 8);
    int b0 = int(b_unsigned_packed & 0xFFu);
    int b1 = int((b_unsigned_packed >> 8u) & 0xFFu);
    int b2 = int((b_unsigned_packed >> 16u) & 0xFFu);
    int b3 = int((b_unsigned_packed >> 24u) & 0xFFu);
    return acc + (a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3);
#endif
}

int vk_dot4_us_i32(uint a_unsigned_packed, uint b_signed_packed, int acc) {
    return vk_dot4_su_i32(b_signed_packed, a_unsigned_packed, acc);
}

int vk_dot4_uu_i32(uint a_packed, uint b_packed, int acc) {
#if LSI4_VK_USE_INT_DOT == 1
    return int(dotPacked4x8EXT(a_packed, b_packed)) + acc;
#else
    uint a0 = a_packed & 0xFFu;
    uint a1 = (a_packed >> 8u) & 0xFFu;
    uint a2 = (a_packed >> 16u) & 0xFFu;
    uint a3 = (a_packed >> 24u) & 0xFFu;
    uint b0 = b_packed & 0xFFu;
    uint b1 = (b_packed >> 8u) & 0xFFu;
    uint b2 = (b_packed >> 16u) & 0xFFu;
    uint b3 = (b_packed >> 24u) & 0xFFu;
    return acc + int(a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3);
#endif
}

// ============================================================================
// 2. Packed 8x4-Bit Integer Dot Products (Unpacked to 2x 4x8-Bit OpSDot/SWAR)
// ============================================================================

uint vk_unpack_lo4_signed_to_i8x4(uint nibs8) {
    uint lo4 = nibs8 & 0x0F0F0F0Fu;
    return lo4 | ((lo4 & 0x08080808u) * 0x1Eu);
}

uint vk_unpack_hi4_signed_to_i8x4(uint nibs8) {
    uint hi4 = (nibs8 >> 4u) & 0x0F0F0F0Fu;
    return hi4 | ((hi4 & 0x08080808u) * 0x1Eu);
}

int vk_dot8_iu4_ss_i32(uint a_nibs8, uint b_nibs8, int acc) {
    int d = vk_dot4_ss_i32(vk_unpack_lo4_signed_to_i8x4(a_nibs8), vk_unpack_lo4_signed_to_i8x4(b_nibs8), acc);
    return vk_dot4_ss_i32(vk_unpack_hi4_signed_to_i8x4(a_nibs8), vk_unpack_hi4_signed_to_i8x4(b_nibs8), d);
}

int vk_dot8_iu4_su_i32(uint a_signed_nibs8, uint b_unsigned_nibs8, int acc) {
    int d = vk_dot4_su_i32(vk_unpack_lo4_signed_to_i8x4(a_signed_nibs8), b_unsigned_nibs8 & 0x0F0F0F0Fu, acc);
    return vk_dot4_su_i32(vk_unpack_hi4_signed_to_i8x4(a_signed_nibs8), (b_unsigned_nibs8 >> 4u) & 0x0F0F0F0Fu, d);
}

int vk_dot8_iu4_uu_i32(uint a_unsigned_nibs8, uint b_unsigned_nibs8, int acc) {
    int d = vk_dot4_uu_i32(a_unsigned_nibs8 & 0x0F0F0F0Fu, b_unsigned_nibs8 & 0x0F0F0F0Fu, acc);
    return vk_dot4_uu_i32((a_unsigned_nibs8 >> 4u) & 0x0F0F0F0Fu, (b_unsigned_nibs8 >> 4u) & 0x0F0F0F0Fu, d);
}

// ============================================================================
// 3. Dynamic Cooperative-Matrix [16 x 64] V3LT Tiling Helpers (Tier A)
// ============================================================================

uint vk_coopmat_v3lt_m_tiles(uint cm_m) {
    return (cm_m == 8u) ? 2u : 1u;
}

uint vk_coopmat_v3lt_k_tiles(uint cm_k) {
    if (cm_k == 64u) return 1u;
    if (cm_k == 32u) return 2u;
    if (cm_k == 16u) return 4u;
    return 8u;
}

#endif // LSI4_GPU_VULKAN_DOT_AND_COOPMAT_OPS_GLSL
