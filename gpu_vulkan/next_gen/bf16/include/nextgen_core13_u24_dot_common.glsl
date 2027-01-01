// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//
// Canonical Single-Definition Core Vulkan 1.3 Offset-Binary `u24` MAD `sdot4` & SWAR Byte Helpers
//   Used by: gpu_vulkan/next_gen/{bf16,fp16,fp32,fp8,int8,gptq_int4,nvfp4}/tier_c_core13/**
//            and gpu_vulkan/next_gen/*/tier_a_coopmat/** (carry-free SWAR signed byte add/sub)
//   Calls:   Pure 32-bit Core Vulkan 1.3 integer ALU only (`0 OpTypeFloat`, `0 Int64`, `0 OpUDiv`, `0` LUTs)
//   Proofs:  proofs/BitLock/PrefillMathProofs.lean (`u24_offset_binary_list_exact`,
//              `bf16_blk64_folded_u24_debias_constants_exact`),
//            proofs/BitLock/VulkanPortableRuntime.lean (`core13_u24_bias_fold_sdot4_exact`)
//   Architecture (Core Rules 2, 4, 14):
//     - Replaces quarter-rate `v_mul_lo_u32` signed `bitfieldExtract` dot products on Tier C GPUs
//       with exact offset-binary unsigned byte multiply-add (`u_k = w_k ^ 0x80`, `v_k = x_k ^ 0x80`),
//       lowering on RDNA 2/3/4 ACO to 4x full-rate 1-cycle `v_mad_u32_u24` (`0` inner `v_mul_lo_u32`)
//       and eliminating sign-extension overhead on NVIDIA/Intel/Apple GPUs.
//     - Exact across all `2^64` packed `SINT8x4` pairs (including `-128 * -128`).
#ifndef NEXTGEN_CORE13_U24_DOT_COMMON_GLSL
#define NEXTGEN_CORE13_U24_DOT_COMMON_GLSL

// Exact sum of the 4 unsigned bytes in a packed u32 word (result in [0..1020]).
uint sum_unsigned_bytes_u32(uint packed_u8) {
    uint pair_sum = (packed_u8 & 0x00FF00FFu) + ((packed_u8 >> 8u) & 0x00FF00FFu);
    return (pair_sum & 0xFFFFu) + (pair_sum >> 16u);
}

// 4-lane unsigned byte dot product using `& 0xFFu` operands so ACO lowers to 1-cycle `v_mad_u32_u24`.
uint nextgen_core13_u24_unsigned_dot4(uint packed_u8_a, uint packed_u8_b) {
    uint a0 = packed_u8_a & 0xFFu;
    uint a1 = (packed_u8_a >> 8u) & 0xFFu;
    uint a2 = (packed_u8_a >> 16u) & 0xFFu;
    uint a3 = packed_u8_a >> 24u;
    uint b0 = packed_u8_b & 0xFFu;
    uint b1 = (packed_u8_b >> 8u) & 0xFFu;
    uint b2 = (packed_u8_b >> 16u) & 0xFFu;
    uint b3 = packed_u8_b >> 24u;
    return a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}

// Fused-accumulate 4-lane unsigned byte dot product (folds constant bias e.g. 65536u into first MAD!).
uint nextgen_core13_u24_unsigned_dot4_acc(uint packed_u8_a, uint packed_u8_b, uint acc_u) {
    uint a0 = packed_u8_a & 0xFFu;
    uint a1 = (packed_u8_a >> 8u) & 0xFFu;
    uint a2 = (packed_u8_a >> 16u) & 0xFFu;
    uint a3 = packed_u8_a >> 24u;
    uint b0 = packed_u8_b & 0xFFu;
    uint b1 = (packed_u8_b >> 8u) & 0xFFu;
    uint b2 = (packed_u8_b >> 16u) & 0xFFu;
    uint b3 = packed_u8_b >> 24u;
    acc_u += a0 * b0;
    acc_u += a1 * b1;
    acc_u += a2 * b2;
    acc_u += a3 * b3;
    return acc_u;
}

// Standalone exact signed 4x8-bit dot product via Offset-Binary u24 MAD (`+65536` folded FREE into 1st MAD).
// Exact for all `packed_s8_a, packed_s8_b in [-128..127]^4` (`0` quarter-rate `v_mul_lo_u32`).
int packed_4x8_signed_dot_u24_standalone(uint packed_s8_a, uint packed_s8_b) {
    uint offset_a = packed_s8_a ^ 0x80808080u;
    uint offset_b = packed_s8_b ^ 0x80808080u;
    uint dot_u    = nextgen_core13_u24_unsigned_dot4_acc(offset_a, offset_b, 65536u);
    uint sum_ab   = sum_unsigned_bytes_u32(offset_a) + sum_unsigned_bytes_u32(offset_b);
    return int(dot_u) - int(sum_ab << 7u);
}

// Amortized L=64 single-window Offset-Binary debias (`16384 * 64 = 1,048,576`).
// `unsigned_dot_sum = sum_{k=0..63} u_k * v_k`, `sum_u_weight = sum u_k`, `sum_v_act = sum v_k`.
int debias_offset_binary_blk64_i32(uint unsigned_dot_sum, uint sum_u_weight, uint sum_v_act) {
    return int(unsigned_dot_sum) - int((sum_u_weight + sum_v_act) << 7u) + 1048576;
}

// Amortized L=64 folded dual-window `(dot_a0 << 7) + dot_a1` Offset-Binary debias
// (`16384 * 64 * 129 = 135,266,304`, proved <= 536,846,400 < 2^30 unsigned sum).
int debias_offset_binary_dual_window_blk64_i32(
    uint folded_unsigned_dot,
    uint sum_u_weight,
    uint sum_v_a0,
    uint sum_v_a1
) {
    uint bias_linear = sum_u_weight * 129u + (sum_v_a0 << 7u) + sum_v_a1;
    return int(folded_unsigned_dot) - int(bias_linear << 7u) + 135266304;
}

// 5-op carry-free signed byte addition `a + b` (exact whenever each lane sum stays in [-128..127]).
uint swar_add_s8x4_carry_free(uint packed_a, uint packed_b) {
    uint sum_lo = (packed_a & 0x7F7F7F7Fu) + (packed_b & 0x7F7F7F7Fu);
    return sum_lo ^ ((packed_a ^ packed_b) & 0x80808080u);
}

// 6-op carry-free signed byte subtraction `a - b` (exact whenever each lane difference stays in [-128..127]).
uint swar_sub_s8x4_carry_free_general(uint packed_a, uint packed_b) {
    uint diff_lo = ((packed_a & 0x7F7F7F7Fu) | 0x80808080u) - (packed_b & 0x7F7F7F7Fu);
    return diff_lo ^ ((packed_a ^ ~packed_b) & 0x80808080u);
}

#endif // NEXTGEN_CORE13_U24_DOT_COMMON_GLSL
