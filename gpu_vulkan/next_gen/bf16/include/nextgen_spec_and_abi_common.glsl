// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//
// Canonical Single-Definition Vulkan 1.3+ SpecId 0..5 & Shared Next-Gen ABI Header
//   Used by: gpu_vulkan/next_gen/{bf16,fp16,fp32,fp8,int8,gptq_int4,nvfp4}/**
//   Calls:   None (leaf header; zero cross-width accumulator dependencies)
//   Proofs:  proofs/BitLock/VulkanPortableRuntime.lean (`vulkan_spec_const_dynamic_sizing_and_soa_exact`)
//   Architecture (Core Rules 2, 4, 16):
//     - Single canonical definition of `SPEC_CM_M/N/K`, `SPEC_SG_SIZE`, `SPEC_STORAGE_FLAGS`,
//       `SPEC_LOCAL_SIZE_X`, `NEXTGEN_DECLARE_LOCAL_SIZE_1D()`, `STORAGE_FLAG_*`, `DTYPE_*`,
//       `PC_FLAG_*`, shared prefill Stage-A constants (`STAGE_A_FLAG_EMIT_AM_PLANE`,
//       `PF_XDEEP_STRIDE_U32`), and default 112 B `MatrixPushConstants` (opt-out via
//       `#define NEXTGEN_CUSTOM_PUSH_CONSTANT_BLOCK`).
#ifndef NEXTGEN_SPEC_AND_ABI_COMMON_GLSL
#define NEXTGEN_SPEC_AND_ABI_COMMON_GLSL

layout(constant_id = 0) const uint SPEC_CM_M = 16u;
layout(constant_id = 1) const uint SPEC_CM_N = 16u;
layout(constant_id = 2) const uint SPEC_CM_K = 16u;
layout(constant_id = 3) const uint SPEC_SG_SIZE = 32u;
layout(constant_id = 4) const uint SPEC_STORAGE_FLAGS = 0u;
layout(constant_id = 5) const uint SPEC_LOCAL_SIZE_X = 128u;

#define NEXTGEN_DECLARE_LOCAL_SIZE_1D() \
    layout(local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in

#ifndef NEXTGEN_CUSTOM_PUSH_CONSTANT_BLOCK
// Universal 112 B (28 x u32 <= 128 B) MatrixPushConstants
layout(push_constant) uniform MatrixPushConstants {
    uint M;
    uint N;
    uint K;
    uint num_blk64;

    uint flags;
    uint split_k_slices;
    uint split_k_tiles_per_slice;
    uint num_experts_or_survivors;

    uint buf1_tile_off_u32;
    uint buf1_tiles_data_u32;
    uint buf1_csr_rowptr_u32;
    uint buf1_csr_entries_u32;

    uint buf2_tile_off_u32;
    uint buf2_tiles_data_u32;
    uint act_b1_or_rem_u32;
    uint act_xT_u32;

    uint out_row_stride_u32;
    uint bias_word_offset;
    uint scale_word_offset;
    uint moe_expert_desc_u32;

    uint num_m_tiles;
    uint recip_num_blk64_mul;   // unused legacy slot retained to preserve 112 B offset alignment across 7-dtype ABIs
    uint recip_num_blk64_shift; // unused legacy slot retained to preserve 112 B offset alignment across 7-dtype ABIs
    uint tensor_scale_exp_bias;

    uint funnel_norms_word_off;
    uint aux_word_offset;
    uint token_offset;
    uint group_k_blocks;
} pc;

// Stage A super-block width accessor
uint pc_stage_a_group_k_blocks()        { return max(pc.group_k_blocks, 1u); }
#endif

// Push-constant `flags` bitfields
const uint PC_FLAG_IS_MODE_A_DRAFT                   = 1u << 12u;
const uint PC_FLAG_HAS_COL_SHIFT                     = 1u << 13u;
const uint PC_FLAG_HAS_BIAS                          = 1u << 14u;
const uint PC_FLAG_HAS_ROW_SCALE                     = 1u << 15u;
const uint PC_FLAG_ROW_FITS_STICKY_I32               = 1u << 16u;
const uint PC_FLAG_IS_SPLIT_K_PASS1                  = 1u << 17u;
const uint PC_FLAG_IS_MOE_3D                         = 1u << 18u;
const uint PC_FLAG_IS_FUNNEL_PASS3                   = 1u << 19u;
const uint PC_FLAG_HAS_O1_ROW_OFFSETS                = 1u << 20u;
const uint PC_FLAG_USE_SWAR_4LANE                    = 1u << 21u;
const uint PC_FLAG_READ_DYNAMIC_N_AUX                = 1u << 22u;
const uint PC_FLAG_PLANE_A_IS_8BIT                   = 1u << 23u;
const uint PC_FLAG_EMIT_ACT_SUBBLOCK_NORMS           = 1u << 24u;
const uint PC_FLAG_STAGE_A_KARATSUBA                 = 1u << 25u;
const uint PC_FLAG_PLANE_A_IS_S8                     = 1u << 26u;
const uint PC_FLAG_HAS_BUF2_TAIL_CSR                 = 1u << 27u;
const uint PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD       = 1u << 27u; // valid when pc_format_id() == FMT_BF16_SUBTRACTIVE_SEVEN_OCTAVE
const uint PC_FLAG_BITNEST_1R                        = 1u << 28u;
const uint PC_FLAG_W0_B6_TIGHT                       = 1u << 29u;
const uint PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES = 1u << 29u; // valid when pc_format_id() == FMT_BF16_SUBTRACTIVE_SEVEN_OCTAVE
const uint PC_FLAG_KULISCH_SLOT_1                    = 1u << 29u; // valid when pc_format_id() == FMT_PASSTHROUGH
const uint PC_FLAG_ACT_LAYOUT_MODE_SHIFT             = 30u;
const uint PC_ACT_LAYOUT_MODE_STANDARD               = 0u;
const uint PC_ACT_LAYOUT_MODE_DUAL_COLPACK           = 1u;
const uint PC_ACT_LAYOUT_MODE_TRIPLE_COLPACK         = 2u;
const uint PC_ACT_LAYOUT_MODE_RAW_FP16               = 3u;

// Shared Wide-Prefill Stage-A & Direct-RNE Control Flags (cross-dtype Part 4 ABI)
const uint STAGE_A_FLAG_EMIT_AM_PLANE                = 1u << 24u; // emit 4-plane [A2, A1, A0, A_m] (1024 u32/blk64) for BF16 5-WMMA
const uint PC_FLAG_DIRECT_RNE_OUTPUT                 = 1u << 25u; // Split-K = 1 direct RNE writeback without Pass-2 epilogue
const uint PC_FLAG_PREFILL_HAS_DEEP_BANDS            = 1u << 12u; // fold pre-existing Pass-1B deep_partials_buf before final RNE

// Shared Prefill Superblock 3-Slice Stage-A Constants (PF-R6: stride = 64 u32 handles G=16 cond. mean 24.0!)
const uint PF_ACT_SLICE_KH_STRIDE_U32                = 128u;
const uint PF_ACT_TILE_3PLANE_STRIDE_U32             = 768u;
const uint PF_ACT_TILE_4PLANE_STRIDE_U32             = 1024u;
const uint PF_XDEEP_STRIDE_U32                       = 64u;
const uint PF_XDEEP_MAX_ENTRIES                      = 63u;
const uint PF_ACT_FLAG_ALL_ZERO                      = 1u << 0u;
const uint PF_ACT_FLAG_HAS_X_LO                      = 1u << 1u;
const uint PF_ACT_FLAG_HAS_DEEP                      = 1u << 2u;
const uint PF_ACT_FLAG_HAS_NONFIN                    = 1u << 3u;
const uint PF_ACT_FLAG_HAS_X_LO2                     = 1u << 4u;

uint flags_out_dtype(uint flags)       { return flags & 0xFu; }
uint flags_act_dtype(uint flags)       { return (flags >> 4u) & 0xFu; }
uint flags_format_id(uint flags)       { return (flags >> 8u) & 0xFu; }
uint flags_act_layout_mode(uint flags) { return (flags >> PC_FLAG_ACT_LAYOUT_MODE_SHIFT) & 3u; }

#ifndef NEXTGEN_CUSTOM_PUSH_CONSTANT_BLOCK
uint pc_out_dtype()      { return flags_out_dtype(pc.flags); }
uint pc_act_dtype()      { return flags_act_dtype(pc.flags); }
uint pc_format_id()      { return flags_format_id(pc.flags); }
uint pc_act_layout_mode(){ return flags_act_layout_mode(pc.flags); }
#endif

// Output / Activation dtype codes
const uint DTYPE_BF16 = 0u;
const uint DTYPE_FP16 = 1u;
const uint DTYPE_FP32 = 2u;

// Format IDs shared by BF16/FP16 common ABI (dtype-specific FormatIds live in their own ABI headers)
const uint FMT_PASSTHROUGH                        = 0u;
const uint FMT_BF16_CHAINED_POPCOUNT_12OCT_SPLIT  = 1u;
const uint FMT_BF16_CHAINED_POPCOUNT_12OCT_DIRECT = 2u;
const uint FMT_BF16_CHAINED_POPCOUNT_20OCT_DIRECT = 3u;
const uint FMT_BF16_SWAR_4LANE_12OCT_DIRECT       = 4u;
const uint FMT_BF16_SUBTRACTIVE_SEVEN_OCTAVE      = 10u;
const uint FMT_FP16_SUBTRACTIVE_FOUR_OCTAVE       = 11u;

// SpecId 4 (`SPEC_STORAGE_FLAGS`) bit definitions for `next_gen_runtime`.
// Matches `NEXTGEN_STORAGE_FLAG_*` in `engine/src/next_gen_runtime/abi.rs`.
const uint STORAGE_FLAG_COOP_MAT       = 1u << 0u;
const uint STORAGE_FLAG_INT_DOT        = 1u << 1u;
const uint STORAGE_FLAG_SHADER_INT64   = 1u << 2u;
const uint STORAGE_FLAG_16BIT_STORAGE  = 1u << 3u;

#endif // NEXTGEN_SPEC_AND_ABI_COMMON_GLSL
