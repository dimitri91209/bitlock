// SPDX-License-Identifier: Apache-2.0
// Universal Tier B (OpSDot) & Tier C (Core-1.3 Integer SWAR) Shared Body for Format 7
//   (Int8Centered7BitSwarTile / Split-Draft INT8, Subgroup-Agnostic SG in {8, 16, 32, 64})
//   Used by: gemv_int8_split_draft_n1_{sdot,swar}.comp,
//            gemm_int8_split_draft_verify_{sdot,swar}.comp
//   Calls:   int8_split_draft_abi.glsl, sticky_i64_uvec2.glsl, draft_bfp30_merge.glsl,
//            int8_split_draft_common.glsl
//   Core Rule 2 & 16: Single shared Tier B/C body, 0 #ifdef wave/WG variants, 0 OpTypeFloat, 0 Int64.
#ifndef NEXTGEN_INT8_SPLIT_DRAFT_TIER_BC_GLSL
#define NEXTGEN_INT8_SPLIT_DRAFT_TIER_BC_GLSL

int int8_dot4_tier_bc(uint packed_w, uint packed_x) {
#if INT8_USE_SDOT == 1
    return dotPacked4x8EXT(int(packed_w), int(packed_x));
#else
    int acc = 0;
    [[unroll]] for (uint byte_i = 0u; byte_i < 4u; ++byte_i) {
        int w_val = bitfieldExtract(int(packed_w), int(byte_i << 3u), 8);
        int x_val = bitfieldExtract(int(packed_x), int(byte_i << 3u), 8);
        acc += w_val * x_val;
    }
    return acc;
#endif
}

#endif // NEXTGEN_INT8_SPLIT_DRAFT_TIER_BC_GLSL
