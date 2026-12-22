// SPDX-License-Identifier: Apache-2.0
// BitNest-1R Draft GEMV Shared 5-Bitplane SWAR Transpose (`0 OpTypeFloat`):
//   - Transposes the low 4 columns of `5` bitplane words (`plane_bit0..4`) into a packed `SINT8x4`
//     word using 24-bit magic-multiply SWAR (`0x00204081u = 1 + 2^7 + 2^14 + 2^21`).
//   - Non-escaped columns produce exact `draft_q6 in [-15, +15]`; escaped columns (`code5 == 0x10`)
//     produce sentinel `-16` (`0xF0`), corrected sparsely via Lean Theorem 8
//     (`draft_escape_correction_split_and_i32_partial_sum_exact`).
//
// Used by: `gemv_bf16_draft_bitnest1r.comp`, `gemv_bitnest1r_twin_n2_draft.comp`.
// Calls: nothing (pure 32-bit integer ALU, 0 OpTypeFloat).
#ifndef NEXTGEN_BITNEST1R_DRAFT_COMMON_GLSL
#define NEXTGEN_BITNEST1R_DRAFT_COMMON_GLSL

// Transpose the low 4 bits of each of the 5 bitplanes into 4 packed signed 8-bit lanes (`[-16, +15]`).
uint bitnest1r_transpose_5bitplanes_to_sint8x4(
    uint plane_bit0,
    uint plane_bit1,
    uint plane_bit2,
    uint plane_bit3,
    uint plane_bit4
) {
    uint plane_bytes0 = ((plane_bit0 & 0xFu) * 0x00204081u) & 0x01010101u;
    uint plane_bytes1 = ((plane_bit1 & 0xFu) * 0x00408102u) & 0x02020202u;
    uint plane_bytes2 = ((plane_bit2 & 0xFu) * 0x00810204u) & 0x04040404u;
    uint plane_bytes3    = (((plane_bit3 & 0xFu) * 0x00204081u) & 0x01010101u) << 3u;
    uint plane_bit4_mask = ((plane_bit4 & 0xFu) * 0x00204081u) & 0x01010101u;
    uint plane_bytes4    = (plane_bit4_mask << 8u) - (plane_bit4_mask << 4u);
    return plane_bytes0 | plane_bytes1 | plane_bytes2 | plane_bytes3 | plane_bytes4;
}

#endif // NEXTGEN_BITNEST1R_DRAFT_COMMON_GLSL
