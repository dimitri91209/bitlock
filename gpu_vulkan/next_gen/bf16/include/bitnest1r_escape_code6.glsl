// SPDX-License-Identifier: Apache-2.0
// BitNest-1R `6`-Bit Draft Escape Code Read & Decode (Spec 04 §2.1 Escape Tail, §3 Buffer 1 Decode)
// Backed by Lean 4 theorem `bitnest_1r_q6_rounded_exact_recovery` and the `esc6` bijection in
// `proofs/LosslessSparseInt4/NextGenBitNest1RKaratsuba.lean` (Theorem 1):
//   escape_code6 = (sign_bit << 5) | (|draft_q6| - 16),   |draft_q6| in [16, 32]  (q6 = +-32 inline)
// Single definition shared by every BitNest-1R shader that walks the escape tail
// (Draft GEMV N = 1 / N = 2, Verify Pass 1, Pass 2 epilogue, ExactFunnel lm_head).
//
// Used by: `gemv_bf16_draft_bitnest1r.comp`, `gemv_bitnest1r_twin_n2_draft.comp`,
//          `bitnest1r_verify_tile_decode.glsl`, `epilogue_bitnest1r_cold_csr_rne.comp`,
//          `funnel_bitnest1r_pass{1,3}_*.comp`.
// Calls: nothing (pure 32-bit integer ALU, 0 OpTypeFloat).
#ifndef NEXTGEN_BITNEST1R_ESCAPE_CODE6_GLSL
#define NEXTGEN_BITNEST1R_ESCAPE_CODE6_GLSL

// Read the 6-bit escape code starting at bit `bit_shift` (0..31) of `low_word`, spilling into
// `high_word` only when the code straddles the 32-bit word boundary (`bit_shift > 26`).
// Every executed shift amount stays in [0, 31] (no 32-bit shift UB on the straddle path).
uint extract_escape_code6(uint low_word, uint high_word, uint bit_shift) {
    uint low_part = low_word >> bit_shift;
    uint straddled_code = (bit_shift <= 26u) ? low_part : (low_part | (high_word << (32u - bit_shift)));
    return straddled_code & 0x3Fu;
}

// Exact inverse of the Spec 04 escape bijection: returns draft_q6 in [-32, -16] U [+16, +32].
int draft_q6_from_escape_code6(uint escape_code6) {
    int abs_escaped = int(escape_code6 & 0x1Fu) + 16;
    int sign_mask   = -int((escape_code6 >> 5u) & 1u);
    return (abs_escaped ^ sign_mask) - sign_mask;
}

#endif // NEXTGEN_BITNEST1R_ESCAPE_CODE6_GLSL
