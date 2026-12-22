// SPDX-License-Identifier: Apache-2.0
// Draft GEMV 30-Bit Block-Floating-Point Tile Accumulator Merge (`0 OpTypeFloat`):
//   - Aligns two `(mantissa, exp2)` 30-bit signed pairs to `max(exp2_a, exp2_b)` and shifts right by `1`
//     iff `|merged_sum| >= 2^30`, keeping `|acc_mantissa| < 2^30` across arbitrary `K`-tile chains.
//   - Single canonical definition shared by all Draft GEMV shaders (Core Rule 2).
//
// Used by: `gemv_bf16_draft_mode_a_6p4.comp`, `gemv_bf16_draft_bitnest1r.comp`,
//          `gemv_bitnest1r_twin_n2_draft.comp`.
// Calls: nothing (pure 32-bit integer ALU, 0 OpTypeFloat).
#ifndef NEXTGEN_DRAFT_BFP30_MERGE_GLSL
#define NEXTGEN_DRAFT_BFP30_MERGE_GLSL

// Merge one 30-bit block-floating-point draft tile sum into the running `(acc_mantissa, acc_exp2)`.
void draft_bfp30_merge(inout int acc_mantissa, inout int acc_exp2, int add_mantissa, int add_exp2) {
    int term_exp2    = (add_mantissa != 0) ? add_exp2 : acc_exp2;
    int current_exp2 = (acc_mantissa != 0) ? acc_exp2 : term_exp2;
    int merged_exp2  = max(current_exp2, term_exp2);
    int shift_acc    = merged_exp2 - current_exp2;
    int shift_term   = merged_exp2 - term_exp2;
    int aligned_acc  = (shift_acc >= 31) ? 0 : (acc_mantissa >> shift_acc);
    int aligned_term = (shift_term >= 31) ? 0 : (add_mantissa >> shift_term);
    int merged_sum   = aligned_acc + aligned_term;
    int overflow_bit = int(uint(abs(merged_sum)) >> 30u);
    acc_mantissa     = merged_sum >> overflow_bit;
    acc_exp2         = merged_exp2 + overflow_bit;
}

#endif // NEXTGEN_DRAFT_BFP30_MERGE_GLSL
