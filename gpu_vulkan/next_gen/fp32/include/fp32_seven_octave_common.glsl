// SPDX-License-Identifier: Apache-2.0
// Shared Constants & Bit-Exact Unpack Helpers for FormatId::Fp32SevenOctaveSplitDraft (12).
//
// Plain-English naming (`Core Rule 4`), zero cross-width includes (`Core Rule 2`),
// zero OpTypeFloat / OpCapability Int64 (`Core Rule 14`).
#ifndef NEXTGEN_FP32_SEVEN_OCTAVE_COMMON_GLSL
#define NEXTGEN_FP32_SEVEN_OCTAVE_COMMON_GLSL

const uint FMT_FP32_SEVEN_OCTAVE_SPLIT_DRAFT = 12u;

const uint FP32_SUPERBLOCK_MODE_PRIMARY_DENSE = 0u;
const uint FP32_SUPERBLOCK_MODE_DUAL_DENSE    = 1u;
const uint FP32_SUPERBLOCK_MODE_SPARSE_ONLY   = 3u;

// Biased u16 anchor offset (`anchor_u16 = anchor_exp + 64`, `0xFFFF` = empty row).
const int  FP32_ANCHOR_EXP_BIAS     = 64;
const uint FP32_EMPTY_ROW_ANCHOR    = 0xFFFFu;

// Per-[16 x 64] tile fixed word counts:
//   - 1024 draft bytes (8 bits/weight) = 256 u32 words in Buffer 1
//   - 1024 x 19-bit mant_lo19 = 19,456 bits = 608 u32 words in Buffer 2
//   - Mode 1 band_selector_plane = 1024 bits = 32 u32 words in Buffer 1
const uint FP32_TILE_DRAFT_WORDS_U32      = 256u;
const uint FP32_TILE_MANT_LO19_WORDS_U32  = 608u;
const uint FP32_TILE_BAND_SEL_WORDS_U32   = 32u;

// Escape codes inside 8-bit `draft_byte = (sign:1 << 7) | (delta3:3 << 4) | (mant_top4:4)`:
const uint FP32_DRAFT_DELTA_ESCAPE = 7u;

// Unpack one 8-bit `draft_byte` into a signed 8-bit fixed-point draft weight in [-124..+124].
// Exact 5-bit significand aligned to `anchor_exp` (`weight ~= draft_i8 * 2^(anchor_exp - 133)`):
//   delta in 0..6: sig5 = 16 | mant_top4 (16..31), aligned to 2^(6-delta) >> 4
//   delta == 7:    0 (exact zero or deep-band escape)
int fp32_draft_byte_to_sint8(uint draft_byte) {
    uint delta3 = (draft_byte >> 4u) & 7u;
    if (delta3 >= 7u) return 0;
    uint sig5_mid = ((16u | (draft_byte & 15u)) << 1u) | 1u;
    uint mag = (delta3 == 0u) ? (sig5_mid << 1u) : (sig5_mid >> (delta3 - 1u));
    return ((draft_byte & 0x80u) != 0u) ? -int(mag) : int(mag);
}

// Pack 4 `draft_byte`s (1 u32) into 4 signed int8 bytes (1 u32) ready for OpSDot (`dotPacked4x8EXT`).
uint fp32_draft_word_to_packed_4x8(uint draft_word) {
    int q0 = fp32_draft_byte_to_sint8(draft_word & 0xFFu);
    int q1 = fp32_draft_byte_to_sint8((draft_word >> 8u) & 0xFFu);
    int q2 = fp32_draft_byte_to_sint8((draft_word >> 16u) & 0xFFu);
    int q3 = fp32_draft_byte_to_sint8((draft_word >> 24u) & 0xFFu);
    return (uint(q0) & 0xFFu)
         | ((uint(q1) & 0xFFu) << 8u)
         | ((uint(q2) & 0xFFu) << 16u)
         | ((uint(q3) & 0xFFu) << 24u);
}

// Slice 4 raw IEEE-754 FP32 activation bit-words into 4 packed signed int8 lanes relative to `act_max_exp`.
// Used by: `gemv_fp32_draft_seven_octave_sdot.comp`, `gemv_fp32_draft_seven_octave_core13.comp`.
uint fp32_slice_4_to_packed_sint8(uvec4 raw_act_words, int act_max_exp) {
    uint packed = 0u;
    [[unroll]] for (uint i = 0u; i < 4u; ++i) {
        uint bits = (i == 0u) ? raw_act_words.x
                  : ((i == 1u) ? raw_act_words.y : ((i == 2u) ? raw_act_words.z : raw_act_words.w));
        uint raw_exp = (bits >> 23u) & 0xFFu;
        int quant = 0;
        if (raw_exp != 0u && raw_exp < 255u) {
            int delta = act_max_exp - int(raw_exp);
            if (delta >= 0 && delta <= 6) {
                uint sig7 = (0x80u | ((bits >> 16u) & 0x7Fu)) >> uint(delta + 1);
                quant = ((bits & 0x80000000u) != 0u) ? -int(sig7) : int(sig7);
            }
        }
        packed |= (uint(quant) & 0xFFu) << (i << 3u);
    }
    return packed;
}

// Branchless 6-instruction signed-balanced Radix-256 decomposition of any signed 31-bit integer
// `w_s32` in [-2^30, 2^30 - 1] into 4 signed int8 limbs `w0, w1, w2, w3 in [-128..+127]`:
//   w_s32 == w3 * 2^24 + w2 * 2^16 + w1 * 2^8 + w0  (exact identity!)
void fp32_split_s30_to_4_sint8_limbs(int w_s32, out int w0, out int w1, out int w2, out int w3) {
    w0 = bitfieldExtract(w_s32, 0, 8);
    int r1 = (w_s32 - w0) >> 8;
    w1 = bitfieldExtract(r1, 0, 8);
    int r2 = (r1 - w1) >> 8;
    w2 = bitfieldExtract(r2, 0, 8);
    w3 = (r2 - w2) >> 8;
}

// Extract exact 19-bit `mant_lo19` for element `elem_idx` (0..1023) from packed `mant_lo19` words.
// `bit_offset = elem_idx * 19`, O(1) random access, 0 sequential dependencies.
uint fp32_extract_mant_lo19(uint word_lo, uint word_hi, uint bit_in_word) {
    uint lo_part = word_lo >> bit_in_word;
    uint hi_part = (bit_in_word > 13u) ? (word_hi << (32u - bit_in_word)) : 0u;
    return (lo_part | hi_part) & 0x7FFFFu;
}

// Reconstruct exact signed 30-bit aligned integer `w_s32` (`|w_s32| < 2^30`) from
// `draft_byte` (Buffer 1) and `mant_lo19` (Buffer 2).
// Exact real value: `w_s32 * 2^(anchor_exp - 156)`.
int fp32_reconstruct_aligned_s30(uint draft_byte, uint mant_lo19) {
    uint delta3 = (draft_byte >> 4u) & 7u;
    if (delta3 >= 7u) return 0;
    uint mant_top4 = draft_byte & 15u;
    uint full_sig24 = 0x00800000u | (mant_top4 << 19u) | mant_lo19;
    uint aligned_mag = full_sig24 << (6u - delta3);
    return ((draft_byte & 0x80u) != 0u) ? -int(aligned_mag) : int(aligned_mag);
}

#endif // NEXTGEN_FP32_SEVEN_OCTAVE_COMMON_GLSL
