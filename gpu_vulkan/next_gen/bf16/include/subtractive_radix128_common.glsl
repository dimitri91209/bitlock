// SPDX-License-Identifier: Apache-2.0
// Same-Sign Subtractive Radix-128 Karatsuba & Seven-Octave Shared Primitives
//   Used by: gemm_subtractive_seven_octave_{dual_window_verify,n16_verify,deep_bands}_coop.comp,
//            gemv_bf16_draft_subtractive_seven_octave.comp, act_preslice_bf16.comp,
//            embed_gather_subtractive_seven_octave.comp
//   Calls:   GL_KHR_shader_subgroup_shuffle (when subgroup lane packing is used)
//   Proofs:  proofs/BitLock/NextGenSubtractiveRadix128.lean,
//            proofs/BitLock/NextGenSubtractiveSevenOctaveSpec.lean
//   Core Rule 2: Define once, import everywhere (zero duplicated SWAR/bitstream decode blocks).
#ifndef NEXTGEN_SUBTRACTIVE_RADIX128_COMMON_GLSL
#define NEXTGEN_SUBTRACTIVE_RADIX128_COMMON_GLSL

// 3-op carry-free SWAR SINT8x4 subtraction: returns bytewise (packed_high - packed_low)
// with zero cross-byte borrow leaks across all 49,152 valid same-sign radix-128 lane pairs.
uint swar_sub_sint8x4_carry_free(uint packed_high, uint packed_low) {
    return (((packed_high | 0x80808080u) - (packed_low & 0x7F7F7F7Fu)) ^ ((packed_high ^ ~packed_low) & 0x80808080u));
}

// Reconstruct same-sign subtractive radix-128 (high_limb, low_limb) directly from unsigned magnitude
// in [0, 16320] and sign bit in {0, 1}. Guarantees mag == 128, sign == 1 -> (-1, 0) (zero SINT8 wrap).
void reconstruct_subtractive_radix128_from_mag_sign(
    uint magnitude,
    uint sign_bit,
    out int high_limb,
    out int low_limb
) {
    int sign_mask = -int(sign_bit);
    high_limb     = (int(magnitude >> 7u) ^ sign_mask) - sign_mask;
    low_limb      = (int(magnitude & 127u) ^ sign_mask) - sign_mask;
}

// Slice one pre-normalized `deep_norm_entry` (`mant | (sign << 8) | (exp_delta << 16)`, `0u` if inactive)
// into same-sign subtractive radix-128 `(high_limb, low_limb)` for 7-octave window `[win_delta_lo .. win_delta_hi]`
// and deposit the resulting signed bytes into `packed_high` and `packed_low` at `byte_shift` (`0, 8, 16, 24`).
void accumulate_deep_norm_entry_lane(
    uint deep_entry,
    int  win_delta_lo,
    int  win_delta_hi,
    uint byte_shift,
    inout uint packed_high,
    inout uint packed_low
) {
    uint mant      = deep_entry & 0xFFu;
    int  exp_delta = int(deep_entry >> 16u);
    if (mant != 0u && exp_delta >= win_delta_lo && exp_delta <= win_delta_hi) {
        uint upshift = uint(win_delta_hi - exp_delta);
        uint mag     = mant << upshift;
        uint sign_b  = (deep_entry >> 8u) & 1u;
        int  hi_limb;
        int  lo_limb;
        reconstruct_subtractive_radix128_from_mag_sign(mag, sign_b, hi_limb, lo_limb);
        packed_high |= (uint(hi_limb) & 0xFFu) << byte_shift;
        packed_low  |= (uint(lo_limb) & 0xFFu) << byte_shift;
    }
}

#ifdef NEXTGEN_STICKY_I64_UVEC2_GLSL
// Pack finite StickyAccI64 metadata (bit 15: DIRTY, bits 14..2: signed 13-bit exp2 in [-4096..4095],
// bits 1..0: low flags in {0, 2, 3}) into 16 bits. Guards `NONZERO == 0u` so clean -0.0 never
// aliases tag=1 (`SIGNED_EXACT`) and dirty zero encodes as `META16_FLAG_DIRTY` (`0x8000u`).
// Backed by Lean theorem `meta16_13_dirty_and_nvfp4_meta16_dirty_sound`.
// Used by: subtractive_seven_octave_tile_decode.glsl, BF16/INT8 Split-K shaders.
const uint META16_FLAG_DIRTY = 0x8000u;

uint pack_finite_sticky_meta16(int exp2_val, uint flags_val) {
    uint dirty_bit = ((flags_val & STICKY64_FLAG_DIRTY) != 0u) ? META16_FLAG_DIRTY : 0u;
    if ((flags_val & STICKY64_FLAG_NONZERO) == 0u) {
        return dirty_bit;
    }
    return dirty_bit | ((uint(exp2_val) & 0x1FFFu) << 2u) | (flags_val & 3u);
}

// Pack a fast-path SignedExactI64 (tag=1) or clean finite StickyAccI64 (tag in {0, 2, 3})
// from `sticky_i64_try_merge_signed_fast`'s canonical 15+17 `packed_meta` word into 16-bit meta16.
uint pack_signed_exact_meta16(uint packed_meta, uint next_tag) {
    return (next_tag == 0u) ? 0u : (((packed_meta & 0x1FFFu) << 2u) | next_tag);
}

int unpack_finite_sticky_meta16_exp2(uint meta16) {
    return bitfieldExtract(int(meta16), 2, 13);
}

uint unpack_finite_sticky_meta16_flags(uint meta16) {
    uint base_flags = meta16 & 3u;
    return ((meta16 & META16_FLAG_DIRTY) != 0u) ? (base_flags | STICKY64_FORCE_COLD_FLAGS) : base_flags;
}

// Pack finite StickyAccI64 metadata into 16 bits while tracking the monotonic upper-bound
// 10-bit `err_enc` in `tracked_max_err_enc` (0 = no dirty slot observed yet).
// Backed by Lean theorems `err_enc_upper_bound_interval_rne_sound` and
// `tracked_meta16_err_enc_upper_bound_sound`.
// Used by: subtractive_seven_octave_tile_decode.glsl, BF16/FP16/INT8 meta16 shaders.
uint pack_finite_sticky_meta16_tracked(int exp2_val, uint flags_val, inout uint tracked_max_err_enc) {
    if ((flags_val & STICKY64_FLAG_DIRTY) != 0u) {
        uint err_enc = (flags_val >> STICKY64_ERR_EXP_SHIFT) & STICKY64_EXP_MASK;
        tracked_max_err_enc = max(tracked_max_err_enc, (err_enc != 0u) ? err_enc : 1023u);
    }
    return pack_finite_sticky_meta16(exp2_val, flags_val);
}

uint unpack_finite_sticky_meta16_flags_tracked(uint meta16, uint tracked_max_err_enc) {
    uint base_flags = meta16 & 3u;
    if ((meta16 & META16_FLAG_DIRTY) == 0u) {
        return base_flags;
    }
    uint safe_err_enc = (tracked_max_err_enc != 0u) ? tracked_max_err_enc : 1023u;
    return base_flags | STICKY64_FLAG_DIRTY | (safe_err_enc << STICKY64_ERR_EXP_SHIFT);
}
#endif // NEXTGEN_STICKY_I64_UVEC2_GLSL

// UB-free unaligned 5-bit extraction across two consecutive u32 words (bit_shift in [0..31]).
uint extract_5bit_from_word_pair(uint word_low, uint word_high, uint bit_shift) {
    uint shifted = (bit_shift == 0u)
        ? word_low
        : ((word_low >> bit_shift) | (word_high << ((32u - bit_shift) & 31u)));
    return shifted & 0x1Fu;
}

// Exact division by 7 without OpUDiv for all small non-negative integers in [0..400]:
//   37450 / 262144 = 1/7 + 6/(7 * 262144), exact for every dividend <= 400.
uint divide_by_seven_small(uint dividend) {
    return (dividend * 37450u) >> 18u;
}

// Normalize any finite non-zero BF16 bit pattern (all 65,022 normals + subnormals) into:
//   effective_exp in [-6..254], normalized_mantissa in [128..255] (implicit leading 1 restored).
// Caller must ensure raw_bf16 is finite and non-zero ((raw_bf16 & 0x7FFFu) != 0 && exp != 255).
void normalize_finite_nonzero_bf16(uint raw_bf16, out int effective_exp, out uint normalized_mantissa) {
    uint raw_exp  = (raw_bf16 >> 7u) & 0xFFu;
    uint raw_mant = raw_bf16 & 0x7Fu;
    if (raw_exp == 0u) {
        int msb_bit         = findMSB(raw_mant);
        effective_exp       = msb_bit - 6;
        normalized_mantissa = 0x80u | ((raw_mant << uint(7 - msb_bit)) & 0x7Fu);
    } else {
        effective_exp       = int(raw_exp);
        normalized_mantissa = 0x80u | raw_mant;
    }
}

// Pack four 4-bit unsigned magnitudes (nibbles in [0..15]) with 4 sign bits into 4 packed SINT8 bytes
// for 1-cycle OpSDot in pure-linear N=1 Draft GEMV (reuses canonical common_abi.glsl SWAR helpers).
uint pack_signed_quotient_nibble_quad(uint nibble_quad16, uint sign_nibble4) {
    uint spread_half = (nibble_quad16 & 0x00FFu) | ((nibble_quad16 & 0xFF00u) << 8u);
    uint mag4        = (spread_half & 0x000F000Fu) | ((spread_half & 0x00F000F0u) << 4u);
    return swar_borrow_free_neg4(
        mag4,
        expand_bytes01_to_ff(spread_nibble_to_bytes01(sign_nibble4))
    );
}

// Compute 8 4-bit-strided escape predicates (nibble == 0xF) in 0x11111111u bit positions (5 VALU ops).
uint extract_eight_nibble_escape_raw(uint nibble_word) {
    uint pair_and = nibble_word & (nibble_word >> 1u);
    return pair_and & (pair_and >> 2u) & 0x11111111u;
}

// Collapse 8 4-bit-strided predicates (0x11111111u) into dense low 8 bits [7:0].
uint collapse_eight_nibble_escape_raw(uint escape_nibble_bits) {
    escape_nibble_bits = (escape_nibble_bits | (escape_nibble_bits >> 3u)) & 0x03030303u;
    escape_nibble_bits = (escape_nibble_bits | (escape_nibble_bits >> 6u)) & 0x000F000Fu;
    return (escape_nibble_bits | (escape_nibble_bits >> 12u)) & 0xFFu;
}

// Collapse 8 4-bit-strided escape predicates (nibble == 0xF) in a u32 word into dense low 8 bits [7:0].
uint pack_eight_nibble_escape_mask(uint nibble_word) {
    return collapse_eight_nibble_escape_raw(extract_eight_nibble_escape_raw(nibble_word));
}

// Combine rounded quotient, signed 4-bit residual nibble, and 4 sparse residual bit-streams into
// the exact unsigned 14-bit magnitude in [0, 16320].
uint combine_subtractive_seven_octave_magnitude(
    uint rounded_quotient,
    uint residual_low_nibble,
    uint residual_bit4,
    uint residual_bit3,
    uint residual_bit2,
    uint residual_low_pair
) {
    int signed_low_nibble = bitfieldExtract(int(residual_low_nibble), 0, 4);
    return uint((int(rounded_quotient) << 9) + (signed_low_nibble << 5))
         | (residual_bit4 << 4u)
         | (residual_bit3 << 3u)
         | (residual_bit2 << 2u)
         | residual_low_pair;
}

#endif // NEXTGEN_SUBTRACTIVE_RADIX128_COMMON_GLSL
