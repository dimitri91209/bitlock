// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef BITLOCK_GPU_VULKAN_QSA_NVFP4_KV_COMMON_GLSL
#define BITLOCK_GPU_VULKAN_QSA_NVFP4_KV_COMMON_GLSL

// gpu_vulkan/include/qsa_nvfp4_kv_common.glsl — Pure-Integer NVFP4 SoA 148 B/head KV Cache Helpers
// (0 OpTypeFloat, 0 division/mod, Core13 uvec2 + Full isomorphic, runtime ring_mask/ring_guard).
//
// Certified by Lean 4.35.0 module `BitLock.Qwen4Nvfp4KvAndYarnSpec` (Slice L5):
//   - `nvfp4_kv_quant_zero_div_midpoint_tie_even_and_ue4m3_no_nan_exact`
//   - `nvfp4_kv_qk_dot_i32_block_and_sticky_i64_merge_no_overflow`
//   - `nvfp4_kv_soa_148_mtp_ring_and_1m_u64_offsets_exact`
//
// SoA slab layout per plane (K or V), per (tok, kvh) with D = 256 (16 blocks x 16 elems):
//   - codes: 128 B (32 x u32, packed E2M1 nibbles: low = even elem, high = odd elem)
//   - sb:     16 B ( 4 x u32, UE4M3 E4M3FN clamped strictly to 0x00..0x7E, 0x7F NaN banned)
//   - s2:      4 B ( 1 x u32, per-head power-of-two FP32 scale bits; zero-clip, zero-div)
//   Total: 148 B/head, 592 B/tok/layer (K+V), 7,104 B/tok (12 main QSA layers).
//
// Used by:
//   - `gpu_vulkan/backbone/qwen4_qsa/qsa_prep_and_kv_write_nvfp4.comp`
//   - `gpu_vulkan/backbone/qwen4_qsa/qsa_attn_g12_nvfp4.comp`
//   - `gpu_vulkan/backbone/qwen4_qsa/qsa_swa_sink_decode_mtp.comp`
//
// Calls:
//   - `gpu_vulkan/include/sticky_int64_accumulator.glsl` (zero cross-width bloat, zero u128).

#include "sticky_int64_accumulator.glsl"

// ============================================================================
// 1. Constants (Verified 148 B/head SoA, 8K Slab & 8,256-Slot MTP Ring)
// ============================================================================

const uint QSA_KV_HEAD_DIM          = 256u;
const uint QSA_KV_BLOCKS_PER_HEAD   = 16u;
const uint QSA_KV_HEAD_CODES_BYTES  = 128u;
const uint QSA_KV_HEAD_SB_BYTES     = 16u;
const uint QSA_KV_HEAD_S2_BYTES     = 4u;
const uint QSA_KV_HEAD_TOTAL_BYTES  = 148u;
const uint QSA_KV_HEAD_CODES_WORDS  = 32u;
const uint QSA_KV_HEAD_SB_WORDS     = 4u;
const uint QSA_KV_NUM_KV_HEADS      = 2u;

const uint QSA_KV_SLAB_TOKENS       = 8192u;
const uint QSA_KV_SLAB_SHIFT        = 13u;
const uint QSA_KV_MTP_SINK_TOKENS   = 64u;
const uint QSA_KV_MTP_RING_TOKENS   = 8192u;
const uint QSA_KV_MTP_RING_MASK     = 8191u;
const uint QSA_KV_MTP_TOTAL_SLOTS   = 8256u;

const uint QSA_KV_UE4M3_MAX_FINITE  = 0x7Eu; // 448.0; 0x7F/0xFF NaN strictly banned

// ============================================================================
// 2. Logical-to-Physical Address Routing (64-bit uvec2 Safe Through 1M+ Ctx)
// ============================================================================

// Routes logical token `tok` to either pinned VRAM prefix / sliding VRAM ring or host overflow.
// Uses runtime `ring_mask = ring_tokens - 1` and `ring_guard = ring_tokens - max_batch - 16`
// (never hardcodes 4095 / 4080).
void kv_addr_resolve(
    uint tok,
    uint pos_end,
    uint vram_prefix,
    uint ring_mask,
    uint ring_guard,
    out bool is_vram,
    out uint slot_tok
) {
    if (tok < vram_prefix) {
        is_vram = true;
        slot_tok = tok;
    } else if (pos_end >= tok && (pos_end - tok) < ring_guard) {
        is_vram = true;
        slot_tok = vram_prefix + (tok & ring_mask);
    } else {
        is_vram = false;
        slot_tok = tok - vram_prefix;
    }
}

// Fixed 8,256-slot MTP layer routing (64 sink + 8,192 pow2 ring):
// `tok >= 64` never overwrites sink slots `[0, 64)`.
uint kv_mtp_slot_resolve(uint tok) {
    return (tok < QSA_KV_MTP_SINK_TOKENS)
        ? tok
        : (QSA_KV_MTP_SINK_TOKENS + (tok & QSA_KV_MTP_RING_MASK));
}

// Exact 64-bit (lo, hi) head index `slot_tok * num_kv_heads + kvh` as `uvec2` (zero i32 wrap).
uvec2 kv_head_index_u64(uint slot_tok, uint kvh, uint num_kv_heads) {
    uint lo, hi;
    umulExtended(slot_tok, num_kv_heads, hi, lo);
    uint carry;
    lo = uaddCarry(lo, kvh, carry);
    hi += carry;
    return uvec2(lo, hi);
}

// Exact 64-bit u32-word offsets into SoA `(codes, sb, s2)` arrays (zero i32 overflow past 174,762).
uvec2 kv_codes_word_off_u64(uint slot_tok, uint kvh) {
    uvec2 head_idx = kv_head_index_u64(slot_tok, kvh, QSA_KV_NUM_KV_HEADS);
    return uvec2(head_idx.x << 5u, (head_idx.y << 5u) | (head_idx.x >> 27u));
}

uvec2 kv_sb_word_off_u64(uint slot_tok, uint kvh) {
    uvec2 head_idx = kv_head_index_u64(slot_tok, kvh, QSA_KV_NUM_KV_HEADS);
    return uvec2(head_idx.x << 2u, (head_idx.y << 2u) | (head_idx.x >> 30u));
}

uvec2 kv_s2_word_off_u64(uint slot_tok, uint kvh) {
    return kv_head_index_u64(slot_tok, kvh, QSA_KV_NUM_KV_HEADS);
}

// Exact interleaved M-RoPE [11, 11, 10] stream index (0 = t, 1 = h, 2 = w) for `pair in 0..31`.
// Uses zero-div `(pair * 11) >> 5 == floor(pair / 3)` exact for all `pair < 32`.
uint kv_mrope_stream_of_pair(uint pair) {
    uint q = (pair * 11u) >> 5u;
    return pair - q * 3u;
}

// ============================================================================
// 3. Pure-Integer E2M1 / UE4M3 Decode & Zero-Div Tie-to-Even Quantization
// ============================================================================

// Exact doubled signed E2M1 value in `[-12, +12]` (true value = return * 2^-1).
// Branchless encoding of `{0, 1, 2, 3, 4, 6, 8, 12}` matching `nvfp4_cpu_math.rs`.
int kv_decode_e2m1_twice(uint nibble) {
    uint mag3 = nibble & 7u;
    uint mag2 = (0xC8643210u >> (mag3 << 2u)) & 0xFu;
    int signed_val = int(mag2);
    return ((nibble & 8u) != 0u) ? -signed_val : signed_val;
}

// Exact dyadic decode of unsigned UE4M3 (`E4M3FN`, clamped `<= 0x7E`, `0x7F` treated as zero).
// True value = `mant_u32 * 2^exp2_i32`.
void kv_decode_ue4m3_dyadic(uint byte_u32, out uint mant_u32, out int exp2_i32) {
    uint abs7 = byte_u32 & 0x7Fu;
    if (abs7 == 0u || abs7 >= 0x7Fu) {
        mant_u32 = 0u;
        exp2_i32 = 0;
        return;
    }
    uint exp_raw = abs7 >> 3u;
    uint frac = abs7 & 7u;
    if (exp_raw == 0u) {
        mant_u32 = frac;
        exp2_i32 = -9;
    } else {
        mant_u32 = 8u + frac;
        exp2_i32 = int(exp_raw) - 10;
    }
}

// Exact zero-division power-of-2 per-head scale `s2` from maximum absolute BF16 magnitude.
// Maps all 128/128 normalized BF16 mantissas into `(1344, 2688]` (`0` clip, `0` div).
void kv_s2_zero_div_from_bf16_vmax(
    uint vmax_bf16_abs_u16,
    out uint s2_f32_bits,
    out int s2_exp2_i32
) {
    uint abs_b = vmax_bf16_abs_u16 & 0x7FFFu;
    if (abs_b == 0u) {
        s2_f32_bits = 0x3F800000u; // 1.0f
        s2_exp2_i32 = 0;
        return;
    }
    uint exp_raw = (abs_b >> 7u) & 0xFFu;
    uint mant8 = (exp_raw == 0u) ? (abs_b & 0x7Fu) : (0x80u | (abs_b & 0x7Fu));
    int floor_log2;
    if (exp_raw == 0u) {
        int msb = findMSB(mant8);
        floor_log2 = -133 + msb;
        mant8 <<= uint(7 - msb);
    } else {
        floor_log2 = int(exp_raw) - 127;
    }
    int shift_exp = floor_log2 - 11;
    if (16u * mant8 > 2688u) {
        shift_exp += 1;
    }
    if (shift_exp < -126) shift_exp = -126;
    if (shift_exp > 127)  shift_exp = 127;
    s2_exp2_i32 = shift_exp;
    s2_f32_bits = uint(shift_exp + 127) << 23u;
}

// Exact zero-division tie-to-even E2M1 magnitude selector (`k in 0..7`).
// Uses midpoints `[1, 3, 5, 7, 10, 14, 20] = 4 * {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}`,
// with `<=` for even indices `{0, 2, 4, 6}` and `<` for odd indices `{1, 3, 5, 7}`.
// Certified by `nvfp4_kv_quant_zero_div_midpoint_tie_even_and_ue4m3_no_nan_exact`.
uint kv_quantize_e2m1_mag_tie_even_u64(BitLockU64 lhs, BitLockU64 scale) {
    BitLockU64 s1  = scale;
    BitLockU64 s2  = bitlock_u64_shl(scale, 1u);
    BitLockU64 s4  = bitlock_u64_shl(scale, 2u);
    BitLockU64 s3  = bitlock_u64_add(s2, s1);
    BitLockU64 s5  = bitlock_u64_add(s4, s1);
    BitLockU64 s7  = bitlock_u64_add(s4, s3);
    BitLockU64 s10 = bitlock_u64_shl(s5, 1u);
    BitLockU64 s14 = bitlock_u64_shl(s7, 1u);
    BitLockU64 s20 = bitlock_u64_shl(s10, 1u);

    if (bitlock_u64_ge(s1, lhs))  return 0u;
    if (bitlock_u64_gt(s3, lhs))  return 1u;
    if (bitlock_u64_ge(s5, lhs))  return 2u;
    if (bitlock_u64_gt(s7, lhs))  return 3u;
    if (bitlock_u64_ge(s10, lhs)) return 4u;
    if (bitlock_u64_gt(s14, lhs)) return 5u;
    if (bitlock_u64_ge(s20, lhs)) return 6u;
    return 7u;
}

// Clamp candidate UE4M3 byte strictly into `0x00..0x7E` (0x7F/0xFF NaN strictly banned).
uint kv_clamp_ue4m3_no_nan(uint candidate_byte) {
    return min(candidate_byte & 0x7Fu, QSA_KV_UE4M3_MAX_FINITE);
}

// Quantize one 16-element BF16 block (packed as `8 x u32`: low = even elem, high = odd elem)
// into 2 packed `u32` E2M1 nibble words (8 B) + 1 NaN-free `UE4M3` byte (`0x00..0x7E`)
// given the per-head power-of-two scale exponent `s2_exp2_i32`.
// Zero OpTypeFloat, zero division, exact tie-to-even midpoint quantization.
void kv_quantize_nvfp4_block16_int(
    uint x_bf16_pairs[8],
    int s2_exp2_i32,
    out uint codes_u32[2],
    out uint sb_byte_u32
) {
    // Pass 1: find exact maximum BF16 magnitude in the block (bit-compare exact for non-neg BF16).
    uint bmax_bf16 = 0u;
    for (uint pair_idx = 0u; pair_idx < 8u; ++pair_idx) {
        uint p = x_bf16_pairs[pair_idx];
        uint e0 = p & 0x7FFFu;
        uint e1 = (p >> 16u) & 0x7FFFu;
        if (e0 < 0x7F80u) bmax_bf16 = max(bmax_bf16, e0);
        if (e1 < 0x7F80u) bmax_bf16 = max(bmax_bf16, e1);
    }

    if (bmax_bf16 == 0u) {
        codes_u32[0] = 0u;
        codes_u32[1] = 0u;
        sb_byte_u32 = 0u;
        return;
    }

    // Derive exact UE4M3 block scale targeting `bmax / (6 * s2)` with ceil clamp to `0x7E`.
    uint bmax_exp = (bmax_bf16 >> 7u) & 0xFFu;
    uint bmax_m8 = (bmax_exp == 0u) ? (bmax_bf16 & 0x7Fu) : (0x80u | (bmax_bf16 & 0x7Fu));
    int bmax_e2 = (bmax_exp == 0u) ? -133 : (int(bmax_exp) - 134);
    int rel_e2 = bmax_e2 - s2_exp2_i32; // value / s2 = bmax_m8 * 2^rel_e2

    // Choose UE4M3 byte via binary/exponent positioning: target `mant * 2^(exp - 10) >= bmax / 6`.
    // Equivalent integer check: `mant * 6 * 2^(exp - 10) >= bmax_m8 * 2^rel_e2`.
    uint sb_raw = 0u;
    int msb_m = findMSB(bmax_m8);
    // Floor log2(bmax / (6 * s2)): since 4 < 6 < 8, `rel_e2 + msb_m - 3` is safe lower seed.
    int sb_floor_log2 = rel_e2 + msb_m - 3;
    int sb_exp_field = clamp(sb_floor_log2 + 7, 0, 15);
    uint sb_best = QSA_KV_UE4M3_MAX_FINITE;
    for (int step = 0; step < 3; ++step) {
        int cand_e = clamp(sb_exp_field + step, 0, 15);
        uint cand_base = uint(cand_e) << 3u;
        uint cand_mant_min = (cand_e == 0) ? 1u : 8u;
        uint cand_mant_max = (cand_e == 15) ? 14u : 15u;
        int cand_e2 = (cand_e == 0) ? -9 : (cand_e - 10);
        // Find smallest `m in [cand_mant_min..cand_mant_max]` such that
        // `6 * m * 2^cand_e2 >= bmax_m8 * 2^rel_e2` (exact integer, zero division, zero float).
        int diff = rel_e2 - cand_e2;
        if (diff >= 0 && diff <= 20) {
            uint num = bmax_m8 << uint(diff);
            if (6u * cand_mant_max >= num) {
                uint req_mant = cand_mant_max;
                for (uint m = cand_mant_min; m <= cand_mant_max; ++m) {
                    if (6u * m >= num) {
                        req_mant = m;
                        break;
                    }
                }
                sb_best = cand_base | ((cand_e == 0) ? req_mant : (req_mant - 8u));
                break;
            }
        } else if (diff < 0) {
            uint neg_diff = uint(min(-diff, 20));
            uint factor = 6u << neg_diff;
            if (factor * cand_mant_max >= bmax_m8) {
                uint req_mant = cand_mant_max;
                for (uint m = cand_mant_min; m <= cand_mant_max; ++m) {
                    if (factor * m >= bmax_m8) {
                        req_mant = m;
                        break;
                    }
                }
                sb_best = cand_base | ((cand_e == 0) ? req_mant : (req_mant - 8u));
                break;
            }
        }
    }
    sb_raw = kv_clamp_ue4m3_no_nan(sb_best);
    sb_byte_u32 = sb_raw;

    uint sb_mant;
    int sb_e2;
    kv_decode_ue4m3_dyadic(sb_raw, sb_mant, sb_e2);
    if (sb_mant == 0u) {
        codes_u32[0] = 0u;
        codes_u32[1] = 0u;
        return;
    }
    int total_scale_e2 = sb_e2 + s2_exp2_i32;

    // Pass 2: encode all 16 elements with exact zero-div tie-to-even midpoint compares.
    uint packed0 = 0u;
    uint packed1 = 0u;
    for (uint elem_idx = 0u; elem_idx < 16u; ++elem_idx) {
        uint word = x_bf16_pairs[elem_idx >> 1u];
        uint bf = ((elem_idx & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u);
        uint sign_bit = (bf >> 15u) << 3u;
        uint abs_b = bf & 0x7FFFu;
        uint nib = 0u;
        if (abs_b != 0u && abs_b < 0x7F80u) {
            uint e_raw = (abs_b >> 7u) & 0xFFu;
            uint m8 = (e_raw == 0u) ? (abs_b & 0x7Fu) : (0x80u | (abs_b & 0x7Fu));
            int x_e2 = (e_raw == 0u) ? -133 : (int(e_raw) - 134);
            // Compare `4 * m8 * 2^x_e2` against `mid * sb_mant * 2^total_scale_e2`.
            int delta_e2 = (x_e2 + 2) - total_scale_e2;
            BitLockU64 lhs;
            BitLockU64 sc;
            if (delta_e2 >= 0) {
                uint sh = uint(min(delta_e2, 55));
                lhs = bitlock_u64_shl(bitlock_u64_from_u32(m8), sh);
                sc  = bitlock_u64_from_u32(sb_mant);
            } else {
                uint sh = uint(min(-delta_e2, 55));
                lhs = bitlock_u64_from_u32(m8);
                sc  = bitlock_u64_shl(bitlock_u64_from_u32(sb_mant), sh);
            }
            uint mag_code = kv_quantize_e2m1_mag_tie_even_u64(lhs, sc);
            nib = (mag_code == 0u) ? 0u : (sign_bit | mag_code);
        }
        uint dst_shift = (elem_idx & 7u) << 2u;
        if (elem_idx < 8u) {
            packed0 |= (nib << dst_shift);
        } else {
            packed1 |= (nib << dst_shift);
        }
    }
    codes_u32[0] = packed0;
    codes_u32[1] = packed1;
}

// ============================================================================
// 4. Exact Pure-Integer Q*K^T Block-16 Dot, StickyAccI64 Head Merge & V Unpack
// ============================================================================

// Exact block-16 `E2M1_DOUBLED_SIGNED * Q_mant_i32 * UE4M3_mant` dot product (`<= 734,400 < 2^20`,
// strictly inside `i32` per `nvfp4_kv_qk_dot_i32_block_and_sticky_i64_merge_no_overflow`).
// Returns exact scaled integer sum; true value = `return * 2^(block_exp2_i32)`.
// Caller passes per-lane `q_mant_signed[16]` aligned to `q_common_exp2` (in `[-255, 255]`).
int kv_qk_dot_block16_i32(
    int q_mant_signed[16],
    int q_common_exp2,
    uint k_codes_u32[2],
    uint k_sb_byte_u32,
    out int block_exp2_i32
) {
    uint sb_mant;
    int sb_e2;
    kv_decode_ue4m3_dyadic(k_sb_byte_u32, sb_mant, sb_e2);
    if (sb_mant == 0u) {
        block_exp2_i32 = 0;
        return 0;
    }
    int dot16 = 0;
    for (uint elem_idx = 0u; elem_idx < 16u; ++elem_idx) {
        uint word = (elem_idx < 8u) ? k_codes_u32[0] : k_codes_u32[1];
        uint nib = (word >> ((elem_idx & 7u) << 2u)) & 0xFu;
        dot16 += kv_decode_e2m1_twice(nib) * q_mant_signed[elem_idx];
    }
    // `E2M1_DOUBLED_SIGNED` has an implicit factor of `2^-1`.
    block_exp2_i32 = q_common_exp2 + sb_e2 - 1;
    return dot16 * int(sb_mant);
}

// Applies per-head `s2_k` (`FP32` bits -> exact dyadic) and attention scale `1/sqrt(256) = 2^-4`
// (exact exponent shift `exp2 -= 4`, zero multiply, zero float) onto a head's `StickyAccI64` sum.
StickyAccI64 kv_apply_head_s2_and_inv_sqrt256(StickyAccI64 head_sum_i64, uint s2_f32_bits) {
    StickyAccI64 s2_acc = unpack_ieee_f32_bits_to_sticky_i64(s2_f32_bits);
    if (bitlock_i64_is_zero(head_sum_i64.acc) || bitlock_i64_is_zero(s2_acc.acc)) {
        return sticky_acc_i64_zero();
    }
    uint s2_mag = bitlock_u64_lo32(bitlock_u64_abs_i64(s2_acc.acc));
    uint s2_neg = bitlock_i64_is_neg(s2_acc.acc) ? BITLOCK_POST_SCALE_FLAG_NEGATIVE : 0u;
    StickyAccI64 scaled = apply_int_post_scale_sticky_i64(
        head_sum_i64,
        s2_mag,
        s2_acc.exp2 + 24,
        s2_neg
    );
    // Exact `1 / sqrt(256) = 1 / 16 = 2^-4` shift.
    scaled.exp2 -= 4;
    return scaled;
}

// Unpacks one 16-element V block into exact doubled signed values multiplied by `UE4M3` mantissa
// (`|out[j]| <= 12 * 15 = 180`), with shared `block_exp2_i32 = sb_e2 + s2_exp2 - 1`.
// Exact for `P * V` accumulation inside `StickyAccI64` (zero float unpack, zero double-rounding).
void kv_unpack_v_block16_dyadic(
    uint v_codes_u32[2],
    uint v_sb_byte_u32,
    int v_s2_exp2_i32,
    out int v_scaled_i32[16],
    out int v_block_exp2_i32
) {
    uint sb_mant;
    int sb_e2;
    kv_decode_ue4m3_dyadic(v_sb_byte_u32, sb_mant, sb_e2);
    if (sb_mant == 0u) {
        for (uint elem_idx = 0u; elem_idx < 16u; ++elem_idx) {
            v_scaled_i32[elem_idx] = 0;
        }
        v_block_exp2_i32 = 0;
        return;
    }
    int sm = int(sb_mant);
    for (uint elem_idx = 0u; elem_idx < 16u; ++elem_idx) {
        uint word = (elem_idx < 8u) ? v_codes_u32[0] : v_codes_u32[1];
        uint nib = (word >> ((elem_idx & 7u) << 2u)) & 0xFu;
        v_scaled_i32[elem_idx] = kv_decode_e2m1_twice(nib) * sm;
    }
    v_block_exp2_i32 = sb_e2 + v_s2_exp2_i32 - 1;
}

#endif // BITLOCK_GPU_VULKAN_QSA_NVFP4_KV_COMMON_GLSL
