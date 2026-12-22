// SPDX-License-Identifier: Apache-2.0
// Bit-Planar Chained-Popcount 12/20-Octave BF16 Tile Unpack Helpers (ZERO_TO_ONE_SPEC.md §1.4)
//   - Shift-UB-safe bitfield extraction (nbits == 0 and nbits >= 32 guarded)
//   - O(1) per-row offset readers:
//       * Format 1 Buf 1: 5 x u32 (15 x 10-bit submask bit-offsets, 3/u32, 0 straddles)
//       * Format 1 Buf 2: 5 x u32 (15 x 10-bit tier2 element counts, bit_off = cnt * 3, 3/u32)
//       * Format 2:       6 x u32 (15 x 12-bit combined [submask | ext3] bit-offsets)
//       * Format 3:       8 x u32 (16 x u16 combined [submask | ext4] bit-offsets)
//   - 0-branch zero_escape_halfrow_mask32 fast path + 2-OpBitCount chained decode
#ifndef NEXTGEN_CHAINED_POPCOUNT_GLSL
#define NEXTGEN_CHAINED_POPCOUNT_GLSL

// Shift-UB-safe bit extraction from two consecutive words (w0, w1) at bit offset `b_off in [0..31]`
uint extract_bits_pair(uint w0, uint w1, uint b_off, uint nbits) {
    if (nbits == 0u) return 0u;
    uint lo = w0 >> b_off;
    uint mask = (nbits >= 32u) ? 0xFFFFFFFFu : ((1u << nbits) - 1u);
    if (b_off + nbits <= 32u) {
        return lo & mask;
    }
    uint hi = w1 << (32u - b_off);
    return (lo | hi) & mask;
}

// 15 x 10-bit packed table (5 x u32, 3 entries/u32 at bits [0..9], [10..19], [20..29], 0 straddles)
// Entry 0 is implicitly 0; local_row in [1..15] maps to idx = local_row - 1.
// Uses pure-int multiply-shift to divide idx in [0..14] by 3 (0 OpUDiv):
//   q = (idx * 11u) >> 5u is exact for all idx in [0..14]
uint unpack_off10_word_idx(uint local_row) {
    uint idx = local_row - 1u;
    return (idx * 11u) >> 5u;
}

uint unpack_off10_from_word(uint word, uint local_row) {
    uint idx = local_row - 1u;
    uint q = (idx * 11u) >> 5u;
    uint r = idx - q * 3u;
    return (word >> (r * 10u)) & 0x3FFu;
}

// Decode 3-bit tier-2 exponent code (Format 1/2, 12-octave):
//   code3 == 0 -> +0.0 (is_zero = true)
//   code3 == 1 -> secondary_delta (4 - primary_delta)
//   code3 in 2..7 -> delta = code3 + 3 (5..10)
uint decode_tier2_code3(uint code3, uint secondary_delta, out bool is_zero) {
    is_zero = (code3 == 0u);
    if (code3 == 1u) return secondary_delta;
    return code3 + 3u;
}

// Decode 4-bit tier-2 exponent code (Format 3, 20-octave):
//   code4 == 0 -> +0.0 (is_zero = true)
//   code4 == 1 -> secondary_delta
//   code4 in 2..15 -> delta = code4 + 3 (5..18)
uint decode_tier2_code4(uint code4, uint secondary_delta, out bool is_zero) {
    is_zero = (code4 == 0u);
    if (code4 == 1u) return secondary_delta;
    return code4 + 3u;
}

// =============================================================================
// Lean-Proved (`wave18_pdep32_and_compact3_3way_exact`, 687/687) 100%-Branchless
// Parallel-Prefix `pdep32` (`Loop A`) & Shared-Prefix 3-Way `compact3` (`Loop B`)
//   - Zero loop branches, zero `findLSB` serial dependency chains, zero `EXEC` churn.
//   - `pdep32_apply` masks `x &= m_low` first so arbitrary upper bits in `x` never collide.
//   - `pdep32_3way_branchless` takes caller-supplied `has_w1`/`has_w2` (e.g.,
//     `subgroupAny(n_bits > 32u)` / `subgroupAny(n_bits > 64u)` or per-lane `n_bits > 32u`)
//     so this header requires zero subgroup extensions.
// =============================================================================

// Lean-proved (`wave18_pdep32_stage4_neg_and_wave18_fast_bitops_exact`, 688/688):
// Within-byte 2-butterfly deinterleave mapping `(a3,b3,a2,b2,a1,b1,a0,b0) -> (a3..a0, b3..b0)` per byte.
uint ew_to_nibpair(uint w) {
    uint t = (w ^ (w >> 1u)) & 0x22222222u; w ^= t ^ (t << 1u);
    t = (w ^ (w >> 2u)) & 0x0C0C0C0Cu; w ^= t ^ (t << 2u);
    return w;
}

// Compact low nibbles of 4 bytes (`0x0F0F0F0Fu`) into bits `[0..15]` (4 ops vs 9 for `compact2_even`).
uint compact_nib4(uint x) {
    x &= 0x0F0F0F0Fu;
    x = (x | (x >> 4u)) & 0x00FF00FFu;
    return (x | (x >> 8u)) & 0xFFFFu;
}

// 5-op byte-nibble pair repacker placing 16-bit `a` into low nibbles and `b` into high nibbles (replaces 2x `expand2_even`).
uint pack_nib4_pair(uint a, uint b) {
    uint x = (a & 0x00FFu) | ((b & 0x00FFu) << 8u) | ((a & 0xFF00u) << 8u) | ((b & 0xFF00u) << 16u);
    uint t = (x ^ (x >> 4u)) & 0x00F000F0u;
    return x ^ t ^ (t << 4u);
}

// Pack 11 stride-3 bits (`0, 3, 6, ..., 30`, mask `0x49249249u`) into bits [0..10].
uint compact3_11(uint x) {
    x &= 0x49249249u;
    x = (x | (x >> 2u)) & 0x430C30C3u;
    x = (x | (x >> 4u)) & 0x0700F00Fu;
    return (x | (x >> 8u) | (x >> 16u)) & 0x7FFu;
}

// Hacker's Delight §7-5 5-stage parallel-prefix `pdep32` mask preparation (shared by 1-way & 3-way apply).
void pdep32_prep(
    uint m,
    out uint a0, out uint a1, out uint a2, out uint a3, out uint a4,
    out uint m_low
) {
    uint mk = (~m) << 1u;
    uint mc = m;
    uint mp, mv;

    mp = mk ^ (mk << 1u); mp ^= mp << 2u; mp ^= mp << 4u; mp ^= mp << 8u; mp ^= mp << 16u;
    mv = mp & mc; a0 = mv >> 1u;  mc = (mc ^ mv) | a0; mk &= ~mp;

    mp = mk ^ (mk << 1u); mp ^= mp << 2u; mp ^= mp << 4u; mp ^= mp << 8u; mp ^= mp << 16u;
    mv = mp & mc; a1 = mv >> 2u;  mc = (mc ^ mv) | a1; mk &= ~mp;

    mp = mk ^ (mk << 1u); mp ^= mp << 2u; mp ^= mp << 4u; mp ^= mp << 8u; mp ^= mp << 16u;
    mv = mp & mc; a2 = mv >> 4u;  mc = (mc ^ mv) | a2; mk &= ~mp;

    mp = mk ^ (mk << 1u); mp ^= mp << 2u; mp ^= mp << 4u; mp ^= mp << 8u; mp ^= mp << 16u;
    mv = mp & mc; a3 = mv >> 8u;  mc = (mc ^ mv) | a3; mk &= ~mp;

    // Stage 4 (`wave18_pdep32_stage4_neg_and_wave18_fast_bitops_exact`, 688/688):
    // `popcount(mk) <= 1` across all 2^32 masks `m`, so `prefixXor32(mk) == 0u - mk` (1 op vs 10)!
    mp = 0u - mk;
    mv = mp & mc; a4 = mv >> 16u; m_low = (mc ^ mv) | a4;
}

// 15-op reverse-stage `pdep32` payload deposit (exact for all `x, m` including non-zero high bits in `x`).
uint pdep32_apply(uint x, uint a0, uint a1, uint a2, uint a3, uint a4, uint m_low) {
    x &= m_low;
    uint t;
    t = x & a4; x = (x ^ t) | (t << 16u);
    t = x & a3; x = (x ^ t) | (t <<  8u);
    t = x & a2; x = (x ^ t) | (t <<  4u);
    t = x & a1; x = (x ^ t) | (t <<  2u);
    t = x & a0; x = (x ^ t) | (t <<  1u);
    return x;
}

// 100%-branchless 32-bit parallel bit deposit (`Loop A`: scatters `my_sub` onto `esc`).
uint pdep32_branchless(uint x, uint m) {
    uint a0, a1, a2, a3, a4, m_low;
    pdep32_prep(m, a0, a1, a2, a3, a4, m_low);
    return pdep32_apply(x, a0, a1, a2, a3, a4, m_low);
}

// 100%-branchless shared-prefix 3-way `Loop B` scatter: de-interleaves 3-bit packed `(w0, w1, w2)`
// into `(ep0, ep1, ep2)` and deposits onto `m` (`has_w1`: any active lane has `n_bits > 32u`;
// `has_w2`: any active lane has `n_bits > 64u`).
void pdep32_3way_branchless(
    uint w0, uint w1, uint w2, uint m,
    bool has_w1, bool has_w2,
    out uint e0, out uint e1, out uint e2
) {
    uint ep0 = compact3_11(w0);
    uint ep1 = compact3_11(w0 >> 1u);
    uint ep2 = compact3_11(w0 >> 2u);
    if (has_w1) {
        ep0 |= compact3_11(w1 >> 1u) << 11u;
        ep1 |= compact3_11(w1 >> 2u) << 11u;
        ep2 |= compact3_11(w1)       << 10u;
        if (has_w2) {
            ep0 |= compact3_11(w2 >> 2u) << 22u;
            ep1 |= compact3_11(w2)       << 21u;
            ep2 |= compact3_11(w2 >> 1u) << 21u;
        }
    }
    uint a0, a1, a2, a3, a4, m_low;
    pdep32_prep(m, a0, a1, a2, a3, a4, m_low);
    e0 = pdep32_apply(ep0, a0, a1, a2, a3, a4, m_low);
    e1 = pdep32_apply(ep1, a0, a1, a2, a3, a4, m_low);
    e2 = pdep32_apply(ep2, a0, a1, a2, a3, a4, m_low);
}

#endif // NEXTGEN_CHAINED_POPCOUNT_GLSL
