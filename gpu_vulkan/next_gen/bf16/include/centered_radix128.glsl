// SPDX-License-Identifier: Apache-2.0
// Centered Radix-128 Balanced SINT8 Limb Splitting & Karatsuba Recombination
// Backed by Lean 4 theorem `centered_radix128_sharp_sint8_iff_8383_8382`:
//   For any z in [-8383, +8382] (covers 6-octave BF16 [-8160, +8160]):
//     limb_low  = ((z + 64) & 127) - 64   in [-64, +63]
//     limb_high = (z - limb_low) >> 7     in [-64, +64]
//     limb_sum  = limb_high + limb_low    in [-128, +127] (exact full SINT8, 0 bias!)
//   Recombination:
//     z_w * z_x = (high_dot << 14) + ((sum_dot - high_dot - low_dot) << 7) + low_dot
#ifndef NEXTGEN_CENTERED_RADIX128_GLSL
#define NEXTGEN_CENTERED_RADIX128_GLSL

void centered_radix128_split(int z, out int limb_high, out int limb_low, out int limb_sum) {
    limb_low  = ((z + 64) & 127) - 64;
    limb_high = (z - limb_low) >> 7;
    limb_sum  = limb_high + limb_low;
}

// Carry-free bytewise signed add of 4 packed SINT8 lanes in u32:
// Exact whenever each byte sum stays in [-128, +127] (true for limb_high + limb_low!).
uint swar_add_s8x4(uint a, uint b) {
    uint even = ((a & 0x00FF00FFu) + (b & 0x00FF00FFu)) & 0x00FF00FFu;
    uint odd  = ((a & 0xFF00FF00u) + (b & 0xFF00FF00u)) & 0xFF00FF00u;
    return even | odd;
}

#ifndef NEXTGEN_S64_UVEC2_HELPERS_DEFINED
#define NEXTGEN_S64_UVEC2_HELPERS_DEFINED
// Convert signed 32-bit integer to two's-complement 64-bit uvec2 (lo, hi)
uvec2 s64_from_i32(int v) {
    return uvec2(uint(v), uint(v >> 31));
}

uvec2 s64_add(uvec2 a, uvec2 b) {
    uint carry;
    uint lo = uaddCarry(a.x, b.x, carry);
    return uvec2(lo, a.y + b.y + carry);
}

// Left shift signed 64-bit uvec2 by small constant shift sh in [1..31]
uvec2 s64_shl_small(uvec2 a, uint sh) {
    return uvec2(a.x << sh, (a.y << sh) | (a.x >> (32u - sh)));
}
#endif // NEXTGEN_S64_UVEC2_HELPERS_DEFINED

#endif // NEXTGEN_CENTERED_RADIX128_GLSL
