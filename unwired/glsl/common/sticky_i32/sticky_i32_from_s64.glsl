// SPDX-License-Identifier: Apache-2.0
// Rescued unwired helper (`A15-016`, originally in `gpu_vulkan/next_gen/include/sticky_i32.glsl:238-277`).
// Pure-u32 signed 64-bit `(lo, hi)` -> canonical `< 2^29` StickyAccI32 (0 cross-width includes).
// Backed by `wave110_format1_swar_shifted_tail_coopmat_horner_and_wg256_4pair_exact` (`sticky_i32_from_s64_lt48`).
//
// Requires: `StickyAccI32`, `sticky_i32_zero()`, `STICKY32_FLAG_NONZERO` (in `sticky_i32.glsl`).

StickyAccI32 sticky_i32_from_s64(uvec2 s64, int exp2) {
    if ((s64.x | s64.y) == 0u) return sticky_i32_zero();
    uint sign = s64.y >> 31u;
    uvec2 mag = s64;
    if (sign != 0u) {
        uint c;
        uint lo = uaddCarry(~s64.x, 1u, c);
        mag = uvec2(lo, ~s64.y + c);
    }
    uint m;
    if (mag.y != 0u) {
        int msb_hi = findMSB(mag.y);
        uint ovf = uint(msb_hi + 4);
        if (ovf < 32u) {
            uint dropped = mag.x << (32u - ovf);
            m = (mag.y << (32u - ovf)) | (mag.x >> ovf) | uint(dropped != 0u);
        } else {
            uint sh = ovf - 32u;
            uint dropped_hi = (sh == 0u) ? 0u : (mag.y << (32u - sh));
            m = (mag.y >> sh) | uint((dropped_hi | mag.x) != 0u);
        }
        exp2 += int(ovf);
    } else {
        int msb = findMSB(mag.x);
        if (msb >= 29) {
            uint ovf = uint(msb - 28);
            m = (mag.x >> ovf) | uint((mag.x << (32u - ovf)) != 0u);
            exp2 += int(ovf);
        } else {
            m = mag.x;
        }
    }
    StickyAccI32 r;
    r.mag = m;
    r.exp2 = exp2;
    r.flags = sign | STICKY32_FLAG_NONZERO;
    return r;
}
