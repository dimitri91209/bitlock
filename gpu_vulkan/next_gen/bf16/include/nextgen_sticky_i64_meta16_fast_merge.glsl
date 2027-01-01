// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//
// Canonical Single-Definition Zero-Mux SignedExactI64 / StickyAccI64 Meta16 Fast-Merge Header
//   Used by: gpu_vulkan/next_gen/{bf16,fp16,fp8,int8,gptq_int4,nvfp4}/**
//   Calls:   sticky_i64_uvec2.glsl, subtractive_radix128_common.glsl
//   Proofs:  proofs/BitLock/NextGenLosslessOperational.lean
//              (`wave110_shifted_tail_fused_signed_exact_i64_and_staging_exact`),
//            proofs/BitLock/NextGenExactKulischFallback.lean
//              (`meta16_13_dirty_and_nvfp4_meta16_dirty_sound`,
//               `tracked_meta16_err_enc_upper_bound_sound`)
//   Architecture (Core Rules 2, 4, 14):
//     - Extracted verbatim from `subtractive_seven_octave_tile_decode.glsl` so all 6 StickyAccI64
//       dtypes share ONE canonical fast-path merge + single-site cold fallback (`0` code duplication).
//     - Callers accumulate `slow_slot_mask` across unrolled fast-merge loops and invoke
//       `slow_merge_signed_s64_into_meta16_slot` at strictly ONE rolled `while (wave_slow_mask != 0u)`
//       call site (`0` multi-site `sticky_merge_i64` ISA bloat; `R4`).
#ifndef NEXTGEN_STICKY_I64_META16_FAST_MERGE_GLSL
#define NEXTGEN_STICKY_I64_META16_FAST_MERGE_GLSL

#include "sticky_i64_uvec2.glsl"
#include "subtractive_radix128_common.glsl"

// Fast-path-only branchless merge of a finite signed 64-bit dot (`|total_s64| < 2^48`) into a compact
// `(slot_mag, slot_meta16)` accumulator slot using Lean-proved `sticky_i64_try_merge_signed_fast`.
// Low 2-bit tag encoding in `slot_meta16`:
//   0 = exact zero, 1 = `SignedExactI64` (`STICKY64_FLAG_SIGNED_EXACT`), 2 = `+StickyAccI64`, 3 = `-StickyAccI64`.
// Returns `true` iff this lane must fall back to `slow_merge_signed_s64_into_meta16_slot`.
bool try_merge_signed_s64_fast_meta16_slot(
    inout uvec2 slot_mag,
    inout uint  slot_meta16,
    uint        tracked_max_err_enc,
    uvec2       total_s64,
    int         term_exp2,
    bool        term_active
) {
    uint cur_tag     = slot_meta16 & 3u;
    int  cur_exp2    = unpack_finite_sticky_meta16_exp2(slot_meta16);
    uint cur_flags   = (cur_tag == 1u)
        ? STICKY64_FLAG_SIGNED_EXACT
        : unpack_finite_sticky_meta16_flags_tracked(slot_meta16, tracked_max_err_enc);
    uvec3 cur_packed = sticky_i64_pack_raw_uvec3(slot_mag, cur_exp2, cur_flags);
    uvec3 next_packed;
    bool need_slow   = sticky_i64_try_merge_signed_fast(cur_packed, total_s64, term_exp2, term_active, next_packed);
    if (term_active && !need_slow) {
        uint next_flags = sticky_i64_unpack_meta32_flags(next_packed.z);
        uint next_tag   = (next_flags == STICKY64_FLAG_SIGNED_EXACT) ? 1u : (next_flags & 3u);
        slot_mag        = next_packed.xy;
        slot_meta16     = pack_signed_exact_meta16(next_packed.z, next_tag);
    }
    return need_slow;
}

// Cold-path exact `sticky_merge_i64` fallback for a `(slot_mag, slot_meta16)` slot (handles both
// `SignedExactI64` tag=1 and normalized/dirty `StickyAccI64` tags 0/2/3).
void slow_merge_signed_s64_into_meta16_slot(
    inout uvec2 slot_mag,
    inout uint  slot_meta16,
    inout uint  tracked_max_err_enc,
    uvec2       total_s64,
    int         term_exp2
) {
    uint cur_tag          = slot_meta16 & 3u;
    int  cur_exp2         = unpack_finite_sticky_meta16_exp2(slot_meta16);
    uint cur_flags        = (cur_tag == 1u)
        ? STICKY64_FLAG_SIGNED_EXACT
        : unpack_finite_sticky_meta16_flags_tracked(slot_meta16, tracked_max_err_enc);
    StickyAccI64 prev_acc = (slot_meta16 == 0u)
        ? sticky_i64_zero()
        : sticky_i64_unpack_any_uvec3(sticky_i64_pack_raw_uvec3(slot_mag, cur_exp2, cur_flags));
    StickyAccI64 term_acc = sticky_i64_from_s64_lt48(total_s64, term_exp2);
    StickyAccI64 merged   = sticky_merge_i64(prev_acc, term_acc);
    slot_mag              = merged.mag;
    slot_meta16           = pack_finite_sticky_meta16_tracked(merged.exp2, merged.flags, tracked_max_err_enc);
}

// Convert a compact `(slot_mag, slot_meta16)` slot (either `SignedExactI64` tag=1 or normalized/dirty `StickyAccI64`)
// into canonical `StickyAccI64` for final output / Split-K partial store.
StickyAccI64 unpack_meta16_slot_to_sticky(uvec2 slot_mag, uint slot_meta16, uint tracked_max_err_enc) {
    if (slot_meta16 == 0u) {
        return sticky_i64_zero();
    }
    uint tag        = slot_meta16 & 3u;
    int  exp2_val   = unpack_finite_sticky_meta16_exp2(slot_meta16);
    uint full_flags = (tag == 1u)
        ? STICKY64_FLAG_SIGNED_EXACT
        : unpack_finite_sticky_meta16_flags_tracked(slot_meta16, tracked_max_err_enc);
    return sticky_i64_unpack_any_uvec3(sticky_i64_pack_raw_uvec3(slot_mag, exp2_val, full_flags));
}

#endif // NEXTGEN_STICKY_I64_META16_FAST_MERGE_GLSL
