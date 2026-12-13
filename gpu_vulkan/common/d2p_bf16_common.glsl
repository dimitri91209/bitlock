// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_D2P_BF16_COMMON_GLSL
#define LSI4_GPU_VULKAN_D2P_BF16_COMMON_GLSL

// gpu_vulkan/common/d2p_bf16_common.glsl — Shared Pure-Integer 32-Bit / uvec2 Helpers for the
// Universal Vulkan 1.3+ Pure-Integer BF16 (U-D2P-BF16(4), 1,424 B/tile) Runtime.
//
// Required extensions in caller .comp (before #include):
//   #extension GL_KHR_shader_subgroup_basic      : require
//   #extension GL_KHR_shader_subgroup_arithmetic : require
//   #extension GL_KHR_shader_subgroup_shuffle    : require
//   #extension GL_KHR_shader_subgroup_ballot     : require
//
// What this module computes:
//   1. Tile & 64K-chunked Row-CSR bit unpackers (row exponent anchor eTop, pa8 + 3-bit m_lo3
//      reconstruction to dense signed int16, packed SINT8 two-limb pairs, 3-constant-shift BF16
//      pairs, Pass-1 draft SINT8x4, and 32-bit chunked Row-CSR column/payload decoding).
//   2. Pure-integer BF16 dyadic decomposition, 2-bit IEEE-754 non-finite lattice arithmetic,
//      8-octave activation slicing (slice_bfp16_act_lane), two-limb SINT8 splitting, and
//      total-order uint32 key mapping (for ExactFunnel atomicMax).
//   3. 4-pass SINT8xSINT8 Horner 32-bit combiner (to StickyAccI64) and uvec2 findLSB iterator
//      for 64-lane activation escape masks.
//   4. 16-byte Stage2DirtyRecord packing/unpacking, dirty-tracking sticky merge, Voronoi 1-pass
//      exactness gate, pure-uvec2 single-step BF16 RNE encoder, atomic halfword BF16 store macro,
//      and O(1)-register 20-stripe bottom-up cold sliding-window reducers.
//   5. ExactFunnel directed upward/downward StickyAccI64 merges, ceiling uvec2 multiplication
//      (via umulExtended), 32-bit uvec2 ceiling integer square root, and positive FP32 ceiling
//      pack/unpack helpers.
//
// Used by:
//   - All 13 U-D2P-BF16(4) compute shaders under gpu_vulkan/{epilogue,gemv,gemm,funnel,conv,moe}/
//
// Calls:
//   - Primitives in gpu_vulkan/include/{common_types, sticky_int64_accumulator}.glsl and
//     gpu_vulkan/common/dot_and_coopmat_ops.glsl (0 unused subgroup_ops.glsl LDS arrays).

#include "common_types.glsl"
#include "sticky_int64_accumulator.glsl"
#include "dot_and_coopmat_ops.glsl"

// ============================================================================
// 0. Unified Lsi4U64 (Native uint64_t on Profile_Full / uvec2 on Core13) & uvec2 Helpers
// ============================================================================

uint d2p_uvec2_msb(uvec2 p) {
    if (p.y != 0u) {
        return 32u + uint(findMSB(p.y));
    }
    return (p.x != 0u) ? uint(findMSB(p.x)) : 0u;
}

uint d2p_u64_msb(Lsi4U64 p) {
    uint hi = lsi4_u64_hi32(p);
    if (hi != 0u) {
        return 32u + uint(findMSB(hi));
    }
    uint lo = lsi4_u64_lo32(p);
    return (lo != 0u) ? uint(findMSB(lo)) : 0u;
}

uvec2 d2p_uvec2_sticky_shr(uvec2 a, uint s) {
    if (s == 0u || uvec2_is_zero(a)) {
        return a;
    }
    if (s >= 64u) {
        return uvec2(1u, 0u);
    }
    uvec2 q = uvec2_shr(a, s);
    bool has_rem = (uvec2_ctz(a) < s);
    if (has_rem) {
        q.x |= 1u;
    }
    return q;
}

StickyAccI64 d2p_canonicalize_u64(bool neg, Lsi4U64 mag, int exp2) {
    if (lsi4_u64_is_zero(mag)) {
        return sticky_acc_i64_zero();
    }
    uint tz = lsi4_ctz64(mag);
    Lsi4U64 c_mag = lsi4_u64_shr(mag, tz);
    return StickyAccI64(lsi4_i64_from_sign_mag(neg, c_mag), exp2 + int(tz));
}

StickyAccI64 d2p_canonicalize_uvec2_core13(bool neg, uvec2 mag, int exp2) {
    return d2p_canonicalize_u64(neg, lsi4_u64_from_uvec2(mag), exp2);
}

// ============================================================================
// 1. Operational Tile & 64K-Chunked Row-CSR Bit Unpackers (0 /, 0 %)
// ============================================================================

uint d2p_unpack_tile_etop(uint e_word, uint r_loc) {
    return (e_word >> ((r_loc & 3u) << 3u)) & 0xFFu;
}

uint d2p_extract_mlo3_at(uint b0, uint b1, uint b2, uint sh) {
    return ((b0 >> sh) & 1u) | (((b1 >> sh) & 1u) << 1u) | (((b2 >> sh) & 1u) << 2u);
}

int d2p_decode_pa8_mlo3_zdense(uint pa8, uint mlo3) {
    // Certified by d2p_valu_branchless_pa8_and_mlo3_unpack_exact (Core Rule 13):
    // pure-VALU v_min_u32 + v_bfe_i32 sign-mask (0 v_cmp, 0 v_cndmask, 0 s_wait_alu 0xf1ff).
    uint m3 = mlo3 & 0x7u;
    uint mant7 = ((pa8 & 0xFu) << 3u) | m3;
    uint imp = min((pa8 ^ 0x70u) | m3, 1u);
    int mag = int(((imp << 7u) | mant7) << (7u - ((pa8 >> 4u) & 7u)));
    int sgn = bitfieldExtract(int(pa8), 7, 1);
    return (mag ^ sgn) - sgn;
}

void d2p_unpack_pa8x4_mlo3_to_sint8_limbs(
    uint pa8x4,
    uint b0,
    uint b1,
    uint b2,
    uint bit_base,
    out uint w_hi_pk,
    out uint w_los_pk
) {
    uint s0 = b0 >> bit_base;
    uint s1 = b1 >> bit_base;
    uint s2 = b2 >> bit_base;
    int z0 = d2p_decode_pa8_mlo3_zdense(bitfieldExtract(pa8x4,  0, 8), (s0 & 1u) | ((s1 & 1u) << 1u) | ((s2 & 1u) << 2u));
    int z1 = d2p_decode_pa8_mlo3_zdense(bitfieldExtract(pa8x4,  8, 8), ((s0 >> 1u) & 1u) | (s1 & 2u) | ((s2 & 2u) << 1u));
    int z2 = d2p_decode_pa8_mlo3_zdense(bitfieldExtract(pa8x4, 16, 8), ((s0 >> 2u) & 1u) | ((s1 >> 1u) & 2u) | (s2 & 4u));
    int z3 = d2p_decode_pa8_mlo3_zdense(bitfieldExtract(pa8x4, 24, 8), ((s0 >> 3u) & 1u) | ((s1 >> 2u) & 2u) | ((s2 >> 1u) & 4u));
    w_hi_pk = ((uint(z0) >> 8u) & 0xFFu)
            | (((uint(z1) >> 8u) & 0xFFu) << 8u)
            | (((uint(z2) >> 8u) & 0xFFu) << 16u)
            | (((uint(z3) >> 8u) & 0xFFu) << 24u);
    w_los_pk = ((uint(z0) & 0xFFu)
              | ((uint(z1) & 0xFFu) << 8u)
              | ((uint(z2) & 0xFFu) << 16u)
              | ((uint(z3) & 0xFFu) << 24u)) ^ 0x80808080u;
}

void d2p_unpack_pa8x4_mlo3_to_sint8_limbs(
    uint pa8x4,
    uint b0,
    uint b1,
    uint b2,
    uint bit_base,
    out uint w_hi_pk,
    out uint w_los_pk,
    out int sum4_whi,
    out int sum4_wlos
) {
    d2p_unpack_pa8x4_mlo3_to_sint8_limbs(pa8x4, b0, b1, b2, bit_base, w_hi_pk, w_los_pk);
    sum4_whi = vk_dot4_ss_i32(w_hi_pk, 0x01010101u, 0);
    sum4_wlos = vk_dot4_ss_i32(w_los_pk, 0x01010101u, 0);
}

uint d2p_decode_pa8_mlo3_to_bf16(uint etop8, uint pa8, uint mlo3) {
    uint etop = etop8 & 0xFFu;
    uint sde4 = (pa8 >> 4u) & 0xFu;
    uint mant7 = ((pa8 & 0xFu) << 3u) | (mlo3 & 0x7u);
    if (etop == 0u || (sde4 == 7u && mant7 == 0u)) {
        return 0u;
    }
    return ((pa8 & 0x80u) << 8u) | ((etop - ((pa8 >> 4u) & 7u)) << 7u) | mant7;
}

void d2p_unpack_pa8x4_mlo3_to_bf16x2(
    uint etop8,
    uint pa8x4,
    uint b0,
    uint b1,
    uint b2,
    uint bit_base,
    out uint bf01,
    out uint bf23
) {
    uint s0 = b0 >> bit_base;
    uint s1 = b1 >> bit_base;
    uint s2 = b2 >> bit_base;
    uint h0 = d2p_decode_pa8_mlo3_to_bf16(etop8, pa8x4 & 0xFFu, d2p_extract_mlo3_at(s0, s1, s2, 0u));
    uint h1 = d2p_decode_pa8_mlo3_to_bf16(etop8, (pa8x4 >> 8u) & 0xFFu, d2p_extract_mlo3_at(s0, s1, s2, 1u));
    uint h2 = d2p_decode_pa8_mlo3_to_bf16(etop8, (pa8x4 >> 16u) & 0xFFu, d2p_extract_mlo3_at(s0, s1, s2, 2u));
    uint h3 = d2p_decode_pa8_mlo3_to_bf16(etop8, (pa8x4 >> 24u) & 0xFFu, d2p_extract_mlo3_at(s0, s1, s2, 3u));
    bf01 = h0 | (h1 << 16u);
    bf23 = h2 | (h3 << 16u);
}

int d2p_decode_pa8_draft_q(uint pa8) {
    uint sde4 = (pa8 >> 4u) & 0xFu;
    int mag = int((0x42u | ((pa8 & 0xFu) << 2u)) >> (sde4 & 7u));
    return ((sde4 & 8u) != 0u) ? -mag : mag;
}

uint d2p_unpack_pa8x4_to_sint8_draft(uint pa8x4) {
    uint q0 = uint(d2p_decode_pa8_draft_q(pa8x4 & 0xFFu)) & 0xFFu;
    uint q1 = uint(d2p_decode_pa8_draft_q((pa8x4 >> 8u) & 0xFFu)) & 0xFFu;
    uint q2 = uint(d2p_decode_pa8_draft_q((pa8x4 >> 16u) & 0xFFu)) & 0xFFu;
    uint q3 = uint(d2p_decode_pa8_draft_q((pa8x4 >> 24u) & 0xFFu)) & 0xFFu;
    return q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
}

void d2p_unpack_chunked_csr(uint chunk_idx, uint word32, out uint col32, out uint raw16) {
    col32 = (chunk_idx << 16u) | (word32 >> 16u);
    raw16 = word32 & 0xFFFFu;
}

// ============================================================================
// 2. Pure-Integer BF16 Dyadic, Non-Finite, Activation Slicing & Ordering
// ============================================================================

bool d2p_bf16_is_nonfin(uint raw16) {
    return ((raw16 >> 7u) & 0xFFu) == 255u;
}

uint d2p_bf16_finite_exp8(uint raw16) {
    uint e = (raw16 >> 7u) & 0xFFu;
    return (e < 255u) ? e : 0u;
}

void d2p_slice_bfp16_act_lane(uint e_act_top, uint raw16, out int a_dense, out bool has_tail) {
    // Matches Lean sliceBfp16ActLane (L7413) & encodeD2pBf16 (L3461): strictly +0.0 (0x0000) maps
    // to dense zero with has_tail = false; -0.0 (0x8000) sets has_tail = true bit-for-bit with Lean.
    if (raw16 == 0u) {
        a_dense = 0;
        has_tail = false;
        return;
    }
    uint sign = (raw16 >> 15u) & 1u;
    uint exp8 = (raw16 >> 7u) & 0xFFu;
    uint mant7 = raw16 & 0x7Fu;
    bool in_win = (exp8 >= 1u) && (exp8 <= 254u) && (exp8 <= e_act_top) && ((e_act_top - exp8) <= 7u);
    if (in_win) {
        uint de = e_act_top - exp8;
        if ((sign == 0u) && (de == 7u) && (mant7 == 0u)) {
            in_win = false;
        } else {
            int mag = int((0x80u | mant7) << (7u - de));
            a_dense = (sign != 0u) ? -mag : mag;
            has_tail = false;
            return;
        }
    }
    a_dense = 0;
    has_tail = true;
}

void d2p_split_sint8_limbs(int z, out int hi_s8, out int los_s8) {
    int zp = z + 32768;
    hi_s8 = (zp >> 8) - 128;
    los_s8 = (zp & 255) - 128;
}

void d2p_bf16_to_dyadic_pair(uint raw16, out int sig, out int exp2) {
    uint sw = (raw16 >> 15u) & 1u;
    uint ew = (raw16 >> 7u) & 0xFFu;
    uint mw = raw16 & 0x7Fu;
    if (ew == 0u) {
        sig = (sw != 0u) ? -int(mw) : int(mw);
        exp2 = -133;
    } else {
        int mag = int(0x80u | mw);
        sig = (sw != 0u) ? -mag : mag;
        exp2 = int(ew) - 134;
    }
}

void d2p_bf16_prod_leaf(uint w16, uint x16, out int prod_sig, out int prod_exp2) {
    int ws, we, xs, xe;
    d2p_bf16_to_dyadic_pair(w16, ws, we);
    d2p_bf16_to_dyadic_pair(x16, xs, xe);
    prod_sig = ws * xs;
    prod_exp2 = we + xe;
}

uint d2p_nonfin_add_code2(uint a, uint b) {
    // Exact Lean Primary Theorem 5 (L7240): 2-bit IEEE-754 non-finite OR lattice.
    return (a | b) & 3u;
}

uint d2p_bf16_prod_nonfin_flag(uint w16, uint x16) {
    uint sw = (w16 >> 15u) & 1u;
    uint ew = (w16 >> 7u) & 0xFFu;
    uint mw = w16 & 0x7Fu;
    uint sx = (x16 >> 15u) & 1u;
    uint ex = (x16 >> 7u) & 0xFFu;
    uint mx = x16 & 0x7Fu;
    bool w_nan = (ew == 255u) && (mw != 0u);
    bool x_nan = (ex == 255u) && (mx != 0u);
    bool w_inf = (ew == 255u) && (mw == 0u);
    bool x_inf = (ex == 255u) && (mx == 0u);
    bool w_zero = (ew == 0u) && (mw == 0u);
    bool x_zero = (ex == 0u) && (mx == 0u);
    if (w_nan || x_nan || (w_inf && x_zero) || (x_inf && w_zero)) {
        return 3u;
    }
    if (w_inf || x_inf) {
        return (sw == sx) ? 1u : 2u;
    }
    return 0u;
}

int d2p_bf16_signed_order_key(uint raw16) {
    uint mag15 = raw16 & 0x7FFFu;
    if (mag15 == 0u) {
        return 0;
    }
    return ((raw16 & 0x8000u) != 0u) ? -int(mag15) : int(mag15);
}

uint d2p_bf16_to_ordered_u32(uint raw16) {
    return 0x80000000u + uint(d2p_bf16_signed_order_key(raw16));
}

// ============================================================================
// 3. 4-Pass Horner 32-Bit Combiner & act_tail_mask64 uvec2 Iterator
// ============================================================================

StickyAccI64 d2p_combine_4pass_horner32(
    int c_hh,
    int c_mid,
    int c_ll,
    int sum_whi,
    int sum_ahi,
    int sum_wlos,
    int sum_alos,
    int exp2_base
) {
    int top32 = c_hh * 256 + (c_mid + (sum_whi + sum_ahi) * 128);
    int ll32 = c_ll + (sum_wlos + sum_alos) * 128 + 1048576;
    Lsi4I64 val64 = lsi4_i64_add(lsi4_i64_shl_safe(lsi4_i64_from_i32(top32), 8u), lsi4_i64_from_i32(ll32));
    return sticky_acc_i64_canonicalize(StickyAccI64(val64, exp2_base));
}

StickyAccI64 d2p_combine_4pass_horner32(
    int c_hh,
    int c_mid,
    int c_ll,
    int sum_whi,
    int sum_ahi,
    int sum_wlos,
    int sum_alos
) {
    return d2p_combine_4pass_horner32(c_hh, c_mid, c_ll, sum_whi, sum_ahi, sum_wlos, sum_alos, 0);
}

uint d2p_uvec2_pop_lsb(inout uvec2 mask) {
    if (mask.x != 0u) {
        uint lane = uint(findLSB(mask.x));
        mask.x &= (mask.x - 1u);
        return lane;
    }
    uint lane = 32u + uint(findLSB(mask.y));
    mask.y &= (mask.y - 1u);
    return lane;
}

// ============================================================================
// 4. 16 B Stage2DirtyRecord, Dirty Merge, Voronoi Gate, BF16 RNE & Cold Sliding
// ============================================================================

struct D2pDirtyRecord {
    StickyAccI64 st;
    bool has_dirty;
    int e_dirty_max;
    uint nonfin;
    uint merge_count;
};

D2pDirtyRecord d2p_dirty_record_from_leaf(StickyAccI64 leaf_val, uint nonfin) {
    return D2pDirtyRecord(sticky_acc_i64_canonicalize(leaf_val), false, 0, nonfin & 3u, 0u);
}

uvec4 d2p_pack_dirty_record_16b(D2pDirtyRecord r) {
    bool is_neg = lsi4_i64_is_neg(r.st.acc);
    uvec2 mag_uv = lsi4_u64_to_uvec2(lsi4_u64_abs_i64(r.st.acc));
    uint w0 = mag_uv.x;
    uint w1 = (mag_uv.y & 0x7FFFFFFFu) | (is_neg ? 0x80000000u : 0u);
    uint w2 = ((uint(r.e_dirty_max + 32768) & 0xFFFFu) << 16u) | (uint(r.st.exp2 + 32768) & 0xFFFFu);
    uint w3 = (r.has_dirty ? 1u : 0u) | ((r.nonfin & 3u) << 1u) | (r.merge_count << 3u);
    return uvec4(w0, w1, w2, w3);
}

D2pDirtyRecord d2p_unpack_dirty_record_16b(uvec4 w) {
    bool is_neg = (w.y >> 31u) != 0u;
    uvec2 mag_uv = uvec2(w.x, w.y & 0x7FFFFFFFu);
    Lsi4I64 acc = lsi4_i64_from_sign_mag(is_neg, lsi4_u64_from_uvec2(mag_uv));
    int exp2 = int(w.z & 0xFFFFu) - 32768;
    int e_dirty_max = int(w.z >> 16u) - 32768;
    bool has_dirty = (w.w & 1u) != 0u;
    uint nonfin = (w.w >> 1u) & 3u;
    uint merge_count = w.w >> 3u;
    return D2pDirtyRecord(StickyAccI64(acc, exp2), has_dirty, e_dirty_max, nonfin, merge_count);
}

void d2p_combine_dirty_pair(bool d1, int e1, bool d2, int e2, out bool d_out, out int e_out) {
    if (!d1) {
        d_out = d2;
        e_out = e2;
    } else if (!d2) {
        d_out = true;
        e_out = e1;
    } else {
        d_out = true;
        e_out = (e1 < e2) ? e2 : e1;
    }
}

void d2p_norm_merge_u64(
    StickyAccI64 a,
    StickyAccI64 b,
    out bool res_neg,
    out uint s_shift,
    out Lsi4U64 norm_u,
    out int e_out
) {
    bool swap = (b.exp2 > a.exp2);
    StickyAccI64 hi = swap ? b : a;
    StickyAccI64 lo = swap ? a : b;
    uint d = uint(hi.exp2 - lo.exp2);
    Lsi4U64 mag_hi = lsi4_u64_abs_i64(hi.acc);
    Lsi4U64 mag_lo = lsi4_u64_abs_i64(lo.acc);
    uint msb_h = d2p_u64_msb(mag_hi);
    uint head = (msb_h < 60u) ? (60u - msb_h) : 0u;
    bool fits = (d <= head);
    uint sh_hi = fits ? d : (head + 1u);
    Lsi4U64 hi_u = lsi4_u64_shl(mag_hi, sh_hi);
    Lsi4U64 lo_u = fits ? mag_lo : sticky_shr_u64(mag_lo, d - sh_hi);
    bool hi_neg = lsi4_i64_is_neg(hi.acc);
    bool lo_neg = lsi4_i64_is_neg(lo.acc);
    bool same = (hi_neg == lo_neg);
    Lsi4U64 abs_u;
    if (same) {
        abs_u = lsi4_u64_add(hi_u, lo_u);
        res_neg = hi_neg;
    } else if (lsi4_u64_ge(hi_u, lo_u)) {
        abs_u = lsi4_u64_sub(hi_u, lo_u);
        res_neg = hi_neg;
    } else {
        abs_u = lsi4_u64_sub(lo_u, hi_u);
        res_neg = lo_neg;
    }
    uint abs_hi = lsi4_u64_hi32(abs_u);
    uint shr_ovf = (abs_hi >= 0x80000000u) ? 2u : ((abs_hi >= 0x40000000u) ? 1u : 0u);
    norm_u = sticky_shr_u64(abs_u, shr_ovf);
    e_out = (fits ? lo.exp2 : (hi.exp2 - int(head) - 1)) + int(shr_ovf);
    s_shift = (d - sh_hi) + shr_ovf;
}

void d2p_norm_merge_core13(
    StickyAccI64 a,
    StickyAccI64 b,
    out bool res_neg,
    out uint s_shift,
    out uvec2 norm_u,
    out int e_out
) {
    Lsi4U64 nu;
    d2p_norm_merge_u64(a, b, res_neg, s_shift, nu, e_out);
    norm_u = lsi4_u64_to_uvec2(nu);
}

void d2p_step_dirty_core13(StickyAccI64 a, StickyAccI64 b, out bool step_dirty, out int e_out) {
    if (lsi4_i64_is_zero(a.acc) || lsi4_i64_is_zero(b.acc)) {
        step_dirty = false;
        e_out = 0;
        return;
    }
    bool res_neg;
    uint s_shift;
    Lsi4U64 norm_u;
    d2p_norm_merge_u64(a, b, res_neg, s_shift, norm_u, e_out);
    step_dirty = (s_shift > 0u) && ((lsi4_u64_lo32(norm_u) & 1u) != 0u);
}

D2pDirtyRecord d2p_dirty_merge(D2pDirtyRecord a, D2pDirtyRecord b) {
    bool lr_d;
    int lr_e;
    d2p_combine_dirty_pair(a.has_dirty, a.e_dirty_max, b.has_dirty, b.e_dirty_max, lr_d, lr_e);

    StickyAccI64 res_st;
    bool sd_d;
    int sd_e;
    if (lsi4_i64_is_zero(a.st.acc)) {
        res_st = sticky_acc_i64_canonicalize(b.st);
        sd_d = false;
        sd_e = 0;
    } else if (lsi4_i64_is_zero(b.st.acc)) {
        res_st = sticky_acc_i64_canonicalize(a.st);
        sd_d = false;
        sd_e = 0;
    } else {
        bool res_neg;
        uint s_shift;
        Lsi4U64 norm_u;
        int e_out;
        d2p_norm_merge_u64(a.st, b.st, res_neg, s_shift, norm_u, e_out);
        sd_d = (s_shift > 0u) && ((lsi4_u64_lo32(norm_u) & 1u) != 0u);
        sd_e = e_out;
        res_st = d2p_canonicalize_u64(res_neg, norm_u, e_out);
    }

    bool dm_d;
    int dm_e;
    d2p_combine_dirty_pair(lr_d, lr_e, sd_d, sd_e, dm_d, dm_e);
    return D2pDirtyRecord(
        res_st,
        dm_d,
        dm_e,
        d2p_nonfin_add_code2(a.nonfin, b.nonfin),
        1u + a.merge_count + b.merge_count
    );
}

#if defined(LSI4_VK_USE_INT64) && (LSI4_VK_USE_INT64 == 1)
bool d2p_in_signed61_range_u64(uint64_t x) {
    return (x + 0x2000000000000000UL) < 0x4000000000000000UL;
}
#endif

// Exact zero-loss two's-complement 64-bit fast merge certified by
// UniversalVulkanRuntimeComplexity.lean::d2p_fast_merge_raw_and_fused_stage23_exact.
// Preserves DirtyRecInv with 0 signed overflow UB and 0 precision loss, falling back to
// d2p_dirty_merge whenever |diff| > 24 or the shifted operand / sum exits [-2^61, 2^61).
D2pDirtyRecord d2p_fast_merge_raw(D2pDirtyRecord r, Lsi4I64 val, int e_item, uint nf) {
    if (lsi4_i64_is_zero(val)) {
        r.nonfin = d2p_nonfin_add_code2(r.nonfin, nf);
        return r;
    }
#if defined(LSI4_VK_USE_INT64) && (LSI4_VK_USE_INT64 == 1)
    int64_t v = val;
    int64_t a = r.st.acc;
    uint64_t bv_v = uint64_t(v);
    uint64_t bv_a = uint64_t(a);
    if (a == 0L) {
        if (d2p_in_signed61_range_u64(bv_v)) {
            r.st = StickyAccI64(v, e_item);
            r.nonfin = d2p_nonfin_add_code2(r.nonfin, nf);
            return r;
        }
    } else {
        int diff = e_item - r.st.exp2;
        if (diff >= 0 && diff <= 24) {
            uint sh = uint(diff);
            uint64_t bv_sv = bv_v << sh;
            uint64_t bv_sum = bv_a + bv_sv;
            if (((int64_t(bv_sv) >> sh) == v)
                && d2p_in_signed61_range_u64(bv_sv)
                && d2p_in_signed61_range_u64(bv_sum)) {
                r.st.acc = int64_t(bv_sum);
                r.nonfin = d2p_nonfin_add_code2(r.nonfin, nf);
                return r;
            }
        } else if (diff < 0 && diff >= -24) {
            uint sh = uint(-diff);
            uint64_t bv_sa = bv_a << sh;
            uint64_t bv_sum = bv_sa + bv_v;
            if (((int64_t(bv_sa) >> sh) == a)
                && d2p_in_signed61_range_u64(bv_sa)
                && d2p_in_signed61_range_u64(bv_sum)) {
                r.st = StickyAccI64(int64_t(bv_sum), e_item);
                r.nonfin = d2p_nonfin_add_code2(r.nonfin, nf);
                return r;
            }
        }
    }
#endif
    return d2p_dirty_merge(r, d2p_dirty_record_from_leaf(StickyAccI64(val, e_item), nf));
}

bool d2p_voronoi_dirty_gate_core13(D2pDirtyRecord rec) {
    if (!rec.has_dirty) {
        return true;
    }
    Lsi4U64 uv = lsi4_u64_abs_i64(rec.st.acc);
    if (lsi4_u64_is_zero(uv) || (rec.merge_count >= 536870912u)) {
        return false;
    }
    uint msb = d2p_u64_msb(uv);
    uint sh61 = 61u - msb;
    Lsi4U64 mag61_u = lsi4_u64_shl(uv, sh61);
    int e61 = rec.st.exp2 - int(sh61);
    int e_biased = e61 + 61 + 127;
    if ((rec.e_dirty_max > e61 + 30) || (e_biased < 1) || (e_biased > 254)) {
        return false;
    }
    uint mag61_hi = lsi4_u64_hi32(mag61_u);
    uint q = mag61_hi >> 22u;
    uint rem22 = mag61_hi & 4194303u;
    if (rem22 == 2097152u) {
        return false;
    }
    bool gt_half = (rem22 > 2097152u);
    uint q_out = gt_half ? (q + 1u) : q;
    if ((e_biased == 254) && (q_out >= 256u)) {
        return false;
    }
    uint rad_hi32 = gt_half
        ? min(rem22 - 2097152u, 4194303u + ((q_out == 256u) ? 4194304u : 2097152u) - rem22)
        : min(rem22 + ((q_out == 128u) ? 1048576u : 2097152u), 2097151u - rem22);
    uint sh_dirty = (rec.e_dirty_max <= e61) ? 0u : uint(rec.e_dirty_max - e61);
    return lsi4_u64_hi32(lsi4_u64_shl(lsi4_u64_from_u32(rec.merge_count), sh_dirty)) < rad_hi32;
}

uint d2p_rne_shift_u64(Lsi4U64 v, uint s) {
    if (s == 0u) {
        return lsi4_u64_lo32(v);
    }
    if (s == 1u) {
        uint q_lo = lsi4_u64_lo32(lsi4_u64_shr(v, 1u));
        uint inc = (((lsi4_u64_lo32(v) & 1u) != 0u) && ((q_lo & 1u) != 0u)) ? 1u : 0u;
        return q_lo + inc;
    }
    Lsi4U64 w = sticky_shr_u64(v, s - 2u);
    uint q_lo = lsi4_u64_lo32(lsi4_u64_shr(w, 2u));
    uint rem2 = lsi4_u64_lo32(w) & 3u;
    bool q_odd = (q_lo & 1u) != 0u;
    uint inc = ((rem2 > 2u) || ((rem2 == 2u) && q_odd)) ? 1u : 0u;
    return q_lo + inc;
}

uint d2p_rne_shift_uvec2_core13(uvec2 v, uint s) {
    return d2p_rne_shift_u64(lsi4_u64_from_uvec2(v), s);
}

uint d2p_sticky_i64_to_bf16_rne_core13(StickyAccI64 st) {
    if (lsi4_i64_is_zero(st.acc)) {
        return 0u;
    }
    uint sign16 = lsi4_i64_is_neg(st.acc) ? 0x8000u : 0u;
    Lsi4U64 mag_v = lsi4_u64_abs_i64(st.acc);
    uint msb = d2p_u64_msb(mag_v);
    int e_biased = st.exp2 + int(msb) + 127;
    if (e_biased >= 255) {
        return sign16 | 0x7F80u;
    }
    if (e_biased >= 1) {
        uint q = (msb <= 7u)
            ? lsi4_u64_lo32(lsi4_u64_shl(mag_v, 7u - msb))
            : d2p_rne_shift_u64(mag_v, msb - 7u);
        uint comb = (uint(e_biased - 1) * 128u) + q;
        return sign16 | ((comb >= 0x7F80u) ? 0x7F80u : comb);
    }
    int shr = -133 - st.exp2;
    uint q = (shr <= 0)
        ? lsi4_u64_lo32(lsi4_u64_shl(mag_v, uint(-shr)))
        : d2p_rne_shift_u64(mag_v, uint(shr));
    return sign16 | q;
}

uint d2p_sticky_i64_to_bf16_with_nonfin(StickyAccI64 st, uint nonfin) {
    if (nonfin == 0u) {
        return d2p_sticky_i64_to_bf16_rne_core13(st);
    }
    if (nonfin == 1u) {
        return 0x7F80u;
    }
    if (nonfin == 2u) {
        return 0xFF80u;
    }
    return 0x7FC0u;
}

uint d2p_uvec2_shift_stripe32(uvec2 uv, uint sh, uint s) {
    uint bit_s = 32u * s;
    if (sh <= bit_s) {
        return uvec2_shr(uv, bit_s - sh).x;
    }
    uint diff = sh - bit_s;
    if (diff < 32u) {
        return uv.x << diff;
    }
    return 0u;
}

uint d2p_uvec2_leaf_stripe_core13(bool is_neg, uvec2 mag_uv, int leaf_exp2, uint s) {
    if (uvec2_is_zero(mag_uv) || (leaf_exp2 < -282)) {
        return 0u;
    }
    uint sh = uint(leaf_exp2 + 282);
    uint d32 = d2p_uvec2_shift_stripe32(mag_uv, sh, s);
    if (is_neg) {
        uint bit_s = 32u * s;
        bool has_low = false;
        if (sh < bit_s) {
            uint diff = bit_s - sh;
            has_low = (diff >= 64u) ? true : !uvec2_is_zero(uvec2_shl(mag_uv, 64u - diff));
        }
        return has_low ? (0xFFFFFFFFu - d32) : (0u - d32);
    }
    return d32;
}

uint d2p_leaf_stripe_uvec2_core13(int leaf_sig, int leaf_exp2, uint s) {
    if (leaf_sig == 0) {
        return 0u;
    }
    return d2p_uvec2_leaf_stripe_core13(leaf_sig < 0, uvec2(u32_abs_i32(leaf_sig), 0u), leaf_exp2, s);
}

struct D2pColdStripeWin32 {
    bool has_nz;
    uint k_top;
    uint w_hi;
    uint w_mid;
    uint w_sticky;
};

D2pColdStripeWin32 d2p_cold_stripe_win32_zero() {
    return D2pColdStripeWin32(false, 0u, 0u, 0u, 0u);
}

D2pColdStripeWin32 d2p_push_cold_stripe_win32(D2pColdStripeWin32 w, uint d, uint s) {
    if (d == 0u) {
        return w;
    }
    if (!w.has_nz) {
        return D2pColdStripeWin32(true, s, d, 0u, 0u);
    }
    if (s == w.k_top + 1u) {
        uint st = ((w.w_sticky != 0u) || (w.w_mid != 0u)) ? 1u : 0u;
        return D2pColdStripeWin32(true, s, d, w.w_hi, st);
    }
    uint st = ((w.w_sticky != 0u) || (w.w_mid != 0u) || (w.w_hi != 0u)) ? 1u : 0u;
    return D2pColdStripeWin32(true, s, d, 0u, st);
}

StickyAccI64 d2p_cold_stripe_win32_to_sticky(bool is_neg, D2pColdStripeWin32 w) {
    if (!w.has_nz) {
        return StickyAccI64(lsi4_i64_zero(), -282);
    }
    if (w.k_top == 0u) {
        Lsi4I64 acc0 = lsi4_i64_from_sign_mag(is_neg, lsi4_u64_from_u32(w.w_hi));
        return StickyAccI64(acc0, -282);
    }
    uvec2 comb64 = uvec2(w.w_mid, w.w_hi);
    uvec2 q59 = uvec2_shr(comb64, 5u);
    uint b0 = (((w.w_mid & 31u) == 0u) && (w.w_sticky == 0u)) ? 0u : 1u;
    uvec2 mag60 = uvec2_shl(q59, 1u);
    mag60.x |= b0;
    int exp2 = -282 + int(32u * (w.k_top - 1u) + 4u);
    return StickyAccI64(lsi4_i64_from_sign_mag(is_neg, lsi4_u64_from_uvec2(mag60)), exp2);
}

struct D2pColdSlidingState {
    uint carry;
    bool seen_nz;
    D2pColdStripeWin32 pos_win;
    D2pColdStripeWin32 neg_win;
};

D2pColdSlidingState d2p_cold_sliding_state_init() {
    return D2pColdSlidingState(
        0u,
        false,
        d2p_cold_stripe_win32_zero(),
        d2p_cold_stripe_win32_zero()
    );
}

D2pColdSlidingState d2p_cold_sliding_step(D2pColdSlidingState st, uvec2 stripe_sum, uint s) {
    uvec2 tot = uvec2_add(uvec2(st.carry, 0u), stripe_sum);
    uint dig = tot.x;
    uint cy_next = tot.y;
    uint neg_dig = (!st.seen_nz)
        ? ((dig == 0u) ? 0u : (0u - dig))
        : (0xFFFFFFFFu - dig);
    bool seen_next = st.seen_nz || (dig != 0u);
    return D2pColdSlidingState(
        cy_next,
        seen_next,
        d2p_push_cold_stripe_win32(st.pos_win, dig, s),
        d2p_push_cold_stripe_win32(st.neg_win, neg_dig, s)
    );
}

StickyAccI64 d2p_finalize_cold_sliding(uint neg_count, D2pColdSlidingState st) {
    if (st.carry == neg_count) {
        return d2p_cold_stripe_win32_to_sticky(false, st.pos_win);
    }
    return d2p_cold_stripe_win32_to_sticky(true, st.neg_win);
}

// Race-free atomic 16-bit halfword write into packed uint32 BF16 SSBO buffers (odd M / scattered rows).
#define D2P_STORE_BF16_HALFWORD(BUF_ARRAY, FLAT_IDX, VAL16) \
    { \
        uint d2p_idx_ = uint(FLAT_IDX); \
        uint d2p_sh_ = (d2p_idx_ & 1u) << 4u; \
        uint d2p_word_ = d2p_idx_ >> 1u; \
        atomicAnd((BUF_ARRAY)[d2p_word_], ~(0xFFFFu << d2p_sh_)); \
        atomicOr((BUF_ARRAY)[d2p_word_], (uint(VAL16) & 0xFFFFu) << d2p_sh_); \
    }

// Subgroup-uniform coalesced non-atomic 32-bit paired BF16 store with automatic race-free atomic
// fallback for odd strides, scattered survivor rows, or mixed hot/cold lane pairs.
// Precondition when CAN_PAIR_CONTIG is true: lane 2k and lane 2k+1 in the same subgroup map to
// contiguous even/odd halfwords (FLAT_IDX = 2p and 2p+1) and CAN_PAIR_CONTIG is symmetric across the pair.
#define D2P_STORE_BF16_OPT_PAIRED(BUF_ARRAY, FLAT_IDX, VAL16, DO_STORE, CAN_PAIR_CONTIG) \
    { \
        uint d2p_v16_ = uint(VAL16) & 0xFFFFu; \
        uint d2p_peer16_ = subgroupShuffleXor(d2p_v16_, 1u); \
        bool d2p_do_ = bool(DO_STORE); \
        bool d2p_peer_do_ = (subgroupShuffleXor(d2p_do_ ? 1u : 0u, 1u) != 0u); \
        uint d2p_idx_ = uint(FLAT_IDX); \
        bool d2p_pair_ = bool(CAN_PAIR_CONTIG) && d2p_do_ && d2p_peer_do_; \
        if (d2p_pair_) { \
            if ((d2p_idx_ & 1u) == 0u) { \
                (BUF_ARRAY)[d2p_idx_ >> 1u] = d2p_v16_ | (d2p_peer16_ << 16u); \
            } \
        } else if (d2p_do_) { \
            D2P_STORE_BF16_HALFWORD(BUF_ARRAY, d2p_idx_, d2p_v16_); \
        } \
    }

// ============================================================================
// 5. ExactFunnel Directed StickyAccI64, Ceiling Mul/Sqrt & Positive FP32
// ============================================================================

StickyAccI64 d2p_merge_directed_core13(bool round_up, StickyAccI64 a, StickyAccI64 b) {
    if (lsi4_i64_is_zero(a.acc)) {
        return sticky_acc_i64_canonicalize(b);
    }
    if (lsi4_i64_is_zero(b.acc)) {
        return sticky_acc_i64_canonicalize(a);
    }
    bool res_neg;
    uint s_shift;
    Lsi4U64 norm_u;
    int e_out;
    d2p_norm_merge_u64(a, b, res_neg, s_shift, norm_u, e_out);
    if (lsi4_u64_is_zero(norm_u)) {
        return sticky_acc_i64_zero();
    }
    if ((s_shift == 0u) || ((lsi4_u64_lo32(norm_u) & 1u) == 0u)) {
        return d2p_canonicalize_u64(res_neg, norm_u, e_out);
    }
    bool round_away = (round_up != res_neg);
    Lsi4U64 half_u = round_away
        ? lsi4_u64_shr(lsi4_u64_add(norm_u, lsi4_u64_one()), 1u)
        : lsi4_u64_shr(norm_u, 1u);
    return d2p_canonicalize_u64(res_neg, half_u, e_out + 1);
}

StickyAccI64 d2p_add_up_sticky_i64(StickyAccI64 a, StickyAccI64 b) {
    return d2p_merge_directed_core13(true, a, b);
}

StickyAccI64 d2p_sub_down_sticky_i64(StickyAccI64 a, StickyAccI64 b) {
    return d2p_merge_directed_core13(false, a, StickyAccI64(lsi4_i64_neg(b.acc), b.exp2));
}

uint d2p_ceil_compact_to_29_u64(Lsi4U64 uv, out uint sh_out) {
    if (lsi4_u64_is_zero(uv)) {
        sh_out = 0u;
        return 0u;
    }
    uint msb = d2p_u64_msb(uv);
    if (msb <= 28u) {
        sh_out = 0u;
        return lsi4_u64_lo32(uv);
    }
    uint sh = msb - 28u;
    uint q = lsi4_u64_lo32(lsi4_u64_shr(uv, sh));
    bool has_rem = (lsi4_ctz64(uv) < sh);
    sh_out = sh;
    return has_rem ? (q + 1u) : q;
}

uint d2p_ceil_compact_to_29_uvec2(uvec2 uv, out uint sh_out) {
    return d2p_ceil_compact_to_29_u64(lsi4_u64_from_uvec2(uv), sh_out);
}

StickyAccI64 d2p_mul_ceil_sticky_i64(StickyAccI64 a, StickyAccI64 b) {
    if (lsi4_i64_is_zero(a.acc) || lsi4_i64_is_zero(b.acc)) {
        return sticky_acc_i64_zero();
    }
    Lsi4U64 ua = lsi4_u64_abs_i64(a.acc);
    Lsi4U64 ub = lsi4_u64_abs_i64(b.acc);
    uint sha, shb;
    uint ma = d2p_ceil_compact_to_29_u64(ua, sha);
    uint mb = d2p_ceil_compact_to_29_u64(ub, shb);
    Lsi4U64 prod_u = lsi4_u64_mul_u32_u32(ma, mb);
    return d2p_canonicalize_u64(false, prod_u, a.exp2 + b.exp2 + int(sha + shb));
}

Lsi4U64 d2p_isqrt_ceil_u64(Lsi4U64 rad) {
    if (lsi4_u64_is_zero(rad)) {
        return lsi4_u64_zero();
    }
    Lsi4U64 rem = rad;
    Lsi4U64 root = lsi4_u64_zero();
    Lsi4U64 bit = lsi4_u64_from_uvec2(uvec2(0u, 0x40000000u));
    while (lsi4_u64_gt(bit, rem)) {
        bit = lsi4_u64_shr(bit, 2u);
    }
    while (!lsi4_u64_is_zero(bit)) {
        Lsi4U64 trial = lsi4_u64_add(root, bit);
        root = lsi4_u64_shr(root, 1u);
        if (lsi4_u64_ge(rem, trial)) {
            rem = lsi4_u64_sub(rem, trial);
            root = lsi4_u64_add(root, bit);
        }
        bit = lsi4_u64_shr(bit, 2u);
    }
    return lsi4_u64_is_zero(rem) ? root : lsi4_u64_add(root, lsi4_u64_one());
}

uvec2 d2p_isqrt_ceil_uvec2(uvec2 rad) {
    return lsi4_u64_to_uvec2(d2p_isqrt_ceil_u64(lsi4_u64_from_uvec2(rad)));
}

StickyAccI64 d2p_isqrt_ceil_sticky_i64(StickyAccI64 st) {
    if (lsi4_i64_is_zero(st.acc) || lsi4_i64_is_neg(st.acc)) {
        return sticky_acc_i64_zero();
    }
    Lsi4U64 mag_u = lsi4_u64_abs_i64(st.acc);
    Lsi4U64 sq_in = ((st.exp2 & 1) == 0) ? mag_u : lsi4_u64_shl(mag_u, 1u);
    Lsi4U64 r_u = d2p_isqrt_ceil_u64(sq_in);
    return d2p_canonicalize_u64(false, r_u, st.exp2 >> 1);
}

bool d2p_pos_f32_bits_is_nonfin(uint bits) {
    return (bits & 0x7FFFFFFFu) >= 0x7F800000u;
}

uint d2p_ceil_sticky_i64_to_pos_f32_bits(StickyAccI64 st) {
    if (lsi4_i64_is_zero(st.acc) || lsi4_i64_is_neg(st.acc)) {
        return 0u;
    }
    Lsi4U64 mag_u = lsi4_u64_abs_i64(st.acc);
    uint sh29;
    uint m29 = d2p_ceil_compact_to_29_u64(mag_u, sh29);
    uint msb29 = uint(findMSB(m29));
    uint q24;
    int e_adj;
    if (msb29 <= 23u) {
        uint shl_b = 23u - msb29;
        q24 = m29 << shl_b;
        e_adj = -int(shl_b);
    } else {
        uint shr_b = msb29 - 23u;
        q24 = (m29 + ((1u << shr_b) - 1u)) >> shr_b;
        e_adj = int(shr_b);
    }
    bool ovf = (q24 >= 0x01000000u);
    uint sig24 = ovf ? 0x00800000u : q24;
    int e_out = st.exp2 + int(sh29) + e_adj + (ovf ? 1 : 0) + 150;
    if (e_out >= 255) {
        return 0x7F800000u;
    }
    if (e_out <= 0) {
        return 0x00800000u;
    }
    return (uint(e_out) << 23u) | (sig24 & 0x007FFFFFu);
}

StickyAccI64 d2p_decode_pos_f32_to_sticky_i64(uint bits) {
    uint mag = bits & 0x7FFFFFFFu;
    uint exp8 = mag >> 23u;
    uint m23 = mag & 0x007FFFFFu;
    if (exp8 == 0u) {
        if (m23 == 0u) {
            return sticky_acc_i64_zero();
        }
        return StickyAccI64(lsi4_i64_from_uvec2(uvec2(m23, 0u)), -149);
    }
    if (exp8 < 255u) {
        return StickyAccI64(lsi4_i64_from_uvec2(uvec2(0x00800000u | m23, 0u)), int(exp8) - 150);
    }
    return sticky_acc_i64_zero();
}

#endif // LSI4_GPU_VULKAN_D2P_BF16_COMMON_GLSL
