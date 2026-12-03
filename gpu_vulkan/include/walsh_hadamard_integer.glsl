// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_VULKAN_WALSH_HADAMARD_INTEGER_GLSL
#define LSI4_GPU_VULKAN_WALSH_HADAMARD_INTEGER_GLSL

// gpu_vulkan/include/walsh_hadamard_integer.glsl — Shared Rademacher SplitMix64 Sign-Flip
// Generator & Subgroup-Size-Agnostic Pure-Integer 64-Point Walsh-Hadamard (H_64) / 16-Point
// Circulant Kronecker (C_4 x C_4) Butterflies.
//
// What this module computes:
//   1. Deterministic per-column Rademacher sign-flip bits (+1 / -1) from a 64-bit SplitMix64
//      seed (identical across native uint64_t on Profile_Full and emulated uvec2 on Profile_Core13).
//   2. Subgroup-size-agnostic (gl_SubgroupSize in {8, 16, 32, 64, 128}) 64-lane pure-integer
//      i32 Sylvester Walsh-Hadamard (H_64, paired with exp_x -= 3) and 16-point circulant
//      Kronecker (C_4 x C_4, forward or transpose inverse, paired with exp_x -= 2) butterflies
//      with 100% uniform workgroup control flow and zero floating-point instructions.
//   3. Exact multi-window 24-bit integer peeling transform accumulating arbitrary exponent spans
//      into StickyAccI64 without overflow or top-window cancellation loss.
//
// Why its math is exact:
//   Each butterfly window peels 24-bit normalized chunks |z_j| <= 2^24 - 1, so |H_64(z)_i| < 2^30
//   < 2^31 - 1 and |(C_4 x C_4)(z)_i| < 2^28 (zero signed 32-bit overflow). Uniform workgroup
//   barriers guarantee bit-identical results across all Vulkan subgroup widths (VulkanPortableRuntime.lean::
//   vulkan_subgroup_reduce_agnostic_exact).
//
// Used by:
//   - gpu_vulkan/epilogue/activation_integer_slicer.comp
//   - gpu_vulkan/moe/moe_bucket_and_swiglu_slice.comp & gpu_vulkan/funnel/funnel_pass3_exact.comp
//
// Calls:
//   - Primitives in gpu_vulkan/include/{common_types, sticky_int64_accumulator,
//     integer_float_bijections}.glsl.

#include "common_types.glsl"
#include "sticky_int64_accumulator.glsl"
#include "integer_float_bijections.glsl"

shared int s_wht_i32[LSI4_VK_SPEC_LOCAL_SIZE_X];
shared uint s_wht_u32[LSI4_VK_SPEC_LOCAL_SIZE_X];

// Stateless SplitMix64 per-column Rademacher sign bit (matching Rust & gpu_amd bit-for-bit).
uint sign_flip_bit_from_seed(uvec2 sign_seed_u64, uint k_idx) {
    if ((sign_seed_u64.x | sign_seed_u64.y) == 0u) {
        return 0u;
    }
    Lsi4U64 seed = lsi4_u64_from_uvec2(sign_seed_u64);
    Lsi4U64 blk = lsi4_u64_from_u32(k_idx >> 6u);
    Lsi4U64 c_gamma = lsi4_u64_from_uvec2(uvec2(0x7F4A7C15u, 0x9E3779B9u));
    Lsi4U64 c_m1    = lsi4_u64_from_uvec2(uvec2(0x1CE4E5B9u, 0xBF58476Du));
    Lsi4U64 c_m2    = lsi4_u64_from_uvec2(uvec2(0x133111EBu, 0x94D049BBu));

    uvec2 z_u = lsi4_u64_to_uvec2(seed) ^ lsi4_u64_to_uvec2(lsi4_u64_mul_lo(blk, c_gamma));
    Lsi4U64 z = lsi4_u64_from_uvec2(z_u);

    z_u = lsi4_u64_to_uvec2(z) ^ lsi4_u64_to_uvec2(lsi4_u64_shr(z, 30u));
    z = lsi4_u64_mul_lo(lsi4_u64_from_uvec2(z_u), c_m1);

    z_u = lsi4_u64_to_uvec2(z) ^ lsi4_u64_to_uvec2(lsi4_u64_shr(z, 27u));
    z = lsi4_u64_mul_lo(lsi4_u64_from_uvec2(z_u), c_m2);

    z_u = lsi4_u64_to_uvec2(z) ^ lsi4_u64_to_uvec2(lsi4_u64_shr(z, 31u));
    z = lsi4_u64_from_uvec2(z_u);

    return lsi4_u64_lo32(lsi4_u64_shr(z, k_idx & 63u)) & 1u;
}

// Uniform workgroup-safe 64-lane Sylvester Walsh-Hadamard H_64 in exact signed i32.
// Every thread in the workgroup participates; blocks are partitioned by base = lid & ~63u.
int blk64_h64_lane_i32(int z, uint lid) {
    uint base = lid & ~63u;
    uint lane64 = lid & 63u;
    for (uint d = 32u; d >= 1u; d >>= 1u) {
        s_wht_i32[lid] = z;
        barrier();
        int pz = s_wht_i32[base + (lane64 ^ d)];
        barrier();
        z = ((lane64 & d) == 0u) ? (z + pz) : (pz - z);
    }
    return z;
}

// Uniform workgroup-safe 16-point circulant Kronecker (C_4 x C_4, forward or inverse) in exact i32.
// Operates independently on each 16-lane quarter within every 64-lane block.
int blk64_k16_c4x4_lane_i32(int z, uint lid, bool inverse) {
    uint base = lid & ~63u;
    uint lane64 = lid & 63u;
    uint shift_off = inverse ? 1u : 3u;
    for (uint st = 0u; st < 2u; ++st) {
        uint sh = st * 2u;
        uint grp_mask = 3u << sh;
        uint j = (lane64 >> sh) & 3u;
        uint neg_lane = (lane64 & ~grp_mask) | (((j + shift_off) & 3u) << sh);

        s_wht_i32[lid] = z;
        barrier();
        int p1 = s_wht_i32[base + (lane64 ^ (1u << sh))];
        int ns = s_wht_i32[base + neg_lane];
        int s = z + p1;
        barrier();

        s_wht_i32[lid] = s;
        barrier();
        int p2 = s_wht_i32[base + (lane64 ^ (2u << sh))];
        barrier();
        s = s + p2;
        z = s - shl_i32_safe(ns, 1u);
    }
    return z;
}

// Uniform workgroup-safe exact multi-window 24-bit integer peeling transform (H_64 or K_16)
// over full 62-bit StickyAccI64 inputs across all 64-lane blocks in the workgroup, accumulating
// into StickyAccI64 (0 float ops, 0 intermediate FP32 rounding).
void blk64_transform_sticky_i64_int(
    StickyAccI64 in_acc,
    uint in_nonfin,
    uint lid,
    uint tk,
    bool inverse,
    out StickyAccI64 out_acc,
    out uint out_nonfin
) {
    uint base = lid & ~63u;
    uint lane64 = lid & 63u;
    bool is_k16 = (tk == LSI4_GPU_TRANSFORM_KRONECKER16_C4X4);

    // Propagate non-finite indicator across 16-lane quarter (K_16) or 64-lane block (H_64).
    uint nf = (in_nonfin != 0u) ? 1u : 0u;
    s_wht_u32[lid] = nf;
    barrier();
    uint max_d = is_k16 ? 8u : 32u;
    for (uint d = max_d; d >= 1u; d >>= 1u) {
        uint peer_nf = s_wht_u32[base + (lane64 ^ d)];
        barrier();
        nf |= peer_nf;
        s_wht_u32[lid] = nf;
        barrier();
    }
    out_nonfin = nf;

    Lsi4U64 mag64 = (in_nonfin == 0u) ? lsi4_u64_abs_i64(in_acc.acc) : lsi4_u64_zero();
    uint sgn = lsi4_i64_is_neg(in_acc.acc) ? 1u : 0u;
    Lsi4U64 rem64 = lsi4_u64_zero();
    int et = 0;
    if (!lsi4_u64_is_zero(mag64)) {
        uint lz0 = lsi4_clz64(mag64);
        rem64 = lsi4_u64_shl(mag64, lz0);
        et = in_acc.exp2 + (63 - int(lz0));
    }

    out_acc = sticky_acc_i64_zero();
    int exp_shift = is_k16 ? -2 : -3;

    // Loop uniformly across the entire workgroup while ANY lane in the workgroup has rem64 != 0.
    while (true) {
        uint has_rem = lsi4_u64_is_zero(rem64) ? 0u : 1u;
        s_wht_u32[lid] = has_rem;
        barrier();
        uint any_wg = 0u;
        for (uint d = LSI4_VK_SPEC_LOCAL_SIZE_X >> 1u; d >= 1u; d >>= 1u) {
            if (lid < d) {
                s_wht_u32[lid] |= s_wht_u32[lid + d];
            }
            barrier();
        }
        any_wg = s_wht_u32[0];
        barrier();
        if (any_wg == 0u) {
            break;
        }

        // Compute per-block (16-lane for K_16, 64-lane for H_64) maximum active exponent em.
        int em = (!lsi4_u64_is_zero(rem64)) ? et : -32768;
        s_wht_i32[lid] = em;
        barrier();
        for (uint d = max_d; d >= 1u; d >>= 1u) {
            int p_em = s_wht_i32[base + (lane64 ^ d)];
            barrier();
            em = max(em, p_em);
            s_wht_i32[lid] = em;
            barrier();
        }

        int z = 0;
        if (!lsi4_u64_is_zero(rem64) && (em - et) <= 23) {
            uint d = uint(em - et);
            uint hi32 = lsi4_u64_to_uvec2(rem64).y;
            uint take = hi32 >> (8u + d);
            uint sh_consume = 24u - d;
            Lsi4U64 lo64 = lsi4_u64_shl(rem64, sh_consume);
            if (lsi4_u64_is_zero(lo64)) {
                rem64 = lsi4_u64_zero();
            } else {
                uint lz = lsi4_clz64(lo64);
                rem64 = lsi4_u64_shl(lo64, lz);
                et -= int(sh_consume + lz);
            }
            z = (sgn != 0u) ? -int(take) : int(take);
        }

        if (is_k16) {
            z = blk64_k16_c4x4_lane_i32(z, lid, inverse);
        } else {
            z = blk64_h64_lane_i32(z, lid);
        }

        if (z != 0 && em > -32768) {
            int win_exp = (em - 23) + exp_shift;
            out_acc = sticky_acc_i64_merge(out_acc, sticky_acc_i64_from_i32(z, win_exp));
        }
    }
}

void blk64_transform_dyadic_int(
    ActDyadicElem el,
    uint lid,
    uint tk,
    bool inverse,
    out StickyAccI64 out_acc,
    out uint out_nonfin
) {
    StickyAccI64 in_acc = (el.nonfin == 0u && el.sig24 != 0u)
        ? sticky_acc_i64_from_i64(lsi4_i64_from_sign_mag(el.sign != 0u, lsi4_u64_from_u32(el.sig24)), el.exp_top - 23)
        : sticky_acc_i64_zero();
    blk64_transform_sticky_i64_int(in_acc, el.nonfin, lid, tk, inverse, out_acc, out_nonfin);
}

#endif // LSI4_GPU_VULKAN_WALSH_HADAMARD_INTEGER_GLSL
