// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#pragma once
#pragma clang fp contract(off)

// gpu_amd/rdna4/conv/conv_im2col_and_transpose.hpp — Stage 4b (RDNA 4 Wave32): Pure-Integer
// Zero-Unpack Grouped Conv1d / Conv2d / Conv3d im2col & Coalesced NHWC -> NCHW Transpose Kernels
// (lsi4_rdna4_conv3d_im2col_b16, lsi4_rdna4_conv3d_im2col_b32,
// lsi4_rdna4_conv_nhwc_to_nchw_b16, lsi4_rdna4_conv_nhwc_to_nchw_b32).
//
// What this module computes:
//   1. divmod_u32_mul_hi_rdna4: Exact branchless 1-step unsigned 32-bit reciprocal Euclidean
//      division and modulo using hardware 32x32->64-bit high-half integer multiply (v_mul_hi_u32 /
//      s_mul_hi_u32) with host-precomputed recip_m = min(2^32 / d, 2^32 - 1) (0 v_rcp*, 0 v_div_*).
//   2. lsi4_rdna4_conv3d_im2col_{b16,b32}: Unpacks contiguous 5D activations
//      X[B, G * C_in_g, D_in, H_in, W_in] (subsuming 3D Conv1d and 4D Conv2d via unit leading
//      spatial extents) into zero-padded grouped patch matrices col[G, B * S_out, K_patch]
//      (where S_out = D_out * H_out * W_out and K_patch = C_in_g * K_d * K_h * K_w) using raw
//      16-bit (BF16/FP16) or 32-bit (FP32) integer bit moves and unsigned wrap-around bounds checks.
//   3. lsi4_rdna4_conv_nhwc_to_nchw_{b16,b32}: Transposes grouped 2D GEMM outputs
//      src[G, B * S_out, M_g] (including [B, S_out, C_out] when G == 1) into contiguous NCHW
//      outputs dst[B, G * M_g, S_out] via a bank-conflict-free [32][33] Local Data Share tile,
//      handling arbitrary odd or even S_out and M_g without alignment hazards.
//
// Why its math is exact:
//   Formally verified in pure Init-only Lean 4 (proofs/LosslessSparseInt4/Rdna4ConvIm2colEquivalence.lean):
//     - divmod_u32_mul_hi_one_step_exact & bv32_divmod_mul_hi_one_step_exact prove that for all
//       x < 2^32 and 1 <= d < 2^32, q0 = (x * recip_m) >> 32 satisfies q0 * d <= x, r0 = x - q0 * d < 2 * d,
//       and a single [r0 >= d] subtraction yields exact (x / d, x % d) with 0 overflow.
//     - coordInBounds_iff_unsigned_bv32 proves (u32)(raw - pad) < (u32)dim is equivalent to signed
//       0 <= raw - pad < dim for all practical spatial extents (< 2^31).
//     - conv3d_im2col_gemm_transpose_exact_equivalence, conv3d_subsumes_conv{1d,2d}_exact, and
//       conv3d_patch_embed_non_overlapping_in_bounds prove bit-exact ordered reduction equivalence
//       with direct grouped Conv1d/Conv2d/Conv3d and 0 runtime weight repacking.
//
// Used by:
//   - Included by gpu_amd/lsi4_rdna4_gfx120x.cpp.
//   - Launched by engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/conv_executor.rs.
//
// Calls:
//   - Shared RDNA 4 types, global address-space pointers (CGPtr, GPtr), divmod_u32_pure_int, and
//     _strict_barrier in gpu_amd/rdna4/common/vdot_and_wmma_ops.hpp (and include/lsi4_gpu_abi.h).

#include "../common/vdot_and_wmma_ops.hpp"

// ============================================================================
// 1. Exact One-Step Branchless u32 Reciprocal Division & Modulo (0 Float Ops)
// ============================================================================

// Compute exact q_out = x / d and r_out = x % d for any u32 x and d >= 1 given
// recip_m = (d == 1u) ? 0xFFFFFFFFu : (u32)((1ULL << 32u) / (u64)d).
// Matches Lean 4 theorem bv32_divmod_mul_hi_one_step_exact (0 v_rcp*, 0 v_div_*, 0 float ops).
static __attribute__((always_inline)) void divmod_u32_mul_hi_rdna4(
    u32 x,
    u32 d,
    u32 recip_m,
    u32& q_out,
    u32& r_out
) {
    u32 q0 = (u32)(((u64)x * (u64)recip_m) >> 32u);
    u32 r0 = x - q0 * d;
    bool ge = (r0 >= d);
    q_out = ge ? (q0 + 1u) : q0;
    r_out = ge ? (r0 - d) : r0;
}

// ============================================================================
// 2. Shared Pure-Integer Grouped Conv3d / Conv2d / Conv1d im2col Implementation
// ============================================================================

// Launch geometry:
//   grid  = (ceil(p.k_patch / 32), ceil((p.batch_size * p.spatial_out_elems) / 8), p.groups)
//   block = (32, 8, 1) (or (256, 1, 1) — both map identically to 8 Wave32 wavefronts x 32 lanes).
// Each Wave32 wavefront owns one spatial output row bs = blockIdx.y * 8 + wave_id (making
// (b_idx, od, oh, ow) 100% wave-uniform in scalar registers) and writes 32 contiguous patch
// columns k = blockIdx.x * 32 + lane along col[g_idx, bs, k].
template <typename ElemUint>
static __attribute__((always_inline)) void run_rdna4_conv3d_im2col_int(
    CGPtr<ElemUint> __restrict__ x_ptr,
    GPtr<ElemUint> __restrict__ col_ptr,
    const Lsi4Conv3dParams& p
) {
    u32 tid = __builtin_amdgcn_workitem_id_y() * 32u + __builtin_amdgcn_workitem_id_x();
    u32 lane = tid & 31u;
    u32 wave_id = tid >> 5u;

    u32 k = __builtin_amdgcn_workgroup_id_x() * 32u + lane;
    u32 bs = __builtin_amdgcn_workgroup_id_y() * 8u + wave_id;
    u32 g_idx = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_workgroup_id_z());

    u64 bs_total_u64 = (u64)p.batch_size * (u64)p.spatial_out_elems;
    if (g_idx >= p.groups || (u64)bs >= bs_total_u64 || k >= p.k_patch) {
        return;
    }

    // Wave-uniform output coordinate unpacking: bs -> (b_idx, s_rem) -> (od, oh, ow).
    u32 bs_uni = __builtin_amdgcn_readfirstlane(bs);
    u32 b_idx = 0u;
    u32 s_rem = 0u;
    divmod_u32_mul_hi_rdna4(bs_uni, p.spatial_out_elems, p.recip_s_out, b_idx, s_rem);
    u32 od = 0u;
    u32 hw_rem = 0u;
    divmod_u32_mul_hi_rdna4(s_rem, p.out_hw, p.recip_out_hw, od, hw_rem);
    u32 oh = 0u;
    u32 ow = 0u;
    divmod_u32_mul_hi_rdna4(hw_rem, p.w_out, p.recip_w_out, oh, ow);

    b_idx = __builtin_amdgcn_readfirstlane(b_idx);
    od = __builtin_amdgcn_readfirstlane(od);
    oh = __builtin_amdgcn_readfirstlane(oh);
    ow = __builtin_amdgcn_readfirstlane(ow);

    // Per-lane patch column unpacking: k -> (icg, kd, kh, kw) matching decode4DFromPair.
    u32 icg = 0u;
    u32 k_rem_dhw = 0u;
    divmod_u32_mul_hi_rdna4(k, p.k_dhw, p.recip_k_dhw, icg, k_rem_dhw);
    u32 kd = 0u;
    u32 k_rem_hw = 0u;
    divmod_u32_mul_hi_rdna4(k_rem_dhw, p.k_hw, p.recip_k_hw, kd, k_rem_hw);
    u32 kh = 0u;
    u32 kw = 0u;
    divmod_u32_mul_hi_rdna4(k_rem_hw, p.k_w, p.recip_k_w, kh, kw);

    // Branchless unsigned 32-bit wrap-around spatial bounds check (coordInBounds_iff_unsigned_bv32).
    u32 id = od * p.stride_d + kd * p.dil_d - p.pad_d;
    u32 ih = oh * p.stride_h + kh * p.dil_h - p.pad_h;
    u32 iw = ow * p.stride_w + kw * p.dil_w - p.pad_w;
    bool in_bounds = (id < p.d_in) && (ih < p.h_in) && (iw < p.w_in);

    ElemUint val_bits = (ElemUint)0u;
    if (in_bounds) {
        u64 c_in_idx = (u64)g_idx * (u64)p.in_channels_per_group + (u64)icg;
        u64 c_in_total = (u64)p.groups * (u64)p.in_channels_per_group;
        u64 x_spatial = (u64)id * (u64)p.in_hw + (u64)ih * (u64)p.w_in + (u64)iw;
        u64 x_idx = ((u64)b_idx * c_in_total + c_in_idx) * (u64)p.in_dhw + x_spatial;
        val_bits = x_ptr[x_idx];
    }

    u64 col_idx = ((u64)g_idx * bs_total_u64 + (u64)bs_uni) * (u64)p.k_patch + (u64)k;
    col_ptr[col_idx] = val_bits;
}

// ============================================================================
// 3. Shared Pure-Integer Bank-Conflict-Free [32][33] LDS NHWC -> NCHW Transpose
// ============================================================================

// Launch geometry:
//   grid  = (ceil(p.out_channels_per_group / 32), ceil(p.spatial_out_elems / 32), p.batch_size * p.groups)
//   block = (32, 8, 1) (or (256, 1, 1) — 256 threads reading 4 rows/thread and writing 4 rows/thread).
// Maps src[(g_idx * p.batch_size * p.spatial_out_elems + b_idx * p.spatial_out_elems + s_idx) * p.out_channels_per_group + mg_idx] ([G, B * S_out, M_g])
// onto dst[(b_idx * (p.groups * p.out_channels_per_group) + g_idx * p.out_channels_per_group + mg_idx) * p.spatial_out_elems + s_idx] ([B, G * M_g, S_out]).
template <typename ElemUint>
static __attribute__((always_inline)) void run_rdna4_conv_nhwc_to_nchw_int(
    __attribute__((address_space(3))) u32 (&lds_tile)[32][33],
    CGPtr<ElemUint> __restrict__ src_ptr,
    GPtr<ElemUint> __restrict__ dst_ptr,
    const Lsi4ConvTransposeParams& p
) {
    u32 bz = __builtin_amdgcn_readfirstlane(__builtin_amdgcn_workgroup_id_z());
    u64 bg_total = (u64)p.batch_size * (u64)p.groups;
    if ((u64)bz >= bg_total || p.out_channels_per_group == 0u || p.spatial_out_elems == 0u) {
        return;
    }

    // Workgroup-uniform split bz = g_idx * p.batch_size + b_idx with zero float/reciprocal ops.
    u32 g_idx = 0u;
    u32 b_idx = 0u;
    if (p.groups <= 1u) {
        g_idx = 0u;
        b_idx = bz;
    } else if (p.batch_size <= 1u) {
        g_idx = bz;
        b_idx = 0u;
    } else {
        g_idx = divmod_u32_pure_int(bz, p.batch_size, b_idx);
    }
    g_idx = __builtin_amdgcn_readfirstlane(g_idx);
    b_idx = __builtin_amdgcn_readfirstlane(b_idx);

    u32 tid = __builtin_amdgcn_workitem_id_y() * 32u + __builtin_amdgcn_workitem_id_x();
    u32 tx = tid & 31u;
    u32 ty = tid >> 5u;

    u32 mg_base = __builtin_amdgcn_workgroup_id_x() * 32u;
    u32 s_base = __builtin_amdgcn_workgroup_id_y() * 32u;

    // Phase 1: Coalesced global reads along innermost M_g axis into padded [32][33] LDS tile.
    u32 mg_col = mg_base + tx;
    u64 src_gb_base = ((u64)g_idx * (u64)p.batch_size + (u64)b_idx) * (u64)p.spatial_out_elems;
    #pragma unroll
    for (u32 i = 0u; i < 4u; ++i) {
        u32 s_local = ty + i * 8u;
        u32 s_idx = s_base + s_local;
        u32 val = 0u;
        if (s_idx < p.spatial_out_elems && mg_col < p.out_channels_per_group) {
            u64 src_idx = (src_gb_base + (u64)s_idx) * (u64)p.out_channels_per_group + (u64)mg_col;
            val = (u32)src_ptr[src_idx];
        }
        lds_tile[s_local][tx] = val;
    }

    _strict_barrier();

    // Phase 2: Bank-conflict-free transposed LDS reads and coalesced global writes along S_out.
    u32 s_col = s_base + tx;
    u64 c_out_total = (u64)p.groups * (u64)p.out_channels_per_group;
    u64 dst_b_base = (u64)b_idx * c_out_total + (u64)g_idx * (u64)p.out_channels_per_group;
    #pragma unroll
    for (u32 i = 0u; i < 4u; ++i) {
        u32 mg_local = ty + i * 8u;
        u32 mg_idx = mg_base + mg_local;
        u32 val = lds_tile[tx][mg_local];
        if (mg_idx < p.out_channels_per_group && s_col < p.spatial_out_elems) {
            u64 dst_idx = (dst_b_base + (u64)mg_idx) * (u64)p.spatial_out_elems + (u64)s_col;
            dst_ptr[dst_idx] = (ElemUint)val;
        }
    }
}

// ============================================================================
// 4. Exported RDNA 4 Wave32 Pure-Integer Convolution Kernel Entrypoints (4)
// ============================================================================

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_conv3d_im2col (BF16 / FP16).
// Calls: run_rdna4_conv3d_im2col_int<lsi4_gpu_u16>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_conv3d_im2col_b16(
    CGPtr<lsi4_gpu_u16> __restrict__ x_u16,
    GPtr<lsi4_gpu_u16> __restrict__ col_u16,
    Lsi4Conv3dParams p
) {
    run_rdna4_conv3d_im2col_int<lsi4_gpu_u16>(x_u16, col_u16, p);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_conv3d_im2col (FP32).
// Calls: run_rdna4_conv3d_im2col_int<u32>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_conv3d_im2col_b32(
    CGPtr<u32> __restrict__ x_u32,
    GPtr<u32> __restrict__ col_u32,
    Lsi4Conv3dParams p
) {
    run_rdna4_conv3d_im2col_int<u32>(x_u32, col_u32, p);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_conv_nhwc_to_nchw (BF16 / FP16).
// Calls: run_rdna4_conv_nhwc_to_nchw_int<lsi4_gpu_u16>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_conv_nhwc_to_nchw_b16(
    CGPtr<lsi4_gpu_u16> __restrict__ src_u16,
    GPtr<lsi4_gpu_u16> __restrict__ dst_u16,
    Lsi4ConvTransposeParams p
) {
    __lds u32 s_tile[32][33];
    run_rdna4_conv_nhwc_to_nchw_int<lsi4_gpu_u16>(s_tile, src_u16, dst_u16, p);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_conv_nhwc_to_nchw (FP32).
// Calls: run_rdna4_conv_nhwc_to_nchw_int<u32>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_rdna4_conv_nhwc_to_nchw_b32(
    CGPtr<u32> __restrict__ src_u32,
    GPtr<u32> __restrict__ dst_u32,
    Lsi4ConvTransposeParams p
) {
    __lds u32 s_tile[32][33];
    run_rdna4_conv_nhwc_to_nchw_int<u32>(s_tile, src_u32, dst_u32, p);
}
