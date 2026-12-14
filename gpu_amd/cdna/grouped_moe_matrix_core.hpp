// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
#ifndef LSI4_GPU_AMD_CDNA_GROUPED_MOE_MATRIX_CORE_HPP
#define LSI4_GPU_AMD_CDNA_GROUPED_MOE_MATRIX_CORE_HPP

// gpu_amd/cdna/grouped_moe_matrix_core.hpp — Stage 2C (Instinct CDNA 3/4 Wave64): Device-Resident
// Lsi4MoeExpertPtrs 4-Launch Grouped Integer Matrix-Core Mixture-of-Experts Pipeline,
// Pure-Integer Tier/Raw Dequantizers for hipBLASLt, CSR Patch & Bounded Scratch Unpacker.
//
// What this module computes:
//   Implements the zero-host-sync, zero-VALU-GEMM AMD Instinct CDNA 3/4 (gfx942, gfx950, Wave64)
//   grouped Mixture-of-Experts forward pipeline in strict chronological execution order:
//     1. Launch 1 (lsi4_cdna_moe_bucket_and_slice_act): Deterministic GPU (token, expert)
//        bucketing into 16-token Lsi4MoeTileWorkItem worklists paired with shared pure-integer
//        Policy A input activation slicing (1-limb INT8, 2-limb BFP16, or 3-limb BFP24).
//     2. Launch 2 (lsi4_cdna_moe_gate_up_swiglu_{raw,direct,direct_fp32,sparse,spi8,dyadic,
//        dyadic_fp32}_mc, plus lsi4_cdna_moe_swiglu_slice_from_sticky for multi-family, sub-64
//        companions, unaligned inter_dim, or rotated H_64 down_proj): <16-KB grouped gate + up
//        32-bit integer Matrix-Core evaluation over gridDim.z active expert tiles, v_div_scale-free
//        fused SwiGLU (silu(gate) * up), and in-workgroup intermediate CdnaActTile slicing.
//     3. Launch 3 (lsi4_cdna_moe_grouped_down_{raw,direct,direct_fp32,sparse,spi8,comp,csp,
//        dyadic,dyadic_fp32}_mc): <16-KB grouped down (and single-projection) 32-bit integer
//        Matrix-Core evaluation emitting unrounded StickySplitKPartI64 or StickySplitKPartU128
//        partial rows per active route.
//     4. Launch 4 (lsi4_cdna_moe_combine_{rne,fp32_rne}): <16-KB zero-filled (0x0000)
//        deterministic smallest-expert-index weighted combine folding per-expert down companion
//        row scale, post-scale, bias, and routing weight in sticky i64 / u128 before one
//        IEEE-754 Round-to-Nearest-Even step and 0x07060302 pair-packing.
//     5. Auxiliary Stage 2C helpers: Pure-integer raw/tier/activation unpackers (<16 KB) feeding
//        normal hipBLASLt matmul, standalone Compressed Sparse Row patch (lsi4_cdna_csr_patch_gemm_f32),
//        and bounded on-stream tile/block unpacker (lsi4_cdna_v3_unpack_to_scratch).
//
// Why its math is exact:
//   All 9 disjoint subformat families match plan_binder.rs::mc_family_bit_for_bucket 1-to-1 and
//   execute on 64-lane 32-bit integer Matrix Cores (v_mfma_i32_16x16x32_i8 on gfx942,
//   v_mfma_i32_16x16x64_i8 on gfx950, and v_smfmac_i32_16x16x64_i8 on both) into 64-bit StickyAccI64
//   or 128-bit StickySuperAccI128 accumulators with < 16,384-byte .text, zero True16 instructions,
//   zero v_div_scale / buffer_gl0_inv hazards, zero Local Data Share bank conflicts, and zero
//   register spills; Launch 4 sorts each token's active top-k slots by ascending (expert_id, slot),
//   matching RDNA 4 Wave32 and the deterministic CPU VNNI reference order bit-for-bit.
//
// Used by:
//   - Included fourth in chronological execution order by gpu_amd/lsi4_cdna_instinct.cpp
//   - Entrypoints resolved and launched by engine/src/backends/hip/kernel_launchers.rs and
//     engine/src/runtime/moe_executor.rs
//
// Calls:
//   - Primitives in gpu_amd/cdna/{activation_integer_slicer, direct_matrix_core_gemm,
//     dyadic_swar_matrix_core_gemm}.hpp and gpu_amd/include/{splitk_epilogue_common,
//     walsh_hadamard_integer}.hpp.

#include "dyadic_swar_matrix_core_gemm.hpp"
#include "../include/inline_outlier_strip.hpp"
#include "../include/splitk_epilogue_common.hpp"
#include "../include/walsh_hadamard_integer.hpp"

// Internal call-flag bits and u32 word offsets for CDNA Wave64 grouped MoE kernels.
static constexpr u32 LSI4_CDNA_MOE_BUCKET_SKIP_NATIVE_HIPBLASLT = (1u << 0u);
static constexpr u32 LSI4_CDNA_MOE_BUCKET_SLICE_INPUT_ACTS      = (1u << 1u);
static constexpr u32 LSI4_CDNA_MOE_DOWN_ACT_INDEXED_BY_TOKEN    = (1u << 0u);
static constexpr u32 LSI4_CDNA_MOE_DOWN_ACCUMULATE_PARTIAL      = (1u << 1u);
static constexpr u32 LSI4_CDNA_MOE_SWIGLU_SAVE_INTER_F32        = (1u << 2u);
// Bits [3:2] of down_flags encode projection selector: 0 => down (+80), 1 => gate (+0), 2 => up (+40).
static constexpr u32 LSI4_CDNA_MOE_DOWN_PROJ_SEL_SHIFT          = 2u;

static constexpr u32 LSI4_CDNA_MOE_EXPERT_U32_WORDS             = 32u; // 128 bytes
static constexpr u32 LSI4_CDNA_MOE_PROJ_U32_WORDS               = 10u; // 40 bytes
static constexpr u32 LSI4_CDNA_MOE_PROJ_PLANES_LO               = 0u;  // +0
static constexpr u32 LSI4_CDNA_MOE_PROJ_MC_PLAN_LO              = 2u;  // +8
static constexpr u32 LSI4_CDNA_MOE_PROJ_BIAS_LO                 = 4u;  // +16
static constexpr u32 LSI4_CDNA_MOE_PROJ_POST_SIG                = 6u;  // +24
static constexpr u32 LSI4_CDNA_MOE_PROJ_POST_EF                 = 7u;  // +28
static constexpr u32 LSI4_CDNA_MOE_PROJ_ROW_OFFSET              = 8u;  // +32
static constexpr u32 LSI4_CDNA_MOE_PROJ_M_TOTAL_ROWS            = 9u;  // +36
static constexpr u32 LSI4_CDNA_MOE_EXP_FLAGS_WORD               = 31u; // +124

// Nine disjoint <16-KB CDNA Matrix-Core families matching plan_binder.rs::mc_family_bit_for_bucket.
enum CdnaMoeMcFamily : u32 {
    CDNA_MOE_FAM_RAW         = 0u, // MC_CALL_FLAG_RAW_MODE: raw INT8, UINT8, INT4, UINT4, NVFP4, FP8, GPTQ
    CDNA_MOE_FAM_DIRECT      = 1u, // MC_CALL_FAM_DIRECT: subfmt 10, 12, 14, 20
    CDNA_MOE_FAM_DIRECT_FP32 = 2u, // MC_CALL_FAM_DIRECT_FP32: subfmt 13, 15, 17 (StickySuperAccI128)
    CDNA_MOE_FAM_SPARSE      = 3u, // MC_CALL_FAM_SPARSE: subfmt 1, 2, 3, 4, 6
    CDNA_MOE_FAM_SPI8        = 4u, // MC_CALL_FAM_SPI8: subfmt 5, 7, 8, 9, 11
    CDNA_MOE_FAM_SUB64_COMP  = 5u, // MC_CALL_FAM_SUB64_COMP: subfmt 2, 7, 8, 10, 12, 13, 15, 17 + sub64
    CDNA_MOE_FAM_SUB64_CSP   = 6u, // MC_CALL_FAM_SUB64_CSP: subfmt 1, 9, 20 + sub64
    CDNA_MOE_FAM_DYADIC      = 7u, // MC_CALL_FAM_DYADIC: subfmt 16, 19, 21
    CDNA_MOE_FAM_DYADIC_FP32 = 8u  // MC_CALL_FAM_DYADIC_FP32: subfmt 18 (StickySuperAccI128)
};

template <u32 FAM>
static constexpr bool moe_fam_uses_u128_cdna() {
    return FAM == CDNA_MOE_FAM_DIRECT_FP32 || FAM == CDNA_MOE_FAM_DYADIC_FP32;
}

template <u32 FAM>
static __attribute__((always_inline)) bool match_moe_v3_subfmt_cdna(u32 sub) {
    if constexpr (FAM == CDNA_MOE_FAM_DIRECT) {
        return sub == 10u || sub == 12u || sub == 14u || sub == 20u;
    } else if constexpr (FAM == CDNA_MOE_FAM_DIRECT_FP32) {
        return sub == 13u || sub == 15u || sub == 17u;
    } else if constexpr (FAM == CDNA_MOE_FAM_SPARSE) {
        return sub == 1u || sub == 2u || sub == 3u || sub == 4u || sub == 6u;
    } else if constexpr (FAM == CDNA_MOE_FAM_SPI8) {
        return sub == 5u || sub == 7u || sub == 8u || sub == 9u || sub == 11u;
    } else if constexpr (FAM == CDNA_MOE_FAM_SUB64_COMP) {
        return sub == 2u || sub == 7u || sub == 8u || sub == 10u || sub == 12u || sub == 13u || sub == 15u || sub == 17u;
    } else if constexpr (FAM == CDNA_MOE_FAM_SUB64_CSP) {
        return sub == 1u || sub == 9u || sub == 20u;
    } else if constexpr (FAM == CDNA_MOE_FAM_DYADIC) {
        return sub == 16u || sub == 19u || sub == 21u;
    } else if constexpr (FAM == CDNA_MOE_FAM_DYADIC_FP32) {
        return sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F32_14;
    } else {
        return false;
    }
}

// ============================================================================
// 1. Launch 1: Deterministic GPU Bucketing + Shared Integer Activation Slicing
// ============================================================================

union CdnaMoeBucketSliceLds {
    struct {
        u32 s_counts[512];
        u32 s_cursors[512];
        u32 s_chunk_eid[256];
    } bkt;
    i32 s_q24_all[4][68];
};

// Deterministic Wave64 (token, expert) bucketing into 16-route Lsi4MoeTileWorkItem records paired
// with shared Policy A pure-integer input activation slicing (1-limb INT8, 2-limb BFP16, 3-limb BFP24).
// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_moe_bucket_and_slice_act.
// Calls: unpack_act_elem_dyadic_int, scale_act_dyadic_elem_int, wave64_transform_dyadic_lane_int,
//   pack_act_tile_record_cdna_int, _strict_barrier, _wave64_lds_fence.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_moe_bucket_and_slice_act(
    const Lsi4MoeExpertPtrs* __restrict__ expert_ptrs,
    const i32* __restrict__ expert_ids_i32,
    const u32* __restrict__ expert_weights_u32,
    const u32* __restrict__ x_in_u32,
    const u32* __restrict__ sign_mask_u32,
    u64 sign_seed_u64,
    u32* __restrict__ d_expert_counts_u32,
    u32* __restrict__ d_sorted_routes_u32,
    Lsi4MoeTileWorkItem* __restrict__ d_worklist,
    u32* __restrict__ d_counters_u32,
    u32* __restrict__ out_act_nat_tiles_u32,
    u32* __restrict__ out_act_h64_tiles_u32,
    f32 input_scale_inv,
    u32 num_experts,
    u32 n_tokens,
    u32 top_k,
    u32 K,
    u32 act_dtype,
    u32 transform_kind,
    u32 bucket_flags
) {
    __lds CdnaMoeBucketSliceLds lds;

    const u32* exp_table_u32 = pin_ptr_to_vgpr((const u32*)expert_ptrs);
    expert_ids_i32 = (const i32*)pin_ptr_to_vgpr(expert_ids_i32);
    expert_weights_u32 = pin_ptr_to_vgpr(expert_weights_u32);
    x_in_u32 = pin_ptr_to_vgpr(x_in_u32);
    sign_mask_u32 = pin_ptr_to_vgpr(sign_mask_u32);
    d_expert_counts_u32 = (u32*)pin_ptr_to_vgpr(d_expert_counts_u32);
    d_sorted_routes_u32 = (u32*)pin_ptr_to_vgpr(d_sorted_routes_u32);
    d_worklist = (Lsi4MoeTileWorkItem*)pin_ptr_to_vgpr(d_worklist);
    d_counters_u32 = (u32*)pin_ptr_to_vgpr(d_counters_u32);
    out_act_nat_tiles_u32 = (u32*)pin_ptr_to_vgpr(out_act_nat_tiles_u32);
    out_act_h64_tiles_u32 = (u32*)pin_ptr_to_vgpr(out_act_h64_tiles_u32);

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 bz = __builtin_amdgcn_workgroup_id_z();

    if (bz == 0u) {
        if (__builtin_amdgcn_workgroup_id_x() != 0u || __builtin_amdgcn_workgroup_id_y() != 0u) {
            return;
        }
        bool use_lds_hist = (num_experts <= 512u);
        u32* cnt_buf = use_lds_hist ? lds.bkt.s_counts : d_expert_counts_u32;
        u32* cur_buf = use_lds_hist ? lds.bkt.s_cursors : (d_expert_counts_u32 + num_experts);

        #pragma clang loop unroll(disable)
        for (u32 e = tid; e < num_experts; e += 256u) {
            cnt_buf[e] = 0u;
        }
        if (!use_lds_hist) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        }
        _strict_barrier();

        u32 total_r = n_tokens * top_k;
        bool skip_native = (bucket_flags & LSI4_CDNA_MOE_BUCKET_SKIP_NATIVE_HIPBLASLT) != 0u;

        #pragma clang loop unroll(disable)
        for (u32 r = tid; r < total_r; r += 256u) {
            i32 eid = expert_ids_i32[r];
            u32 ew_b = (expert_weights_u32 != nullptr) ? expert_weights_u32[r] : 0x3F800000u;
            bool ok = (eid >= 0 && (u32)eid < num_experts && (ew_b & 0x7FFFFFFFu) != 0u);
            if (ok && skip_native && exp_table_u32 != nullptr) {
                u32 ef = exp_table_u32[(u32)eid * LSI4_CDNA_MOE_EXPERT_U32_WORDS + LSI4_CDNA_MOE_EXP_FLAGS_WORD];
                ok = (ef & LSI4_MOE_EXPERT_FLAG_NATIVE_HIPBLASLT) == 0u;
            }
            if (ok) {
                __atomic_fetch_add(&cnt_buf[(u32)eid], 1u, __ATOMIC_RELAXED);
            }
        }
        if (!use_lds_hist) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        }
        _strict_barrier();

        if (tid == 0u) {
            u32 cur_r = 0u;
            u32 cur_t = 0u;
            #pragma clang loop unroll(disable)
            for (u32 e = 0u; e < num_experts; ++e) {
                u32 c = cnt_buf[e];
                cur_buf[e] = cur_r;
                u32 te = (c + 15u) >> 4u;
                #pragma clang loop unroll(disable)
                for (u32 ti = 0u; ti < te; ++ti) {
                    u32 rem = c - ti * 16u;
                    d_worklist[cur_t + ti] = Lsi4MoeTileWorkItem{
                        e,
                        cur_r + ti * 16u,
                        (rem < 16u) ? rem : 16u,
                        0u
                    };
                }
                cur_r += c;
                cur_t += te;
            }
            d_counters_u32[0] = cur_t;
            d_counters_u32[1] = cur_r;
        }
        if (!use_lds_hist) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        }
        _strict_barrier();

        if (top_k == 0u || total_r == 0u) {
            return;
        }

        u32 tok_iter = 0u;
        u32 slot_rem = tid;
        #pragma clang loop unroll(disable)
        while (slot_rem >= top_k) {
            slot_rem -= top_k;
            ++tok_iter;
        }

        #pragma clang loop unroll(disable)
        for (u32 r_base = 0u; r_base < total_r; r_base += 256u) {
            u32 r = r_base + tid;
            u32 my_eid = 0xFFFFFFFFu;
            if (r < total_r) {
                i32 eid = expert_ids_i32[r];
                u32 ew_b = (expert_weights_u32 != nullptr) ? expert_weights_u32[r] : 0x3F800000u;
                bool ok = (eid >= 0 && (u32)eid < num_experts && (ew_b & 0x7FFFFFFFu) != 0u);
                if (ok && skip_native && exp_table_u32 != nullptr) {
                    u32 ef = exp_table_u32[(u32)eid * LSI4_CDNA_MOE_EXPERT_U32_WORDS + LSI4_CDNA_MOE_EXP_FLAGS_WORD];
                    ok = (ef & LSI4_MOE_EXPERT_FLAG_NATIVE_HIPBLASLT) == 0u;
                }
                if (ok) {
                    my_eid = (u32)eid;
                }
            }
            lds.bkt.s_chunk_eid[tid] = my_eid;
            _strict_barrier();

            u32 base_pos = 0u;
            u32 rank = 0u;
            bool is_last = false;
            if (my_eid != 0xFFFFFFFFu) {
                base_pos = cur_buf[my_eid];
                #pragma clang loop unroll(disable)
                for (u32 j = 0u; j < tid; ++j) {
                    if (lds.bkt.s_chunk_eid[j] == my_eid) {
                        ++rank;
                    }
                }
                is_last = true;
                #pragma clang loop unroll(disable)
                for (u32 j = tid + 1u; j < 256u; ++j) {
                    if (lds.bkt.s_chunk_eid[j] == my_eid) {
                        is_last = false;
                        break;
                    }
                }
                u32 dst = base_pos + rank;
                d_sorted_routes_u32[dst * 2u + 0u] = tok_iter;
                d_sorted_routes_u32[dst * 2u + 1u] = r;
            }
            _strict_barrier();
            if (my_eid != 0xFFFFFFFFu && is_last) {
                cur_buf[my_eid] = base_pos + rank + 1u;
                if (!use_lds_hist) {
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                }
            }
            _strict_barrier();

            slot_rem += 256u;
            #pragma clang loop unroll(disable)
            while (slot_rem >= top_k) {
                slot_rem -= top_k;
                ++tok_iter;
            }
        }
        return;
    }

    if ((bucket_flags & LSI4_CDNA_MOE_BUCKET_SLICE_INPUT_ACTS) == 0u) {
        return;
    }

    u32 wave_id = tid >> 6u;
    u32 lane = tid & 63u;
    u32 blk64 = __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    u32 tok = __builtin_amdgcn_workgroup_id_y();
    u32 num_b64 = (K + 63u) >> 6u;
    if (tok >= n_tokens || blk64 >= num_b64) {
        return;
    }

    u32 s_lo = opaque_u32_v((u32)sign_seed_u64);
    u32 s_hi = opaque_u32_v((u32)(sign_seed_u64 >> 32u));
    sign_seed_u64 = ((u64)s_hi << 32u) | (u64)s_lo;

    __attribute__((address_space(3))) i32* s_q24 = lds.s_q24_all[wave_id];
    u32 rec_off = (tok * num_b64 + blk64) * CDNA_ACT_TILE_U32_STRIDE;
    u32 kg = blk64 * 64u + lane;
    bool valid = (kg < K);

    u32 scale_bits = f32_to_u32_bits(input_scale_inv);
    bool scale_is_unit = (scale_bits == 0x3F800000u);

    ActDyadicElem el = valid
        ? scale_act_dyadic_elem_int(unpack_act_elem_dyadic_int(x_in_u32, tok * K + kg, act_dtype), scale_bits)
        : act_dyadic_zero();

    u32 k16_anchor = (transform_kind >> 8u) & 1u;
    bool single_tok = (n_tokens == 1u);
    u32 tk = transform_kind & LSI4_GPU_TRANSFORM_KIND_MASK;
    bool is_rot = (tk != LSI4_GPU_TRANSFORM_NONE);
    i32 base_qmin = scale_is_unit ? min_subnormal_quantum_exp_for_dtype(act_dtype) : -149;
    i32 direct_exp8 = (act_dtype == LSI4_GPU_DTYPE_NVFP4) ? -1 : 0;

    bool nat_direct_i8 = false;
    u32 nat_tier = select_cdna_act_prec_tier(act_dtype, transform_kind, false, scale_is_unit, nat_direct_i8);
    i32 di_base = (nat_direct_i8 && valid) ? unpack_cdna_discrete_act_i8_val(x_in_u32, tok * K + kg, act_dtype) : 0;

    CdnaSliceLaneInt rot_in = cdna_slice_lane_from_dyadic(el, di_base);
    i32 rot_qmin = base_qmin;

    if (out_act_h64_tiles_u32 != nullptr && is_rot) {
        ActDyadicElem r_el = el;
        if (valid && r_el.sig24 != 0u && sign_flip_bit(sign_mask_u32, sign_seed_u64, kg) != 0u) {
            r_el.sign ^= 1u;
        }
        StickyAccI64 sa;
        u32 nf = 0u;
        wave64_transform_dyadic_lane_int(r_el, lane, tk, false, sa, nf);
        rot_in = cdna_slice_lane_from_sticky_i64(sa, nf);
        rot_qmin = base_qmin - ((tk == LSI4_GPU_TRANSFORM_KRONECKER16_C4X4) ? 2 : 3);
        if (rot_qmin < -149) rot_qmin = -149;
    }

    bool h64_direct_i8 = false;
    u32 h64_tier = select_cdna_act_prec_tier(act_dtype, transform_kind, is_rot, scale_is_unit, h64_direct_i8);

    #pragma clang loop unroll(disable)
    for (u32 pass = 0u; pass < 2u; ++pass) {
        u32* dst_tiles = (pass == 0u) ? out_act_nat_tiles_u32 : out_act_h64_tiles_u32;
        if (dst_tiles == nullptr) {
            continue;
        }
        if (pass == 1u && out_act_nat_tiles_u32 != nullptr) {
            _wave64_lds_fence();
        }
        CdnaSliceLaneInt p_in = (pass == 0u) ? cdna_slice_lane_from_dyadic(el, di_base) : rot_in;
        pack_act_tile_record_cdna_int(
            dst_tiles + rec_off,
            p_in,
            lane,
            (pass == 0u) ? k16_anchor : 0u,
            (pass == 0u) ? nat_tier : h64_tier,
            (pass == 0u) ? nat_direct_i8 : h64_direct_i8,
            direct_exp8,
            (pass == 0u) ? base_qmin : rot_qmin,
            single_tok,
            s_q24
        );
    }
}

// ============================================================================
// 2. Compact <16-KB CDNA Wave64 Grouped MoE Matrix-Core Primitives
// ============================================================================

template <bool USE_U128>
static __attribute__((always_inline)) void stage_cdna_moe_act_t(
    __attribute__((address_space(3))) CdnaMcSpecLds<true, USE_U128>& lds,
    const u32* single_src,
    const u32* d_sorted_routes_u32,
    u32 route_start,
    u32 route_count,
    bool index_by_tok,
    u32 num_b64,
    u32 blk64,
    u32 wave_id,
    u32 lane
) {
    u32 c_loc = lane & 15u;
    u32 group = lane >> 4u;
    bool valid = (c_loc < route_count);
    u32 act_row = 0u;
    if (valid) {
        u32 r_pos = route_start + c_loc;
        act_row = index_by_tok ? d_sorted_routes_u32[r_pos * 2u + 0u] : r_pos;
    }
    const u32* g_rec = ptr_add_u32_masked(single_src, (act_row * num_b64 + blk64) * CDNA_ACT_TILE_U32_STRIDE);
    #pragma clang loop unroll(disable)
    for (u32 step = 0u; step < 3u; ++step) {
        u32 wo = step * 16u + wave_id * 4u + group;
        if (wo < 36u) {
            u32 src_w = (wo < 32u) ? wo : (LSI4_CDNA_ACT_SCALE_X24_WORD + (wo - 32u));
            lds.act_t[wo][cdna_act_lds_col32(wo, c_loc)] = valid ? g_rec[src_w] : 0u;
        }
    }
    _strict_barrier();
}

// Compact v_div_scale-free SwiGLU (silu(g) * u) rounded to inter_dtype (BF16 / FP16 / FP32).
static __attribute__((always_inline)) u32 eval_swiglu_rounded_f32_bits_cdna(
    u32 g_bits,
    u32 u_bits,
    u32 inter_dtype_in
) {
    u32 inter_dtype = opaque_u32_v(inter_dtype_in);
    if ((g_bits & 0x7FFFFFFFu) > 0x7F800000u || (u_bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC00000u;
    }
    f32 g = u32_to_f32(g_bits);
    f32 u = u32_to_f32(u_bits);
    f32 silu = 0.0f;
    if (g > -88.722839f) {
        if (g >= 18.0f) {
            silu = g;
        } else {
            f32 x = -g;
            f32 kf = __builtin_rint(x * 1.4426950408889634f);
            i32 k = (i32)kf;
            f32 r = __builtin_fmaf(-kf, 1.428606765330187045e-6f, __builtin_fmaf(-kf, 0.693145751953125f, x));
            f32 p = 0.00019841270113829523f;
            p = __builtin_fmaf(p, r, 0.0013888889225199819f);
            p = __builtin_fmaf(p, r, 0.008333333767950535f);
            p = __builtin_fmaf(p, r, 0.0416666679084301f);
            p = __builtin_fmaf(p, r, 0.1666666716337204f);
            p = __builtin_fmaf(p, r, 0.5f);
            p = __builtin_fmaf(p, r, 1.0f);
            p = __builtin_fmaf(p, r, 1.0f);
            f32 denom = 1.0f + __builtin_amdgcn_ldexpf(p, k);
            i32 ed = (i32)((f32_to_u32_bits(denom) >> 23u) & 0xFFu) - 127;
            f32 d_s = __builtin_amdgcn_ldexpf(denom, -ed);
            f32 g_s = __builtin_amdgcn_ldexpf(g, -ed);
            f32 r0 = __builtin_amdgcn_rcpf(d_s);
            f32 r1 = __builtin_fmaf(r0, __builtin_fmaf(-d_s, r0, 1.0f), r0);
            f32 q0 = g_s * r1;
            silu = __builtin_fmaf(__builtin_fmaf(q0, -d_s, g_s), r1, q0);
        }
    }
    u32 pb = f32_to_u32_bits(silu * u);
    u32 pmag = pb & 0x7FFFFFFFu;
    if (pmag == 0u) return 0u;
    if (pmag > 0x7F800000u) return 0x7FC00000u;
    if (inter_dtype == LSI4_GPU_DTYPE_BF16) {
        u32 rne_bf16 = (pmag == 0x7F800000u) ? pb : ((pb + 0x7FFFu + ((pb >> 16u) & 1u)) & 0xFFFF0000u);
        return ((rne_bf16 & 0x7FFFFFFFu) == 0u) ? 0u : rne_bf16;
    }
    if (inter_dtype == LSI4_GPU_DTYPE_F16) {
        u32 fb16 = f16_to_f32_bits_int(f32_bits_to_f16_rne_int(pb));
        return ((fb16 & 0x7FFFFFFFu) == 0u) ? 0u : fb16;
    }
    return pb;
}

// Single-scale, single-merge Wave64 K-step + single-rounding fused bias/SwiGLU epilogue (<16 KB .text, 0 SGPR spills).
// mflags bit 8 (256u) = is_ep_iter; bits 9..10 = s_gu.
template <bool USE_U128, bool HAS_TILE_SCALE>
static __attribute__((always_inline)) void merge_moe_fused_k_or_ep_lds_cdna(
    __attribute__((address_space(3))) CdnaMcSpecLds<true, USE_U128>& lds,
    bool is_ep_iter,
    u32 s_gu,
    u32 tid,
    u32 wave_id,
    u32 id16,
    u32 group,
    u32 r_beg,
    i64x4 dot_a,
    u32 rem4,
    u32 mflags,
    i32 sx16_exp,
    i32 base_shift,
    const u32* sc_base_u32,
    u32 scale_fmt,
    u32 subfmt_id,
    u32 native_dtype,
    u32 sc_slot
) {
    u32 mf_packed = opaque_u32_v((mflags & 0xFFu) | (is_ep_iter ? 256u : 0u) | ((s_gu & 1u) << 9u));

    constexpr u32 R_CNT = USE_U128 ? 2u : 4u;
    #pragma clang loop unroll(disable)
    for (u32 r_loc = 0u; r_loc < R_CNT; ++r_loc) {
        u32 r = r_beg + r_loc;
        u32 r16 = group * 4u + r;
        u32 col_in_64 = wave_id * 16u + r16;
        u32 mf_r = sink_u32_v(mf_packed);
        bool ep_r = (mf_r & 256u) != 0u;
        u32 gu_r = (mf_r >> 9u) & 1u;

        u32 row_sc_bits = 0x3F800000u;
        u32 bias_bits = 0u;
        bool has_rsc = false;
        u32 ps_sig32_use = 0x80000000u;
        u32 ps_ef_use = 1u;
        u32 ep_rec_off = 0u, ep_idt = 0u;
        u32* ep_inter_ptr = nullptr;

        if (ep_r) {
            u32 ep_inter_dim = opaque_u32_v(lds.wg_args[wave_id][7]);
            u32 ep_blk64_inter = opaque_u32_v(lds.wg_args[wave_id][8]);
            u32 rm_local = ep_blk64_inter * 64u + col_in_64;
            if ((mf_r & CDNA_MFLAG_TOK_VALID) == 0u || rm_local >= ep_inter_dim) {
                continue;
            }
            const u32* exp_w = pin_ptr_to_vgpr((const u32*)(((u64)lds.wg_args[wave_id][1] << 32u) | (u64)lds.wg_args[wave_id][0]));
            const u32* pw = exp_w + gu_r * LSI4_CDNA_MOE_PROJ_U32_WORDS;
            const u32* mc_plan_ep = pin_ptr_to_vgpr(load_vptr_u32_v3(pw, LSI4_CDNA_MOE_PROJ_MC_PLAN_LO));
            u32 static_flags = opaque_u32_v(mc_plan_ep[LSI4_MC_WORD_STATIC_FLAGS]);
            u32 comp_cfg0 = opaque_u32_v(mc_plan_ep[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
            bool per_row_comp = ((static_flags & w64_vgpr_const(LSI4_MC_STATIC_HAS_COMPANION)) != 0u)
                && (opaque_u32_v((comp_cfg0 >> 16u) & w64_vgpr_const(0xFFu)) == LSI4_GPU_COMP_SCALE_PER_ROW)
                && (opaque_u32_v((comp_cfg0 >> 8u) & w64_vgpr_const(0xFFu)) == 0u);
            const u32* row_sc_u32 = per_row_comp ? pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_ep, 2u)) : nullptr;
            const u32* bias_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(pw, LSI4_CDNA_MOE_PROJ_BIAS_LO));
            u32 bias_dtype = opaque_u32_v((exp_w[LSI4_CDNA_MOE_EXP_FLAGS_WORD] >> (8u + gu_r * 8u)) & w64_vgpr_const(0xFFu));
            u32 rg = opaque_u32_v(pw[LSI4_CDNA_MOE_PROJ_ROW_OFFSET]) + rm_local;
            #pragma clang loop unroll(disable)
            for (u32 aux_i = 0u; aux_i < 2u; ++aux_i) {
                const u32* ap = (aux_i == 0u) ? row_sc_u32 : bias_u32;
                u32 adt = (aux_i == 0u) ? (comp_cfg0 & w64_vgpr_const(0xFFu)) : bias_dtype;
                if (ap != nullptr && (aux_i == 0u || adt != 0u)) {
                    u32 val_b = load_any_f32_bits_cdna(ap, (aux_i == 0u) ? rg : rm_local, adt);
                    if (aux_i == 0u) row_sc_bits = val_b; else bias_bits = val_b;
                }
            }
            has_rsc = (row_sc_u32 != nullptr);
            ps_sig32_use = opaque_u32_v(pw[LSI4_CDNA_MOE_PROJ_POST_SIG]) << 8u;
            ps_ef_use = opaque_u32_v(pw[LSI4_CDNA_MOE_PROJ_POST_EF]);
            u32 ep_route_start = opaque_u32_v(lds.wg_args[wave_id][9]);
            ep_inter_ptr = (u32*)pin_ptr_to_vgpr((void*)(((u64)lds.wg_args[wave_id][3] << 32u) | (u64)lds.wg_args[wave_id][2]));
            ep_idt = lds.wg_args[wave_id][5];
            ep_rec_off = ((ep_route_start + id16) * ((ep_inter_dim + 63u) >> 6u) + ep_blk64_inter) * CDNA_ACT_TILE_U32_STRIDE;
        } else if constexpr (HAS_TILE_SCALE) {
            u32 sfmt_r = sink_u32_v(scale_fmt);
            if (sfmt_r != LSI4_GPU_TILE_SCALE_NONE && sfmt_r != LSI4_GPU_TILE_SCALE_EXP8_16) {
                has_rsc = true;
                row_sc_bits = load_tile_scale_bits_at(sc_base_u32, sfmt_r, r16, sc_slot);
            }
        }

        u32 valid_nz_u = ((mf_r & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_SX_ZERO)) == CDNA_MFLAG_TOK_VALID) ? 1u : 0u;
        bool b0_any = (mf_r & CDNA_MFLAG_B0_ANY) != 0u;
        u32 rem_r = opaque_u32_v((rem4 >> (r * 8u)) & 0xFFu);

        u64 comb_sig56 = 0ULL;
        i32 comb_exp = 0;
        u32 neg_sc = 0u, zero_sc = 0u, nf_sc_bits = 0u;
        combine_post_sig32_and_row_sc_int(
            ps_sig32_use, ps_ef_use, has_rsc, row_sc_bits,
            comb_sig56, comb_exp, neg_sc, zero_sc, nf_sc_bits);

        u32 bmag = opaque_u32_v(bias_bits & 0x7FFFFFFFu);

        if constexpr (USE_U128) {
            (void)subfmt_id; (void)native_dtype;
            u32 cur_s = 0u; i32 cur_e = 0;
            unpack_u128_se_pair(lds.acc_se[r_loc][tid], cur_s, cur_e);
            StickySuperAccI128 cur{cur_s, 0u, lds.acc_hi[r_loc][tid], lds.acc_lo[r_loc][tid], cur_e};

            StickySuperAccI128 to_scale = ep_r
                ? cur
                : ((valid_nz_u == 0u) ? sticky_superacc_i128_zero()
                                      : horner_i64_rem8_to_u128_cdna(dot_a[r], rem_r, b0_any, sx16_exp, base_shift));
            StickySuperAccI128 scaled = sticky_superacc_i128_canonicalize(
                apply_int_post_scale_sig56_u128(to_scale, comb_sig56, comb_exp, neg_sc));

            StickySuperAccI128 lhs = ep_r ? scaled : cur;
            StickySuperAccI128 rhs = sticky_superacc_i128_zero();
            if (ep_r) {
                if (bmag != 0u && bmag < 0x7F800000u) {
                    StickyAccI64 bt = unpack_ieee_f32_bits_to_sticky_i64(bias_bits);
                    rhs = sticky_superacc_i128_from_i64(bt.acc, bt.exp2);
                }
            } else {
                rhs = scaled;
            }
            StickySuperAccI128 merged = ((rhs.hi | rhs.lo) != 0ULL) ? sticky_superacc_i128_merge(lhs, rhs) : lhs;

            if (!ep_r) {
                if ((rhs.hi | rhs.lo) != 0ULL) {
                    lds.acc_hi[r_loc][tid] = merged.hi;
                    lds.acc_lo[r_loc][tid] = merged.lo;
                    lds.acc_se[r_loc][tid] = pack_u128_se(merged.sign, merged.exp2);
                }
            } else {
                u32 cur_b = 0u;
                if (((cur.hi | cur.lo) != 0ULL) && nf_sc_bits != 0u) {
                    u32 pnf = (nf_sc_bits == 0x7FC00000u) ? 0x7FC00000u : (nf_sc_bits ^ ((cur.sign & 1u) << 31u));
                    cur_b = (bmag >= 0x7F800000u)
                        ? ((pnf == 0x7FC00000u || bmag > 0x7F800000u || (pnf ^ bias_bits) == 0x80000000u) ? 0x7FC00000u : pnf)
                        : pnf;
                } else if (bmag >= 0x7F800000u) {
                    cur_b = bias_bits | ((bmag > 0x7F800000u) ? 0x00400000u : 0u);
                } else {
                    cur_b = rne_sticky_i64_to_f32_bits(sticky_superacc_i128_to_sticky_i64(merged));
                }
                u32* slot_ptr = ptr_add_u32_masked_mut(ep_inter_ptr, ep_rec_off + col_in_64);
                *slot_ptr = (gu_r == 0u) ? cur_b : eval_swiglu_rounded_f32_bits_cdna(*slot_ptr, cur_b, ep_idt);
            }
        } else {
            StickyAccI64 cur{lds.acc_sig[r_loc][tid], unpack_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u)};

            StickyAccI64 to_scale = cur;
            if (!ep_r) {
                to_scale = (valid_nz_u == 0u)
                    ? sticky_acc_i64_zero()
                    : horner_i64_rem8_to_sticky_cdna(dot_a[r], rem_r, b0_any, sx16_exp, base_shift);
                if constexpr (HAS_TILE_SCALE) {
                    u32 sfmt_r = sink_u32_v(scale_fmt);
                    if (to_scale.acc != 0LL && sfmt_r == LSI4_GPU_TILE_SCALE_EXP8_16) {
                        u32 e_top = opaque_u32_v((sc_base_u32[r16 >> 2u] >> ((r16 & 3u) << 3u)) & 0xFFu);
                        if (e_top == 0u) {
                            to_scale = sticky_acc_i64_zero();
                        } else {
                            u32 sub_r = sink_u32_v(subfmt_id);
                            u32 nd_r = sink_u32_v(native_dtype);
                            i32 exp_bias = (sub_r == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4) ? 148
                                         : ((sub_r == LSI4_GPU_TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4
                                             && nd_r == LSI4_GPU_DTYPE_F16) ? 29 : 141);
                            to_scale.exp2 += (i32)e_top - exp_bias;
                        }
                    }
                }
            }
            StickyAccI64 scaled = sticky_acc_i64_canonicalize(
                apply_int_post_scale_sig56_sticky_i64(to_scale, comb_sig56, comb_exp, neg_sc));

            StickyAccI64 lhs = ep_r ? scaled : cur;
            StickyAccI64 rhs = ep_r
                ? ((bmag != 0u && bmag < 0x7F800000u) ? unpack_ieee_f32_bits_to_sticky_i64(bias_bits) : sticky_acc_i64_zero())
                : scaled;
            StickyAccI64 merged = (rhs.acc != 0LL) ? sticky_acc_i64_merge(lhs, rhs) : lhs;

            if (!ep_r) {
                if (rhs.acc != 0LL) {
                    lds.acc_sig[r_loc][tid] = merged.acc;
                    lds.acc_exp_pk[r_loc >> 1u][tid] = write_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u, merged.exp2);
                }
            } else {
                u32 cur_b = 0u;
                if (cur.acc != 0LL && nf_sc_bits != 0u) {
                    u32 cur_sgn = (cur.acc < 0LL) ? 1u : 0u;
                    u32 pnf = (nf_sc_bits == 0x7FC00000u) ? 0x7FC00000u : (nf_sc_bits ^ (cur_sgn << 31u));
                    cur_b = (bmag >= 0x7F800000u)
                        ? ((pnf == 0x7FC00000u || bmag > 0x7F800000u || (pnf ^ bias_bits) == 0x80000000u) ? 0x7FC00000u : pnf)
                        : pnf;
                } else if (bmag >= 0x7F800000u) {
                    cur_b = bias_bits | ((bmag > 0x7F800000u) ? 0x00400000u : 0u);
                } else {
                    cur_b = rne_sticky_i64_to_f32_bits(merged);
                }
                u32* slot_ptr = ptr_add_u32_masked_mut(ep_inter_ptr, ep_rec_off + col_in_64);
                *slot_ptr = (gu_r == 0u) ? cur_b : eval_swiglu_rounded_f32_bits_cdna(*slot_ptr, cur_b, ep_idt);
            }
        }
    }
}

// Family-specialized Wave64 K-loop (<12 KB .text per kernel, 0 True16 ops, 0 LDS bank conflicts, 0 spills).
template <u32 FAM, bool ALLOW_RAW_SUB64 = true, bool FUSED_EPILOGUE = false>
static __attribute__((always_inline)) void eval_moe_tile_k_loop_cdna(
    __attribute__((address_space(3))) CdnaMcSpecLds<true, moe_fam_uses_u128_cdna<FAM>()>& lds,
    const u32* planes_u32,
    const u32* mc_plan_u32,
    const u32* act_nat_tiles_u32,
    const u32* act_h64_tiles_u32,
    const u32* d_sorted_routes_u32,
    u32 route_start,
    u32 route_count,
    bool index_by_tok,
    u32 tile_m,
    bool tile_active,
    u32 M_total,
    u32 K,
    u32 tid,
    u32 wave_id,
    u32 lane,
    u32 r_beg,
    u32 fused_gu = 0u
) {
    constexpr bool USE_U128 = moe_fam_uses_u128_cdna<FAM>();
    constexpr bool IS_RAW_ONLY = (FAM == CDNA_MOE_FAM_RAW);
    constexpr bool IS_DYADIC_ONLY = (FAM == CDNA_MOE_FAM_DYADIC || FAM == CDNA_MOE_FAM_DYADIC_FP32);
    constexpr bool RAW_SUB64 = IS_RAW_ONLY && ALLOW_RAW_SUB64;
    constexpr bool HAS_SUB64 = (RAW_SUB64 || FAM == CDNA_MOE_FAM_SUB64_COMP || FAM == CDNA_MOE_FAM_SUB64_CSP);

    planes_u32 = pin_ptr_to_vgpr(planes_u32);
    mc_plan_u32 = pin_ptr_to_vgpr(mc_plan_u32);
    act_nat_tiles_u32 = pin_ptr_to_vgpr(act_nat_tiles_u32);
    act_h64_tiles_u32 = pin_ptr_to_vgpr(act_h64_tiles_u32);
    d_sorted_routes_u32 = pin_ptr_to_vgpr(d_sorted_routes_u32);

    zero_cdna_mc_spec_lds_acc<true, USE_U128>(lds, tid);
    if constexpr (ALLOW_RAW_SUB64) {
        if (mc_plan_u32 == nullptr) {
            return;
        }
    }

    u32 num_b64_s = (K + 63u) >> 6u;
    u32 num_b64 = opaque_u32_v(num_b64_s);
    M_total = opaque_u32_v(M_total);
    K = opaque_u32_v(K);
    tile_m = opaque_u32_v(tile_m);

    bool use_coop_lds = (act_nat_tiles_u32 == nullptr || act_h64_tiles_u32 == nullptr);
    const u32* single_act_src = (act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
    if constexpr (!FUSED_EPILOGUE) {
        if (single_act_src == nullptr) {
            return;
        }
    }

    u32 static_flags = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    u32 native_dtype = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_NATIVE_DTYPE]);
    u32 comp_cfg0 = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
    bool has_companion = (static_flags & w64_vgpr_const(LSI4_MC_STATIC_HAS_COMPANION)) != 0u;
    bool per_row_comp_only = has_companion
        && (opaque_u32_v((comp_cfg0 >> 16u) & w64_vgpr_const(0xFFu)) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (opaque_u32_v((comp_cfg0 >> 8u) & w64_vgpr_const(0xFFu)) == 0u);

    if constexpr (ALLOW_RAW_SUB64) {
        bool is_raw_plan = (static_flags & w64_vgpr_const(LSI4_MC_STATIC_RAW_MODE)) != 0u;
        bool actual_sub64 = has_companion && !per_row_comp_only;
        constexpr bool V3_EXPECTS_SUB64 = (FAM == CDNA_MOE_FAM_SUB64_COMP || FAM == CDNA_MOE_FAM_SUB64_CSP);
        if (__builtin_amdgcn_ballot_w64(is_raw_plan != IS_RAW_ONLY || (!IS_RAW_ONLY && actual_sub64 != V3_EXPECTS_SUB64)) != 0ULL) {
            return;
        }
    }

    u32 sub64_u = (HAS_SUB64 && has_companion && !per_row_comp_only) ? 1u : 0u;
    u32 gptq_u = (IS_RAW_ONLY && ((static_flags & w64_vgpr_const(LSI4_MC_STATIC_GPTQ_K_MAJOR)) != 0u)) ? 4u : 0u;
    u32 u4_uns_u = (IS_RAW_ONLY && native_dtype == LSI4_GPU_DTYPE_U4_PACKED && sub64_u == 0u) ? 8u : 0u;
    u32 rflags = opaque_u32_v((sub64_u << 1u) | gptq_u | u4_uns_u);

    u32 id16 = lane & 15u;
    u32 group = lane >> 4u;
    u32 tv_u = (id16 < route_count) ? CDNA_MFLAG_TOK_VALID : 0u;
    u32 my_act_row = 0u;
    if (tv_u != 0u) {
        u32 r_pos = route_start + id16;
        my_act_row = index_by_tok ? d_sorted_routes_u32[r_pos * 2u + 0u] : r_pos;
    }

    u32 total_blk_iters = FUSED_EPILOGUE ? (num_b64_s + 1u) : num_b64_s;
    #pragma clang loop unroll(disable)
    for (u32 blk64 = 0u; blk64 < total_blk_iters; ++blk64) {
        bool is_ep_iter = FUSED_EPILOGUE && (blk64 == num_b64_s);
        if (!is_ep_iter && use_coop_lds) {
            stage_cdna_moe_act_t<USE_U128>(
                lds, single_act_src, d_sorted_routes_u32, route_start, route_count,
                index_by_tok, num_b64, blk64, wave_id, lane);
        }

        if (tile_active && tile_m * 16u < M_total) {
            if constexpr (IS_RAW_ONLY) {
                const u32* act_gmem = is_ep_iter ? nullptr : ptr_add_u32_masked(act_nat_tiles_u32, (my_act_row * num_b64 + blk64) * CDNA_ACT_TILE_U32_STRIDE);
                u32 mx_bits = (!is_ep_iter && tv_u != 0u) ? load_act_meta_word_cdna<true, false>(lds, act_gmem, use_coop_lds, id16, 34u, LSI4_CDNA_ACT_MAX_ABS_BITS_WORD) : 0u;
                if (is_ep_iter || __builtin_amdgcn_ballot_w64(mx_bits != 0u) != 0ULL) {
                    u32 act_flags = (!is_ep_iter && tv_u != 0u) ? load_act_meta_word_cdna<true, false>(lds, act_gmem, use_coop_lds, id16, 35u, LSI4_CDNA_ACT_FLAGS_WORD) : 0u;
                    u32 sk_b1_u = (!is_ep_iter && __builtin_amdgcn_ballot_w64((tv_u != 0u) && ((act_flags & 8u) == 0u)) == 0ULL) ? 1u : 0u;
                    u32 r_ld = opaque_u32_v(tile_m * 16u + id16);
                    u32 n_iu8_limbs_s = (u32)__builtin_amdgcn_readfirstlane((native_dtype == LSI4_GPU_DTYPE_F8_E4M3) ? 3u : 1u);
                    i32 base_shift = (native_dtype == LSI4_GPU_DTYPE_NVFP4) ? -1
                                   : ((native_dtype == LSI4_GPU_DTYPE_F8_E4M3) ? -9 : 0);
                    u32 g_end = is_ep_iter ? 1u : 4u;

                    #pragma clang loop unroll(disable)
                    for (u32 g = 0u; g < g_end; ++g) {
                        i64x4 dot_a = {0LL, 0LL, 0LL, 0LL};
                        u32 rem4 = 0u;
                        u32 b0_u = (!is_ep_iter && __builtin_amdgcn_ballot_w64((act_flags & (1u << (8u + g))) != 0u) != 0ULL) ? CDNA_MFLAG_B0_ANY : 0u;
                        u32 gfl = opaque_u32_v(tv_u | b0_u | (is_ep_iter ? 64u : 0u) | ((RAW_SUB64 && ((rflags & 2u) != 0u)) ? (CDNA_MFLAG_SUB64_COMP | 64u) : 0u) | (sk_b1_u << 5u));
                        u32 kg16 = blk64 * 64u + g * 16u;
                        u32 kg4 = kg16 + group * 4u;

                        if (!is_ep_iter) {
                            #pragma clang loop unroll(disable)
                            for (u32 limb = 0u; limb < n_iu8_limbs_s; ++limb) {
                                #pragma unroll
                                for (u32 r = 0u; r < 4u; ++r) {
                                    u32 prev_rem = opaque_u32_v((rem4 >> (r * 8u)) & 0xFFu);
                                    dot_a[r] = shl_i64_safe(dot_a[r], 8u) + (i64)prev_rem;
                                }
                                rem4 = 0u;
                                u32 nd_l = sink_u32_v(native_dtype);
                                u32 rf_l = sink_u32_v(rflags);
                                u32 sign_w = (nd_l == LSI4_GPU_DTYPE_U8) ? 0u : ((limb == 0u || ((rf_l & 8u) != 0u)) ? 1u : 0u);
                                u32 va0 = 0u;
                                if (r_ld < M_total && kg4 < K) {
                                    if (nd_l == LSI4_GPU_DTYPE_NVFP4) {
                                        u32 pk8 = *ptr_add_u32_masked(planes_u32, r_ld * (K >> 3u) + (blk64 * 4u + g) * 2u + (group >> 1u));
                                        u32 n16 = (pk8 >> ((group & 1u) * 16u)) & 0xFFFFu;
                                        u32 n4_b = (n16 & 0xFu)
                                                 | (((n16 >> 4u) & 0xFu) << 8u)
                                                 | (((n16 >> 8u) & 0xFu) << 16u)
                                                 | (((n16 >> 12u) & 0xFu) << 24u);
                                        va0 = (u32)unpack_nvfp4_n4_to_2e2m1_i8x4(n4_b);
                                    } else if (nd_l == LSI4_GPU_DTYPE_I8 || nd_l == LSI4_GPU_DTYPE_U8) {
                                        va0 = *ptr_add_u32_masked(planes_u32, r_ld * (K >> 2u) + (blk64 * 4u + g) * 4u + group);
                                    } else if (nd_l == LSI4_GPU_DTYPE_F8_E4M3) {
                                        u32 fw = *ptr_add_u32_masked(planes_u32, r_ld * (K >> 2u) + (blk64 * 4u + g) * 4u + group);
                                        u32 byte_idx = 2u - limb;
                                        #pragma unroll
                                        for (u32 jb = 0u; jb < 4u; ++jb) {
                                            u32 bv = (fw >> (jb * 8u)) & 0xFFu;
                                            u32 mag7 = opaque_u32_v(bv & 0x7Fu);
                                            u32 exp4 = opaque_u32_v(mag7 >> 3u);
                                            u32 nz = (exp4 != 0u) ? 1u : 0u;
                                            i32 u_int = (mag7 == 0x7Fu) ? 0 : (i32)(((mag7 & 7u) | (nz << 3u)) << (exp4 - nz));
                                            i32 z = ((bv & 0x80u) != 0u) ? -u_int : u_int;
                                            va0 |= ((((u32)z >> (byte_idx * 8u)) & 0xFFu) << (jb * 8u));
                                        }
                                    } else {
                                        u32 w_off = ((rf_l & 4u) != 0u)
                                            ? (((blk64 * 4u + g) * 2u + (group >> 1u)) * M_total + r_ld)
                                            : (r_ld * (K >> 3u) + (blk64 * 4u + g) * 2u + (group >> 1u));
                                        u32 wn16 = (*ptr_add_u32_masked(planes_u32, w_off) >> ((group & 1u) * 16u)) & 0xFFFFu;
                                        u32 xor8 = (nd_l == LSI4_GPU_DTYPE_U4_PACKED && ((rf_l & 2u) != 0u)) ? 8u : 0u;
                                        #pragma unroll
                                        for (u32 j = 0u; j < 4u; ++j) {
                                            u32 nl = ((wn16 >> (j * 4u)) & 0xFu) ^ xor8;
                                            u32 vl = ((rf_l & 8u) != 0u) ? nl : ((u32)sign_extend_i4(nl) & 0xFFu);
                                            va0 |= (vl << (j * 8u));
                                        }
                                    }
                                }
                                if (__builtin_amdgcn_ballot_w64(va0 != 0u) != 0ULL) {
                                    gfl = opaque_u32_v(gfl | 64u);
                                    bool tv_b = (gfl & CDNA_MFLAG_TOK_VALID) != 0u;
                                    bool sk1_b = (gfl & 32u) != 0u;
                                    bool b0_b = (gfl & CDNA_MFLAG_B0_ANY) != 0u;
                                    u32 vb2_0 = tv_b ? load_act_iu8_k16_w0_cdna<true, false>(lds, act_gmem, use_coop_lds, id16, g, group, 0u) : 0u;
                                    u32 vb1_0 = (tv_b && !sk1_b) ? load_act_iu8_k16_w0_cdna<true, false>(lds, act_gmem, use_coop_lds, id16, g, group, 1u) : 0u;
                                    u32 vb0_0 = (tv_b && b0_b) ? *ptr_add_u32_masked(act_gmem, LSI4_CDNA_ACT_IU8_B0_OFF + g * 4u + group) : 0u;
                                    accum_horner_limb_k16_cdna(dot_a, rem4, sign_w, va0, vb2_0, vb1_0, vb0_0, sk1_b, b0_b);
                                }
                            }
                        }

                        if ((gfl & 64u) != 0u) {
                            u32 sx16_g_bits = (!is_ep_iter && (gfl & CDNA_MFLAG_TOK_VALID) != 0u) ? act_gmem[LSI4_CDNA_ACT_GROUP_SCALE_X16_OFF + g] : 0u;
                            bool sx_zero = false;
                            i32 sx16_exp = is_ep_iter ? 0 : ieee_pow2_bits_to_exp2_int(sx16_g_bits, sx_zero);
                            if constexpr (FUSED_EPILOGUE) {
                                u32 mf = (gfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_B0_ANY))
                                       | (sx_zero ? CDNA_MFLAG_SX_ZERO : 0u);
                                merge_moe_fused_k_or_ep_lds_cdna<false, false>(
                                    lds, is_ep_iter, fused_gu, tid, wave_id, id16, group, r_beg,
                                    dot_a, rem4, mf, sx16_exp, base_shift, nullptr, 0u, 0u, native_dtype, 0u);
                            } else {
                                u32 tier_m = opaque_u32_v((act_flags >> 4u) & 3u);
                                i32 unit_q_exp = sx16_exp + ((tier_m == LSI4_GPU_PREC_W8A8_I32_I64) ? 8 : ((tier_m == LSI4_GPU_PREC_BFP24_STICKY_I128) ? -8 : 0));
                                i32 sum_q_g = (((gfl & CDNA_MFLAG_TOK_VALID) != 0u) && !sx_zero) ? (i32)act_gmem[LSI4_CDNA_ACT_SUM16_OFF + g] : 0;
                                u32 mf = (gfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_B0_ANY | CDNA_MFLAG_SUB64_COMP))
                                       | (sx_zero ? CDNA_MFLAG_SX_ZERO : 0u)
                                       | ((RAW_SUB64 && native_dtype == LSI4_GPU_DTYPE_U4_PACKED && ((rflags & 2u) != 0u)) ? CDNA_MFLAG_U4_SHIFT8 : 0u);
                                merge_step_lds_acc_cdna<true, false, false, RAW_SUB64>(
                                    lds, mc_plan_u32, tid, r_beg, dot_a, rem4, mf,
                                    sx16_exp, base_shift, nullptr, 0u, 0u, native_dtype, 0u,
                                    kg16, sum_q_g, unit_q_exp, tile_m, group, M_total, K);
                            }
                        }
                    }
                }
            } else {
                u32 s_scf = 0u, s_edt = 0u, eff_sub = 20u;
                const u32* va_base_u32 = nullptr;
                const u32* sc_base_u32 = nullptr;
                const u32* aux_base_u32 = nullptr;
                const i32x2* va_v2 = nullptr;
                const u32* act_gmem = nullptr;
                u32 act_flags = 0u, sk_b1_u = 0u, u24_u = 0u;
                i32 tier_off = 0;
                bool run_v3_tile = is_ep_iter;

                if (!is_ep_iter) {
                    const u32* tile_dir_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_u32, LSI4_MC_WORD_TILE_DIR_PTR_LO));
                    u32 tile_id = tile_m * num_b64 + blk64;
                    u32 t_idx = tile_id, bucket_idx = 0u, dir_sub = 20u;
                    if (tile_dir_u32 != nullptr) {
                        t_idx = tile_dir_u32[tile_id * 2u + 0u];
                        u32 bmeta = tile_dir_u32[tile_id * 2u + 1u];
                        bucket_idx = opaque_u32_v(bmeta & 0xFFu);
                        dir_sub = opaque_u32_v((bmeta >> 8u) & 0xFFu);
                    }
                    if (dir_sub != LSI4_GPU_TILE_SUBFMT_ZERO
                        && dir_sub != LSI4_GPU_TILE_SUBFMT_FALLBACK_BLOCK64
                        && bucket_idx < opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_BUCKET_COUNT])) {
                        u32 bbase = LSI4_MC_HEADER_WORDS + bucket_idx * LSI4_MC_BUCKET_WORDS;
                        u32 cfg4 = opaque_u32_v(mc_plan_u32[bbase + LSI4_MC_BUCKET_TILE_FORMAT_CFG]);
                        u32 cfg5 = opaque_u32_v(mc_plan_u32[bbase + LSI4_MC_BUCKET_ELEM_BASIS_CFG]);
                        u32 raw_sub = opaque_u32_v(cfg4 & w64_vgpr_const(0xFFu));
                        s_scf = opaque_u32_v((cfg4 >> 8u) & w64_vgpr_const(0xFFu));
                        u32 va_slices = opaque_u32_v((cfg4 >> 16u) & w64_vgpr_const(0xFFu));
                        u32 aux_stride = opaque_u32_v((cfg4 >> 24u) & w64_vgpr_const(0xFFu)) * 64u;
                        s_edt = opaque_u32_v(cfg5 & w64_vgpr_const(0xFFu));
                        u32 s_h64 = (cfg5 >> 8u) & 1u;
                        eff_sub = raw_sub;
                        if (raw_sub == LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8) {
                            eff_sub = (va_slices == 14u) ? LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F32_14
                                    : ((va_slices == 7u) ? LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7
                                    : LSI4_GPU_TILE_SUBFMT_DYADIC_EXPDELTA_INT8);
                        }
                        if (match_moe_v3_subfmt_cdna<FAM>(eff_sub)) {
                            u32 sc_stride = (s_scf == 1u) ? 32u
                                          : ((s_scf == 2u || s_scf == 3u) ? 64u
                                          : ((s_scf == 4u) ? 128u : ((s_scf == 5u) ? 16u : 0u)));
                            u32 p_off = mc_plan_u32[bbase + LSI4_MC_BUCKET_PLANE_OFF];
                            va_base_u32  = ptr_add_u32_masked(planes_u32, (p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_WEIGHT_SLICE_REL_OFF] + t_idx * va_slices * 256u) >> 2u);
                            sc_base_u32  = ptr_add_u32_masked(planes_u32, (p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_SCALE_REL_OFF] + t_idx * sc_stride) >> 2u);
                            aux_base_u32 = ptr_add_u32_masked(planes_u32, (p_off + mc_plan_u32[bbase + LSI4_MC_BUCKET_AUX_REL_OFF] + t_idx * aux_stride) >> 2u);
                            va_v2        = (const i32x2*)va_base_u32;

                            const u32* act_src_buf = (s_h64 != 0u && act_h64_tiles_u32 != nullptr) ? act_h64_tiles_u32 : act_nat_tiles_u32;
                            act_gmem = ptr_add_u32_masked(act_src_buf, (my_act_row * num_b64 + blk64) * CDNA_ACT_TILE_U32_STRIDE);
                            u32 mx_bits = (tv_u != 0u) ? load_act_meta_word_cdna<true, USE_U128>(lds, act_gmem, use_coop_lds, id16, 34u, LSI4_CDNA_ACT_MAX_ABS_BITS_WORD) : 0u;
                            if (__builtin_amdgcn_ballot_w64(mx_bits != 0u) != 0ULL) {
                                act_flags = (tv_u != 0u) ? load_act_meta_word_cdna<true, USE_U128>(lds, act_gmem, use_coop_lds, id16, 35u, LSI4_CDNA_ACT_FLAGS_WORD) : 0u;
                                sk_b1_u = (__builtin_amdgcn_ballot_w64((tv_u != 0u) && ((act_flags & 8u) == 0u)) == 0ULL) ? 1u : 0u;
                                u24_u   = (__builtin_amdgcn_ballot_w64((act_flags & 1u) != 0u) != 0ULL) ? 1u : 0u;
                                u32 tier_m = opaque_u32_v((act_flags >> 4u) & 3u);
                                tier_off = (tier_m == LSI4_GPU_PREC_W8A8_I32_I64) ? 8
                                         : ((tier_m == LSI4_GPU_PREC_BFP24_STICKY_I128) ? -8 : 0);
                                run_v3_tile = true;
                            }
                        }
                    }
                }

                if (run_v3_tile) {
                    if constexpr (FAM == CDNA_MOE_FAM_SUB64_COMP || FAM == CDNA_MOE_FAM_SUB64_CSP) {
                                constexpr bool IS_CSP = (FAM == CDNA_MOE_FAM_SUB64_CSP);
                                u32 n_iu8_limbs = IS_CSP ? 1u
                                    : ((eff_sub == 12u) ? 2u : ((eff_sub == 13u || eff_sub == 15u) ? 3u : ((eff_sub == 17u) ? 4u : 1u)));
                                u32 fine4_u = (IS_CSP ? (eff_sub != 1u) : (eff_sub == 10u || eff_sub == 15u)) ? 1u : 0u;
                                bool is_nvfp4_sp = (eff_sub == 1u && s_edt == LSI4_GPU_DTYPE_NVFP4);

                                #pragma clang loop unroll(disable)
                                for (u32 g = 0u; g < 4u; ++g) {
                                    i64x4 dot_a = {0LL, 0LL, 0LL, 0LL};
                                    u32 rem4 = 0u;
                                    u32 b0_u = (__builtin_amdgcn_ballot_w64((act_flags & (1u << (8u + g))) != 0u) != 0ULL) ? CDNA_MFLAG_B0_ANY : 0u;
                                    u32 gfl = opaque_u32_v(tv_u | b0_u | (sk_b1_u << 3u));
                                    i32 base_shift = IS_CSP
                                        ? (is_nvfp4_sp ? -1 : ((eff_sub == 9u) ? -4 : 0))
                                        : ((eff_sub == 8u) ? -1 : ((fine4_u != 0u) ? -4 : 0));
                                    u32 total_l_s = (u32)__builtin_amdgcn_readfirstlane(n_iu8_limbs + fine4_u);
                                    u32 lane32 = ((group >> 1u) << 4u) | id16;
                                    u32 sub_h = group & 1u;

                                    #pragma clang loop unroll(disable)
                                    for (u32 limb = 0u; limb < total_l_s; ++limb) {
                                        #pragma unroll
                                        for (u32 r = 0u; r < 4u; ++r) {
                                            u32 prev_rem = opaque_u32_v((rem4 >> (r * 8u)) & 0xFFu);
                                            dot_a[r] = shl_i64_safe(dot_a[r], 8u) + (i64)prev_rem;
                                        }
                                        rem4 = 0u;
                                        u32 va0 = 0u;
                                        u32 sign_w = (limb == 0u) ? 1u : 0u;
                                        bool is_fine = (limb >= n_iu8_limbs);
                                        u32 sub_l = sink_u32_v(eff_sub);

                                        if constexpr (IS_CSP) {
                                            if (!is_fine && sub_l != 1u) {
                                                va0 = *ptr_add_u32_masked(va_base_u32, (limb * 4u + g) * 64u + lane32 * 2u + sub_h);
                                            } else {
                                                if (is_fine && sub_l == 20u) {
                                                    u32 w8 = *ptr_add_u32_masked(va_base_u32, (4u + (g >> 1u)) * 64u + (((g & 1u) << 4u) | id16) * 2u + (group >> 1u));
                                                    u32 n16 = (w8 >> (sub_h * 16u)) & 0xFFFFu;
                                                    #pragma unroll
                                                    for (u32 j = 0u; j < 4u; ++j) {
                                                        va0 |= ((((n16 >> (j * 4u)) & 0xFu) << 4u) << (j * 8u));
                                                    }
                                                }
                                                u32 sp_sl = (sub_l == 1u) ? 0u : ((sub_l == 20u) ? 6u : 4u);
                                                u32 lane_q = ((g >> 1u) << 4u) | id16;
                                                u32 q_in_8 = ((g & 1u) << 2u) | group;
                                                u32 sp_w = *ptr_add_u32_masked(va_base_u32, sp_sl * 64u + lane_q * 2u + (q_in_8 >> 2u));
                                                u32 pb = (sp_w >> ((q_in_8 & 3u) * 8u)) & 0xFFu;
                                                u32 sl = opaque_u32_v((*ptr_add_u32_masked(aux_base_u32, lane_q) >> (q_in_8 * 4u)) & 0xFu);
                                                if (is_fine) sign_w = (sub_l == 9u) ? 1u : 0u;
                                                u32 l0 = opaque_u32_v(sl & 3u), l1 = opaque_u32_v((sl >> 2u) & 3u);
                                                if (l0 != l1) {
                                                    u32 n0 = pb & 0xFu, n1 = (pb >> 4u) & 0xFu;
                                                    u32 v0b = is_nvfp4_sp ? ((u32)decode_e2m1_twice_i32(n0) & 0xFFu)
                                                            : ((sub_l == 9u) ? (((u32)sign_extend_i4(n0) << 4u) & 0xFFu)
                                                            : ((sub_l == 20u) ? n0 : ((u32)sign_extend_i4(n0) & 0xFFu)));
                                                    u32 v1b = is_nvfp4_sp ? ((u32)decode_e2m1_twice_i32(n1) & 0xFFu)
                                                            : ((sub_l == 9u) ? (((u32)sign_extend_i4(n1) << 4u) & 0xFFu)
                                                            : ((sub_l == 20u) ? n1 : ((u32)sign_extend_i4(n1) & 0xFFu)));
                                                    va0 |= (v0b << (l0 * 8u)) | (v1b << (l1 * 8u));
                                                }
                                            }
                                        } else {
                                            (void)aux_base_u32;
                                            if (!is_fine && sub_l == 8u) {
                                                u32 pk = *ptr_add_u32_masked(va_base_u32, g * 32u + lane32);
                                                u32 n4 = (sub_h == 0u) ? (pk & 0x0F0F0F0Fu) : ((pk >> 4u) & 0x0F0F0F0Fu);
                                                va0 = (u32)unpack_nvfp4_n4_to_2e2m1_i8x4(n4);
                                            } else if (!is_fine && sub_l != 2u) {
                                                va0 = *ptr_add_u32_masked(va_base_u32, (limb * 4u + g) * 64u + lane32 * 2u + sub_h);
                                            } else {
                                                u32 sl_b = (!is_fine) ? 0u : ((sub_l == 15u) ? 12u : 4u);
                                                u32 w8 = *ptr_add_u32_masked(va_base_u32, (sl_b + (g >> 1u)) * 64u + (((g & 1u) << 4u) | id16) * 2u + (group >> 1u));
                                                u32 n16 = (w8 >> (sub_h * 16u)) & 0xFFFFu;
                                                #pragma unroll
                                                for (u32 j = 0u; j < 4u; ++j) {
                                                    u32 nl = (n16 >> (j * 4u)) & 0xFu;
                                                    u32 vl = (!is_fine) ? ((u32)sign_extend_i4(nl) & 0xFFu) : (nl << 4u);
                                                    va0 |= (vl << (j * 8u));
                                                }
                                            }
                                        }

                                        if (__builtin_amdgcn_ballot_w64(va0 != 0u) != 0ULL) {
                                            bool tv_b = (gfl & CDNA_MFLAG_TOK_VALID) != 0u;
                                            bool sk1_b = (gfl & 8u) != 0u;
                                            bool b0_b = (gfl & CDNA_MFLAG_B0_ANY) != 0u;
                                            u32 vb2_0 = tv_b ? load_act_iu8_k16_w0_cdna<true, false>(lds, act_gmem, use_coop_lds, id16, g, group, 0u) : 0u;
                                            u32 vb1_0 = (tv_b && !sk1_b) ? load_act_iu8_k16_w0_cdna<true, false>(lds, act_gmem, use_coop_lds, id16, g, group, 1u) : 0u;
                                            u32 vb0_0 = (tv_b && b0_b) ? *ptr_add_u32_masked(act_gmem, LSI4_CDNA_ACT_IU8_B0_OFF + g * 4u + group) : 0u;
                                            accum_horner_limb_k16_cdna(dot_a, rem4, sign_w, va0, vb2_0, vb1_0, vb0_0, sk1_b, b0_b);
                                        }
                                    }

                                    u32 sx16_g_bits = ((gfl & CDNA_MFLAG_TOK_VALID) != 0u) ? act_gmem[LSI4_CDNA_ACT_GROUP_SCALE_X16_OFF + g] : 0u;
                                    bool sx_zero = false;
                                    i32 sx16_exp = ieee_pow2_bits_to_exp2_int(sx16_g_bits, sx_zero);
                                    i32 unit_q_exp = sx16_exp + tier_off;
                                    i32 sum_q_g = (((gfl & CDNA_MFLAG_TOK_VALID) != 0u) && !sx_zero) ? (i32)act_gmem[LSI4_CDNA_ACT_SUM16_OFF + g] : 0;
                                    u32 mf = (gfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_B0_ANY))
                                           | (sx_zero ? CDNA_MFLAG_SX_ZERO : 0u)
                                           | CDNA_MFLAG_SUB64_COMP
                                           | ((!IS_CSP && native_dtype == LSI4_GPU_DTYPE_U4_PACKED && eff_sub == 2u && s_scf == 0u) ? CDNA_MFLAG_U4_SHIFT8 : 0u);
                                    merge_step_lds_acc_cdna<true, false, true, true>(
                                        lds, mc_plan_u32, tid, r_beg, dot_a, rem4, mf,
                                        sx16_exp, base_shift, sc_base_u32, s_scf, eff_sub, native_dtype, 0u,
                                        blk64 * 64u + g * 16u, sum_q_g, unit_q_exp, tile_m, group, M_total, K);
                                }
                            } else {
                                i32 sx16_blk_exp = 0;
                                u32 tfl = tv_u;
                                i32x4 vb2 = {0, 0, 0, 0}, vb1 = {0, 0, 0, 0}, vb0 = {0, 0, 0, 0};
                                if (!is_ep_iter) {
                                    u32 sx16_blk_bits = load_act_meta_word_cdna<true, USE_U128>(lds, act_gmem, use_coop_lds, id16, 33u, LSI4_CDNA_ACT_SCALE_X16_WORD);
                                    bool sx_z_b = false;
                                    sx16_blk_exp = ieee_pow2_bits_to_exp2_int(sx16_blk_bits, sx_z_b);
                                    tfl = opaque_u32_v(tv_u | (sx_z_b ? CDNA_MFLAG_SX_ZERO : 0u) | (u24_u << 2u) | (sk_b1_u << 3u));
                                    bool valid_nz = ((tfl & 3u) == 1u);
                                    vb2 = valid_nz ? load_act_iu8_k64_cdna<true, USE_U128>(lds, act_gmem, use_coop_lds, id16, group, 0u) : (i32x4){0, 0, 0, 0};
                                    vb1 = (valid_nz && ((tfl & 8u) == 0u)) ? load_act_iu8_k64_cdna<true, USE_U128>(lds, act_gmem, use_coop_lds, id16, group, 1u) : (i32x4){0, 0, 0, 0};
                                    vb0 = (valid_nz && ((tfl & 4u) != 0u)) ? ((const i32x4*)ptr_add_u32_masked(act_gmem, LSI4_CDNA_ACT_IU8_B0_OFF))[group] : (i32x4){0, 0, 0, 0};
                                }

                                if constexpr (IS_DYADIC_ONLY) {
                                    i64x4 dot_a = {0LL, 0LL, 0LL, 0LL};
                                    u32 rem4 = 0u;
                                    if (!is_ep_iter) {
                                        i32x4 va0 = {0, 0, 0, 0}, va1 = {0, 0, 0, 0}, va2 = {0, 0, 0, 0};
                                        if constexpr (USE_U128) {
                                            (void)aux_base_u32; (void)va0; (void)va1; (void)va2;
                                        } else {
                                            u32 e_top_21 = (eff_sub == LSI4_GPU_TILE_SUBFMT_BF16_SIGN_MANT8_SHIFT4)
                                                ? ((s_scf == LSI4_GPU_TILE_SCALE_EXP8_16)
                                                    ? opaque_u32_v((*ptr_add_u32_masked(sc_base_u32, id16 >> 2u) >> ((id16 & 3u) << 3u)) & 0xFFu)
                                                    : 1u)
                                                : 1u;
                                            u32 e_top_f16 = (eff_sub == LSI4_GPU_TILE_SUBFMT_RUNTIME_DYADIC_F16_7)
                                                ? (((*ptr_add_u32_masked(sc_base_u32, id16)) >> 23u) - 91u)
                                                : 1u;
                                            unpack_dyadic_3limb_k64_cdna(
                                                va_base_u32, aux_base_u32, eff_sub, e_top_21, e_top_f16, group, id16, va0, va1, va2);
                                        }
                                        constexpr u32 n_dy_limbs = USE_U128 ? 5u : 3u;
                                        #pragma clang loop unroll(disable)
                                        for (u32 limb = 0u; limb < n_dy_limbs; ++limb) {
                                            #pragma unroll
                                            for (u32 r = 0u; r < 4u; ++r) {
                                                u32 prev_rem = opaque_u32_v((rem4 >> (r * 8u)) & 0xFFu);
                                                dot_a[r] = shl_i64_safe(dot_a[r], 8u) + (i64)prev_rem;
                                            }
                                            rem4 = 0u;
                                            i32x4 va_l = {0, 0, 0, 0};
                                            if constexpr (USE_U128) {
                                                va_l = unpack_dyadic_fp32_single_limb_k64_cdna(va_base_u32, group, id16, limb);
                                            } else {
                                                va_l = (limb == 0u) ? va0 : ((limb == 1u) ? va1 : va2);
                                            }
                                            if (__builtin_amdgcn_ballot_w64((va_l[0] | va_l[1] | va_l[2] | va_l[3]) != 0) != 0ULL) {
                                                tfl = opaque_u32_v(tfl | 16u);
                                                accum_horner_limb_k64_cdna(dot_a, rem4, (limb == 0u) ? 1u : 0u, va_l, vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u);
                                            }
                                        }
                                    }
                                    if constexpr (FUSED_EPILOGUE) {
                                        if (is_ep_iter || (tfl & 16u) != 0u) {
                                            merge_moe_fused_k_or_ep_lds_cdna<USE_U128, true>(
                                                lds, is_ep_iter, fused_gu, tid, wave_id, id16, group, r_beg,
                                                dot_a, rem4,
                                                tfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_SX_ZERO | CDNA_MFLAG_B0_ANY),
                                                sx16_blk_exp, 0, sc_base_u32, s_scf, eff_sub, native_dtype, 0u);
                                        }
                                    } else if ((tfl & 16u) != 0u) {
                                        merge_step_lds_acc_cdna<true, USE_U128, true, false>(
                                            lds, mc_plan_u32, tid, r_beg, dot_a, rem4,
                                            tfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_SX_ZERO | CDNA_MFLAG_B0_ANY),
                                            sx16_blk_exp, 0, sc_base_u32, s_scf, eff_sub, native_dtype, 0u,
                                            0u, 0, 0, tile_m, group, M_total, K);
                                    }
                                } else if constexpr (FAM == CDNA_MOE_FAM_DIRECT || FAM == CDNA_MOE_FAM_DIRECT_FP32) {
                                    u32 n_iu8_limbs = USE_U128
                                        ? ((eff_sub == 17u) ? 4u : 3u)
                                        : ((eff_sub == 10u || eff_sub == 20u) ? 1u : ((eff_sub == 12u) ? 2u : 0u));
                                    u32 sp20_u = (!USE_U128 && eff_sub == 20u) ? 1u : 0u;
                                    u32 total_steps = is_ep_iter ? 1u
                                        : (((sp20_u != 0u) ? 3u : 2u) + ((s_scf == LSI4_GPU_TILE_SCALE_F32_AFFINE_16) ? 1u : 0u));

                                    #pragma clang loop unroll(disable)
                                    for (u32 step = 0u; step < total_steps; ++step) {
                                        u32 sub_s = sink_u32_v(eff_sub);
                                        if (!is_ep_iter) {
                                            if (step == 0u && n_iu8_limbs == 0u) continue;
                                            if (step == 1u && (USE_U128 ? (sub_s != 15u) : (sub_s == 12u))) continue;
                                        }

                                        i64x4 dot_a = {0LL, 0LL, 0LL, 0LL};
                                        u32 rem4 = 0u;
                                        u32 st_fl = 0u;
                                        i32 sx16_exp = sx16_blk_exp, base_shift = 0;
                                        u32 sc_slot = 0u;

                                        if (!is_ep_iter) {
                                            if (step <= 1u) {
                                                st_fl = tfl & CDNA_MFLAG_B0_ANY;
                                                base_shift = (step == 0u)
                                                    ? (USE_U128 ? ((sub_s == 15u) ? 4 : 0)
                                                                : ((sub_s == 20u) ? 8 : ((sub_s == 10u) ? 4 : 0)))
                                                    : ((sub_s == 20u) ? 4 : 0);
                                                u32 step_limbs = (step == 0u) ? n_iu8_limbs : 1u;
                                                #pragma clang loop unroll(disable)
                                                for (u32 limb = 0u; limb < step_limbs; ++limb) {
                                                    #pragma unroll
                                                    for (u32 r = 0u; r < 4u; ++r) {
                                                        u32 prev_rem = opaque_u32_v((rem4 >> (r * 8u)) & 0xFFu);
                                                        dot_a[r] = shl_i64_safe(dot_a[r], 8u) + (i64)prev_rem;
                                                    }
                                                    rem4 = 0u;
                                                    i32x4 va = {0, 0, 0, 0};
                                                    if (step == 0u) {
                                                        i32x2 lo8 = *ptr_add_u32_masked(va_v2, (limb * 4u + group) * 32u + id16);
                                                        i32x2 hi8 = *ptr_add_u32_masked(va_v2, (limb * 4u + group) * 32u + 16u + id16);
                                                        va = {lo8[0], lo8[1], hi8[0], hi8[1]};
                                                    } else {
                                                        u32 sl_base = USE_U128 ? 12u : ((sub_s == 14u) ? 0u : 4u);
                                                        bool sgn4 = (!USE_U128 && sub_s == 14u);
                                                        i32x2 pk = *ptr_add_u32_masked(va_v2, sl_base * 32u + lane);
                                                        u32 w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                                                        unpack_nib8_to_u8x4_pair((u32)pk[0], sgn4, w0, w1);
                                                        unpack_nib8_to_u8x4_pair((u32)pk[1], sgn4, w2, w3);
                                                        va = {(i32)w0, (i32)w1, (i32)w2, (i32)w3};
                                                    }
                                                    if (__builtin_amdgcn_ballot_w64((va[0] | va[1] | va[2] | va[3]) != 0) != 0ULL) {
                                                        st_fl = opaque_u32_v(st_fl | 1u);
                                                        accum_horner_limb_k64_cdna(dot_a, rem4, (limb == 0u) ? 1u : 0u, va, vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u);
                                                    }
                                                }
                                            } else if (step == 2u && sub_s == 20u) {
                                                if constexpr (!USE_U128) {
                                                    u32 lane32 = ((group >> 1u) << 4u) | id16;
                                                    u32 sub_h = group & 1u;
                                                    u32 pk_lo4 = *ptr_add_u32_masked((const u32*)(va_v2 + 6u * 32u), lane32 * 2u + sub_h);
                                                    if (__builtin_amdgcn_ballot_w64(pk_lo4 != 0u) != 0ULL) {
                                                        u32 u0 = 0u, u1 = 0u;
                                                        unpack_nib8_to_u8x4_pair(pk_lo4, false, u0, u1);
                                                        i32 vidx16 = (i32)((*ptr_add_u32_masked(aux_base_u32, lane32) >> (sub_h * 16u)) & 0xFFFFu);
                                                        accum_smfmac_k64_i64_cdna(
                                                            dot_a, 1u, (i32x2){(i32)u0, (i32)u1}, vidx16,
                                                            vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u, 0u);
                                                        sx16_exp = ((tfl & 4u) != 0u) ? (sx16_blk_exp - 8) : sx16_blk_exp;
                                                        st_fl = 1u;
                                                    }
                                                }
                                            } else {
                                                sc_slot = 2u;
                                                sx16_exp = sx16_blk_exp + tier_off;
                                                i64 sum64_q = ((tfl & 3u) == 1u)
                                                    ? ((i64)(i32)act_gmem[LSI4_CDNA_ACT_SUM16_OFF + 0u]
                                                     + (i64)(i32)act_gmem[LSI4_CDNA_ACT_SUM16_OFF + 1u]
                                                     + (i64)(i32)act_gmem[LSI4_CDNA_ACT_SUM16_OFF + 2u]
                                                     + (i64)(i32)act_gmem[LSI4_CDNA_ACT_SUM16_OFF + 3u])
                                                    : 0LL;
                                                #pragma unroll
                                                for (u32 r = 0u; r < 4u; ++r) dot_a[r] = sum64_q;
                                                st_fl = 1u;
                                            }
                                        }

                                        if constexpr (FUSED_EPILOGUE) {
                                            if (is_ep_iter || (st_fl & 1u) != 0u) {
                                                merge_moe_fused_k_or_ep_lds_cdna<USE_U128, true>(
                                                    lds, is_ep_iter, fused_gu, tid, wave_id, id16, group, r_beg,
                                                    dot_a, rem4,
                                                    (tfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_SX_ZERO)) | (st_fl & CDNA_MFLAG_B0_ANY),
                                                    sx16_exp, base_shift, sc_base_u32, s_scf, sub_s, native_dtype, sc_slot);
                                            }
                                        } else if ((st_fl & 1u) != 0u) {
                                            merge_step_lds_acc_cdna<true, USE_U128, true, false>(
                                                lds, mc_plan_u32, tid, r_beg, dot_a, rem4,
                                                (tfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_SX_ZERO)) | (st_fl & CDNA_MFLAG_B0_ANY),
                                                sx16_exp, base_shift, sc_base_u32, s_scf, sub_s, native_dtype, sc_slot,
                                                0u, 0, 0, tile_m, group, M_total, K);
                                        }
                                    }
                                } else if constexpr (FAM == CDNA_MOE_FAM_SPI8) {
                                    u32 spi8_steps = is_ep_iter ? 1u : 2u;
                                    #pragma clang loop unroll(disable)
                                    for (u32 step = 0u; step < spi8_steps; ++step) {
                                        u32 sub_s = sink_u32_v(eff_sub);
                                        if (!is_ep_iter) {
                                            if (step == 0u && sub_s == 5u) continue;
                                            if (step == 1u && (sub_s == 7u || sub_s == 8u)) continue;
                                        }

                                        i64x4 dot_a = {0LL, 0LL, 0LL, 0LL};
                                        u32 rem4 = 0u;
                                        u32 st_fl = 0u;
                                        i32 sx16_exp = sx16_blk_exp, base_shift = 0;

                                        if (!is_ep_iter) {
                                            if (step == 0u) {
                                                st_fl = tfl & CDNA_MFLAG_B0_ANY;
                                                base_shift = (sub_s == 8u) ? -1 : ((sub_s == 9u) ? 4 : ((sub_s == 11u) ? 8 : 0));
                                                i32x4 va = {0, 0, 0, 0};
                                                if (sub_s == 8u) {
                                                    u32 pk0 = *ptr_add_u32_masked(va_base_u32, group * 32u + id16);
                                                    u32 pk1 = *ptr_add_u32_masked(va_base_u32, group * 32u + 16u + id16);
                                                    va = {
                                                        unpack_nvfp4_n4_to_2e2m1_i8x4(pk0 & 0x0F0F0F0Fu),
                                                        unpack_nvfp4_n4_to_2e2m1_i8x4((pk0 >> 4u) & 0x0F0F0F0Fu),
                                                        unpack_nvfp4_n4_to_2e2m1_i8x4(pk1 & 0x0F0F0F0Fu),
                                                        unpack_nvfp4_n4_to_2e2m1_i8x4((pk1 >> 4u) & 0x0F0F0F0Fu)
                                                    };
                                                } else {
                                                    i32x2 lo8 = *ptr_add_u32_masked(va_v2, group * 32u + id16);
                                                    i32x2 hi8 = *ptr_add_u32_masked(va_v2, group * 32u + 16u + id16);
                                                    va = {lo8[0], lo8[1], hi8[0], hi8[1]};
                                                }
                                                if (__builtin_amdgcn_ballot_w64((va[0] | va[1] | va[2] | va[3]) != 0) != 0ULL) {
                                                    st_fl = opaque_u32_v(st_fl | 1u);
                                                    accum_horner_limb_k64_cdna(dot_a, rem4, 1u, va, vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u);
                                                }
                                            } else {
                                                sx16_exp = ((tfl & 4u) != 0u) ? (sx16_blk_exp - 8) : sx16_blk_exp;
                                                i32x2 va_sp = {0, 0};
                                                i32 vidx16 = 0;
                                                bool run_sp = false;
                                                if (sub_s == 9u) {
                                                    u32 lane32 = ((group >> 1u) << 4u) | id16;
                                                    u32 sub_h = group & 1u;
                                                    u32 pk8 = *ptr_add_u32_masked((const u32*)(va_v2 + 4u * 32u), lane32 * 2u + sub_h);
                                                    if (__builtin_amdgcn_ballot_w64(pk8 != 0u) != 0ULL) {
                                                        u32 s0 = 0u, s1 = 0u;
                                                        unpack_nib8_to_u8x4_pair(pk8, true, s0, s1);
                                                        va_sp = {(i32)s0, (i32)s1};
                                                        vidx16 = (i32)((*ptr_add_u32_masked(aux_base_u32, lane32) >> (sub_h * 16u)) & 0xFFFFu);
                                                        run_sp = true;
                                                    }
                                                } else {
                                                    u32 sl_sp = (sub_s == 11u) ? 4u : 0u;
                                                    va_sp = *ptr_add_u32_masked(va_v2, sl_sp * 32u + lane);
                                                    vidx16 = (i32)((*ptr_add_u32_masked(aux_base_u32, lane >> 1u) >> ((lane & 1u) * 16u)) & 0xFFFFu);
                                                    run_sp = true;
                                                }
                                                if (run_sp) {
                                                    accum_smfmac_k64_i64_cdna(
                                                        dot_a, 1u, va_sp, vidx16,
                                                        vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u, 0u);
                                                    st_fl = 1u;
                                                }
                                            }
                                        }

                                        if constexpr (FUSED_EPILOGUE) {
                                            if (is_ep_iter || (st_fl & 1u) != 0u) {
                                                merge_moe_fused_k_or_ep_lds_cdna<false, true>(
                                                    lds, is_ep_iter, fused_gu, tid, wave_id, id16, group, r_beg,
                                                    dot_a, rem4,
                                                    (tfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_SX_ZERO)) | (st_fl & CDNA_MFLAG_B0_ANY),
                                                    sx16_exp, base_shift, sc_base_u32, s_scf, sub_s, native_dtype, 0u);
                                            }
                                        } else if ((st_fl & 1u) != 0u) {
                                            merge_step_lds_acc_cdna<true, false, true, false>(
                                                lds, mc_plan_u32, tid, r_beg, dot_a, rem4,
                                                (tfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_SX_ZERO)) | (st_fl & CDNA_MFLAG_B0_ANY),
                                                sx16_exp, base_shift, sc_base_u32, s_scf, sub_s, native_dtype, 0u,
                                                0u, 0, 0, tile_m, group, M_total, K);
                                        }
                                    }
                                } else {
                                    // FAM == CDNA_MOE_FAM_SPARSE (subformats 1, 2, 3, 4, 6)
                                    u32 n_steps = (!is_ep_iter && eff_sub == 4u) ? 2u : 1u;
                                    u32 lane32 = ((group >> 1u) << 4u) | id16;
                                    u32 sub_h = group & 1u;

                                    #pragma clang loop unroll(disable)
                                    for (u32 st = 0u; st < n_steps; ++st) {
                                        u32 sub_s = sink_u32_v(eff_sub);
                                        u32 edt_s = sink_u32_v(s_edt);
                                        u32 nd_s  = sink_u32_v(native_dtype);
                                        u32 scf_s = sink_u32_v(s_scf);
                                        i64x4 dot_a = {0LL, 0LL, 0LL, 0LL};
                                        u32 rem4 = 0u;
                                        u32 st_fl = 0u;
                                        i32 sx16_exp = sx16_blk_exp;

                                        if (!is_ep_iter) {
                                            if (sub_s == 1u || (sub_s == 4u && st == 1u)) {
                                                bool is_nv = (st == 0u && sub_s == 1u && edt_s == LSI4_GPU_DTYPE_NVFP4);
                                                sx16_exp = (((tfl & 4u) != 0u) ? (sx16_blk_exp - 8) : sx16_blk_exp) - (is_nv ? 1 : 0);
                                                u32 sl_sp = (st == 1u) ? 2u : 0u;
                                                u32 pk8 = *ptr_add_u32_masked((const u32*)(va_v2 + sl_sp * 32u), lane32 * 2u + sub_h);
                                                if (__builtin_amdgcn_ballot_w64(pk8 != 0u) != 0ULL) {
                                                    u32 u0 = 0u, u1 = 0u;
                                                    unpack_nib8_to_u8x4_pair(pk8, !is_nv, u0, u1);
                                                    i32x2 va_sp = is_nv
                                                        ? (i32x2){unpack_nvfp4_n4_to_2e2m1_i8x4(u0), unpack_nvfp4_n4_to_2e2m1_i8x4(u1)}
                                                        : (i32x2){(i32)u0, (i32)u1};
                                                    i32 vidx16 = (i32)((*ptr_add_u32_masked(aux_base_u32, lane32) >> (sub_h * 16u)) & 0xFFFFu);
                                                    accum_smfmac_k64_i64_cdna(
                                                        dot_a, 1u, va_sp, vidx16,
                                                        vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u, 0u);
                                                    st_fl = 1u;
                                                }
                                            } else {
                                                st_fl = tfl & CDNA_MFLAG_B0_ANY;
                                                i32x4 va = {0, 0, 0, 0};
                                                if (st == 0u && sub_s == 2u) {
                                                    i32x2 pk = *ptr_add_u32_masked(va_v2, lane);
                                                    bool u4_xor8 = (nd_s == LSI4_GPU_DTYPE_U4_PACKED && scf_s == 0u);
                                                    u32 p0 = u4_xor8 ? ((u32)pk[0] ^ 0x88888888u) : (u32)pk[0];
                                                    u32 p1 = u4_xor8 ? ((u32)pk[1] ^ 0x88888888u) : (u32)pk[1];
                                                    u32 w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                                                    unpack_nib8_to_u8x4_pair(p0, !u4_xor8, w0, w1);
                                                    unpack_nib8_to_u8x4_pair(p1, !u4_xor8, w2, w3);
                                                    va = {(i32)w0, (i32)w1, (i32)w2, (i32)w3};
                                                } else {
                                                    u32 pk_ev = *ptr_add_u32_masked((const u32*)va_v2, lane32 * 2u + sub_h);
                                                    u32 pk_od = *ptr_add_u32_masked((const u32*)(va_v2 + 32u), lane32 * 2u + sub_h);
                                                    bool is_s6 = (sub_s == 6u);
                                                    u32 e0 = 0u, e1 = 0u, o0 = 0u, o1 = 0u;
                                                    unpack_nib8_to_u8x4_pair(pk_ev, !is_s6, e0, e1);
                                                    unpack_nib8_to_u8x4_pair(pk_od, !is_s6, o0, o1);
                                                    u32 w0 = __builtin_amdgcn_perm(o0, e0, 0x05040100u);
                                                    u32 w1 = __builtin_amdgcn_perm(o0, e0, 0x07060302u);
                                                    u32 w2 = __builtin_amdgcn_perm(o1, e1, 0x05040100u);
                                                    u32 w3 = __builtin_amdgcn_perm(o1, e1, 0x07060302u);
                                                    if (is_s6) {
                                                        u32 fe_pk = *ptr_add_u32_masked((const u32*)(va_v2 + 64u), lane32 * 2u + sub_h);
                                                        u32 fo_pk = *ptr_add_u32_masked((const u32*)(va_v2 + 96u), lane32 * 2u + sub_h);
                                                        u32 fe0 = 0u, fe1 = 0u, fo0 = 0u, fo1 = 0u;
                                                        unpack_nib8_to_u8x4_pair(fe_pk, false, fe0, fe1);
                                                        unpack_nib8_to_u8x4_pair(fo_pk, false, fo0, fo1);
                                                        w0 = (w0 << 4u) | __builtin_amdgcn_perm(fo0, fe0, 0x05040100u);
                                                        w1 = (w1 << 4u) | __builtin_amdgcn_perm(fo0, fe0, 0x07060302u);
                                                        w2 = (w2 << 4u) | __builtin_amdgcn_perm(fo1, fe1, 0x05040100u);
                                                        w3 = (w3 << 4u) | __builtin_amdgcn_perm(fo1, fe1, 0x07060302u);
                                                    }
                                                    va = {(i32)w0, (i32)w1, (i32)w2, (i32)w3};
                                                }
                                                if (__builtin_amdgcn_ballot_w64((va[0] | va[1] | va[2] | va[3]) != 0) != 0ULL) {
                                                    st_fl = opaque_u32_v(st_fl | 1u);
                                                    accum_horner_limb_k64_cdna(dot_a, rem4, 1u, va, vb2, vb1, vb0, (tfl & 8u) != 0u, (tfl & 4u) != 0u);
                                                }
                                            }
                                        }

                                        if constexpr (FUSED_EPILOGUE) {
                                            if (is_ep_iter || (st_fl & 1u) != 0u) {
                                                merge_moe_fused_k_or_ep_lds_cdna<false, true>(
                                                    lds, is_ep_iter, fused_gu, tid, wave_id, id16, group, r_beg,
                                                    dot_a, rem4,
                                                    (tfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_SX_ZERO)) | (st_fl & CDNA_MFLAG_B0_ANY),
                                                    sx16_exp, 0, sc_base_u32, scf_s, sub_s, nd_s, st);
                                            }
                                        } else if ((st_fl & 1u) != 0u) {
                                            merge_step_lds_acc_cdna<true, false, true, false>(
                                                lds, mc_plan_u32, tid, r_beg, dot_a, rem4,
                                                (tfl & (CDNA_MFLAG_TOK_VALID | CDNA_MFLAG_SX_ZERO)) | (st_fl & CDNA_MFLAG_B0_ANY),
                                                sx16_exp, 0, sc_base_u32, scf_s, sub_s, nd_s, st,
                                                0u, 0, 0, tile_m, group, M_total, K);
                                        }
                                    }
                                }
                        }
                    }
                }
            }
        if (!is_ep_iter && use_coop_lds) {
            _strict_barrier();
        }
    }
}

// Single-rounding conversion of StickyAccI64 + Lsi4MoeProjDesc -> FP32 bits
// (merges bias directly inside StickyAccI64 before the single RNE step; 0 float ops).
static __attribute__((always_inline)) u32 finish_moe_gate_up_row_i64_f32_bits_cdna(
    StickyAccI64 v,
    const u32* exp_w,
    u32 s_pidx,
    u32 rg,
    u32 rm_local
) {
    exp_w = pin_ptr_to_vgpr(exp_w);
    const u32* pw = exp_w + s_pidx * LSI4_CDNA_MOE_PROJ_U32_WORDS;
    const u32* mc_plan_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(pw, LSI4_CDNA_MOE_PROJ_MC_PLAN_LO));
    u32 static_flags = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    u32 comp_cfg0 = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
    bool per_row_comp = ((static_flags & w64_vgpr_const(LSI4_MC_STATIC_HAS_COMPANION)) != 0u)
        && (opaque_u32_v((comp_cfg0 >> 16u) & w64_vgpr_const(0xFFu)) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (opaque_u32_v((comp_cfg0 >> 8u) & w64_vgpr_const(0xFFu)) == 0u);
    const u32* row_sc_u32 = per_row_comp ? pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_u32, 2u)) : nullptr;
    const u32* bias_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(pw, LSI4_CDNA_MOE_PROJ_BIAS_LO));
    u32 bias_dtype = opaque_u32_v((exp_w[LSI4_CDNA_MOE_EXP_FLAGS_WORD] >> (8u + s_pidx * 8u)) & w64_vgpr_const(0xFFu));

    u32 row_sc_bits = 0x3F800000u;
    u32 bias_bits = 0u;
    #pragma clang loop unroll(disable)
    for (u32 aux_i = 0u; aux_i < 2u; ++aux_i) {
        const u32* ap = (aux_i == 0u) ? row_sc_u32 : bias_u32;
        u32 adt = (aux_i == 0u) ? (comp_cfg0 & w64_vgpr_const(0xFFu)) : bias_dtype;
        if (ap != nullptr && (aux_i == 0u || adt != 0u)) {
            u32 val_b = load_any_f32_bits_cdna(ap, (aux_i == 0u) ? rg : rm_local, adt);
            if (aux_i == 0u) row_sc_bits = val_b; else bias_bits = val_b;
        }
    }

    u32 ps_sig32 = opaque_u32_v(pw[LSI4_CDNA_MOE_PROJ_POST_SIG]) << 8u;
    u32 ps_ef_raw = opaque_u32_v(pw[LSI4_CDNA_MOE_PROJ_POST_EF]);
    u64 comb_sig56 = 0ULL;
    i32 comb_exp = 0;
    u32 neg_sc = 0u, zero_sc = 0u, nf_sc_bits = 0u;
    combine_post_sig32_and_row_sc_int(
        ps_sig32, ps_ef_raw, row_sc_u32 != nullptr, row_sc_bits,
        comb_sig56, comb_exp, neg_sc, zero_sc, nf_sc_bits);

    bool v_nz = (v.acc != 0LL);
    u32 bmag = bias_bits & 0x7FFFFFFFu;
    if (v_nz && nf_sc_bits != 0u) {
        u32 pnf = (nf_sc_bits == 0x7FC00000u) ? 0x7FC00000u : (nf_sc_bits ^ ((v.acc < 0LL) ? 0x80000000u : 0u));
        return (bmag >= 0x7F800000u) ? ieee_nonfin_add_bits_int(pnf, bias_bits) : pnf;
    }
    if (bmag >= 0x7F800000u) {
        return bias_bits | ((bmag > 0x7F800000u) ? 0x00400000u : 0u);
    }

    StickyAccI64 scaled = sticky_acc_i64_canonicalize(
        apply_int_post_scale_sig56_sticky_i64(v, comb_sig56, comb_exp, neg_sc));
    if (bmag != 0u) {
        scaled = sticky_acc_i64_merge(scaled, unpack_ieee_f32_bits_to_sticky_i64(bias_bits));
    }
    return rne_sticky_i64_to_f32_bits(scaled);
}

// Single-rounding conversion of StickySuperAccI128 + Lsi4MoeProjDesc -> FP32 bits
// (merges bias directly inside StickySuperAccI128 before the single RNE step; 0 float ops).
static __attribute__((always_inline)) u32 finish_moe_gate_up_row_u128_f32_bits_cdna(
    StickySuperAccI128 v128,
    const u32* exp_w,
    u32 s_pidx,
    u32 rg,
    u32 rm_local
) {
    exp_w = pin_ptr_to_vgpr(exp_w);
    const u32* pw = exp_w + s_pidx * LSI4_CDNA_MOE_PROJ_U32_WORDS;
    const u32* mc_plan_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(pw, LSI4_CDNA_MOE_PROJ_MC_PLAN_LO));
    u32 static_flags = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS]);
    u32 comp_cfg0 = opaque_u32_v(mc_plan_u32[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
    bool per_row_comp = ((static_flags & w64_vgpr_const(LSI4_MC_STATIC_HAS_COMPANION)) != 0u)
        && (opaque_u32_v((comp_cfg0 >> 16u) & w64_vgpr_const(0xFFu)) == LSI4_GPU_COMP_SCALE_PER_ROW)
        && (opaque_u32_v((comp_cfg0 >> 8u) & w64_vgpr_const(0xFFu)) == 0u);
    const u32* row_sc_u32 = per_row_comp ? pin_ptr_to_vgpr(load_vptr_u32_v3(mc_plan_u32, 2u)) : nullptr;
    const u32* bias_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(pw, LSI4_CDNA_MOE_PROJ_BIAS_LO));
    u32 bias_dtype = opaque_u32_v((exp_w[LSI4_CDNA_MOE_EXP_FLAGS_WORD] >> (8u + s_pidx * 8u)) & w64_vgpr_const(0xFFu));

    u32 row_sc_bits = 0x3F800000u;
    u32 bias_bits = 0u;
    #pragma clang loop unroll(disable)
    for (u32 aux_i = 0u; aux_i < 2u; ++aux_i) {
        const u32* ap = (aux_i == 0u) ? row_sc_u32 : bias_u32;
        u32 adt = (aux_i == 0u) ? (comp_cfg0 & w64_vgpr_const(0xFFu)) : bias_dtype;
        if (ap != nullptr && (aux_i == 0u || adt != 0u)) {
            u32 val_b = load_any_f32_bits_cdna(ap, (aux_i == 0u) ? rg : rm_local, adt);
            if (aux_i == 0u) row_sc_bits = val_b; else bias_bits = val_b;
        }
    }

    u32 ps_sig32 = opaque_u32_v(pw[LSI4_CDNA_MOE_PROJ_POST_SIG]) << 8u;
    u32 ps_ef_raw = opaque_u32_v(pw[LSI4_CDNA_MOE_PROJ_POST_EF]);
    u64 comb_sig56 = 0ULL;
    i32 comb_exp = 0;
    u32 neg_sc = 0u, zero_sc = 0u, nf_sc_bits = 0u;
    combine_post_sig32_and_row_sc_int(
        ps_sig32, ps_ef_raw, row_sc_u32 != nullptr, row_sc_bits,
        comb_sig56, comb_exp, neg_sc, zero_sc, nf_sc_bits);

    bool v_nz = ((v128.hi | v128.lo) != 0ULL);
    u32 bmag = bias_bits & 0x7FFFFFFFu;
    if (v_nz && nf_sc_bits != 0u) {
        u32 pnf = (nf_sc_bits == 0x7FC00000u) ? 0x7FC00000u : (nf_sc_bits ^ ((v128.sign & 1u) << 31u));
        return (bmag >= 0x7F800000u) ? ieee_nonfin_add_bits_int(pnf, bias_bits) : pnf;
    }
    if (bmag >= 0x7F800000u) {
        return bias_bits | ((bmag > 0x7F800000u) ? 0x00400000u : 0u);
    }

    StickySuperAccI128 scaled = sticky_superacc_i128_canonicalize(
        apply_int_post_scale_sig56_u128(v128, comb_sig56, comb_exp, neg_sc));
    if (bmag != 0u) {
        StickyAccI64 bt = unpack_ieee_f32_bits_to_sticky_i64(bias_bits);
        scaled = sticky_superacc_i128_merge(scaled, sticky_superacc_i128_from_i64(bt.acc, bt.exp2));
    }
    return rne_sticky_i64_to_f32_bits(sticky_superacc_i128_to_sticky_i64(scaled));
}

// Compact exact Wave64 BFP16/BFP24 slicer from 1 ActDyadicElem per lane into CdnaActTile[0..63].
static __attribute__((always_inline)) void pack_moe_swiglu_inter_iu8_tile_cdna(
    u32* rec,
    ActDyadicElem el,
    u32 lane,
    u32 prec_tier_in,
    i32 e_quantum_min,
    __attribute__((address_space(3))) i32* s_q24
) {
    u32 prec_tier = opaque_u32_v(prec_tier_in);
    bool is_bfp24 = (prec_tier == LSI4_GPU_PREC_BFP24_STICKY_I128);
    u32 m_bits = is_bfp24 ? 22u : 14u;
    i32 max_mag = is_bfp24 ? 8388607 : 32767;
    u32 align_sh = is_bfp24 ? 0u : 8u;
    i32 sx16_off = is_bfp24 ? 8 : 0;
    u32 ovf_thresh = is_bfp24 ? 0xFFFFFFu : 0xFFFF00u;

    u32 sig = el.sig24;
    i32 et = el.exp_top;
    u32 nf_loc = el.nonfin;
    u32 mx64 = (sig != 0u) ? (u32)(et + 16384 + ((sig >= ovf_thresh) ? 1 : 0)) : 0u;

    u32 any_nonfin = (__builtin_amdgcn_ballot_w64(nf_loc != 0u) != 0ULL) ? 1u : 0u;
    #pragma clang loop unroll(disable)
    for (u32 o = 32u; o >= 1u; o >>= 1u) {
        u32 pm = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ o) << 2u), (i32)mx64);
        if (pm > mx64) mx64 = pm;
    }

    if (mx64 == 0u && any_nonfin == 0u) {
        rec[lane] = 0u;
        return;
    }
    if (mx64 == 0u) mx64 = 16384u;

    i32 exp_x = ((i32)mx64 - 16384) - (i32)m_bits;
    if (exp_x < e_quantum_min) exp_x = e_quantum_min;
    u32 sx16_b = pow2_exp_to_ieee_f32_bits_int(exp_x + sx16_off);
    u32 sx24_b = pow2_exp_to_ieee_f32_bits_int(exp_x + sx16_off - 8);

    u32 s = el.sign;
    i32 rsh = 23 + exp_x - et;
    i32 q_lane = 0;
    if (sig != 0u && rsh < 26) {
        u32 ur = opaque_u32_v((u32)rsh);
        u32 qm = sig >> ur;
        u32 hw = 1u << (ur - 1u);
        u32 rem = sig & ((hw << 1u) - 1u);
        if (rem > hw || (rem == hw && (qm & 1u) != 0u)) ++qm;
        if ((i32)qm > max_mag) qm = (u32)max_mag;
        q_lane = (s != 0u) ? -(i32)qm : (i32)qm;
    }
    s_q24[lane] = shl_i32_safe(q_lane, align_sh);
    _wave64_lds_fence();

    u32 b1_w = 0u, b0_w = 0u;
    if (lane < 16u) {
        u32 base = lane * 4u;
        u32 u0 = (u32)s_q24[base + 0u], u1 = (u32)s_q24[base + 1u];
        u32 u2 = (u32)s_q24[base + 2u], u3 = (u32)s_q24[base + 3u];
        #pragma clang loop unroll(disable)
        for (u32 lb = 0u; lb < 3u; ++lb) {
            u32 sh = (2u - lb) * 8u;
            u32 pw = (!is_bfp24 && lb == 2u) ? 0u
                : (((u0 >> sh) & 0xFFu) | (((u1 >> sh) & 0xFFu) << 8u)
                 | (((u2 >> sh) & 0xFFu) << 16u) | (((u3 >> sh) & 0xFFu) << 24u));
            rec[lb * 16u + lane] = pw;
            if (lb == 1u) b1_w = pw;
            if (lb == 2u) b0_w = pw;
        }
    }

    u32 b1_m = (u32)(__builtin_amdgcn_ballot_w64(lane < 16u && b1_w != 0u) & 0xFFFFULL);
    u32 b0_m = is_bfp24 ? (u32)(__builtin_amdgcn_ballot_w64(lane < 16u && b0_w != 0u) & 0xFFFFULL) : 0u;
    u32 is_s8 = ((b1_m | b0_m) == 0u) ? 1u : 0u;
    u32 b0_gf = (((b0_m & 0x000Fu) != 0u) ? (1u << 8u) : 0u)
              | (((b0_m & 0x00F0u) != 0u) ? (1u << 9u) : 0u)
              | (((b0_m & 0x0F00u) != 0u) ? (1u << 10u) : 0u)
              | (((b0_m & 0xF000u) != 0u) ? (1u << 11u) : 0u);

    i32 s16 = q_lane;
    #pragma unroll
    for (u32 o = 8u; o >= 1u; o >>= 1u) {
        s16 += __builtin_amdgcn_ds_bpermute((i32)((lane ^ o) << 2u), s16);
    }

    u32 flags_lo = ((b0_m != 0u) ? 1u : 0u) | (any_nonfin << 2u) | (is_s8 << 3u) | (prec_tier << 4u) | b0_gf;
    i32 mxe = ((i32)mx64 - 16384) + 150;
    u32 mx_w = (any_nonfin != 0u) ? 0x7F800000u : ((mxe <= 1) ? 1u : ((mxe >= 0x7F7FFFFF) ? 0x7F7FFFFFu : (u32)mxe));

    if ((lane & 15u) == 0u) {
        u32 grp = lane >> 4u;
        rec[LSI4_CDNA_ACT_SUM16_OFF + grp] = (u32)s16;
        rec[LSI4_CDNA_ACT_GROUP_SCALE_X24_OFF + grp] = sx24_b;
        rec[LSI4_CDNA_ACT_GROUP_SCALE_X16_OFF + grp] = sx16_b;
    }
    if (lane == 0u) {
        rec[LSI4_CDNA_ACT_SCALE_X24_WORD] = sx24_b;
        rec[LSI4_CDNA_ACT_SCALE_X16_WORD] = sx16_b;
        rec[LSI4_CDNA_ACT_MAX_ABS_BITS_WORD] = mx_w;
        rec[LSI4_CDNA_ACT_FLAGS_WORD] = pack_u16_lo_i16_hi(flags_lo, exp_x);
    }
}

// ============================================================================
// 3. Launch 2: <16-KB Grouped Gate + Up Matrix-Core + Fused SwiGLU + Inter Slicer
// ============================================================================

template <bool USE_U128>
union CdnaMoeGateUpLds {
    CdnaMcSpecLds<true, USE_U128> mc;
    i32 s_q24_inter[4][68];
};

template <u32 FAM>
static __attribute__((always_inline)) void run_cdna_moe_gate_up_swiglu_mc(
    __attribute__((address_space(3))) CdnaMoeGateUpLds<moe_fam_uses_u128_cdna<FAM>()>& lds,
    const Lsi4MoeExpertPtrs* expert_ptrs,
    const Lsi4MoeTileWorkItem* d_worklist,
    const u32* d_counters_u32,
    const u32* d_sorted_routes_u32,
    const u32* d_act_nat_tiles_u32,
    const u32* d_act_h64_tiles_u32,
    u32* d_inter_nat_tiles_u32,
    f32 down_input_scale_inv,
    u32 inter_dim,
    u32 hidden_dim,
    u32 inter_dtype,
    u32 down_prec_flags
) {
    constexpr bool USE_U128 = moe_fam_uses_u128_cdna<FAM>();

    d_worklist = (const Lsi4MoeTileWorkItem*)pin_ptr_to_vgpr(d_worklist);
    d_counters_u32 = pin_ptr_to_vgpr(d_counters_u32);
    u32 tile_z = __builtin_amdgcn_workgroup_id_z();
    u32 active_tiles = d_counters_u32[0];
    if (tile_z >= active_tiles || d_inter_nat_tiles_u32 == nullptr || inter_dim == 0u) {
        return;
    }

    const u32* wl_u32 = ((const u32*)d_worklist) + tile_z * 4u;
    u32 eid = wl_u32[0];
    u32 route_start = opaque_u32_v(wl_u32[1]);
    u32 route_count = opaque_u32_v(wl_u32[2]);
    const u32* exp_w_init = pin_ptr_to_vgpr(((const u32*)expert_ptrs) + eid * LSI4_CDNA_MOE_EXPERT_U32_WORDS);
    d_sorted_routes_u32 = pin_ptr_to_vgpr(d_sorted_routes_u32);
    d_act_nat_tiles_u32 = pin_ptr_to_vgpr(d_act_nat_tiles_u32);
    d_act_h64_tiles_u32 = pin_ptr_to_vgpr(d_act_h64_tiles_u32);
    inter_dim = opaque_u32_v(inter_dim);
    hidden_dim = opaque_u32_v(hidden_dim);

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = tid >> 6u;
    u32 lane = tid & 63u;
    u32 id16 = lane & 15u;
    u32 group = lane >> 4u;
    u32 blk64_inter = opaque_u32_v(__builtin_amdgcn_workgroup_id_x());
    u32 num_b64_inter = opaque_u32_v((inter_dim + 63u) >> 6u);

    // Stash epilogue-only pointers/scalars in CdnaMcSpecLds::wg_args so K-loop stays well under 102 SGPRs (0 spills).
    if (lane == 0u) {
        u64 e64 = (u64)exp_w_init;
        u64 i64p = (u64)d_inter_nat_tiles_u32;
        lds.mc.wg_args[wave_id][0] = (u32)e64;
        lds.mc.wg_args[wave_id][1] = (u32)(e64 >> 32u);
        lds.mc.wg_args[wave_id][2] = (u32)i64p;
        lds.mc.wg_args[wave_id][3] = (u32)(i64p >> 32u);
        lds.mc.wg_args[wave_id][4] = f32_to_u32_bits(down_input_scale_inv);
        lds.mc.wg_args[wave_id][5] = inter_dtype;
        lds.mc.wg_args[wave_id][6] = down_prec_flags;
        lds.mc.wg_args[wave_id][7] = inter_dim;
        lds.mc.wg_args[wave_id][8] = blk64_inter;
        lds.mc.wg_args[wave_id][9] = route_start;
    }
    _wave64_lds_fence();
    (void)id16; (void)group;

    constexpr u32 N_RGRP = USE_U128 ? 2u : 1u;
    constexpr u32 R_STEP = USE_U128 ? 2u : 4u;

    #pragma clang loop unroll(disable)
    for (u32 gu = 0u; gu < 2u; ++gu) {
        const u32* exp_w_k = (const u32*)(((u64)lds.mc.wg_args[wave_id][1] << 32u) | (u64)lds.mc.wg_args[wave_id][0]);
        const u32* pw_k = exp_w_k + gu * LSI4_CDNA_MOE_PROJ_U32_WORDS;
        const u32* planes_u32 = load_vptr_u32_v3(pw_k, LSI4_CDNA_MOE_PROJ_PLANES_LO);
        const u32* mc_plan_u32 = load_vptr_u32_v3(pw_k, LSI4_CDNA_MOE_PROJ_MC_PLAN_LO);
        u32 row_off = opaque_u32_v(pw_k[LSI4_CDNA_MOE_PROJ_ROW_OFFSET]);
        u32 M_total = opaque_u32_v(pw_k[LSI4_CDNA_MOE_PROJ_M_TOTAL_ROWS]);
        u32 col64_base = blk64_inter * 64u + wave_id * 16u;
        u32 tile_m = (row_off + col64_base) >> 4u;

        #pragma clang loop unroll(disable)
        for (u32 r_grp = 0u; r_grp < N_RGRP; ++r_grp) {
            u32 r_beg = r_grp * R_STEP;
            eval_moe_tile_k_loop_cdna<FAM, false, false>(
                lds.mc, planes_u32, mc_plan_u32, d_act_nat_tiles_u32, d_act_h64_tiles_u32,
                d_sorted_routes_u32, route_start, route_count, true,
                tile_m, (col64_base < inter_dim) && (tile_m * 16u < M_total), M_total, (u32)__builtin_amdgcn_readfirstlane(hidden_dim), tid, wave_id, lane, r_beg, 0u);
            _wave64_lds_fence();

            // Separated post-K-loop single-rounding epilogue (keeps Wave64 K-loop <= 85 SGPRs, 0 SGPR spills).
            const u32* ep_exp_w = pin_ptr_to_vgpr((const u32*)(((u64)lds.mc.wg_args[wave_id][1] << 32u) | (u64)lds.mc.wg_args[wave_id][0]));
            u32* ep_inter_ptr = (u32*)pin_ptr_to_vgpr((void*)(((u64)lds.mc.wg_args[wave_id][3] << 32u) | (u64)lds.mc.wg_args[wave_id][2]));
            u32 ep_idt = opaque_u32_v(lds.mc.wg_args[wave_id][5]);
            u32 ep_inter_dim = opaque_u32_v(lds.mc.wg_args[wave_id][7]);
            u32 ep_blk64_inter = opaque_u32_v(lds.mc.wg_args[wave_id][8]);
            u32 ep_route_start = opaque_u32_v(lds.mc.wg_args[wave_id][9]);
            u32 ep_row_off = opaque_u32_v(ep_exp_w[gu * LSI4_CDNA_MOE_PROJ_U32_WORDS + LSI4_CDNA_MOE_PROJ_ROW_OFFSET]);
            u32 ep_rec_off = ((ep_route_start + id16) * ((ep_inter_dim + 63u) >> 6u) + ep_blk64_inter) * CDNA_ACT_TILE_U32_STRIDE;

            #pragma clang loop unroll(disable)
            for (u32 r_loc = 0u; r_loc < R_STEP; ++r_loc) {
                u32 r16 = group * 4u + r_beg + r_loc;
                u32 col_in_64 = wave_id * 16u + r16;
                u32 rm_local = ep_blk64_inter * 64u + col_in_64;
                if (id16 < route_count && rm_local < ep_inter_dim) {
                    u32 cur_b = 0u;
                    if constexpr (USE_U128) {
                        u32 cs = 0u; i32 ce = 0;
                        unpack_u128_se_pair(lds.mc.acc_se[r_loc][tid], cs, ce);
                        StickySuperAccI128 cur{cs, 0u, lds.mc.acc_hi[r_loc][tid], lds.mc.acc_lo[r_loc][tid], ce};
                        cur_b = finish_moe_gate_up_row_u128_f32_bits_cdna(cur, ep_exp_w, gu, ep_row_off + rm_local, rm_local);
                    } else {
                        StickyAccI64 cur{lds.mc.acc_sig[r_loc][tid], unpack_exp16_slot(lds.mc.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u)};
                        cur_b = finish_moe_gate_up_row_i64_f32_bits_cdna(cur, ep_exp_w, gu, ep_row_off + rm_local, rm_local);
                    }
                    u32* slot_ptr = ptr_add_u32_masked_mut(ep_inter_ptr, ep_rec_off + col_in_64);
                    *slot_ptr = (gu == 0u) ? cur_b : eval_swiglu_rounded_f32_bits_cdna(*slot_ptr, cur_b, ep_idt);
                }
            }
            _strict_barrier();
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        _strict_barrier();
    }

    u32* s_inter_nat = (u32*)pin_ptr_to_vgpr((void*)(((u64)lds.mc.wg_args[wave_id][3] << 32u) | (u64)lds.mc.wg_args[wave_id][2]));
    u32 s_dinv_bits = opaque_u32_v(lds.mc.wg_args[wave_id][4]);
    u32 s_idt = opaque_u32_v(lds.mc.wg_args[wave_id][5]);
    u32 s_dpf = opaque_u32_v(lds.mc.wg_args[wave_id][6]);
    _strict_barrier();

    bool scale_is_unit = (s_dinv_bits == 0x3F800000u);
    i32 base_qmin = scale_is_unit
        ? ((s_idt == LSI4_GPU_DTYPE_BF16) ? -133 : ((s_idt == LSI4_GPU_DTYPE_F16) ? -24 : -149))
        : -149;
    u32 inter_tier = (s_idt == LSI4_GPU_DTYPE_F32 || s_idt == LSI4_GPU_DTYPE_F16 || (s_dpf & 1u) != 0u)
        ? LSI4_GPU_PREC_BFP24_STICKY_I128
        : LSI4_GPU_PREC_BFP16_STICKY_I64;

    __attribute__((address_space(3))) i32* s_q24 = lds.s_q24_inter[wave_id];
    u32 kg = blk64_inter * 64u + lane;

    #pragma clang loop unroll(disable)
    for (u32 sub_t = 0u; sub_t < 4u; ++sub_t) {
        u32 tok_loc = wave_id * 4u + sub_t;
        if (tok_loc >= route_count) {
            break;
        }
        u32 r_pos = route_start + tok_loc;
        u32* rec_ptr = ptr_add_u32_masked_mut(s_inter_nat, (r_pos * num_b64_inter + blk64_inter) * CDNA_ACT_TILE_U32_STRIDE);
        u32 b_f32 = (kg < inter_dim) ? rec_ptr[lane] : 0u;
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        ActDyadicElem el = (kg < inter_dim)
            ? scale_act_dyadic_elem_int(unpack_act_elem_dyadic_int(&b_f32, 0u, LSI4_GPU_DTYPE_F32), s_dinv_bits)
            : act_dyadic_zero();
        pack_moe_swiglu_inter_iu8_tile_cdna(rec_ptr, el, lane, inter_tier, base_qmin, s_q24);
        _wave64_lds_fence();
    }
}

// 4-stage fused CDNA Wave64 Gate + Up + SwiGLU + intermediate-slicer Matrix-Core entrypoint (<20 KB).
// Used by: engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/moe_executor.rs.
// Calls: run_cdna_moe_gate_up_swiglu_mc<FAM>.
#define DEFINE_CDNA_MOE_GATE_UP_KERNEL(NAME, FAM) \
/* Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_cdna_moe_gate_up_swiglu_mc. */ \
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256))) \
void NAME( \
    const Lsi4MoeExpertPtrs* __restrict__ ep, const Lsi4MoeTileWorkItem* __restrict__ wl, \
    const u32* __restrict__ cnt, const u32* __restrict__ sr, \
    const u32* __restrict__ an, const u32* __restrict__ ah, \
    u32* __restrict__ in_nat, \
    f32 d_inv, u32 inter_d, u32 hid_d, u32 inter_dt, u32 d_pf \
) { \
    __lds CdnaMoeGateUpLds<moe_fam_uses_u128_cdna<FAM>()> lds; \
    run_cdna_moe_gate_up_swiglu_mc<FAM>(lds, ep, wl, cnt, sr, an, ah, in_nat, d_inv, inter_d, hid_d, inter_dt, d_pf); \
}

DEFINE_CDNA_MOE_GATE_UP_KERNEL(lsi4_cdna_moe_gate_up_swiglu_raw_mc,         CDNA_MOE_FAM_RAW)
DEFINE_CDNA_MOE_GATE_UP_KERNEL(lsi4_cdna_moe_gate_up_swiglu_direct_mc,      CDNA_MOE_FAM_DIRECT)
DEFINE_CDNA_MOE_GATE_UP_KERNEL(lsi4_cdna_moe_gate_up_swiglu_direct_fp32_mc, CDNA_MOE_FAM_DIRECT_FP32)
DEFINE_CDNA_MOE_GATE_UP_KERNEL(lsi4_cdna_moe_gate_up_swiglu_sparse_mc,      CDNA_MOE_FAM_SPARSE)
DEFINE_CDNA_MOE_GATE_UP_KERNEL(lsi4_cdna_moe_gate_up_swiglu_spi8_mc,        CDNA_MOE_FAM_SPI8)
DEFINE_CDNA_MOE_GATE_UP_KERNEL(lsi4_cdna_moe_gate_up_swiglu_dyadic_mc,      CDNA_MOE_FAM_DYADIC)
DEFINE_CDNA_MOE_GATE_UP_KERNEL(lsi4_cdna_moe_gate_up_swiglu_dyadic_fp32_mc, CDNA_MOE_FAM_DYADIC_FP32)

#undef DEFINE_CDNA_MOE_GATE_UP_KERNEL

struct CdnaMoeSwigluStickyLds {
    i32 s_q24_all[4][68];
    u32 wg_args[20];
};

// SwiGLU + natural/H_64 intermediate CdnaActTile slicer from StickySplitKPartI64/U128
// (used when gate/up span multiple subformat families, sub-64 companions, unaligned inter_dim, or H_64 down_proj).
// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_rdna4_moe_swiglu_slice_from_sticky.
// Calls: finish_moe_gate_up_row_u128_f32_bits_cdna, eval_swiglu_rounded_f32_bits_cdna,
//   ieee_f32_mul_bits_int, wave64_transform_dyadic_lane_int, pack_moe_swiglu_inter_iu8_tile_cdna,
//   pack_act_tile_record_cdna_int.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_moe_swiglu_slice_from_sticky(
    const Lsi4MoeExpertPtrs* __restrict__ expert_ptrs,
    const Lsi4MoeTileWorkItem* __restrict__ d_worklist,
    const u32* __restrict__ d_counters_u32,
    const u32* __restrict__ d_sorted_routes_u32,
    u32* __restrict__ d_gate_sticky_u32,
    const u32* __restrict__ d_up_sticky_u32,
    const u32* __restrict__ down_sign_mask_u32,
    u64 down_sign_seed_u64,
    u32* __restrict__ d_inter_nat_tiles_u32,
    u32* __restrict__ d_inter_h64_tiles_u32,
    f32 down_input_scale_inv,
    u32 inter_dim,
    u32 inter_dtype,
    u32 down_transform_kind,
    u32 flags
) {
    __lds CdnaMoeSwigluStickyLds lds;

    d_worklist = (const Lsi4MoeTileWorkItem*)pin_ptr_to_vgpr(d_worklist);
    d_counters_u32 = pin_ptr_to_vgpr(d_counters_u32);
    u32 tile_z = __builtin_amdgcn_workgroup_id_z();
    u32 active_tiles = d_counters_u32[0];
    if (tile_z >= active_tiles || inter_dim == 0u) {
        return;
    }

    const u32* wl_u32 = ((const u32*)d_worklist) + tile_z * 4u;
    u32 eid = wl_u32[0];
    u32 route_start = opaque_u32_v(wl_u32[1]);
    u32 route_count = opaque_u32_v(wl_u32[2]);
    const u32* exp_w_init = pin_ptr_to_vgpr(((const u32*)expert_ptrs) + eid * LSI4_CDNA_MOE_EXPERT_U32_WORDS);

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    if (tid == 0u) {
        u64 p_exp = (u64)exp_w_init;
        u64 p_sr  = (u64)d_sorted_routes_u32;
        u64 p_gs  = (u64)d_gate_sticky_u32;
        u64 p_us  = (u64)d_up_sticky_u32;
        u64 p_sm  = (u64)down_sign_mask_u32;
        u64 p_in  = (u64)d_inter_nat_tiles_u32;
        u64 p_ih  = (u64)d_inter_h64_tiles_u32;
        lds.wg_args[0]  = (u32)p_exp; lds.wg_args[1]  = (u32)(p_exp >> 32u);
        lds.wg_args[2]  = (u32)p_sr;  lds.wg_args[3]  = (u32)(p_sr >> 32u);
        lds.wg_args[4]  = (u32)p_gs;  lds.wg_args[5]  = (u32)(p_gs >> 32u);
        lds.wg_args[6]  = (u32)p_us;  lds.wg_args[7]  = (u32)(p_us >> 32u);
        lds.wg_args[8]  = (u32)p_sm;  lds.wg_args[9]  = (u32)(p_sm >> 32u);
        lds.wg_args[10] = (u32)p_in;  lds.wg_args[11] = (u32)(p_in >> 32u);
        lds.wg_args[12] = (u32)p_ih;  lds.wg_args[13] = (u32)(p_ih >> 32u);
        lds.wg_args[14] = (u32)down_sign_seed_u64;
        lds.wg_args[15] = (u32)(down_sign_seed_u64 >> 32u);
        lds.wg_args[16] = f32_to_u32_bits(down_input_scale_inv);
        lds.wg_args[17] = inter_dtype;
        lds.wg_args[18] = down_transform_kind;
        lds.wg_args[19] = flags;
    }
    _strict_barrier();

    u32 wave_id = tid >> 6u;
    u32 lane = tid & 63u;
    u32 blk64 = opaque_u32_v(__builtin_amdgcn_workgroup_id_x() * 4u + wave_id);
    inter_dim = opaque_u32_v(inter_dim);
    u32 num_b64 = opaque_u32_v((inter_dim + 63u) >> 6u);
    if (blk64 >= num_b64) {
        return;
    }

    u32 kg = blk64 * 64u + lane;
    __attribute__((address_space(3))) i32* s_q24 = lds.s_q24_all[wave_id];

    #pragma clang loop unroll(disable)
    for (u32 loc = 0u; loc < route_count; ++loc) {
        const u32* exp_w = pin_ptr_to_vgpr((const u32*)(((u64)lds.wg_args[1] << 32u) | (u64)lds.wg_args[0]));
        const u32* sr_p  = pin_ptr_to_vgpr((const u32*)(((u64)lds.wg_args[3] << 32u) | (u64)lds.wg_args[2]));
        u32 s_idt = opaque_u32_v(lds.wg_args[17]);
        u32 scale_bits = opaque_u32_v(lds.wg_args[16]);
        u32 dtk_v = opaque_u32_v(lds.wg_args[18]);
        u32 fl_v = opaque_u32_v(lds.wg_args[19]);

        u32 r_pos = route_start + loc;
        u32 r_slot = sr_p[r_pos * 2u + 1u];
        ActDyadicElem el_n = act_dyadic_zero();

        if (kg < inter_dim) {
            u32 p_idx = r_slot * inter_dim + kg;
            u32 gb = 0u, ub = 0u;
            #pragma clang loop unroll(disable)
            for (u32 pr = 0u; pr < 2u; ++pr) {
                u32 p_lo = lds.wg_args[4u + pr * 2u];
                u32 p_hi = lds.wg_args[5u + pr * 2u];
                const u32* st_ptr = pin_ptr_to_vgpr((const u32*)(((u64)p_hi << 32u) | (u64)p_lo));
                u32 roff_p = opaque_u32_v(exp_w[pr * LSI4_CDNA_MOE_PROJ_U32_WORDS + LSI4_CDNA_MOE_PROJ_ROW_OFFSET]);
                StickySuperAccI128 v128 = sticky_superacc_i128_zero();
                if ((fl_v & LSI4_MC_CALL_SPLITK_U128) != 0u) {
                    StickySplitKPartU128 p = ((const StickySplitKPartU128*)st_ptr)[p_idx];
                    v128 = StickySuperAccI128{p.sign & 1u, 0u, p.hi, p.lo, p.exp2};
                } else {
                    StickySplitKPartI64 p = ((const StickySplitKPartI64*)st_ptr)[p_idx];
                    v128 = sticky_superacc_i128_from_i64(p.acc, p.exp2);
                }
                u32 pb = finish_moe_gate_up_row_u128_f32_bits_cdna(v128, exp_w, pr, roff_p + kg, kg);
                if (pr == 0u) gb = pb; else ub = pb;
            }
            u32 b_f32 = eval_swiglu_rounded_f32_bits_cdna(gb, ub, s_idt);
            if ((fl_v & LSI4_CDNA_MOE_SWIGLU_SAVE_INTER_F32) != 0u) {
                u32* gs_mut = (u32*)pin_ptr_to_vgpr((void*)(((u64)lds.wg_args[5] << 32u) | (u64)lds.wg_args[4]));
                u32 g_stride = ((fl_v & LSI4_MC_CALL_SPLITK_U128) != 0u) ? 8u : 4u;
                gs_mut[p_idx * g_stride] =
                    (scale_bits == 0x3F800000u) ? b_f32 : ieee_f32_mul_bits_int(b_f32, scale_bits);
            }
            el_n = scale_act_dyadic_elem_int(unpack_act_elem_dyadic_int(&b_f32, 0u, LSI4_GPU_DTYPE_F32), scale_bits);
        }

        bool scale_is_unit = (scale_bits == 0x3F800000u);
        i32 base_qmin = scale_is_unit
            ? ((s_idt == LSI4_GPU_DTYPE_BF16) ? -133 : ((s_idt == LSI4_GPU_DTYPE_F16) ? -24 : -149))
            : -149;
        u32 tk = dtk_v & LSI4_GPU_TRANSFORM_KIND_MASK;
        bool is_rot = (tk != LSI4_GPU_TRANSFORM_NONE);
        u32 nat_tier = opaque_u32_v((s_idt == LSI4_GPU_DTYPE_F32 || s_idt == LSI4_GPU_DTYPE_F16 || (fl_v & 1u) != 0u)
            ? LSI4_GPU_PREC_BFP24_STICKY_I128
            : LSI4_GPU_PREC_BFP16_STICKY_I64);
        u32 h64_tier = opaque_u32_v((is_rot && !scale_is_unit) ? LSI4_GPU_PREC_BFP24_STICKY_I128 : nat_tier);
        i32 rot_qmin = base_qmin - ((tk == LSI4_GPU_TRANSFORM_KRONECKER16_C4X4) ? 2 : 3);
        if (rot_qmin < -149) rot_qmin = -149;

        u32 rec_off = (r_pos * num_b64 + blk64) * CDNA_ACT_TILE_U32_STRIDE;
        u32* nat_out = (u32*)pin_ptr_to_vgpr((void*)(((u64)lds.wg_args[11] << 32u) | (u64)lds.wg_args[10]));
        u32* h64_out = (u32*)pin_ptr_to_vgpr((void*)(((u64)lds.wg_args[13] << 32u) | (u64)lds.wg_args[12]));

        if (nat_out != nullptr && ((dtk_v >> 8u) & 1u) != 0u) {
            pack_act_tile_record_cdna_int(
                nat_out + rec_off, cdna_slice_lane_from_dyadic(el_n, 0),
                lane, 1u, nat_tier, false, 0, base_qmin, false, s_q24);
            _wave64_lds_fence();
        }

        #pragma clang loop unroll(disable)
        for (u32 dom = 0u; dom < 2u; ++dom) {
            u32* out_p = nullptr;
            ActDyadicElem cur_el = el_n;
            u32 cur_tier = nat_tier;
            i32 cur_qmin = base_qmin;
            if (dom == 0u) {
                if (nat_out != nullptr && ((dtk_v >> 8u) & 1u) == 0u) {
                    out_p = nat_out + rec_off;
                }
            } else if (h64_out != nullptr && is_rot) {
                const u32* sm_p = pin_ptr_to_vgpr((const u32*)(((u64)lds.wg_args[9] << 32u) | (u64)lds.wg_args[8]));
                u64 seed64 = ((u64)lds.wg_args[15] << 32u) | (u64)lds.wg_args[14];
                if (kg < inter_dim && cur_el.sig24 != 0u && sign_flip_bit(sm_p, seed64, kg) != 0u) {
                    cur_el.sign ^= 1u;
                }
                StickyAccI64 sa;
                u32 nf = 0u;
                wave64_transform_dyadic_lane_int(cur_el, lane, tk, false, sa, nf);
                u32 h_b = (nf != 0u) ? 0x7FC00000u : rne_sticky_i64_to_f32_bits(sa);
                cur_el = unpack_act_elem_dyadic_int(&h_b, 0u, LSI4_GPU_DTYPE_F32);
                cur_tier = h64_tier;
                cur_qmin = rot_qmin;
                out_p = h64_out + rec_off;
            }
            if (out_p != nullptr) {
                pack_moe_swiglu_inter_iu8_tile_cdna(out_p, cur_el, lane, cur_tier, cur_qmin, s_q24);
                _wave64_lds_fence();
            }
        }
    }
}

// ============================================================================
// 4. Launch 3: <16-KB Grouped Down / Single-Projection Integer Matrix-Core Launch
// ============================================================================

template <u32 FAM>
static __attribute__((always_inline)) void run_cdna_moe_grouped_down_mc(
    __attribute__((address_space(3))) CdnaMcSpecLds<true, moe_fam_uses_u128_cdna<FAM>()>& lds,
    const Lsi4MoeExpertPtrs* expert_ptrs,
    const Lsi4MoeTileWorkItem* d_worklist,
    const u32* d_counters_u32,
    const u32* d_sorted_routes_u32,
    const u32* d_act_nat_tiles_u32,
    const u32* d_act_h64_tiles_u32,
    u32* d_route_sticky_out_u32,
    u32 out_dim,
    u32 k_dim,
    u32 down_flags
) {
    constexpr bool USE_U128 = moe_fam_uses_u128_cdna<FAM>();

    d_worklist = (const Lsi4MoeTileWorkItem*)pin_ptr_to_vgpr(d_worklist);
    d_counters_u32 = pin_ptr_to_vgpr(d_counters_u32);
    d_sorted_routes_u32 = pin_ptr_to_vgpr(d_sorted_routes_u32);
    u32 tile_z = __builtin_amdgcn_workgroup_id_z();
    u32 active_tiles = d_counters_u32[0];
    if (tile_z >= active_tiles || out_dim == 0u) {
        return;
    }

    const u32* wl_u32 = ((const u32*)d_worklist) + tile_z * 4u;
    u32 eid = wl_u32[0];
    u32 route_start = wl_u32[1];
    u32 route_count = wl_u32[2];

    u32 sel_code = (down_flags >> LSI4_CDNA_MOE_DOWN_PROJ_SEL_SHIFT) & 3u;
    u32 proj_idx = (sel_code == 1u) ? 0u : ((sel_code == 2u) ? 1u : 2u);
    const u32* exp_table_u32 = pin_ptr_to_vgpr((const u32*)expert_ptrs);
    const u32* pw_d = exp_table_u32 + eid * LSI4_CDNA_MOE_EXPERT_U32_WORDS + proj_idx * LSI4_CDNA_MOE_PROJ_U32_WORDS;
    const u32* planes_u32 = load_vptr_u32_v3(pw_d, LSI4_CDNA_MOE_PROJ_PLANES_LO);
    const u32* mc_plan_u32 = load_vptr_u32_v3(pw_d, LSI4_CDNA_MOE_PROJ_MC_PLAN_LO);
    u32 row_off = opaque_u32_v(pw_d[LSI4_CDNA_MOE_PROJ_ROW_OFFSET]);
    u32 M_total = opaque_u32_v(pw_d[LSI4_CDNA_MOE_PROJ_M_TOTAL_ROWS]);

    u32 tid = opaque_u32_v(__builtin_amdgcn_workitem_id_x());
    u32 wave_id = tid >> 6u;
    u32 lane = tid & 63u;
    u32 id16 = lane & 15u;
    u32 group = lane >> 4u;

    if (lane == 0u) {
        u64 o64 = (u64)d_route_sticky_out_u32;
        lds.wg_args[wave_id][0] = (u32)o64;
        lds.wg_args[wave_id][1] = (u32)(o64 >> 32u);
        lds.wg_args[wave_id][2] = out_dim;
        lds.wg_args[wave_id][3] = down_flags;
        lds.wg_args[wave_id][4] = row_off;
    }
    _wave64_lds_fence();

    u32 tm_first = row_off >> 4u;
    u32 tm_last = (row_off + out_dim - 1u) >> 4u;
    u32 tile_m = tm_first + __builtin_amdgcn_workgroup_id_x() * 4u + wave_id;
    bool tile_active = (tile_m <= tm_last) && (tile_m * 16u < M_total);
    bool index_by_tok = (down_flags & LSI4_CDNA_MOE_DOWN_ACT_INDEXED_BY_TOKEN) != 0u;
    u32 r_slot = (id16 < route_count) ? d_sorted_routes_u32[(route_start + id16) * 2u + 1u] : 0u;

    constexpr u32 N_RGRP = USE_U128 ? 2u : 1u;
    constexpr u32 R_STEP = USE_U128 ? 2u : 4u;

    #pragma clang loop unroll(disable)
    for (u32 r_grp = 0u; r_grp < N_RGRP; ++r_grp) {
        u32 r_beg = r_grp * R_STEP;
        eval_moe_tile_k_loop_cdna<FAM>(
            lds, planes_u32, mc_plan_u32, d_act_nat_tiles_u32, d_act_h64_tiles_u32,
            d_sorted_routes_u32, route_start, route_count, index_by_tok,
            tile_m, tile_active, M_total, k_dim, tid, wave_id, lane, r_beg);

        if (tile_active && id16 < route_count) {
            u32* s_rout = (u32*)pin_ptr_to_vgpr((void*)(((u64)lds.wg_args[wave_id][1] << 32u) | (u64)lds.wg_args[wave_id][0]));
            u32 s_odim = opaque_u32_v(lds.wg_args[wave_id][2]);
            u32 s_fl = opaque_u32_v(lds.wg_args[wave_id][3]);
            u32 s_roff = opaque_u32_v(lds.wg_args[wave_id][4]);
            bool acc_partial = (s_fl & LSI4_CDNA_MOE_DOWN_ACCUMULATE_PARTIAL) != 0u;
            bool part_u128 = USE_U128 || ((s_fl & LSI4_MC_CALL_SPLITK_U128) != 0u);

            #pragma clang loop unroll(disable)
            for (u32 r_loc = 0u; r_loc < R_STEP; ++r_loc) {
                u32 r16 = group * 4u + r_beg + r_loc;
                u32 rg = tile_m * 16u + r16;
                if (rg < s_roff || rg >= s_roff + s_odim) {
                    continue;
                }
                u32 dst_idx = r_slot * s_odim + (rg - s_roff);
                if constexpr (USE_U128) {
                    u32 cs = 0u; i32 ce = 0;
                    unpack_u128_se_pair(lds.acc_se[r_loc][tid], cs, ce);
                    StickySuperAccI128 v128{cs, 0u, lds.acc_hi[r_loc][tid], lds.acc_lo[r_loc][tid], ce};
                    if (acc_partial) {
                        StickySplitKPartU128 prev = ((const StickySplitKPartU128*)s_rout)[dst_idx];
                        v128 = sticky_superacc_i128_merge(StickySuperAccI128{prev.sign & 1u, 0u, prev.hi, prev.lo, prev.exp2}, v128);
                    }
                    ((StickySplitKPartU128*)s_rout)[dst_idx] =
                        StickySplitKPartU128{v128.hi, v128.lo, v128.exp2, v128.sign & 1u, 0u, 0u};
                } else {
                    StickyAccI64 v64{lds.acc_sig[r_loc][tid], unpack_exp16_slot(lds.acc_exp_pk[r_loc >> 1u][tid], r_loc & 1u)};
                    if (part_u128) {
                        StickySuperAccI128 v128 = sticky_superacc_i128_from_i64(v64.acc, v64.exp2);
                        if (acc_partial) {
                            StickySplitKPartU128 prev = ((const StickySplitKPartU128*)s_rout)[dst_idx];
                            v128 = sticky_superacc_i128_merge(StickySuperAccI128{prev.sign & 1u, 0u, prev.hi, prev.lo, prev.exp2}, v128);
                        }
                        ((StickySplitKPartU128*)s_rout)[dst_idx] =
                            StickySplitKPartU128{v128.hi, v128.lo, v128.exp2, v128.sign & 1u, 0u, 0u};
                    } else {
                        if (acc_partial) {
                            StickySplitKPartI64 prev = ((const StickySplitKPartI64*)s_rout)[dst_idx];
                            v64 = sticky_acc_i64_merge(StickyAccI64{prev.acc, prev.exp2}, v64);
                        }
                        ((StickySplitKPartI64*)s_rout)[dst_idx] =
                            StickySplitKPartI64{v64.acc, v64.exp2, 0u};
                    }
                }
            }
        }
    }
}

// Grouped CDNA Wave64 Down-projection (or single-projection MoE) Matrix-Core entrypoint (<16 KB).
// Used by: engine/src/backends/hip/kernel_launchers.rs and engine/src/runtime/moe_executor.rs.
// Calls: run_cdna_moe_grouped_down_mc<FAM>.
#define DEFINE_CDNA_MOE_DOWN_KERNEL(NAME, FAM) \
/* Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_cdna_moe_grouped_down_mc. */ \
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256))) \
void NAME( \
    const Lsi4MoeExpertPtrs* __restrict__ ep, const Lsi4MoeTileWorkItem* __restrict__ wl, \
    const u32* __restrict__ cnt, const u32* __restrict__ sr, \
    const u32* __restrict__ an, const u32* __restrict__ ah, \
    u32* __restrict__ r_out, u32 out_d, u32 k_d, u32 fl \
) { \
    __lds CdnaMcSpecLds<true, moe_fam_uses_u128_cdna<FAM>()> lds; \
    run_cdna_moe_grouped_down_mc<FAM>(lds, ep, wl, cnt, sr, an, ah, r_out, out_d, k_d, fl); \
}

DEFINE_CDNA_MOE_DOWN_KERNEL(lsi4_cdna_moe_grouped_down_raw_mc,         CDNA_MOE_FAM_RAW)
DEFINE_CDNA_MOE_DOWN_KERNEL(lsi4_cdna_moe_grouped_down_direct_mc,      CDNA_MOE_FAM_DIRECT)
DEFINE_CDNA_MOE_DOWN_KERNEL(lsi4_cdna_moe_grouped_down_direct_fp32_mc, CDNA_MOE_FAM_DIRECT_FP32)
DEFINE_CDNA_MOE_DOWN_KERNEL(lsi4_cdna_moe_grouped_down_sparse_mc,      CDNA_MOE_FAM_SPARSE)
DEFINE_CDNA_MOE_DOWN_KERNEL(lsi4_cdna_moe_grouped_down_spi8_mc,        CDNA_MOE_FAM_SPI8)
DEFINE_CDNA_MOE_DOWN_KERNEL(lsi4_cdna_moe_grouped_down_comp_mc,        CDNA_MOE_FAM_SUB64_COMP)
DEFINE_CDNA_MOE_DOWN_KERNEL(lsi4_cdna_moe_grouped_down_csp_mc,         CDNA_MOE_FAM_SUB64_CSP)
DEFINE_CDNA_MOE_DOWN_KERNEL(lsi4_cdna_moe_grouped_down_dyadic_mc,      CDNA_MOE_FAM_DYADIC)
DEFINE_CDNA_MOE_DOWN_KERNEL(lsi4_cdna_moe_grouped_down_dyadic_fp32_mc, CDNA_MOE_FAM_DYADIC_FP32)

#undef DEFINE_CDNA_MOE_DOWN_KERNEL

// ============================================================================
// 5. Launch 4: <16-KB Deterministic Smallest-Expert-Index Combine + Single-Step RNE
// ============================================================================

template <bool USE_U128>
static __attribute__((always_inline)) void run_cdna_moe_combine_rne_common(
    const Lsi4MoeExpertPtrs* expert_ptrs,
    const i32* expert_ids_i32,
    const u32* expert_weights_u32,
    const u32* d_route_sticky_out_u32,
    const u32* d_native_route_f32_u32,
    u32* y_out_u32,
    u32 num_experts,
    u32 n_tokens,
    u32 top_k,
    u32 out_dim,
    u32 out_dtype
) {
    const u32* exp_table_u32 = pin_ptr_to_vgpr((const u32*)expert_ptrs);
    expert_ids_i32 = (const i32*)pin_ptr_to_vgpr(expert_ids_i32);
    expert_weights_u32 = pin_ptr_to_vgpr(expert_weights_u32);
    d_route_sticky_out_u32 = pin_ptr_to_vgpr(d_route_sticky_out_u32);
    d_native_route_f32_u32 = pin_ptr_to_vgpr(d_native_route_f32_u32);
    y_out_u32 = (u32*)pin_ptr_to_vgpr(y_out_u32);

    u32 tok = __builtin_amdgcn_workgroup_id_y();
    if (tok >= n_tokens || out_dim == 0u) {
        return;
    }
    u32 col_tid = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    out_dtype = opaque_u32_v(out_dtype);
    bool is_f32_out = (out_dtype == LSI4_GPU_DTYPE_F32);
    u32 rm0 = is_f32_out ? col_tid : (col_tid * 2u);
    if (rm0 >= out_dim) {
        return;
    }
    bool has_rm1 = (!is_f32_out) && (rm0 + 1u < out_dim);

    StickyAccI64 acc0_64 = sticky_acc_i64_zero();
    StickyAccI64 acc1_64 = sticky_acc_i64_zero();
    StickySuperAccI128 acc0_128 = sticky_superacc_i128_zero();
    StickySuperAccI128 acc1_128 = sticky_superacc_i128_zero();
    u32 nf0 = 0u, nf1 = 0u;

    u32 r_tok_base = tok * top_k;
    u64 prev_key = 0ULL;
    bool first = true;

    #pragma clang loop unroll(disable)
    for (u32 step = 0u; step < top_k; ++step) {
        u32 best_slot = 0xFFFFFFFFu;
        u64 best_key = 0xFFFFFFFFFFFFFFFFULL;
        u32 best_eid = 0u;
        u32 best_ew_b = 0u;

        #pragma clang loop unroll(disable)
        for (u32 slot = 0u; slot < top_k; ++slot) {
            u32 r_idx = r_tok_base + slot;
            i32 eid = expert_ids_i32[r_idx];
            u32 ew_b = (expert_weights_u32 != nullptr) ? expert_weights_u32[r_idx] : 0x3F800000u;
            if (eid < 0 || (u32)eid >= num_experts || (ew_b & 0x7FFFFFFFu) == 0u) {
                continue;
            }
            u64 key = ((u64)(u32)eid << 32u) | (u64)slot;
            if ((first || key > prev_key) && key < best_key) {
                best_key = key;
                best_slot = slot;
                best_eid = (u32)eid;
                best_ew_b = ew_b;
            }
        }
        if (best_slot == 0xFFFFFFFFu) {
            break;
        }
        prev_key = best_key;
        first = false;

        u32 ew_sig24 = 0u, ew_flags = 0u, ew_nf = 0u;
        i32 ew_exp2 = 0;
        decompose_f32_bits_to_post_scale_int(best_ew_b, ew_sig24, ew_exp2, ew_flags, ew_nf);

        u32 r_idx = r_tok_base + best_slot;
        const u32* exp_w = exp_table_u32 + best_eid * LSI4_CDNA_MOE_EXPERT_U32_WORDS;
        const u32* pw_d = exp_w + 2u * LSI4_CDNA_MOE_PROJ_U32_WORDS;
        u32 exp_fl = opaque_u32_v(exp_w[LSI4_CDNA_MOE_EXP_FLAGS_WORD]);
        bool is_nat = (d_native_route_f32_u32 != nullptr) && ((exp_fl & LSI4_MOE_EXPERT_FLAG_NATIVE_HIPBLASLT) != 0u);

        u32 ps_sig = opaque_u32_v(pw_d[LSI4_CDNA_MOE_PROJ_POST_SIG]);
        u32 ps_ef_raw = opaque_u32_v(pw_d[LSI4_CDNA_MOE_PROJ_POST_EF]);
        i32 ps_exp2 = unpack_i16_from_lo16(ps_ef_raw & w64_vgpr_const(0xFFFFu));
        u32 ps_flags = ps_ef_raw >> 16u;
        u32 row_off = opaque_u32_v(pw_d[LSI4_CDNA_MOE_PROJ_ROW_OFFSET]);
        u32 bias_dt = opaque_u32_v((exp_fl >> 24u) & w64_vgpr_const(0xFFu));
        const u32* bias_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(pw_d, LSI4_CDNA_MOE_PROJ_BIAS_LO));

        const u32* row_sc_u32 = nullptr;
        u32 row_sc_dt = 0u;
        if (!is_nat) {
            const u32* mc_p = pin_ptr_to_vgpr(load_vptr_u32_v3(pw_d, LSI4_CDNA_MOE_PROJ_MC_PLAN_LO));
            if (mc_p != nullptr) {
                u32 sf = opaque_u32_v(mc_p[LSI4_MC_WORD_STATIC_FLAGS]);
                u32 cc0 = opaque_u32_v(mc_p[LSI4_MC_WORD_COMPANION_DTYPE_CFG]);
                if (((sf & w64_vgpr_const(LSI4_MC_STATIC_HAS_COMPANION)) != 0u)
                    && (opaque_u32_v((cc0 >> 16u) & w64_vgpr_const(0xFFu)) == LSI4_GPU_COMP_SCALE_PER_ROW)
                    && (opaque_u32_v((cc0 >> 8u) & w64_vgpr_const(0xFFu)) == 0u)) {
                    row_sc_u32 = pin_ptr_to_vgpr(load_vptr_u32_v3(mc_p, 2u));
                    row_sc_dt = opaque_u32_v(cc0 & w64_vgpr_const(0xFFu));
                }
            }
        }

        #pragma clang loop unroll(disable)
        for (u32 c = 0u; c < (has_rm1 ? 2u : 1u); ++c) {
            u32 rm = rm0 + c;
            u32 p_idx = r_idx * out_dim + rm;
            u32 cur_nf = (c == 0u) ? nf0 : nf1;

            if constexpr (USE_U128) {
                StickySuperAccI128 cur_acc = (c == 0u) ? acc0_128 : acc1_128;
                StickySuperAccI128 term = sticky_superacc_i128_zero();
                bool has_term = false;

                if (ew_nf != 0u) {
                    cur_nf = best_ew_b;
                } else if (is_nat) {
                    u32 nat_idx = (pw_d[LSI4_CDNA_MOE_PROJ_M_TOTAL_ROWS] * n_tokens + tok) * out_dim + rm;
                    u32 fb = d_native_route_f32_u32[nat_idx];
                    if ((fb & 0x7FFFFFFFu) >= 0x7F800000u) {
                        cur_nf = fb;
                    } else if ((fb & 0x7FFFFFFFu) != 0u) {
                        StickyAccI64 t = apply_int_post_scale_sticky_i64(
                            unpack_ieee_f32_bits_to_sticky_i64(fb), ew_sig24, ew_exp2, ew_flags);
                        term = sticky_superacc_i128_from_i64(t.acc, t.exp2);
                        has_term = true;
                    }
                } else {
                    StickySplitKPartU128 pt = ((const StickySplitKPartU128*)d_route_sticky_out_u32)[p_idx];
                    StickySuperAccI128 v128{pt.sign & 1u, 0u, pt.hi, pt.lo, pt.exp2};
                    if ((v128.hi | v128.lo) != 0ULL && row_sc_u32 != nullptr) {
                        v128 = sticky_superacc_i128_canonicalize(
                            scale_u128_f32_bits_compact(v128, load_any_f32_bits_cdna(row_sc_u32, row_off + rm, row_sc_dt)));
                    }
                    if ((ps_flags & LSI4_POST_SCALE_FLAG_ZERO) != 0u || ps_sig == 0u) {
                        v128 = sticky_superacc_i128_zero();
                    } else if ((v128.hi | v128.lo) != 0ULL) {
                        u32 neg_ps = ((ps_flags & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 1u : 0u;
                        v128 = sticky_superacc_i128_canonicalize(
                            apply_int_post_scale_sig56_u128(v128, (u64)ps_sig << 32u, ps_exp2, neg_ps));
                    }
                    if (bias_u32 != nullptr && bias_dt != 0u) {
                        u32 bb = load_any_f32_bits_cdna(bias_u32, rm, bias_dt);
                        if ((bb & 0x7FFFFFFFu) >= 0x7F800000u) cur_nf = bb;
                        else if ((bb & 0x7FFFFFFFu) != 0u) {
                            StickyAccI64 bt = unpack_ieee_f32_bits_to_sticky_i64(bb);
                            v128 = sticky_superacc_i128_merge(v128, sticky_superacc_i128_from_i64(bt.acc, bt.exp2));
                        }
                    }
                    if ((v128.hi | v128.lo) != 0ULL) {
                        u32 neg_ew = ((ew_flags & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0u) ? 1u : 0u;
                        term = sticky_superacc_i128_canonicalize(
                            apply_int_post_scale_sig56_u128(v128, (u64)ew_sig24 << 32u, ew_exp2, neg_ew));
                        has_term = true;
                    }
                }
                if (has_term) {
                    cur_acc = sticky_superacc_i128_merge(cur_acc, term);
                }
                if (c == 0u) acc0_128 = cur_acc; else acc1_128 = cur_acc;
            } else {
                StickyAccI64 cur_acc = (c == 0u) ? acc0_64 : acc1_64;
                StickyAccI64 term = sticky_acc_i64_zero();
                bool has_term = false;

                if (ew_nf != 0u) {
                    cur_nf = best_ew_b;
                } else if (is_nat) {
                    u32 nat_idx = (pw_d[LSI4_CDNA_MOE_PROJ_M_TOTAL_ROWS] * n_tokens + tok) * out_dim + rm;
                    u32 fb = d_native_route_f32_u32[nat_idx];
                    if ((fb & 0x7FFFFFFFu) >= 0x7F800000u) {
                        cur_nf = fb;
                    } else if ((fb & 0x7FFFFFFFu) != 0u) {
                        term = apply_int_post_scale_sticky_i64(
                            unpack_ieee_f32_bits_to_sticky_i64(fb), ew_sig24, ew_exp2, ew_flags);
                        has_term = true;
                    }
                } else {
                    StickySplitKPartI64 pt = ((const StickySplitKPartI64*)d_route_sticky_out_u32)[p_idx];
                    StickyAccI64 v64{pt.acc, pt.exp2};
                    if (v64.acc != 0LL && row_sc_u32 != nullptr) {
                        v64 = scale_sticky_f32_bits_compact(v64, load_any_f32_bits_cdna(row_sc_u32, row_off + rm, row_sc_dt));
                    }
                    if ((ps_flags & LSI4_POST_SCALE_FLAG_ZERO) != 0u || ps_sig == 0u) {
                        v64 = sticky_acc_i64_zero();
                    } else if (v64.acc != 0LL) {
                        v64 = apply_int_post_scale_sticky_i64(v64, ps_sig, ps_exp2, ps_flags);
                    }
                    if (bias_u32 != nullptr && bias_dt != 0u) {
                        u32 bb = load_any_f32_bits_cdna(bias_u32, rm, bias_dt);
                        if ((bb & 0x7FFFFFFFu) >= 0x7F800000u) cur_nf = bb;
                        else if ((bb & 0x7FFFFFFFu) != 0u) {
                            v64 = sticky_acc_i64_merge(v64, unpack_ieee_f32_bits_to_sticky_i64(bb));
                        }
                    }
                    if (v64.acc != 0LL) {
                        term = apply_int_post_scale_sticky_i64(v64, ew_sig24, ew_exp2, ew_flags);
                        has_term = true;
                    }
                }
                if (has_term) {
                    cur_acc = sticky_acc_i64_merge(cur_acc, term);
                }
                if (c == 0u) acc0_64 = cur_acc; else acc1_64 = cur_acc;
            }

            if (c == 0u) nf0 = cur_nf; else nf1 = cur_nf;
        }
    }

    if constexpr (USE_U128) {
        acc0_64 = sticky_superacc_i128_to_sticky_i64(acc0_128);
        acc1_64 = sticky_superacc_i128_to_sticky_i64(acc1_128);
    }

    u32 out_base = tok * out_dim + rm0;
    u32 enc0 = encode_sticky_or_nonfin_to_dtype_int(acc0_64, nf0, out_dtype);
    if (is_f32_out) {
        y_out_u32[out_base] = enc0;
        return;
    }
    if (has_rm1 && ((out_base & 1u) == 0u)) {
        u32 enc1 = encode_sticky_or_nonfin_to_dtype_int(acc1_64, nf1, out_dtype);
        y_out_u32[out_base >> 1u] = pack_u16_pair_perm_07060302(enc0, enc1);
    } else {
        atomic_write_u16_slot_v3(y_out_u32, out_base, enc0);
        if (has_rm1) {
            u32 enc1 = encode_sticky_or_nonfin_to_dtype_int(acc1_64, nf1, out_dtype);
            atomic_write_u16_slot_v3(y_out_u32, out_base + 1u, enc1);
        }
    }
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_cdna_moe_combine_rne_common<false>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_moe_combine_rne(
    const Lsi4MoeExpertPtrs* __restrict__ ep, const i32* __restrict__ eids,
    const u32* __restrict__ ew, const u32* __restrict__ r_sticky,
    const u32* __restrict__ r_nat_f32, u32* __restrict__ y_out,
    u32 n_exp, u32 n_tok, u32 top_k, u32 out_d, u32 out_dt
) {
    run_cdna_moe_combine_rne_common<false>(ep, eids, ew, r_sticky, r_nat_f32, y_out, n_exp, n_tok, top_k, out_d, out_dt);
}

// Used by: engine/src/backends/hip/kernel_launchers.rs. Calls: run_cdna_moe_combine_rne_common<true>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_moe_combine_fp32_rne(
    const Lsi4MoeExpertPtrs* __restrict__ ep, const i32* __restrict__ eids,
    const u32* __restrict__ ew, const u32* __restrict__ r_sticky,
    const u32* __restrict__ r_nat_f32, u32* __restrict__ y_out,
    u32 n_exp, u32 n_tok, u32 top_k, u32 out_d, u32 out_dt
) {
    run_cdna_moe_combine_rne_common<true>(ep, eids, ew, r_sticky, r_nat_f32, y_out, n_exp, n_tok, top_k, out_d, out_dt);
}

// ============================================================================
// 6. Pure-Integer Raw/Tier/Activation Unpackers (<16 KB) Feeding hipBLASLt & Stage 2C Utilities
// ============================================================================

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_any_{float,int_fp4}_gemm_f32.
// Calls: eval_scaled_float_weight_f32, eval_scaled_int_fp4_weight_f32,
//   load_act_any_dtype_f32_bits_int, ieee_f32_add_bits_int.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_dequant_raw_to_f32(
    const u32* __restrict__ w_u32,
    const u32* __restrict__ scale_u32,
    const u32* __restrict__ aux0_u32,
    const u32* __restrict__ g_idx_u32,
    const u32* __restrict__ block_tiers_pk,
    u32* __restrict__ out_f32_u32,
    f32 tensor_scale_s2,
    u32 row_offset,
    u32 rows,
    u32 m_total,
    u32 cols,
    u32 dtypes_packed,
    u32 scale_cfg,
    u32 group_size,
    u32 scale_cols
) {
    w_u32 = pin_ptr_to_vgpr(w_u32);
    scale_u32 = pin_ptr_to_vgpr(scale_u32);
    aux0_u32 = pin_ptr_to_vgpr(aux0_u32);
    g_idx_u32 = pin_ptr_to_vgpr(g_idx_u32);
    block_tiers_pk = pin_ptr_to_vgpr(block_tiers_pk);
    out_f32_u32 = (u32*)pin_ptr_to_vgpr(out_f32_u32);

    u32 rg = __builtin_amdgcn_workgroup_id_y();
    u32 kg = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (rg >= rows || kg >= cols) {
        return;
    }

    u32 w_dt = opaque_u32_v(dtypes_packed & w64_vgpr_const(0xFFu));
    u32 sc_dt = opaque_u32_v((dtypes_packed >> 8u) & w64_vgpr_const(0xFFu));
    u32 zero_dt = opaque_u32_v((dtypes_packed >> 16u) & w64_vgpr_const(0xFFu));
    u32 op_mode = opaque_u32_v((dtypes_packed >> 24u) & w64_vgpr_const(0xFFu));

    u32 sc_mode = opaque_u32_v(scale_cfg & w64_vgpr_const(0xFFu));
    u32 active_tier = opaque_u32_v((scale_cfg >> 8u) & w64_vgpr_const(0xFFu));
    u32 gs = opaque_u32_v(group_size);
    if (gs == 0u) gs = 16u;

    u32 dst_local = rg * cols + kg;
    if (op_mode == 5u) {
        u32 dst_strided = rg * m_total + row_offset + kg;
        out_f32_u32[dst_strided] = ieee_f32_add_bits_int(out_f32_u32[dst_strided], aux0_u32[dst_local]);
        return;
    }
    u32 rg_g = row_offset + rg;
    if (op_mode == 4u) {
        out_f32_u32[dst_local] = load_act_any_dtype_f32_bits_int(w_u32, rg_g * cols + kg, w_dt);
        return;
    }

    u32 num_blks16 = (cols + 15u) >> 4u;
    u32 out_bits = (op_mode == 0u)
        ? f32_to_u32_bits(eval_scaled_float_weight_f32(
            w_u32, scale_u32, block_tiers_pk, tensor_scale_s2,
            rg_g, kg, m_total, cols, num_blks16, w_dt, sc_dt, sc_mode, gs, scale_cols, active_tier))
        : f32_to_u32_bits(eval_scaled_int_fp4_weight_f32(
            w_u32, scale_u32, aux0_u32, g_idx_u32, block_tiers_pk, tensor_scale_s2,
            rg_g, kg, cols, num_blks16, w_dt, sc_dt, zero_dt, sc_mode, gs, scale_cols, active_tier));
    out_f32_u32[dst_local] = out_bits;
}

// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_any_{dual_int4,t1_sparse_int4}_gemm_f32
//   and engine/src/runtime/moe_executor.rs::launch_moe_nat_csr_merge_hip.
// Calls: merge_moe_nat_csr_sticky_row_int, eval_swiglu_rounded_f32_bits_cdna,
//   eval_dual_int4_tier_weight_f32, block_matches_tier, extract_pair_nibbles.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void lsi4_cdna_dequant_tier_to_f32(
    const u32* __restrict__ w_u32,
    const u32* __restrict__ scale_u32,
    const u32* __restrict__ aux0_u32,
    const u32* __restrict__ block_tiers_pk,
    u32* __restrict__ out_f32_u32,
    f32 tensor_scale_s2,
    u32 row_offset,
    u32 rows,
    u32 cols,
    u32 dtypes_packed,
    u32 active_tier
) {
    w_u32 = pin_ptr_to_vgpr(w_u32);
    scale_u32 = pin_ptr_to_vgpr(scale_u32);
    aux0_u32 = pin_ptr_to_vgpr(aux0_u32);
    block_tiers_pk = pin_ptr_to_vgpr(block_tiers_pk);
    out_f32_u32 = (u32*)pin_ptr_to_vgpr(out_f32_u32);

    u32 rg = __builtin_amdgcn_workgroup_id_y();
    u32 kg = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (rg >= rows || kg >= cols) {
        return;
    }

    u32 sc_dt = opaque_u32_v((dtypes_packed >> 8u) & w64_vgpr_const(0xFFu));
    u32 variant = opaque_u32_v((dtypes_packed >> 16u) & w64_vgpr_const(0xFFu));
    u32 op_mode = opaque_u32_v((dtypes_packed >> 24u) & w64_vgpr_const(0xFFu));
    if (op_mode == 7u) {
        merge_moe_nat_csr_sticky_row_int(
            w_u32, (const i32*)scale_u32, aux0_u32, block_tiers_pk, out_f32_u32,
            rg, kg, cols, row_offset, dtypes_packed, active_tier);
        return;
    }
    if (op_mode == 6u) {
        u32 idx = rg * cols + kg;
        u32 w_dt = opaque_u32_v(dtypes_packed & w64_vgpr_const(0xFFu));
        out_f32_u32[idx] = eval_swiglu_rounded_f32_bits_cdna(w_u32[idx], aux0_u32[idx], w_dt);
        return;
    }
    u32 num_blks16 = (cols + 15u) >> 4u;
    u32 rg_g = row_offset + rg;
    u32 out_bits = 0u;

    if (op_mode == 2u) {
        out_bits = f32_to_u32_bits(eval_dual_int4_tier_weight_f32(
            w_u32, aux0_u32, scale_u32, block_tiers_pk, tensor_scale_s2,
            rg_g, kg, cols, num_blks16, sc_dt, variant, active_tier));
    } else {
        u32 blk_idx = rg_g * num_blks16 + (kg >> 4u);
        if (block_matches_tier(block_tiers_pk, active_tier, blk_idx)) {
            u32 ms = w_u32[blk_idx];
            if (ms != 0u) {
                u32 w0 = aux0_u32[blk_idx * 2u + 0u];
                u32 w1 = aux0_u32[blk_idx * 2u + 1u];
                u32 target_q = (kg >> 2u) & 3u;
                u32 lane4 = kg & 3u;
                u32 nib_off = 0u;
                i32 q_i4 = 0;
                #pragma clang loop unroll(disable)
                for (u32 q = 0u; q <= target_q; ++q) {
                    u32 mq = (ms >> (2u * q)) & 3u;
                    if (q < target_q) {
                        nib_off += (mq == 1u) ? 2u : ((mq == 2u) ? 4u : 0u);
                    } else if (mq == 1u) {
                        u32 pb = extract_pair_nibbles(w0, w1, nib_off);
                        u32 sel = (ms >> (8u + 4u * q)) & 0xFu;
                        u32 l0 = sel & 3u, l1 = (sel >> 2u) & 3u;
                        if (lane4 == l0) q_i4 = sign_extend_i4(pb & 0xFu);
                        else if (lane4 == l1 && l1 != l0) q_i4 = sign_extend_i4((pb >> 4u) & 0xFu);
                    } else if (mq == 2u) {
                        u32 pb = extract_pair_nibbles(w0, w1, nib_off + (lane4 & 2u));
                        q_i4 = sign_extend_i4((pb >> ((lane4 & 1u) * 4u)) & 0xFu);
                    }
                }
                if (q_i4 != 0) {
                    u32 sc_b = (scale_u32 != nullptr) ? load_any_f32_bits_cdna(scale_u32, blk_idx, sc_dt) : 0x3F800000u;
                    u32 s2_b = f32_to_u32_bits(tensor_scale_s2);
                    out_bits = ieee_f32_mul_bits_int(ieee_f32_mul_bits_int(small_i32_exp2_to_f32_bits_int(q_i4, 0), sc_b), s2_b);
                }
            }
        }
    }
    out_f32_u32[rg * cols + kg] = out_bits;
}

// Standalone Wave64 Compressed Sparse Row outlier patch GEMM on CDNA.
// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_csr_patch_gemm_f32 and
//   engine/src/runtime/linear_executor.rs.
// Calls: csr_patch_gemm_common<64u>.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_csr_patch_gemm_f32(
    const u32* __restrict__ row_offsets,
    const u32* __restrict__ col_k_indices,
    const f32* __restrict__ vals_f32,
    const u32* __restrict__ x_u32,
    f32* __restrict__ c_out,
    u32 M,
    u32 N,
    u32 K,
    u32 x_dtype
) {
    csr_patch_gemm_common<64u>(row_offsets, col_k_indices, vals_f32, x_u32, c_out, M, N, K, x_dtype);
}

// Bounded reusable scratch unpacker reconstructing [row_start .. row_start + row_count, K] into
// BF16, FP16, or FP32 device scratch memory on Instinct CDNA 3/4 (Wave64).
// Used by: engine/src/backends/hip/kernel_launchers.rs::launch_v3_unpack_to_scratch and
//   engine/src/runtime/linear_executor.rs.
// Calls: __builtin_amdgcn_readfirstlane, load_desc_ptr_u32_v3, cdna_try_decode_mc_swizzled_elem_f32,
//   decode_v3_block64_lane_f32, decode_raw_native_at_v3, apply_h64_csr_block64_lane_f32,
//   __builtin_amdgcn_ballot_w64, wave64_h64_lane, sign_flip_bit, apply_companion_scale_zp_v3,
//   apply_plan_nat_csr_lane_f32, sign_extend_i4, load_float_elem_f32, load_int_fp4_elem_f32,
//   f32_to_f16_rne, f32_to_bf16_rne, __builtin_amdgcn_ds_bpermute, atomic_write_u16_slot_v3.
extern "C" __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(64, 64)))
void lsi4_cdna_v3_unpack_to_scratch(
    const u32* __restrict__ src_u32,
    const u32* __restrict__ plan_desc_u32,
    u32* __restrict__ out_scratch_u32,
    f32 tensor_scale_s2,
    u32 M_total,
    u32 row_start,
    u32 row_count,
    u32 K,
    u32 mode_dtypes
) {
    u32 blk64_col = __builtin_amdgcn_workgroup_id_x();
    u32 r_local = __builtin_amdgcn_workgroup_id_y();
    u32 lane = __builtin_amdgcn_workitem_id_x();
    u32 rg = row_start + r_local;
    if (r_local >= row_count || rg >= M_total) return;

    u32 src_dtype = __builtin_amdgcn_readfirstlane(mode_dtypes & 0xFFu);
    u32 out_dtype = __builtin_amdgcn_readfirstlane((mode_dtypes >> 8u) & 0xFFu);
    bool is_raw_mode = ((mode_dtypes >> 16u) & 1u) != 0u;
    bool gptq_k_major = ((mode_dtypes >> 17u) & 1u) != 0u;
    bool scale_s2_nonunit = (tensor_scale_s2 != 1.0f);

    u32 kg = blk64_col * 64u + lane;
    f32 wv = 0.0f;

    if (!is_raw_mode) {
        if (plan_desc_u32 == nullptr) return;
        u32 planes_len = plan_desc_u32[LSI4_V3_DESC_PLANES_BYTE_LEN];
        if (planes_len == 0u) return;
        u32 static_flags = plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS];
        bool has_plane_b = (static_flags & 1u) != 0u;
        bool has_companion = (static_flags & 2u) != 0u;

        u32 E_bits = 8u, P_bits = 7u;
        if (src_dtype == LSI4_GPU_DTYPE_F16) { E_bits = 5u; P_bits = 10u; }
        else if (src_dtype == LSI4_GPU_DTYPE_F32) { E_bits = 8u; P_bits = 23u; }
        else if (src_dtype == LSI4_GPU_DTYPE_F8_E5M2) { E_bits = 5u; P_bits = 2u; }
        else if (src_dtype == LSI4_GPU_DTYPE_F8_E4M3) { E_bits = 4u; P_bits = 3u; }

        f32 b_nat = 0.0f;
        bool has_b_nat = false;
        u32 blk_is_h64 = 0u;
        const u32* sign_mask_u32 = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_SIGN_MASK_PTR_LO);
        const u32* mc_plan_u32 = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_MC_PLAN_PTR_LO);
        u64 sign_seed_u64 = ((u64)plan_desc_u32[LSI4_V3_DESC_SIGN_SEED_LO + 1u] << 32u)
                          | (u64)plan_desc_u32[LSI4_V3_DESC_SIGN_SEED_LO];

        if (kg < K) {
            if (!cdna_try_decode_mc_swizzled_elem_f32(
                    src_u32, planes_len, mc_plan_u32, rg, kg, M_total, K, src_dtype, wv, blk_is_h64)) {
                u32 elem_idx = rg * K + kg;
                u32 blk64 = elem_idx >> 6u;
                u32 lane64 = elem_idx & 63u;

                const u32* blk_dir_a_u32 = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_A_PTR_LO);
                u32 off_a = (blk_dir_a_u32 != nullptr)
                    ? blk_dir_a_u32[blk64 * 2u + 0u]
                    : (plan_desc_u32[LSI4_V3_DESC_UNI_A_OFF] + blk64 * plan_desc_u32[LSI4_V3_DESC_UNI_A_STRIDE]);
                u32 meta_a = (blk_dir_a_u32 != nullptr)
                    ? blk_dir_a_u32[blk64 * 2u + 1u]
                    : plan_desc_u32[LSI4_V3_DESC_UNI_A_META];
                u32 off_b = 0u;
                u32 meta_b = LSI4_GPU_ENC_ZERO_SENTINEL;
                if (has_plane_b) {
                    const u32* blk_dir_b_u32 = load_desc_ptr_u32_v3(plan_desc_u32, LSI4_V3_DESC_BLK_DIR_B_PTR_LO);
                    off_b = (blk_dir_b_u32 != nullptr)
                        ? blk_dir_b_u32[blk64 * 2u + 0u]
                        : (plan_desc_u32[LSI4_V3_DESC_UNI_B_OFF] + blk64 * plan_desc_u32[LSI4_V3_DESC_UNI_B_STRIDE]);
                    meta_b = (blk_dir_b_u32 != nullptr)
                        ? blk_dir_b_u32[blk64 * 2u + 1u]
                        : plan_desc_u32[LSI4_V3_DESC_UNI_B_META];
                }

                u32 enc_a = meta_a & LSI4_GPU_BLK_META_ENC_MASK;
                blk_is_h64 = (meta_a >> 11u) & 1u;
                wv = decode_v3_block64_lane_f32(
                    src_u32, planes_len, off_a, meta_a, off_b, meta_b, src_dtype, E_bits, P_bits, lane64, 1u);
                if (has_plane_b && enc_a != LSI4_GPU_ENC_SPLIT3_BF16
                    && (meta_b & LSI4_GPU_BLK_META_ENC_MASK) == LSI4_GPU_ENC_PASSTHROUGH) {
                    b_nat = decode_raw_native_at_v3(src_u32, planes_len, off_b, lane64, src_dtype);
                    has_b_nat = true;
                }
            }
        }

        if (mc_plan_u32 != nullptr && ((mc_plan_u32[LSI4_MC_WORD_STATIC_FLAGS] & LSI4_MC_STATIC_HAS_H64_CSR) != 0u)) {
            apply_h64_csr_block64_lane_f32(mc_plan_u32, rg, blk64_col, kg, wv, blk_is_h64);
        }

        if (__builtin_amdgcn_ballot_w64(blk_is_h64 != 0u) != 0ULL) {
            wv = wave64_h64_lane(wv, lane);
            if (kg < K && sign_flip_bit(sign_mask_u32, sign_seed_u64, kg) != 0u) wv = -wv;
        }

        if (has_b_nat) {
            wv += b_nat;
        }

        if (kg < K) {
            if (has_companion) {
                wv = apply_companion_scale_zp_v3(wv, rg, kg, M_total, K, plan_desc_u32);
            }
            if (scale_s2_nonunit) {
                wv *= tensor_scale_s2;
            }
            if (plan_desc_u32[LSI4_V3_DESC_CSR_FLAG] != 0u) {
                apply_plan_nat_csr_lane_f32(plan_desc_u32, rg, kg, tensor_scale_s2, wv);
            }
        }
    } else if (kg < K) {
        bool has_companion = (plan_desc_u32 != nullptr) && ((plan_desc_u32[LSI4_V3_DESC_STATIC_FLAGS] & 2u) != 0u);
        if (gptq_k_major) {
            u32 w = src_u32[(kg >> 3u) * M_total + rg];
            u32 nib = (w >> ((kg & 7u) << 2u)) & 0xFu;
            wv = (src_dtype == LSI4_GPU_DTYPE_I4_PACKED) ? (f32)sign_extend_i4(nib) : (f32)nib;
        } else if (src_dtype <= LSI4_GPU_DTYPE_F32) {
            wv = load_float_elem_f32(src_u32, rg * K + kg, src_dtype);
        } else {
            wv = load_int_fp4_elem_f32(src_u32, rg * K + kg, src_dtype);
        }
        if (has_companion) {
            wv = apply_companion_scale_zp_v3(wv, rg, kg, M_total, K, plan_desc_u32);
        }
        if (scale_s2_nonunit) {
            wv *= tensor_scale_s2;
        }
    }

    if (out_dtype == LSI4_GPU_DTYPE_F32) {
        if (kg < K) ((f32*)out_scratch_u32)[r_local * K + kg] = wv;
    } else {
        u32 h = (out_dtype == LSI4_GPU_DTYPE_F16) ? f32_to_f16_rne(wv) : f32_to_bf16_rne(wv);
        u32 peer_h = (u32)__builtin_amdgcn_ds_bpermute((i32)((lane ^ 1u) << 2u), (i32)h);
        u32 dst_idx = r_local * K + kg;
        if ((K & 1u) == 0u) {
            if ((lane & 1u) == 0u && kg + 1u < K) {
                out_scratch_u32[dst_idx >> 1u] = pack_u16_pair_perm_07060302(h, peer_h);
            }
        } else if (kg < K) {
            atomic_write_u16_slot_v3(out_scratch_u32, dst_idx, h);
        }
    }
}

#endif // LSI4_GPU_AMD_CDNA_GROUPED_MOE_MATRIX_CORE_HPP
