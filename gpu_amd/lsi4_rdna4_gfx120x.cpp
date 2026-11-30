// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//
// gpu_amd/lsi4_rdna4_gfx120x.cpp — Freestanding AMD RDNA 4 (gfx1201, gfx1200) Wave32 Modular
// Kernel Translation Unit Ordered Top-to-Bottom by Forward-Pass Execution Stage.
//
// What this module compiles:
//   Assembles all 109 freestanding 32-bit AMDGCN C++ kernels for AMD RDNA 4 (gfx1201 and gfx1200)
//   into gpu_amd/bin/gfx1201.hsaco and gpu_amd/bin/gfx1200.hsaco in strict chronological
//   forward-pass execution order across modular single-purpose headers:
//     0. Shared Primitives (0 kernels) — Canonical 1-cycle V_DOT / Matrix-Core WMMA & SWMMAC
//        wrappers, half-wave DPP XOR butterfly reductions, full-32-bit-VGPR VOP3P 2x16-bit
//        BF16/FP16 unpackers, burst global_load_b128 activation loaders, SGPR-hoisted bucket
//        descriptors, coalesced half-wave Compressed Sparse Row accumulators, and 1-cycle
//        non-contracted IEEE-754 chunk epilogues
//        (rdna4/common/{vdot_and_wmma_ops, vop3p_float_unpack, raw_act_loaders,
//        ieee754_chunk_epilogue, fp32_u128_epilogue}.hpp).
//     1. Stage 1 (2 kernels) — Online Walsh-Hadamard / Kronecker orthogonal activation transform
//        and pure-integer INT8 / BFP16 / BFP24 activation tile slicing
//        (rdna4/epilogue/activation_integer_slicer.hpp).
//     2. Stage 2A & 2B (23 kernels) — Pure-integer Matrix-Core GEMM & prefill, dedicated
//        stripped-argument fast-inference VOP3P 1-WMMA BF16 & FP16 GEMM/prefill, and cold
//        strict-bitwise / FP32 StickySuperAccI128 fallback GEMM
//        (rdna4/gemm/{gemm_direct_int_mc, gemm_bf16_fast_mc, gemm_fp16_fast_mc,
//        gemm_dyadic_strict_fallback}.hpp).
//     3. Stage 2B2 (18 kernels) — Single-launch 8-Wave32 fused decode GEMV: dedicated fast
//        BF16 (1-cycle v_dot2_f32_bf16 / 1-WMMA) & FP16 (1-WMMA burst-unrolled) VOP3P entrypoints
//        with coalesced half-wave Compressed Sparse Row accumulation, exact FP32 & cold
//        strict-bitwise fallbacks, and pure-integer pre-quantized NVFP4 / FP8 / INT8 / GPTQ
//        N = 1 V_DOT & N > 1 WMMA entrypoints
//        (rdna4/gemv/{gemv_bf16_fast, gemv_fp16_fast, gemv_float_strict_fallback,
//        gemv_prequant_vdot}.hpp).
//     4. Stage 2C (28 kernels) — 4-launch grouped Mixture-of-Experts Matrix-Core & N = 1 V_DOT
//        pipeline: route bucketing & SwiGLU intermediate slicing, pure-integer Matrix-Core experts,
//        dedicated fast-inference 1-WMMA BF16 & FP16 experts, strict-bitwise / FP32 fallbacks,
//        dedicated N = 1 8-Wave32 1-cycle v_dot4_i32_iu8 + permlanex16 FP32 & integer/pre-quantized
//        experts, and RNE combine
//        (rdna4/moe/{moe_bucket_and_swiglu_slice, moe_int_mc, moe_bf16_fast_mc,
//        moe_fp16_fast_mc, moe_dyadic_strict_fallback, moe_fp32_vdot, moe_int_vdot}.hpp).
//     4b. Stage 2D (4 kernels) — Non-MoE FP32 raw/tiered weight dequantizers, Compressed Sparse
//        Row GEMM residual patcher, and cold scratch weight unpacker
//        (rdna4/epilogue/dequant_and_scratch_unpack.hpp).
//     5. Stage 3 (16 kernels) — O(1) token embedding gather and 3-pass ExactFunnel vocabulary
//        pruning (Pass-1 N = 1 V_DOT & N > 1 WMMA Plane-A, Pass-2 upward-certified L2 norm /
//        multi-workgroup self-resetting lower-bound maximum / pure-integer Wave32 ballot survivor
//        compaction, and Pass-3 N > 1 16-row & dedicated N = 1 coalesced K-parallel pure-integer
//        compact LPB7 survivor replay)
//        (rdna4/funnel/{embed_gather, funnel_pass1_vdot_wmma, funnel_pass2_norm_mark,
//        funnel_pass3_exact}.hpp).
//     6. Stage 4 (4 kernels) — Associative StickySplitKPartI64 / StickySplitKPartU128 Split-K
//        partial reduction and round-to-nearest-even BF16 / FP16 / FP32 output epilogues
//        (rdna4/epilogue/splitk_integer_epilogue.hpp).
//     6b. Stage 4b (4 kernels) — Pure-integer branchless reciprocal im2col and bank-conflict-free
//        [32][33] Local Data Share NHWC -> NCHW transpose for grouped Conv1d / Conv2d / Conv3d
//        (rdna4/conv/conv_im2col_and_transpose.hpp).
//     7. Stage 5 (10 kernels) — Version-0.2 count-leading-zeros dequantizers, 2-of-4 sparse
//        INT4, in-register NVFP4, two-plane funnel, and native BF16 reference baselines
//        (rdna4/legacy/legacy_v2_kernels.hpp).
//
// Why its compilation settings are exact:
//   Compiled with `#pragma clang fp contract(off)`, `-mno-wavefrontsize64`, `-O3`, `-nogpulib`,
//   and `-Xclang -target-feature -Xclang -real-true16` so fused floating-point contraction is
//   disabled across every 1-cycle IEEE-754 chunk reduction, zero True16 `.l` / `.h` sub-register
//   operands are emitted while keeping full 32-bit VGPR VOP3P packed 2x16-bit integer unpackers
//   and hardware v_dot2_f32_{bf16,f16} / v_wmma_f32_16x16x16_{bf16,f16} instructions legal, and
//   all 109 kernels stay within <= 96 VGPRs (<= 64 VGPRs and <= 2,560 B LDS on N = 1 LPB7 Pass-3),
//   <= 32,768 bytes of .text, and zero register spills.
//
// Used by:
//   - Compiled offline by gpu_amd/build_and_audit.py into gpu_amd/bin/{gfx1201,gfx1200}.hsaco.
//   - Embedded via include_bytes! in engine/src/backends/hip/driver_ffi.rs (HSACO_GFX1201, HSACO_GFX1200).
//
// Calls:
//   - Includes modular RDNA 4 headers under gpu_amd/rdna4/{common,epilogue,gemm,gemv,moe,funnel,conv,legacy}/
//     (which import gpu_amd/include/*.hpp and include/lsi4_gpu_abi.h).

#pragma clang fp contract(off)

// 0. Canonical Shared RDNA 4 Primitives (0 kernels)
#include "rdna4/common/vdot_and_wmma_ops.hpp"
#include "rdna4/common/vop3p_float_unpack.hpp"
#include "rdna4/common/raw_act_loaders.hpp"
#include "rdna4/common/ieee754_chunk_epilogue.hpp"

// 1. Stage 1 — Online Orthogonal Activation Transform & Integer Tile Slicer (2 kernels)
#include "rdna4/epilogue/activation_integer_slicer.hpp"

// 2. Stage 2A & 2B — Tiled Matrix-Core GEMM & Prefill (23 kernels)
#include "rdna4/gemm/gemm_direct_int_mc.hpp"
#include "rdna4/gemm/gemm_bf16_fast_mc.hpp"
#include "rdna4/gemm/gemm_fp16_fast_mc.hpp"
#include "rdna4/gemm/gemm_dyadic_strict_fallback.hpp"

// 3. Stage 2B2 — Single-Launch Fused Decode GEMV (18 kernels)
#include "rdna4/gemv/gemv_bf16_fast.hpp"
#include "rdna4/gemv/gemv_fp16_fast.hpp"
#include "rdna4/gemv/gemv_float_strict_fallback.hpp"
#include "rdna4/gemv/gemv_prequant_vdot.hpp"

// 4. Stage 2C — Grouped Mixture-of-Experts Matrix-Core & N = 1 V_DOT Pipeline (28 kernels)
#include "rdna4/moe/moe_bucket_and_swiglu_slice.hpp"
#include "rdna4/moe/moe_int_mc.hpp"
#include "rdna4/moe/moe_bf16_fast_mc.hpp"
#include "rdna4/moe/moe_fp16_fast_mc.hpp"
#include "rdna4/moe/moe_dyadic_strict_fallback.hpp"
#include "rdna4/moe/moe_fp32_vdot.hpp"
#include "rdna4/moe/moe_int_vdot.hpp"

// 4b. Stage 2D — Non-MoE Weight Dequantizers, CSR Residual Patch & Scratch Unpack (4 kernels)
#include "rdna4/epilogue/dequant_and_scratch_unpack.hpp"

// 5. Stage 3 — Token Embedding Gather & ExactFunnel Vocabulary Pruning (16 kernels)
#include "rdna4/funnel/embed_gather.hpp"
#include "rdna4/funnel/funnel_pass1_vdot_wmma.hpp"
#include "rdna4/funnel/funnel_pass2_norm_mark.hpp"
#include "rdna4/funnel/funnel_pass3_exact.hpp"

// 6. Stage 4 — Associative Sticky-Integer Split-K Reduction & Typed Epilogues (4 kernels)
#include "rdna4/epilogue/splitk_integer_epilogue.hpp"

// 6b. Stage 4b — Pure-Integer Grouped Conv1d/Conv2d/Conv3d im2col & NHWC->NCHW Transpose (4 kernels)
#include "rdna4/conv/conv_im2col_and_transpose.hpp"

// 7. Stage 5 — Version-0.2 Reference Baselines (10 kernels)
#include "rdna4/legacy/legacy_v2_kernels.hpp"

// 8. Stage 6 — Wave32 Transformer Backbone Kernels (10 kernels, 0 u128, 1:1 with gpu_vulkan/backbone/*.comp)
#include "rdna4/backbone/norm_ops.hpp"
#include "rdna4/backbone/rope_and_kv_cache.hpp"
#include "rdna4/backbone/attention_ops.hpp"
#include "rdna4/backbone/elementwise_and_router.hpp"
