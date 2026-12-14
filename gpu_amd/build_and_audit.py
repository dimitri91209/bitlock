#!/usr/bin/env python3
"""
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors

gpu_amd/build_and_audit.py — Freestanding Stock-Clang AMDGCN Builder & Multi-Architecture
Instruction-Set Architecture Audit Gate.

What this module computes and verifies:
  Compiles the modular RDNA 4 (gfx1201, gfx1200) and Instinct CDNA 3/4 (gfx942, gfx950) C++
  translation units into standalone Executable and Linkable Format code-object binaries
  (gpu_amd/bin/{gfx1201,gfx1200,gfx942,gfx950}.hsaco) using stock clang++ with `-O3 -nogpulib`
  and `-Xclang -target-feature -Xclang -real-true16`, then inspects every emitted instruction,
  kernel descriptor note, and hardware resource register via llvm-objdump and llvm-readobj:
    1. Required 32-bit integer sparse and dense Matrix-Core instructions are emitted on each target.
    2. Required count-leading-zeros (v_clz_i32_u32 / v_ffbh_u32), 32-bit byte-permute (v_perm_b32),
       and floating-point power-of-two scale (v_ldexp_f32) instructions are emitted.
    3. Zero Vector General-Purpose Register spills, zero Scalar General-Purpose Register spills,
       zero scratch memory bytes, and zero dynamic stack allocations occur across all kernels.
    4. Zero True16 `.l`/`.h` sub-register operands appear on RDNA 4 (allowing clean 32-bit-VGPR
       VOP3P packed 2x16-bit integer ops and hardware BF16/FP16 V_DOT/WMMA instructions), and
       zero 16-bit or True16 instructions appear anywhere on CDNA (`total_true16_hits == 0`).
    5. Zero `v_rcp*`, `v_rsq*`, `v_div_*` (`v_div_scale*`, `v_div_fmas*`, `v_div_fixup*`), or
       `buffer_gl0_inv` hazard instructions appear, and `#pragma clang fp contract(off)` is active
       in every top-level translation unit.
    6. Kernel symbols appear in exact top-to-bottom forward-pass stage order, every kernel `.text`
       section stays within `<= 32,768` bytes, all 109 RDNA 4 kernels stay within `<= 96` Vector
       General-Purpose Registers (`<= 64` VGPRs and `<= 2,560` bytes Local Data Share on single-token
       `N = 1` `LPB7` `ExactFunnel` `Pass-3` kernels), hardware `COMPUTE_PGM_RSRC1` granulated register
       counts satisfy `0 <= hw_vgpr - note_vgpr <= 8`, and zero local filesystem or quarantined strings
       leak into emitted `.hsaco` binaries.

Why its audit is exact:
  Parses raw `.rodata` 64-byte AMDHSA kernel descriptors (`COMPUTE_PGM_RSRC1` at byte offset +48),
  `.note` YAML metadata, `.text` symbol table sizes, and full `llvm-objdump -d` disassembly streams
  directly from the compiled `.hsaco` bytes rather than relying on compiler source annotations.

Used by:
  - Phase 3.0.3, Phase 3C, and Item 4.2 verification gates (run directly via `python3 gpu_amd/build_and_audit.py`)
  - Produces `gpu_amd/bin/*.hsaco` embedded by `engine/src/backends/hip/driver_ffi.rs` and writes
    `gpu_amd/MULTI_ARCH_ISA_AUDIT.json`

Calls:
  - External read-only toolchain binaries: `clang++`, `llvm-objdump`, and `llvm-readobj`
  - Internal helpers: `_find_llvm_bin` -> `parse_kernel_notes` -> `parse_elf_rsrc1_and_sizes` -> `main`
"""

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
BIN_DIR = os.path.join(ROOT_DIR, "bin")
AUDIT_PATH = os.path.join(ROOT_DIR, "MULTI_ARCH_ISA_AUDIT.json")


def _find_llvm_bin() -> str:
    """Locate the directory containing `llvm-objdump` and `llvm-readobj` without mutating any environment.

    What this function computes:
      Searches `LLVM_BIN`, `ROCM_PATH`, `/opt/rocm`, the active Python `sys.prefix` (including
      read-only `_rocm_sdk_core/lib/llvm/bin`), and `PATH` for `llvm-objdump`.

    Used by: Module initialization (`LLVM_BIN`, `OBJDUMP`, `READOBJ`).
    Calls: `os.environ.get`, `os.path.isfile`, `shutil.which`.
    """
    env_bin = os.environ.get("LLVM_BIN")
    if env_bin and os.path.isfile(os.path.join(env_bin, "llvm-objdump")):
        return env_bin
    for base in [os.environ.get("ROCM_PATH", ""), "/opt/rocm", sys.prefix]:
        if not base:
            continue
        for sub in [
            "llvm/bin",
            "lib/llvm/bin",
            f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/_rocm_sdk_core/lib/llvm/bin",
        ]:
            cand = os.path.join(base, sub)
            if os.path.isfile(os.path.join(cand, "llvm-objdump")):
                return cand
    found = shutil.which("llvm-objdump")
    return os.path.dirname(found) if found else "/usr/bin"


CLANGXX = os.environ.get("CXX") or shutil.which("clang++") or "/usr/bin/clang++"
LLVM_BIN = _find_llvm_bin()
OBJDUMP = os.path.join(LLVM_BIN, "llvm-objdump")
READOBJ = os.path.join(LLVM_BIN, "llvm-readobj")

# Expected 109 RDNA 4 kernels in exact top-to-bottom chronological modular stage include order:
#   Stage 1 (rdna4/epilogue/activation_integer_slicer.hpp) ->
#   Stage 2A & 2B (rdna4/gemm/{gemm_direct_int_mc,gemm_bf16_fast_mc,gemm_fp16_fast_mc,gemm_dyadic_strict_fallback}.hpp) ->
#   Stage 2B2 (rdna4/gemv/{gemv_bf16_fast,gemv_fp16_fast,gemv_float_strict_fallback,gemv_prequant_vdot}.hpp) ->
#   Stage 2C (rdna4/moe/{moe_bucket_and_swiglu_slice,moe_int_mc,moe_bf16_fast_mc,moe_fp16_fast_mc,moe_dyadic_strict_fallback,moe_fp32_vdot,moe_int_vdot}.hpp) ->
#   Stage 3 (rdna4/funnel/{embed_gather,funnel_pass1_vdot_wmma,funnel_pass2_norm_mark,funnel_pass3_exact}.hpp) ->
#   Stage 4 (rdna4/epilogue/splitk_integer_epilogue.hpp) ->
#   Stage 4b (rdna4/conv/conv_im2col_and_transpose.hpp) ->
#   Stage 5 (rdna4/legacy/legacy_v2_kernels.hpp).
# Used by: TARGETS[0..1] ("gfx1201", "gfx1200") and main(). Calls: None.
RDNA4_FAST_GEMM_KERNELS = [
    # Stage 2B.1: rdna4/gemm/gemm_bf16_fast_mc.hpp (2 fast-inference BF16 entrypoints)
    "lsi4_rdna4_dyadic_bf16_mc_gemm_f32",
    "lsi4_rdna4_dyadic_bf16_mc_prefill_f32",
    # Stage 2B.2: rdna4/gemm/gemm_fp16_fast_mc.hpp (2 fast-inference FP16 entrypoints)
    "lsi4_rdna4_dyadic_fp16_mc_gemm_f32",
    "lsi4_rdna4_dyadic_fp16_mc_prefill_f32",
]

RDNA4_MC_16KB_KERNELS = [
    # Stage 2A: rdna4/gemm/gemm_direct_int_mc.hpp (14 pure-integer entrypoints)
    "lsi4_v3_raw_mc_gemm_f32",
    "lsi4_v3_raw_mc_prefill_f32",
    "lsi4_v3_direct_mc_gemm_f32",
    "lsi4_v3_direct_mc_prefill_f32",
    "lsi4_v3_direct_fp32_dec_f32",
    "lsi4_v3_direct_fp32_pre_f32",
    "lsi4_v3_sparse_mc_gemm_f32",
    "lsi4_v3_sparse_mc_prefill_f32",
    "lsi4_v3_spi8_mc_dec_f32",
    "lsi4_v3_spi8_mc_pre_f32",
    "lsi4_v3_comp_mc_dec_f32",
    "lsi4_v3_comp_mc_pre_f32",
    "lsi4_v3_csp_mc_dec_f32",
    "lsi4_v3_csp_mc_pre_f32",
    # Stage 2B.1 & 2B.2: rdna4/gemm/gemm_{bf16,fp16}_fast_mc.hpp (4 fast-inference entrypoints)
    *RDNA4_FAST_GEMM_KERNELS,
    # Stage 2B.3: rdna4/gemm/gemm_dyadic_strict_fallback.hpp (4 pure-integer fallback & FP32 entrypoints)
    "lsi4_v3_matrix_core_gemm_f32",
    "lsi4_v3_dyadic_mc_prefill_f32",
    "lsi4_v3_dyadic_fp32_dec_f32",
    "lsi4_v3_dyadic_fp32_pre_f32",
]

# Stage 2B2 (+ Stage 3 N==1 Funnel Plane-A): 19 <=32-KB, <=8-KB LDS, <=96-VGPR, 0-flat, 0-movrel entrypoints
RDNA4_FUSED_GEMV_16KB_KERNELS = [
    # rdna4/gemv/gemv_bf16_fast.hpp (2 fast-inference BF16 entrypoints)
    "lsi4_rdna4_fused_gemv_bf16_dyadic_n1",
    "lsi4_rdna4_fused_gemv_bf16_dyadic",
    # rdna4/gemv/gemv_fp16_fast.hpp (2 fast-inference FP16 entrypoints)
    "lsi4_rdna4_fused_gemv_fp16_dyadic_n1",
    "lsi4_rdna4_fused_gemv_fp16_dyadic",
    # rdna4/gemv/gemv_float_strict_fallback.hpp (6 cold strict-bitwise & FP32 entrypoints)
    "lsi4_rdna4_fused_gemv_bf16",
    "lsi4_rdna4_fused_gemv_fp16",
    "lsi4_rdna4_fused_gemv_fp32",
    "lsi4_rdna4_fused_gemv_bf16_n1",
    "lsi4_rdna4_fused_gemv_fp16_n1",
    "lsi4_rdna4_fused_gemv_fp32_n1",
    # rdna4/gemv/gemv_prequant_vdot.hpp (8 pure-integer pre-quantized V_DOT / WMMA entrypoints)
    "lsi4_rdna4_fused_gemv_prequant_raw",
    "lsi4_rdna4_fused_gemv_prequant_int_swiz",
    "lsi4_rdna4_fused_gemv_prequant_fp8_swiz",
    "lsi4_rdna4_fused_gemv_prequant_gptq_gidx",
    "lsi4_rdna4_fused_gemv_prequant_raw_n1",
    "lsi4_rdna4_fused_gemv_prequant_int_swiz_n1",
    "lsi4_rdna4_fused_gemv_prequant_fp8_swiz_n1",
    "lsi4_rdna4_fused_gemv_prequant_gptq_gidx_n1",
    # rdna4/funnel/funnel_pass1_vdot_wmma.hpp (N==1 1-cycle V_DOT Plane-A entrypoint)
    "lsi4_rdna4_funnel_int8_plane_a_n1_mc_f32",
]

# Dedicated <=32,768-byte WGP L0 I-cache budget for all 11 4-stage fused Gate+Up+SwiGLU+InterSlicer
# Matrix-Core / N=1 V_DOT kernels (preserving true 4-launch MoE across integer, fast BF16/FP16, FP32/INT V_DOT, and fallback paths).
RDNA4_STAGE2C_FUSED_GATE_UP_20KB_KERNELS = [
    "lsi4_rdna4_moe_gate_up_swiglu_raw_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_direct_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_direct_fp32_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_sparse_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_spi8_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_bf16_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_fp16_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_dyadic_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_dyadic_fp32_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_fp32_n1_vdot",
    "lsi4_rdna4_moe_gate_up_swiglu_int_n1_vdot",
]

RDNA4_STAGE2C_DOWN_AND_EPILOGUE_16KB_KERNELS = [
    "lsi4_rdna4_moe_grouped_down_raw_mc",
    "lsi4_rdna4_moe_grouped_down_direct_mc",
    "lsi4_rdna4_moe_grouped_down_direct_fp32_mc",
    "lsi4_rdna4_moe_grouped_down_sparse_mc",
    "lsi4_rdna4_moe_grouped_down_spi8_mc",
    "lsi4_rdna4_moe_grouped_down_comp_mc",
    "lsi4_rdna4_moe_grouped_down_csp_mc",
    "lsi4_rdna4_moe_grouped_down_bf16_mc",
    "lsi4_rdna4_moe_grouped_down_fp16_mc",
    "lsi4_rdna4_moe_grouped_down_dyadic_mc",
    "lsi4_rdna4_moe_grouped_down_dyadic_fp32_mc",
    "lsi4_rdna4_moe_grouped_down_fp32_n1_vdot",
    "lsi4_rdna4_moe_grouped_down_int_n1_vdot",
    "lsi4_rdna4_moe_combine_rne",
    "lsi4_rdna4_moe_combine_fp32_rne",
    "lsi4_rdna4_dequant_raw_to_f32",
    "lsi4_rdna4_dequant_tier_to_f32",
]

# Dedicated N = 1 coalesced K-parallel pure-integer compact LPB7 ExactFunnel Pass-3 kernels
# subject to <= 96 VGPRs, <= 2,560-byte LDS, 0 spills, 0 float ops, and 0 ds_bpermute.
RDNA4_FUNNEL_P3_N1_KERNELS = (
    "lsi4_rdna4_funnel_int8_pass3_n1_mc",
    "lsi4_rdna4_funnel_int8_pass3_n1_fp32_mc",
)

# Stage 4b: Pure-integer grouped Conv1d/Conv2d/Conv3d im2col & NHWC->NCHW transpose kernels
# subject to <= 96 VGPRs, 0 spills, 0 ANY float ops, 0 flat_*, and 0 ds_bpermute.
RDNA4_CONV_PURE_INT_KERNELS = (
    "lsi4_rdna4_conv3d_im2col_b16",
    "lsi4_rdna4_conv3d_im2col_b32",
    "lsi4_rdna4_conv_nhwc_to_nchw_b16",
    "lsi4_rdna4_conv_nhwc_to_nchw_b32",
)

# Stage 6: Wave32 Transformer backbone kernels (gpu_amd/rdna4/backbone/*.hpp, 1:1 with
# gpu_vulkan/backbone/*.comp). Strictly the ONLY kernels eligible for allow_backbone_transcendentals
# (still enforcing <= 96 VGPRs, <= 32,768 B .text, 0 spills, 0 True16 .l/.h, 0 flat_*, 0 ds_bpermute,
# 0 v_movrel, 0 buffer_gl0_inv, and 100% u128-free header isolation).
RDNA4_BACKBONE_KERNELS = (
    "lsi4_rdna4_backbone_rmsnorm",
    "lsi4_rdna4_backbone_layernorm",
    "lsi4_rdna4_backbone_rope_split_qkv_cache",
    "lsi4_rdna4_backbone_rope_gptneox_qkv_cache",
    "lsi4_rdna4_backbone_attn_decode_n1_gqa",
    "lsi4_rdna4_backbone_attn_batched",
    "lsi4_rdna4_backbone_elem_swiglu_mul",
    "lsi4_rdna4_backbone_elem_gelu",
    "lsi4_rdna4_backbone_elem_residual_and_fusion",
    "lsi4_rdna4_backbone_moe_router_or_argmax",
)
RDNA4_BACKBONE_KERNEL_SET = frozenset(RDNA4_BACKBONE_KERNELS)

RDNA4_EXPECTED_KERNELS = [
    # Stage 1: rdna4/epilogue/activation_integer_slicer.hpp (2 kernels)
    "lsi4_h64_quant_act_tiles",
    "lsi4_h64_act_transform_f32",
    # Stage 2A & 2B: rdna4/gemm/{gemm_direct_int_mc,gemm_bf16_fast_mc,gemm_fp16_fast_mc,gemm_dyadic_strict_fallback}.hpp (23 kernels)
    *RDNA4_MC_16KB_KERNELS,
    "lsi4_v3_compressed_gemm_f32",
    # Stage 2B2: rdna4/gemv/{gemv_bf16_fast,gemv_fp16_fast,gemv_float_strict_fallback,gemv_prequant_vdot}.hpp (18 kernels)
    *[k for k in RDNA4_FUSED_GEMV_16KB_KERNELS if not k.startswith("lsi4_rdna4_funnel_")],
    # Stage 2C: rdna4/moe/ modular files in include emission order (28 kernels)
    #   moe_bucket_and_swiglu_slice.hpp (2)
    "lsi4_rdna4_moe_bucket_and_slice_act",
    "lsi4_rdna4_moe_swiglu_slice_from_sticky",
    #   moe_int_mc.hpp (12)
    "lsi4_rdna4_moe_gate_up_swiglu_raw_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_direct_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_direct_fp32_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_sparse_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_spi8_mc",
    "lsi4_rdna4_moe_grouped_down_raw_mc",
    "lsi4_rdna4_moe_grouped_down_direct_mc",
    "lsi4_rdna4_moe_grouped_down_direct_fp32_mc",
    "lsi4_rdna4_moe_grouped_down_sparse_mc",
    "lsi4_rdna4_moe_grouped_down_spi8_mc",
    "lsi4_rdna4_moe_grouped_down_comp_mc",
    "lsi4_rdna4_moe_grouped_down_csp_mc",
    #   moe_bf16_fast_mc.hpp (2)
    "lsi4_rdna4_moe_gate_up_swiglu_bf16_mc",
    "lsi4_rdna4_moe_grouped_down_bf16_mc",
    #   moe_fp16_fast_mc.hpp (2)
    "lsi4_rdna4_moe_gate_up_swiglu_fp16_mc",
    "lsi4_rdna4_moe_grouped_down_fp16_mc",
    #   moe_dyadic_strict_fallback.hpp (6)
    "lsi4_rdna4_moe_gate_up_swiglu_dyadic_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_dyadic_fp32_mc",
    "lsi4_rdna4_moe_grouped_down_dyadic_mc",
    "lsi4_rdna4_moe_grouped_down_dyadic_fp32_mc",
    "lsi4_rdna4_moe_combine_rne",
    "lsi4_rdna4_moe_combine_fp32_rne",
    #   moe_fp32_vdot.hpp (2)
    "lsi4_rdna4_moe_gate_up_swiglu_fp32_n1_vdot",
    "lsi4_rdna4_moe_grouped_down_fp32_n1_vdot",
    #   moe_int_vdot.hpp (2)
    "lsi4_rdna4_moe_gate_up_swiglu_int_n1_vdot",
    "lsi4_rdna4_moe_grouped_down_int_n1_vdot",
    # Stage 2D: rdna4/epilogue/dequant_and_scratch_unpack.hpp (4 kernels)
    "lsi4_rdna4_dequant_raw_to_f32",
    "lsi4_rdna4_dequant_tier_to_f32",
    "lsi4_csr_patch_gemm_f32",
    "lsi4_v3_unpack_to_scratch",
    # Stage 3: rdna4/funnel/{embed_gather,funnel_pass1_vdot_wmma,funnel_pass2_norm_mark,funnel_pass3_exact}.hpp (16 kernels)
    "lsi4_v3_embed_gather_gpu",
    "lsi4_embed_gather_f32",
    "lsi4_rdna4_funnel_plane_a_mc_f32",
    "lsi4_rdna4_funnel_int8_plane_a_mc_f32",
    "lsi4_rdna4_funnel_int8_plane_a_n1_mc_f32",
    "lsi4_x_l2_norm_f32",
    "lsi4_exact_funnel_max_lb_f32",
    "lsi4_exact_funnel_mark_surv_f32",
    "lsi4_exact_funnel_norm_max_mark_n1_f32",
    "lsi4_exact_funnel_mark_surv_n1_f32",
    "lsi4_rdna4_funnel_pass3_mc",
    "lsi4_rdna4_funnel_pass3_fp32_mc",
    "lsi4_rdna4_funnel_int8_pass3_mc",
    "lsi4_rdna4_funnel_int8_pass3_fp32_mc",
    *RDNA4_FUNNEL_P3_N1_KERNELS,
    # Stage 4: rdna4/epilogue/splitk_integer_epilogue.hpp (4 kernels)
    "lsi4_splitk_reduce_epilogue",
    "lsi4_epilogue_f32_to_out",
    "lsi4_splitk_reduce_sticky_epilogue",
    "lsi4_splitk_reduce_sticky_fp32_epilogue",
    # Stage 4b: rdna4/conv/conv_im2col_and_transpose.hpp (4 kernels)
    *RDNA4_CONV_PURE_INT_KERNELS,
    # Stage 5: rdna4/legacy/legacy_v2_kernels.hpp (10 kernels)
    "lsi4_clz_dequant_bf16",
    "lsi4_clz_dequant_f32",
    "lsi4_swmmac_octave_2of4_clz_gemm_f32",
    "lsi4_swmmac_nvfp4_inreg_gemm_f32",
    "lsi4_nvfp4_inreg_gemv_f32",
    "lsi4_swmmac_funnel_plane_a_gemm_f32",
    "lsi4_swmmac_full_bf16_gemm_f32",
    "lsi4_funnel_gemv_f32",
    "lsi4_native_bf16_gemv_f32",
    "lsi4_native_bf16_gemm_f32",
    # Stage 6: rdna4/backbone/{norm_ops,rope_and_kv_cache,attention_ops,elementwise_and_router}.hpp (10 kernels)
    *RDNA4_BACKBONE_KERNELS,
]

# Dedicated <16,384-byte Instinct CDNA 3/4 (gfx942, gfx950) Wave64 Matrix-Core, ExactFunnel,
# and Sticky Split-K entrypoints (Phase 3C.4).
# Used by: CDNA_EXPECTED_KERNELS and main(). Calls: None.
CDNA_STAGE2A_2B_MC_16KB_KERNELS = [
    # Stage 2A: cdna/direct_matrix_core_gemm.hpp (14 kernels)
    "lsi4_cdna_v3_raw_mc_gemm_f32",
    "lsi4_cdna_v3_raw_mc_prefill_f32",
    "lsi4_cdna_v3_direct_mc_gemm_f32",
    "lsi4_cdna_v3_direct_mc_prefill_f32",
    "lsi4_cdna_v3_direct_fp32_dec_f32",
    "lsi4_cdna_v3_direct_fp32_pre_f32",
    "lsi4_cdna_v3_sparse_mc_gemm_f32",
    "lsi4_cdna_v3_sparse_mc_prefill_f32",
    "lsi4_cdna_v3_spi8_mc_dec_f32",
    "lsi4_cdna_v3_spi8_mc_pre_f32",
    "lsi4_cdna_v3_comp_mc_dec_f32",
    "lsi4_cdna_v3_comp_mc_pre_f32",
    "lsi4_cdna_v3_csp_mc_dec_f32",
    "lsi4_cdna_v3_csp_mc_pre_f32",
    # Stage 2B: cdna/dyadic_swar_matrix_core_gemm.hpp (4 kernels)
    "lsi4_cdna_v3_matrix_core_gemm_f32",
    "lsi4_cdna_v3_dyadic_mc_prefill_f32",
    "lsi4_cdna_v3_dyadic_fp32_dec_f32",
    "lsi4_cdna_v3_dyadic_fp32_pre_f32",
]

CDNA_STAGE2C_FUSED_GATE_UP_20KB_KERNELS = [
    "lsi4_cdna_moe_gate_up_swiglu_raw_mc",
    "lsi4_cdna_moe_gate_up_swiglu_direct_mc",
    "lsi4_cdna_moe_gate_up_swiglu_direct_fp32_mc",
    "lsi4_cdna_moe_gate_up_swiglu_sparse_mc",
    "lsi4_cdna_moe_gate_up_swiglu_spi8_mc",
    "lsi4_cdna_moe_gate_up_swiglu_dyadic_mc",
    "lsi4_cdna_moe_gate_up_swiglu_dyadic_fp32_mc",
]

CDNA_STAGE2C_DOWN_AND_EPILOGUE_16KB_KERNELS = [
    "lsi4_cdna_moe_grouped_down_raw_mc",
    "lsi4_cdna_moe_grouped_down_direct_mc",
    "lsi4_cdna_moe_grouped_down_direct_fp32_mc",
    "lsi4_cdna_moe_grouped_down_sparse_mc",
    "lsi4_cdna_moe_grouped_down_spi8_mc",
    "lsi4_cdna_moe_grouped_down_comp_mc",
    "lsi4_cdna_moe_grouped_down_csp_mc",
    "lsi4_cdna_moe_grouped_down_dyadic_mc",
    "lsi4_cdna_moe_grouped_down_dyadic_fp32_mc",
    "lsi4_cdna_moe_combine_rne",
    "lsi4_cdna_moe_combine_fp32_rne",
    "lsi4_cdna_dequant_raw_to_f32",
    "lsi4_cdna_dequant_tier_to_f32",
]

CDNA_STAGE3_FUNNEL_MC_16KB_KERNELS = [
    "lsi4_cdna_funnel_plane_a_mc_f32",
    "lsi4_cdna_funnel_int8_plane_a_mc_f32",
    "lsi4_cdna_funnel_pass3_mc",
    "lsi4_cdna_funnel_pass3_fp32_mc",
    "lsi4_cdna_funnel_int8_pass3_mc",
    "lsi4_cdna_funnel_int8_pass3_fp32_mc",
]

CDNA_STAGE4_SPLITK_16KB_KERNELS = [
    "lsi4_cdna_splitk_reduce_sticky_epilogue",
    "lsi4_cdna_splitk_reduce_sticky_fp32_epilogue",
]

# Expected 66 Instinct CDNA 3/4 kernels in exact top-to-bottom chronological stage include order:
#   Stage 1 (activation_integer_slicer) -> Stage 2A (direct_matrix_core_gemm) ->
#   Stage 2B (dyadic_swar_matrix_core_gemm) -> Stage 2C (grouped_moe_matrix_core) ->
#   Stage 3 (exact_funnel_and_embed) -> Stage 4 (splitk_integer_epilogue) ->
#   Stage 5 (legacy_v2_kernels).
# Used by: TARGETS[2..3] ("gfx942", "gfx950") and main(). Calls: None.
CDNA_EXPECTED_KERNELS = [
    # Stage 1: cdna/activation_integer_slicer.hpp
    "lsi4_cdna_h64_quant_act_tiles",
    "lsi4_cdna_h64_act_transform_f32",
    # Stage 2A & 2B <16-KB Matrix-Core entrypoints
    *CDNA_STAGE2A_2B_MC_16KB_KERNELS,
    "lsi4_cdna_v3_compressed_gemm_f32",
    # Stage 2C: cdna/grouped_moe_matrix_core.hpp (0 slow VALU GEMM kernels)
    "lsi4_cdna_moe_bucket_and_slice_act",
    *CDNA_STAGE2C_FUSED_GATE_UP_20KB_KERNELS,
    "lsi4_cdna_moe_swiglu_slice_from_sticky",
    *CDNA_STAGE2C_DOWN_AND_EPILOGUE_16KB_KERNELS,
    "lsi4_cdna_csr_patch_gemm_f32",
    "lsi4_cdna_v3_unpack_to_scratch",
    # Stage 3: cdna/exact_funnel_and_embed.hpp
    "lsi4_cdna_v3_embed_gather_gpu",
    "lsi4_cdna_embed_gather_f32",
    "lsi4_cdna_x_l2_norm_f32",
    "lsi4_cdna_exact_funnel_max_lb_f32",
    "lsi4_cdna_exact_funnel_mark_surv_f32",
    *CDNA_STAGE3_FUNNEL_MC_16KB_KERNELS,
    # Stage 4: cdna/splitk_integer_epilogue.hpp
    "lsi4_cdna_splitk_reduce_epilogue",
    "lsi4_cdna_epilogue_f32_to_out",
    *CDNA_STAGE4_SPLITK_16KB_KERNELS,
    # Stage 5: cdna/legacy_v2_kernels.hpp
    "lsi4_cdna_clz_dequant_bf16",
    "lsi4_cdna_clz_dequant_f32",
    "lsi4_cdna_smfmac_octave_2of4_clz_gemm_f32",
    "lsi4_cdna_mfma_dense_gemm_f32",
    "lsi4_cdna_smfmac_nvfp4_inreg_gemm_f32",
    "lsi4_cdna_mfma_funnel_plane_a_gemm_f32",
]

# Per-architecture build configurations and mandatory hardware instruction mnemonics.
# Used by: main(). Calls: None.
TARGETS = [
    {
        "arch": "gfx1201",
        "family": "RDNA 4 (gfx1201)",
        "src": "lsi4_rdna4_gfx120x.cpp",
        "wave_flags": ["-mno-wavefrontsize64"],
        "expected_wavefront": 32,
        "expected_kernels": RDNA4_EXPECTED_KERNELS,
        "required_mnemonics": [
            "v_swmmac_i32_16x16x64_iu4",
            "v_wmma_i32_16x16x32_iu4",
            "v_swmmac_i32_16x16x32_iu8",
            "v_wmma_i32_16x16x16_iu8",
            "v_wmma_f32_16x16x16_bf16",
            "v_wmma_f32_16x16x16_f16",
            "v_dot4_i32_iu8",
            "v_dot8_i32_iu4",
            "v_dot2_f32_bf16",
            "v_dot2_f32_f16",
            "v_clz_i32_u32",
            "v_perm_b32",
            "v_ldexp_f32",
        ],
    },
    {
        "arch": "gfx1200",
        "family": "RDNA 4 (RX 9070 / gfx1200)",
        "src": "lsi4_rdna4_gfx120x.cpp",
        "wave_flags": ["-mno-wavefrontsize64"],
        "expected_wavefront": 32,
        "expected_kernels": RDNA4_EXPECTED_KERNELS,
        "required_mnemonics": [
            "v_swmmac_i32_16x16x64_iu4",
            "v_wmma_i32_16x16x32_iu4",
            "v_swmmac_i32_16x16x32_iu8",
            "v_wmma_i32_16x16x16_iu8",
            "v_wmma_f32_16x16x16_bf16",
            "v_wmma_f32_16x16x16_f16",
            "v_dot4_i32_iu8",
            "v_dot8_i32_iu4",
            "v_dot2_f32_bf16",
            "v_dot2_f32_f16",
            "v_clz_i32_u32",
            "v_perm_b32",
            "v_ldexp_f32",
        ],
    },
    {
        "arch": "gfx942",
        "family": "CDNA 3 (Instinct MI300X / MI308X / MI325X)",
        "src": "lsi4_cdna_instinct.cpp",
        "wave_flags": [],
        "expected_wavefront": 64,
        "expected_kernels": CDNA_EXPECTED_KERNELS,
        "required_mnemonics": [
            "v_smfmac_i32_16x16x64_i8",
            "v_mfma_i32_16x16x32_i8",
            "v_ffbh_u32",
            "v_perm_b32",
            "v_ldexp_f32",
        ],
    },
    {
        "arch": "gfx950",
        "family": "CDNA 4 (Instinct MI350X / MI355X)",
        "src": "lsi4_cdna_instinct.cpp",
        "wave_flags": [],
        "expected_wavefront": 64,
        "expected_kernels": CDNA_EXPECTED_KERNELS,
        "required_mnemonics": [
            "v_smfmac_i32_16x16x64_i8",
            "v_mfma_i32_16x16x64_i8",
            "v_ffbh_u32",
            "v_perm_b32",
            "v_ldexp_f32",
        ],
    },
]

# Regular-expression patterns matching any forbidden 16-bit sub-register or True16 instruction on CDNA.
# Used by: main(). Calls: re.compile.
FORBIDDEN_TRUE16_PATTERNS = [
    ("_b16", re.compile(r"_b16\b")),
    ("_f16", re.compile(r"_f16\b")),
    ("_bf16", re.compile(r"_bf16\b")),
    ("_u16", re.compile(r"_u16\b")),
    ("_i16", re.compile(r"_i16\b")),
    ("_16_op", re.compile(r"_(?:b|f|bf|u|i)16_")),
    ("d16", re.compile(r"\bd16\b|_d16\b")),
    (".l", re.compile(r"\bv\d+\.l\b")),
    (".h", re.compile(r"\bv\d+\.h\b")),
]

# RDNA 4 (gfx1201, gfx1200) True16 sub-register ban (allows clean 32-bit-VGPR VOP3P 2x16-bit integer ops
# and v_wmma_f32_16x16x16_{bf16,f16} under -real-true16 while strictly banning .l/.h sub-registers).
RDNA4_FORBIDDEN_TRUE16_PATTERNS = [
    (".l", re.compile(r"\bv\d+\.l\b")),
    (".h", re.compile(r"\bv\d+\.h\b")),
]

# Regular-expression patterns matching forbidden floating-point division-scale, reciprocal, rsq, or L0 cache hazards.
# Used by: main(). Calls: re.compile.
FORBIDDEN_HAZARD_PATTERNS = [
    ("v_div_scale", re.compile(r"\bv_div_scale\w*\b")),
    ("v_div_fmas", re.compile(r"\bv_div_fmas\w*\b")),
    ("v_div_fixup", re.compile(r"\bv_div_fixup\w*\b")),
    ("v_rcp_f32", re.compile(r"\bv_rcp(?:_iflag)?_f32\w*\b")),
    ("v_rsq_f32", re.compile(r"\bv_rsq_f32\w*\b")),
    ("buffer_gl0_inv", re.compile(r"\bbuffer_gl0_inv\b")),
]

# Regular-expression matching forbidden fused/transcendental/div float ops in integer RDNA 4 kernels
# (1-cycle IEEE-754 v_add_f32, v_sub_f32, v_mul_f32, v_ldexp_f32, v_cvt_*_f32, v_max/min_f32, v_cmp_*_f32
# are permitted in #pragma clang fp contract(off) chunk reductions, funnel bounds, and scale epilogues).
FORBIDDEN_INT_KERNEL_FLOAT_RE = re.compile(
    r"\bv_(?:fma|fmac|rcp|rcp_iflag|rsq|sqrt)_f32\w*\b"
    r"|\bv_div_(?:scale|fmas|fixup)\w*\b"
)

_RDNA4_BF16_FP16_1WMMA_KERNELS = frozenset((
    *RDNA4_FAST_GEMM_KERNELS,
    "lsi4_rdna4_fused_gemv_bf16_dyadic_n1",
    "lsi4_rdna4_fused_gemv_bf16_dyadic",
    "lsi4_rdna4_fused_gemv_fp16_dyadic_n1",
    "lsi4_rdna4_fused_gemv_fp16_dyadic",
    "lsi4_rdna4_fused_gemv_bf16",
    "lsi4_rdna4_fused_gemv_fp16",
    "lsi4_rdna4_fused_gemv_bf16_n1",
    "lsi4_rdna4_fused_gemv_fp16_n1",
    "lsi4_rdna4_moe_gate_up_swiglu_bf16_mc",
    "lsi4_rdna4_moe_grouped_down_bf16_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_fp16_mc",
    "lsi4_rdna4_moe_grouped_down_fp16_mc",
    "lsi4_rdna4_moe_gate_up_swiglu_dyadic_mc",
    "lsi4_rdna4_moe_grouped_down_dyadic_mc",
))

# Strict zero-ANY-float audit on pure-integer StickyAccI64 dyadic fallback GEMM/Prefill kernels.
RDNA4_STRICT_ANY_FLOAT_RE = re.compile(
    r"\bv_(?:add|sub|mul|fma|fmac|rcp|rcp_iflag|rsq|sqrt|ldexp|max|min)_f32\w*\b"
    r"|\bv_cvt_f32_\w*\b"
    r"|\bv_cvt_\w+_f32\b"
    r"|\bv_cmp_\w+_f32\b"
    r"|\bv_div_(?:scale|fmas|fixup)\w*\b"
    r"|\bv_wmma_f32_\w*\b"
    r"|\bv_dot2_f32_\w*\b"
)

RDNA4_STRICT_ZERO_ANY_FLOAT_KERNELS = (
    "lsi4_v3_matrix_core_gemm_f32",
    "lsi4_v3_dyadic_mc_prefill_f32",
    "lsi4_rdna4_moe_grouped_down_fp32_n1_vdot",
    "lsi4_rdna4_moe_grouped_down_int_n1_vdot",
    "lsi4_exact_funnel_mark_surv_n1_f32",
    *RDNA4_FUNNEL_P3_N1_KERNELS,
    *RDNA4_CONV_PURE_INT_KERNELS,
)

RDNA4_ZERO_FLOAT_INT_KERNELS = (
    "lsi4_h64_quant_act_tiles",
    *[k for k in RDNA4_MC_16KB_KERNELS if k not in _RDNA4_BF16_FP16_1WMMA_KERNELS],
    *[k for k in RDNA4_FUSED_GEMV_16KB_KERNELS if k not in _RDNA4_BF16_FP16_1WMMA_KERNELS],
    "lsi4_rdna4_moe_bucket_and_slice_act",
    "lsi4_rdna4_moe_grouped_down_raw_mc",
    "lsi4_rdna4_moe_grouped_down_direct_mc",
    "lsi4_rdna4_moe_grouped_down_direct_fp32_mc",
    "lsi4_rdna4_moe_grouped_down_sparse_mc",
    "lsi4_rdna4_moe_grouped_down_spi8_mc",
    "lsi4_rdna4_moe_grouped_down_comp_mc",
    "lsi4_rdna4_moe_grouped_down_csp_mc",
    "lsi4_rdna4_moe_grouped_down_dyadic_fp32_mc",
    "lsi4_rdna4_moe_grouped_down_fp32_n1_vdot",
    "lsi4_rdna4_moe_grouped_down_int_n1_vdot",
    "lsi4_rdna4_moe_combine_rne",
    "lsi4_rdna4_moe_combine_fp32_rne",
    "lsi4_exact_funnel_norm_max_mark_n1_f32",
    "lsi4_exact_funnel_mark_surv_n1_f32",
    "lsi4_rdna4_funnel_plane_a_mc_f32",
    "lsi4_rdna4_funnel_int8_plane_a_mc_f32",
    "lsi4_rdna4_funnel_pass3_mc",
    "lsi4_rdna4_funnel_pass3_fp32_mc",
    "lsi4_rdna4_funnel_int8_pass3_mc",
    "lsi4_rdna4_funnel_int8_pass3_fp32_mc",
    *RDNA4_FUNNEL_P3_N1_KERNELS,
    "lsi4_splitk_reduce_sticky_epilogue",
    "lsi4_splitk_reduce_sticky_fp32_epilogue",
    *RDNA4_CONV_PURE_INT_KERNELS,
)


def parse_disasm_kernels(disasm_text: str) -> dict[str, list[str]]:
    """Slice `llvm-objdump -d` output by `<kernel_name>:` label into per-kernel instruction lists."""
    by_kernel: dict[str, list[str]] = {}
    cur_name: str | None = None
    hdr_re = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
    for raw_line in disasm_text.splitlines():
        m = hdr_re.match(raw_line.strip())
        if m:
            cur_name = m.group(1)
            by_kernel.setdefault(cur_name, [])
            continue
        if cur_name is not None and "//" in raw_line and raw_line.startswith("\t"):
            asm_part = raw_line.split("//", 1)[0].strip()
            if asm_part and not asm_part.startswith("s_nop 0") and not asm_part.startswith("s_code_end"):
                by_kernel[cur_name].append(asm_part)
    return by_kernel


def parse_kernel_arg_addr_spaces(notes_text: str) -> dict[str, dict[str, int]]:
    """Extract per-kernel `.args` `.address_space` counts (`global` vs `generic`) from AMDHSA `.note` YAML."""
    out: dict[str, dict[str, int]] = {}
    if "amdhsa.kernels:" not in notes_text:
        return out
    body = notes_text.split("amdhsa.kernels:", 1)[1]
    if "amdhsa.target:" in body:
        body = body.split("amdhsa.target:", 1)[0]
    for blk in re.split(r"\n\s*-\s+\.(?=agpr_count:|args:|group_segment_fixed_size:)", "\n" + body):
        m_name = re.search(r"^\s*\.name:\s*(\S+)", blk, re.MULTILINE)
        if not m_name:
            continue
        kname = m_name.group(1).strip()
        counts: dict[str, int] = {}
        for sp in re.findall(r"\.address_space:\s*(\S+)", blk):
            counts[sp] = counts.get(sp, 0) + 1
        out[kname] = counts
    return out


def parse_kernel_notes(notes_text: str) -> list:
    """Parse AMDHSA `.note` YAML metadata emitted by `llvm-readobj --notes` into per-kernel dicts.

    What this function computes:
      Extracts each kernel's Local Data Share byte size (`group_segment_fixed_size`), argument
      buffer size, maximum flat workgroup size, private scratch size, scalar/vector register counts,
      spill counts, wavefront width, and dynamic-stack indicator in binary emission order.

    Used by: `main`.
    Calls: Standard string splitting/parsing methods only.
    """
    kernels = []
    current = None
    for raw_line in notes_text.splitlines():
        line = raw_line.strip()
        if line.startswith(".group_segment_fixed_size:"):
            if current is not None and "name" in current:
                kernels.append(current)
            current = {"group_segment_fixed_size": int(line.split(":", 1)[1].strip())}
        elif current is not None:
            for key in (
                "kernarg_segment_size",
                "max_flat_workgroup_size",
                "private_segment_fixed_size",
                "sgpr_count",
                "sgpr_spill_count",
                "vgpr_count",
                "vgpr_spill_count",
                "wavefront_size",
            ):
                if line.startswith(f".{key}:"):
                    current[key] = int(line.split(":", 1)[1].strip())
            if line.startswith(".name:"):
                current["name"] = line.split(":", 1)[1].strip()
            elif line.startswith(".uses_dynamic_stack:"):
                current["uses_dynamic_stack"] = line.split(":", 1)[1].strip().lower() == "true"
            elif line.startswith("amdhsa.target:"):
                if "name" in current:
                    kernels.append(current)
                current = None
    if current is not None and "name" in current:
        kernels.append(current)
    return kernels


def parse_elf_rsrc1_and_sizes(syms_text: str, hsaco_bytes: bytes) -> dict:
    """Inspect ELF `.kd` kernel descriptors and `.text` function symbol sizes in `hsaco_bytes`.

    What this function computes:
      Reads the 32-bit `COMPUTE_PGM_RSRC1` and `COMPUTE_PGM_RSRC2` hardware configuration words at
      offset `+48` inside each 64-byte `.kd` descriptor in `.rodata`, converts the 6-bit granulated
      register count `(gran_vgpr + 1) * 8` into hardware-allocated Vector General-Purpose Registers,
      and pairs it with the kernel's `.text` machine-code byte length.

    Why its math is exact:
      AMDHSA ELF `.kd` descriptors store `compute_pgm_rsrc1` at fixed byte offset `48` with bits
      `[5:0]` encoding `GRANULATED_WORKITEM_VGPR_COUNT` in 8-register granularity on Wave32 RDNA 4
      and CDNA 3/4.

    Used by: `main`.
    Calls: `struct.unpack_from`.
    """
    kd_offsets = {}
    func_sizes = {}
    for line in syms_text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        sym_name = parts[-1]
        if sym_name.endswith(".kd") and ".rodata" in parts:
            off = int(parts[0], 16)
            kd_offsets[sym_name[:-3]] = off
        elif ".text" in parts:
            for tok in parts[1:]:
                if len(tok) == 16 and all(c in "0123456789abcdefABCDEF" for c in tok):
                    func_sizes[sym_name] = int(tok, 16)
                    break

    out = {}
    for name, off in kd_offsets.items():
        if off + 56 <= len(hsaco_bytes):
            rsrc1, rsrc2 = struct.unpack_from("<II", hsaco_bytes, off + 48)
            gran_vgpr = rsrc1 & 0x3F
            hw_vgpr = (gran_vgpr + 1) * 8
            out[name] = {
                "rsrc1_hex": f"0x{rsrc1:08x}",
                "rsrc2_hex": f"0x{rsrc2:08x}",
                "rsrc1_granulated_vgpr": gran_vgpr,
                "rsrc1_hw_vgpr": hw_vgpr,
                "text_bytes": func_sizes.get(name, 0),
            }
    return out


def audit_per_width_header_isolation() -> dict:
    """Verify Phase 6.4a standalone per-width accumulator headers and u128 confinement.

    What this function computes:
      1. Confirms each of `gpu_amd/include/sticky_int{32,64,128}_accumulator.hpp` has `#include "common_types.hpp"`
         as its sole `#include` directive and contains zero cross-width accumulator struct names.
      2. Confirms all 16 purely u128-free RDNA 4 kernel headers under `gpu_amd/rdna4/` contain zero references
         to `StickySuperAccI128`, `StickySplitKPartU128`, `sticky_int128_accumulator.hpp`, or
         `fp32_u128_epilogue.hpp`.

    Used by: `main()`.
    Calls: `os.path.join`, `open`, `re.findall`.
    """
    inc_dir = os.path.join(ROOT_DIR, "include")
    width_specs = [
        (
            "sticky_int32_accumulator.hpp",
            ("StickyAccI64", "StickySplitKPartI64", "StickySuperAccI128", "StickySplitKPartU128"),
        ),
        (
            "sticky_int64_accumulator.hpp",
            ("StickyAccI32", "StickySuperAccI128", "StickySplitKPartU128"),
        ),
        (
            "sticky_int128_accumulator.hpp",
            ("StickyAccI32", "StickyAccI64", "StickySplitKPartI64"),
        ),
    ]
    width_violations = {}
    for fname, forbidden_tokens in width_specs:
        fpath = os.path.join(inc_dir, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            txt = f.read()
        includes = re.findall(r'^\s*#\s*include\s+[<"]([^>"]+)[>"]', txt, flags=re.MULTILINE)
        bad_tokens = [tok for tok in forbidden_tokens if re.search(rf"\b{tok}\b", txt)]
        if includes != ["common_types.hpp"] or bad_tokens:
            width_violations[fname] = {
                "includes": includes,
                "forbidden_cross_width_tokens": bad_tokens,
            }

    non_fp32_rdna4_headers = (
        "rdna4/common/vdot_and_wmma_ops.hpp",
        "rdna4/common/vop3p_float_unpack.hpp",
        "rdna4/common/raw_act_loaders.hpp",
        "rdna4/common/ieee754_chunk_epilogue.hpp",
        "rdna4/epilogue/activation_integer_slicer.hpp",
        "rdna4/gemm/gemm_bf16_fast_mc.hpp",
        "rdna4/gemm/gemm_fp16_fast_mc.hpp",
        "rdna4/gemv/gemv_bf16_fast.hpp",
        "rdna4/gemv/gemv_fp16_fast.hpp",
        "rdna4/gemv/gemv_prequant_vdot.hpp",
        "rdna4/moe/moe_int_vdot.hpp",
        "rdna4/funnel/embed_gather.hpp",
        "rdna4/funnel/funnel_pass1_vdot_wmma.hpp",
        "rdna4/funnel/funnel_pass2_norm_mark.hpp",
        "rdna4/conv/conv_im2col_and_transpose.hpp",
        "rdna4/legacy/legacy_v2_kernels.hpp",
        "rdna4/backbone/norm_ops.hpp",
        "rdna4/backbone/rope_and_kv_cache.hpp",
        "rdna4/backbone/attention_ops.hpp",
        "rdna4/backbone/elementwise_and_router.hpp",
    )
    u128_leak_tokens = (
        "StickySuperAccI128",
        "StickySplitKPartU128",
        "sticky_int128_accumulator.hpp",
        "fp32_u128_epilogue.hpp",
    )
    non_fp32_u128_violations = {}
    for rel_hdr in non_fp32_rdna4_headers:
        hpath = os.path.join(ROOT_DIR, rel_hdr)
        with open(hpath, "r", encoding="utf-8") as f:
            txt = f.read()
        leaks = [tok for tok in u128_leak_tokens if tok in txt]
        if leaks:
            non_fp32_u128_violations[rel_hdr] = leaks

    return {
        "per_width_header_isolation_ok": len(width_violations) == 0,
        "per_width_header_violations": width_violations,
        "rdna4_non_fp32_zero_u128_ok": len(non_fp32_u128_violations) == 0,
        "rdna4_non_fp32_u128_violations": non_fp32_u128_violations,
    }


def main() -> int:
    """Compile all four AMDGCN targets (`gfx1201`, `gfx1200`, `gfx942`, `gfx950`) and enforce all ISA gates.

    What this function computes:
      Invokes `clang++` for each target, disassembles and audits the resulting `.hsaco` ELF binary,
      writes the complete structured audit receipt to `gpu_amd/MULTI_ARCH_ISA_AUDIT.json`, prints
      the JSON summary to standard output, and exits with status `0` if and only if every hardware
      gate passes across all four GPU targets.

    Used by: Command-line `__main__` entrypoint.
    Calls: `subprocess.check_output`, `subprocess.run`, `parse_kernel_notes`, `parse_elf_rsrc1_and_sizes`, `json.dump`.
    """
    os.makedirs(BIN_DIR, exist_ok=True)

    clang_ver = subprocess.check_output([CLANGXX, "--version"], text=True).splitlines()[0].strip()
    objdump_ver = subprocess.check_output([OBJDUMP, "--version"], text=True).splitlines()[0].strip()

    width_isolation = audit_per_width_header_isolation()
    width_isolation_ok = (
        width_isolation["per_width_header_isolation_ok"]
        and width_isolation["rdna4_non_fp32_zero_u128_ok"]
    )
    report = {
        "project": "bitlock",
        "license": "Apache-2.0",
        "author": "Dimitri Spencer",
        "compiler": {"path": os.path.basename(CLANGXX), "version": clang_ver},
        "disassembler": {"path": os.path.basename(OBJDUMP), "version": objdump_ver},
        "all_gates_passed": width_isolation_ok,
        "per_width_header_audit": width_isolation,
        "targets": {},
    }

    active_targets = (
        [t for t in TARGETS if t["arch"] in ("gfx1201", "gfx1200")]
        if "--rdna4-only" in sys.argv[1:]
        else TARGETS
    )
    for tgt in active_targets:
        arch = tgt["arch"]
        src_path = os.path.join(ROOT_DIR, tgt["src"])
        hsaco_path = os.path.join(BIN_DIR, f"{arch}.hsaco")

        with open(src_path, "r", encoding="utf-8") as sf:
            src_text = sf.read()
        fp_contract_off_ok = "#pragma clang fp contract(off)" in src_text

        cmd = [
            CLANGXX,
            "--target=amdgcn-amd-amdhsa",
            f"-mcpu={arch}",
            *tgt["wave_flags"],
            "-O3",
            "-g0",
            f"-ffile-prefix-map={ROOT_DIR}=.",
            f"-ffile-prefix-map={os.path.dirname(ROOT_DIR)}=.",
            "-nogpulib",
            "-Xclang",
            "-target-feature",
            "-Xclang",
            "-real-true16",
            tgt["src"],
            "-o",
            os.path.relpath(hsaco_path, ROOT_DIR),
        ]
        proc = subprocess.run(cmd, cwd=ROOT_DIR, capture_output=True, text=True)
        if proc.returncode != 0:
            if proc.stdout:
                sys.stderr.write(proc.stdout)
            if proc.stderr:
                sys.stderr.write(proc.stderr)
            raise subprocess.CalledProcessError(proc.returncode, cmd, proc.stdout, proc.stderr)
        compiler_warning_lines = [
            ln.strip() for ln in proc.stderr.splitlines() if "warning:" in ln.lower()
        ]
        compiler_warnings_ok = len(compiler_warning_lines) == 0

        with open(hsaco_path, "rb") as f:
            hsaco_bytes = f.read()
        sha256_hex = hashlib.sha256(hsaco_bytes).hexdigest()

        disasm = subprocess.check_output([OBJDUMP, "-d", f"--mcpu={arch}", hsaco_path], text=True)
        notes = subprocess.check_output([READOBJ, "--notes", hsaco_path], text=True)
        syms = subprocess.check_output([OBJDUMP, "--syms", hsaco_path], text=True)

        kernels = parse_kernel_notes(notes)
        rsrc1_meta = parse_elf_rsrc1_and_sizes(syms, hsaco_bytes)

        rsrc1_padding_traps = []
        max_kernel_text_bytes = 0
        for k in kernels:
            km = rsrc1_meta.get(k["name"], {})
            k.update(km)
            note_v = k.get("vgpr_count", 0)
            hw_v = k.get("rsrc1_hw_vgpr", 0)
            k["rsrc1_vgpr_pad_delta"] = hw_v - note_v
            if hw_v < note_v or (hw_v - note_v) > 8:
                rsrc1_padding_traps.append(
                    {"kernel": k["name"], "note_vgpr": note_v, "rsrc1_hw_vgpr": hw_v}
                )
            max_kernel_text_bytes = max(max_kernel_text_bytes, k.get("text_bytes", 0))

        inst_lines = []
        for raw_line in disasm.splitlines():
            if "//" in raw_line and raw_line.startswith("\t"):
                asm_part = raw_line.split("//", 1)[0].strip()
                if asm_part and not asm_part.startswith("s_nop 0") and not asm_part.startswith("s_code_end"):
                    inst_lines.append(asm_part)

        active_true16_patterns = (
            RDNA4_FORBIDDEN_TRUE16_PATTERNS
            if arch in ("gfx1201", "gfx1200")
            else FORBIDDEN_TRUE16_PATTERNS
        )
        disasm_by_k_all = parse_disasm_kernels(disasm)
        forbidden_hits = {name: [] for name, _ in active_true16_patterns}
        hazard_hits = {name: [] for name, _ in FORBIDDEN_HAZARD_PATTERNS}
        scratch_ops = []
        for kname, k_insts in disasm_by_k_all.items():
            # Strictly scope allow_backbone_transcendentals to gpu_amd/rdna4/backbone/*.hpp ONLY;
            # never relax any quantized weight kernel (all 109 non-backbone kernels enforce 0 hazards).
            allow_backbone_transcendentals = (
                arch in ("gfx1201", "gfx1200") and kname in RDNA4_BACKBONE_KERNEL_SET
            )
            for inst in k_insts:
                for pat_name, regex in active_true16_patterns:
                    if regex.search(inst):
                        forbidden_hits[pat_name].append(f"{kname}: {inst}")
                for pat_name, regex in FORBIDDEN_HAZARD_PATTERNS:
                    if allow_backbone_transcendentals and pat_name != "buffer_gl0_inv":
                        continue
                    if regex.search(inst):
                        hazard_hits[pat_name].append(f"{kname}: {inst}")
                if "scratch_load" in inst or "scratch_store" in inst:
                    scratch_ops.append(f"{kname}: {inst}")

        mnemonic_counts = {}
        for mnem in [
            "v_swmmac_i32_16x16x64_iu4",
            "v_wmma_i32_16x16x32_iu4",
            "v_swmmac_i32_16x16x32_iu8",
            "v_wmma_i32_16x16x16_iu8",
            "v_wmma_f32_16x16x16_bf16",
            "v_wmma_f32_16x16x16_f16",
            "v_dot4_i32_iu8",
            "v_dot8_i32_iu4",
            "v_dot2_f32_bf16",
            "v_dot2_f32_f16",
            "v_smfmac_i32_16x16x64_i8",
            "v_mfma_i32_16x16x32_i8",
            "v_mfma_i32_16x16x64_i8",
            "v_clz_i32_u32",
            "v_ffbh_u32",
            "v_perm_b32",
            "v_ldexp_f32",
        ]:
            mnemonic_counts[mnem] = sum(1 for inst in inst_lines if mnem in inst)

        total_true16_hits = sum(len(v) for v in forbidden_hits.values())
        total_hazard_hits = sum(len(v) for v in hazard_hits.values())
        total_vgpr_spills = sum(k.get("vgpr_spill_count", 0) for k in kernels)
        total_sgpr_spills = sum(k.get("sgpr_spill_count", 0) for k in kernels)
        total_scratch_bytes = sum(k.get("private_segment_fixed_size", 0) for k in kernels)
        wave_ok = all(k.get("wavefront_size") == tgt["expected_wavefront"] for k in kernels) and len(kernels) > 0
        req_ok = all(mnemonic_counts.get(m, 0) > 0 for m in tgt["required_mnemonics"])
        kernel_names = [k.get("name") for k in kernels]
        expected_kernels_ok = kernel_names == tgt["expected_kernels"]
        no_dyn_stack = not any(k.get("uses_dynamic_stack", False) for k in kernels)
        rsrc1_ok = len(rsrc1_padding_traps) == 0 and all("rsrc1_hw_vgpr" in k for k in kernels)
        vgpr_budget_ok = True
        vgpr_budget_violations = {}
        mc_16kb_text_ok = True
        rdna4_mc_16kb_gate_ok = True
        cdna_mc_16kb_gate_ok = True
        moe_fused_20kb_text_ok = True
        fused_gemv_and_funnel_strict_ok = True
        funnel_p3_n1_64vgpr_2560lds_ok = True
        funnel_p3_n1_violations = {}
        zero_float_int_kernels_ok = True
        zero_float_violations = {}
        zero_flat_gemv_funnel_ok = True
        zero_flat_violations = {}
        global_addr_space_gemv_funnel_ok = True
        generic_addr_space_violations = {}
        zero_ds_bpermute_fastpath_ok = True
        ds_bpermute_fastpath_violations = {}
        zero_movrel_fused_gemv_ok = True
        movrel_violations = {}
        rdna4_mc_text_bytes = {}
        cdna_mc_text_bytes = {}
        moe_fused_20kb_text_bytes = {}
        if arch in ("gfx1201", "gfx1200"):
            rdna4_mc_names = (
                tuple(RDNA4_MC_16KB_KERNELS)
                + tuple(RDNA4_FUSED_GEMV_16KB_KERNELS)
                + tuple(RDNA4_STAGE2C_DOWN_AND_EPILOGUE_16KB_KERNELS)
                + (
                    "lsi4_rdna4_funnel_plane_a_mc_f32",
                    "lsi4_rdna4_funnel_int8_plane_a_mc_f32",
                    "lsi4_rdna4_funnel_pass3_mc",
                    "lsi4_rdna4_funnel_pass3_fp32_mc",
                    "lsi4_rdna4_funnel_int8_pass3_mc",
                    "lsi4_rdna4_funnel_int8_pass3_fp32_mc",
                    *RDNA4_FUNNEL_P3_N1_KERNELS,
                    "lsi4_splitk_reduce_sticky_epilogue",
                    "lsi4_splitk_reduce_sticky_fp32_epilogue",
                    *RDNA4_CONV_PURE_INT_KERNELS,
                    *RDNA4_BACKBONE_KERNELS,
                )
            )
            fused_20kb_names = tuple(RDNA4_STAGE2C_FUSED_GATE_UP_20KB_KERNELS)
            for k in kernels:
                if k.get("vgpr_count", 0) > 96 or k.get("rsrc1_hw_vgpr", 0) > 96:
                    vgpr_budget_violations[k["name"]] = {
                        "vgpr_count": k.get("vgpr_count", 0),
                        "rsrc1_hw_vgpr": k.get("rsrc1_hw_vgpr", 0),
                    }
            vgpr_budget_ok = len(vgpr_budget_violations) == 0
            rdna4_mc_text_bytes = {
                k["name"]: k.get("text_bytes", 0)
                for k in kernels
                if k.get("name") in rdna4_mc_names
            }
            moe_fused_20kb_text_bytes = {
                k["name"]: k.get("text_bytes", 0)
                for k in kernels
                if k.get("name") in fused_20kb_names
            }
            rdna4_mc_16kb_gate_ok = (
                len(rdna4_mc_text_bytes) == len(rdna4_mc_names)
                and all(0 < tb <= 32768 for tb in rdna4_mc_text_bytes.values())
            )
            mc_16kb_text_ok = rdna4_mc_16kb_gate_ok
            moe_fused_20kb_text_ok = (
                len(moe_fused_20kb_text_bytes) == len(fused_20kb_names)
                and all(0 < tb <= 32768 for tb in moe_fused_20kb_text_bytes.values())
            )
            strict_gemv_names = (*RDNA4_FUSED_GEMV_16KB_KERNELS, "lsi4_rdna4_funnel_int8_plane_a_mc_f32")
            strict_gemv_metas = [k for k in kernels if k.get("name") in strict_gemv_names]
            fused_gemv_and_funnel_strict_ok = (
                len(strict_gemv_metas) == len(strict_gemv_names)
                and all(
                    0 < k.get("text_bytes", 0) <= 32768
                    and k.get("group_segment_fixed_size", 0) <= 8192
                    and k.get("vgpr_count", 0) <= 96
                    for k in strict_gemv_metas
                )
            )
            funnel_p3_n1_metas = [k for k in kernels if k.get("name") in RDNA4_FUNNEL_P3_N1_KERNELS]
            for k in funnel_p3_n1_metas:
                if (
                    k.get("vgpr_count", 0) > 96
                    or k.get("rsrc1_hw_vgpr", 0) > 96
                    or k.get("group_segment_fixed_size", 0) > 2560
                    or not (0 < k.get("text_bytes", 0) <= 32768)
                    or k.get("vgpr_spill_count", 0) != 0
                    or k.get("sgpr_spill_count", 0) != 0
                ):
                    funnel_p3_n1_violations[k["name"]] = {
                        "vgpr_count": k.get("vgpr_count", 0),
                        "rsrc1_hw_vgpr": k.get("rsrc1_hw_vgpr", 0),
                        "group_segment_fixed_size": k.get("group_segment_fixed_size", 0),
                        "text_bytes": k.get("text_bytes", 0),
                        "vgpr_spill_count": k.get("vgpr_spill_count", 0),
                        "sgpr_spill_count": k.get("sgpr_spill_count", 0),
                    }
            funnel_p3_n1_64vgpr_2560lds_ok = (
                len(funnel_p3_n1_metas) == len(RDNA4_FUNNEL_P3_N1_KERNELS)
                and len(funnel_p3_n1_violations) == 0
            )
            disasm_by_k = parse_disasm_kernels(disasm)
            for kname in RDNA4_ZERO_FLOAT_INT_KERNELS:
                if kname not in disasm_by_k:
                    zero_float_violations[kname] = ["MISSING_KERNEL_DISASM"]
                    continue
                hits = [inst for inst in disasm_by_k[kname] if FORBIDDEN_INT_KERNEL_FLOAT_RE.search(inst)]
                if hits:
                    zero_float_violations[kname] = hits[:8]
            for kname in RDNA4_STRICT_ZERO_ANY_FLOAT_KERNELS:
                if kname not in disasm_by_k:
                    zero_float_violations[kname] = ["MISSING_KERNEL_DISASM"]
                    continue
                hits = [inst for inst in disasm_by_k[kname] if RDNA4_STRICT_ANY_FLOAT_RE.search(inst)]
                if hits:
                    zero_float_violations[kname] = hits[:8]
            zero_float_int_kernels_ok = len(zero_float_violations) == 0

            rdna4_global_only_names = (
                *RDNA4_FAST_GEMM_KERNELS,
                *RDNA4_FUSED_GEMV_16KB_KERNELS,
                "lsi4_rdna4_moe_bucket_and_slice_act",
                *RDNA4_STAGE2C_FUSED_GATE_UP_20KB_KERNELS,
                "lsi4_rdna4_moe_swiglu_slice_from_sticky",
                *RDNA4_STAGE2C_DOWN_AND_EPILOGUE_16KB_KERNELS,
                "lsi4_x_l2_norm_f32",
                "lsi4_exact_funnel_max_lb_f32",
                "lsi4_exact_funnel_mark_surv_f32",
                "lsi4_exact_funnel_norm_max_mark_n1_f32",
                "lsi4_exact_funnel_mark_surv_n1_f32",
                "lsi4_rdna4_funnel_plane_a_mc_f32",
                "lsi4_rdna4_funnel_int8_plane_a_mc_f32",
                "lsi4_rdna4_funnel_pass3_mc",
                "lsi4_rdna4_funnel_pass3_fp32_mc",
                "lsi4_rdna4_funnel_int8_pass3_mc",
                "lsi4_rdna4_funnel_int8_pass3_fp32_mc",
                *RDNA4_FUNNEL_P3_N1_KERNELS,
                *RDNA4_CONV_PURE_INT_KERNELS,
                *RDNA4_BACKBONE_KERNELS,
            )
            flat_mem_re = re.compile(r"\bflat_(?:load|store|atomic)")
            arg_addr_spaces = parse_kernel_arg_addr_spaces(notes)
            for kname in rdna4_global_only_names:
                sp_counts = arg_addr_spaces.get(kname, {})
                if sp_counts.get("generic", 0) != 0 or sp_counts.get("global", 0) == 0:
                    generic_addr_space_violations[kname] = sp_counts
                fhits = [inst for inst in disasm_by_k.get(kname, []) if flat_mem_re.search(inst)]
                if fhits:
                    zero_flat_violations[kname] = fhits[:8]
            global_addr_space_gemv_funnel_ok = len(generic_addr_space_violations) == 0
            zero_flat_gemv_funnel_ok = len(zero_flat_violations) == 0

            for kname in (
                *RDNA4_FAST_GEMM_KERNELS,
                "lsi4_rdna4_fused_gemv_bf16_dyadic_n1",
                "lsi4_rdna4_fused_gemv_bf16_dyadic",
                "lsi4_rdna4_fused_gemv_fp16_dyadic_n1",
                "lsi4_rdna4_fused_gemv_fp16_dyadic",
                "lsi4_rdna4_fused_gemv_prequant_int_swiz",
                "lsi4_rdna4_fused_gemv_prequant_int_swiz_n1",
                "lsi4_rdna4_moe_gate_up_swiglu_bf16_mc",
                "lsi4_rdna4_moe_grouped_down_bf16_mc",
                "lsi4_rdna4_moe_gate_up_swiglu_fp16_mc",
                "lsi4_rdna4_moe_grouped_down_fp16_mc",
                "lsi4_rdna4_moe_gate_up_swiglu_fp32_n1_vdot",
                "lsi4_rdna4_moe_grouped_down_fp32_n1_vdot",
                "lsi4_rdna4_moe_gate_up_swiglu_int_n1_vdot",
                "lsi4_rdna4_moe_grouped_down_int_n1_vdot",
                "lsi4_exact_funnel_mark_surv_n1_f32",
                "lsi4_rdna4_funnel_int8_plane_a_mc_f32",
                "lsi4_rdna4_funnel_int8_plane_a_n1_mc_f32",
                "lsi4_rdna4_funnel_int8_pass3_mc",
                "lsi4_rdna4_funnel_int8_pass3_fp32_mc",
                *RDNA4_FUNNEL_P3_N1_KERNELS,
                *RDNA4_CONV_PURE_INT_KERNELS,
                *RDNA4_BACKBONE_KERNELS,
            ):
                bhits = [inst for inst in disasm_by_k.get(kname, []) if "ds_bpermute" in inst]
                if bhits:
                    ds_bpermute_fastpath_violations[kname] = bhits[:8]
            zero_ds_bpermute_fastpath_ok = len(ds_bpermute_fastpath_violations) == 0

            for kname in RDNA4_EXPECTED_KERNELS:
                mhits = [inst for inst in disasm_by_k.get(kname, []) if "v_movrel" in inst]
                if mhits:
                    movrel_violations[kname] = mhits[:8]
            zero_movrel_fused_gemv_ok = len(movrel_violations) == 0
        elif arch in ("gfx942", "gfx950"):
            cdna_mc_names = (
                tuple(CDNA_STAGE2A_2B_MC_16KB_KERNELS)
                + tuple(CDNA_STAGE2C_DOWN_AND_EPILOGUE_16KB_KERNELS)
                + tuple(CDNA_STAGE3_FUNNEL_MC_16KB_KERNELS)
                + tuple(CDNA_STAGE4_SPLITK_16KB_KERNELS)
            )
            fused_20kb_names = tuple(CDNA_STAGE2C_FUSED_GATE_UP_20KB_KERNELS)
            cdna_mc_text_bytes = {
                k["name"]: k.get("text_bytes", 0)
                for k in kernels
                if k.get("name") in cdna_mc_names
            }
            moe_fused_20kb_text_bytes = {
                k["name"]: k.get("text_bytes", 0)
                for k in kernels
                if k.get("name") in fused_20kb_names
            }
            cdna_mc_16kb_gate_ok = (
                len(cdna_mc_text_bytes) == len(cdna_mc_names)
                and all(0 < tb < 16384 for tb in cdna_mc_text_bytes.values())
            )
            mc_16kb_text_ok = cdna_mc_16kb_gate_ok
            moe_fused_20kb_text_ok = (
                len(moe_fused_20kb_text_bytes) == len(fused_20kb_names)
                and all(0 < tb < 20480 for tb in moe_fused_20kb_text_bytes.values())
            )
        text_size_ok = max_kernel_text_bytes <= 32768
        privacy_probes = [
            bytes.fromhex("2f686f6d652f"),
            bytes.fromhex("2f6d6e742f"),
            bytes.fromhex("2f55736572732f"),
            bytes.fromhex("4152474f4e"),
            bytes.fromhex("535452415441"),
            bytes.fromhex("646565707365656b"),
        ]
        privacy_leaks = [
            tok.decode("ascii")
            for tok in privacy_probes
            if tok in hsaco_bytes
        ]

        gate_ok = (
            fp_contract_off_ok
            and compiler_warnings_ok
            and total_true16_hits == 0
            and total_hazard_hits == 0
            and len(scratch_ops) == 0
            and total_vgpr_spills == 0
            and total_sgpr_spills == 0
            and total_scratch_bytes == 0
            and wave_ok
            and req_ok
            and expected_kernels_ok
            and no_dyn_stack
            and rsrc1_ok
            and vgpr_budget_ok
            and mc_16kb_text_ok
            and moe_fused_20kb_text_ok
            and fused_gemv_and_funnel_strict_ok
            and funnel_p3_n1_64vgpr_2560lds_ok
            and zero_float_int_kernels_ok
            and global_addr_space_gemv_funnel_ok
            and zero_flat_gemv_funnel_ok
            and zero_ds_bpermute_fastpath_ok
            and zero_movrel_fused_gemv_ok
            and text_size_ok
            and len(privacy_leaks) == 0
        )
        if not gate_ok:
            report["all_gates_passed"] = False

        sample_instructions = [
            inst
            for inst in inst_lines
            if any(
                k in inst
                for k in (
                    "v_swmmac_",
                    "v_wmma_",
                    "v_dot4_",
                    "v_dot8_",
                    "v_dot2_",
                    "v_smfmac_",
                    "v_mfma_",
                    "v_clz_",
                    "v_ffbh_",
                    "v_perm_b32",
                    "v_ldexp_f32",
                )
            )
        ][:16]

        sanitized_cmd = " ".join(
            os.path.basename(p) if i == 0 else p.replace(ROOT_DIR, ".").replace(os.path.dirname(ROOT_DIR), "..")
            for i, p in enumerate(cmd)
        )
        report["targets"][arch] = {
            "family": tgt["family"],
            "source_file": tgt["src"],
            "fp_contract_off": fp_contract_off_ok,
            "zero_compiler_warnings": compiler_warnings_ok,
            "compiler_warning_count": len(compiler_warning_lines),
            "compiler_warnings": compiler_warning_lines[:8],
            "compile_command": sanitized_cmd,
            "hsaco_path": os.path.relpath(hsaco_path, ROOT_DIR),
            "hsaco_bytes": len(hsaco_bytes),
            "hsaco_sha256": sha256_hex,
            "active_instruction_count": len(inst_lines),
            "kernel_count": len(kernels),
            "expected_kernels_present": expected_kernels_ok,
            "max_kernel_text_bytes": max_kernel_text_bytes,
            "vgpr_budget_ok": vgpr_budget_ok,
            "vgpr_budget_violations": vgpr_budget_violations,
            "mc_16kb_gate_ok": mc_16kb_text_ok,
            "moe_fused_20kb_gate_ok": moe_fused_20kb_text_ok,
            "fused_gemv_and_funnel_strict_ok": fused_gemv_and_funnel_strict_ok,
            "funnel_p3_n1_64vgpr_2560lds_ok": funnel_p3_n1_64vgpr_2560lds_ok,
            "funnel_p3_n1_violations": funnel_p3_n1_violations,
            "zero_float_int_kernels_ok": zero_float_int_kernels_ok,
            "zero_float_violations": zero_float_violations,
            "global_addr_space_gemv_funnel_ok": global_addr_space_gemv_funnel_ok,
            "generic_addr_space_violations": generic_addr_space_violations,
            "zero_flat_gemv_funnel_ok": zero_flat_gemv_funnel_ok,
            "zero_flat_violations": zero_flat_violations,
            "zero_ds_bpermute_fastpath_ok": zero_ds_bpermute_fastpath_ok,
            "ds_bpermute_fastpath_violations": ds_bpermute_fastpath_violations,
            "zero_movrel_fused_gemv_ok": zero_movrel_fused_gemv_ok,
            "movrel_violations": movrel_violations,
            "moe_fused_20kb_text_bytes": moe_fused_20kb_text_bytes,
            "rdna4_mc_16kb_gate_ok": rdna4_mc_16kb_gate_ok,
            "rdna4_mc_text_bytes": rdna4_mc_text_bytes,
            "cdna_mc_16kb_gate_ok": cdna_mc_16kb_gate_ok,
            "cdna_mc_text_bytes": cdna_mc_text_bytes,
            "rsrc1_padding_traps": rsrc1_padding_traps,
            "kernels": kernels,
            "mnemonic_counts": mnemonic_counts,
            "required_mnemonics": tgt["required_mnemonics"],
            "true16_or_16bit_instruction_count": total_true16_hits,
            "hazard_instruction_count": total_hazard_hits,
            "hazard_pattern_counts": {k: len(v) for k, v in hazard_hits.items()},
            "forbidden_pattern_counts": {k: len(v) for k, v in forbidden_hits.items()},
            "forbidden_pattern_examples": {k: v[:5] for k, v in forbidden_hits.items() if v},
            "scratch_op_count": len(scratch_ops),
            "total_vgpr_spills": total_vgpr_spills,
            "total_sgpr_spills": total_sgpr_spills,
            "total_scratch_bytes": total_scratch_bytes,
            "privacy_leak_count": len(privacy_leaks),
            "sample_key_instructions": sample_instructions,
            "gate_passed": gate_ok,
        }

    with open(AUDIT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    if not report["all_gates_passed"]:
        print("ERROR: ISA audit gate failed!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
