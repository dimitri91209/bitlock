#!/usr/bin/env python3
"""
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors

gpu_vulkan/build_and_audit.py — Cross-Vendor Vulkan 1.3+ / SPIR-V 1.6 Offline Shader
Builder and Static Audit Gate.

What this module computes and enforces:
  Compiles modular Vulkan compute shaders under `gpu_vulkan/{epilogue,gemv,gemm,moe,funnel,conv}/`
  into validated SPIR-V 1.6 binaries (`gpu_vulkan/bin/*.spv`) via `glslc`
  (`-O --target-env=vulkan1.3 --target-spv=spv1.6`), validates every binary with
  `spirv-val --target-env vulkan1.3`, disassembles with `spirv-dis`, and enforces every
  §5.1 static audit gate before writing deterministic `gpu_vulkan/bin/manifest.json` and
  `gpu_vulkan/VULKAN_SPIRV_AUDIT.json`:
    1. Non-contracted IEEE-754 verification (`OpNoContraction`): every `OpFAdd`, `OpFSub`,
       and `OpFMul` in non-contracted chunk/epilogue callers carries `OpDecorate %id NoContraction`
       and `0` `OpExtInst ... Fma` instructions appear in forbidden integer/chunk shaders.
    2. Zero division / transcendental hazards: `0` `OpFDiv`, `0` `OpFMod`, `0` `OpFRem`,
       `0` `OpExtInst ... InverseSqrt`, and `0` `OpExtInst ... Sqrt` across fast integer,
       decode `GEMV`, `ExactFunnel` `Pass-1`/`Pass-3`, `MoE` inner loops, and `Conv` shaders
       (sole permitted `Sqrt`: upward-certified `||x||_2` bound in `funnel_pass2_norm_mark.comp`).
    3. Zero-float pure-integer enforcement: all `conv/*.comp` shaders and
       `funnel_pass3_exact.comp` emit `0` `OpTypeFloat` and `0` floating-point instructions.
    4. Strict per-width accumulator isolation (`Core Rule 2` & `Core Rule 14`):
       `sticky_int{32,64,128}_accumulator.glsl` each `#include` only `common_types.glsl`,
       and fast / non-`FP32` shaders contain `0` direct or transitive includes of
       `sticky_int128_accumulator.glsl` / `fp32_u128_epilogue.glsl` and `0` `u128` helper symbols.
    5. Cross-vendor hardware limits, dynamic spec sizing (`Core Rule 16`), and hygiene:
       `OpExecutionModeId ... LocalSizeId` (`SpecId = 5`, `<= 256` desktop / `<= 128` Core-1.3),
       push constants `<= 128 B`, worst-case `OpSpecConstant` / `OpSpecConstantOp`-evaluated
       workgroup shared memory `<= 16,384 B` default at `(SpecId 5 = 256, SpecId 3 = 32,
       SpecId 0..2 = 16)` (`<= 32,768 B` strictly on gated Tier A specializations), `0`
       `#if/#elif LSI4_VK_LOCAL_SIZE_X` preprocessor branches, `0` unused storage/uniform
       bindings, and `0` local filesystem paths in `OpString`/`OpSource` or emitted `.spv` bytes.

Why its audit is exact:
  Parses SPIR-V disassembly SSA definitions (`OpType*`, `OpConstant*`, `OpSpecConstant*`,
  `OpSpecConstantOp`, `OpDecorate`, `OpMemberDecorate`, `OpExecutionMode`, `OpExecutionModeId`,
  `OpVariable`, `OpString`, `OpSource`, and executable function bodies) directly from
  `spirv-val`-certified `.spv` outputs alongside transitive GLSL `#include` graphs.

Used by:
  - Phase V.0–V.6 Vulkan verification gates (`python3 -B gpu_vulkan/build_and_audit.py` and
    `python3 -B gpu_vulkan/build_and_audit.py --self-test`)
  - Produces `gpu_vulkan/bin/manifest.json`, `gpu_vulkan/bin/*.spv`, and
    `gpu_vulkan/VULKAN_SPIRV_AUDIT.json` consumed by `engine/src/backends/vulkan/pipeline_cache.rs`.

Calls:
  - External read-only toolchain binaries: `glslc`, `spirv-val`, `spirv-dis`
  - Internal helpers: `audit_sticky_header_isolation` -> `collect_transitive_includes` ->
    `compile_and_disassemble_shader` -> `audit_spirv_disassembly` -> `run_self_test` -> `main`
"""

import sys

sys.dont_write_bytecode = True

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
INCLUDE_DIR = os.path.join(ROOT_DIR, "include")
COMMON_DIR = os.path.join(ROOT_DIR, "common")
BIN_DIR = os.path.join(ROOT_DIR, "bin")
MANIFEST_PATH = os.path.join(BIN_DIR, "manifest.json")
AUDIT_PATH = os.path.join(ROOT_DIR, "VULKAN_SPIRV_AUDIT.json")

SHADER_SUBDIRS = ("epilogue", "gemv", "gemm", "moe", "funnel", "conv", "backbone")

MAX_PUSH_CONSTANT_BYTES = 128
MAX_DEFAULT_SHARED_BYTES = 16384
MAX_TIER_A_SHARED_BYTES = 32768
MAX_DESKTOP_LOCAL_SIZE = 256
MAX_CORE13_LOCAL_SIZE = 128

# Worst-case specialization constant overrides evaluated across OpSpecConstant / OpSpecConstantOp
# DAGs so dynamic shared-memory arrays report their exact upper-bound byte footprint (Core Rule 16):
#   SpecId 0..2 -> (CM_M, CM_N, CM_K)
#   SpecId 3    -> LSI4_VK_SPEC_SUBGROUP_SIZE
#   SpecId 5    -> LSI4_VK_SPEC_LOCAL_SIZE_X
WORST_CASE_SPEC_CONSTANTS: Dict[int, int] = {
    0: 16,
    1: 16,
    2: 16,
    3: 32,
    5: 256,
}

# Multi-profile worst-case matrices (eliminating S10-F1 SG=8/SG=16 blind spots):
WORST_CASE_NONCOOP_SPEC_PROFILES: Tuple[Dict[int, int], ...] = (
    {0: 16, 1: 16, 2: 16, 3: 32, 5: 256},
    {0: 8, 1: 16, 2: 16, 3: 16, 5: 256},
    {0: 16, 1: 16, 2: 16, 3: 8, 5: 256},
)

WORST_CASE_BF16_TWO_PLANE_COOP_SPEC_PROFILES: Tuple[Dict[int, int], ...] = (
    {0: 16, 1: 16, 2: 16, 3: 32, 5: 256},
    {0: 16, 1: 16, 2: 32, 3: 32, 5: 256},
    {0: 8, 1: 16, 2: 32, 3: 16, 5: 256},
    {0: 8, 1: 16, 2: 16, 3: 16, 5: 256},
    {0: 8, 1: 8, 2: 32, 3: 16, 5: 256},
)

WORST_CASE_LEGACY_COOP_SPEC_PROFILES: Tuple[Dict[int, int], ...] = (
    {0: 16, 1: 16, 2: 16, 3: 32, 5: 256},
    {0: 16, 1: 16, 2: 32, 3: 32, 5: 256},
)

PP_LOCAL_SIZE_BRANCH_RE = re.compile(
    r"^\s*#\s*(?:if|ifdef|ifndef|elif)[^\n]*LSI4_VK_LOCAL_SIZE_X",
    re.MULTILINE,
)

STICKY_ISOLATED_HEADERS = (
    "sticky_int32_accumulator.glsl",
    "sticky_int64_accumulator.glsl",
    "sticky_int128_accumulator.glsl",
)

U128_ONLY_HEADERS = frozenset(
    {
        "sticky_int128_accumulator.glsl",
        "fp32_u128_epilogue.glsl",
    }
)

U128_SYMBOL_RE = re.compile(
    r"\b(?:StickySuperAccI128|StickySplitKPartU128|u128_sticky|sticky_u128|fp32_u128_)\w*\b"
)

# Shaders explicitly permitted to include `sticky_int128_accumulator.glsl` / `fp32_u128_epilogue.glsl`
U128_ALLOWED_SHADERS = frozenset(
    {
        "splitk_integer_epilogue.comp",
        "gemv_float_strict_fallback.comp",
        "gemm_direct_int_coop.comp",
        "gemm_dyadic_strict_fallback.comp",
        "moe_dyadic_strict_fallback.comp",
        "moe_fp32_dot.comp",
        "funnel_pass3_exact.comp",
    }
)

# Shaders whose non-CoopMat scalar/vector float ops MUST carry `OpDecorate %id NoContraction`
NO_CONTRACTION_SHADERS = frozenset(
    {
        "gemv_fp8_fast.comp",
        "gemv_gptq_fast.comp",
        "gemv_int8_fast.comp",
        "gemv_nvfp4_fast.comp",
        "gemv_prequant_vdot.comp",
        "funnel_pass2_norm_mark.comp",
        "moe_combine_rne.comp",
        "gemm_direct_int_coop.comp",
        "moe_bf16_fast_coop.comp",
        "moe_fp16_fast_coop.comp",
    }
)

# Fast compressed packed-float entrypoints requiring both scalar `OpNoContraction` and inline `pre_csr`
PACKED_FLOAT_FAST_ENTRY_PREFIXES = (
    "gemv_bf16_fast_",
    "gemv_bf16_split15_",
    "gemv_bf16_shifted_2bit_",
    "gemv_bf16_tapered",
    "gemv_fp16_fast_",
    "gemm_bf16_fast_",
    "gemm_fp16_fast_",
    "moe_bf16_",
    "moe_fp16_",
)

# Shaders allowed to emit `OpExtInst ... Sqrt` (sole upward-certified ||x||_2 scalar bound)
SQRT_ALLOWED_SHADERS = frozenset(
    {
        "funnel_pass2_norm_mark.comp",
    }
)

# Universal Pure-Integer BF16 BF16 two-plane (subfmt 32) 13-Shader Blueprint (0 OpTypeFloat, 0 runtime int div,
# <= 16,384 B shared memory across all valid Lean profiles including SG=8/16/32 & 5 HW CoopMat shapes)
BF16_TWO_PLANE_SHADERS = frozenset(
    {
        "bf16_two_plane_act_slice.comp",
        "bf16_two_plane_act_norm_finalize.comp",
        "gemv_bf16_two_plane_sdot.comp",
        "gemv_bf16_two_plane_fused.comp",
        "gemv_bf16_two_plane_fused_moe.comp",
        "gemm_bf16_two_plane_sint8_coop.comp",
        "gemm_bf16_two_plane_sint8_coop_moe.comp",
        "epilogue_bf16_two_plane_csr_rne.comp",
        "bf16_two_plane_cold_uvec2.comp",
        "bf16_two_plane_cold_moe_uvec2.comp",
        "embed_dequant_bf16_two_plane.comp",
        "funnel_bf16_two_plane_pass1_draft.comp",
        "funnel_bf16_two_plane_pass2a_max_lb.comp",
        "funnel_bf16_two_plane_pass2b_filter_indirect.comp",
        "gemv_gemm_bf16_passthrough_int.comp",
        "conv_nd_im2col_gather.comp",
        "moe_topk_route_combine.comp",
    }
)

# Pure-integer shaders required to emit 0 OpTypeFloat and 0 float ops
ZERO_FLOAT_SHADERS = frozenset(
    {
        "funnel_pass3_exact.comp",
        "gemv_passthrough_int.comp",
        "conv3d_im2col_b16.comp",
        "conv3d_im2col_b32.comp",
        "conv_nhwc_to_nchw_b16.comp",
        "conv_nhwc_to_nchw_b32.comp",
        *BF16_TWO_PLANE_SHADERS,
    }
)

FORBIDDEN_RUNTIME_INT_DIV_RE = re.compile(r"\bOp(?:UDiv|UMod|SDiv|SRem|SMod)\b")

# Construct local filesystem path leak regexes without embedding literal host paths in source
_FORBIDDEN_PATH_TOKENS = (
    "/" + "home" + "/",
    "/" + "mnt" + "/",
    "/" + "Users" + "/",
    "/" + "tmp" + "/",
    "/" + "dev" + "/shm/",
    "C:\\",
    "C:/",
    "ARGON-" + "STRATA",
    "r9700-" + "deepseek",
    "BITLOCK_NEAR_" + "LOSSLESS",
)

FORBIDDEN_FLOAT_OPS_ZERO_FLOAT_RE = re.compile(
    r"\bOp(?:TypeFloat|FAdd|FSub|FMul|FDiv|FRem|FMod|FNegate|"
    r"ConvertSToF|ConvertUToF|ConvertFToS|ConvertFToU|FConvert|"
    r"FOrdEqual|FUnordEqual|FOrdNotEqual|FUnordNotEqual|"
    r"FOrdLessThan|FUnordLessThan|FOrdGreaterThan|FUnordGreaterThan|"
    r"FOrdLessThanEqual|FUnordLessThanEqual|FOrdGreaterThanEqual|FUnordGreaterThanEqual)\b"
)

CORE13_FORBIDDEN_CAPABILITIES_RE = re.compile(
    r"^\s*OpCapability\s+(Int64|Int8|Int16|StorageBuffer8BitAccess|"
    r"StorageBuffer16BitAccess|PhysicalStorageBufferAddresses)\b",
    re.MULTILINE,
)

# Multi-entrypoint shader variant registry:
#   basename -> tuple of (entrypoint_name, extra_defines, forbid_all_floats_override, allow_u128_override, profiles_override)
#   `profiles_override` = None builds all requested profiles (`desktop` + `core13`);
#   `("desktop",)` restricts Tier A cooperative-matrix shaders (which require int8/f16/bf16 extensions) to desktop.
SHADER_VARIANTS: Dict[
    str,
    Tuple[Tuple[str, Tuple[str, ...], Optional[bool], Optional[bool], Optional[Tuple[str, ...]]], ...],
] = {
    "activation_integer_slicer.comp": (
        ("activation_integer_slicer", ("LSI4_VK_SLICER_MODE=0",), True, False, None),
        ("activation_transform_f32", ("LSI4_VK_SLICER_MODE=1",), True, False, None),
    ),
    "splitk_integer_epilogue.comp": (
        ("splitk_reduce_sticky_i64", ("LSI4_VK_SPLITK_MODE=0",), True, False, None),
        ("splitk_reduce_sticky_u128", ("LSI4_VK_SPLITK_MODE=1",), True, True, None),
        ("epilogue_f32_to_out", ("LSI4_VK_SPLITK_MODE=2",), True, False, None),
    ),
    "dequant_and_csr_patch.comp": (
        ("dequant_clz_bf16", ("LSI4_VK_DEQUANT_MODE=0",), True, False, None),
        ("dequant_clz_f32", ("LSI4_VK_DEQUANT_MODE=1",), True, False, None),
        ("dequant_raw_to_f32", ("LSI4_VK_DEQUANT_MODE=2",), True, False, None),
        ("csr_patch_gemm_f32", ("LSI4_VK_DEQUANT_MODE=3",), True, False, None),
        ("dequant_swizzled_tile_to_f32", ("LSI4_VK_DEQUANT_MODE=4",), True, False, None),
    ),
    # Phase V.3 GEMV shaders (N <= 4 decode + native T7 Passthrough)
    "gemv_bf16_fast.comp": (
        ("gemv_bf16_fast_n1", ("LSI4_VK_GEMV_BF16_MODE=0",), False, False, None),
        ("gemv_bf16_fast_n4", ("LSI4_VK_GEMV_BF16_MODE=1",), False, False, None),
        ("gemv_bf16_fast_n8", ("LSI4_VK_GEMV_BF16_MODE=3",), False, False, None),
        ("gemv_bf16_split15_draft_n1", ("LSI4_VK_GEMV_BF16_MODE=4",), False, False, None),
        ("gemv_bf16_split15_exact_n1", ("LSI4_VK_GEMV_BF16_MODE=5",), False, False, None),
        ("gemv_bf16_split15_exact_n5", ("LSI4_VK_GEMV_BF16_MODE=6",), False, False, None),
        ("gemv_bf16_tapered9_n1", ("LSI4_VK_GEMV_BF16_MODE=7",), False, False, None),
        ("gemv_bf16_tapered10_n1", ("LSI4_VK_GEMV_BF16_MODE=8",), False, False, None),
        ("gemv_bf16_shifted_2bit_exact_n1", ("LSI4_VK_GEMV_BF16_MODE=9",), False, False, None),
        ("gemv_bf16_shifted_2bit_exact_n5", ("LSI4_VK_GEMV_BF16_MODE=10",), False, False, None),
    ),
    "gemv_passthrough_int.comp": (
        ("gemv_passthrough_native", (), True, False, None),
    ),
    "gemv_fp16_fast.comp": (
        ("gemv_fp16_fast_octave8_14bit_n1_tier_a", ("LSI4_VK_GEMV_FP16_MODE=2", "LSI4_VK_USE_COOPMAT_FP16=1"), False, False, ("desktop",)),
        ("gemv_fp16_fast_n1_tier_a", ("LSI4_VK_GEMV_FP16_MODE=0", "LSI4_VK_USE_COOPMAT_FP16=1"), False, False, ("desktop",)),
        ("gemv_fp16_fast_n1", ("LSI4_VK_GEMV_FP16_MODE=0", "LSI4_VK_USE_COOPMAT_FP16=0"), False, False, None),
        ("gemv_fp16_fast_n4", ("LSI4_VK_GEMV_FP16_MODE=1", "LSI4_VK_USE_COOPMAT_FP16=0"), False, False, None),
    ),
    "gemv_fp8_fast.comp": (
        ("gemv_fp8_swiz_tier_b", ("LSI4_VK_USE_INT_DOT=1",), False, False, None),
        ("gemv_fp8_swiz_tier_c", ("LSI4_VK_USE_INT_DOT=0",), False, False, None),
    ),
    "gemv_int8_fast.comp": (
        ("gemv_int8_swiz_tier_b", ("LSI4_VK_GEMV_INT8_MODE=0", "LSI4_VK_USE_INT_DOT=1"), False, False, None),
        ("gemv_int8_swiz_tier_c", ("LSI4_VK_GEMV_INT8_MODE=0", "LSI4_VK_USE_INT_DOT=0"), False, False, None),
        ("gemv_int8_dense_n1_tier_b", ("LSI4_VK_GEMV_INT8_MODE=1", "LSI4_VK_USE_INT_DOT=1"), True, False, None),
        ("gemv_int8_dense_n1_tier_c", ("LSI4_VK_GEMV_INT8_MODE=1", "LSI4_VK_USE_INT_DOT=0"), True, False, None),
    ),
    "gemv_gptq_fast.comp": (
        ("gemv_gptq_swiz_tier_b", ("LSI4_VK_USE_INT_DOT=1",), False, False, None),
        ("gemv_gptq_swiz_tier_c", ("LSI4_VK_USE_INT_DOT=0",), False, False, None),
    ),
    "gemv_nvfp4_fast.comp": (
        ("gemv_nvfp4_swiz_tier_b", ("LSI4_VK_USE_INT_DOT=1",), False, False, None),
        ("gemv_nvfp4_swiz_tier_c", ("LSI4_VK_USE_INT_DOT=0",), False, False, None),
    ),
    "gemv_prequant_vdot.comp": (
        # Disabled: swizzled MODE == 0 moved to gemv_{fp8,int8,gptq,nvfp4}_fast.comp
        # ("gemv_prequant_swiz_tier_b", ("LSI4_VK_GEMV_PQ_MODE=0", "LSI4_VK_USE_INT_DOT=1"), False, False, None),
        # ("gemv_prequant_swiz_tier_c", ("LSI4_VK_GEMV_PQ_MODE=0", "LSI4_VK_USE_INT_DOT=0"), False, False, None),
        ("gemv_prequant_raw_tier_b", ("LSI4_VK_GEMV_PQ_MODE=1", "LSI4_VK_USE_INT_DOT=1"), False, False, None),
        ("gemv_prequant_raw_tier_c", ("LSI4_VK_GEMV_PQ_MODE=1", "LSI4_VK_USE_INT_DOT=0"), False, False, None),
    ),
    "gemv_float_strict_fallback.comp": (
        ("gemv_strict_bf16_fp16", ("LSI4_VK_GEMV_STRICT_MODE=0",), True, False, None),
        ("gemv_strict_fp32_u128", ("LSI4_VK_GEMV_STRICT_MODE=1",), True, True, None),
    ),
    # Phase V.3 GEMM shaders (N >= 4 prefill across Tier A CoopMat, Tier B IntDot, Tier C Core13)
    "gemm_bf16_fast_coop.comp": (
        ("gemm_bf16_fast_tier_a", ("LSI4_VK_GEMM_BF16_MODE=0", "LSI4_VK_USE_COOPMAT_BF16=1"), False, False, ("desktop",)),
        ("gemm_bf16_fast_portable", ("LSI4_VK_GEMM_BF16_MODE=0", "LSI4_VK_USE_COOPMAT_BF16=0"), False, False, None),
        ("gemm_passthrough_bf16_tier_a", ("LSI4_VK_GEMM_BF16_MODE=1", "LSI4_VK_USE_COOPMAT_BF16=1"), False, False, ("desktop",)),
        ("gemm_passthrough_bf16_portable", ("LSI4_VK_GEMM_BF16_MODE=1", "LSI4_VK_USE_COOPMAT_BF16=0"), False, False, None),
    ),
    "gemm_fp16_fast_coop.comp": (
        ("gemm_fp16_fast_tier_a", ("LSI4_VK_GEMM_FP16_MODE=0", "LSI4_VK_USE_COOPMAT_FP16=1"), False, False, ("desktop",)),
        ("gemm_fp16_fast_portable", ("LSI4_VK_GEMM_FP16_MODE=0", "LSI4_VK_USE_COOPMAT_FP16=0"), False, False, None),
        ("gemm_passthrough_fp16_tier_a", ("LSI4_VK_GEMM_FP16_MODE=1", "LSI4_VK_USE_COOPMAT_FP16=1"), False, False, ("desktop",)),
        ("gemm_passthrough_fp16_portable", ("LSI4_VK_GEMM_FP16_MODE=1", "LSI4_VK_USE_COOPMAT_FP16=0"), False, False, None),
    ),
    "gemm_direct_int_coop.comp": (
        ("gemm_direct_int_tier_a", ("LSI4_VK_GEMM_INT_MODE=0", "LSI4_VK_USE_COOPMAT_INT8=1", "LSI4_VK_USE_INT_DOT=1"), False, False, ("desktop",)),
        ("gemm_direct_int_tier_b", ("LSI4_VK_GEMM_INT_MODE=0", "LSI4_VK_USE_COOPMAT_INT8=0", "LSI4_VK_USE_INT_DOT=1"), False, False, None),
        ("gemm_direct_int_tier_c", ("LSI4_VK_GEMM_INT_MODE=0", "LSI4_VK_USE_COOPMAT_INT8=0", "LSI4_VK_USE_INT_DOT=0"), False, False, None),
        ("gemm_direct_int_u128", ("LSI4_VK_GEMM_INT_MODE=1", "LSI4_VK_USE_COOPMAT_INT8=0", "LSI4_VK_USE_INT_DOT=0"), True, True, None),
        ("gemm_verify_suite_tier_b", ("LSI4_VK_GEMM_INT_MODE=2", "LSI4_VK_USE_COOPMAT_INT8=0", "LSI4_VK_USE_INT_DOT=1"), False, False, None),
        ("gemm_verify_suite_tier_c", ("LSI4_VK_GEMM_INT_MODE=2", "LSI4_VK_USE_COOPMAT_INT8=0", "LSI4_VK_USE_INT_DOT=0"), False, False, None),
    ),
    "gemm_dyadic_strict_fallback.comp": (
        ("gemm_dyadic_strict_bf16_fp16", ("LSI4_VK_GEMM_STRICT_MODE=0",), True, False, None),
        ("gemm_dyadic_strict_fp32_u128", ("LSI4_VK_GEMM_STRICT_MODE=1",), True, True, None),
    ),
    "stage_tile_to_linear.comp": (
        ("stage_tile_to_linear", (), True, False, None),
    ),
    # Phase V.4 ExactFunnel & O(1) Embed Gather shaders (100% pure integer, strict u128 isolation)
    "embed_gather.comp": (
        ("embed_gather_raw", ("LSI4_VK_EMBED_MODE=0",), True, False, None),
        ("embed_gather_v3", ("LSI4_VK_EMBED_MODE=1",), True, False, None),
        ("embed_gather_block64_fast", ("LSI4_VK_EMBED_MODE=2",), True, False, None),
    ),
    "funnel_pass1_dot_coop.comp": (
        ("funnel_pass1_n1_tier_b", ("LSI4_VK_FUNNEL_P1_MODE=0", "LSI4_VK_USE_INT_DOT=1"), True, False, None),
        ("funnel_pass1_n1_tier_c", ("LSI4_VK_FUNNEL_P1_MODE=0", "LSI4_VK_USE_INT_DOT=0"), True, False, None),
        ("funnel_pass1_int8_funnel_n1_tier_b", ("LSI4_VK_FUNNEL_P1_MODE=2", "LSI4_VK_USE_INT_DOT=1"), True, False, ("desktop",)),
        ("funnel_pass1_int8_funnel_batch_tier_a", ("LSI4_VK_FUNNEL_P1_MODE=3", "LSI4_VK_USE_COOPMAT_INT8=1", "LSI4_VK_USE_INT_DOT=1"), True, False, ("desktop",)),
        ("funnel_pass1_int8_funnel_batch_tier_b", ("LSI4_VK_FUNNEL_P1_MODE=3", "LSI4_VK_USE_COOPMAT_INT8=0", "LSI4_VK_USE_INT_DOT=1"), True, False, None),
        ("funnel_pass1_int8_funnel_batch_tier_c", ("LSI4_VK_FUNNEL_P1_MODE=3", "LSI4_VK_USE_COOPMAT_INT8=0", "LSI4_VK_USE_INT_DOT=0"), True, False, None),
        ("funnel_pass1_batched_tier_a", ("LSI4_VK_FUNNEL_P1_MODE=1", "LSI4_VK_USE_COOPMAT_INT8=1", "LSI4_VK_USE_INT_DOT=1"), True, False, ("desktop",)),
        ("funnel_pass1_batched_tier_b", ("LSI4_VK_FUNNEL_P1_MODE=1", "LSI4_VK_USE_COOPMAT_INT8=0", "LSI4_VK_USE_INT_DOT=1"), True, False, None),
        ("funnel_pass1_batched_tier_c", ("LSI4_VK_FUNNEL_P1_MODE=1", "LSI4_VK_USE_COOPMAT_INT8=0", "LSI4_VK_USE_INT_DOT=0"), True, False, None),
    ),
    "funnel_pass2_norm_mark.comp": (
        ("funnel_pass2_norm_max", ("LSI4_VK_FUNNEL_P2_MODE=0",), True, False, None),
        ("funnel_pass2_mark_surv", ("LSI4_VK_FUNNEL_P2_MODE=1",), True, False, None),
    ),
    "funnel_pass3_exact.comp": (
        ("funnel_pass3_i64", ("LSI4_VK_FUNNEL_P3_FP32=0",), True, False, None),
        ("funnel_pass3_fp32_u128", ("LSI4_VK_FUNNEL_P3_FP32=1",), True, True, None),
        ("funnel_pass3_int8_funnel_w16_i64", ("LSI4_VK_FUNNEL_P3_FP32=2",), True, False, ("desktop",)),
    ),
    # Phase V.5 Grouped 2D/3D MoE shaders (8 files: dual BDA Full / Slab Core13, strict u128 isolation)
    "moe_bucket_and_swiglu_slice.comp": (
        ("moe_bucket_routes", ("LSI4_VK_MOE_BUCKET_MODE=0",), True, False, None),
        ("moe_swiglu_slice_i64", ("LSI4_VK_MOE_BUCKET_MODE=1",), False, False, None),
    ),
    "moe_int_coop.comp": (
        ("moe_int_gate_up_tier_a", ("LSI4_VK_MOE_INT_MODE=0", "LSI4_VK_USE_COOPMAT_INT8=1", "LSI4_VK_USE_INT_DOT=1"), False, False, ("desktop",)),
        ("moe_int_gate_up_tier_b", ("LSI4_VK_MOE_INT_MODE=0", "LSI4_VK_USE_COOPMAT_INT8=0", "LSI4_VK_USE_INT_DOT=1"), False, False, None),
        ("moe_int_gate_up_tier_c", ("LSI4_VK_MOE_INT_MODE=0", "LSI4_VK_USE_COOPMAT_INT8=0", "LSI4_VK_USE_INT_DOT=0"), False, False, None),
        ("moe_int_down_tier_a", ("LSI4_VK_MOE_INT_MODE=1", "LSI4_VK_USE_COOPMAT_INT8=1", "LSI4_VK_USE_INT_DOT=1"), False, False, ("desktop",)),
        ("moe_int_down_tier_b", ("LSI4_VK_MOE_INT_MODE=1", "LSI4_VK_USE_COOPMAT_INT8=0", "LSI4_VK_USE_INT_DOT=1"), False, False, None),
        ("moe_int_down_tier_c", ("LSI4_VK_MOE_INT_MODE=1", "LSI4_VK_USE_COOPMAT_INT8=0", "LSI4_VK_USE_INT_DOT=0"), False, False, None),
    ),
    "moe_bf16_fast_coop.comp": (
        ("moe_bf16_gate_up_tier_a", ("LSI4_VK_MOE_BF16_MODE=0", "LSI4_VK_USE_COOPMAT_BF16=1"), False, False, ("desktop",)),
        ("moe_bf16_gate_up_portable", ("LSI4_VK_MOE_BF16_MODE=0", "LSI4_VK_USE_COOPMAT_BF16=0"), False, False, None),
        ("moe_bf16_down_tier_a", ("LSI4_VK_MOE_BF16_MODE=1", "LSI4_VK_USE_COOPMAT_BF16=1"), False, False, ("desktop",)),
        ("moe_bf16_down_portable", ("LSI4_VK_MOE_BF16_MODE=1", "LSI4_VK_USE_COOPMAT_BF16=0"), False, False, None),
        ("moe_bf16_gate_up_n1", ("LSI4_VK_MOE_BF16_MODE=2", "LSI4_VK_USE_COOPMAT_BF16=0"), False, False, None),
        ("moe_bf16_down_n1", ("LSI4_VK_MOE_BF16_MODE=3", "LSI4_VK_USE_COOPMAT_BF16=0"), False, False, None),
        ("moe_bf16_gate_up_n1_generic", ("LSI4_VK_MOE_BF16_MODE=4", "LSI4_VK_USE_COOPMAT_BF16=0"), False, False, None),
        ("moe_bf16_down_n1_generic", ("LSI4_VK_MOE_BF16_MODE=5", "LSI4_VK_USE_COOPMAT_BF16=0"), False, False, None),
    ),
    "moe_fp16_fast_coop.comp": (
        ("moe_fp16_gate_up_tier_a", ("LSI4_VK_MOE_FP16_MODE=0", "LSI4_VK_USE_COOPMAT_FP16=1"), False, False, ("desktop",)),
        ("moe_fp16_gate_up_portable", ("LSI4_VK_MOE_FP16_MODE=0", "LSI4_VK_USE_COOPMAT_FP16=0"), False, False, None),
        ("moe_fp16_down_tier_a", ("LSI4_VK_MOE_FP16_MODE=1", "LSI4_VK_USE_COOPMAT_FP16=1"), False, False, ("desktop",)),
        ("moe_fp16_down_portable", ("LSI4_VK_MOE_FP16_MODE=1", "LSI4_VK_USE_COOPMAT_FP16=0"), False, False, None),
        ("moe_fp16_gate_up_n1", ("LSI4_VK_MOE_FP16_MODE=2", "LSI4_VK_USE_COOPMAT_FP16=0"), False, False, None),
        ("moe_fp16_down_n1", ("LSI4_VK_MOE_FP16_MODE=3", "LSI4_VK_USE_COOPMAT_FP16=0"), False, False, None),
        ("moe_fp16_gate_up_n1_generic", ("LSI4_VK_MOE_FP16_MODE=4", "LSI4_VK_USE_COOPMAT_FP16=0"), False, False, None),
        ("moe_fp16_down_n1_generic", ("LSI4_VK_MOE_FP16_MODE=5", "LSI4_VK_USE_COOPMAT_FP16=0"), False, False, None),
    ),
    "moe_dyadic_strict_fallback.comp": (
        ("moe_strict_gate_up_i64", ("LSI4_VK_MOE_STRICT_MODE=0",), False, False, None),
        ("moe_strict_down_i64", ("LSI4_VK_MOE_STRICT_MODE=1",), False, False, None),
        ("moe_strict_gate_up_u128", ("LSI4_VK_MOE_STRICT_MODE=2",), False, True, None),
        ("moe_strict_down_u128", ("LSI4_VK_MOE_STRICT_MODE=3",), False, True, None),
    ),
    "moe_fp32_dot.comp": (
        ("moe_fp32_dot_gate_up", ("LSI4_VK_MOE_FP32_DOT_MODE=0",), False, True, None),
        ("moe_fp32_dot_down", ("LSI4_VK_MOE_FP32_DOT_MODE=1",), False, True, None),
    ),
    "moe_int_dot.comp": (
        ("moe_int_dot_gate_up_tier_b", ("LSI4_VK_MOE_INT_DOT_MODE=0", "LSI4_VK_USE_INT_DOT=1"), False, False, None),
        ("moe_int_dot_gate_up_tier_c", ("LSI4_VK_MOE_INT_DOT_MODE=0", "LSI4_VK_USE_INT_DOT=0"), False, False, None),
        ("moe_int_dot_down_tier_b", ("LSI4_VK_MOE_INT_DOT_MODE=1", "LSI4_VK_USE_INT_DOT=1"), False, False, None),
        ("moe_int_dot_down_tier_c", ("LSI4_VK_MOE_INT_DOT_MODE=1", "LSI4_VK_USE_INT_DOT=0"), False, False, None),
    ),
    "moe_combine_rne.comp": (
        ("moe_combine_rne", (), True, False, None),
    ),
    # Phase V.5 Zero-Unpack Pure-Integer Conv1d/2d/3d shaders (4 files: 0 OpTypeFloat, 0 u128)
    "conv3d_im2col_b16.comp": (
        ("conv3d_im2col_b16", (), True, False, None),
    ),
    "conv3d_im2col_b32.comp": (
        ("conv3d_im2col_b32", (), True, False, None),
    ),
    "conv_nhwc_to_nchw_b16.comp": (
        ("conv_nhwc_to_nchw_b16", (), True, False, None),
    ),
    "conv_nhwc_to_nchw_b32.comp": (
        ("conv_nhwc_to_nchw_b32", (), True, False, None),
    ),
    # Phase V.55A Vendor-Neutral Vulkan 1.3 Backbone Shaders (4 files, 11 entrypoints x 2 profiles)
    "norm_ops.comp": (
        ("backbone_rmsnorm", ("LSI4_VK_NORM_MODE=0",), False, False, None),
        ("backbone_layernorm", ("LSI4_VK_NORM_MODE=1",), False, False, None),
        ("backbone_add2_rmsnorm", ("LSI4_VK_NORM_MODE=2",), False, False, None),
    ),
    "rope_and_kv_cache.comp": (
        ("rope_split_qkv_cache", ("LSI4_VK_ROPE_MODE=0",), False, False, None),
        ("rope_gptneox_interleaved_qkv_cache", ("LSI4_VK_ROPE_MODE=1",), False, False, None),
    ),
    "attention_ops.comp": (
        ("attn_decode_n1_gqa", ("LSI4_VK_ATTN_MODE=0",), False, False, None),
        ("attn_batched_gqa_or_bi", ("LSI4_VK_ATTN_MODE=1",), False, False, None),
    ),
    "elementwise_and_router.comp": (
        ("elem_swiglu_mul", ("LSI4_VK_ELEM_MODE=0",), False, False, None),
        ("elem_gelu", ("LSI4_VK_ELEM_MODE=1",), False, False, None),
        ("elem_residual_and_fusion", ("LSI4_VK_ELEM_MODE=2",), False, False, None),
        ("moe_topk_router_and_argmax", ("LSI4_VK_ELEM_MODE=3",), False, False, None),
    ),
    # Universal Pure-Integer BF16 BF16 two-plane (subfmt 32) 13-Shader Blueprint (UniversalVulkanRuntimeComplexity.lean)
    "bf16_two_plane_act_slice.comp": (
        ("activation_bf16_two_plane_slice", (), True, False, None),
    ),
    "bf16_two_plane_act_norm_finalize.comp": (
        ("activation_bf16_two_plane_norm_finalize", (), True, False, None),
    ),
    "gemv_bf16_two_plane_sdot.comp": (
        ("gemv_bf16_two_plane_sdot_tier_b", ("LSI4_VK_USE_INT_DOT=1",), True, False, None),
        ("gemv_bf16_two_plane_sdot_tier_c", ("LSI4_VK_USE_INT_DOT=0",), True, False, None),
    ),
    "gemv_bf16_two_plane_fused.comp": (
        ("gemv_bf16_two_plane_fused_tier_b", ("LSI4_VK_USE_INT_DOT=1",), True, False, None),
        ("gemv_bf16_two_plane_fused_tier_c", ("LSI4_VK_USE_INT_DOT=0",), True, False, None),
    ),
    "gemv_bf16_two_plane_fused_moe.comp": (
        ("gemv_bf16_two_plane_fused_moe_tier_b", ("LSI4_VK_USE_INT_DOT=1",), True, False, None),
        ("gemv_bf16_two_plane_fused_moe_tier_c", ("LSI4_VK_USE_INT_DOT=0",), True, False, None),
    ),
    "gemm_bf16_two_plane_sint8_coop.comp": (
        ("gemm_bf16_two_plane_dense_coop", ("LSI4_VK_USE_INT_DOT=1",), True, False, ("desktop",)),
    ),
    "gemm_bf16_two_plane_sint8_coop_moe.comp": (
        ("gemm_bf16_two_plane_dense_moe_coop", ("LSI4_VK_USE_INT_DOT=1",), True, False, ("desktop",)),
    ),
    "epilogue_bf16_two_plane_csr_rne.comp": (
        ("bf16_two_plane_epilogue_csr_rne", (), True, False, None),
    ),
    "bf16_two_plane_cold_uvec2.comp": (
        ("bf16_two_plane_cold_uvec2", (), True, False, None),
    ),
    "bf16_two_plane_cold_moe_uvec2.comp": (
        ("bf16_two_plane_cold_moe_uvec2", (), True, False, None),
    ),
    "embed_dequant_bf16_two_plane.comp": (
        ("embed_gather_bf16_two_plane", ("LSI4_VK_BF16_TWO_PLANE_EMBED_MODE=0",), True, False, None),
        ("dequant_bf16_two_plane_verify", ("LSI4_VK_BF16_TWO_PLANE_EMBED_MODE=1",), True, False, None),
    ),
    "funnel_bf16_two_plane_pass1_draft.comp": (
        ("funnel_pass3_bf16_two_plane_draft_tier_b", ("LSI4_VK_BF16_TWO_PLANE_DRAFT_COOP=0", "LSI4_VK_USE_INT_DOT=1"), True, False, None),
        ("funnel_pass3_bf16_two_plane_draft_tier_c", ("LSI4_VK_BF16_TWO_PLANE_DRAFT_COOP=0", "LSI4_VK_USE_INT_DOT=0"), True, False, None),
        ("funnel_pass3_bf16_two_plane_draft_coop", ("LSI4_VK_BF16_TWO_PLANE_DRAFT_COOP=1", "LSI4_VK_USE_INT_DOT=1"), True, False, ("desktop",)),
    ),
    "funnel_bf16_two_plane_pass2a_max_lb.comp": (
        ("funnel_pass3_bf16_two_plane_pass2a_max_lb", (), True, False, None),
    ),
    "funnel_bf16_two_plane_pass2b_filter_indirect.comp": (
        ("funnel_pass3_bf16_two_plane_pass2b_filter", (), True, False, None),
    ),
    "gemv_gemm_bf16_passthrough_int.comp": (
        ("gemv_passthrough_native_bf16_two_plane_tier_b", ("LSI4_VK_BF16_TWO_PLANE_PT_COOP=0", "LSI4_VK_USE_INT_DOT=1"), True, False, None),
        ("gemv_passthrough_native_bf16_two_plane_tier_c", ("LSI4_VK_BF16_TWO_PLANE_PT_COOP=0", "LSI4_VK_USE_INT_DOT=0"), True, False, None),
        ("gemv_passthrough_native_bf16_two_plane_coop", ("LSI4_VK_BF16_TWO_PLANE_PT_COOP=1", "LSI4_VK_USE_INT_DOT=1"), True, False, ("desktop",)),
    ),
    "conv_nd_im2col_gather.comp": (
        ("conv3d_nd_im2col_gather_bf16_two_plane", (), True, False, None),
    ),
    "moe_topk_route_combine.comp": (
        ("moe_strict_down_bf16_two_plane_topk_combine", (), True, False, None),
    ),
}

PROFILE_COMPILE_DEFINES: Dict[str, Tuple[str, ...]] = {
    "desktop": ("LSI4_VK_PROFILE_FULL=1", "LSI4_VK_USE_INT64=1", "LSI4_VK_USE_BDA=1"),
    "core13": ("LSI4_VK_PROFILE_FULL=0", "LSI4_VK_USE_INT64=0", "LSI4_VK_USE_BDA=0"),
}

PROFILE_SUFFIX: Dict[str, str] = {
    "desktop": "full",
    "core13": "core13",
}

INCLUDE_DIRECTIVE_RE = re.compile(r'^\s*#\s*include\s+["<]([^">]+)[">]', re.MULTILINE)
GLSL_BINDING_BLOCK_RE = re.compile(
    r"layout\s*\([^)]*\bbinding\s*=\s*(\d+)[^)]*\)\s*"
    r"(?:(?:readonly|writeonly|coherent|volatile|restrict|nonreadable|nonwritable)\s+)*"
    r"(?:buffer|uniform)\s+[A-Za-z_][A-Za-z0-9_]*\s*\{([^}]*)\}\s*([A-Za-z_][A-Za-z0-9_]*)?\s*;",
    re.DOTALL,
)


def _find_unused_source_bindings(cleaned_source: str) -> List[str]:
    """Detect declared `layout(... binding = N)` blocks never referenced in shader code (even if DCE'd by `glslc -O`)."""
    unused: List[str] = []
    for m in GLSL_BINDING_BLOCK_RE.finditer(cleaned_source):
        bind_idx = m.group(1)
        body = m.group(2)
        inst_name = m.group(3)
        outside = cleaned_source[: m.start()] + cleaned_source[m.end() :]
        if inst_name:
            if not re.search(rf"\b{re.escape(inst_name)}\b", outside):
                unused.append(f"binding={bind_idx} ({inst_name})")
        else:
            members = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*;", body)
            if members and not any(re.search(rf"\b{re.escape(mem)}\b", outside) for mem in members):
                unused.append(f"binding={bind_idx} (unnamed)")
    return unused


@dataclasses.dataclass(frozen=True)
class ShaderAuditPolicy:
    """Explicit per-shader static audit policy derived from file path and target profile."""

    shader_name: str
    rel_path: str
    profile: str = "desktop"  # "desktop" (<= 256) or "core13" (<= 128)
    require_no_contraction: bool = False
    allow_sqrt: bool = False
    forbid_all_floats: bool = False
    allow_u128: bool = False
    allow_tier_a_32k_shared: bool = False
    forbid_fma: bool = True
    allow_backbone_transcendentals: bool = False
    enforce_spec_local_size: bool = True
    forbid_runtime_int_div: bool = False
    is_bf16_two_plane_shader: bool = False


def _find_tool(env_key: str, default_name: str) -> str:
    """Locate a read-only Vulkan/SPIR-V CLI tool binary."""
    override = os.environ.get(env_key)
    if override and os.path.isfile(override):
        return override
    found = shutil.which(default_name)
    if found:
        return found
    usr_cand = os.path.join("/usr/bin", default_name)
    if os.path.isfile(usr_cand):
        return usr_cand
    raise FileNotFoundError(f"Required SPIR-V tool `{default_name}` not found (checked {env_key}, PATH, /usr/bin).")


def _strip_glsl_comments(src: str) -> str:
    """Strip `//` and `/* ... */` comments (preserving line numbers) before scanning directives/tokens."""
    no_block = re.sub(
        r"/\*.*?\*/",
        lambda m: "\n" * m.group(0).count("\n"),
        src,
        flags=re.DOTALL,
    )
    return re.sub(r"//[^\n]*", "", no_block)


def find_preprocessor_local_size_branches(
    src_path: str,
    search_dirs: Sequence[str],
) -> List[str]:
    """Scan `src_path` and all transitively included headers (pre-`glslc -E`)
    for forbidden `#if`/`#ifdef`/`#ifndef`/`#elif` branches on `LSI4_VK_LOCAL_SIZE_X` (`Core Rule 16`).
    """
    visited: Set[str] = set()
    hits: List[str] = []

    def _visit(path: str) -> None:
        real_p = os.path.realpath(path)
        if real_p in visited or not os.path.isfile(path):
            return
        visited.add(real_p)
        base = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as fh:
            cleaned = _strip_glsl_comments(fh.read())
        for lineno, line in enumerate(cleaned.splitlines(), start=1):
            if PP_LOCAL_SIZE_BRANCH_RE.match(line):
                hits.append(f"{base}:{lineno}: {line.strip()}")
        cur_dir = os.path.dirname(path)
        for m in INCLUDE_DIRECTIVE_RE.finditer(cleaned):
            inc_rel = m.group(1)
            for d in (cur_dir, *search_dirs):
                cand = os.path.join(d, inc_rel)
                if os.path.isfile(cand):
                    _visit(cand)
                    break

    _visit(src_path)
    return hits


def audit_sticky_header_isolation(include_dir: str) -> List[str]:
    """Verify each `sticky_int{32,64,128}_accumulator.glsl` header includes ONLY `common_types.glsl`."""
    violations: List[str] = []
    if not os.path.isdir(include_dir):
        return violations
    for hdr_name in STICKY_ISOLATED_HEADERS:
        hdr_path = os.path.join(include_dir, hdr_name)
        if not os.path.isfile(hdr_path):
            continue
        with open(hdr_path, "r", encoding="utf-8") as fh:
            cleaned = _strip_glsl_comments(fh.read())
        includes = [os.path.basename(m.group(1)) for m in INCLUDE_DIRECTIVE_RE.finditer(cleaned)]
        for inc in includes:
            if inc != "common_types.glsl":
                violations.append(
                    f"Header isolation violation in `{hdr_name}`: forbidden `#include \"{inc}\"` "
                    "(per-width accumulator headers may include ONLY `common_types.glsl`)."
                )
    return violations


def collect_transitive_includes(
    src_path: str,
    search_dirs: Sequence[str],
) -> Tuple[Set[str], str]:
    """Return `(included_basenames, concatenated_cleaned_source)` across the `#include` closure."""
    visited: Set[str] = set()
    included_basenames: Set[str] = set()
    cleaned_chunks: List[str] = []

    def _visit(path: str, is_root: bool) -> None:
        real_p = os.path.realpath(path)
        if real_p in visited:
            return
        visited.add(real_p)
        if not is_root:
            included_basenames.add(os.path.basename(path))
        with open(path, "r", encoding="utf-8") as fh:
            cleaned = _strip_glsl_comments(fh.read())
        cleaned_chunks.append(cleaned)
        cur_dir = os.path.dirname(path)
        for m in INCLUDE_DIRECTIVE_RE.finditer(cleaned):
            inc_rel = m.group(1)
            inc_base = os.path.basename(inc_rel)
            included_basenames.add(inc_base)
            for d in (cur_dir, *search_dirs):
                cand = os.path.join(d, inc_rel)
                if os.path.isfile(cand):
                    _visit(cand, is_root=False)
                    break

    _visit(src_path, is_root=True)
    return included_basenames, "\n".join(cleaned_chunks)


def infer_shader_policy(rel_path: str, included_headers: Set[str], profile: str = "desktop") -> ShaderAuditPolicy:
    """Derive the §5.1 static audit policy for a shader from its repository-relative path and includes."""
    norm_rel = rel_path.replace("\\", "/")
    base = os.path.basename(norm_rel)
    is_conv = norm_rel.startswith("conv/") or "/conv/" in norm_rel
    is_backbone = norm_rel.startswith("backbone/") or "/backbone/" in norm_rel
    is_bf16_two_plane = base in BF16_TWO_PLANE_SHADERS
    forbid_all_floats = is_conv or (base in ZERO_FLOAT_SHADERS)
    forbid_runtime_int_div = is_conv or is_bf16_two_plane
    require_no_contraction = (base in NO_CONTRACTION_SHADERS) or (
        "ieee754_chunk_epilogue.glsl" in included_headers
    )
    allow_sqrt = base in SQRT_ALLOWED_SHADERS
    allow_u128 = base in U128_ALLOWED_SHADERS
    return ShaderAuditPolicy(
        shader_name=base,
        rel_path=norm_rel,
        profile=profile,
        require_no_contraction=require_no_contraction,
        allow_sqrt=allow_sqrt,
        forbid_all_floats=forbid_all_floats,
        allow_u128=allow_u128,
        allow_tier_a_32k_shared=False,
        forbid_fma=True,
        allow_backbone_transcendentals=is_backbone,
        forbid_runtime_int_div=forbid_runtime_int_div,
        is_bf16_two_plane_shader=is_bf16_two_plane,
    )


def preprocess_shader_active_closure(
    src_path: str,
    include_dirs: Sequence[str],
    defines: Sequence[str] = (),
    cwd: Optional[str] = None,
) -> Tuple[Set[str], str]:
    """Preprocess `.comp` via `glslc -E` to collect active included headers and stripped source."""
    glslc = _find_tool("GLSLC", "glslc")
    effective_cwd = cwd or os.path.dirname(os.path.abspath(src_path))
    rel_src = os.path.relpath(os.path.abspath(src_path), effective_cwd)
    cmd = [glslc, "-E", "--target-env=vulkan1.3", "--target-spv=spv1.6"]
    for inc in include_dirs:
        if os.path.isdir(inc):
            cmd.extend(["-I", os.path.relpath(os.path.abspath(inc), effective_cwd)])
    for d in defines:
        cmd.append(f"-D{d}")
    cmd.append(rel_src)
    proc = subprocess.run(cmd, cwd=effective_cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"glslc -E failed for `{src_path}`:\n{proc.stderr or proc.stdout}")
    active_headers: Set[str] = set()
    for m in re.finditer(r'^\s*#\s*(?:line\s+)?\d+\s+"([^"]+)"', proc.stdout, re.MULTILINE):
        bn = os.path.basename(m.group(1))
        if bn.endswith(".glsl"):
            active_headers.add(bn)
    cleaned = _strip_glsl_comments(proc.stdout)
    return active_headers, cleaned


def compile_and_disassemble_shader(
    src_path: str,
    spv_out_path: str,
    include_dirs: Sequence[str],
    defines: Sequence[str] = (),
    extra_flags: Sequence[str] = (),
    cwd: Optional[str] = None,
) -> Tuple[bytes, str]:
    """Compile `.comp` -> `.spv` with `glslc`, validate via `spirv-val`, and disassemble via `spirv-dis`."""
    glslc = _find_tool("GLSLC", "glslc")
    spirv_val = _find_tool("SPIRV_VAL", "spirv-val")
    spirv_dis = _find_tool("SPIRV_DIS", "spirv-dis")

    os.makedirs(os.path.dirname(os.path.abspath(spv_out_path)), exist_ok=True)
    effective_cwd = cwd or os.path.dirname(os.path.abspath(src_path))
    rel_src = os.path.relpath(os.path.abspath(src_path), effective_cwd)
    rel_out = os.path.relpath(os.path.abspath(spv_out_path), effective_cwd)

    cmd_compile = [
        glslc,
        "-O",
        "--target-env=vulkan1.3",
        "--target-spv=spv1.6",
    ]
    for inc in include_dirs:
        if os.path.isdir(inc):
            cmd_compile.extend(["-I", os.path.relpath(os.path.abspath(inc), effective_cwd)])
    for d in defines:
        cmd_compile.append(f"-D{d}")
    cmd_compile.extend(extra_flags)
    cmd_compile.extend([rel_src, "-o", rel_out])

    p_comp = subprocess.run(cmd_compile, cwd=effective_cwd, capture_output=True, text=True, check=False)
    if p_comp.returncode != 0:
        raise RuntimeError(f"glslc failed for `{src_path}`:\n{p_comp.stderr or p_comp.stdout}")

    p_val = subprocess.run(
        [spirv_val, "--target-env", "vulkan1.3", spv_out_path],
        capture_output=True,
        text=True,
        check=False,
    )
    if p_val.returncode != 0:
        raise RuntimeError(f"spirv-val failed for `{spv_out_path}`:\n{p_val.stderr or p_val.stdout}")

    p_dis = subprocess.run(
        [spirv_dis, "--no-color", spv_out_path],
        capture_output=True,
        text=True,
        check=False,
    )
    if p_dis.returncode != 0:
        raise RuntimeError(f"spirv-dis failed for `{spv_out_path}`:\n{p_dis.stderr or p_dis.stdout}")

    with open(spv_out_path, "rb") as fh:
        spv_bytes = fh.read()
    return spv_bytes, p_dis.stdout


def _align_up(val: int, align: int) -> int:
    if align <= 1:
        return val
    return ((val + align - 1) // align) * align


def _u32(val: int) -> int:
    return val & 0xFFFFFFFF


def _i32(val: int) -> int:
    u = val & 0xFFFFFFFF
    return (u - 0x100000000) if (u & 0x80000000) else u


class SpirvDisasmAnalyzer:
    """Exact SSA parser over `spirv-dis` text to compute §5.1 metrics and detect hazards."""

    def __init__(self, disasm: str) -> None:
        self.disasm = disasm
        self.lines = disasm.splitlines()
        self.types: Dict[str, Tuple[str, List[str]]] = {}
        self.constants: Dict[str, int] = {}
        self.worst_case_constants: Dict[str, int] = {}
        self._const_insts: List[Tuple[str, str, str, List[str]]] = []
        self.has_coopmat_cap: bool = "OpCapability CooperativeMatrixKHR" in disasm
        self.decorations: Dict[str, List[Tuple[str, List[str]]]] = {}
        self.member_decorations: Dict[Tuple[str, int], Dict[str, List[str]]] = {}
        self.variables: Dict[str, Tuple[str, str]] = {}  # id -> (ptr_type_id, storage_class)
        self.local_size: Tuple[int, int, int] = (1, 1, 1)
        self.has_local_size_id: bool = False
        self.local_size_id_operands: Optional[Tuple[str, str, str]] = None
        self.local_size_x_spec_id: Optional[int] = None
        self.unresolved_workgroup_array_ids: List[str] = []
        self.no_contraction_ids: Set[str] = set()
        self.function_body_lines: List[str] = []
        self.op_strings: List[str] = []
        self.op_sources: List[str] = []
        self._parse()

    def _coerce_typed_int(self, val: int, res_ty: str) -> int:
        op, args = self.types.get(res_ty, ("", []))
        if op == "OpTypeBool":
            return 1 if val else 0
        if op == "OpTypeInt" and len(args) >= 2:
            bits, signed = int(args[0]), int(args[1])
            if bits == 32:
                return _i32(val) if signed == 1 else _u32(val)
            mask = (1 << bits) - 1
            u = val & mask
            if signed == 1 and (u & (1 << (bits - 1))):
                return u - (1 << bits)
            return u
        return val

    def _eval_spec_op(
        self,
        res_ty: str,
        sub_op: str,
        operands: List[str],
        cmap: Dict[str, int],
        comp_map: Dict[str, List[int]],
    ) -> Optional[int]:
        if sub_op == "CompositeExtract":
            if len(operands) >= 2 and operands[0] in comp_map:
                seq = comp_map[operands[0]]
                idx = int(operands[1], 0)
                if 0 <= idx < len(seq):
                    return seq[idx]
            return None

        vals: List[int] = []
        for op_id in operands:
            if op_id in cmap:
                vals.append(cmap[op_id])
            else:
                try:
                    vals.append(int(op_id, 0))
                except ValueError:
                    return None

        if len(vals) == 1:
            a = vals[0]
            if sub_op == "SNegate":
                return self._coerce_typed_int(-_i32(a), res_ty)
            if sub_op == "Not":
                return self._coerce_typed_int(~_u32(a), res_ty)
            if sub_op == "LogicalNot":
                return 0 if bool(a) else 1
            if sub_op in ("UConvert", "SConvert", "Bitcast"):
                return self._coerce_typed_int(a, res_ty)
            return None

        if len(vals) == 2:
            a, b = vals[0], vals[1]
            if sub_op == "IAdd":
                return self._coerce_typed_int(_u32(a) + _u32(b), res_ty)
            if sub_op == "ISub":
                return self._coerce_typed_int(_u32(a) - _u32(b), res_ty)
            if sub_op == "IMul":
                return self._coerce_typed_int(_u32(a) * _u32(b), res_ty)
            if sub_op == "UDiv":
                ub = _u32(b)
                return (_u32(a) // ub) if ub != 0 else 0
            if sub_op == "SDiv":
                ib = _i32(b)
                return self._coerce_typed_int(int(_i32(a) / ib) if ib != 0 else 0, res_ty)
            if sub_op == "UMod":
                ub = _u32(b)
                return (_u32(a) % ub) if ub != 0 else 0
            if sub_op == "SRem":
                ia, ib = _i32(a), _i32(b)
                return self._coerce_typed_int((ia - int(ia / ib) * ib) if ib != 0 else 0, res_ty)
            if sub_op == "SMod":
                ib = _i32(b)
                return self._coerce_typed_int((_i32(a) % ib) if ib != 0 else 0, res_ty)
            if sub_op == "ShiftRightLogical":
                return _u32(a) >> (_u32(b) & 31)
            if sub_op == "ShiftRightArithmetic":
                return self._coerce_typed_int(_i32(a) >> (_u32(b) & 31), res_ty)
            if sub_op == "ShiftLeftLogical":
                return self._coerce_typed_int(_u32(a) << (_u32(b) & 31), res_ty)
            if sub_op == "BitwiseOr":
                return self._coerce_typed_int(_u32(a) | _u32(b), res_ty)
            if sub_op == "BitwiseXor":
                return self._coerce_typed_int(_u32(a) ^ _u32(b), res_ty)
            if sub_op == "BitwiseAnd":
                return self._coerce_typed_int(_u32(a) & _u32(b), res_ty)
            if sub_op == "LogicalEqual":
                return 1 if (bool(a) == bool(b)) else 0
            if sub_op == "LogicalNotEqual":
                return 1 if (bool(a) != bool(b)) else 0
            if sub_op == "LogicalOr":
                return 1 if (bool(a) or bool(b)) else 0
            if sub_op == "LogicalAnd":
                return 1 if (bool(a) and bool(b)) else 0
            if sub_op == "IEqual":
                return 1 if (_u32(a) == _u32(b)) else 0
            if sub_op == "INotEqual":
                return 1 if (_u32(a) != _u32(b)) else 0
            if sub_op == "ULessThan":
                return 1 if (_u32(a) < _u32(b)) else 0
            if sub_op == "ULessThanEqual":
                return 1 if (_u32(a) <= _u32(b)) else 0
            if sub_op == "UGreaterThan":
                return 1 if (_u32(a) > _u32(b)) else 0
            if sub_op == "UGreaterThanEqual":
                return 1 if (_u32(a) >= _u32(b)) else 0
            if sub_op == "SLessThan":
                return 1 if (_i32(a) < _i32(b)) else 0
            if sub_op == "SLessThanEqual":
                return 1 if (_i32(a) <= _i32(b)) else 0
            if sub_op == "SGreaterThan":
                return 1 if (_i32(a) > _i32(b)) else 0
            if sub_op == "SGreaterThanEqual":
                return 1 if (_i32(a) >= _i32(b)) else 0
            return None

        if len(vals) == 3 and sub_op == "Select":
            return vals[1] if bool(vals[0]) else vals[2]

        return None

    def _evaluate_constant_table(
        self,
        const_insts: Sequence[Tuple[str, str, str, List[str]]],
        spec_overrides: Dict[int, int],
    ) -> Tuple[Dict[str, int], Dict[str, List[int]]]:
        cmap: Dict[str, int] = {}
        comp_map: Dict[str, List[int]] = {}
        for tid, op, res_ty, operands in const_insts:
            spec_id = self._get_decoration_int(tid, "SpecId")
            if op == "OpConstantTrue":
                cmap[tid] = 1
            elif op in ("OpConstantFalse", "OpConstantNull"):
                cmap[tid] = 0
            elif op == "OpConstant" and operands:
                try:
                    cmap[tid] = int(operands[0], 0)
                except ValueError:
                    pass
            elif op == "OpSpecConstantTrue":
                if spec_id is not None and spec_id in spec_overrides:
                    cmap[tid] = 1 if spec_overrides[spec_id] != 0 else 0
                else:
                    cmap[tid] = 1
            elif op == "OpSpecConstantFalse":
                if spec_id is not None and spec_id in spec_overrides:
                    cmap[tid] = 1 if spec_overrides[spec_id] != 0 else 0
                else:
                    cmap[tid] = 0
            elif op == "OpSpecConstant" and operands:
                if spec_id is not None and spec_id in spec_overrides:
                    cmap[tid] = self._coerce_typed_int(spec_overrides[spec_id], res_ty)
                else:
                    try:
                        cmap[tid] = int(operands[0], 0)
                    except ValueError:
                        pass
            elif op in ("OpConstantComposite", "OpSpecConstantComposite"):
                if all(o in cmap for o in operands):
                    comp_map[tid] = [cmap[o] for o in operands]
            elif op == "OpSpecConstantOp" and operands:
                val = self._eval_spec_op(res_ty, operands[0], operands[1:], cmap, comp_map)
                if val is not None:
                    cmap[tid] = val
        return cmap, comp_map

    def _parse(self) -> None:
        in_func = False
        const_insts: List[Tuple[str, str, str, List[str]]] = []
        raw_composites: Dict[str, List[str]] = {}
        for raw_line in self.lines:
            line = raw_line.strip()
            if not line or line.startswith(";"):
                continue

            if line.startswith("OpFunction "):
                in_func = True
            elif " = OpFunction " in line:
                in_func = True
            elif line == "OpFunctionEnd":
                in_func = False
                continue

            if in_func:
                self.function_body_lines.append(line)

            # Strings & debug source lines
            m_str = re.match(r"^(%\S+)\s*=\s*OpString\s+\"(.*)\"$", line)
            if m_str:
                self.op_strings.append(m_str.group(2))
                continue
            if line.startswith("OpSource "):
                self.op_sources.append(line)
                continue

            # Execution mode LocalSize / LocalSizeId (SPIR-V 1.6 specialization workgroup size)
            m_ls = re.match(r"^OpExecutionMode\s+%\S+\s+LocalSize\s+(\d+)\s+(\d+)\s+(\d+)$", line)
            if m_ls:
                self.local_size = (int(m_ls.group(1)), int(m_ls.group(2)), int(m_ls.group(3)))
                continue

            m_ls_id = re.match(
                r"^OpExecutionModeId\s+%\S+\s+LocalSizeId\s+(%\S+)\s+(%\S+)\s+(%\S+)$", line
            )
            if m_ls_id:
                self.has_local_size_id = True
                self.local_size_id_operands = (
                    m_ls_id.group(1),
                    m_ls_id.group(2),
                    m_ls_id.group(3),
                )
                continue

            # Decorations
            m_dec = re.match(r"^OpDecorate\s+(%\S+)\s+(\S+)(?:\s+(.*))?$", line)
            if m_dec:
                tid, dec_name = m_dec.group(1), m_dec.group(2)
                rest = m_dec.group(3).split() if m_dec.group(3) else []
                self.decorations.setdefault(tid, []).append((dec_name, rest))
                if dec_name == "NoContraction":
                    self.no_contraction_ids.add(tid)
                continue

            m_mdec = re.match(r"^OpMemberDecorate\s+(%\S+)\s+(\d+)\s+(\S+)(?:\s+(.*))?$", line)
            if m_mdec:
                tid, midx, dec_name = m_mdec.group(1), int(m_mdec.group(2)), m_mdec.group(3)
                rest = m_mdec.group(4).split() if m_mdec.group(4) else []
                self.member_decorations.setdefault((tid, midx), {})[dec_name] = rest
                continue

            # Type declarations
            m_ty = re.match(r"^(%\S+)\s*=\s*(OpType\w+)(?:\s+(.*))?$", line)
            if m_ty:
                tid, op = m_ty.group(1), m_ty.group(2)
                args = m_ty.group(3).split() if m_ty.group(3) else []
                self.types[tid] = (op, args)
                continue

            # Constants & Specialization Constants (scalar, boolean, composite, and OpSpecConstantOp)
            m_c = re.match(
                r"^(%\S+)\s*=\s*(Op(?:Spec)?Constant(?:True|False|Null|Composite|Op)?)\s+(%\S+)(?:\s+(.*))?$",
                line,
            )
            if m_c and not in_func:
                tid, op, res_ty = m_c.group(1), m_c.group(2), m_c.group(3)
                operands = m_c.group(4).split() if m_c.group(4) else []
                const_insts.append((tid, op, res_ty, operands))
                if op in ("OpConstantComposite", "OpSpecConstantComposite"):
                    raw_composites[tid] = operands
                continue

            # Module-scope variables
            m_var = re.match(r"^(%\S+)\s*=\s*OpVariable\s+(%\S+)\s+(\S+)", line)
            if m_var and not in_func:
                self.variables[m_var.group(1)] = (m_var.group(2), m_var.group(3))
                continue

        self._const_insts = const_insts
        self.constants, _ = self._evaluate_constant_table(const_insts, {})
        self.worst_case_constants, _ = self._evaluate_constant_table(
            const_insts, WORST_CASE_SPEC_CONSTANTS
        )

        if self.local_size_id_operands is not None:
            ix, iy, iz = self.local_size_id_operands
            self.local_size = (
                self.constants.get(ix, 1),
                self.constants.get(iy, 1),
                self.constants.get(iz, 1),
            )
            self.local_size_x_spec_id = self._get_decoration_int(ix, "SpecId")
        else:
            # Fallback check for pre-1.6 BuiltIn WorkgroupSize composite specialization
            for tid, decs in self.decorations.items():
                if any(dn == "BuiltIn" and da == ["WorkgroupSize"] for dn, da in decs):
                    comp_ops = raw_composites.get(tid, [])
                    if len(comp_ops) == 3:
                        ix, iy, iz = comp_ops[0], comp_ops[1], comp_ops[2]
                        sx = self._get_decoration_int(ix, "SpecId")
                        if sx is not None:
                            self.has_local_size_id = True
                            self.local_size_id_operands = (ix, iy, iz)
                            self.local_size_x_spec_id = sx
                            self.local_size = (
                                self.constants.get(ix, 1),
                                self.constants.get(iy, 1),
                                self.constants.get(iz, 1),
                            )
                    break

    def _get_decoration_int(self, tid: str, dec_name: str) -> Optional[int]:
        for name, args in self.decorations.get(tid, []):
            if name == dec_name and args:
                try:
                    return int(args[0])
                except ValueError:
                    return None
        return None

    def sizeof_type(
        self,
        tid: str,
        const_map: Optional[Dict[str, int]] = None,
        track_unresolved_wg: bool = False,
    ) -> Tuple[int, int]:
        """Return `(byte_size, natural_alignment)` for SPIR-V type `%tid`."""
        cmap = const_map if const_map is not None else self.constants
        if tid not in self.types:
            return (4, 4)
        op, args = self.types[tid]
        if op in ("OpTypeInt", "OpTypeFloat"):
            bits = int(args[0])
            sz = max(1, bits // 8)
            return (sz, sz)
        if op == "OpTypeBool":
            return (4, 4)
        if op == "OpTypeVector":
            elem_sz, _ = self.sizeof_type(args[0], cmap, track_unresolved_wg)
            cnt = int(args[1])
            align = elem_sz * (4 if cnt == 3 else cnt)
            return (elem_sz * cnt, align)
        if op == "OpTypeMatrix":
            col_sz, col_align = self.sizeof_type(args[0], cmap, track_unresolved_wg)
            cols = int(args[1])
            return (col_sz * cols, col_align)
        if op == "OpTypeArray":
            elem_sz, elem_align = self.sizeof_type(args[0], cmap, track_unresolved_wg)
            stride = self._get_decoration_int(tid, "ArrayStride") or _align_up(elem_sz, elem_align)
            if args[1] not in cmap and track_unresolved_wg:
                if args[1] not in self.unresolved_workgroup_array_ids:
                    self.unresolved_workgroup_array_ids.append(args[1])
            length = cmap.get(args[1], 1)
            return (stride * max(length, 0), elem_align)
        if op == "OpTypeStruct":
            max_align = 1
            cur_end = 0
            for idx, m_tid in enumerate(args):
                m_sz, m_align = self.sizeof_type(m_tid, cmap, track_unresolved_wg)
                max_align = max(max_align, m_align)
                m_dec = self.member_decorations.get((tid, idx), {})
                if "Offset" in m_dec:
                    off = int(m_dec["Offset"][0])
                else:
                    off = _align_up(cur_end, m_align)
                if "MatrixStride" in m_dec and m_tid in self.types and self.types[m_tid][0] == "OpTypeMatrix":
                    mat_stride = int(m_dec["MatrixStride"][0])
                    cols = int(self.types[m_tid][1][1])
                    m_sz = mat_stride * cols
                cur_end = max(cur_end, off + m_sz)
            return (_align_up(cur_end, max_align), max_align)
        return (0, 1)

    def push_constant_bytes(self) -> int:
        total = 0
        for _vid, (ptr_ty, sclass) in self.variables.items():
            if sclass != "PushConstant":
                continue
            if ptr_ty in self.types and self.types[ptr_ty][0] == "OpTypePointer":
                pointee = self.types[ptr_ty][1][1]
                sz, _ = self.sizeof_type(pointee, self.constants)
                total += sz
        return total

    def shared_memory_bytes(
        self,
        spec_profiles: Optional[Sequence[Dict[int, int]]] = None,
    ) -> int:
        profiles = (
            spec_profiles
            if spec_profiles is not None
            else (
                WORST_CASE_LEGACY_COOP_SPEC_PROFILES
                if self.has_coopmat_cap
                else WORST_CASE_NONCOOP_SPEC_PROFILES
            )
        )
        const_tables: List[Dict[str, int]] = [self.constants]
        for prof_ov in profiles:
            cm, _ = self._evaluate_constant_table(self._const_insts, prof_ov)
            const_tables.append(cm)

        max_total = 0
        for cmap in const_tables:
            total = 0
            for _vid, (ptr_ty, sclass) in self.variables.items():
                if sclass != "Workgroup":
                    continue
                if ptr_ty in self.types and self.types[ptr_ty][0] == "OpTypePointer":
                    pointee = self.types[ptr_ty][1][1]
                    sz, _ = self.sizeof_type(pointee, cmap, track_unresolved_wg=True)
                    total += sz
            if total > max_total:
                max_total = total
        return max_total

    def binding_usage(self) -> Tuple[List[str], List[str]]:
        """Return `(used_binding_ids, unused_binding_ids)` across all Uniform/StorageBuffer bindings."""
        func_body_text = "\n".join(self.function_body_lines)
        used: List[str] = []
        unused: List[str] = []
        for vid, (_ptr_ty, sclass) in sorted(self.variables.items()):
            if sclass not in ("StorageBuffer", "Uniform"):
                continue
            if self._get_decoration_int(vid, "Binding") is None:
                continue
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(vid)}(?![A-Za-z0-9_])", func_body_text):
                used.append(vid)
            else:
                unused.append(vid)
        return used, unused

    def float_contractable_ops_missing_no_contraction(self) -> List[str]:
        """Return SSA IDs of non-CoopMat `OpFAdd`/`OpFSub`/`OpFMul` lacking `OpDecorate %id NoContraction`."""
        missing: List[str] = []
        for line in self.function_body_lines:
            m = re.match(r"^(%\S+)\s*=\s*(OpFAdd|OpFSub|OpFMul)\s+(%\S+)\b", line)
            if m and m.group(1) not in self.no_contraction_ids:
                ty_op = self.types.get(m.group(3), ("", []))[0]
                if ty_op != "OpTypeCooperativeMatrixKHR":
                    missing.append(f"{m.group(1)} ({m.group(2)})")
        return missing


def audit_spirv_disassembly(
    spv_bytes: bytes,
    disasm: str,
    policy: ShaderAuditPolicy,
    included_headers: Set[str],
    cleaned_source: str,
    preproc_local_size_branches: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, object], List[str]]:
    """Run every §5.1 static gate over a compiled `.spv` + `spirv-dis` + GLSL `#include` closure."""
    analyzer = SpirvDisasmAnalyzer(disasm)
    violations: List[str] = []

    # 1. Workgroup size limits & Core Rule 16 LocalSizeId / preprocessor checks
    lx, ly, lz = analyzer.local_size
    wg_invocations = lx * ly * lz
    max_wg = MAX_CORE13_LOCAL_SIZE if policy.profile == "core13" else MAX_DESKTOP_LOCAL_SIZE
    if wg_invocations > max_wg:
        violations.append(
            f"LocalSize limit exceeded: {lx}x{ly}x{lz} = {wg_invocations} > {max_wg} ({policy.profile} profile)."
        )

    if preproc_local_size_branches is not None:
        eff_pp_branches = list(preproc_local_size_branches)
    else:
        eff_pp_branches = [
            m_pp.group(0).strip() for m_pp in PP_LOCAL_SIZE_BRANCH_RE.finditer(cleaned_source)
        ]

    if policy.enforce_spec_local_size:
        if eff_pp_branches:
            violations.append(
                "Core Rule 16 violation: forbidden `#if`/`#ifdef`/`#elif` preprocessor branch on "
                f"`LSI4_VK_LOCAL_SIZE_X` ({'; '.join(eff_pp_branches[:4])})."
            )
        if not analyzer.has_local_size_id or analyzer.local_size_x_spec_id != 5:
            violations.append(
                "Core Rule 16 violation: missing `OpExecutionModeId ... LocalSizeId` bound to "
                f"`SpecId = 5` (got local_size_x_spec_id={analyzer.local_size_x_spec_id!r}); "
                "use `LSI4_VK_DECLARE_LOCAL_SIZE_1D()` or `local_size_x_id = 5`."
            )

    # 2. Push-constant size limit (<= 128 B)
    pc_bytes = analyzer.push_constant_bytes()
    if pc_bytes > MAX_PUSH_CONSTANT_BYTES:
        violations.append(f"PushConstant size exceeded: {pc_bytes} B > {MAX_PUSH_CONSTANT_BYTES} B.")

    # 3. Shared-memory limit (<= 16,384 B default, <= 32,768 B gated Tier A, multi-profile SpecConst evaluated)
    if analyzer.has_coopmat_cap:
        eff_spec_profiles = (
            WORST_CASE_BF16_TWO_PLANE_COOP_SPEC_PROFILES
            if policy.is_bf16_two_plane_shader
            else WORST_CASE_LEGACY_COOP_SPEC_PROFILES
        )
    else:
        eff_spec_profiles = WORST_CASE_NONCOOP_SPEC_PROFILES
    shared_bytes = analyzer.shared_memory_bytes(eff_spec_profiles)
    if analyzer.unresolved_workgroup_array_ids:
        violations.append(
            "Unresolved Workgroup shared-memory array length SSA IDs: "
            f"{', '.join(analyzer.unresolved_workgroup_array_ids)}."
        )
    max_shared = MAX_TIER_A_SHARED_BYTES if policy.allow_tier_a_32k_shared else MAX_DEFAULT_SHARED_BYTES
    if shared_bytes > max_shared:
        violations.append(f"Workgroup shared memory exceeded: {shared_bytes} B > {max_shared} B.")

    # 4. Zero unused storage/uniform bindings (both SPIR-V OpVariable and GLSL source/DCE check)
    used_bindings, unused_bindings = analyzer.binding_usage()
    source_unused = _find_unused_source_bindings(cleaned_source)
    all_unused = sorted(set(unused_bindings + source_unused))
    if all_unused:
        violations.append(f"Unused descriptor bindings detected: {', '.join(all_unused)}.")

    # 5. OpNoContraction enforcement + Fma ban + fast packed-float inline pre_csr gate
    is_packed_fast_entry = any(policy.shader_name.startswith(p) for p in PACKED_FLOAT_FAST_ENTRY_PREFIXES)
    missing_nc: List[str] = []
    if policy.require_no_contraction or is_packed_fast_entry:
        missing_nc = analyzer.float_contractable_ops_missing_no_contraction()
        if missing_nc:
            violations.append(
                f"Missing OpNoContraction decoration on non-contracted float ops: {', '.join(missing_nc[:8])}."
            )
    if is_packed_fast_entry:
        has_csr_epilogue = (
            ("csr_acc" in cleaned_source)
            or ("LSI4_VK_MOE_AUX_CSR" in cleaned_source)
            or ("csr_ro_buf" in cleaned_source)
        )
        if has_csr_epilogue and ("pre_csr" not in cleaned_source):
            violations.append(
                f"Fast packed BF16/FP16 shader `{policy.shader_name}` references CSR without inline `pre_csr` patching."
            )

    fma_hits = len(re.findall(r"\bOpExtInst\b[^\n]*\bFma\b", disasm))
    if policy.forbid_fma and fma_hits > 0:
        violations.append(f"Forbidden `OpExtInst ... Fma` detected ({fma_hits} hits).")

    # 6. Zero division / transcendental hazards
    fdiv_hits = len(re.findall(r"\bOpFDiv\b", disasm))
    fmod_hits = len(re.findall(r"\bOpFMod\b", disasm))
    frem_hits = len(re.findall(r"\bOpFRem\b", disasm))
    inv_sqrt_hits = len(re.findall(r"\bOpExtInst\b[^\n]*\bInverseSqrt\b", disasm))
    sqrt_hits = len(re.findall(r"\bOpExtInst\b[^\n]*\bSqrt\b", disasm))

    if fdiv_hits > 0 and not policy.allow_backbone_transcendentals:
        violations.append(f"Forbidden `OpFDiv` hazard detected ({fdiv_hits} hits).")
    if fmod_hits > 0:
        violations.append(f"Forbidden `OpFMod` hazard detected ({fmod_hits} hits).")
    if frem_hits > 0:
        violations.append(f"Forbidden `OpFRem` hazard detected ({frem_hits} hits).")
    if inv_sqrt_hits > 0 and not policy.allow_backbone_transcendentals:
        violations.append(f"Forbidden `OpExtInst ... InverseSqrt` hazard detected ({inv_sqrt_hits} hits).")
    if sqrt_hits > 0 and not (policy.allow_sqrt or policy.allow_backbone_transcendentals):
        violations.append(
            f"Forbidden `OpExtInst ... Sqrt` detected ({sqrt_hits} hits; permitted ONLY in funnel_pass2_norm_mark.comp or backbone/*.comp)."
        )

    # 7. Zero-float pure-integer enforcement & static runtime integer-division ban (S10-F2)
    float_type_or_op_hits = len(FORBIDDEN_FLOAT_OPS_ZERO_FLOAT_RE.findall(disasm))
    if policy.forbid_all_floats and float_type_or_op_hits > 0:
        violations.append(
            f"Pure-integer zero-float violation: detected {float_type_or_op_hits} OpTypeFloat/float instructions."
        )

    runtime_int_div_hits = sum(
        len(FORBIDDEN_RUNTIME_INT_DIV_RE.findall(ln)) for ln in analyzer.function_body_lines
    )
    if policy.forbid_runtime_int_div and runtime_int_div_hits > 0:
        violations.append(
            f"Forbidden runtime integer division/modulo (`OpUDiv`/`OpUMod`/`OpSDiv`/`OpSRem`) "
            f"detected inside function body ({runtime_int_div_hits} hits)."
        )

    # 8. Strict u128 isolation in fast / non-FP32 shaders
    if not policy.allow_u128:
        leaked_hdrs = sorted(included_headers.intersection(U128_ONLY_HEADERS))
        if leaked_hdrs:
            violations.append(
                f"Forbidden u128 header leak in non-FP32 shader: {', '.join(leaked_hdrs)}."
            )
        leaked_syms = sorted(set(U128_SYMBOL_RE.findall(cleaned_source)))
        if leaked_syms:
            violations.append(
                f"Forbidden u128 helper symbol leak in non-FP32 shader: {', '.join(leaked_syms[:8])}."
            )

    # 8b. Core-1.3 minimum-spec capability gate (0 Int64/Int8/Int16/8bit/16bit storage/BDA)
    core13_cap_leaks: List[str] = []
    if policy.profile == "core13":
        core13_cap_leaks = sorted(set(CORE13_FORBIDDEN_CAPABILITIES_RE.findall(disasm)))
        if core13_cap_leaks:
            violations.append(
                f"Core13 forbidden SPIR-V capability detected: {', '.join(core13_cap_leaks)}."
            )

    # 9. Zero local filesystem paths in OpString / OpSource / raw .spv bytes
    path_leaks: List[str] = []
    for s in (*analyzer.op_strings, *analyzer.op_sources):
        for tok in _FORBIDDEN_PATH_TOKENS:
            if tok in s:
                path_leaks.append(f"OpString/OpSource contains `{tok}`")
    for tok in _FORBIDDEN_PATH_TOKENS:
        if tok.encode("utf-8") in spv_bytes:
            path_leaks.append(f"SPIR-V binary contains `{tok}`")
    if path_leaks:
        violations.append(f"Local filesystem/quarantined path leak detected: {', '.join(sorted(set(path_leaks)))}.")

    receipt: Dict[str, object] = {
        "shader": policy.shader_name,
        "rel_path": policy.rel_path,
        "profile": policy.profile,
        "sha256": hashlib.sha256(spv_bytes).hexdigest(),
        "spv_bytes": len(spv_bytes),
        "local_size": [lx, ly, lz],
        "local_size_x_spec_id": analyzer.local_size_x_spec_id,
        "workgroup_invocations": wg_invocations,
        "push_constant_bytes": pc_bytes,
        "shared_memory_bytes": shared_bytes,
        "bindings_used": len(used_bindings),
        "bindings_unused": len(all_unused),
        "hazards": {
            "OpFDiv": fdiv_hits,
            "OpFMod": fmod_hits,
            "OpFRem": frem_hits,
            "InverseSqrt": inv_sqrt_hits,
            "Sqrt": sqrt_hits,
            "Fma": fma_hits,
            "missing_OpNoContraction": len(missing_nc),
            "zero_float_violations": float_type_or_op_hits if policy.forbid_all_floats else 0,
            "runtime_int_div": runtime_int_div_hits,
            "pp_local_size_branches": len(eff_pp_branches),
        },
        "status": "PASS" if not violations else "FAIL",
        "violations": violations,
    }
    return receipt, violations


def build_and_audit_tree(
    root_dir: str = ROOT_DIR,
    profile: str = "both",
    require_shaders: bool = False,
    enforce_spec_local_size: bool = True,
) -> Dict[str, object]:
    """Compile and audit all `.comp` shaders under `root_dir`, writing manifest and audit JSON."""
    include_dir = os.path.join(root_dir, "include")
    common_dir = os.path.join(root_dir, "common")
    bin_dir = os.path.join(root_dir, "bin")
    manifest_path = os.path.join(bin_dir, "manifest.json")
    audit_path = os.path.join(root_dir, "VULKAN_SPIRV_AUDIT.json")

    header_violations = audit_sticky_header_isolation(include_dir)
    if header_violations:
        raise RuntimeError("Header isolation audit failed:\n  - " + "\n  - ".join(header_violations))

    shader_files: List[Tuple[str, str]] = []
    for sub in SHADER_SUBDIRS:
        sub_dir = os.path.join(root_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        for fname in sorted(os.listdir(sub_dir)):
            if fname.endswith(".comp"):
                abs_p = os.path.join(sub_dir, fname)
                rel_p = os.path.join(sub, fname).replace("\\", "/")
                shader_files.append((rel_p, abs_p))

    if not shader_files and require_shaders:
        raise RuntimeError(f"No `.comp` shaders found under `{root_dir}`.")

    profiles_to_build = ("desktop", "core13") if profile == "both" else (profile,)
    receipts: List[Dict[str, object]] = []
    manifest_entries: Dict[str, Dict[str, object]] = {}
    all_failures: List[str] = []

    build_jobs: List[Tuple[str, str, Tuple[str, ...], str, Tuple[str, ...], Optional[bool], Optional[bool], str]] = []
    for rel_p, abs_p in shader_files:
        base_name = os.path.basename(rel_p)
        stem = os.path.splitext(base_name)[0]
        variants = SHADER_VARIANTS.get(base_name, ((stem, (), None, None, None),))
        pp_local_size_hits = tuple(
            find_preprocessor_local_size_branches(abs_p, (include_dir, common_dir))
        )

        for entry_name, variant_defs, forbid_floats_ov, allow_u128_ov, profs_ov in variants:
            eff_profiles = (
                tuple(p for p in profiles_to_build if p in profs_ov)
                if profs_ov is not None
                else profiles_to_build
            )
            for prof in eff_profiles:
                merged_map: Dict[str, str] = {}
                for d in (*PROFILE_COMPILE_DEFINES[prof], *variant_defs):
                    k_def = d.split("=", 1)[0]
                    merged_map[k_def] = d
                defines = tuple(merged_map.values())
                build_jobs.append(
                    (
                        rel_p,
                        abs_p,
                        pp_local_size_hits,
                        entry_name,
                        defines,
                        forbid_floats_ov,
                        allow_u128_ov,
                        prof,
                    )
                )

    if shader_files:
        os.makedirs(bin_dir, exist_ok=True)

    def _compile_one_job(
        job: Tuple[str, str, Tuple[str, ...], str, Tuple[str, ...], Optional[bool], Optional[bool], str],
    ) -> Tuple[str, str, str, str, Dict[str, object], List[str]]:
        (
            rel_p,
            abs_p,
            pp_local_size_hits,
            entry_name,
            defines,
            forbid_floats_ov,
            allow_u128_ov,
            prof,
        ) = job
        inc_hdrs, cleaned_src = preprocess_shader_active_closure(
            abs_p, (include_dir, common_dir), defines=defines, cwd=root_dir
        )
        policy = infer_shader_policy(rel_p, inc_hdrs, profile=prof)
        policy = dataclasses.replace(
            policy,
            shader_name=entry_name,
            forbid_all_floats=(
                forbid_floats_ov if forbid_floats_ov is not None else policy.forbid_all_floats
            ),
            allow_u128=(allow_u128_ov if allow_u128_ov is not None else policy.allow_u128),
            enforce_spec_local_size=enforce_spec_local_size,
        )
        suffix = PROFILE_SUFFIX[prof]
        key_name = f"{entry_name}_{suffix}"
        spv_name = f"{key_name}.spv"
        spv_path = os.path.join(bin_dir, spv_name)

        spv_bytes, disasm = compile_and_disassemble_shader(
            src_path=abs_p,
            spv_out_path=spv_path,
            include_dirs=(include_dir, common_dir),
            defines=defines,
            cwd=root_dir,
        )
        receipt, violations = audit_spirv_disassembly(
            spv_bytes=spv_bytes,
            disasm=disasm,
            policy=policy,
            included_headers=inc_hdrs,
            cleaned_source=cleaned_src,
            preproc_local_size_branches=list(pp_local_size_hits),
        )
        receipt["entrypoint"] = entry_name
        receipt["manifest_key"] = key_name
        receipt["spv"] = spv_name
        return rel_p, entry_name, prof, suffix, receipt, violations

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        ordered_results = list(pool.map(_compile_one_job, build_jobs))

    for rel_p, entry_name, prof, suffix, receipt, violations in ordered_results:
        key_name = str(receipt["manifest_key"])
        spv_name = str(receipt["spv"])
        receipts.append(receipt)
        if violations:
            all_failures.append(f"{rel_p} [{key_name}]: " + "; ".join(violations))
        else:
            manifest_entries[key_name] = {
                "entrypoint": entry_name,
                "rel_source": rel_p,
                "spv": spv_name,
                "sha256": receipt["sha256"],
                "spv_bytes": receipt["spv_bytes"],
                "profile": prof,
                "storage_profile": suffix,
                "local_size": receipt["local_size"],
                "push_constant_bytes": receipt["push_constant_bytes"],
                "shared_memory_bytes": receipt["shared_memory_bytes"],
            }

    if all_failures:
        raise RuntimeError("SPIR-V static audit failed:\n  - " + "\n  - ".join(all_failures))

    summary = {
        "schema_version": 1,
        "target_env": "vulkan1.3",
        "target_spv": "spv1.6",
        "profile": profile,
        "shader_count": len(receipts),
        "header_isolation_status": "PASS",
        "shaders": receipts,
    }

    if shader_files:
        os.makedirs(bin_dir, exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "schema_version": 1,
                    "target_env": "vulkan1.3",
                    "target_spv": "spv1.6",
                    "entrypoints": manifest_entries,
                },
                fh,
                indent=2,
                sort_keys=True,
            )
            fh.write("\n")
        with open(audit_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, sort_keys=True)
            fh.write("\n")

    return summary


def run_self_test(tmp_root: str) -> Dict[str, object]:
    """Run synthetic passing and injected-failure SPIR-V audit fixtures under `tmp_root` and clean up."""
    work_dir = os.path.abspath(tmp_root)
    inc_dir = os.path.join(work_dir, "include")
    com_dir = os.path.join(work_dir, "common")
    src_dir = os.path.join(work_dir, "shaders")
    spv_dir = os.path.join(work_dir, "spv")

    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    os.makedirs(inc_dir, exist_ok=True)
    os.makedirs(com_dir, exist_ok=True)
    os.makedirs(src_dir, exist_ok=True)
    os.makedirs(spv_dir, exist_ok=True)

    try:
        # Synthetic clean headers testing per-width accumulator isolation & Core Rule 16 spec constants
        with open(os.path.join(inc_dir, "common_types.glsl"), "w", encoding="utf-8") as fh:
            fh.write(
                "#define LSI4_TEST_OK 1\n"
                "#ifndef LSI4_VK_USE_INT64\n"
                "#define LSI4_VK_USE_INT64 0\n"
                "#endif\n"
                "#ifndef LSI4_VK_DEFAULT_LOCAL_SIZE_X\n"
                "#if LSI4_VK_USE_INT64 == 1\n"
                "#define LSI4_VK_DEFAULT_LOCAL_SIZE_X 256\n"
                "#else\n"
                "#define LSI4_VK_DEFAULT_LOCAL_SIZE_X 128\n"
                "#endif\n"
                "#endif\n"
                "layout(constant_id = 3) const uint LSI4_VK_SPEC_SUBGROUP_SIZE = 32u;\n"
                "layout(constant_id = 4) const uint LSI4_VK_SPEC_STORAGE_FLAGS = 0u;\n"
                "layout(constant_id = 5) const uint LSI4_VK_SPEC_LOCAL_SIZE_X = uint(LSI4_VK_DEFAULT_LOCAL_SIZE_X);\n"
                "const bool LSI4_VK_SPEC_IS_SG32 = (LSI4_VK_SPEC_SUBGROUP_SIZE == 32u);\n"
                "const uint LSI4_VK_SPEC_NUM_SUBGROUPS = LSI4_VK_SPEC_LOCAL_SIZE_X / LSI4_VK_SPEC_SUBGROUP_SIZE;\n"
                "const uint LSI4_VK_SPEC_K_SPLITS = LSI4_VK_SPEC_LOCAL_SIZE_X >> 5u;\n"
                "#define LSI4_VK_DECLARE_LOCAL_SIZE_1D() layout(local_size_x = LSI4_VK_DEFAULT_LOCAL_SIZE_X, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;\n"
                "#define LSI4_VK_DECLARE_FIXED_LOCAL_SIZE_1D(FIXED_X) layout(local_size_x = FIXED_X, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;\n"
            )
        with open(os.path.join(inc_dir, "sticky_int32_accumulator.glsl"), "w", encoding="utf-8") as fh:
            fh.write('#include "common_types.glsl"\nstruct StickyAccI32 { int acc; int exp2; };\n')
        with open(os.path.join(inc_dir, "sticky_int64_accumulator.glsl"), "w", encoding="utf-8") as fh:
            fh.write('#include "common_types.glsl"\nstruct StickyAccI64 { uvec2 acc; int exp2; };\n')
        with open(os.path.join(inc_dir, "sticky_int128_accumulator.glsl"), "w", encoding="utf-8") as fh:
            fh.write('#include "common_types.glsl"\nstruct StickySuperAccI128 { uvec4 acc; int exp2; };\n')
        with open(os.path.join(com_dir, "ieee754_chunk_epilogue.glsl"), "w", encoding="utf-8") as fh:
            fh.write("float noncontracted_add(float a, float b) { precise float r = a + b; return r; }\n")

        # 1. Verify clean header isolation passes (both synthetic and repository gpu_vulkan/include)
        clean_hdr_viols = audit_sticky_header_isolation(inc_dir) + audit_sticky_header_isolation(INCLUDE_DIR)
        assert not clean_hdr_viols, f"Expected 0 clean header violations, got: {clean_hdr_viols}"

        # 2. Verify injected cross-width include in sticky_int32_accumulator.glsl fails
        bad_inc_dir = os.path.join(work_dir, "bad_include")
        os.makedirs(bad_inc_dir, exist_ok=True)
        with open(os.path.join(bad_inc_dir, "sticky_int32_accumulator.glsl"), "w", encoding="utf-8") as fh:
            fh.write('#include "sticky_int64_accumulator.glsl"\n')
        bad_hdr_viols = audit_sticky_header_isolation(bad_inc_dir)
        assert bad_hdr_viols, "Expected cross-width header isolation violation, got PASS"

        leaked_path = "/" + "home" + "/synthetic_leak/shader.comp"

        fixtures: List[Tuple[str, str, ShaderAuditPolicy, Sequence[str], Optional[str]]] = [
            # Passing fixtures (Core Rule 16 enforce_spec_local_size=True active on all self-tests)
            (
                "clean_precise_gemv",
                """#version 460
#include "sticky_int32_accumulator.glsl"
#include "ieee754_chunk_epilogue.glsl"
LSI4_VK_DECLARE_FIXED_LOCAL_SIZE_1D(256)
layout(push_constant) uniform PushArgs { uint n; float scale; } push_consts;
layout(set = 0, binding = 0) readonly buffer InBuf { float x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y[]; } out_buf;
shared float s_buf[LSI4_VK_SPEC_LOCAL_SIZE_X];
void main() {
    uint gid = gl_GlobalInvocationID.x;
    uint lid = gl_LocalInvocationID.x;
    precise float v = (gid < push_consts.n) ? (in_buf.x[gid] * push_consts.scale) : 0.0;
    s_buf[lid] = v;
    barrier();
    if (lid == 0u && gid < push_consts.n) {
        precise float acc = noncontracted_add(s_buf[0], s_buf[1]);
        out_buf.y[gid] = acc;
    }
}
""",
                ShaderAuditPolicy("gemv_prequant_vdot.comp", "gemv/gemv_prequant_vdot.comp", "desktop",
                                  require_no_contraction=True, allow_sqrt=False, forbid_all_floats=False,
                                  allow_u128=False, enforce_spec_local_size=True),
                (),
                None,
            ),
            (
                "clean_conv_pure_int",
                """#version 460
#include "common_types.glsl"
LSI4_VK_DECLARE_LOCAL_SIZE_1D();
layout(push_constant) uniform ConvPush { uint n; uint d; uint recip_m; } push_consts;
layout(set = 0, binding = 0) readonly buffer InBuf { uint x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { uint y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid < push_consts.n) {
        uint v = in_buf.x[gid];
        uint q0, lo;
        umulExtended(v, push_consts.recip_m, q0, lo);
        uint r0 = v - q0 * push_consts.d;
        uint adj = uint(r0 >= push_consts.d);
        out_buf.y[gid] = (q0 + adj) ^ (r0 - adj * push_consts.d);
    }
}
""",
                ShaderAuditPolicy("conv3d_im2col_b32.comp", "conv/conv3d_im2col_b32.comp", "core13",
                                  require_no_contraction=False, allow_sqrt=False, forbid_all_floats=True,
                                  allow_u128=False, enforce_spec_local_size=True),
                (),
                None,
            ),
            (
                "clean_funnel_pass2_sqrt",
                """#version 460
layout(local_size_x = 128, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InBuf { float x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    precise float s = in_buf.x[gid] * in_buf.x[gid];
    out_buf.y[gid] = sqrt(s);
}
""",
                ShaderAuditPolicy("funnel_pass2_norm_mark.comp", "funnel/funnel_pass2_norm_mark.comp", "core13",
                                  require_no_contraction=True, allow_sqrt=True, forbid_all_floats=False,
                                  allow_u128=False, enforce_spec_local_size=True),
                (),
                None,
            ),
            (
                "clean_u128_fp32_allowed",
                """#version 460
#include "sticky_int128_accumulator.glsl"
LSI4_VK_DECLARE_LOCAL_SIZE_1D()
layout(set = 0, binding = 0) readonly buffer InBuf { uint x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { uint y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    StickySuperAccI128 s;
    s.acc = uvec4(in_buf.x[gid], 0u, 0u, 0u);
    s.exp2 = 0;
    out_buf.y[gid] = s.acc.x;
}
""",
                ShaderAuditPolicy("gemv_float_strict_fallback.comp", "gemv/gemv_float_strict_fallback.comp", "desktop",
                                  require_no_contraction=False, allow_sqrt=False, forbid_all_floats=False,
                                  allow_u128=True, enforce_spec_local_size=True),
                (),
                None,
            ),
            (
                "clean_backbone_transcendentals",
                """#version 460
#include "common_types.glsl"
LSI4_VK_DECLARE_LOCAL_SIZE_1D()
layout(push_constant) uniform BbPush { uint n; float eps; } push_consts;
layout(set = 0, binding = 0) readonly buffer InBuf { float x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid < push_consts.n) {
        float v = in_buf.x[gid];
        out_buf.y[gid] = v / sqrt(v * v + push_consts.eps);
    }
}
""",
                ShaderAuditPolicy("norm_ops.comp", "backbone/norm_ops.comp", "core13",
                                  require_no_contraction=False, allow_sqrt=False, forbid_all_floats=False,
                                  allow_u128=False, allow_backbone_transcendentals=True,
                                  enforce_spec_local_size=True),
                (),
                None,
            ),
            (
                "clean_spec_const_op_shared_mem",
                """#version 460
#include "common_types.glsl"
layout(constant_id = 0) const uint SPEC_CM_M = 8u;
layout(constant_id = 6) const bool SPEC_FLAG_TRUE = true;
LSI4_VK_DECLARE_LOCAL_SIZE_1D()
layout(set = 0, binding = 0) readonly buffer InBuf { uint x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { uint y[]; } out_buf;
const uint DYN_LEN = SPEC_FLAG_TRUE ? (LSI4_VK_SPEC_K_SPLITS * (SPEC_CM_M * 2u)) : 16u;
shared uint s_dyn[DYN_LEN];
void main() {
    uint lid = gl_LocalInvocationID.x;
    if (lid < DYN_LEN) {
        s_dyn[lid] = in_buf.x[lid] + (LSI4_VK_SPEC_IS_SG32 ? LSI4_VK_SPEC_NUM_SUBGROUPS : 0u);
    }
    barrier();
    if (lid == 0u) {
        out_buf.y[0] = s_dyn[0];
    }
}
""",
                ShaderAuditPolicy("activation_integer_slicer.comp", "epilogue/activation_integer_slicer.comp", "core13",
                                  forbid_all_floats=True, allow_u128=False, enforce_spec_local_size=True),
                (),
                None,
            ),
            (
                "fail_backbone_u128_leak",
                """#version 460
#include "sticky_int128_accumulator.glsl"
LSI4_VK_DECLARE_LOCAL_SIZE_1D()
layout(set = 0, binding = 0) readonly buffer InBuf { uint x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { uint y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    out_buf.y[gid] = in_buf.x[gid];
}
""",
                ShaderAuditPolicy("norm_ops.comp", "backbone/norm_ops.comp", "core13",
                                  allow_u128=False, allow_backbone_transcendentals=True,
                                  enforce_spec_local_size=True),
                (),
                "u128 header leak",
            ),
            # Injected failure fixtures
            (
                "fail_op_fdiv",
                """#version 460
layout(local_size_x = 64, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InBuf { float x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    out_buf.y[gid] = in_buf.x[gid] / in_buf.x[gid + 1u];
}
""",
                ShaderAuditPolicy("gemv_bf16_fast.comp", "gemv/gemv_bf16_fast.comp", "desktop",
                                  enforce_spec_local_size=True),
                (),
                "OpFDiv",
            ),
            (
                "fail_op_sqrt_non_pass2",
                """#version 460
layout(local_size_x = 64, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InBuf { float x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    out_buf.y[gid] = sqrt(in_buf.x[gid]);
}
""",
                ShaderAuditPolicy("gemv_bf16_fast.comp", "gemv/gemv_bf16_fast.comp", "desktop",
                                  allow_sqrt=False, enforce_spec_local_size=True),
                (),
                "Sqrt",
            ),
            (
                "fail_op_fma",
                """#version 460
layout(local_size_x = 64, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InBuf { float x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    out_buf.y[gid] = fma(in_buf.x[gid], in_buf.x[gid + 1u], in_buf.x[gid + 2u]);
}
""",
                ShaderAuditPolicy("gemv_prequant_vdot.comp", "gemv/gemv_prequant_vdot.comp", "desktop",
                                  forbid_fma=True, enforce_spec_local_size=True),
                (),
                "Fma",
            ),
            (
                "fail_missing_no_contraction",
                """#version 460
layout(local_size_x = 64, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InBuf { float x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    out_buf.y[gid] = in_buf.x[gid] + in_buf.x[gid + 1u];
}
""",
                ShaderAuditPolicy("gemv_prequant_vdot.comp", "gemv/gemv_prequant_vdot.comp", "desktop",
                                  require_no_contraction=True, enforce_spec_local_size=True),
                (),
                "NoContraction",
            ),
            (
                "fail_packed_fast_missing_pre_csr",
                """#version 460
layout(local_size_x = 64, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer CsrRo { uint data[]; } csr_ro_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    precise float v = float(csr_ro_buf.data[gid]) + 1.0;
    out_buf.y[gid] = v;
}
""",
                ShaderAuditPolicy("gemv_fp16_fast_n1", "gemv/gemv_fp16_fast.comp", "desktop",
                                  enforce_spec_local_size=True),
                (),
                "pre_csr",
            ),
            (
                "fail_conv_op_type_float",
                """#version 460
layout(local_size_x = 64, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InBuf { float x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    out_buf.y[gid] = in_buf.x[gid];
}
""",
                ShaderAuditPolicy("conv3d_im2col_b32.comp", "conv/conv3d_im2col_b32.comp", "desktop",
                                  forbid_all_floats=True, enforce_spec_local_size=True),
                (),
                "OpTypeFloat",
            ),
            (
                "fail_u128_include_leak",
                """#version 460
#include "sticky_int128_accumulator.glsl"
layout(local_size_x = 64, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InBuf { uint x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { uint y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    out_buf.y[gid] = in_buf.x[gid];
}
""",
                ShaderAuditPolicy("gemv_bf16_fast.comp", "gemv/gemv_bf16_fast.comp", "desktop",
                                  allow_u128=False, enforce_spec_local_size=True),
                (),
                "u128 header leak",
            ),
            (
                "fail_push_constant_gt_128",
                """#version 460
layout(local_size_x = 64, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform BigPush { uvec4 data[9]; } push_consts;
layout(set = 0, binding = 0) writeonly buffer OutBuf { uint y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    out_buf.y[gid] = push_consts.data[8].w;
}
""",
                ShaderAuditPolicy("gemv_bf16_fast.comp", "gemv/gemv_bf16_fast.comp", "desktop",
                                  enforce_spec_local_size=True),
                (),
                "PushConstant size exceeded",
            ),
            (
                "fail_shared_mem_gt_16k",
                """#version 460
layout(local_size_x = 64, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InBuf { uint x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { uint y[]; } out_buf;
shared uint s_big[5120];
void main() {
    uint gid = gl_GlobalInvocationID.x;
    uint lid = gl_LocalInvocationID.x;
    s_big[lid] = in_buf.x[gid];
    barrier();
    out_buf.y[gid] = s_big[lid ^ 1u];
}
""",
                ShaderAuditPolicy("gemv_bf16_fast.comp", "gemv/gemv_bf16_fast.comp", "desktop",
                                  allow_tier_a_32k_shared=False, enforce_spec_local_size=True),
                (),
                "Workgroup shared memory exceeded",
            ),
            (
                "fail_local_size_gt_128_core13",
                """#version 460
layout(local_size_x = 256, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InBuf { uint x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { uint y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    out_buf.y[gid] = in_buf.x[gid];
}
""",
                ShaderAuditPolicy("gemv_bf16_fast.comp", "gemv/gemv_bf16_fast.comp", "core13",
                                  enforce_spec_local_size=True),
                (),
                "LocalSize limit exceeded",
            ),
            (
                "fail_unused_binding",
                """#version 460
layout(local_size_x = 64, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InBuf { uint x[]; } in_buf;
layout(set = 0, binding = 1) readonly buffer DeadBuf { uint dead[]; } dead_buf;
layout(set = 0, binding = 2) writeonly buffer OutBuf { uint y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    out_buf.y[gid] = in_buf.x[gid];
}
""",
                ShaderAuditPolicy("gemv_bf16_fast.comp", "gemv/gemv_bf16_fast.comp", "desktop",
                                  enforce_spec_local_size=True),
                (),
                "Unused descriptor bindings",
            ),
            (
                "fail_local_path_opstring",
                f"""#version 460
#line 1 "{leaked_path}"
layout(local_size_x = 64, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InBuf {{ uint x[]; }} in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf {{ uint y[]; }} out_buf;
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    out_buf.y[gid] = in_buf.x[gid];
}}
""",
                ShaderAuditPolicy("gemv_bf16_fast.comp", "gemv/gemv_bf16_fast.comp", "desktop",
                                  enforce_spec_local_size=True),
                ("-g",),
                "path leak",
            ),
            (
                "fail_pp_local_size_x_branch",
                """#version 460
#include "common_types.glsl"
LSI4_VK_DECLARE_LOCAL_SIZE_1D()
layout(set = 0, binding = 0) readonly buffer InBuf { uint x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { uint y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
#if LSI4_VK_LOCAL_SIZE_X == 256
    out_buf.y[gid] = in_buf.x[gid] + 1u;
#else
    out_buf.y[gid] = in_buf.x[gid];
#endif
}
""",
                ShaderAuditPolicy("gemv_bf16_fast.comp", "gemv/gemv_bf16_fast.comp", "desktop",
                                  enforce_spec_local_size=True),
                ("-DLSI4_VK_LOCAL_SIZE_X=256",),
                "Core Rule 16 violation: forbidden `#if`",
            ),
            (
                "fail_missing_local_size_id",
                """#version 460
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InBuf { uint x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { uint y[]; } out_buf;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    out_buf.y[gid] = in_buf.x[gid];
}
""",
                ShaderAuditPolicy("gemv_bf16_fast.comp", "gemv/gemv_bf16_fast.comp", "desktop",
                                  enforce_spec_local_size=True),
                (),
                "missing `OpExecutionModeId ... LocalSizeId`",
            ),
            (
                "fail_spec_const_op_shared_mem_gt_16k",
                """#version 460
#include "common_types.glsl"
LSI4_VK_DECLARE_LOCAL_SIZE_1D()
layout(set = 0, binding = 0) readonly buffer InBuf { uint x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { uint y[]; } out_buf;
// Default WG=128 -> (128 >> 5) * 640 * 4 = 10,240 B <= 16,384 B,
// Worst-case SpecId 5 -> 256 -> (256 >> 5) * 640 * 4 = 20,480 B > 16,384 B!
const uint BIG_SLOTS = LSI4_VK_SPEC_K_SPLITS * 640u;
shared uint s_spec_big[BIG_SLOTS];
void main() {
    uint lid = gl_LocalInvocationID.x;
    s_spec_big[lid] = in_buf.x[lid];
    barrier();
    out_buf.y[lid] = s_spec_big[lid ^ 1u];
}
""",
                ShaderAuditPolicy("gemv_bf16_fast.comp", "gemv/gemv_bf16_fast.comp", "core13",
                                  allow_tier_a_32k_shared=False, enforce_spec_local_size=True),
                (),
                "Workgroup shared memory exceeded",
            ),
            # 18. FAIL: runtime OpUDiv inside pure-integer BF16 two-plane/Conv shader (S10-F2)
            (
                "fail_runtime_int_div_bf16_two_plane",
                """#version 460
layout(constant_id = 5) const uint SPEC_LX = 128u;
layout(local_size_x = 128, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InB { uint x[]; } in_b;
layout(set = 0, binding = 1) writeonly buffer OutB { uint y[]; } out_b;
layout(push_constant) uniform PC { uint denom; } push_consts;
void main() {
    uint i = gl_GlobalInvocationID.x;
    out_b.y[i] = in_b.x[i] / push_consts.denom;
}
""",
                ShaderAuditPolicy(
                    "fail_runtime_int_div_bf16_two_plane.comp",
                    "conv/fail_runtime_int_div_bf16_two_plane.comp",
                    "core13",
                    forbid_all_floats=True,
                    forbid_runtime_int_div=True,
                    enforce_spec_local_size=True,
                ),
                (),
                "Forbidden runtime integer division",
            ),
            # 19. FAIL: SG=8 shared memory overflow hidden at SG=32 (S10-F1)
            (
                "fail_sg8_shared_mem_overflow",
                """#version 460
layout(constant_id = 3) const uint SPEC_SG = 32u;
layout(constant_id = 5) const uint SPEC_LX = 256u;
const uint NSG = SPEC_LX / SPEC_SG;
shared uint s_sg_bloat[NSG * 256u]; // 8,192 B @ SG=32, 16,384 B @ SG=16, 32,768 B @ SG=8!
layout(local_size_x = 256, local_size_x_id = 5, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) buffer OutB { uint y[]; } out_b;
void main() {
    uint lid = gl_LocalInvocationID.x;
    s_sg_bloat[lid] = lid;
    barrier();
    out_b.y[lid] = s_sg_bloat[lid];
}
""",
                ShaderAuditPolicy(
                    "fail_sg8_shared_mem_overflow.comp",
                    "epilogue/fail_sg8_shared_mem_overflow.comp",
                    "desktop",
                    forbid_all_floats=True,
                    enforce_spec_local_size=True,
                ),
                (),
                "Workgroup shared memory exceeded",
            ),
        ]

        results: List[Dict[str, object]] = [
            {"case": "clean_sticky_headers", "expected": "PASS", "actual": "PASS"},
            {"case": "fail_sticky_header_cross_include", "expected": "FAIL", "actual": "FAIL",
             "matched_reason": bad_hdr_viols[0]},
        ]

        for name, glsl_src, policy, extra_flags, expected_err in fixtures:
            src_path = os.path.join(src_dir, f"{name}.comp")
            spv_path = os.path.join(spv_dir, f"{name}.spv")
            with open(src_path, "w", encoding="utf-8") as fh:
                fh.write(glsl_src)
            inc_hdrs, cleaned_src = collect_transitive_includes(src_path, (inc_dir, com_dir))
            pp_hits = find_preprocessor_local_size_branches(src_path, (inc_dir, com_dir))
            spv_bytes, disasm = compile_and_disassemble_shader(
                src_path=src_path,
                spv_out_path=spv_path,
                include_dirs=(inc_dir, com_dir),
                extra_flags=extra_flags,
                cwd=work_dir,
            )
            receipt, violations = audit_spirv_disassembly(
                spv_bytes=spv_bytes,
                disasm=disasm,
                policy=policy,
                included_headers=inc_hdrs,
                cleaned_source=cleaned_src,
                preproc_local_size_branches=pp_hits,
            )
            if name == "clean_spec_const_op_shared_mem":
                # Worst-case: SpecId 5 -> 256 (K_SPLITS = 8), SpecId 0 -> 16 -> DYN_LEN = 8 * 32 = 256 -> 1,024 B
                assert receipt["shared_memory_bytes"] == 1024, (
                    f"[SELF-TEST FAIL] `{name}` expected worst-case shared_memory_bytes == 1024, "
                    f"got {receipt['shared_memory_bytes']}"
                )
                assert receipt["local_size_x_spec_id"] == 5
            if expected_err is None:
                if violations:
                    raise AssertionError(f"[SELF-TEST FAIL] `{name}` expected PASS, got violations: {violations}")
                results.append(
                    {
                        "case": name,
                        "expected": "PASS",
                        "actual": "PASS",
                        "spv_bytes": receipt["spv_bytes"],
                        "push_constant_bytes": receipt["push_constant_bytes"],
                        "shared_memory_bytes": receipt["shared_memory_bytes"],
                    }
                )
            else:
                joined = " | ".join(violations)
                if not violations or expected_err.lower() not in joined.lower():
                    raise AssertionError(
                        f"[SELF-TEST FAIL] `{name}` expected violation matching {expected_err!r}, "
                        f"got violations={violations!r}"
                    )
                results.append(
                    {
                        "case": name,
                        "expected": "FAIL",
                        "actual": "FAIL",
                        "matched_reason": joined,
                    }
                )

        # Also verify live repository common_types.glsl + walsh_hadamard_integer.glsl + subgroup_ops.glsl
        real_hdr_src = os.path.join(src_dir, "clean_repo_spec_headers.comp")
        real_hdr_spv = os.path.join(spv_dir, "clean_repo_spec_headers.spv")
        with open(real_hdr_src, "w", encoding="utf-8") as fh:
            fh.write(
                """#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_ballot : require
#include "walsh_hadamard_integer.glsl"
#include "subgroup_ops.glsl"
LSI4_VK_DECLARE_LOCAL_SIZE_1D()
layout(set = 0, binding = 0) readonly buffer InBuf { int x[]; } in_buf;
layout(set = 0, binding = 1) writeonly buffer OutBuf { int y[]; } out_buf;
void main() {
    uint lid = gl_LocalInvocationID.x;
    int h = blk64_h64_lane_i32(in_buf.x[lid], lid);
    int s = vk_wg_reduce_sum_i32(h, lid);
    if (lid == 0u) {
        out_buf.y[0] = s;
    }
}
"""
            )
        real_inc_hdrs, real_cleaned = preprocess_shader_active_closure(
            real_hdr_src,
            (INCLUDE_DIR, COMMON_DIR),
            defines=("LSI4_VK_USE_INT64=0",),
            cwd=work_dir,
        )
        real_pp_hits = find_preprocessor_local_size_branches(real_hdr_src, (INCLUDE_DIR, COMMON_DIR))
        real_spv_b, real_dis = compile_and_disassemble_shader(
            src_path=real_hdr_src,
            spv_out_path=real_hdr_spv,
            include_dirs=(INCLUDE_DIR, COMMON_DIR),
            defines=("LSI4_VK_USE_INT64=0",),
            cwd=work_dir,
        )
        real_rcpt, real_viols = audit_spirv_disassembly(
            spv_bytes=real_spv_b,
            disasm=real_dis,
            policy=ShaderAuditPolicy(
                "clean_repo_spec_headers.comp",
                "epilogue/clean_repo_spec_headers.comp",
                "core13",
                forbid_all_floats=True,
                allow_u128=False,
                enforce_spec_local_size=True,
            ),
            included_headers=real_inc_hdrs,
            cleaned_source=real_cleaned,
            preproc_local_size_branches=real_pp_hits,
        )
        if real_viols:
            raise AssertionError(
                f"[SELF-TEST FAIL] `clean_repo_spec_headers` expected PASS, got violations: {real_viols}"
            )
        # s_wht_i32[256] (1024 B) + s_sg_red_i32[32] (128 B) -> >= 1152 B worst-case (<= 16,384 B)
        assert int(real_rcpt["shared_memory_bytes"]) >= 1152, (
            f"Expected worst-case spec shared_memory_bytes >= 1152, got {real_rcpt['shared_memory_bytes']}"
        )
        results.append(
            {
                "case": "clean_repo_spec_headers",
                "expected": "PASS",
                "actual": "PASS",
                "spv_bytes": real_rcpt["spv_bytes"],
                "push_constant_bytes": real_rcpt["push_constant_bytes"],
                "shared_memory_bytes": real_rcpt["shared_memory_bytes"],
            }
        )

        return {
            "status": "PASS",
            "total_cases": len(results),
            "pass_fixtures": sum(1 for r in results if r["expected"] == "PASS"),
            "fail_fixtures_caught": sum(1 for r in results if r["expected"] == "FAIL"),
            "cases": results,
        }
    finally:
        if os.path.exists(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile and statically audit Vulkan 1.3+ / SPIR-V 1.6 compute shaders under gpu_vulkan/."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic passing and injected-failure SPIR-V audit fixtures in an ephemeral RAM directory.",
    )
    default_tmp = (
        "/dev/shm/lsi4_ephemeral_spirv_selftest"
        if os.path.isdir("/dev/shm")
        else os.path.join(tempfile.gettempdir(), "lsi4_ephemeral_spirv_selftest")
    )
    parser.add_argument(
        "--tmp-dir",
        default=default_tmp,
        help="Ephemeral RAM/temp directory used during `--self-test` (removed automatically on exit).",
    )
    parser.add_argument(
        "--profile",
        choices=("both", "desktop", "core13"),
        default="both",
        help="Target hardware limit profile (`both`: full+core13; `desktop`: LocalSize <= 256; `core13`: LocalSize <= 128).",
    )
    parser.add_argument(
        "--require-shaders",
        action="store_true",
        help="Fail if zero `.comp` shaders exist under `gpu_vulkan/`.",
    )
    parser.add_argument(
        "--root-dir",
        default=ROOT_DIR,
        help="Root `gpu_vulkan/` directory to compile and audit (defaults to repository `gpu_vulkan/`).",
    )
    parser.add_argument(
        "--enforce-spec-local-size",
        action="store_true",
        default=True,
        help="Enforce Core Rule 16 (`LocalSizeId` SpecId=5 and `0` `#if/#elif LSI4_VK_LOCAL_SIZE_X`) across all `.comp` shaders (enabled by default).",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        summary = run_self_test(args.tmp_dir)
        print(json.dumps(summary, indent=2))
        return 0

    summary = build_and_audit_tree(
        root_dir=os.path.abspath(args.root_dir),
        profile=args.profile,
        require_shaders=args.require_shaders,
        enforce_spec_local_size=args.enforce_spec_local_size,
    )
    audit_rc = 0
    audit_script = os.path.join(os.path.dirname(ROOT_DIR), "scripts", "audit_math_hazards.py")
    if args.profile == "both" and os.path.isfile(audit_script):
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                audit_script,
                "--spv-dir",
                os.path.join(os.path.abspath(args.root_dir), "bin"),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        summary["math_hazard_audit"] = "PASS" if proc.returncode == 0 else "FAIL"
        if proc.returncode != 0:
            audit_rc = proc.returncode
            if proc.stdout:
                sys.stderr.write(proc.stdout)
            if proc.stderr:
                sys.stderr.write(proc.stderr)
    print(json.dumps(summary, indent=2))
    return audit_rc


if __name__ == "__main__":
    raise SystemExit(main())
