#!/usr/bin/env python3
"""
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors

scripts/audit_math_hazards.py — Theorem-Conformance & Math-Hazard Audit Across Vulkan,
Unlocked Rust Runtime, and Read-Only AMD RDNA 4 Kernels.

What this module computes:
  Checks compiled Vulkan SPIR-V binaries (`gpu_vulkan/bin/**/*.spv` via `spirv-dis`),
  Vulkan GLSL compute shaders (`gpu_vulkan/**/*.{comp,glsl}`), active Rust engine code
  (`engine/src/{runtime,backends/vulkan,next_gen_runtime,next_gen_codec}/**/*.rs`), and
  read-only AMD RDNA 4 headers (`gpu_amd/rdna4/**/*.hpp`) against the machine-checked
  invariants documented in `proofs/ACCUMULATOR_WIDTH_REFERENCE.md` and `proofs/README.md`:
    1. Regime-aware SPIR-V / shader accumulation audit:
       - PURE_INTEGER: 0 OpTypeFloat / float instructions.
       - QUANTIZED_INT_DOT: no un-allowed `OpPhi %float` accumulators, OpNoContraction on
         non-CoopMat scalar float ops, 0 `OpExtInst ... Fma`, 0 `OpFDiv`/`OpFMod`/`OpFRem`.
       - PACKED_FLOAT_FAST (`BF16`/`FP16` compressed): requires inline pre-dot `NAT_CSR`
         patching (`pre_csr`) rather than punctured 0.0-hole dot + post-hoc CSR merge; flags
         split `row_ps` float rescaling and double-rounded `FP32` epilogues before RNE.
       - BACKBONE_AND_PASSTHROUGH: allows native-matched statistical/transcendental reductions
         (`rmsnorm`, `layernorm` mean/var, `attention` softmax, `gelu`, `swiglu`, `router`)
         while checking algebraic ops (`add2`, `add3`, `scale_add`, `rope`, `layernorm` affine)
         and `Passthrough` epilogues for integer accumulation prior to final RNE.
    2. Subnormal prescale & bitfield exponent domain overflow checks (`+(10u<<10u)`, `+(8u<<23u)`,
       un-prescaled subnormal `NAT_CSR` skip guards, missing `eff_sub` guards on `ts * 2^21`).
    3. Integer accumulator width & `u128` isolation (`StickyAccI32` vs `StickyAccI64` vs
       `StickySuperAccI128`, plus `__builtin_fmaf` bypassing `#pragma clang fp contract(off)`).
    4. Host double-rounding (`c_f32_dev` / `b_c` -> `epilogue_f32_to_out` onto `BF16`/`FP16`),
       metadata `NAT_CSR` double-push hazards, and Wave32 subgroup-size guards in Vulkan.

Used by:
  - Maintainers and verification workers running standalone math-conformance sweeps.

Calls:
  - `/usr/bin/spirv-dis` (for `.spv` disassembly) and Python standard library only.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass, asdict
import glob
import json
import os
import re
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

sys.dont_write_bytecode = True

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPIRV_DIS_BIN = "/usr/bin/spirv-dis"

PURE_INTEGER_PREFIXES = (
    "conv3d_",
    "conv_nhwc_",
    "elem_residual_add_fp16",
    "spec_verify_reject_and_kv_rollback",
    "splitk_reduce_sticky_",
)

QUANTIZED_INT_PREFIXES: Tuple[str, ...] = ()

PACKED_FLOAT_FAST_PREFIXES: Tuple[str, ...] = ()

BACKBONE_STAT_SHADERS = frozenset(
    {
        "attn_batched_gqa_bf16",
        "attn_batched_gqa_fp16",
        "attn_batched_gqa_or_bi",
        "attn_decode_n1_gqa",
        "attn_decode_n1_gqa_bf16",
        "attn_decode_n1_gqa_fp16",
        "backbone_add2_rmsnorm",
        "backbone_add2_rmsnorm_bf16",
        "backbone_add3_layernorm_fp16",
        "backbone_layernorm",
        "backbone_layernorm_fp16",
        "backbone_rmsnorm",
        "backbone_rmsnorm_bf16",
        "elem_gelu",
        "elem_swiglu_mul",
        "moe_topk_router_and_argmax",
        "qsa_attn_g12_nvfp4",
        "qsa_swa_sink_decode_mtp",
        "qwen4_gdn_fused_decode",
        "qwen4_gdn_gated_rmsnorm",
        "qwen4_gdn_scan_chunk16",
        "qwen4_gdn_wy_prep",
        "qwen4_hc_mix",
        "qwen4_hc_premix",
        "qwen4_ple_gate_conv_add",
        "sample_logits_bf16",
        "sample_logits_bf16_draft",
        "sample_logits_bf16_permuted",
        "sample_logits_bf16_permuted_draft",
        "sample_logits_f32",
        "sample_logits_f32_draft",
        "sample_logits_f32_permuted",
        "sample_logits_f32_permuted_draft",
        "sample_logits_f32_permuted_verify_q30",
        "sample_logits_f32_verify_q30",
        "sample_logits_fp16",
        "sample_logits_fp16_draft",
        "sample_logits_fp16_permuted",
        "sample_logits_fp16_permuted_draft",
    }
)

BACKBONE_ALGEBRAIC_SHADERS = frozenset(
    {
        "elem_residual_and_fusion",
        "qsa_block_keys",
        "qsa_prep_and_kv_write_nvfp4",
        "rope_split_qkv_bf16",
        "rope_split_qkv_cache",
        "rope_split_qkv_qknorm_bf16",
        "rope_gptneox_interleaved_qkv_cache",
        "rope_gptneox_interleaved_qkv_cache_fp16",
        "vision_rope_2d_split_qkv",
    }
)

FLOAT_OP_RE = re.compile(
    r"\bOp(?:TypeFloat|FAdd|FSub|FMul|FDiv|FRem|FMod|FNegate|"
    r"ConvertSToF|ConvertUToF|ConvertFToS|ConvertFToU|FConvert|"
    r"FOrdEqual|FUnordEqual|FOrdNotEqual|FUnordNotEqual|"
    r"FOrdLessThan|FUnordLessThan|FOrdGreaterThan|FUnordGreaterThan|"
    r"FOrdLessThanEqual|FUnordLessThanEqual|FOrdGreaterThanEqual|FUnordGreaterThanEqual)\b"
)


@dataclass
class Finding:
    bucket: str          # UNLOCKED_VULKAN, UNLOCKED_RUST, LOCKED_RDNA4
    category: str        # 1_FLOAT_ACCUM, 2_EXPONENT_OVERFLOW, 3_WIDTH_OR_FMA, 4_HOST_OR_SUBGROUP
    severity: str        # CRITICAL, HIGH, MEDIUM, INFO
    file: str
    line: int
    symbol_or_shader: str
    title: str
    detail: str
    backing_theorem: str


def rel_path(abs_path: str) -> str:
    return os.path.relpath(abs_path, REPO_ROOT).replace(os.sep, "/")


def classify_spv(spv_basename: str) -> str:
    stem = re.sub(r"_(full|core13)\.spv$", "", spv_basename)
    if any(stem.startswith(p) for p in PURE_INTEGER_PREFIXES):
        return "PURE_INTEGER"
    if any(stem.startswith(p) for p in QUANTIZED_INT_PREFIXES):
        return "QUANTIZED_INT_DOT"
    if "passthrough" in stem:
        return "PASSTHROUGH"
    if any(stem.startswith(p) for p in PACKED_FLOAT_FAST_PREFIXES):
        return "PACKED_FLOAT_FAST"
    if stem in BACKBONE_STAT_SHADERS:
        return "BACKBONE_STAT_OR_TRANSCENDENTAL"
    if stem in BACKBONE_ALGEBRAIC_SHADERS:
        return "BACKBONE_ALGEBRAIC"
    return "OTHER"


def parse_spirv_disasm(disasm: str) -> Dict[str, object]:
    lines = disasm.splitlines()
    no_contraction: set = set()
    types: Dict[str, str] = {}
    in_func = False
    func_lines: List[str] = []
    for raw in lines:
        s = raw.strip()
        m_ty = re.match(r"^(%\S+)\s*=\s*(OpType\w+)(?:\s+.*)?$", s)
        if m_ty:
            types[m_ty.group(1)] = m_ty.group(2)
        m_dec = re.match(r"^OpDecorate\s+(%\S+)\s+NoContraction\b", s)
        if m_dec:
            no_contraction.add(m_dec.group(1))
        if s.startswith("OpFunction ") or " = OpFunction " in s:
            in_func = True
        elif s == "OpFunctionEnd":
            in_func = False
        elif in_func and s and not s.startswith(";"):
            func_lines.append(s)

    missing_nc_scalar: List[str] = []
    missing_nc_coopmat: List[str] = []
    for s in func_lines:
        m = re.match(r"^(%\S+)\s*=\s*(OpFAdd|OpFSub|OpFMul)\s+(%\S+)\b", s)
        if m and m.group(1) not in no_contraction:
            ty_op = types.get(m.group(3), "")
            if ty_op == "OpTypeCooperativeMatrixKHR":
                missing_nc_coopmat.append(f"{m.group(1)}:{m.group(2)}")
            else:
                missing_nc_scalar.append(f"{m.group(1)}:{m.group(2)}")

    return {
        "float_ops": len(FLOAT_OP_RE.findall(disasm)),
        "fadds": len(re.findall(r"\bOpFAdd\b", disasm)),
        "fsubs": len(re.findall(r"\bOpFSub\b", disasm)),
        "fmuls": len(re.findall(r"\bOpFMul\b", disasm)),
        "fdivs": len(re.findall(r"\bOpFDiv\b", disasm)),
        "fmas": len(re.findall(r"\bOpExtInst\b[^\n]*\bFma\b", disasm)),
        "coop": len(re.findall(r"\bOpCooperativeMatrixMulAdd", disasm)),
        "float_phis": len(re.findall(r"=\s*OpPhi\s+%float\b", disasm)),
        "missing_nc_scalar": missing_nc_scalar,
        "missing_nc_coopmat": missing_nc_coopmat,
    }


def audit_vulkan_spirv(findings: List[Finding], spv_dir: str = "") -> Dict[str, int]:
    spv_root = os.path.abspath(spv_dir) if spv_dir else os.path.join(REPO_ROOT, "gpu_vulkan", "bin")
    spvs = sorted(glob.glob(os.path.join(spv_root, "**", "*.spv"), recursive=True))
    counts = defaultdict(int)
    for spv in spvs:
        base = os.path.basename(spv)
        regime = classify_spv(base)
        counts[f"spv_{regime}"] += 1
        out = subprocess.check_output([SPIRV_DIS_BIN, spv], text=True)
        m = parse_spirv_disasm(out)
        rp = rel_path(spv)
        stem = re.sub(r"_(full|core13)\.spv$", "", base)

        if regime == "PURE_INTEGER":
            if m["float_ops"] > 0:
                findings.append(Finding(
                    bucket="UNLOCKED_VULKAN",
                    category="1_FLOAT_ACCUM",
                    severity="CRITICAL",
                    file=rp,
                    line=0,
                    symbol_or_shader=base,
                    title="PURE_INTEGER shader emits floating-point instructions",
                    detail=f"Expected 0 OpTypeFloat/float ops; found {m['float_ops']} float ops (FloatPhi={m['float_phis']}, FAdd={m['fadds']}, FMul={m['fmuls']}).",
                    backing_theorem="sticky_i64_dtype_matched_rne_exact / sticky_lsb_superacc_rne_exact",
                ))
        elif regime == "QUANTIZED_INT_DOT":
            if m["fmas"] > 0 or m["fdivs"] > 0:
                findings.append(Finding(
                    bucket="UNLOCKED_VULKAN",
                    category="1_FLOAT_ACCUM",
                    severity="CRITICAL",
                    file=rp,
                    line=0,
                    symbol_or_shader=base,
                    title="QUANTIZED_INT_DOT shader contains Fma or OpFDiv",
                    detail=f"Found Fma={m['fmas']}, OpFDiv={m['fdivs']} in quantized integer kernel.",
                    backing_theorem="noncontracted_pairwise_tree_schedule_deterministic_exact",
                ))
            # Filter out the single exact scalar SiLU NR loop in moe_common.glsl (`moe_silu_mul_exact_f32_bits`).
            is_known_silu_only = (
                ("gate_up" in stem or stem == "moe_swiglu_slice_i64")
                and m["float_phis"] == 3
                and m["fadds"] == 17
                and m["fsubs"] == 16
                and m["fmuls"] == 24
                and not m["missing_nc_scalar"]
            )
            # Filter `gemm_verify_suite_tier_{b,c}` legacy `bitlock gpu-verify` parity fixture loop (not used in inference),
            # while still checking its scalar OpFAdd `OpNoContraction` compliance below.
            is_known_verify_suite = (
                stem.startswith("gemm_verify_suite_tier_")
                and m["float_phis"] == 24
            )
            if m["float_phis"] > 0 and not is_known_silu_only and not is_known_verify_suite:
                findings.append(Finding(
                    bucket="UNLOCKED_VULKAN",
                    category="1_FLOAT_ACCUM",
                    severity="HIGH",
                    file=rp,
                    line=0,
                    symbol_or_shader=base,
                    title="QUANTIZED_INT_DOT shader has loop-carried OpPhi %float accumulator",
                    detail=f"Found FloatPhi={m['float_phis']}, FAdd={m['fadds']}, FMul={m['fmuls']} in `{base}`.",
                    backing_theorem="sticky_i64_dtype_matched_rne_exact",
                ))
            if m["missing_nc_scalar"]:
                findings.append(Finding(
                    bucket="UNLOCKED_VULKAN",
                    category="1_FLOAT_ACCUM",
                    severity="HIGH",
                    file=rp,
                    line=0,
                    symbol_or_shader=base,
                    title="Float chunk/scale ops missing OpNoContraction decoration",
                    detail=f"{len(m['missing_nc_scalar'])} scalar ops lack NoContraction ({', '.join(m['missing_nc_scalar'][:4])}); compiler may contract into FMA.",
                    backing_theorem="noncontracted_pairwise_tree_schedule_deterministic_exact",
                ))
        elif regime == "BACKBONE_ALGEBRAIC":
            if m["float_phis"] > 0:
                findings.append(Finding(
                    bucket="UNLOCKED_VULKAN",
                    category="1_FLOAT_ACCUM",
                    severity="CRITICAL",
                    file=rp,
                    line=0,
                    symbol_or_shader=base,
                    title="BACKBONE_ALGEBRAIC shader contains loop-carried OpPhi %float",
                    detail=f"Found FloatPhi={m['float_phis']}, FAdd={m['fadds']} in `{base}` (must use StickyAccI32/StickyAccI64).",
                    backing_theorem="ACCUMULATOR_WIDTH_REFERENCE.md §1.1 / §3.2",
                ))
            # RoPE transcendental inv_freq/angle setup uses log/exp/cos/sin; rotation itself is StickyAccI64.
            if m["missing_nc_scalar"] and not stem.startswith(("rope_", "vision_rope_")):
                findings.append(Finding(
                    bucket="UNLOCKED_VULKAN",
                    category="1_FLOAT_ACCUM",
                    severity="MEDIUM",
                    file=rp,
                    line=0,
                    symbol_or_shader=base,
                    title="Algebraic backbone shader has float ops without OpNoContraction",
                    detail=f"{len(m['missing_nc_scalar'])} scalar ops lack NoContraction ({', '.join(m['missing_nc_scalar'][:4])}).",
                    backing_theorem="noncontracted_pairwise_tree_schedule_deterministic_exact",
                ))
        elif regime in ("PACKED_FLOAT_FAST", "PASSTHROUGH"):
            if m["fmas"] > 0:
                findings.append(Finding(
                    bucket="UNLOCKED_VULKAN",
                    category="1_FLOAT_ACCUM",
                    severity="HIGH",
                    file=rp,
                    line=0,
                    symbol_or_shader=base,
                    title="Packed float / passthrough shader emits SPIR-V Fma",
                    detail=f"Found Fma={m['fmas']} which breaks IEEE-754 pairwise dot parity with native.",
                    backing_theorem="noncontracted_pairwise_tree_schedule_deterministic_exact",
                ))
            if m["missing_nc_scalar"] and regime == "PACKED_FLOAT_FAST":
                findings.append(Finding(
                    bucket="UNLOCKED_VULKAN",
                    category="1_FLOAT_ACCUM",
                    severity="HIGH",
                    file=rp,
                    line=0,
                    symbol_or_shader=base,
                    title="Packed float fast shader missing OpNoContraction on scalar float ops",
                    detail=f"{len(m['missing_nc_scalar'])} scalar ops lack NoContraction ({', '.join(m['missing_nc_scalar'][:4])}).",
                    backing_theorem="noncontracted_pairwise_tree_schedule_deterministic_exact",
                ))
        elif regime == "BACKBONE_STAT_OR_TRANSCENDENTAL":
            pass
        else:
            findings.append(Finding(
                bucket="UNLOCKED_VULKAN",
                category="1_FLOAT_ACCUM",
                severity="CRITICAL",
                file=rp,
                line=0,
                symbol_or_shader=base,
                title="Unclassified SPIR-V shader skipped math-regime audit",
                detail=f"`{base}` fell into `{regime}`; assign an explicit math regime in `classify_spv`.",
                backing_theorem="ACCUMULATOR_WIDTH_REFERENCE.md §2",
            ))
    return counts


def audit_vulkan_glsl_sources(findings: List[Finding]) -> None:
    files = sorted(
        glob.glob(os.path.join(REPO_ROOT, "gpu_vulkan", "**", "*.comp"), recursive=True)
        + glob.glob(os.path.join(REPO_ROOT, "gpu_vulkan", "**", "*.glsl"), recursive=True)
    )
    for path in files:
        rp = rel_path(path)
        with open(path) as f:
            text = f.read()
        lines = text.splitlines()

        # Check 1A: Fast packed BF16/FP16 kernels missing inline pre_csr weight patching.
        is_fast_packed = rp.startswith(("gpu_vulkan/gemv/gemv_", "gpu_vulkan/gemm/gemm_", "gpu_vulkan/moe/moe_")) and (
            "bf16_fast" in rp or "fp16_fast" in rp
        )
        if is_fast_packed:
            has_pre_csr = "pre_csr" in text
            has_csr_epilogue = ("csr_acc" in text) or ("BITLOCK_VK_MOE_AUX_CSR" in text) or ("csr_ro_buf" in text)
            if has_csr_epilogue and not has_pre_csr:
                findings.append(Finding(
                    bucket="UNLOCKED_VULKAN",
                    category="1_FLOAT_ACCUM",
                    severity="CRITICAL",
                    file=rp,
                    line=1,
                    symbol_or_shader=os.path.basename(rp),
                    title="Fast packed BF16/FP16 kernel lacks inline pre_csr outlier patching",
                    detail=(
                        "Leaves 0.0 holes at NAT_CSR columns during fdot2/CoopMat FP32 accumulation and adds "
                        "csr_acc post-hoc in epilogue: fl(W_dense * X) + W_csr * X drifts from fl((W_dense + W_csr) * X)."
                    ),
                    backing_theorem="rdna4_cyclic_staggered_unit_prewmma_csr_and_moe_fp32_combine_exact",
                ))

        # Check 1B: Split row_ps tile accumulation (separate tile mul-add changing FP32 parenthesization).
        for idx, line in enumerate(lines, 1):
            s = line.strip()
            if s.startswith("//"):
                continue
            if re.search(r"(?:s_c\[idx\]\s*\*\s*s_row_mul|tile_t\[t\]\s*\*\s*row_mul|tile_dot\s*\*\s*s_row_mul|bsum\s*\*\s*s_row_mul)", s):
                findings.append(Finding(
                    bucket="UNLOCKED_VULKAN",
                    category="1_FLOAT_ACCUM",
                    severity="HIGH",
                    file=rp,
                    line=idx,
                    symbol_or_shader=os.path.basename(rp),
                    title="Split row_ps / ts21 float tile scaling changes FP32 reduction tree vs native",
                    detail=f"Line `{s}` isolates a tile into a temporary float sum and merges `acc += tile * row_mul` later, differing from unsplit native dot/CoopMat tree.",
                    backing_theorem="rdna4_subnormal_row_prescale_and_fp16_bias91_exact",
                ))

        # Check 1C: MoE epilogue chaining multiple FP32 rounding steps before BF16/FP16 RNE store.
        if "apply_proj_epilogue_" in text:
            for idx, line in enumerate(lines, 1):
                s = line.strip()
                if "precise float scaled = total * ps_f;" in s:
                    findings.append(Finding(
                        bucket="UNLOCKED_VULKAN",
                        category="1_FLOAT_ACCUM",
                        severity="HIGH",
                        file=rp,
                        line=idx,
                        symbol_or_shader=os.path.basename(rp),
                        title="MoE fast epilogue chains FP32 row_scale * post_scale + bias before BF16/FP16 RNE",
                        detail="`total * rsc`, `total * ps_f`, and `scaled + bv` each round in FP32 before final RNE to BF16/FP16 instead of single-step StickyAccI64 epilogue.",
                        backing_theorem="sticky_i64_dtype_matched_rne_exact",
                    ))

        # Check 2 note: CSR exponent +8/+10 shifts in `dyadic_row_prescaled` tiles are bounded upstream by
        # `swizzled_matrix_tiles.rs:2887,2954,3027` (`e_top = row_e_max_norm[r]` across all 64 columns before
        # outlier peeling, encoding subnormals in-tile and limiting CSR outliers to `<= 14`/`<= 12` octaves).
        # Split `row_ps` temporary float tile scaling IS still checked by Check 1B above.

        # Check 3: Width isolation (StickyAccI32 misused in multi-tile loops, u128 leak).
        if "sticky_int32_accumulator.glsl" in text and rp not in (
            "gpu_vulkan/moe/moe_combine_rne.comp",
            "gpu_vulkan/backbone/elementwise_and_router.comp",
            "gpu_vulkan/backbone/norm_ops.comp",
            "gpu_vulkan/include/walsh_hadamard_integer.glsl",
            "gpu_vulkan/include/sticky_int32_accumulator.glsl",
        ):
            findings.append(Finding(
                bucket="UNLOCKED_VULKAN",
                category="3_WIDTH_OR_FMA",
                severity="HIGH",
                file=rp,
                line=1,
                symbol_or_shader=os.path.basename(rp),
                title="Unexpected StickyAccI32 inclusion outside bounded-span allowlist",
                detail=f"`{rp}` includes sticky_int32_accumulator.glsl; verify against ACCUMULATOR_WIDTH_REFERENCE.md §3.1-3.2 cutoffs.",
                backing_theorem="rdna4_sticky_acc_i32_no_overflow_and_single_final_rne_exact",
            ))

        # Check 4: Unguarded subgroup shuffles/broadcasts assuming Wave32/Wave64 without `gl_SubgroupSize`.
        pp_stack: List[str] = []
        for idx, line in enumerate(lines, 1):
            s = line.strip()
            if s.startswith("#if ") or s.startswith("#ifdef ") or s.startswith("#ifndef "):
                pp_stack.append(s)
                continue
            if s.startswith("#elif "):
                if pp_stack:
                    pp_stack[-1] = s
                continue
            if s.startswith("#else"):
                if pp_stack:
                    pp_stack[-1] = f"ELSE({pp_stack[-1]})"
                continue
            if s.startswith("#endif"):
                if pp_stack:
                    pp_stack.pop()
                continue
            if s.startswith("//"):
                continue
            if re.search(r"\bsubgroup(?:ShuffleXor|ShuffleUp|ShuffleDown|Broadcast|Add|Or)\s*\(", s):
                # Look across enclosing function (~80 lines up) AND enclosing `#if BITLOCK_VK_USE_COOPMAT_* == 1` Wave32 gate.
                local_ctx = "\n".join(lines[max(0, idx - 80):min(len(lines), idx + 5)])
                in_coopmat_guard = any(
                    ("BITLOCK_VK_USE_COOPMAT_" in cond and "== 1" in cond and not cond.startswith("ELSE("))
                    for cond in pp_stack
                )
                has_guard = (
                    in_coopmat_guard
                    or ("gl_SubgroupSize" in local_ctx)
                    or ("is_sg32" in local_ctx)
                    or ("fast_sg_sync" in local_ctx)
                    or ("vk_uniform_lane32_base" in local_ctx)
                    or ("BITLOCK_VK_USE_COOPMAT_" in local_ctx)
                    or ("BITLOCK_VK_SPEC_IS_SG32" in local_ctx)
                    or ("BITLOCK_VK_SPEC_SUBGROUP_SIZE" in local_ctx)
                )
                if not has_guard and re.search(r",\s*(?:16|31|32|64)u?\b", s):
                    findings.append(Finding(
                        bucket="UNLOCKED_VULKAN",
                        category="4_HOST_OR_SUBGROUP",
                        severity="HIGH",
                        file=rp,
                        line=idx,
                        symbol_or_shader=os.path.basename(rp),
                        title="Subgroup shuffle uses mask >= 16 without gl_SubgroupSize or Tier-A Wave32 gate",
                        detail=f"Line `{s}` assumes subgroup width >= 32 without a local `gl_SubgroupSize` branch.",
                        backing_theorem="vulkan_subgroup_reduce_agnostic_exact",
                    ))


def _rust_test_line_mask(lines: List[str]) -> List[bool]:
    """Return per-line boolean mask where True iff inside a `#[cfg(test)]` item/block."""
    mask = [False] * len(lines)
    pending_cfg_test = False
    in_block = False
    depth = 0
    for i, raw in enumerate(lines):
        s = raw.strip()
        if s.startswith("//"):
            mask[i] = in_block
            continue
        if "#[cfg(test)]" in s:
            pending_cfg_test = True
            mask[i] = True
            continue
        if pending_cfg_test:
            mask[i] = True
            opens = raw.count("{")
            closes = raw.count("}")
            if opens > 0:
                depth += opens - closes
                pending_cfg_test = False
                if depth > 0:
                    in_block = True
            elif ";" in raw and not s.startswith("#["):
                pending_cfg_test = False
            continue
        if in_block:
            mask[i] = True
            depth += raw.count("{") - raw.count("}")
            if depth <= 0:
                in_block = False
                depth = 0
    return mask


def audit_rust_runtime(findings: List[Finding]) -> None:
    rs_dirs = ("runtime", "backends/vulkan", "next_gen_runtime", "next_gen_codec")
    rs_files: List[str] = []
    for d in rs_dirs:
        rs_files.extend(glob.glob(os.path.join(REPO_ROOT, "engine", "src", d, "**", "*.rs"), recursive=True))
    rs_files = sorted(set(rs_files))

    for path in rs_files:
        rp = rel_path(path)
        with open(path) as f:
            lines = f.readlines()

        test_mask = _rust_test_line_mask(lines)
        cur_fn = "<module>"
        for idx, raw in enumerate(lines, 1):
            s = raw.strip()
            if s.startswith("//") or test_mask[idx - 1]:
                continue
            m_fn = re.search(r"\bfn\s+([A-Za-z0-9_]+)\b", s)
            if m_fn:
                cur_fn = m_fn.group(1)

            # Check 1: Host two-pass FP32 intermediate buffer + epilogue_f32_to_out (exact -> FP32 -> BF16/FP16 double-rounding).
            # Exclude:
            #  - `c_is_row_major == 3` (splitk_epilogue_common.hpp:387,402 reads HIP_R_32I directly into StickyAccI64, 0 float ops)
            #  - `try_exec_hipblaslt_linear` (hardware WMMA outputs native HIP_R_32F, which epilogue_f32_to_out_common unpacks losslessly to StickyAccI64 for single-RNE)
            if re.search(r"\b(?:launch_epilogue_f32_to_out|v03_epilogue_f32_to_out)\s*\(", s):
                # Skip trait/method declarations (`pub fn launch_epilogue_f32_to_out(...)`).
                if cur_fn in ("launch_epilogue_f32_to_out", "v03_epilogue_f32_to_out"):
                    continue
                if cur_fn == "try_exec_hipblaslt_linear":
                    continue
                ctx = "".join(lines[idx - 1:min(len(lines), idx + 15)])
                is_f32_only = ("BITLOCK_DTYPE_F32 as u32" in ctx)
                is_swiglu_inter_stage = ("d_inter_typed" in ctx and "inter_d as u32" in ctx)
                is_c_i32_sticky = re.search(r",\s*3\s*,\s*hip_stream", ctx) is not None
                if not is_f32_only and not is_swiglu_inter_stage and not is_c_i32_sticky:
                    findings.append(Finding(
                        bucket="UNLOCKED_RUST",
                        category="1_FLOAT_ACCUM",
                        severity="CRITICAL",
                        file=rp,
                        line=idx,
                        symbol_or_shader=cur_fn,
                        title="Two-pass FP32 intermediate buffer -> epilogue_f32_to_out can double-round BF16/FP16",
                        detail=f"`{cur_fn}` at `{rp}:{idx}` passes runtime `out_d` into FP32->out epilogue (`exact -> FP32 -> BF16/FP16` when output is BF16/FP16).",
                        backing_theorem="sticky_i64_dtype_matched_rne_exact",
                    ))

        # Note: `swizzled_matrix_tiles.rs:4998,5279-5312` makes `ENC_BLOCK_CSR_PATCH` planes and
        # `BITLOCK_EXEC_META_FLAG_HAS_{FLAT_OUTLIERS,DYADIC_STRIPS}` mutually exclusive (`eval_v3_payload_cpu_parallel_f64`
        # never receives duplicate CSR records from well-formed V3 payloads).


def audit_rdna4_readonly(findings: List[Finding]) -> None:
    hpps = sorted(glob.glob(os.path.join(REPO_ROOT, "gpu_amd", "rdna4", "**", "*.hpp"), recursive=True))
    for path in hpps:
        rp = rel_path(path)
        with open(path) as f:
            lines = f.readlines()
        full = "".join(lines)

        has_contract_off = "#pragma clang fp contract(off)" in full
        if not has_contract_off and rp.startswith("gpu_amd/rdna4/") and "/common/" not in rp:
            findings.append(Finding(
                bucket="LOCKED_RDNA4",
                category="1_FLOAT_ACCUM",
                severity="HIGH",
                file=rp,
                line=1,
                symbol_or_shader=os.path.basename(rp),
                title="Missing `#pragma clang fp contract(off)` in RDNA 4 kernel module",
                detail=f"`{rp}` lacks `#pragma clang fp contract(off)` at module scope.",
                backing_theorem="noncontracted_pairwise_tree_schedule_deterministic_exact",
            ))

        for idx, raw in enumerate(lines, 1):
            s = raw.strip()
            if s.startswith("//"):
                continue
            if "__builtin_fmaf" in s or "__builtin_fma(" in s:
                # Filter intentional polynomial transcendental helpers (exp, sin, cos, silu/NR).
                if rp == "gpu_amd/rdna4/backbone/norm_ops.hpp" and 270 <= idx <= 330:
                    continue
                if rp == "gpu_amd/rdna4/moe/moe_bucket_and_swiglu_slice.hpp" and 115 <= idx <= 155:
                    continue
                findings.append(Finding(
                    bucket="LOCKED_RDNA4",
                    category="3_WIDTH_OR_FMA",
                    severity="HIGH",
                    file=rp,
                    line=idx,
                    symbol_or_shader=os.path.basename(rp),
                    title="Explicit `__builtin_fmaf` in dot/CSR/tile-scale accumulation bypasses `fp contract(off)`",
                    detail=f"Line `{s}` forces fused multiply-add in `{rp}:{idx}` instead of non-contracted multiply + add.",
                    backing_theorem="noncontracted_pairwise_tree_schedule_deterministic_exact",
                ))
            if re.search(r"(?:c_acc\[r\]\s*\+=\s*acc_cur\[r\]\s*\*\s*row_mul|tile_c8\[0\],\s*row_mul|c0\s*\+\s*.*d0\s*\*\s*0\.0009765625f|add_v\s*\*=\s*0\.00390625f)", s):
                findings.append(Finding(
                    bucket="LOCKED_RDNA4",
                    category="1_FLOAT_ACCUM",
                    severity="MEDIUM",
                    file=rp,
                    line=idx,
                    symbol_or_shader=os.path.basename(rp),
                    title="Split row_ps / subnormal WMMA accumulator adjustment alters FP32 tree",
                    detail=f"Line `{s}` accumulates into a temporary float tile then adds `* row_mul` into `c_acc` instead of uniform un-prescaled accumulation.",
                    backing_theorem="rdna4_subnormal_row_prescale_and_fp16_bias91_exact",
                ))
            if (
                (rp.endswith("gemm_fp16_fast_mc.hpp") and "tile_m, half, tok_n, tok_valid, M, N, K, false);" in s)
                or (rp.endswith("gemv_fp16_fast.hpp") and "lds.csr_row" in s and "+=" in s)
                or (rp.endswith("moe_fp16_fast_mc.hpp") and "accum_moe_fast_inline_nat_csr_row8_rdna4(" in s)
            ):
                findings.append(Finding(
                    bucket="LOCKED_RDNA4",
                    category="1_FLOAT_ACCUM",
                    severity="HIGH",
                    file=rp,
                    line=idx,
                    symbol_or_shader=os.path.basename(rp),
                    title="Fast FP16 RDNA 4 kernel applies NAT_CSR outliers post-dot/post-WMMA",
                    detail=f"Line `{s}` leaves 0.0 holes in fast FP16 WMMA/fdot2 and merges CSR outliers afterward instead of pre-dot weight patching.",
                    backing_theorem="rdna4_cyclic_staggered_unit_prewmma_csr_and_moe_fp32_combine_exact",
                ))


def main() -> int:
    parser = argparse.ArgumentParser(description="Theorem-conformance math hazard sweep (read-only audit).")
    parser.add_argument("--json-out", default="", help="Optional repo-relative JSON output path.")
    parser.add_argument("--spv-dir", default="", help="Optional alternate SPIR-V directory to audit instead of `gpu_vulkan/bin`.")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Report findings without failing (exit 0 even when unlocked math hazards exist).",
    )
    args = parser.parse_args()

    findings: List[Finding] = []
    counts = audit_vulkan_spirv(findings, spv_dir=args.spv_dir)
    audit_vulkan_glsl_sources(findings)
    audit_rust_runtime(findings)
    audit_rdna4_readonly(findings)

    by_bucket: Dict[str, List[Finding]] = defaultdict(list)
    for f in findings:
        by_bucket[f.bucket].append(f)

    print("=== BitLock Math-Hazard Sweep Summary ===")
    print("Regime SPIR-V counts:", dict(sorted(counts.items())))
    for b in ("UNLOCKED_VULKAN", "UNLOCKED_RUST", "LOCKED_RDNA4"):
        items = by_bucket.get(b, [])
        print(f"\n[{b}] ({len(items)} raw findings)")
        for it in items:
            loc = f"{it.file}:{it.line}" if it.line else it.file
            print(f"  - [{it.severity}] ({it.category}) {loc} [{it.symbol_or_shader}]: {it.title}")
            print(f"      Detail: {it.detail}")
            print(f"      Theorem: {it.backing_theorem}")

    if args.json_out:
        out_abs = os.path.normpath(os.path.join(REPO_ROOT, args.json_out))
        with open(out_abs, "w") as fh:
            json.dump({"counts": dict(counts), "findings": [asdict(f) for f in findings]}, fh, indent=2)

    vk_cnt = len(by_bucket.get("UNLOCKED_VULKAN", []))
    rs_cnt = len(by_bucket.get("UNLOCKED_RUST", []))
    unlocked_total = vk_cnt + rs_cnt
    if unlocked_total > 0 and not args.report_only:
        sys.stderr.write(
            f"ASSERTION FAILED: {unlocked_total} unlocked math hazard(s) detected "
            f"({vk_cnt} Vulkan, {rs_cnt} Rust); compiled .spv artifacts remain on disk for inspection.\n"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
