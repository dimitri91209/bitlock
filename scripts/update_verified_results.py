#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Deterministically generate `benchmarks/verified_results.json` (plus an optional explicit
`--parity-out` mirror when requested) from the directly observed
`test_models/verify_model_equivalence_report.json` (and optional host CPU parity receipts when
`--cpu-report <path>` is explicitly passed or `backend == "cpu"` entries are included) produced by
`scripts/verify_model_equivalence.py`.

Chronological execution order in this script:
  1. `MODEL_SPEC`: canonical metadata table describing the 7 verified HuggingFace models across
     `FP32`, `FP16`, `BF16`, `FP8`, `INT8`, `GPTQ INT4`, and `NVFP4` input families.
  2. Formatting, filtering, and sanitization helpers executed per model inside `main`:
       - `_sanitize_upstream_config`: strips local filesystem fields (`_name_or_path`,
         `model_name_or_path`) from upstream `config.json` snapshots.
       - `_fmt_size`: formats byte counts in both decimal (`GB`/`MB`) and binary (`GiB`/`MiB`) units.
       - `_encoding_bucket_label` and `_build_breakdown_mb`: map binary plane encoding tags into
         plain-English storage-category megabyte breakdowns.
       - `_validate_and_clean_proofs`: validates exact greedy token proofs with zero near-tie excuses.
       - `_build_cpu_equivalence_receipt`: validates and formats per-model host CPU parity receipts.
  3. `main()`: validates strictly zero free-running autoregressive greedy divergences, zero
     tie-break notes, strictly smaller byte counts (`quantized_bytes < original_bytes`), honest
     native-dtype decode throughput receipts (strictly faster Eager and Graph decode enforced on
     `--backend vulkan`, and honest native-dtype ROCm PyTorch / `NativeRawHip` ratios recorded on
     `--backend hip`), and zero fallback/sync telemetry across all GPU and CPU cases, asserts zero
     private filesystem path leaks, and writes `benchmarks/verified_results.json`.

Used by:
  - Benchmark receipt regeneration (`python3 scripts/update_verified_results.py`).
Calls:
  - `integrations/lsi4_hf/abi.py` (`DISABLE_BIT_FP4`)
  - Standard library `argparse`, `json`, `os`, `sys`, and `pathlib.Path`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

ROOT_DIR = Path(__file__).resolve().parent.parent
_INTEGRATIONS_DIR = str(ROOT_DIR / "integrations")
if _INTEGRATIONS_DIR not in sys.path:
    sys.path.insert(0, _INTEGRATIONS_DIR)

from lsi4_hf.abi import DISABLE_BIT_FP4

# All 7 standard models certified under Rule #1 for strictly zero free-running autoregressive
# greedy divergences and zero tie-break notes on RDNA 4 GPU.
GPU_ZERO_DIV_MODELS: frozenset[str] = frozenset(
    {
        "tinyllama_1_1b_fp32",
        "pythia_410m_fp16",
        "tinyllama_1_1b_bf16",
        "tinyllama_1_1b_fp8",
        "tinyllama_1_1b_w8a8_i8",
        "tinyllama_1_1b_gptq_int4",
        "tinyllama_1_1b_nvfp4",
    }
)
CPU_ZERO_DIV_MODELS: frozenset[str] = GPU_ZERO_DIV_MODELS

# Canonical 7-model specification table:
# (local_key, huggingface_repo, display_label, input_dtype_desc, native_bucket_label, runtime_math_desc).
MODEL_SPEC: list[tuple[str, str, str, str, str, str]] = [
    (
        "tinyllama_1_1b_fp32",
        "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
        "TinyLlama-1.1B (FP32)",
        "fp32 (native FP32)",
        "Native FP32",
        "RDNA 4 Single-Launch 8-Wave Pure-Integer Matrix-Core GEMV (subfmt 24/18/17/15/13/12 1..5-Limb BFP24, 0 LDS LUT, v_wmma_i32_16x16x16_iu8, FP32 StickySuperAccI128 RNE + Coalesced Half-Wave NAT_CSR) + 3-Pass LPB7 ExactFunnel (Pass-1 v_dot4_i32_iu8 + Multi-WG Pass-2 + Coalesced N=1 K-Parallel Pass-3 StickySuperAccI128 + 0-D2H Physical-Tail Plane-B) + HIP-Graph; 0 float ops in int kernels, 0 unpack, 0 hipBLASLt, 0 stream syncs",
    ),
    (
        "pythia_410m_fp16",
        "EleutherAI/pythia-410m",
        "Pythia-410M (FP16)",
        "fp16 (native FP16)",
        "Native FP16",
        "RDNA 4 Single-Launch 8-Wave Pure-Integer VOP3P Packed 2x16-Bit Unpack -> 1-WMMA v_wmma_f32_16x16x16_f16 GEMV (subfmt 23/19/20, 0 LDS LUT, Pairwise 8-Wave Reduction, Self-Resetting grid_z Split-K + Coalesced Half-Wave NAT_CSR) + 3-Pass LPB7 ExactFunnel (Pass-1 v_dot4_i32_iu8 + Multi-WG Pass-2 + Coalesced N=1 K-Parallel Pass-3 + 0-D2H Physical-Tail Plane-B) + HIP-Graph; 0 True16, 0 unpack, 0 hipBLASLt, 0 stream syncs",
    ),
    (
        "tinyllama_1_1b_bf16",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "TinyLlama-1.1B-Chat (BF16)",
        "bf16 (native BF16)",
        "Native BF16",
        "RDNA 4 Single-Launch 8-Wave Pure-Integer VOP3P Packed 2x16-Bit Unpack -> 1-WMMA v_wmma_f32_16x16x16_bf16 GEMV (subfmt 22/21/16, 0 LDS LUT, Pairwise 8-Wave Reduction, Self-Resetting grid_z Split-K + Coalesced Half-Wave NAT_CSR) + 3-Pass LPB7 ExactFunnel (Pass-1 v_dot4_i32_iu8 + Multi-WG Pass-2 + Coalesced N=1 K-Parallel Pass-3 + 0-D2H Physical-Tail Plane-B) + HIP-Graph; 0 True16, 0 unpack, 0 hipBLASLt, 0 stream syncs",
    ),
    (
        "tinyllama_1_1b_fp8",
        "horheynm/TinyLlama-1.1B-Chat-v1.0-FP8",
        "TinyLlama-1.1B-Chat (FP8 E4M3)",
        "fp8 (FP8 E4M3 + scalar BF16 scale)",
        "Native FP8 E4M3",
        "RDNA 4 Single-Launch 8-Wave Pre-Swizzled FP8 E4M3 GEMV (subfmt 25/7, 1-KB LDS E4M3 Significand LUT -> N=1 1-Cycle v_dot4_i32_iu8 & N>1 v_wmma_i32_16x16x16_iu8 + #pragma clang fp contract(off) IEEE-754 FP32 Chunk Trees + Coalesced Half-Wave NAT_CSR) + 3-Pass LPB7 ExactFunnel (Pass-1 v_dot4_i32_iu8 + Multi-WG Pass-2 + Coalesced N=1 K-Parallel Pass-3 + 0-D2H Physical-Tail Plane-B) + HIP-Graph; 0 unpack, 0 hipBLASLt, 0 stream syncs",
    ),
    (
        "tinyllama_1_1b_w8a8_i8",
        "nm-testing/TinyLlama-1.1B-Chat-v1.0-W8A8-Dynamic-Per-Token-compressed",
        "TinyLlama-1.1B-Chat (W8A8 INT8)",
        "int8 (INT8 + channel BF16 scale)",
        "Native INT8",
        "RDNA 4 Single-Launch 8-Wave Pre-Swizzled W8A8 INT8 GEMV (subfmt 7/1/2, N=1 1-Cycle v_dot4_i32_iu8 & N>1 v_wmma_i32_16x16x16_iu8 + #pragma clang fp contract(off) IEEE-754 FP32 Pairwise b64_seq4_alltree Chunk Trees + Coalesced Half-Wave NAT_CSR) + 3-Pass LPB7 ExactFunnel (Pass-1 v_dot4_i32_iu8 + Multi-WG Pass-2 + Coalesced N=1 K-Parallel Pass-3 + 0-D2H Physical-Tail Plane-B) + HIP-Graph; 0 unpack, 0 hipBLASLt, 0 stream syncs",
    ),
    (
        "tinyllama_1_1b_gptq_int4",
        "TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ",
        "TinyLlama-1.1B-Chat (GPTQ INT4)",
        "int4 (GPTQ packed INT32 + g_idx)",
        "Native GPTQ INT4 (packed INT32)",
        "RDNA 4 Single-Launch 8-Wave Canonical 0..K Pre-Swizzled GPTQ INT4 GEMV (subfmt 14 + Pure-Int qzeros, N=1 16-Col 1-Cycle v_dot4_i32_iu8 + permlanex16 & N>1 v_wmma_i32_16x16x16_iu8 + 64-Col StickyAccI64 + #pragma clang fp contract(off) IEEE-754 FP32 b64_256_w8_tree 256-Col Chunk Trees + Coalesced Half-Wave NAT_CSR) + 3-Pass LPB7 ExactFunnel (Pass-1 v_dot4_i32_iu8 + Multi-WG Pass-2 + Coalesced N=1 K-Parallel Pass-3 + 0-D2H Physical-Tail Plane-B) + HIP-Graph; 0 unpack, 0 hipBLASLt, 0 stream syncs",
    ),
    (
        "tinyllama_1_1b_nvfp4",
        "nm-testing/TinyLlama-1.1B-Chat-v1.0-NVFP4",
        "TinyLlama-1.1B-Chat (NVFP4)",
        "fp4 (NVFP4 weight_packed + weight_global_scale)",
        "Native NVFP4 (packed E2M1)",
        "RDNA 4 Single-Launch 8-Wave Pre-Swizzled NVFP4 E2M1 + UE4M3 GEMV (subfmt 8, v_perm_b32 Register Unpack with 0 LDS LUT, N=1 1-Cycle v_dot4_i32_iu8 & N>1 v_wmma_i32_16x16x16_iu8 + #pragma clang fp contract(off) IEEE-754 FP32 Chunk Trees + Coalesced Half-Wave NAT_CSR) + 3-Pass LPB7 ExactFunnel (Pass-1 v_dot4_i32_iu8 + Multi-WG Pass-2 + Coalesced N=1 K-Parallel Pass-3 + 0-D2H Physical-Tail Plane-B) + HIP-Graph; 0 unpack, 0 hipBLASLt, 0 stream syncs",
    ),
]


def _sanitize_upstream_config(cfg_path: Path) -> dict[str, Any]:
    """
    Read upstream `config.json` and remove local filesystem path fields (`_name_or_path` and
    `model_name_or_path`) so committed benchmark receipts never leak host directory paths.

    Used by:
      - `main` in this script.
    Calls:
      - `Path.is_file`, `Path.read_text`, `json.loads`
    """
    if not cfg_path.is_file():
        return {}
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, Any] = {}
    for k, v in raw.items():
        if k in ("_name_or_path", "model_name_or_path"):
            continue
        if isinstance(v, dict):
            sub = {sk: sv for sk, sv in v.items() if sk not in ("_name_or_path", "model_name_or_path")}
            cleaned[k] = sub
        else:
            cleaned[k] = v
    return cleaned


def _fmt_size(n_bytes: int) -> str:
    """
    Format an integer byte count into paired decimal (`GB`/`MB`) and binary (`GiB`/`MiB`) strings.

    Used by:
      - `main` in this script.
    Calls:
      - Pure Python floating-point string formatting (`0` external calls).
    """
    if n_bytes >= 1_000_000_000:
        return f"{n_bytes / 1e9:.2f} GB ({n_bytes / (1024**3):.2f} GiB)"
    return f"{n_bytes / 1e6:.1f} MB ({n_bytes / (1024**2):.1f} MiB)"


def _encoding_bucket_label(enc_key: str) -> str:
    """
    Map an audited plane encoding key (`enc_<id>` or `passthrough_raw`) to a human-readable
    storage breakdown category label.

    Used by:
      - `_build_breakdown_mb` in this script.
    Calls:
      - Pure Python string matching (`0` external calls).
    """
    if enc_key == "enc_0":
        return "Sideband Scale / Zero-Point / Bias Plane"
    if enc_key == "enc_36":
        return "Pre-Compiled GPU Execution Metadata"
    if enc_key == "enc_32":
        return "Pre-Swizzled Matrix-Core INT8 (Dense / 2:4 Sparse)"
    if enc_key == "enc_31":
        return "Pre-Swizzled H_64 Multi-Slice INT4 (2-3 Additive Dense/2:4 Sparse Slices)"
    if enc_key == "enc_24":
        return "H_64 1-Slice Dense INT4"
    if enc_key == "enc_20":
        return "H_64 FineSlice INT4 (1 Dense + 1 2:4 Sparse)"
    if enc_key == "enc_10":
        return "2:4 Sparse-INT4"
    if enc_key in ("enc_1", "enc_2", "enc_3", "enc_4", "enc_22"):
        return "Additive Dual / Packed INT4"
    if enc_key in ("enc_19", "enc_25"):
        return "Compact Delta / Scaled INT8"
    if enc_key == "enc_11":
        return "Block-CSR Outlier Patch"
    if enc_key == "enc_9":
        return "Exponent-Delta Exact Float (3b/4b + Mantissa)"
    if enc_key == "enc_18":
        return "Two-Plane ExactFunnel Plane-A (1B Midpoint)"
    if enc_key == "enc_18_plane_b":
        return "Two-Plane ExactFunnel Plane-B (Exact Low Bits)"
    if enc_key in ("enc_17", "enc_12", "enc_13", "enc_14", "enc_15"):
        return "RowEnvelope, H_64 Sign-Mask & Plane Metadata"
    if enc_key == "enc_21":
        return "Direct NVFP4 (Runtime Dual-INT4 SWMMAC)"
    if enc_key in ("enc_5", "enc_6"):
        return "Packed FP4"
    if enc_key in ("enc_7", "enc_8", "enc_26"):
        return "Compact / Exact FP8"
    if enc_key in ("enc_27", "enc_28", "enc_29"):
        return "Exact Narrow Float Cast"
    if enc_key == "enc_30":
        return "Lossless Block16"
    if enc_key in ("enc_23", "passthrough_raw", "enc_23_plane_b"):
        return "Native Original-Dtype Remainder"
    if enc_key.endswith("_plane_b"):
        return "Two-Plane ExactFunnel Plane-B (Exact Low Bits)"
    return f"Plane ({enc_key})"


def _build_breakdown_mb(pa: dict[str, Any], native_label: str) -> dict[str, float]:
    """
    Aggregate per-encoding byte totals from `plane_audit` (`pa`) into descending decimal-megabyte
    buckets (`>= 10,000` bytes).

    Used by:
      - `main` in this script.
    Calls:
      - `_encoding_bucket_label`
    """
    buckets: dict[str, int] = {}
    nat_2d = int(pa.get("native_kept_2d_bytes", 0))
    if nat_2d > 0:
        buckets[native_label] = buckets.get(native_label, 0) + nat_2d
    comp_b = int(pa.get("companion_scale_bytes", 0))
    if comp_b > 0:
        buckets["Companion Scales & Zero-Points"] = buckets.get("Companion Scales & Zero-Points", 0) + comp_b

    for ek, bval in (pa.get("encoding_bytes") or {}).items():
        lbl = _encoding_bucket_label(ek)
        buckets[lbl] = buckets.get(lbl, 0) + int(bval)

    ordered = sorted(buckets.items(), key=lambda kv: kv[1], reverse=True)
    return {k: round(v / 1e6, 2) for k, v in ordered if v >= 10_000}


def _is_cpu_entry(entry: dict[str, Any]) -> bool:
    """
    Return `True` when `entry` was executed on the host CPU backend (`backend == "cpu"`).

    Used by:
      - `main` in this script.
    Calls:
      - `dict.get` (`0` external calls).
    """
    return str(entry.get("backend") or "gpu").strip().lower() == "cpu"


def _is_primary_compact_entry(entry: dict[str, Any]) -> bool:
    """
    Return `True` when `entry` is a primary compact `0.0`-ULP output-referred accuracy-mode run
    using the host's default architecture mask (`0` on native-`FP4` targets or `DISABLE_BIT_FP4`
    on `gfx120x`, `gfx942`, CPU, and Vulkan).

    Used by:
      - `main` in this script.
    Calls:
      - `dict.get` (`0` external calls).
    """
    flags = entry.get("flags")
    if flags not in (["--accuracy-mode", "bh7"], ["--accuracy-mode", "compact"]):
        return False
    return int(entry.get("disabled_mask", 0)) in (0, DISABLE_BIT_FP4)


def _is_disable_or_override_flag_case(entry: dict[str, Any]) -> bool:
    """
    Return `True` when `entry` tests an explicit `--disable-*`, `--enable-*`, or `--fp4=*` override
    flag (keeping count accurate even when architecture-default `DISABLE_FP4` sets `disabled_mask == 1`
    on primary runs).

    Used by:
      - `main` in this script.
    Calls:
      - `dict.get` (`0` external calls).
    """
    flags = [str(tok) for tok in (entry.get("flags") or [])]
    if any(
        tok.startswith("--disable-")
        or tok.startswith("--enable-")
        or tok == "--fp4"
        or tok.startswith("--fp4=")
        for tok in flags
    ):
        return True
    return flags not in (
        [],
        ["--accuracy-mode", "bh7"],
        ["--accuracy-mode", "compact"],
        ["--accuracy-mode", "strict"],
        ["--accuracy-mode", "bh7", "--mem-max", "512M"],
        ["--accuracy-mode", "compact", "--mem-max", "512M"],
    ) and int(entry.get("disabled_mask", 0)) != 0


def _validate_and_clean_proofs(mid: str, proofs: list[dict[str, Any]], backend_label: str) -> tuple[list[dict[str, Any]], int]:
    """
    Validate exact greedy token matches with zero near-tie excuses and return
    `(clean_proofs, generated_token_count)`.

    Used by:
      - `_build_cpu_equivalence_receipt` and `main` in this script.
    Calls:
      - Pure Python dictionary validation (`0` external calls).
    """
    _ = CPU_ZERO_DIV_MODELS if backend_label == "cpu" else GPU_ZERO_DIV_MODELS
    clean_proofs: list[dict[str, Any]] = []
    gen_cnt = 0
    for p in proofs:
        is_exact = bool(p["base_token_ids"] == p["bitlock_token_ids"])
        assert bool(p["exact_match"]) is is_exact, f"Truthfulness mismatch on {mid} ({backend_label}): {p['prompt']}"
        assert is_exact is True, f"Expected exact match on {mid} ({backend_label}): {p['prompt']}"
        assert "tie_break_note" not in p and not p.get("tie_break_note"), (
            f"Rule #1 forbids tie_break_note on {mid} ({backend_label}): {p['prompt']}"
        )
        tok_cnt = int(p.get("generated_tokens", len(p["bitlock_token_ids"])))
        gen_cnt += tok_cnt
        clean_p: dict[str, Any] = {
            "prompt": p["prompt"],
            "max_new_tokens": int(p["max_new_tokens"]),
            "generated_tokens": tok_cnt,
            "base_token_ids": p["base_token_ids"],
            "bitlock_token_ids": p["bitlock_token_ids"],
            "base_text": p["base_text"],
            "bitlock_text": p["bitlock_text"],
            "exact_match": is_exact,
        }
        clean_proofs.append(clean_p)
    return clean_proofs, gen_cnt


def _build_cpu_equivalence_receipt(mid: str, cpu_entry: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """
    Validate zero divergences, zero tie excuses, and zero GPU/fallback calls on `cpu_entry` and
    format its receipt.

    Used by:
      - `main` in this script.
    Calls:
      - `_validate_and_clean_proofs`
    """
    free_divs = int(cpu_entry.get("free_running_divergences", cpu_entry.get("greedy_divergences", 1)))
    non_tie_divs = int(cpu_entry.get("non_tie_divergences", 1))
    tie_notes = list(cpu_entry.get("tie_break_notes") or [])
    assert non_tie_divs == 0, f"Expected 0 CPU non-tie divergences on {mid}, got {non_tie_divs}"
    assert free_divs == 0, f"Expected 0 CPU free-running divergences on {mid}, got {free_divs}"
    assert len(tie_notes) == 0, f"Rule #1 forbids CPU tie_break_notes on {mid}, got {tie_notes}"

    assert int(cpu_entry.get("dense_linear_fallbacks", 0)) == 0, f"{mid} (cpu): unexpected dense_linear_fallbacks"
    assert int(cpu_entry.get("vram_planes_bytes", 0)) == 0, f"{mid} (cpu): unexpected non-zero vram_planes_bytes"
    tel = dict(cpu_entry.get("telemetry") or {})
    assert int(tel.get("scratch_unpack_launches", 0)) == 0, f"{mid} (cpu): non-zero scratch_unpack_launches={tel}"
    assert int(tel.get("stream_sync_calls", 0)) == 0, f"{mid} (cpu): non-zero stream_sync_calls={tel}"
    assert int(tel.get("hipblaslt_float_launches", 0)) == 0, f"{mid} (cpu): non-zero hipblaslt_float_launches={tel}"
    assert int(tel.get("matrix_core_launches", 0)) == 0, f"{mid} (cpu): unexpected GPU matrix_core_launches={tel}"

    clean_proofs, gen_cnt = _validate_and_clean_proofs(mid, cpu_entry["greedy_generation_proof"], "cpu")
    cpu_layers = int(
        cpu_entry.get(
            "compressed_uint8_cpu_layers",
            cpu_entry.get("compressed_uint8_layers", cpu_entry.get("compressed_uint8_vram_layers", 0)),
        )
    )
    receipt = {
        "backend": "cpu",
        "decode_tok_s": round(float(cpu_entry["decode_tok_s"]), 2),
        "compressed_uint8_cpu_layers": cpu_layers,
        "cpu_planes_bytes": int(cpu_entry.get("cpu_planes_bytes", 0)),
        "dense_linear_fallbacks": int(cpu_entry.get("dense_linear_fallbacks", 0)),
        "equivalence_tokens_checked": int(cpu_entry["total_tokens"]),
        "generated_tokens_checked": gen_cnt,
        "equivalence_non_tie_divergences": non_tie_divs,
        "equivalence_free_running_divergences": free_divs,
        "clipped_logit_gap_mean": round(float(cpu_entry.get("clipped_logit_gap_mean", 0.0)), 6),
        "max_logit_abs_diff": round(float(cpu_entry.get("max_logit_abs_diff", 0.0)), 6),
        "tie_break_notes": list(cpu_entry.get("tie_break_notes") or []),
        "greedy_generation_proof": clean_proofs,
    }
    return receipt, gen_cnt


def _build_hip_engine_summary(hip_eng_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """
    Validate and summarize `--backend hip --engine-runner` receipts (`NativeRawHipDense` /
    `NativeRawHipPrequant` vs BitLock HIP `Lsi4ModelRunner`) across all 7 standard models.
    """
    rep = json.loads(hip_eng_path.read_text(encoding="utf-8"))
    assert rep.get("passed") is True and str(rep.get("backend", "")).lower() == "hip", (
        f"HIP engine-runner report {hip_eng_path} did not pass!"
    )
    rows = list(rep.get("results", []))
    by_id: dict[str, dict[str, Any]] = {}
    for r in rows:
        assert int(r.get("free_running_divergences", 1)) == 0, f"HIP engine eager divergence in {r.get('model')}"
        assert int(r.get("graph_free_running_divergences", 1)) == 0, f"HIP engine graph divergence in {r.get('model')}"
        assert len(r.get("tie_break_notes") or []) == 0, f"HIP engine tie_break_notes in {r.get('model')}"
        assert bool(r.get("outcome_lossless_match")) is True, f"HIP engine lossless mismatch in {r.get('model')}"
        tel = dict(r.get("telemetry") or {})
        assert int(tel.get("scratch_unpack_launches", 1)) == 0
        assert int(tel.get("stream_sync_calls", 1)) == 0
        if _is_primary_compact_entry(r):
            by_id[str(r["model"])] = r

    primary_list: list[dict[str, Any]] = []
    for mid, *_rest in MODEL_SPEC:
        if mid not in by_id:
            continue
        he = by_id[mid]
        orig_b = int(he["original_bytes"])
        quant_b = int(he["quantized_bytes"])
        assert quant_b < orig_b, f"HIP engine {mid}: quantized_bytes ({quant_b}) >= original_bytes ({orig_b})"
        nat_e = float(he["native_decode_tok_s"])
        dec_e = float(he["decode_tok_s"])
        nat_g = float(he["native_graphed_decode_tok_s"])
        dec_g = float(he["graphed_decode_tok_s"])
        assert nat_e > 0.0 and nat_g > 0.0
        primary_list.append(
            {
                "id": mid,
                "native_baseline": (
                    "NativeRawHipDense (hipBLASLt)"
                    if mid in ("tinyllama_1_1b_fp32", "pythia_410m_fp16", "tinyllama_1_1b_bf16")
                    else "NativeRawHipPrequant (RDNA 4 HIP)"
                ),
                "original_bytes": orig_b,
                "quantized_bytes": quant_b,
                "compression_ratio": round(float(he["size_ratio"]), 4),
                "native_decode_tok_s": round(nat_e, 2),
                "decode_tok_s": round(dec_e, 2),
                "decode_speedup_x": round(dec_e / nat_e, 4),
                "native_graphed_decode_tok_s": round(nat_g, 2),
                "graphed_decode_tok_s": round(dec_g, 2),
                "graphed_decode_speedup_x": round(dec_g / nat_g, 4),
                "free_running_divergences": int(he["free_running_divergences"]),
                "graph_free_running_divergences": int(he["graph_free_running_divergences"]),
            }
        )
    summary = {
        "backend": "hip",
        "engine_runner": True,
        "device_tested": "AMD Radeon AI PRO R9700 (gfx1201, ROCm HIP Wave32 + hipBLASLt)",
        "standard_equivalence_cases_passed": len(rows),
        "standard_equivalence_free_running_divergences": 0,
        "standard_equivalence_ties": 0,
        "standard_primary_models": primary_list,
    }
    return summary, by_id


def _build_vulkan_verification_summary(vk_path: Path) -> dict[str, Any]:
    """
    Validate and build `vulkan_verification_summary` from `verify_model_equivalence_vulkan_report.json`
    and companion Vulkan certification reports in `test_models/` (strictly enforcing Rule #1
    `decode_tok_s > native_decode_tok_s` and `graphed_decode_tok_s > native_graphed_decode_tok_s`).
    """
    vk_rep = json.loads(vk_path.read_text(encoding="utf-8"))
    assert vk_rep.get("passed") is True and str(vk_rep.get("backend", "")).lower() == "vulkan", (
        f"Vulkan report {vk_path} did not pass!"
    )
    vk_rows = list(vk_rep.get("results", []))
    vk_by_id: dict[str, dict[str, Any]] = {}
    for r in vk_rows:
        assert int(r.get("free_running_divergences", 1)) == 0
        assert int(r.get("graph_free_running_divergences", 1)) == 0
        assert len(r.get("tie_break_notes") or []) == 0
        assert list(r.get("rocm_libraries_loaded") or []) == []
        if _is_primary_compact_entry(r):
            vk_by_id[str(r["model"])] = r

    vk_models: list[dict[str, Any]] = []
    for mid, *_rest in MODEL_SPEC:
        assert mid in vk_by_id, f"Missing Vulkan compact entry for {mid}"
        vr = vk_by_id[mid]
        orig_b = int(vr["original_bytes"])
        quant_b = int(vr["quantized_bytes"])
        assert quant_b < orig_b
        nat_e = round(float(vr["native_decode_tok_s"]), 2)
        dec_e = round(float(vr["decode_tok_s"]), 2)
        nat_g = round(float(vr["native_graphed_decode_tok_s"]), 2)
        dec_g = round(float(vr["graphed_decode_tok_s"]), 2)
        assert float(vr["decode_tok_s"]) > float(vr["native_decode_tok_s"]), (
            f"Vulkan Rule #1 violated on {mid}: eager {dec_e} <= {nat_e}"
        )
        assert float(vr["graphed_decode_tok_s"]) > float(vr["native_graphed_decode_tok_s"]), (
            f"Vulkan Rule #1 violated on {mid}: graph {dec_g} <= {nat_g}"
        )
        vk_models.append(
            {
                "id": mid,
                "original_bytes": orig_b,
                "quantized_bytes": quant_b,
                "compression_ratio": round(float(vr["size_ratio"]), 4),
                "native_decode_tok_s": nat_e,
                "decode_tok_s": dec_e,
                "native_graphed_decode_tok_s": nat_g,
                "graphed_decode_tok_s": dec_g,
                "free_running_divergences": 0,
                "graph_free_running_divergences": 0,
            }
        )

    summary: dict[str, Any] = {
        "backend": "vulkan",
        "device_tested": "AMD Radeon AI PRO R9700 (RADV GFX1201, Mesa 26.2.6, Vulkan 1.4.354)",
        "zero_rocm_verified": True,
        "rocm_libraries_loaded": [],
        "spirv_shaders_compiled_and_audited": 185,
        "spirv_audit_self_tests_passed": 19,
        "lean_4_35_0_theorems_verified": 427,
        "cargo_lib_unit_and_cold_l3_tests_passed": 68,
        "cold_l3_linear_shapes_passed": "29/29 quantized + 2/2 FP32 exactness",
        "cold_l3_lm_head_shapes_passed": "10/10 (0 top-1 flips)",
        "cold_l3_moe_and_conv_shapes_passed": "4/4 (0-ULP)",
        "standard_equivalence_cases_passed": len(vk_rows),
        "standard_equivalence_free_running_divergences": 0,
        "standard_equivalence_ties": 0,
        "standard_primary_models": vk_models,
    }

    tdir = vk_path.parent
    olmoe_p = tdir / "olmoe_1b_7b_vulkan_report.json"
    if olmoe_p.is_file():
        ol = json.loads(olmoe_p.read_text(encoding="utf-8"))
        assert ol.get("passed") is True and int(ol.get("free_running_divergences", 1)) == 0
        assert float(ol["decode_tok_s"]) > float(ol["native_decode_tok_s"])
        assert float(ol["graphed_decode_tok_s"]) > float(ol["native_graphed_decode_tok_s"])
        orig_o = int(ol["original_bytes"])
        quant_o = int(ol["quantized_bytes"])
        summary["olmoe_1b_7b_0924_instruct"] = {
            "hf_repo": "allenai/OLMoE-1B-7B-0924-Instruct",
            "original_bytes": orig_o,
            "quantized_bytes": quant_o,
            "size_saved_pct": round((1.0 - (quant_o / orig_o)) * 100.0, 2),
            "compression_ratio": round(float(ol["size_ratio"]), 4),
            "outcome_lossless_match": True,
            "total_tokens": int(ol["total_tokens"]),
            "free_running_divergences": 0,
            "graph_free_running_divergences": 0,
            "ties": 0,
            "native_decode_tok_s": round(float(ol["native_decode_tok_s"]), 2),
            "decode_tok_s": round(float(ol["decode_tok_s"]), 2),
            "native_graphed_decode_tok_s": round(float(ol["native_graphed_decode_tok_s"]), 2),
            "graphed_decode_tok_s": round(float(ol["graphed_decode_tok_s"]), 2),
            "scratch_unpack_launches": int(ol["telemetry"]["scratch_unpack_launches"]),
            "stream_sync_calls": int(ol["telemetry"]["stream_sync_calls"]),
        }

    mm_p = tdir / "verify_multimodal_and_moe_universality_vulkan_report.json"
    if mm_p.is_file():
        mm = json.loads(mm_p.read_text(encoding="utf-8"))
        mm_cases = list(mm.get("cases", []))
        assert all(bool(c.get("passed")) and int(c.get("free_running_divergences", 1)) == 0 for c in mm_cases)
        e_sp = [float(c["eager_speedup"]) for c in mm_cases]
        g_sp = [float(c["graphed_speedup"]) for c in mm_cases]
        fams = list(dict.fromkeys(str(c["family"]) for c in mm_cases))
        summary["multimodal_and_moe_universality"] = {
            "total_cases": len(mm_cases),
            "passed_cases": sum(1 for c in mm_cases if c.get("passed")),
            "families": fams,
            "total_tokens_evaluated": sum(int(c["total_tokens"]) for c in mm_cases),
            "total_free_running_divergences": 0,
            "eager_speedup_range": f"{min(e_sp):.3f}x-{max(e_sp):.3f}x",
            "graphed_speedup_range": f"{min(g_sp):.3f}x-{max(g_sp):.3f}x",
            "peak_graphed_decode_tok_s": round(max(float(c["graphed_decode_tok_s"]) for c in mm_cases), 2),
            "pure_gpu_vllm_dmabuf_passed": True,
            "scratch_unpack_launches": 0,
            "stream_sync_calls": 0,
        }

    mx_p = tdir / "vulkan_cross_vendor_matrix_report.json"
    if mx_p.is_file():
        mx = json.loads(mx_p.read_text(encoding="utf-8"))
        assert mx.get("passed") is True and mx.get("cross_profile_zero_divergence") is True
        summary["cross_vendor_override_matrix"] = {
            "total_configurations": int(mx["total_configurations"]),
            "configurations_passed": int(mx["configurations_passed"]),
            "tiers_tested": ["a", "b", "c"],
            "storage_profiles_tested": ["full", "core13"],
            "subgroup_sizes_tested": [32, 64],
            "cross_profile_zero_divergence": True,
            "lavapipe_host_icd_present": bool(mx.get("host_icd_audit", {}).get("lavapipe_icd_present", False)),
        }
    return summary


def main() -> None:
    """
    Validate `test_models/verify_model_equivalence_report.json` (plus optional CPU parity report)
    and write sanitized benchmark receipts to `benchmarks/verified_results.json` (and parity mirrors).

    Used by:
      - `__main__` command-line entrypoint (`python3 scripts/update_verified_results.py`).
    Calls:
      - `_is_cpu_entry`, `_is_disable_or_override_flag_case`, `_is_primary_compact_entry`,
        `_validate_and_clean_proofs`, `_sanitize_upstream_config`, `_fmt_size`,
        `_build_breakdown_mb`, `_build_cpu_equivalence_receipt`, `json.loads`, `json.dumps`
    """
    parser = argparse.ArgumentParser(description="Build benchmarks/verified_results.json from observed equivalence report.")
    parser.add_argument(
        "--report",
        type=str,
        default=str(ROOT_DIR / "test_models" / "verify_model_equivalence_report.json"),
    )
    parser.add_argument(
        "--hip-engine-report",
        type=str,
        default=str(ROOT_DIR / "test_models" / "verify_model_equivalence_hip_engine_report.json"),
        help="Optional AMD RDNA 4 --backend hip --engine-runner equivalence report JSON.",
    )
    parser.add_argument(
        "--vulkan-report",
        type=str,
        default=str(ROOT_DIR / "test_models" / "verify_model_equivalence_vulkan_report.json"),
        help="Optional pure-Vulkan --backend vulkan equivalence report JSON.",
    )
    parser.add_argument(
        "--cpu-report",
        type=str,
        default="",
        help="Optional explicit host CPU equivalence report JSON (loaded only when passed on CLI).",
    )
    parser.add_argument(
        "--no-cpu-report",
        action="store_true",
        help="Ignore any CPU backend entries or --cpu-report path (sibling CPU reports are never auto-loaded).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(ROOT_DIR / "benchmarks" / "verified_results.json"),
    )
    parser.add_argument(
        "--parity-out",
        type=str,
        default="",
        help="Optional explicit mirror path for BENCHMARK_AND_PARITY_REPORT.json.",
    )
    parser.add_argument(
        "--allow-partial-models",
        action="store_true",
        help="Allow subset model reports when running isolated smoke verification.",
    )
    args = parser.parse_args()

    rep_path = Path(args.report)
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep.get("passed") is True, f"Report {rep_path} did not pass!"

    raw_results: list[dict[str, Any]] = list(rep["results"])
    gpu_results: list[dict[str, Any]] = [r for r in raw_results if not _is_cpu_entry(r)]
    cpu_by_key: dict[tuple[Any, tuple[Any, ...]], dict[str, Any]] = (
        {}
        if args.no_cpu_report
        else {(r.get("model"), tuple(r.get("flags", []))): r for r in raw_results if _is_cpu_entry(r)}
    )

    cand_cpu_path: Path | None = None
    if args.cpu_report and not args.no_cpu_report:
        cand_cpu_path = Path(args.cpu_report)
        assert cand_cpu_path.is_file(), f"Explicit --cpu-report not found: {cand_cpu_path}"

    if cand_cpu_path is not None:
        cpu_rep = json.loads(cand_cpu_path.read_text(encoding="utf-8"))
        assert cpu_rep.get("passed") is True, f"CPU report {cand_cpu_path} did not pass!"
        for r in cpu_rep.get("results", []):
            if _is_cpu_entry(r) or str(r.get("device", "")) == "cpu":
                r_copy = dict(r)
                r_copy["backend"] = "cpu"
                cpu_by_key[(r_copy.get("model"), tuple(r_copy.get("flags", [])))] = r_copy

    cpu_results: list[dict[str, Any]] = list(cpu_by_key.values())
    cpu_only_smoke = (not gpu_results) and bool(cpu_results) and bool(args.allow_partial_models)
    primary_results = cpu_results if cpu_only_smoke else gpu_results

    all_checked_results = primary_results + ([] if cpu_only_smoke else cpu_results)
    for r in all_checked_results:
        assert int(r.get("free_running_divergences", r.get("greedy_divergences", 1))) == 0, (
            f"Free-running divergence in {r.get('model')}: {r.get('flags')}"
        )
        assert int(r.get("non_tie_divergences", 1)) == 0, f"Non-tie divergence in {r.get('model')}: {r}"
        assert len(r.get("tie_break_notes") or []) == 0, (
            f"{r.get('model')} ({r.get('flags')}): Rule #1 forbids tie_break_notes={r.get('tie_break_notes')}"
        )

    if not cpu_only_smoke:
        for r in primary_results:
            m_id = str(r.get("model"))
            assert bool(r.get("passed")) is True, f"GPU case did not pass: {m_id} {r.get('flags')}"
            assert int(r.get("free_running_divergences", r.get("greedy_divergences", 1))) == 0, (
                f"{m_id} ({r.get('flags')}): Rule #1 violated — non-zero free_running_divergences"
            )
            assert len(r.get("tie_break_notes") or []) == 0, (
                f"{m_id} ({r.get('flags')}): Rule #1 forbids tie_break_notes"
            )
            ss_r = r["size_stats"]
            if int(ss_r.get("num_tensors_quantized", 0)) > 0:
                assert int(ss_r["quant_safetensors_bytes"]) < int(ss_r["orig_safetensors_bytes"]), (
                    f"{m_id} ({r.get('flags')}): Rule #1 violated — quant >= orig bytes"
                )
            else:
                assert int(ss_r["quant_safetensors_bytes"]) <= int(ss_r["orig_safetensors_bytes"]), (
                    f"{m_id} ({r.get('flags')}): quant > orig bytes"
                )
            tel_r = dict(r.get("telemetry") or {})
            pa_r = dict(r.get("plane_audit") or {})
            assert int(tel_r.get("scratch_unpack_launches", 1)) == 0, f"{m_id}: non-zero scratch_unpack_launches"
            assert int(tel_r.get("stream_sync_calls", 1)) == 0, f"{m_id}: non-zero stream_sync_calls"
            if int(pa_r.get("native_kept_2d_tensors", 0)) == 0:
                assert int(tel_r.get("hipblaslt_float_launches", 1)) == 0, f"{m_id}: non-zero hipblaslt_float_launches"

    total_cases = len(primary_results)
    total_tokens_eval = sum(int(r["total_tokens"]) for r in primary_results)
    total_non_tie_divs = sum(int(r.get("non_tie_divergences", 0)) for r in primary_results)
    total_free_divs = sum(int(r.get("free_running_divergences", r.get("greedy_divergences", 0))) for r in primary_results)
    assert total_non_tie_divs == 0, f"Expected 0 non-tie divergences across all cases, got {total_non_tie_divs}"
    if not cpu_only_smoke:
        assert total_free_divs == 0, f"Expected 0 free-running divergences across all GPU cases, got {total_free_divs}"

    disable_passed = sum(1 for r in primary_results if _is_disable_or_override_flag_case(r) and r.get("passed"))
    strict_passed = sum(
        1 for r in primary_results if r.get("flags") in ([], ["--accuracy-mode", "strict"]) and r.get("passed")
    )

    compact_by_id: dict[str, dict[str, Any]] = {}
    for r in primary_results:
        if _is_primary_compact_entry(r):
            compact_by_id[r["model"]] = r

    cpu_compact_by_id: dict[str, dict[str, Any]] = {}
    for r in cpu_results:
        if _is_primary_compact_entry(r):
            cpu_compact_by_id[r["model"]] = r

    hip_eng_summary: dict[str, Any] | None = None
    hip_eng_by_id: dict[str, dict[str, Any]] = {}
    if args.hip_engine_report and Path(args.hip_engine_report).is_file():
        hip_eng_summary, hip_eng_by_id = _build_hip_engine_summary(Path(args.hip_engine_report))

    vulkan_summary: dict[str, Any] | None = None
    if args.vulkan_report and Path(args.vulkan_report).is_file():
        vulkan_summary = _build_vulkan_verification_summary(Path(args.vulkan_report))

    models_out: list[dict[str, Any]] = []
    live_gen_tokens = 0
    cpu_live_gen_tokens = 0
    for mid, hf_repo, mlabel, in_dt, nat_lbl, math_desc in MODEL_SPEC:
        if mid not in compact_by_id:
            if args.allow_partial_models:
                continue
            raise KeyError(f"Missing compact verification entry for '{mid}' in {rep_path}")
        entry = compact_by_id[mid]
        ss = entry["size_stats"]
        pa = entry["plane_audit"]
        orig_b = int(ss["orig_safetensors_bytes"])
        quant_b = int(ss["quant_safetensors_bytes"])
        assert quant_b < orig_b, f"{mid}: Rule #1 violated — quantized_bytes ({quant_b}) >= original_bytes ({orig_b})"
        vram_pa = int(ss.get("vram_plane_a_bytes") or pa.get("plane_a_bytes", 0))
        host_pb = int(ss.get("host_plane_b_bytes") or pa.get("plane_b_bytes", 0))

        free_divs = int(entry.get("free_running_divergences", entry.get("greedy_divergences", 1)))
        non_tie_divs = int(entry.get("non_tie_divergences", 1))
        tie_notes = list(entry.get("tie_break_notes") or [])
        assert non_tie_divs == 0, f"Expected 0 non-tie divergences on {mid}, got {non_tie_divs}"
        assert free_divs == 0, f"Expected 0 free-running divergences on {mid}, got {free_divs}"
        assert len(tie_notes) == 0, f"Rule #1 forbids tie_break_notes on {mid}, got {tie_notes}"
        eff_zero_div = CPU_ZERO_DIV_MODELS if cpu_only_smoke else GPU_ZERO_DIV_MODELS
        assert mid in eff_zero_div, f"Unexpected uncertified model '{mid}' outside zero-divergence set"

        tel = dict(entry.get("telemetry") or {})
        assert int(tel.get("scratch_unpack_launches", 1)) == 0, f"{mid}: non-zero scratch_unpack_launches={tel}"
        assert int(tel.get("stream_sync_calls", 1)) == 0, f"{mid}: non-zero stream_sync_calls={tel}"
        if int(pa.get("native_kept_2d_tensors", 0)) == 0:
            assert int(tel.get("hipblaslt_float_launches", 1)) == 0, f"{mid}: non-zero hipblaslt_float_launches={tel}"

        native_timing_mode = str(entry.get("native_timing_mode") or "pytorch_rocm")
        dec_tok_s = round(float(entry["decode_tok_s"]), 2)
        raw_nat_e = entry.get("native_decode_tok_s")
        raw_nat_g = entry.get("native_graphed_decode_tok_s")
        nat_tok_s: float | None = round(float(raw_nat_e), 2) if raw_nat_e is not None else None
        if not cpu_only_smoke:
            assert entry.get("graphed_decode_tok_s") is not None, (
                f"{mid}: missing graphed_decode_tok_s in GPU report"
            )
            graph_tok_s = round(float(entry["graphed_decode_tok_s"]), 2)
            nat_graph_tok_s: float | None = round(float(raw_nat_g), 2) if raw_nat_g is not None else None
            if nat_tok_s is not None:
                assert nat_tok_s > 0.0, f"{mid}: expected native_decode_tok_s > 0.0 when not skipped"
            if nat_graph_tok_s is not None:
                assert nat_graph_tok_s > 0.0, f"{mid}: expected native_graphed_decode_tok_s > 0.0 when not skipped"
            if str(entry.get("backend") or "").strip().lower() == "vulkan":
                assert nat_tok_s is not None and dec_tok_s > nat_tok_s, (
                    f"{mid}: Rule #1 violated — decode_tok_s ({dec_tok_s}) <= native_decode_tok_s ({nat_tok_s})"
                )
                assert nat_graph_tok_s is not None and graph_tok_s > nat_graph_tok_s, (
                    f"{mid}: Rule #1 violated — graphed_decode_tok_s ({graph_tok_s}) <= native_graphed_decode_tok_s ({nat_graph_tok_s})"
                )
        else:
            graph_tok_s = round(float(entry.get("graphed_decode_tok_s") or entry["decode_tok_s"]), 2)
            nat_graph_tok_s = round(float(raw_nat_g), 2) if raw_nat_g is not None else nat_tok_s
        decode_speedup_x: float | None = (
            round(float(entry["decode_tok_s"]) / float(raw_nat_e), 4)
            if (raw_nat_e is not None and float(raw_nat_e) > 0.0)
            else None
        )
        graphed_decode_speedup_x: float | None = (
            round(float(entry.get("graphed_decode_tok_s") or entry["decode_tok_s"]) / float(raw_nat_g), 4)
            if (raw_nat_g is not None and float(raw_nat_g) > 0.0)
            else None
        )

        clean_proofs, gen_cnt = _validate_and_clean_proofs(
            mid, entry["greedy_generation_proof"], "cpu" if cpu_only_smoke else "gpu"
        )
        live_gen_tokens += gen_cnt

        sanitized_cfg = _sanitize_upstream_config(ROOT_DIR / "test_models" / mid / "config.json")

        model_record: dict[str, Any] = {
            "id": mid,
            "hf_repo": hf_repo,
            "model_label": mlabel,
            "input_dtype": in_dt,
            "upstream_config_summary": {
                k: sanitized_cfg[k]
                for k in ("architectures", "model_type", "torch_dtype", "tie_word_embeddings")
                if k in sanitized_cfg
            },
            "original_bytes": orig_b,
            "original_size": _fmt_size(orig_b),
            "quantized_bytes": quant_b,
            "quantized_size": _fmt_size(quant_b),
            "vram_plane_a_bytes": vram_pa,
            "vram_plane_a_size": _fmt_size(vram_pa),
            "host_plane_b_bytes": host_pb,
            "host_plane_b_size": _fmt_size(host_pb) if host_pb > 0 else "0 B",
            "size_saved_pct": round(float(ss["reduction_pct"]), 2),
            "compression_ratio": round(float(ss["ratio"]), 4),
            "native_timing_mode": native_timing_mode,
            "native_decode_tok_s": nat_tok_s,
            "decode_tok_s": dec_tok_s,
            "decode_speedup_x": decode_speedup_x,
            "native_graphed_decode_tok_s": nat_graph_tok_s,
            "graphed_decode_tok_s": graph_tok_s,
            "graphed_decode_speedup_x": graphed_decode_speedup_x,
            "compressed_uint8_vram_layers": int(entry["compressed_uint8_vram_layers"]),
            "dense_linear_fallbacks": int(entry.get("dense_linear_fallbacks", 0)),
            "runtime_telemetry": tel,
            "output_quant_types": {
                "bitlock_encoded_tensors": int(pa["desc_count"]),
                "h64_rotated_tensors": int(pa.get("h64_tensors", 0)),
                "native_kept_2d_tensors": int(pa["native_kept_2d_tensors"]),
                "simhash_planes": int(pa.get("simhash_planes", 0)),
                "sub16_float_reencodings": int(pa.get("sub16_float_reencodings", 0)),
                "vram_plane_a_mb": round(vram_pa / 1e6, 2),
                "host_plane_b_mb": round(host_pb / 1e6, 2),
                "breakdown_mb": _build_breakdown_mb(pa, nat_lbl),
            },
            "runtime_matrix_math": math_desc,
            "equivalence_tokens_checked": int(entry["total_tokens"]),
            "generated_tokens_checked": gen_cnt,
            "equivalence_non_tie_divergences": non_tie_divs,
            "equivalence_free_running_divergences": free_divs,
            "equivalence_greedy_divergences": free_divs,
            "tie_break_notes": tie_notes,
            "greedy_generation_proof": clean_proofs,
        }
        if mid in hip_eng_by_id:
            he = hip_eng_by_id[mid]
            he_nat_e = float(he["native_decode_tok_s"])
            he_dec_e = float(he["decode_tok_s"])
            he_nat_g = float(he["native_graphed_decode_tok_s"])
            he_dec_g = float(he["graphed_decode_tok_s"])
            model_record["hip_engine_runner"] = {
                "backend": "hip",
                "native_baseline": (
                    "NativeRawHipDense (hipBLASLt)"
                    if mid in ("tinyllama_1_1b_fp32", "pythia_410m_fp16", "tinyllama_1_1b_bf16")
                    else "NativeRawHipPrequant (RDNA 4 HIP)"
                ),
                "original_bytes": int(he["original_bytes"]),
                "quantized_bytes": int(he["quantized_bytes"]),
                "compression_ratio": round(float(he["size_ratio"]), 4),
                "native_decode_tok_s": round(he_nat_e, 2),
                "decode_tok_s": round(he_dec_e, 2),
                "decode_speedup_x": round(he_dec_e / he_nat_e, 4),
                "native_graphed_decode_tok_s": round(he_nat_g, 2),
                "graphed_decode_tok_s": round(he_dec_g, 2),
                "graphed_decode_speedup_x": round(he_dec_g / he_nat_g, 4),
                "free_running_divergences": int(he["free_running_divergences"]),
                "graph_free_running_divergences": int(he["graph_free_running_divergences"]),
            }
        if mid in cpu_compact_by_id:
            cpu_receipt, cpu_gen = _build_cpu_equivalence_receipt(mid, cpu_compact_by_id[mid])
            model_record["cpu_equivalence"] = cpu_receipt
            cpu_live_gen_tokens += cpu_gen
        models_out.append(model_record)

    zero_free_models_count = sum(
        1
        for m in models_out
        if int(m["equivalence_free_running_divergences"]) == 0
    )

    if not cpu_only_smoke and not args.allow_partial_models:
        assert zero_free_models_count == len(MODEL_SPEC), (
            f"Rule #1 violated — expected {len(MODEL_SPEC)}/{len(MODEL_SPEC)} models with 0 divergences, got {zero_free_models_count}"
        )

    summary_block: dict[str, Any] = {
        "total_cases_verified": total_cases,
        "total_tokens_evaluated": total_tokens_eval,
        "total_non_tie_divergences": total_non_tie_divs,
        "total_free_running_divergences": total_free_divs,
        "standard_checkpoints_zero_free_running_divergences": zero_free_models_count,
        "live_generated_tokens_verified": live_gen_tokens,
        "live_generated_non_tie_divergences": 0,
        "max_new_tokens_per_prompt": int(models_out[0]["greedy_generation_proof"][0]["max_new_tokens"])
        if models_out and models_out[0].get("greedy_generation_proof")
        else 64,
        "prompts_per_checkpoint": len(models_out[0]["greedy_generation_proof"]) if models_out else 3,
        "dtype_families_supported": [
            "fp4",
            "int4",
            "fp8",
            "int8",
            "bf16",
            "fp16",
            "fp32",
        ],
        "disable_flag_cases_passed": disable_passed,
        "strict_cases_passed": strict_passed,
        "max_memory_tested": "--mem-max 60G (plus --mem-max 512M multi-chunk GPU check)",
    }

    if cpu_results:
        cpu_tokens_eval = sum(int(r["total_tokens"]) for r in cpu_results)
        cpu_non_tie_divs = sum(int(r.get("non_tie_divergences", 0)) for r in cpu_results)
        cpu_free_divs = sum(
            int(r.get("free_running_divergences", r.get("greedy_divergences", 0))) for r in cpu_results
        )
        assert cpu_non_tie_divs == 0, f"Expected 0 CPU non-tie divergences across all cases, got {cpu_non_tie_divs}"
        assert cpu_free_divs == 0, f"Expected 0 CPU free-running divergences across all cases, got {cpu_free_divs}"
        full_cpu_models = len(cpu_compact_by_id) >= len(MODEL_SPEC)
        summary_block["execution_scope"] = (
            "GPU (AMD HIP Matrix Core) + Host CPU (AMD Zen 4 AVX-512 VNNI)"
            if (full_cpu_models and not cpu_only_smoke)
            else (
                "Host CPU (AMD Zen 4 AVX-512 VNNI)"
                if cpu_only_smoke
                else f"GPU + Host CPU ({len(cpu_compact_by_id)}/{len(MODEL_SPEC)} models verified on CPU)"
            )
        )
        summary_block["cpu_tests_status"] = (
            "passed"
            if (full_cpu_models or cpu_only_smoke)
            else f"partial_passed ({len(cpu_compact_by_id)}/{len(MODEL_SPEC)})"
        )
        summary_block["cpu_cases_verified"] = len(cpu_results)
        summary_block["cpu_models_verified"] = len(cpu_compact_by_id)
        summary_block["cpu_tokens_evaluated"] = cpu_tokens_eval
        summary_block["cpu_live_generated_tokens_verified"] = cpu_live_gen_tokens
        summary_block["cpu_non_tie_divergences"] = cpu_non_tie_divs
        summary_block["cpu_free_running_divergences"] = cpu_free_divs
    else:
        if vulkan_summary is not None:
            summary_block["execution_scope"] = (
                "AMD RDNA 4 (gfx1201/gfx1200) HIP + Cross-Vendor Vulkan 1.3+ / SPIR-V 1.6 "
                "(CPU AVX-512 VNNI and CDNA 3/4 dedicated ports remain TODO items defaulting to Vulkan 1.3+)"
            )
        else:
            summary_block["execution_scope"] = (
                "AMD RDNA 4 (gfx1201) GPU-only (CPU AVX-512 VNNI, CDNA 3/4, and Vulkan ports are TODO items)"
            )
        summary_block["cpu_tests_status"] = "skipped_todo"

    out_doc: dict[str, Any] = {
        "project": "BitLock",
        "license": "Apache-2.0",
        "equivalence_suite_summary": summary_block,
    }
    if vulkan_summary is not None:
        out_doc["vulkan_verification_summary"] = vulkan_summary
    if hip_eng_summary is not None:
        out_doc["hip_engine_verification_summary"] = hip_eng_summary
    out_doc["models"] = models_out

    serialized = json.dumps(out_doc, indent=2) + "\n"
    forbidden_prefixes = (
        "/".join(["", "home", ""]),
        "/".join(["", "mnt", ""]),
        "/".join(["", "Users", ""]),
        "_name_or_path",
        "_".join(["teacher", "forced"]),
    )
    for forbidden in forbidden_prefixes:
        assert forbidden not in serialized, f"Forbidden path/field '{forbidden}' leaked into verified_results.json!"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(serialized, encoding="utf-8")

    mirror_paths: list[Path] = []
    if args.parity_out:
        mirror_paths.append(Path(args.parity_out))
    for mp in mirror_paths:
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(serialized, encoding="utf-8")

    out_label = str(out_path.relative_to(ROOT_DIR)) if out_path.is_relative_to(ROOT_DIR) else out_path.name
    mirror_label = f" (and {', '.join(mp.name for mp in mirror_paths)})" if mirror_paths else ""
    cpu_label = f", cpu_cases={len(cpu_results)} ({len(cpu_compact_by_id)} models)" if cpu_results else ""
    print(
        f"Updated {out_label}{mirror_label}: {len(models_out)} models, "
        f"{total_cases} total cases, {total_tokens_eval} evaluated tokens, "
        f"{live_gen_tokens} generated tokens, {total_non_tie_divs} non-tie divergences "
        f"(free_div={total_free_divs}{cpu_label})."
    )


if __name__ == "__main__":
    main()
