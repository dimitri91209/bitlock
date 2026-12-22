#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Single standardized entrypoint to run the full BitLock Vulkan 1.3+ verification & benchmark suite
across all 7 standard dtype checkpoints plus optional external BF16 checkpoints, optionally refresh
stock HuggingFace + PyTorch ROCm baselines, save canonical JSON receipts under one output directory,
and render the canonical 4-row Markdown tables via `scripts/render_four_row_tables.py`.

Fails fast with hard assertions by default (no swallowed errors, no `--record-only` hiding flips).
Pass `--continue-on-error` only when diagnosing multiple models in one sweep; the script still exits
non-zero if any assertion fails.

Used by:
  - Direct CLI execution:
      python3 scripts/run_full_benchmark_suite.py --external-models-dir <MODELS_DIR>
Calls:
  - `scripts/verify_model_equivalence.py` (`--export-hf-reference` and `--backend vulkan --engine-runner`)
  - `scripts/verify_external_checkpoint.py` (`--backend vulkan --engine-runner`)
  - `scripts/render_four_row_tables.py`
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_MODELS_DIR = REPO_ROOT / "test_models"

STANDARD_MODELS: tuple[str, ...] = (
    "tinyllama_1_1b_fp32",
    "pythia_410m_fp16",
    "tinyllama_1_1b_bf16",
    "tinyllama_1_1b_fp8",
    "tinyllama_1_1b_w8a8_i8",
    "tinyllama_1_1b_gptq_int4",
)

NVFP4_MODEL = "tinyllama_1_1b_nvfp4"

EXTERNAL_SPECS: tuple[tuple[str, str], ...] = (
    ("qwen3_8b", "Qwen--Qwen3-8B"),
    ("olmoe_1b_7b_instruct", "allenai--OLMoE-1B-7B-0924-Instruct"),
)

HF_SUPPORTED_STANDARD: tuple[str, ...] = (
    "tinyllama_1_1b_fp32",
    "pythia_410m_fp16",
    "tinyllama_1_1b_bf16",
    "tinyllama_1_1b_fp8",
    "tinyllama_1_1b_w8a8_i8",
)


def _vulkan_env() -> dict[str, str]:
    """Pure-Vulkan subprocess environment with `LD_LIBRARY_PATH` stripped and bytecode disabled."""
    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("LSI4_VULKAN_BIN_DIR", str(REPO_ROOT / "gpu_vulkan" / "bin"))
    return env


def _hf_env() -> dict[str, str]:
    """Stock-HF subprocess environment without `PYTHONPATH` autoload hooks."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _nvfp4_fp4_on_index() -> int:
    """Resolve the index of `tinyllama_1_1b_nvfp4 --accuracy-mode compact --fp4=true`."""
    scripts_common = str(REPO_ROOT / "scripts" / "common")
    if scripts_common not in sys.path:
        sys.path.insert(0, scripts_common)
    import engine_runner_cli as erc  # type: ignore[import-not-found]

    for idx, (mkey, flags, _mask) in enumerate(erc.ENGINE_DISABLE_FLAG_CASES):
        if mkey == NVFP4_MODEL and "--fp4=true" in flags:
            return idx
    raise RuntimeError("Could not find NVFP4 --fp4=true case in ENGINE_DISABLE_FLAG_CASES")


def _assert_case_invariants(case: dict[str, Any], label: str) -> list[str]:
    """Check strict Rule #1 invariants on one JSON result dict and return failure strings."""
    errs: list[str] = []
    if not case.get("outcome_lossless_match", False):
        errs.append(f"{label}: outcome_lossless_match != True")
    orig = int(case.get("original_bytes") or 0)
    qb = int(case.get("quantized_bytes") or 0)
    if orig <= 0 or qb <= 0 or qb >= orig:
        errs.append(f"{label}: strict shrink violated (quant={qb} >= orig={orig})")
    free_div = int(case.get("free_running_divergences") or 0)
    graph_div = int(case.get("graph_free_running_divergences") or 0)
    if free_div != 0:
        errs.append(f"{label}: free_running_divergences={free_div} != 0")
    if graph_div != 0:
        errs.append(f"{label}: graph_free_running_divergences={graph_div} != 0")
    rocm_libs = case.get("rocm_libraries_loaded") or []
    if rocm_libs:
        errs.append(f"{label}: unexpected ROCm libraries loaded on Vulkan: {rocm_libs}")
    return errs


def _run_step(cmd: list[str], env: dict[str, str], label: str, continue_on_error: bool) -> int:
    print(f"\n=== [{label}] ===", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0 and not continue_on_error:
        raise SystemExit(f"FAIL FAST: {label} exited with code {proc.returncode}")
    return proc.returncode


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Run the unified BitLock Vulkan 1.3+ verification & benchmark suite."
    )
    p.add_argument(
        "--out-dir",
        default=str(TEST_MODELS_DIR / "bench_four_row"),
        help="Standardized directory for all JSON receipts and four_row_tables.md.",
    )
    p.add_argument(
        "--hf-reference-dir",
        default=str(TEST_MODELS_DIR / "hf_reference"),
        help="Directory holding stock HF + PyTorch ROCm reference JSONs (<model_key>.json).",
    )
    p.add_argument(
        "--external-models-dir",
        default=os.environ.get("BITLOCK_EXTERNAL_MODELS_DIR", ""),
        help="Optional read-only root containing external BF16 checkpoints (e.g. Qwen--Qwen3-8B).",
    )
    p.add_argument(
        "--refresh-hf-reference",
        action="store_true",
        help="Re-run stock HF + PyTorch ROCm baselines into --hf-reference-dir before Vulkan runs.",
    )
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--bench-tokens", type=int, default=32)
    p.add_argument("--bench-iters", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--mem-max", default="48G")
    p.add_argument("--measure-no-spec", action="store_true")
    p.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Record failures and keep running remaining models (still exits non-zero at end).",
    )
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    hf_dir = Path(args.hf_reference_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_dir.mkdir(parents=True, exist_ok=True)

    ext_root = Path(args.external_models_dir) if args.external_models_dir else None
    ephemeral_dir = Path("/dev/shm/lsi4_ephemeral_full_suite")
    vk_env = _vulkan_env()
    hf_env = _hf_env()
    py = sys.executable

    all_errors: list[str] = []
    report_paths: list[Path] = []
    model_order: list[str] = []

    try:
        # Step 1: Optional fresh stock HF + PyTorch ROCm reference export (TTFT + Eager + Graph + tokens).
        if args.refresh_hf_reference:
            hf_jobs: list[tuple[str, Path]] = [
                (k, TEST_MODELS_DIR / k) for k in HF_SUPPORTED_STANDARD if (TEST_MODELS_DIR / k).is_dir()
            ]
            if ext_root is not None:
                for key, subdir in EXTERNAL_SPECS:
                    cand = ext_root / subdir
                    if cand.is_dir():
                        hf_jobs.append((key, cand))
            for key, src in hf_jobs:
                rc = _run_step(
                    [
                        py,
                        str(REPO_ROOT / "scripts" / "verify_model_equivalence.py"),
                        "--export-hf-reference",
                        "--model-dir",
                        str(src),
                        "--model-key",
                        key,
                        "--out-dir",
                        str(hf_dir),
                        "--reps",
                        str(args.reps),
                        "--max-new-tokens",
                        str(args.max_new_tokens),
                    ],
                    hf_env,
                    f"hf_ref:{key}",
                    args.continue_on_error,
                )
                if rc != 0:
                    all_errors.append(f"hf_ref:{key}: exited {rc}")

        # Step 2: Standard 6 models (incl. BF16 auto-routed to next_gen/bf16/ via unified Lsi4ModelRunner).
        std_report = out_dir / "standard_vulkan.json"
        std_cmd = [
            py,
            str(REPO_ROOT / "scripts" / "verify_model_equivalence.py"),
            "--backend",
            "vulkan",
            "--engine-runner",
            "--suite",
            "all",
            "--no-disable-flags",
            "--models",
            *STANDARD_MODELS,
            "--hf-reference-dir",
            str(hf_dir),
            "--reps",
            str(args.reps),
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--bench-tokens",
            str(args.bench_tokens),
            "--bench-iters",
            str(args.bench_iters),
            "--max-seq-len",
            str(args.max_seq_len),
            "--force-quantize",
            "--work-dir",
            str(ephemeral_dir / "standard_work"),
            "--report-out",
            str(std_report),
        ]
        if args.measure_no_spec:
            std_cmd.append("--measure-no-spec")
        if args.continue_on_error:
            std_cmd.append("--record-only")
        rc = _run_step(std_cmd, vk_env, "standard_6_vulkan", args.continue_on_error)
        if rc != 0:
            all_errors.append(f"standard_6_vulkan: exited {rc}")
        if std_report.is_file():
            report_paths.append(std_report)
            std_doc = json.loads(std_report.read_text(encoding="utf-8"))
            for row in std_doc.get("results", []):
                all_errors.extend(_assert_case_invariants(row, row.get("model", "unknown")))
        model_order.extend(STANDARD_MODELS)

        # Step 3: NVFP4 with explicit --fp4=true (default host policy disables FP4 output).
        nv_idx = _nvfp4_fp4_on_index()
        nv_report = out_dir / "nvfp4_fp4on_vulkan.json"
        nv_cmd = [
            py,
            str(REPO_ROOT / "scripts" / "verify_model_equivalence.py"),
            "--backend",
            "vulkan",
            "--engine-runner",
            "--suite",
            "disable",
            "--disable-slice",
            f"{nv_idx}:{nv_idx + 1}",
            "--hf-reference-dir",
            str(hf_dir),
            "--reps",
            str(args.reps),
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--bench-tokens",
            str(args.bench_tokens),
            "--bench-iters",
            str(args.bench_iters),
            "--max-seq-len",
            str(args.max_seq_len),
            "--force-quantize",
            "--work-dir",
            str(ephemeral_dir / "nvfp4_work"),
            "--report-out",
            str(nv_report),
        ]
        if args.continue_on_error:
            nv_cmd.append("--record-only")
        rc = _run_step(nv_cmd, vk_env, "nvfp4_fp4on_vulkan", args.continue_on_error)
        if rc != 0:
            all_errors.append(f"nvfp4_fp4on_vulkan: exited {rc}")
        if nv_report.is_file():
            report_paths.append(nv_report)
            nv_doc = json.loads(nv_report.read_text(encoding="utf-8"))
            for row in nv_doc.get("results", []):
                all_errors.extend(_assert_case_invariants(row, f"{NVFP4_MODEL} --fp4=true"))
        model_order.append(NVFP4_MODEL)

        # Step 4: Optional external BF16 checkpoints (read-only input dir).
        if ext_root is not None:
            for key, subdir in EXTERNAL_SPECS:
                src = ext_root / subdir
                if not src.is_dir():
                    raise FileNotFoundError(f"Expected external checkpoint not found: {src}")
                ext_report = out_dir / f"{key}_compact_vulkan.json"
                ext_cmd = [
                    py,
                    str(REPO_ROOT / "scripts" / "verify_external_checkpoint.py"),
                    "--input",
                    str(src),
                    "--output",
                    str(ephemeral_dir / f"q_{key}"),
                    "--model-key",
                    key,
                    "--backend",
                    "vulkan",
                    "--engine-runner",
                    "--hf-reference-dir",
                    str(hf_dir),
                    "--reps",
                    str(args.reps),
                    "--max-new-tokens",
                    str(args.max_new_tokens),
                    "--bench-tokens",
                    str(args.bench_tokens),
                    "--bench-iters",
                    str(args.bench_iters),
                    "--max-seq-len",
                    str(args.max_seq_len),
                    "--mem-max",
                    args.mem_max,
                    "--force-quantize",
                    "--json-out",
                    str(ext_report),
                ]
                if args.measure_no_spec:
                    ext_cmd.append("--measure-no-spec")
                if args.continue_on_error:
                    ext_cmd.append("--record-only")
                rc = _run_step(ext_cmd, vk_env, f"external:{key}", args.continue_on_error)
                if rc != 0:
                    all_errors.append(f"external:{key}: exited {rc}")
                if ext_report.is_file():
                    report_paths.append(ext_report)
                    ext_doc = json.loads(ext_report.read_text(encoding="utf-8"))
                    all_errors.extend(_assert_case_invariants(ext_doc, key))
                model_order.append(key)

        # Step 5: Render canonical 4-row Markdown tables from saved JSON receipts.
        if report_paths:
            table_out = out_dir / "four_row_tables.md"
            render_cmd = [
                py,
                str(REPO_ROOT / "scripts" / "render_four_row_tables.py"),
                "--hf-reference-dir",
                str(hf_dir),
                "--reports",
                *[str(p) for p in report_paths],
                "--include-vulkan-ablations",
                "--model-order",
                ",".join(model_order),
                "--out",
                str(table_out),
            ]
            _run_step(render_cmd, vk_env, "render_four_row_tables", args.continue_on_error)
            print(f"\nSaved canonical receipts and tables in: {out_dir}", flush=True)
    finally:
        if ephemeral_dir.exists():
            shutil.rmtree(ephemeral_dir, ignore_errors=True)

    if all_errors:
        print("\n=== SUITE ASSERTION FAILURES ===", flush=True)
        for err in all_errors:
            print(f"  - {err}", flush=True)
        raise SystemExit(1)
    print("\nALL SUITE ASSERTIONS PASSED.", flush=True)


if __name__ == "__main__":
    main()
