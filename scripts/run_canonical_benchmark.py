#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Canonical, reproducible BitLock benchmark and longer-horizon exactness suite for all 9 models.

What this computes and why:
  For each configured model (all 7 local dtype checkpoints under `test_models/` plus
  `Qwen/Qwen3-8B` and `allenai/OLMoE-1B-7B-0924-Instruct` read-only from HF cache or `BITLOCK_MODELS_DIR`),
  this script performs four isolated stages with zero leftover `/dev/shm/bitlock_ephemeral_*` data:
    1. Quantize unmodified `.safetensors` -> `/dev/shm/bitlock_ephemeral_canon_<key>/q` and verify
       bit-exact weight round-trip (`bitlock verify`, `outcome_lossless_match == True`) with
       `LD_LIBRARY_PATH` stripped and zero extra runtime env vars (`--fp4=true` on `nvfp4` only).
    2. Run `256`-token shared-question decode benchmark (`bitlock model-bench --backend vulkan
       --graph`, pure-Rust `ModelTokenizer`) on both the quantized BitLock checkpoint and the
       unmodified checkpoint (`0 OpTypeFloat`, zero-split-plane `gemv_passthrough_native` `VK Native`).
    3. Run `>= 192`-token free-running greedy exactness verification against `0 OpTypeFloat`
       `VK Native` (`integrations/bitlock/engine_runner.py:compare_native_vs_bitlock_engine`) in a
       clean subprocess with `LD_LIBRARY_PATH` stripped, asserting `0` eager flips, `0` graph flips,
       `0` ties, `0` ROCm libs loaded, and `0` scratch/float/sync telemetry.
    4. Run the `256`-token native `HF + PyTorch ROCm` baseline in a separate subprocess using
       `_rocm_sdk_devel` (`LD_LIBRARY_PATH=$ROCM_PATH/lib`), setting
       `TORCH_BLAS_PREFER_HIPBLASLT=0 ROCBLAS_USE_HIPBLASLT=0` BEFORE `import torch` on `fp32`,
       and using `_build_native_rocm_bench_model` (`torch._scaled_mm` / `torch._int_mm`) on
       `fp8` / `int8`. (`gptq_int4` and `nvfp4` record `null` where gfx1201 lacks a native kernel.)

  Results are written to `benchmarks/canonical_benchmark_results.json` (`schema_version = 1`)
  using exact integer byte counts and integer basis-point `shrink_pct` calculation (zero float
  accumulators; medians via sorting).

Used by:
  - Direct CLI execution:
      python3 scripts/run_canonical_benchmark.py --output benchmarks/canonical_benchmark_results.json
  - Server dynamic quantization recommendations (`engine/src/serve/` & `commands_serve.rs`).
Calls:
  - `engine/target/release/bitlock` (`quantize-model`, `verify`, `model-bench`)
  - `integrations/bitlock/engine_runner.py` (`compare_native_vs_bitlock_engine`)
  - `scripts/common/hf_reference.py` (`_eager_decode_samples`, `_graphed_decode_samples`)
  - `scripts/common/rocm_native_bench.py` (`build_native_rocm_bench_model`)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_MODELS_DIR = REPO_ROOT / "test_models"
BITLOCK_BIN = REPO_ROOT / "engine" / "target" / "release" / "bitlock"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "benchmarks" / "canonical_benchmark_results.json"

def _default_rocm_path() -> Path:
    env_rocm = os.environ.get("ROCM_PATH", "").strip()
    if env_rocm:
        return Path(env_rocm)
    cand = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "_rocm_sdk_devel"
    )
    if cand.is_dir():
        return cand
    return Path("")


def _extra_model_roots() -> tuple[Path, ...]:
    raw = os.environ.get("BITLOCK_MODELS_DIR", "").strip()
    if not raw:
        return ()
    return tuple(Path(p.strip()) for p in raw.split(os.pathsep) if p.strip())


def _optional_olmoe_quants_root() -> Path | None:
    raw = os.environ.get("BITLOCK_OLMOE_QUANTS_DIR", "").strip()
    return Path(raw) if raw else None


def _portable_rocm_label(rocm_path: Path) -> str:
    return rocm_path.name or "rocm"


DEFAULT_ROCM_PYTHON = Path(os.environ.get("BITLOCK_ROCM_PYTHON", sys.executable))
DEFAULT_ROCM_PATH = _default_rocm_path()
HF_HUB_CACHE = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub")))
OPTIONAL_OLMOE_QUANTS_ROOT = _optional_olmoe_quants_root()

SHARED_BENCHMARK_QUESTION = (
    "Explain step by step how a CPU executes a machine learning matrix multiplication from "
    "loading tensors into cache through writing the final output, including tiling, loop "
    "ordering, SIMD vectorization, and memory bandwidth bottlenecks."
)

EPHEMERAL_PREFIX = "/dev/shm/bitlock_ephemeral_canon_"


TINYLLAMA_CHAT_PROMPT = (
    "<|system|>\nYou are a helpful assistant.</s>\n"
    f"<|user|>\n{SHARED_BENCHMARK_QUESTION}</s>\n"
    "<|assistant|>\n"
)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    source_dtype: str
    format_id: int
    codec_name: str
    rel_or_hub_name: str
    is_external: bool = False
    hf_cache_dir_name: str | None = None
    extra_quant_flags: tuple[str, ...] = ()
    mem_max: str = "16G"
    hf_mode: str = "stock"  # "stock" | "prequant_rocm" | "unsupported"
    use_chat_template: bool = False
    equiv_bench_tokens: int = 32
    equiv_min_iters: int = 2
    equiv_reps: int = 1
    is_optional: bool = False
    optional_dir_root: Path | None = None


MODEL_CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="tinyllama_1_1b_bf16",
        source_dtype="bf16",
        format_id=10,
        codec_name="bf16_subtractive_seven_octave",
        rel_or_hub_name="tinyllama_1_1b_bf16",
        mem_max="16G",
        hf_mode="stock",
        use_chat_template=True,
    ),
    ModelSpec(
        key="pythia_410m_fp16",
        source_dtype="fp16",
        format_id=11,
        codec_name="fp16_subtractive_four_octave",
        rel_or_hub_name="pythia_410m_fp16",
        mem_max="12G",
        hf_mode="stock",
    ),
    ModelSpec(
        key="tinyllama_1_1b_fp32",
        source_dtype="fp32",
        format_id=12,
        codec_name="fp32_seven_octave_split_draft",
        rel_or_hub_name="tinyllama_1_1b_fp32",
        mem_max="20G",
        hf_mode="stock",
    ),
    ModelSpec(
        key="tinyllama_1_1b_fp8",
        source_dtype="fp8",
        format_id=14,
        codec_name="fp8_e4m3_seven_octave_split_draft",
        rel_or_hub_name="tinyllama_1_1b_fp8",
        mem_max="12G",
        hf_mode="prequant_rocm",
        use_chat_template=True,
    ),
    ModelSpec(
        key="tinyllama_1_1b_w8a8_i8",
        source_dtype="int8",
        format_id=7,
        codec_name="int8_centered_7bit_swar_tile",
        rel_or_hub_name="tinyllama_1_1b_w8a8_i8",
        mem_max="12G",
        hf_mode="prequant_rocm",
        use_chat_template=True,
    ),
    ModelSpec(
        key="tinyllama_1_1b_gptq_int4",
        source_dtype="gptq_int4",
        format_id=13,
        codec_name="gptq_int4_split_three_bit_core",
        rel_or_hub_name="tinyllama_1_1b_gptq_int4",
        mem_max="12G",
        hf_mode="unsupported",
        use_chat_template=True,
    ),
    ModelSpec(
        key="tinyllama_1_1b_nvfp4",
        source_dtype="nvfp4",
        format_id=9,
        codec_name="nvfp4_e2m1_delta4_scales",
        rel_or_hub_name="tinyllama_1_1b_nvfp4",
        extra_quant_flags=("--fp4=true",),
        mem_max="12G",
        hf_mode="unsupported",
        use_chat_template=True,
    ),
    ModelSpec(
        key="qwen3_8b",
        source_dtype="bf16",
        format_id=10,
        codec_name="bf16_subtractive_seven_octave",
        rel_or_hub_name="Qwen--Qwen3-8B",
        is_external=True,
        hf_cache_dir_name="models--Qwen--Qwen3-8B",
        mem_max="48G",
        hf_mode="stock",
        equiv_bench_tokens=32,
        equiv_min_iters=1,
        equiv_reps=1,
    ),
    ModelSpec(
        key="olmoe_1b_7b",
        source_dtype="bf16",
        format_id=10,
        codec_name="bf16_subtractive_seven_octave",
        rel_or_hub_name="allenai--OLMoE-1B-7B-0924-Instruct",
        is_external=True,
        hf_cache_dir_name="models--allenai--OLMoE-1B-7B-0924-Instruct",
        mem_max="48G",
        hf_mode="stock",
        equiv_bench_tokens=32,
        equiv_min_iters=1,
        equiv_reps=1,
    ),
    ModelSpec(
        key="olmoe_fp8",
        source_dtype="fp8",
        format_id=14,
        codec_name="fp8_e4m3_seven_octave_split_draft",
        rel_or_hub_name="olmoe_fp8",
        is_external=True,
        is_optional=True,
        optional_dir_root=OPTIONAL_OLMOE_QUANTS_ROOT,
        mem_max="40G",
        hf_mode="prequant_rocm",
        equiv_bench_tokens=32,
        equiv_min_iters=1,
        equiv_reps=1,
    ),
    ModelSpec(
        key="olmoe_int8",
        source_dtype="int8",
        format_id=7,
        codec_name="int8_centered_7bit_swar_tile",
        rel_or_hub_name="olmoe_int8",
        is_external=True,
        is_optional=True,
        optional_dir_root=OPTIONAL_OLMOE_QUANTS_ROOT,
        mem_max="40G",
        hf_mode="prequant_rocm",
        equiv_bench_tokens=32,
        equiv_min_iters=1,
        equiv_reps=1,
    ),
    ModelSpec(
        key="olmoe_nvfp4",
        source_dtype="nvfp4",
        format_id=9,
        codec_name="nvfp4_e2m1_delta4_scales",
        rel_or_hub_name="olmoe_nvfp4",
        is_external=True,
        is_optional=True,
        optional_dir_root=OPTIONAL_OLMOE_QUANTS_ROOT,
        extra_quant_flags=("--fp4=true",),
        mem_max="40G",
        hf_mode="unsupported",
        equiv_bench_tokens=32,
        equiv_min_iters=1,
        equiv_reps=1,
    ),
    ModelSpec(
        key="olmoe_gptq_int4",
        source_dtype="gptq_int4",
        format_id=13,
        codec_name="gptq_int4_split_three_bit_core",
        rel_or_hub_name="olmoe_gptq_int4",
        is_external=True,
        is_optional=True,
        optional_dir_root=OPTIONAL_OLMOE_QUANTS_ROOT,
        mem_max="40G",
        hf_mode="unsupported",
        equiv_bench_tokens=32,
        equiv_min_iters=1,
        equiv_reps=1,
    ),
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def exact_safetensors_bytes(model_dir: Path) -> int:
    """Exact integer sum of all `*.safetensors` shard file sizes in `model_dir`."""
    total = 0
    for shard in sorted(model_dir.glob("*.safetensors")):
        total += int(shard.stat().st_size)
    return total


def exact_shrink_pct(orig_bytes: int, quant_bytes: int) -> float:
    """Compute positive percentage saved using exact integer basis-point rounding."""
    if orig_bytes <= 0:
        return 0.0
    saved_bytes = orig_bytes - quant_bytes
    if saved_bytes >= 0:
        bp = (saved_bytes * 10000 + orig_bytes // 2) // orig_bytes
        return float(f"{bp // 100}.{bp % 100:02d}")
    neg_bytes = -saved_bytes
    bp = (neg_bytes * 10000 + orig_bytes // 2) // orig_bytes
    return -float(f"{bp // 100}.{bp % 100:02d}")


def median_float(values: list[float]) -> float | None:
    """Median via sorting only (zero float accumulation)."""
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    return ordered[len(ordered) // 2]


def round_rate(val: float | None) -> float | None:
    if val is None:
        return None
    return round(float(val), 2)


def read_mem_available_kib() -> int:
    meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
    for line in meminfo.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return int(parts[1])
    return 0


def read_gpu_busy_percent() -> int | None:
    for p in sorted(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent")):
        try:
            return int(p.read_text(encoding="utf-8").strip())
        except OSError:
            continue
    return None


def resolve_model_source_dir(spec: ModelSpec) -> Path:
    """Resolve read-only source directory; checks HF cache snapshots with real shards first."""
    if not spec.is_external:
        cand = TEST_MODELS_DIR / spec.rel_or_hub_name
        if not cand.is_dir():
            raise FileNotFoundError(f"Standard model dir missing: {cand}")
        return cand

    if spec.is_optional:
        if spec.optional_dir_root is not None:
            opt_cand = spec.optional_dir_root / spec.rel_or_hub_name
            if opt_cand.is_dir() and any(opt_cand.glob("*.safetensors")):
                return opt_cand
        for root in _extra_model_roots():
            cand = root / spec.rel_or_hub_name
            if cand.is_dir() and any(cand.glob("*.safetensors")):
                return cand
        raise FileNotFoundError(
            f"Optional model dir missing for '{spec.key}' (set BITLOCK_OLMOE_QUANTS_DIR or BITLOCK_MODELS_DIR)"
        )

    if spec.hf_cache_dir_name:
        snaps_root = HF_HUB_CACHE / spec.hf_cache_dir_name / "snapshots"
        if snaps_root.is_dir():
            for snap in sorted(snaps_root.iterdir()):
                if snap.is_dir() and any(snap.glob("*.safetensors")):
                    return snap

    for root in _extra_model_roots():
        cand = root / spec.rel_or_hub_name
        if cand.is_dir() and any(cand.glob("*.safetensors")):
            return cand

    raise FileNotFoundError(
        f"No .safetensors shards found for external model '{spec.key}' in "
        f"{HF_HUB_CACHE / (spec.hf_cache_dir_name or '') / 'snapshots'} or BITLOCK_MODELS_DIR"
    )


def strip_env_for_bitlock() -> dict[str, str]:
    """Pure BitLock environment: strip LD_LIBRARY_PATH and all ROCm/preload/tuning env vars."""
    env = dict(os.environ)
    for var in (
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "ROCM_PATH",
        "ROCM_HOME",
        "ROCM_DIR",
        "HIP_VISIBLE_DEVICES",
        "HSA_OVERRIDE_GFX_VERSION",
        "HSA_ENABLE_SDMA",
        "TORCH_BLAS_PREFER_HIPBLASLT",
        "ROCBLAS_USE_HIPBLASLT",
        "PYTHONPATH",
    ):
        env.pop(var, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def build_hf_rocm_env(rocm_path: Path, source_dtype: str) -> dict[str, str]:
    """Isolated HF + PyTorch ROCm environment (never used on BitLock runs)."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["ROCM_PATH"] = str(rocm_path)
    env["LD_LIBRARY_PATH"] = str(rocm_path / "lib")
    if source_dtype == "fp32":
        # Must be present before `import torch` so gfx1201 routes FP32 GEMM to rocBLAS SB kernels.
        env["TORCH_BLAS_PREFER_HIPBLASLT"] = "0"
        env["ROCBLAS_USE_HIPBLASLT"] = "0"
    else:
        env.pop("TORCH_BLAS_PREFER_HIPBLASLT", None)
        env.pop("ROCBLAS_USE_HIPBLASLT", None)
    return env


def wrap_systemd_scope(cmd: list[str], mem_max: str) -> list[str]:
    if shutil.which("systemd-run") is None:
        return cmd
    return [
        "systemd-run",
        "--user",
        "--scope",
        "-p",
        f"MemoryMax={mem_max}",
        "-p",
        "MemorySwapMax=0",
        "--quiet",
        "--",
        *cmd,
    ]


def parse_last_json_object(stdout: str, label: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise RuntimeError(f"{label} produced empty stdout")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    idx = len(text) - 1
    while idx >= 0:
        if text[idx] == "{":
            try:
                obj, end = decoder.raw_decode(text[idx:])
                if end == len(text[idx:].rstrip()):
                    if isinstance(obj, dict):
                        return obj
            except json.JSONDecodeError:
                pass
        idx -= 1
    raise RuntimeError(f"Could not parse JSON from {label}:\n{text[-1000:]}")


def run_bitlock_quantize(src_dir: Path, dst_dir: Path, spec: ModelSpec, vk_env: dict[str, str]) -> float:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    cmd = [
        str(BITLOCK_BIN),
        "quantize-model",
        "--input",
        str(src_dir),
        "--output",
        str(dst_dir),
        "--format",
        "safetensors",
        "--accuracy-mode",
        "compact",
        "--mem-max",
        spec.mem_max,
        *spec.extra_quant_flags,
    ]
    scoped = wrap_systemd_scope(cmd, spec.mem_max)
    t0 = time.perf_counter()
    proc = subprocess.run(scoped, cwd=str(REPO_ROOT), env=vk_env, capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"bitlock quantize-model failed for {spec.key} (rc={proc.returncode}):\n"
            f"{proc.stderr or proc.stdout}"
        )
    return elapsed


def run_bitlock_verify(src_dir: Path, dst_dir: Path, spec: ModelSpec, vk_env: dict[str, str]) -> dict[str, Any]:
    cmd = [
        str(BITLOCK_BIN),
        "verify",
        "--input",
        str(dst_dir),
        "--original",
        str(src_dir),
        "--mem-max",
        spec.mem_max,
    ]
    scoped = wrap_systemd_scope(cmd, spec.mem_max)
    proc = subprocess.run(scoped, cwd=str(REPO_ROOT), env=vk_env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"bitlock verify failed for {spec.key} (rc={proc.returncode}):\n"
            f"{proc.stderr or proc.stdout}"
        )
    return parse_last_json_object(proc.stdout, f"bitlock verify ({spec.key})")


def prompt_for_spec(spec: ModelSpec) -> str:
    """Wrap TinyLlama-Chat models in their native chat template to prevent EOS-at-token-1."""
    return TINYLLAMA_CHAT_PROMPT if spec.use_chat_template else SHARED_BENCHMARK_QUESTION


def run_bitlock_model_bench(
    model_dir: Path,
    spec: ModelSpec,
    vk_env: dict[str, str],
    *,
    prompt_text: str,
    bench_tokens: int,
    bench_iters: int,
    max_seq_len: int,
    label: str,
) -> dict[str, Any]:
    cmd = [
        str(BITLOCK_BIN),
        "model-bench",
        "--model",
        str(model_dir),
        "--backend",
        "vulkan",
        "--graph",
        "--gen-tokens",
        str(bench_tokens),
        "--iters",
        str(bench_iters),
        "--max-seq-len",
        str(max_seq_len),
        "--prompt",
        prompt_text,
    ]
    scoped = wrap_systemd_scope(cmd, spec.mem_max)
    proc = subprocess.run(scoped, cwd=str(REPO_ROOT), env=vk_env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"bitlock model-bench ({label}) failed for {spec.key} (rc={proc.returncode}):\n"
            f"{proc.stderr or proc.stdout}"
        )
    return parse_last_json_object(proc.stdout, f"bitlock model-bench {label} ({spec.key})")


def run_equiv_check_subprocess(
    src_dir: Path,
    dst_dir: Path,
    spec: ModelSpec,
    vk_env: dict[str, str],
    *,
    python_exe: Path,
    verify_tokens: int,
    max_seq_len: int,
) -> dict[str, Any]:
    cmd = [
        str(python_exe),
        str(Path(__file__).resolve()),
        "--_internal-equiv-check",
        "--src",
        str(src_dir),
        "--dst",
        str(dst_dir),
        "--verify-tokens",
        str(verify_tokens),
        "--bench-tokens",
        str(spec.equiv_bench_tokens),
        "--min-iters",
        str(spec.equiv_min_iters),
        "--reps",
        str(spec.equiv_reps),
        "--max-seq-len",
        str(max_seq_len),
    ]
    scoped = wrap_systemd_scope(cmd, spec.mem_max)
    proc = subprocess.run(scoped, cwd=str(REPO_ROOT), env=vk_env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"equiv-check failed for {spec.key} (rc={proc.returncode}):\n"
            f"{proc.stderr[-2000:]}\n{proc.stdout[-2000:]}"
        )
    return parse_last_json_object(proc.stdout, f"equiv-check ({spec.key})")


def run_hf_rocm_subprocess(
    src_dir: Path,
    spec: ModelSpec,
    *,
    rocm_python: Path,
    rocm_path: Path,
    bench_tokens: int,
    bench_iters: int,
) -> dict[str, Any]:
    if spec.hf_mode == "unsupported":
        return {
            "hf_eager_tok_s": None,
            "hf_graph_tok_s": None,
            "hf_graph_error": None,
            "hf_timing_mode": f"skipped_no_native_rocm_kernel_on_gfx1201_{spec.source_dtype}",
            "hf_torch_version": None,
            "hf_hip_version": None,
            "hf_tokens": [],
            "prompt_len": None,
        }
    hf_env = build_hf_rocm_env(rocm_path, spec.source_dtype)
    cmd = [
        str(rocm_python),
        str(Path(__file__).resolve()),
        "--_internal-hf-bench",
        "--src",
        str(src_dir),
        "--model-key",
        spec.key,
        "--hf-mode",
        spec.hf_mode,
        "--source-dtype",
        spec.source_dtype,
        "--bench-tokens",
        str(bench_tokens),
        "--bench-iters",
        str(bench_iters),
        *(["--use-chat-template"] if spec.use_chat_template else []),
    ]
    scoped = wrap_systemd_scope(cmd, spec.mem_max)
    proc = subprocess.run(scoped, cwd=str(REPO_ROOT), env=hf_env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"HF ROCm bench failed for {spec.key} (rc={proc.returncode}):\n"
            f"{proc.stderr[-2000:]}\n{proc.stdout[-2000:]}"
        )
    return parse_last_json_object(proc.stdout, f"hf-rocm ({spec.key})")


def _internal_equiv_check_main(args: argparse.Namespace) -> None:
    """Runs inside a clean LD_LIBRARY_PATH-stripped subprocess (zero ROCm libs)."""
    scripts_dir = str(REPO_ROOT / "scripts")
    integrations_dir = str(REPO_ROOT / "integrations")
    for entry in (scripts_dir, integrations_dir):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    from common.engine_runner_cli import ENGINE_DEFAULT_PROMPTS  # type: ignore[import-not-found]
    from bitlock.engine_runner import (  # type: ignore[import-not-found]
        assert_zero_rocm_loaded,
        compare_native_vs_bitlock_engine,
    )

    res = compare_native_vs_bitlock_engine(
        Path(args.src),
        Path(args.dst),
        ENGINE_DEFAULT_PROMPTS,
        backend="vulkan",
        max_new_tokens=int(args.verify_tokens),
        bench_tokens=int(args.bench_tokens),
        warmup_ms=150,
        min_iters=int(args.min_iters),
        max_seq_len=int(args.max_seq_len),
        reps=int(args.reps),
        reference_tokens=None,
    )
    assert_zero_rocm_loaded(strict_no_torch=True)
    # `count_token_divergences` enforces strict token-ID equality across all `compared_tokens`
    # with zero tie-break tolerance; thus `ties == 0` is structurally enforced when flips == 0.
    out = {
        "free_running_divergences": int(res["free_running_divergences"]),
        "graph_free_running_divergences": int(res["graph_free_running_divergences"]),
        "total_tokens": int(res["total_tokens"]),
        "ties": 0,
        "ties_policy": "strict_exact_token_equality_zero_tie_tolerance",
        "max_first_logit_abs_diff": float(res["max_first_logit_abs_diff"]),
        "native_eager_tok_s": round_rate(res.get("native_decode_tok_s")),
        "bitlock_eager_tok_s": round_rate(res.get("decode_tok_s")),
        "native_graph_tok_s": round_rate(res.get("native_graphed_decode_tok_s")),
        "bitlock_graph_tok_s": round_rate(res.get("graphed_decode_tok_s")),
        "rocm_libraries_loaded": list(res.get("rocm_libraries_loaded") or []),
        "telemetry": dict(res.get("telemetry") or {}),
    }
    print(json.dumps(out), flush=True)


def _internal_hf_bench_main(args: argparse.Namespace) -> None:
    """Runs inside an isolated ROCm-venv Python subprocess."""
    if args.source_dtype == "fp32":
        if os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT") != "0" or os.environ.get("ROCBLAS_USE_HIPBLASLT") != "0":
            raise RuntimeError(
                "FP32 HF ROCm bench requires TORCH_BLAS_PREFER_HIPBLASLT=0 ROCBLAS_USE_HIPBLASLT=0 before import torch"
            )

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    from common.hf_reference import (  # type: ignore[import-not-found]
        _eager_decode_samples,
        _graphed_decode_samples,
    )

    src_dir = Path(args.src)
    device = "cuda"
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False in HF ROCm subprocess")

    tok = AutoTokenizer.from_pretrained(str(src_dir), local_files_only=True)
    prompt_text = TINYLLAMA_CHAT_PROMPT if args.use_chat_template else SHARED_BENCHMARK_QUESTION
    prompt_ids = [int(x) for x in tok(prompt_text)["input_ids"]]
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    if args.hf_mode == "prequant_rocm":
        from common.rocm_native_bench import build_native_rocm_bench_model  # type: ignore[import-not-found]

        model, timing_mode = build_native_rocm_bench_model(src_dir, args.model_key, device=device)
        if model is None:
            print(
                json.dumps(
                    {
                        "hf_eager_tok_s": None,
                        "hf_graph_tok_s": None,
                        "hf_graph_error": None,
                        "hf_timing_mode": timing_mode,
                        "hf_torch_version": torch.__version__,
                        "hf_hip_version": getattr(torch.version, "hip", None),
                        "hf_tokens": [],
                        "prompt_len": len(prompt_ids),
                    }
                ),
                flush=True,
            )
            return
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(src_dir), dtype="auto", device_map=device, local_files_only=True
        )
        model.eval()
        timing_mode = (
            "pytorch_rocm_rocblas_fp32" if args.source_dtype == "fp32" else "pytorch_rocm_hipblaslt"
        )

    bench_tokens = int(args.bench_tokens)
    bench_iters = int(args.bench_iters)
    eager_samples = _eager_decode_samples(model, inp, bench_tokens, bench_iters)
    graph_samples: list[float] = []
    graph_error: str | None = None
    try:
        graph_samples = _graphed_decode_samples(model, inp, bench_tokens, bench_iters)
    except Exception as exc:  # noqa: BLE001 - e.g. OLMoE pin_memory host sync
        graph_error = f"{type(exc).__name__}: {str(exc)[:240]}"

    hf_tokens: list[int] = []
    with torch.no_grad():
        pre = model(input_ids=inp, use_cache=True, logits_to_keep=1)
        past = pre.past_key_values
        next_tok = pre.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        hf_tokens.append(int(next_tok.item()))
        for _ in range(max(0, bench_tokens - 1)):
            step = model(input_ids=next_tok, past_key_values=past, use_cache=True, logits_to_keep=1)
            past = step.past_key_values
            next_tok = step.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            hf_tokens.append(int(next_tok.item()))

    del model
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "hf_eager_tok_s": round_rate(median_float(eager_samples)),
        "hf_graph_tok_s": round_rate(median_float(graph_samples)),
        "hf_graph_error": graph_error,
        "hf_timing_mode": timing_mode,
        "hf_torch_version": torch.__version__,
        "hf_hip_version": getattr(torch.version, "hip", None),
        "hf_tokens": hf_tokens,
        "prompt_len": len(prompt_ids),
    }
    print(json.dumps(out), flush=True)


def count_mismatches_exact(seq_a: list[int], seq_b: list[int]) -> tuple[int, int]:
    compared = min(len(seq_a), len(seq_b))
    flips = 0
    for idx in range(compared):
        if int(seq_a[idx]) != int(seq_b[idx]):
            flips += 1
    return flips, compared


def assign_recommendations(results: list[dict[str, Any]]) -> None:
    """Mark the winning verified `(source_dtype, format_id)` entries `recommended = True`."""
    for entry in results:
        entry["recommended"] = False

    by_dtype: dict[str, list[dict[str, Any]]] = {}
    for entry in results:
        by_dtype.setdefault(str(entry["source_dtype"]), []).append(entry)

    for dtype, entries in by_dtype.items():
        verified_entries = [
            e
            for e in entries
            if e.get("verified") is True
            and int(e.get("quant_bytes", 0)) < int(e.get("orig_bytes", 0))
            and int(e.get("flips", -1)) == 0
            and int(e.get("ties", -1)) == 0
            and e.get("tok_per_sec", {}).get("bitlock") is not None
            and e.get("tok_per_sec", {}).get("vk_native") is not None
            and float(e["tok_per_sec"]["bitlock"]) > 0.0
            and float(e["tok_per_sec"]["bitlock"]) > float(e["tok_per_sec"]["vk_native"])
        ]
        if not verified_entries:
            continue

        # Prefer verified entries that also strictly beat native HF eager (when available).
        beats_hf = [
            e
            for e in verified_entries
            if e["tok_per_sec"].get("hf_eager") is None
            or float(e["tok_per_sec"]["bitlock"]) > float(e["tok_per_sec"]["hf_eager"])
        ]
        candidate_entries = beats_hf if beats_hf else verified_entries

        # Aggregate verified candidates per format_id using median BitLock tok/s and shrink_pct.
        by_fmt: dict[int, list[dict[str, Any]]] = {}
        for e in candidate_entries:
            by_fmt.setdefault(int(e["format_id"]), []).append(e)

        best_fmt: int | None = None
        best_score: tuple[float, float] = (-1.0, -1.0)
        for fmt_id, fmt_entries in by_fmt.items():
            rates = [float(e["tok_per_sec"]["bitlock"]) for e in fmt_entries]
            shrinks = [float(e["shrink_pct"]) for e in fmt_entries]
            med_rate = median_float(rates) or 0.0
            med_shrink = median_float(shrinks) or 0.0
            score = (med_rate, med_shrink)
            if score > best_score:
                best_score = score
                best_fmt = fmt_id

        if best_fmt is not None:
            for e in verified_entries:
                if int(e["format_id"]) == best_fmt:
                    e["recommended"] = True


def check_telemetry_clean(telemetry: dict[str, Any], label: str) -> list[str]:
    errs: list[str] = []
    for k in ("scratch_unpack_launches", "hipblaslt_float_launches", "stream_sync_calls"):
        val = int(telemetry.get(k) or 0)
        if val != 0:
            errs.append(f"{label}: telemetry.{k}={val} != 0")
    return errs


def benchmark_one_model(
    spec: ModelSpec,
    *,
    rocm_python: Path,
    rocm_path: Path,
    bench_tokens: int,
    bench_iters: int,
    verify_tokens: int,
    max_seq_len: int,
    skip_hf: bool,
) -> dict[str, Any]:
    src_dir = resolve_model_source_dir(spec)
    mem_avail_gib = read_mem_available_kib() // (1024 * 1024)
    if spec.mem_max == "48G" and mem_avail_gib < 52:
        raise RuntimeError(
            f"Insufficient MemAvailable ({mem_avail_gib} GiB < 52 GiB) for 48G LARGE-QUANT-RAM model {spec.key}"
        )

    ephemeral_dir = Path(f"{EPHEMERAL_PREFIX}{spec.key}")
    quant_dir = ephemeral_dir / "q"
    vk_env = strip_env_for_bitlock()
    ts = utc_now_iso()
    notes: list[str] = []

    print(f"\n=== [{spec.key}] dtype={spec.source_dtype} fmt={spec.format_id} ({spec.codec_name}) ===", flush=True)
    print(f"    source={src_dir.name} mem_max={spec.mem_max} avail_gib={mem_avail_gib} gpu_busy={read_gpu_busy_percent()}%", flush=True)

    try:
        ephemeral_dir.mkdir(parents=True, exist_ok=True)
        q_sec = run_bitlock_quantize(src_dir, quant_dir, spec, vk_env)
        print(f"    quantized in {q_sec:.1f}s", flush=True)

        verify_res = run_bitlock_verify(src_dir, quant_dir, spec, vk_env)
        mismatches = verify_res.get("mismatches")
        lossless_ok = bool(verify_res.get("outcome_lossless_match")) and not mismatches
        if not lossless_ok:
            raise AssertionError(
                f"{spec.key}: bitlock verify failed (outcome_lossless_match={verify_res.get('outcome_lossless_match')}, "
                f"mismatches={mismatches})"
            )

        orig_bytes = exact_safetensors_bytes(src_dir)
        quant_bytes = exact_safetensors_bytes(quant_dir)
        shrink_pct = exact_shrink_pct(orig_bytes, quant_bytes)
        if quant_bytes >= orig_bytes:
            raise AssertionError(f"{spec.key}: strict shrink violated ({quant_bytes} >= {orig_bytes})")
        print(f"    verify PASS: {orig_bytes:,} -> {quant_bytes:,} B (-{shrink_pct:.2f}%)", flush=True)

        equiv = run_equiv_check_subprocess(
            src_dir,
            quant_dir,
            spec,
            vk_env,
            python_exe=rocm_python,
            verify_tokens=verify_tokens,
            max_seq_len=max_seq_len,
        )
        flips_eager = int(equiv["free_running_divergences"])
        flips_graph = int(equiv["graph_free_running_divergences"])
        flips_total = flips_eager + flips_graph
        ties = int(equiv["ties"])
        compared_tokens = int(equiv["total_tokens"])
        max_first_logit_diff = float(equiv["max_first_logit_abs_diff"])
        rocm_libs = list(equiv.get("rocm_libraries_loaded") or [])
        equiv_tel_errs = check_telemetry_clean(equiv.get("telemetry") or {}, f"{spec.key}/equiv")
        if rocm_libs:
            raise AssertionError(f"{spec.key}: ROCm libraries leaked into Vulkan run: {rocm_libs}")
        if equiv_tel_errs:
            raise AssertionError("; ".join(equiv_tel_errs))
        print(
            f"    equiv {verify_tokens}t x3: flips_eager={flips_eager} flips_graph={flips_graph} "
            f"compared={compared_tokens} max_first_logit_diff={max_first_logit_diff} "
            f"eager={equiv['bitlock_eager_tok_s']}/{equiv['native_eager_tok_s']} "
            f"graph={equiv['bitlock_graph_tok_s']}/{equiv['native_graph_tok_s']}",
            flush=True,
        )
        if max_first_logit_diff != 0.0 or flips_total > 0 or ties > 0:
            raise AssertionError(
                f"{spec.key}: FAIL-FAST exactness failure "
                f"(max_first_logit_diff={max_first_logit_diff}, flips_eager={flips_eager}, "
                f"flips_graph={flips_graph}, ties={ties})"
            )

        prompt_text = prompt_for_spec(spec)
        bl_bench = run_bitlock_model_bench(
            quant_dir,
            spec,
            vk_env,
            prompt_text=prompt_text,
            bench_tokens=bench_tokens,
            bench_iters=bench_iters,
            max_seq_len=max_seq_len,
            label="bitlock",
        )
        vk_bench = run_bitlock_model_bench(
            src_dir,
            spec,
            vk_env,
            prompt_text=prompt_text,
            bench_tokens=bench_tokens,
            bench_iters=bench_iters,
            max_seq_len=max_seq_len,
            label="vk_native",
        )
        tel_errs = check_telemetry_clean(bl_bench.get("telemetry") or {}, f"{spec.key}/model-bench")
        if tel_errs:
            raise AssertionError("; ".join(tel_errs))

        bl_tok_s = round_rate(bl_bench.get("tok_per_sec"))
        vk_tok_s = round_rate(vk_bench.get("tok_per_sec"))
        bl_gen_count = len(bl_bench.get("sample_generated_tokens") or [])
        print(
            f"    model-bench {bench_tokens}t: bitlock={bl_tok_s} tok/s ({bl_gen_count}t gen) vs "
            f"vk_native={vk_tok_s} tok/s (spec={bl_bench.get('use_speculative_burst')})",
            flush=True,
        )
        if bl_tok_s is None or bl_tok_s <= 0.0 or bl_gen_count < min(16, bench_tokens):
            raise AssertionError(
                f"{spec.key}: model-bench stopped early or returned 0 tok/s "
                f"(tok_s={bl_tok_s}, gen_tokens={bl_gen_count}, chat_template={spec.use_chat_template})"
            )

        if skip_hf:
            hf_res = {
                "hf_eager_tok_s": None,
                "hf_graph_tok_s": None,
                "hf_graph_error": None,
                "hf_timing_mode": "skipped_by_flag",
                "hf_torch_version": None,
                "hf_hip_version": None,
                "hf_tokens": [],
                "prompt_len": None,
            }
        else:
            hf_res = run_hf_rocm_subprocess(
                src_dir,
                spec,
                rocm_python=rocm_python,
                rocm_path=rocm_path,
                bench_tokens=bench_tokens,
                bench_iters=bench_iters,
            )
            print(
                f"    hf-rocm {bench_tokens}t: mode={hf_res['hf_timing_mode']} "
                f"eager={hf_res['hf_eager_tok_s']} graph={hf_res['hf_graph_tok_s']}",
                flush=True,
            )

        flips_vs_hf: int | None = None
        compared_hf: int | None = None
        bl_tokens = bl_bench.get("sample_generated_tokens") or []
        hf_tokens = hf_res.get("hf_tokens") or []
        if bl_tokens and hf_tokens:
            flips_vs_hf, compared_hf = count_mismatches_exact(bl_tokens, hf_tokens)
            notes.append(
                f"vs_hf_fp32_drift={flips_vs_hf}/{compared_hf} (compares sample_generated_tokens prefix; exactness is vs pure-integer VK Native)"
            )
        if hf_res.get("hf_graph_error"):
            notes.append(f"hf_graph_error={hf_res['hf_graph_error']}")
        if spec.hf_mode == "unsupported":
            notes.append("hf_rocm_unsupported_on_gfx1201")

        beats_vk_native = (
            bl_tok_s is not None
            and vk_tok_s is not None
            and float(bl_tok_s) > 0.0
            and float(bl_tok_s) > float(vk_tok_s)
        )
        hf_eager_val = hf_res.get("hf_eager_tok_s")
        hf_graph_val = hf_res.get("hf_graph_tok_s")
        beats_hf_eager = (
            (bl_tok_s is not None and float(bl_tok_s) > float(hf_eager_val))
            if hf_eager_val is not None
            else None
        )
        beats_hf_graph = (
            (bl_tok_s is not None and float(bl_tok_s) > float(hf_graph_val))
            if hf_graph_val is not None
            else None
        )
        beats_hf_ok = (beats_hf_graph is not False) and (beats_hf_eager is not False)
        if not beats_vk_native:
            notes.append(f"did_not_beat_vk_native ({bl_tok_s} <= {vk_tok_s})")
        if beats_hf_graph is False:
            notes.append(f"did_not_beat_hf_graph ({bl_tok_s} <= {hf_graph_val})")
        if beats_hf_eager is False:
            notes.append(f"did_not_beat_hf_eager ({bl_tok_s} <= {hf_eager_val})")

        verified = (
            lossless_ok
            and quant_bytes < orig_bytes
            and flips_total == 0
            and ties == 0
            and compared_tokens >= verify_tokens
            and len(rocm_libs) == 0
            and beats_vk_native
            and beats_hf_ok
        )

        return {
            "source_dtype": spec.source_dtype,
            "format_id": spec.format_id,
            "codec_name": spec.codec_name,
            "model": spec.key,
            "tok_per_sec": {
                "bitlock": bl_tok_s,
                "vk_native": vk_tok_s,
                "hf_eager": hf_res.get("hf_eager_tok_s"),
                "hf_graph": hf_res.get("hf_graph_tok_s"),
            },
            "orig_bytes": orig_bytes,
            "quant_bytes": quant_bytes,
            "shrink_pct": shrink_pct,
            "flips": flips_total,
            "ties": ties,
            "verify_tokens": verify_tokens,
            "bench_tokens": bench_tokens,
            "verified": verified,
            "recommended": False,
            "timestamp": ts,
            "rocm_path_used": _portable_rocm_label(rocm_path) if (not skip_hf and spec.hf_mode != "unsupported") else None,
            "notes": "; ".join(notes),
            "detail": {
                "outcome_lossless_match": lossless_ok,
                "quantize_elapsed_sec": round(q_sec, 2),
                "weight_vram_bytes": int(bl_bench.get("weight_vram_bytes") or 0),
                "supports_mode_a_speculative": bool(bl_bench.get("supports_mode_a_speculative")),
                "use_speculative_burst": bool(bl_bench.get("use_speculative_burst")),
                "flips_eager": flips_eager,
                "flips_graph": flips_graph,
                "compared_tokens": compared_tokens,
                "max_first_logit_abs_diff": equiv["max_first_logit_abs_diff"],
                "bitlock_eager_tok_s": equiv["bitlock_eager_tok_s"],
                "bitlock_graph_tok_s": equiv["bitlock_graph_tok_s"],
                "vk_native_eager_tok_s": equiv["native_eager_tok_s"],
                "vk_native_graph_tok_s": equiv["native_graph_tok_s"],
                "flips_vs_hf": flips_vs_hf,
                "compared_hf": compared_hf,
                "beats_vk_native": beats_vk_native,
                "beats_hf_eager": beats_hf_eager,
                "beats_hf_graph": beats_hf_graph,
                "ties_policy": equiv.get("ties_policy"),
                "hf_timing_mode": hf_res.get("hf_timing_mode"),
                "hf_torch_version": hf_res.get("hf_torch_version"),
                "hf_hip_version": hf_res.get("hf_hip_version"),
                "rocm_libraries_loaded": rocm_libs,
                "telemetry": bl_bench.get("telemetry") or {},
            },
        }
    finally:
        if ephemeral_dir.exists():
            shutil.rmtree(ephemeral_dir, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Canonical 9-model BitLock benchmark and exactness suite.")
    p.add_argument("--models", default="all", help="Comma-separated model keys or 'all'.")
    p.add_argument("--output", default=str(DEFAULT_OUTPUT_JSON), help="Output JSON path.")
    p.add_argument("--bench-tokens", type=int, default=256)
    p.add_argument("--bench-iters", type=int, default=3)
    p.add_argument("--verify-tokens", type=int, default=192)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--rocm-python", default=str(DEFAULT_ROCM_PYTHON))
    p.add_argument("--rocm-path", default=str(DEFAULT_ROCM_PATH))
    p.add_argument("--skip-hf", action="store_true", help="Skip HF + PyTorch ROCm subprocess baselines.")
    p.add_argument("--merge", action="store_true", help="Merge into existing --output JSON by model key.")
    p.add_argument("--keep-going", action="store_true", help="Continue remaining models after a failure instead of failing fast.")
    p.add_argument("--dry-run", action="store_true", help="Validate paths and ROCm SDK without running GPU jobs.")
    # Internal subprocess modes.
    p.add_argument("--_internal-equiv-check", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--_internal-hf-bench", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--src", help=argparse.SUPPRESS)
    p.add_argument("--dst", help=argparse.SUPPRESS)
    p.add_argument("--model-key", help=argparse.SUPPRESS)
    p.add_argument("--hf-mode", help=argparse.SUPPRESS)
    p.add_argument("--source-dtype", help=argparse.SUPPRESS)
    p.add_argument("--min-iters", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--reps", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--use-chat-template", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args._internal_equiv_check:
        _internal_equiv_check_main(args)
        return 0
    if args._internal_hf_bench:
        _internal_hf_bench_main(args)
        return 0

    if args.verify_tokens < 192:
        raise SystemExit(f"ERROR: --verify-tokens must be >= 192 (got {args.verify_tokens})")
    if args.bench_tokens < 1:
        raise SystemExit("ERROR: --bench-tokens must be >= 1")
    if not BITLOCK_BIN.is_file():
        raise SystemExit(f"ERROR: bitlock binary not found at {BITLOCK_BIN}")

    rocm_python = Path(args.rocm_python)
    rocm_path = Path(args.rocm_path)
    if not rocm_python.is_file():
        raise SystemExit(
            f"ERROR: Python venv (with pure-Rust `tokenizers` / ROCm PyTorch) not found at {rocm_python}"
        )
    if not args.skip_hf and not (rocm_path / "lib").is_dir():
        raise SystemExit(f"ERROR: ROCm lib dir not found at {rocm_path / 'lib'}")

    if args.models.strip().lower() == "all":
        selected = list(MODEL_CATALOG)
    else:
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        catalog_map = {m.key: m for m in MODEL_CATALOG}
        unknown = sorted(wanted - set(catalog_map))
        if unknown:
            raise SystemExit(f"ERROR: unknown model key(s): {unknown}; valid={list(catalog_map)}")
        selected = [m for m in MODEL_CATALOG if m.key in wanted]

    if args.dry_run:
        print(f"bitlock_bin={BITLOCK_BIN} ok={BITLOCK_BIN.is_file()}")
        print(f"rocm_python={rocm_python} ok={rocm_python.is_file()}")
        print(f"rocm_path={rocm_path} ok={(rocm_path / 'lib').is_dir()}")
        print(f"mem_avail_gib={read_mem_available_kib() // (1024 * 1024)}")
        print(f"gpu_busy_percent={read_gpu_busy_percent()}")
        for spec in selected:
            try:
                src = resolve_model_source_dir(spec)
            except FileNotFoundError as exc:
                if spec.is_optional:
                    print(f"  - {spec.key:24s} [SKIP optional] {exc}")
                    continue
                raise
            b = exact_safetensors_bytes(src)
            print(
                f"  - {spec.key:24s} dtype={spec.source_dtype:9s} fmt={spec.format_id:2d} "
                f"src={src} bytes={b:,} hf={spec.hf_mode} mem={spec.mem_max}"
            )
        return 0

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing_by_key: dict[str, dict[str, Any]] = {}
    if args.merge and out_path.is_file():
        old_doc = json.loads(out_path.read_text(encoding="utf-8"))
        for row in old_doc.get("results", []):
            existing_by_key[str(row["model"])] = row

    failed: list[str] = []
    for spec in selected:
        if spec.is_optional:
            try:
                resolve_model_source_dir(spec)
            except FileNotFoundError as exc:
                print(f"    [SKIP optional] {spec.key}: {exc}", flush=True)
                continue
        try:
            entry = benchmark_one_model(
                spec,
                rocm_python=rocm_python,
                rocm_path=rocm_path,
                bench_tokens=args.bench_tokens,
                bench_iters=args.bench_iters,
                verify_tokens=args.verify_tokens,
                max_seq_len=args.max_seq_len,
                skip_hf=args.skip_hf,
            )
            existing_by_key[spec.key] = entry
            if not entry["verified"]:
                failed.append(f"{spec.key}: verified=False")
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{spec.key}: {type(exc).__name__}: {exc}")
            print(f"    [FAIL] {spec.key}: {exc}", file=sys.stderr, flush=True)

        # Persist incrementally after each model so completed results are never lost.
        ordered_results = [existing_by_key[s.key] for s in MODEL_CATALOG if s.key in existing_by_key]
        assign_recommendations(ordered_results)
        doc = {
            "schema_version": 1,
            "timestamp": utc_now_iso(),
            "rocm_path_used": _portable_rocm_label(rocm_path) if not args.skip_hf else None,
            "bench_tokens": int(args.bench_tokens),
            "bench_iters": int(args.bench_iters),
            "verify_tokens_min": int(args.verify_tokens),
            "shared_question": SHARED_BENCHMARK_QUESTION,
            "results": ordered_results,
        }
        out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        if failed and not args.keep_going:
            break

    print(f"\nWrote {out_path} ({len(existing_by_key)} models).", flush=True)
    if failed:
        print("=== FAILURES ===", file=sys.stderr, flush=True)
        for err in failed:
            print(f"  - {err}", file=sys.stderr, flush=True)
        return 1
    print("ALL SELECTED MODELS PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
