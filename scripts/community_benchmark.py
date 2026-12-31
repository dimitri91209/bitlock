#!/usr/bin/env python3
"""
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors

scripts/community_benchmark.py — Zero-Dependency Community Benchmark Runner for BitLock.

What this module computes:
  Runs an end-to-end BitLock Vulkan 1.3+ benchmark on any Linux, Windows, macOS, or
  Android/Termux host using Python 3 standard library modules only (zero pip installs,
  zero PyTorch/NumPy/tokenizers/huggingface_hub). For each selected public ungated
  HuggingFace checkpoint, this runner:
    1. Resolves an existing local checkpoint or downloads only allowlisted top-level
       files over resumable HTTPS with cross-host redirect auth stripping.
    2. Quantizes the checkpoint into an isolated ephemeral directory.
    3. Verifies 100% bit-exact lossless weight round-trip and strict byte shrink.
    4. Benchmarks 256-token graphed Vulkan decode throughput (3-iteration median).
    5. Verifies 0-flip free-running greedy token parity against unmodified
       .safetensors executed on BitLock's pure-integer unquantized Vulkan path.
    6. Cleans up ephemeral artifacts immediately and emits a Rule-#1-compliant
       copy-paste-ready GitHub Issue Markdown report (plus optional pure-integer JSON).

Why the math is exact:
  All byte-shrink basis points, SI byte formatting, throughput scaling, elapsed-time
  rounding, and median calculations use Python arbitrary-precision integers and exact
  Decimal arithmetic (zero float accumulators, zero float JSON fields).

Used by:
  - Community contributors benchmarking BitLock on Vulkan 1.3+ GPUs.
  - scripts/tests/test_community_benchmark.py (unit test suite).

Calls:
  - Python 3 standard library only, plus the compiled `bitlock` CLI binary (and
    optional `vulkaninfo --summary` when present on PATH).
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
import http.client
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import ssl
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

sys.dont_write_bytecode = True


# =============================================================================
# Section 1: Constants & Model Catalog
# =============================================================================

SHARED_BENCHMARK_QUESTION = (
    "Explain step by step how a CPU executes a machine learning matrix "
    "multiplication from loading tensors into cache through writing the final "
    "output, including tiling, loop ordering, SIMD vectorization, and memory "
    "bandwidth bottlenecks."
)

TINYLLAMA_CHAT_PROMPT = (
    "<|system|>\nYou are a helpful assistant.</s>\n"
    "<|user|>\n"
    + SHARED_BENCHMARK_QUESTION
    + "</s>\n<|assistant|>\n"
)

DEFAULT_EXACTNESS_PROMPTS: tuple[str, ...] = (
    "Explain how evaporation drives the water cycle in one sentence:",
    "Compute 17 + 25 = ",
    "In Python, a function to compute factorial is:\ndef factorial(n):\n",
)

FALLBACK_EXACTNESS_PROMPT_IDS = "1,450,338,263,1243"

ALLOWED_META_FILENAMES: frozenset[str] = frozenset(
    {
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
        "quantize_config.json",
        "added_tokens.json",
    }
)

DOWNLOAD_USER_AGENT = "bitlock-community-benchmark/1"
DOWNLOAD_CHUNK_BYTES = 4 * 1024 * 1024
DOWNLOAD_DISK_HEADROOM_BYTES = 256 * 1024 * 1024
EPHEMERAL_DISK_HEADROOM_BYTES = 256 * 1024 * 1024
DEFAULT_HTTP_TIMEOUT_SECONDS = 30
DEFAULT_RETRY_DELAYS_SECONDS: tuple[int, ...] = (2, 4, 8, 16)
MAX_RETRY_AFTER_SECONDS = 30

DEFAULT_GEN_TOKENS = 256
DEFAULT_BENCH_ITERS = 3
DEFAULT_MAX_SEQ_LEN = 1024
DEFAULT_VERIFY_TOKENS_PER_PROMPT = 192
SCHEMA_VERSION = 1

STRIPPED_ROCM_ENV_VARS: tuple[str, ...] = (
    "ROCM_PATH",
    "ROCM_HOME",
    "ROCM_DIR",
    "HIP_VISIBLE_DEVICES",
    "HSA_OVERRIDE_GFX_VERSION",
    "HSA_ENABLE_SDMA",
    "TORCH_BLAS_PREFER_HIPBLASLT",
    "ROCBLAS_USE_HIPBLASLT",
    "LD_PRELOAD",
    "PYTHONPATH",
)

_MAX_MEMORY_SPEC_PATTERN = re.compile(
    r"^(?P<value>\d+)\s*(?P<suffix>B|K|KB|KiB|M|MB|MiB|G|GB|GiB)?$",
    re.IGNORECASE,
)

_FORBIDDEN_RULE_ONE_SUBSTRINGS: tuple[str, ...] = (
    "speedup_vs_native",
    "native_decode_tok_s",
    "vs. native vk",
    "vs native vk",
    "vs. vk_native",
    "vs vk_native",
    "vk_native speedup",
)

_FORBIDDEN_NATIVE_VK_REGEX = re.compile(
    r"\b(vk[\s_-]+native|native[\s_-]+vk|native[\s_-]+vulkan|"
    r"vulkan[\s_-]+native|native[\s_-]+passthrough)\b",
    re.IGNORECASE,
)

_FORBIDDEN_SPEEDUP_MULTIPLIER_REGEX = re.compile(
    r"\b\d+(?:\.\d+)?x\b",
    re.IGNORECASE,
)

_ACTIVE_CHILD_PROCESS: subprocess.Popen[str] | None = None
_REGISTERED_EPHEMERAL_ROOTS: list[Path] = []
_CLEANUP_HANDLERS_INSTALLED = False


@dataclass(frozen=True)
class ModelCatalogEntry:
    """Immutable metadata describing one public ungated BitLock benchmark checkpoint.

    Used by:
      - MODEL_CATALOG, local checkpoint resolution, HF downloader, and per-model runner.
    """

    model_key: str
    display_name: str
    repo_id: str
    source_dtype: str
    format_id: int
    expected_safetensors_bytes: int
    shard_count: int
    use_chat_template: bool


MODEL_CATALOG: dict[str, ModelCatalogEntry] = {
    "tinyllama_1_1b_bf16": ModelCatalogEntry(
        model_key="tinyllama_1_1b_bf16",
        display_name="TinyLlama-1.1B (BF16)",
        repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        source_dtype="bf16",
        format_id=10,
        expected_safetensors_bytes=2_200_119_864,
        shard_count=1,
        use_chat_template=True,
    ),
    "pythia_410m_fp16": ModelCatalogEntry(
        model_key="pythia_410m_fp16",
        display_name="Pythia-410M (FP16)",
        repo_id="EleutherAI/pythia-410m",
        source_dtype="fp16",
        format_id=11,
        expected_safetensors_bytes=911_373_632,
        shard_count=1,
        use_chat_template=False,
    ),
    "tinyllama_1_1b_fp32": ModelCatalogEntry(
        model_key="tinyllama_1_1b_fp32",
        display_name="TinyLlama-1.1B (FP32)",
        repo_id="TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
        source_dtype="fp32",
        format_id=12,
        expected_safetensors_bytes=4_400_216_536,
        shard_count=1,
        use_chat_template=False,
    ),
    "tinyllama_1_1b_fp8": ModelCatalogEntry(
        model_key="tinyllama_1_1b_fp8",
        display_name="TinyLlama-1.1B (FP8 E4M3)",
        repo_id="horheynm/TinyLlama-1.1B-Chat-v1.0-FP8",
        source_dtype="fp8",
        format_id=14,
        expected_safetensors_bytes=1_231_270_880,
        shard_count=1,
        use_chat_template=True,
    ),
    "tinyllama_1_1b_w8a8_i8": ModelCatalogEntry(
        model_key="tinyllama_1_1b_w8a8_i8",
        display_name="TinyLlama-1.1B (W8A8 INT8)",
        repo_id="nm-testing/tinyllama-oneshot-w8a8-channel-dynamic-token-v2",
        source_dtype="int8",
        format_id=7,
        expected_safetensors_bytes=1_232_041_608,
        shard_count=1,
        use_chat_template=True,
    ),
    "tinyllama_1_1b_gptq_int4": ModelCatalogEntry(
        model_key="tinyllama_1_1b_gptq_int4",
        display_name="TinyLlama-1.1B (GPTQ INT4)",
        repo_id="TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ",
        source_dtype="gptq_int4",
        format_id=13,
        expected_safetensors_bytes=768_148_704,
        shard_count=1,
        use_chat_template=True,
    ),
    "tinyllama_1_1b_nvfp4": ModelCatalogEntry(
        model_key="tinyllama_1_1b_nvfp4",
        display_name="TinyLlama-1.1B (NVFP4)",
        repo_id="nm-testing/TinyLlama-1.1B-Chat-v1.0-NVFP4",
        source_dtype="nvfp4",
        format_id=9,
        expected_safetensors_bytes=807_401_832,
        shard_count=1,
        use_chat_template=True,
    ),
    "qwen3_8b": ModelCatalogEntry(
        model_key="qwen3_8b",
        display_name="Qwen3-8B (BF16)",
        repo_id="Qwen/Qwen3-8B",
        source_dtype="bf16",
        format_id=10,
        expected_safetensors_bytes=16_381_516_776,
        shard_count=5,
        use_chat_template=False,
    ),
    "olmoe_1b_7b": ModelCatalogEntry(
        model_key="olmoe_1b_7b",
        display_name="OLMoE-1B-7B (BF16)",
        repo_id="allenai/OLMoE-1B-7B-0924-Instruct",
        source_dtype="bf16",
        format_id=10,
        expected_safetensors_bytes=13_838_721_960,
        shard_count=3,
        use_chat_template=False,
    ),
}

PRESET_MODELS: dict[str, tuple[str, ...]] = {
    "quick": (
        "tinyllama_1_1b_bf16",
        "pythia_410m_fp16",
    ),
    "standard": (
        "tinyllama_1_1b_bf16",
        "pythia_410m_fp16",
        "tinyllama_1_1b_fp32",
        "tinyllama_1_1b_fp8",
        "tinyllama_1_1b_w8a8_i8",
        "tinyllama_1_1b_gptq_int4",
        "tinyllama_1_1b_nvfp4",
    ),
    "full": (
        "tinyllama_1_1b_bf16",
        "pythia_410m_fp16",
        "tinyllama_1_1b_fp32",
        "tinyllama_1_1b_fp8",
        "tinyllama_1_1b_w8a8_i8",
        "tinyllama_1_1b_gptq_int4",
        "tinyllama_1_1b_nvfp4",
        "qwen3_8b",
        "olmoe_1b_7b",
    ),
}


# =============================================================================
# Section 2: Pure-Integer & Decimal Math / Formatting Helpers
# =============================================================================


def compute_shrink_basis_points(original_bytes: int, quantized_bytes: int) -> int:
    """Compute half-up integer basis points saved between original and quantized bytes.

    Why exact: Uses integer floor division with symmetric half-up offset
    (`original_bytes // 2`) so 27.50% savings is represented as exact integer `2750`
    without binary floating-point rounding drift.

    Used by:
      - benchmark_single_model, unit tests.
    Calls:
      - None (pure integer arithmetic).
    """
    if original_bytes <= 0:
        return 0
    saved_bytes = original_bytes - quantized_bytes
    if saved_bytes >= 0:
        return (saved_bytes * 10_000 + original_bytes // 2) // original_bytes
    return -((-saved_bytes * 10_000 + original_bytes // 2) // original_bytes)


def format_basis_points_saved(shrink_basis_points: int) -> str:
    """Format integer shrink basis points into an ASCII signed percentage string.

    Positive basis points represent size reduction (`2750` -> `"-27.50%"`), zero maps
    to `"0.00%"`, and negative basis points represent growth (`-125` -> `"+1.25%"`).

    Used by:
      - benchmark_single_model, render_github_issue_markdown, unit tests.
    Calls:
      - None (pure integer divmod).
    """
    if shrink_basis_points == 0:
        return "0.00%"
    magnitude = abs(shrink_basis_points)
    whole_percent, hundredths_percent = divmod(magnitude, 100)
    sign_prefix = "-" if shrink_basis_points > 0 else "+"
    return f"{sign_prefix}{whole_percent}.{hundredths_percent:02d}%"


def format_si_bytes(byte_count: int) -> str:
    """Format a non-negative byte count using exact pure-integer SI rounding.

    Why exact: Avoids floating-point division when rendering GB/MB/KB/B labels.

    Used by:
      - render_github_issue_markdown, dry-run printer, download progress, unit tests.
    Calls:
      - None (pure integer arithmetic).
    """
    if byte_count < 0:
        raise ValueError(f"byte_count must be non-negative, got {byte_count}")
    if byte_count >= 1_000_000_000:
        hundredths_gb = (byte_count + 5_000_000) // 10_000_000
        whole_gb, frac_gb = divmod(hundredths_gb, 100)
        return f"{whole_gb}.{frac_gb:02d} GB"
    if byte_count >= 1_000_000:
        return f"{(byte_count + 500_000) // 1_000_000} MB"
    if byte_count >= 1_000:
        return f"{(byte_count + 500) // 1_000} KB"
    return f"{byte_count} B"


def format_scaled_x100(value_x100: int) -> str:
    """Format a non-negative hundredths-scaled integer as a two-decimal string.

    Example: `19849` -> `"198.49"`.

    Used by:
      - benchmark_single_model, render_github_issue_markdown, unit tests.
    Calls:
      - None (pure integer divmod).
    """
    if value_x100 < 0:
        raise ValueError(f"value_x100 must be non-negative, got {value_x100}")
    whole_part, hundredths_part = divmod(value_x100, 100)
    return f"{whole_part}.{hundredths_part:02d}"


def format_elapsed_centiseconds(elapsed_ms: int) -> str:
    """Format a non-negative millisecond duration as centiseconds with `" s"` suffix.

    Example: `13860` -> `"13.86 s"`.

    Used by:
      - benchmark_single_model, render_github_issue_markdown, unit tests.
    Calls:
      - None (pure integer arithmetic).
    """
    if elapsed_ms < 0:
        raise ValueError(f"elapsed_ms must be non-negative, got {elapsed_ms}")
    centiseconds = (elapsed_ms + 5) // 10
    whole_seconds, frac_centiseconds = divmod(centiseconds, 100)
    return f"{whole_seconds}.{frac_centiseconds:02d} s"


def exact_median_decimal(values: Sequence[Decimal]) -> Decimal | None:
    """Compute the exact median of a sequence of Decimal values without float casts.

    Used by:
      - Throughput aggregation and unit tests.
    Calls:
      - None (exact Decimal arithmetic).
    """
    if not values:
        return None
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[midpoint]
    return (ordered[midpoint - 1] + ordered[midpoint]) / Decimal(2)


def sum_safetensors_bytes(model_dir: Path) -> int:
    """Return the exact integer byte sum of all top-level *.safetensors files.

    Used by:
      - is_model_dir_complete, resolve_existing_model_dir, benchmark_single_model.
    Calls:
      - Path.iterdir, Path.is_file, Path.stat.
    """
    if not model_dir.is_dir():
        return 0
    total_bytes = 0
    for entry in sorted(model_dir.iterdir(), key=lambda item: item.name):
        if entry.name.endswith(".safetensors") and entry.is_file():
            total_bytes += entry.stat().st_size
    return total_bytes


def parse_last_json_object(text: str) -> dict[str, Any]:
    """Extract and parse the last top-level JSON object from mixed stdout text.

    Why exact: Uses `json.JSONDecoder(parse_float=Decimal)` so every numeric field
    with a decimal point is parsed as an exact `Decimal` rather than a Python `float`.

    Used by:
      - _run_bitlock_json_command fallback when `--report-out` is absent, unit tests.
    Calls:
      - json.JSONDecoder.raw_decode.
    """
    decoder = json.JSONDecoder(parse_float=Decimal)
    last_object: dict[str, Any] | None = None
    scan_index = 0
    text_length = len(text)
    while scan_index < text_length:
        brace_index = text.find("{", scan_index)
        if brace_index == -1:
            break
        try:
            decoded_value, end_index = decoder.raw_decode(text, brace_index)
        except json.JSONDecodeError:
            scan_index = brace_index + 1
            continue
        if isinstance(decoded_value, dict):
            last_object = decoded_value
            scan_index = end_index
        else:
            scan_index = brace_index + 1
    if last_object is None:
        raise ValueError("No valid JSON object found in text output")
    return last_object


def assert_no_float_values(obj: object, path: str = "$") -> None:
    """Recursively assert that no Python `float` exists anywhere in an object tree.

    Used by:
      - build_json_report, assert_rule_one_report_clean, unit tests.
    Calls:
      - Recursive traversal over dict/list/tuple/set/frozenset.
    """
    if isinstance(obj, float):
        raise ValueError(f"Forbidden Python float value found at {path}: {obj!r}")
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if isinstance(key, float):
                raise ValueError(f"Forbidden Python float key found at {path}: {key!r}")
            assert_no_float_values(value, f"{path}.{key}")
        return
    if isinstance(obj, (list, tuple, set, frozenset)):
        for index, item in enumerate(obj):
            assert_no_float_values(item, f"{path}[{index}]")


def normalize_bitlock_version(raw_version: str) -> str:
    """Normalize `bitlock --version` output to a single `'bitlock <semver>'` string.

    Strips repeated leading `'bitlock '` prefixes so reports never emit
    `'bitlock bitlock 0.6.10'`.

    Used by:
      - probe_bitlock_version, build_json_report, render_github_issue_markdown.
    Calls:
      - None.
    """
    cleaned = raw_version.strip()
    if not cleaned:
        return "bitlock unknown"
    first_line = cleaned.splitlines()[0].strip()
    while first_line.lower().startswith("bitlock "):
        first_line = first_line[len("bitlock ") :].strip()
    if not first_line:
        return "bitlock unknown"
    return f"bitlock {first_line}"


def _decimal_to_scaled_x100(raw_value: Any, field_name: str) -> int:
    """Convert an exact Decimal or integer value to rounded hundredths integer.

    Used by:
      - run_model_bench_stage.
    Calls:
      - decimal.Decimal.
    """
    if isinstance(raw_value, bool) or raw_value is None:
        raise ValueError(f"Expected numeric value for {field_name}, got {raw_value!r}")
    if isinstance(raw_value, int):
        decimal_value = Decimal(raw_value)
    elif isinstance(raw_value, Decimal):
        decimal_value = raw_value
    elif isinstance(raw_value, str):
        try:
            decimal_value = Decimal(raw_value.strip())
        except InvalidOperation as exc:
            raise ValueError(
                f"Invalid decimal string for {field_name}: {raw_value!r}"
            ) from exc
    else:
        raise ValueError(
            f"Unsupported numeric type for {field_name}: {type(raw_value).__name__}"
        )
    if decimal_value < 0:
        raise ValueError(f"{field_name} must be non-negative, got {decimal_value}")
    scaled = (decimal_value * Decimal(100)).to_integral_value(rounding=ROUND_HALF_EVEN)
    return int(scaled)


# =============================================================================
# Section 3: OS-Agnostic Environment, Binary Discovery, Hardware Probing & Workspace
# =============================================================================


def is_termux_environment(env: Mapping[str, str] | None = None) -> bool:
    """Detect whether the current process is running inside Android Termux.

    Used by:
      - choose_ephemeral_workspace, unit tests.
    Calls:
      - None.
    """
    source_env = os.environ if env is None else env
    if source_env.get("TERMUX_VERSION"):
        return True
    prefix_path = source_env.get("PREFIX", "")
    return prefix_path.endswith("/com.termux/files/usr")


def build_clean_vulkan_environment(
    base_env: Mapping[str, str] | None = None,
    vulkan_device: str | None = None,
) -> dict[str, str]:
    """Build a ROCm-free, Termux-safe environment dictionary for Vulkan execution.

    Strips ROCm/HIP variables and removes only ROCm path segments from
    `LD_LIBRARY_PATH` so Android/Termux `$PREFIX/lib` entries stay intact.

    Used by:
      - main, subprocess runners, unit tests.
    Calls:
      - None.
    """
    cleaned_env = dict(os.environ if base_env is None else base_env)
    cleaned_env["PYTHONDONTWRITEBYTECODE"] = "1"

    for env_key in STRIPPED_ROCM_ENV_VARS:
        cleaned_env.pop(env_key, None)

    raw_ld_library_path = cleaned_env.get("LD_LIBRARY_PATH")
    if raw_ld_library_path is not None:
        kept_entries = [
            segment
            for segment in raw_ld_library_path.split(os.pathsep)
            if segment and "rocm" not in segment.lower()
        ]
        if kept_entries:
            cleaned_env["LD_LIBRARY_PATH"] = os.pathsep.join(kept_entries)
        else:
            cleaned_env.pop("LD_LIBRARY_PATH", None)

    if vulkan_device is not None and vulkan_device.strip():
        cleaned_env["BITLOCK_VULKAN_DEVICE"] = vulkan_device.strip()

    return cleaned_env


def validate_compute_units(raw_value: str) -> str:
    """Validate `--compute-units` matching `engine/src/common/hardware_specs.rs`.

    Accepts `'auto'`, `'0'` (normalized to `'auto'`), or an integer in `1..=4096`.

    Used by:
      - main, unit tests.
    Calls:
      - None.
    """
    trimmed = raw_value.strip()
    if trimmed.lower() == "auto" or trimmed == "0":
        return "auto"
    try:
        parsed_units = int(trimmed, 10)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --compute-units value {raw_value!r}: expected 'auto' or integer 1..=4096"
        ) from exc
    if parsed_units < 1 or parsed_units > 4096:
        raise ValueError(
            f"Invalid --compute-units value {parsed_units}: must be between 1 and 4096"
        )
    return str(parsed_units)


def validate_max_memory(raw_value: str) -> str:
    """Validate `--max-memory` matching `engine/src/common/memory_budget.rs`.

    Accepts `'auto'`, a positive bare integer byte count, or a positive integer with
    binary `1024^k` suffix (`B`, `K`/`KB`/`KiB`, `M`/`MB`/`MiB`, `G`/`GB`/`GiB`).

    Used by:
      - main, unit tests.
    Calls:
      - _MAX_MEMORY_SPEC_PATTERN.match.
    """
    trimmed = raw_value.strip()
    if trimmed.lower() == "auto":
        return "auto"
    match = _MAX_MEMORY_SPEC_PATTERN.match(trimmed)
    if match is None:
        raise ValueError(
            f"Invalid --max-memory value {raw_value!r}: expected 'auto', integer bytes, "
            "or integer with suffix B/K/KB/KiB/M/MB/MiB/G/GB/GiB"
        )
    numeric_value = int(match.group("value"), 10)
    if numeric_value <= 0:
        raise ValueError(
            f"Invalid --max-memory value {raw_value!r}: memory budget must be > 0"
        )
    suffix = match.group("suffix") or ""
    return f"{numeric_value}{suffix}"


def _default_repo_root() -> Path:
    """Return the repository root derived from `scripts/community_benchmark.py`.

    Used by:
      - discover_bitlock_binary, maybe_build_bitlock_binary, main.
    Calls:
      - pathlib.Path.resolve.
    """
    return Path(__file__).resolve().parent.parent


def discover_bitlock_binary(
    explicit_path: str | Path | None = None,
    repo_root: Path | None = None,
    is_windows: bool | None = None,
) -> tuple[Path | None, bool]:
    """Locate the compiled `bitlock` binary in release, debug, or PATH order.

    Returns `(binary_path, is_debug_build)`. Raises `FileNotFoundError` if an
    explicit `--bitlock-bin` path does not exist.

    Used by:
      - main, unit tests.
    Calls:
      - shutil.which.
    """
    target_windows = (os.name == "nt") if is_windows is None else is_windows
    exe_name = "bitlock.exe" if target_windows else "bitlock"

    if explicit_path is not None:
        resolved_explicit = Path(explicit_path).expanduser().resolve()
        if not resolved_explicit.is_file():
            raise FileNotFoundError(
                f"Explicit --bitlock-bin path does not exist: {resolved_explicit}"
            )
        is_debug = "debug" in resolved_explicit.parts
        return resolved_explicit, is_debug

    resolved_root = _default_repo_root() if repo_root is None else repo_root
    bundle_candidate = resolved_root / exe_name
    if bundle_candidate.is_file():
        return bundle_candidate, False

    release_candidate = resolved_root / "engine" / "target" / "release" / exe_name
    if release_candidate.is_file():
        return release_candidate, False

    debug_candidate = resolved_root / "engine" / "target" / "debug" / exe_name
    if debug_candidate.is_file():
        return debug_candidate, True

    for candidate_name in (exe_name, "bitlock"):
        found_on_path = shutil.which(candidate_name)
        if found_on_path:
            found_path = Path(found_on_path).resolve()
            return found_path, ("debug" in found_path.parts)

    return None, False


def maybe_build_bitlock_binary(
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Build the release `bitlock` binary offline using vendored Cargo sources.

    Used by:
      - main when `--build` is specified.
    Calls:
      - subprocess.run, discover_bitlock_binary.
    """
    resolved_root = _default_repo_root() if repo_root is None else repo_root
    cargo_bin = shutil.which("cargo")
    if not cargo_bin:
        raise FileNotFoundError(
            "cargo not found on PATH; install Rust toolchain or pass --bitlock-bin <path>"
        )
    manifest_path = resolved_root / "engine" / "Cargo.toml"
    build_command = [
        cargo_bin,
        "build",
        "--release",
        "--offline",
        "--manifest-path",
        str(manifest_path),
    ]
    completed = subprocess.run(
        build_command,
        cwd=str(resolved_root),
        env=dict(env) if env is not None else None,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"cargo release build failed with exit code {completed.returncode}"
        )
    built_binary, _ = discover_bitlock_binary(repo_root=resolved_root)
    if built_binary is None:
        raise FileNotFoundError(
            f"Build succeeded but bitlock binary was not found under {resolved_root / 'engine' / 'target' / 'release'}"
        )
    return built_binary


def probe_bitlock_version(
    bitlock_bin: Path,
    env: Mapping[str, str] | None = None,
) -> str:
    """Query `bitlock --version` and return a normalized version string.

    Used by:
      - main.
    Calls:
      - subprocess.run, normalize_bitlock_version.
    """
    completed = subprocess.run(
        [str(bitlock_bin), "--version"],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=dict(env) if env is not None else None,
        timeout=15,
        check=False,
    )
    if completed.returncode != 0:
        return "bitlock unknown"
    return normalize_bitlock_version(completed.stdout)


def probe_host_memory_bytes() -> tuple[int | None, int | None]:
    """Probe host physical RAM `(total_bytes, available_bytes)` using stdlib only.

    Supports Linux/Android (`/proc/meminfo`), macOS (`sysctl -n hw.memsize`), and
    Windows (`GlobalMemoryStatusEx`), failing soft to `(None, None)` elsewhere.

    Used by:
      - main, build_json_report.
    Calls:
      - /proc/meminfo, sysctl, ctypes.windll.kernel32.GlobalMemoryStatusEx.
    """
    if sys.platform.startswith("linux"):
        meminfo_path = Path("/proc/meminfo")
        if meminfo_path.is_file():
            try:
                total_kb: int | None = None
                available_kb: int | None = None
                free_kb: int | None = None
                for line in meminfo_path.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    if line.startswith("MemTotal:"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            total_kb = int(parts[1], 10)
                    elif line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            available_kb = int(parts[1], 10)
                    elif line.startswith("MemFree:"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            free_kb = int(parts[1], 10)
                total_bytes = total_kb * 1024 if total_kb is not None else None
                chosen_avail_kb = (
                    available_kb if available_kb is not None else free_kb
                )
                avail_bytes = (
                    chosen_avail_kb * 1024 if chosen_avail_kb is not None else None
                )
                return total_bytes, avail_bytes
            except OSError:
                return None, None
        return None, None

    if sys.platform == "darwin":
        try:
            completed = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=False,
            )
            if completed.returncode == 0:
                stripped = completed.stdout.strip()
                if stripped.isdigit():
                    return int(stripped, 10), None
        except (OSError, subprocess.SubprocessError):
            return None, None
        return None, None

    if os.name == "nt":
        try:

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys), int(status.ullAvailPhys)
        except (AttributeError, OSError):
            return None, None

    return None, None


def _empty_vulkan_driver_summary() -> dict[str, str | None]:
    """Return a fresh empty Vulkan driver/API summary mapping.

    Used by:
      - _parse_vulkaninfo_summary_text, probe_vulkan_driver_summary.
    Calls:
      - None.
    """
    return {
        "vulkan_api_version": None,
        "vulkan_driver_name": None,
        "vulkan_driver_info": None,
        "vulkan_driver_version": None,
        "vulkan_device_type": None,
    }


def _parse_vulkaninfo_summary_text(
    summary_text: str,
    selected_device_name: str | None = None,
) -> dict[str, str | None]:
    """Parse `vulkaninfo --summary` stdout into structured driver/API fields.

    Used by:
      - probe_vulkan_driver_summary, unit tests.
    Calls:
      - _empty_vulkan_driver_summary, re.match.
    """
    empty_result = _empty_vulkan_driver_summary()
    devices: list[dict[str, str | None]] = []
    current_device: dict[str, str | None] | None = None

    for raw_line in summary_text.splitlines():
        stripped = raw_line.strip()
        if re.match(r"^GPU\d+:$", stripped):
            if current_device is not None:
                devices.append(current_device)
            current_device = {
                "device_name": None,
                "vulkan_api_version": None,
                "vulkan_driver_name": None,
                "vulkan_driver_info": None,
                "vulkan_driver_version": None,
                "vulkan_device_type": None,
            }
            continue
        if current_device is None or "=" not in stripped:
            continue
        key_part, value_part = stripped.split("=", 1)
        key_name = key_part.strip()
        value_text = value_part.strip()
        if key_name == "deviceName":
            current_device["device_name"] = value_text
        elif key_name == "apiVersion":
            current_device["vulkan_api_version"] = value_text
        elif key_name == "driverName":
            current_device["vulkan_driver_name"] = value_text
        elif key_name == "driverInfo":
            current_device["vulkan_driver_info"] = value_text
        elif key_name == "driverVersion":
            current_device["vulkan_driver_version"] = value_text
        elif key_name == "deviceType":
            current_device["vulkan_device_type"] = value_text

    if current_device is not None:
        devices.append(current_device)
    if not devices:
        return empty_result

    chosen_device = devices[0]
    if selected_device_name:
        needle = selected_device_name.strip().lower()
        for candidate in devices:
            candidate_name = (candidate.get("device_name") or "").strip().lower()
            if candidate_name and (needle in candidate_name or candidate_name in needle):
                chosen_device = candidate
                break

    return {
        "vulkan_api_version": chosen_device.get("vulkan_api_version"),
        "vulkan_driver_name": chosen_device.get("vulkan_driver_name"),
        "vulkan_driver_info": chosen_device.get("vulkan_driver_info"),
        "vulkan_driver_version": chosen_device.get("vulkan_driver_version"),
        "vulkan_device_type": chosen_device.get("vulkan_device_type"),
    }


def probe_vulkan_driver_summary(
    selected_device_name: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, str | None]:
    """Optionally query `vulkaninfo --summary` for Vulkan API and driver strings.

    Fails soft to `None` fields if `vulkaninfo` is absent, times out, or fails.

    Used by:
      - main.
    Calls:
      - _empty_vulkan_driver_summary, shutil.which, subprocess.run,
        _parse_vulkaninfo_summary_text.
    """
    empty_result = _empty_vulkan_driver_summary()
    vulkaninfo_bin = shutil.which("vulkaninfo")
    if not vulkaninfo_bin:
        return empty_result
    try:
        completed = subprocess.run(
            [vulkaninfo_bin, "--summary"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            env=dict(env) if env is not None else None,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return empty_result
    if completed.returncode != 0:
        return empty_result
    return _parse_vulkaninfo_summary_text(
        completed.stdout, selected_device_name=selected_device_name
    )


def _run_bitlock_json_command(
    command_argv: Sequence[str],
    report_out: Path,
    env: Mapping[str, str],
    allow_nonzero_with_report: bool = False,
) -> tuple[int, dict[str, Any], str, str]:
    """Execute a `bitlock` subcommand and parse its JSON report with exact Decimal floats.

    Ensures `report_out.parent` exists before spawning (required because
    `bitlock generate --compare-native` writes `--report-out` without `create_dir_all`)
    and tracks `_ACTIVE_CHILD_PROCESS` for clean signal termination.

    Used by:
      - run_gpu_verify_stage, run_quantize_stage, run_verify_stage,
        run_model_bench_stage, run_exactness_compare_stage.
    Calls:
      - subprocess.Popen, json.loads(..., parse_float=Decimal), parse_last_json_object.
    """
    global _ACTIVE_CHILD_PROCESS
    report_out.parent.mkdir(parents=True, exist_ok=True)
    if report_out.exists():
        report_out.unlink()

    process = subprocess.Popen(
        list(command_argv),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        env=dict(env),
    )
    _ACTIVE_CHILD_PROCESS = process
    try:
        stdout_text, stderr_text = process.communicate()
        return_code = process.returncode
    finally:
        _ACTIVE_CHILD_PROCESS = None

    parsed_report: dict[str, Any] | None = None
    if report_out.is_file():
        raw_json = report_out.read_text(encoding="utf-8", errors="replace").strip()
        if raw_json:
            loaded = json.loads(raw_json, parse_float=Decimal)
            if isinstance(loaded, dict):
                parsed_report = loaded

    if parsed_report is None and stdout_text.strip():
        try:
            parsed_report = parse_last_json_object(stdout_text)
        except ValueError:
            parsed_report = None

    if parsed_report is None:
        if return_code != 0:
            raise RuntimeError(
                f"Command failed (exit {return_code}) with no parseable JSON report: "
                f"{' '.join(command_argv)}\nstderr: {stderr_text.strip()}"
            )
        raise RuntimeError(
            f"Command exited 0 but produced no parseable JSON report: "
            f"{' '.join(command_argv)}"
        )

    if return_code != 0 and not allow_nonzero_with_report:
        raise RuntimeError(
            f"Command failed (exit {return_code}): {' '.join(command_argv)}\n"
            f"stderr: {stderr_text.strip()}"
        )

    return return_code, parsed_report, stdout_text, stderr_text


def run_gpu_verify_stage(
    bitlock_bin: Path,
    ephemeral_root: Path,
    compute_units: str,
    max_memory: str,
    env: Mapping[str, str],
) -> dict[str, Any]:
    """Run `bitlock gpu-verify --backend vulkan` and return verified GPU metadata.

    Used by:
      - main.
    Calls:
      - _run_bitlock_json_command.
    """
    report_out = ephemeral_root / "gpu_verify_report.json"
    command_argv = [
        str(bitlock_bin),
        "gpu-verify",
        "--backend",
        "vulkan",
        "--compute-units",
        compute_units,
        "--max-memory",
        max_memory,
        "--report-out",
        str(report_out),
    ]
    _, report, _, _ = _run_bitlock_json_command(
        command_argv=command_argv,
        report_out=report_out,
        env=env,
        allow_nonzero_with_report=False,
    )
    return {
        "version": str(report.get("version", "")),
        "device_name": str(report.get("device_name", "unknown")),
        "estimated_compute_units": int(report.get("estimated_compute_units", 0)),
        "subgroup_size": int(report.get("subgroup_size", 0)),
        "coop_int8_shape": str(report.get("coop_int8_shape", "none")),
        "pure_integer_u32": bool(report.get("pure_integer_u32", False)),
        "nvfp4_passthrough_vs_u32_mismatches": int(
            report.get("nvfp4_passthrough_vs_u32_mismatches", 0)
        ),
        "gptq_passthrough_vs_u32_mismatches": int(
            report.get("gptq_passthrough_vs_u32_mismatches", 0)
        ),
        "int8_verify_nans": int(report.get("int8_verify_nans", 0)),
        "elapsed_ms": int(report.get("elapsed_ms", 0)),
        "passed": bool(report.get("passed", False)),
    }


def compute_required_temp_bytes(original_model_bytes: int) -> int:
    """Compute required ephemeral workspace bytes (`1.1x` model size + `256 MiB`).

    Used by:
      - main, choose_ephemeral_workspace, unit tests.
    Calls:
      - None (pure integer arithmetic).
    """
    return (original_model_bytes * 11) // 10 + EPHEMERAL_DISK_HEADROOM_BYTES


def choose_ephemeral_workspace(
    required_temp_bytes: int,
    explicit_work_dir: str | Path | None = None,
    platform_name: str | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Select and create an OS-agnostic ephemeral workspace directory with headroom check.

    When `--work-dir` is provided, ALWAYS creates a fresh child directory
    `<work_dir>/bitlock_ephemeral_community_<pid>` so cleanup never deletes the caller's
    parent directory.

    Used by:
      - main, unit tests.
    Calls:
      - is_termux_environment, shutil.disk_usage, tempfile.mkdtemp.
    """
    target_platform = sys.platform if platform_name is None else platform_name
    pid_suffix = f"bitlock_ephemeral_community_{os.getpid()}"

    if explicit_work_dir is not None:
        parent_dir = Path(explicit_work_dir).expanduser().resolve()
        parent_dir.mkdir(parents=True, exist_ok=True)
        free_bytes = shutil.disk_usage(parent_dir).free
        if free_bytes < required_temp_bytes:
            required_gb = format_si_bytes(required_temp_bytes)
            free_gb = format_si_bytes(free_bytes)
            raise RuntimeError(
                f"Insufficient free space in --work-dir {parent_dir}: "
                f"need {required_gb}, have {free_gb}."
            )
        child_dir = parent_dir / pid_suffix
        child_dir.mkdir(parents=True, exist_ok=True)
        return child_dir

    if target_platform.startswith("linux") and not is_termux_environment(env):
        shm_root = Path("/dev/shm")
        if shm_root.is_dir() and os.access(shm_root, os.W_OK | os.X_OK):
            shm_free_bytes = shutil.disk_usage(shm_root).free
            if shm_free_bytes >= required_temp_bytes:
                shm_child = shm_root / pid_suffix
                shm_child.mkdir(parents=True, exist_ok=True)
                return shm_child

    temp_root = Path(tempfile.gettempdir())
    temp_free_bytes = shutil.disk_usage(temp_root).free
    if temp_free_bytes >= required_temp_bytes:
        return Path(tempfile.mkdtemp(prefix="bitlock_ephemeral_community_"))

    raise RuntimeError(
        f"Insufficient temporary disk space in {temp_root}: "
        f"need {format_si_bytes(required_temp_bytes)}, "
        f"have {format_si_bytes(temp_free_bytes)}. "
        "Pass --work-dir <path> pointing to a volume with enough free space."
    )


def remove_directory_force(target_dir: Path) -> None:
    """Recursively delete a directory, clearing read-only bits on Windows when needed.

    Used by:
      - benchmark_single_model cleanup, register_cleanup_handlers, unit tests.
    Calls:
      - shutil.rmtree, os.chmod.
    """
    if not target_dir.exists():
        return

    def _clear_readonly_and_retry(func: Any, failed_path: str, _exc: Any) -> None:
        try:
            os.chmod(failed_path, stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            pass
        func(failed_path)

    if sys.version_info >= (3, 12):
        shutil.rmtree(target_dir, onexc=_clear_readonly_and_retry)
    else:

        def _onerror_adapter(func: Any, failed_path: str, exc_info: Any) -> None:
            _clear_readonly_and_retry(func, failed_path, exc_info)

        shutil.rmtree(target_dir, onerror=_onerror_adapter)


def _terminate_active_child_and_cleanup() -> None:
    """Terminate any active child subprocess and remove all registered ephemeral roots.

    Used by:
      - register_cleanup_handlers.
    Calls:
      - remove_directory_force.
    """
    global _ACTIVE_CHILD_PROCESS
    active_child = _ACTIVE_CHILD_PROCESS
    if active_child is not None and active_child.poll() is None:
        try:
            active_child.terminate()
            active_child.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            try:
                active_child.kill()
                active_child.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                pass
        _ACTIVE_CHILD_PROCESS = None

    for root_dir in list(_REGISTERED_EPHEMERAL_ROOTS):
        try:
            remove_directory_force(root_dir)
        except OSError:
            pass
    _REGISTERED_EPHEMERAL_ROOTS.clear()


def register_cleanup_handlers(ephemeral_root: Path) -> None:
    """Register atexit and OS signal handlers to clean up child processes and temp dirs.

    Used by:
      - main, unit tests.
    Calls:
      - atexit.register, signal.signal, _terminate_active_child_and_cleanup.
    """
    global _CLEANUP_HANDLERS_INSTALLED
    if ephemeral_root not in _REGISTERED_EPHEMERAL_ROOTS:
        _REGISTERED_EPHEMERAL_ROOTS.append(ephemeral_root)

    if _CLEANUP_HANDLERS_INSTALLED:
        return

    atexit.register(_terminate_active_child_and_cleanup)

    def _handle_termination_signal(signum: int, _frame: Any) -> None:
        _terminate_active_child_and_cleanup()
        raise SystemExit(128 + signum)

    for signal_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        signal_number = getattr(signal, signal_name, None)
        if signal_number is not None:
            try:
                signal.signal(signal_number, _handle_termination_signal)
            except (OSError, ValueError):
                pass

    _CLEANUP_HANDLERS_INSTALLED = True


# =============================================================================
# Section 4: Local Model Lookup & Zero-Dependency Resumable HF Downloader
# =============================================================================


class StripAuthOnCrossHostRedirect(urllib.request.HTTPRedirectHandler):
    """HTTPRedirectHandler that drops Authorization headers across different hosts.

    Why required: HuggingFace Hub redirects download requests to signed CDN hosts
    (`cas-bridge.xethub.hf.co`, `cdn-lfs.hf.co`). Forwarding `Authorization: Bearer`
    to those hosts leaks `HF_TOKEN` and causes CDN 400/403 rejections. `Range` and
    `User-Agent` headers are preserved for resumable transfers.

    Used by:
      - _build_hf_url_opener, fetch_hf_model_manifest, download_file_resumable, unit tests.
    """

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Build the redirected request while stripping auth on origin or scheme changes.

        Drops `Authorization` whenever either scheme (e.g. `https` -> `http` downgrade)
        or host (`netloc`) changes, while preserving `Range` and `User-Agent`.

        Used by:
          - urllib.request.OpenerDirector via _build_hf_url_opener.
        Calls:
          - super().redirect_request, urllib.parse.urljoin, urllib.parse.urlsplit.
        """
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None

        resolved_target_url = urllib.parse.urljoin(req.full_url, newurl)
        original_parts = urllib.parse.urlsplit(req.full_url)
        target_parts = urllib.parse.urlsplit(resolved_target_url)
        origin_changed = (
            original_parts.scheme.lower(),
            original_parts.netloc.lower(),
        ) != (
            target_parts.scheme.lower(),
            target_parts.netloc.lower(),
        )
        if origin_changed:
            for header_dict in (redirected.headers, redirected.unredirected_hdrs):
                for header_key in list(header_dict.keys()):
                    if header_key.lower() == "authorization":
                        del header_dict[header_key]

        for preserved_name in ("Range", "User-Agent"):
            original_value = req.get_header(preserved_name)
            if original_value is not None and redirected.get_header(preserved_name) is None:
                redirected.add_header(preserved_name, original_value)

        return redirected


def _build_hf_url_opener() -> urllib.request.OpenerDirector:
    """Create a urllib opener wired with `StripAuthOnCrossHostRedirect`.

    Used by:
      - fetch_hf_model_manifest, download_file_resumable.
    Calls:
      - urllib.request.build_opener, StripAuthOnCrossHostRedirect.
    """
    return urllib.request.build_opener(StripAuthOnCrossHostRedirect())


def _is_safe_top_level_filename(filename: str) -> bool:
    """Return True iff `filename` is a non-empty, single-segment, traversal-free name.

    Used by:
      - is_model_dir_complete, _is_allowlisted_top_level_filename.
    Calls:
      - None.
    """
    if not filename or filename in (".", ".."):
        return False
    return "/" not in filename and "\\" not in filename


def is_model_dir_complete(
    candidate_dir: Path,
    expected_safetensors_bytes: int | None = None,
    require_exact_bytes: bool = False,
) -> bool:
    """Check whether a local checkpoint directory has all required config/tokenizer/weights.

    Used by:
      - resolve_existing_model_dir, ensure_model_present, unit tests.
    Calls:
      - sum_safetensors_bytes, json.loads.
    """
    if not candidate_dir.is_dir():
        return False

    for required_name in ("config.json", "tokenizer.json"):
        required_path = candidate_dir / required_name
        if not required_path.is_file() or required_path.stat().st_size <= 0:
            return False

    safetensors_files = [
        entry
        for entry in candidate_dir.iterdir()
        if entry.name.endswith(".safetensors")
        and entry.is_file()
        and entry.stat().st_size > 0
    ]
    if not safetensors_files:
        return False

    index_path = candidate_dir / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index_data = json.loads(
                index_path.read_text(encoding="utf-8", errors="replace"),
                parse_float=Decimal,
            )
        except (OSError, json.JSONDecodeError):
            return False
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            return False
        for shard_name in sorted(set(weight_map.values())):
            if not isinstance(shard_name, str) or not _is_safe_top_level_filename(
                shard_name
            ):
                return False
            shard_path = candidate_dir / shard_name
            if not shard_path.is_file() or shard_path.stat().st_size <= 0:
                return False

    if require_exact_bytes and expected_safetensors_bytes is not None:
        if sum_safetensors_bytes(candidate_dir) != expected_safetensors_bytes:
            return False

    return True


def resolve_existing_model_dir(
    model_entry: ModelCatalogEntry,
    models_dir: Path,
    skip_download: bool = False,
    env: Mapping[str, str] | None = None,
) -> tuple[Path | None, str | None]:
    """Locate an existing complete local checkpoint across models_dir, BITLOCK_MODELS_DIR, and HF cache.

    Search order:
      1. `<models_dir>/<model_key>`
      2. `<models_dir>/<repo_name>`
      3. `<models_dir>/<org>--<repo_name>`
      4. Read-only roots from `BITLOCK_MODELS_DIR` split on `os.pathsep`
      5. Read-only `$HF_HUB_CACHE` (`~/.cache/huggingface/hub`) snapshot directory.

    Used by:
      - ensure_model_present, dry-run planner, unit tests.
    Calls:
      - is_model_dir_complete, sum_safetensors_bytes.
    """
    source_env = os.environ if env is None else env
    repo_org, repo_name = model_entry.repo_id.split("/", 1)
    org_double_dash_name = f"{repo_org}--{repo_name}"
    candidate_subnames = (model_entry.model_key, repo_name, org_double_dash_name)

    def _check_candidate(candidate_path: Path, source_kind: str) -> tuple[Path, str] | None:
        require_exact = (not skip_download) and (source_kind == "local_models_dir")
        if not is_model_dir_complete(
            candidate_path,
            expected_safetensors_bytes=model_entry.expected_safetensors_bytes,
            require_exact_bytes=require_exact,
        ):
            return None
        actual_bytes = sum_safetensors_bytes(candidate_path)
        if actual_bytes != model_entry.expected_safetensors_bytes:
            sys.stderr.write(
                f"[warn] {model_entry.model_key}: local safetensors bytes "
                f"({actual_bytes}) differ from canonical ({model_entry.expected_safetensors_bytes})\n"
            )
        return candidate_path, source_kind

    for subname in candidate_subnames:
        matched = _check_candidate(models_dir / subname, "local_models_dir")
        if matched is not None:
            return matched

    raw_bitlock_models_dir = source_env.get("BITLOCK_MODELS_DIR", "")
    for raw_root in raw_bitlock_models_dir.split(os.pathsep):
        trimmed_root = raw_root.strip()
        if not trimmed_root:
            continue
        root_path = Path(trimmed_root).expanduser()
        for subname in candidate_subnames:
            matched = _check_candidate(root_path / subname, "bitlock_models_dir")
            if matched is not None:
                return matched

    hf_cache_env = source_env.get("HF_HUB_CACHE", "").strip()
    hf_cache_root = (
        Path(hf_cache_env).expanduser()
        if hf_cache_env
        else Path.home() / ".cache" / "huggingface" / "hub"
    )
    repo_cache_dir = hf_cache_root / f"models--{org_double_dash_name}"
    snapshots_dir = repo_cache_dir / "snapshots"
    if snapshots_dir.is_dir():
        snapshot_candidates: list[Path] = []
        refs_main_path = repo_cache_dir / "refs" / "main"
        if refs_main_path.is_file():
            try:
                revision_hash = refs_main_path.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()
                if revision_hash:
                    snapshot_candidates.append(snapshots_dir / revision_hash)
            except OSError:
                pass
        other_snapshots = [
            entry for entry in snapshots_dir.iterdir() if entry.is_dir()
        ]
        other_snapshots.sort(key=lambda item: item.stat().st_mtime_ns, reverse=True)
        for snapshot_path in other_snapshots:
            if snapshot_path not in snapshot_candidates:
                snapshot_candidates.append(snapshot_path)
        for snapshot_dir in snapshot_candidates:
            matched = _check_candidate(snapshot_dir, "hf_hub_cache")
            if matched is not None:
                return matched

    return None, None


def _is_allowlisted_top_level_filename(rfilename: str) -> bool:
    """Return True iff `rfilename` is a safe top-level allowlisted checkpoint file.

    Used by:
      - select_downloadable_files.
    Calls:
      - _is_safe_top_level_filename.
    """
    if not _is_safe_top_level_filename(rfilename):
        return False
    return rfilename.endswith(".safetensors") or rfilename in ALLOWED_META_FILENAMES


def _extract_entry_size(entry: Mapping[str, Any]) -> int | None:
    """Extract an exact integer file size from a HuggingFace API sibling or tree entry.

    Used by:
      - fetch_hf_model_manifest, select_downloadable_files.
    Calls:
      - None.
    """
    lfs_info = entry.get("lfs")
    if isinstance(lfs_info, Mapping) and isinstance(lfs_info.get("size"), int):
        return int(lfs_info["size"])
    if isinstance(entry.get("size"), int):
        return int(entry["size"])
    return None


def _http_get_json(
    url: str,
    hf_token: str | None,
    opener: urllib.request.OpenerDirector,
) -> Any:
    """Perform an HTTPS GET returning parsed JSON with exact Decimal float parsing.

    Used by:
      - fetch_hf_model_manifest.
    Calls:
      - urllib.request.Request, opener.open, json.loads.
    """
    headers = {"User-Agent": DOWNLOAD_USER_AGENT}
    if hf_token and hf_token.strip():
        headers["Authorization"] = f"Bearer {hf_token.strip()}"
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with opener.open(request, timeout=DEFAULT_HTTP_TIMEOUT_SECONDS) as response:
            payload = response.read().decode("utf-8", errors="replace")
            return json.loads(payload, parse_float=Decimal)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"HTTP {exc.code} fetching HuggingFace API endpoint {url}"
        ) from None
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Network error fetching HuggingFace API endpoint {url}: {exc.reason}"
        ) from None


def fetch_hf_model_manifest(
    repo_id: str,
    hf_token: str | None = None,
    api_base_url: str = "https://huggingface.co",
    opener: urllib.request.OpenerDirector | None = None,
) -> list[dict[str, Any]]:
    """Fetch top-level file manifest for a HuggingFace repo using stdlib urllib.

    Queries `/api/models/<repo_id>?blobs=true` first and falls back to
    `/api/models/<repo_id>/tree/main` if any allowlisted file lacks an integer size.

    Used by:
      - ensure_model_present, unit tests.
    Calls:
      - _build_hf_url_opener, _http_get_json, _extract_entry_size.
    """
    active_opener = _build_hf_url_opener() if opener is None else opener
    trimmed_base = api_base_url.rstrip("/")
    blobs_url = f"{trimmed_base}/api/models/{repo_id}?blobs=true"
    model_payload = _http_get_json(blobs_url, hf_token=hf_token, opener=active_opener)

    siblings = model_payload.get("siblings") if isinstance(model_payload, Mapping) else None
    manifest_by_name: dict[str, int | None] = {}
    if isinstance(siblings, list):
        for item in siblings:
            if not isinstance(item, Mapping):
                continue
            rfilename = item.get("rfilename")
            if isinstance(rfilename, str):
                manifest_by_name[rfilename] = _extract_entry_size(item)

    needs_tree_fallback = (not manifest_by_name) or any(
        _is_allowlisted_top_level_filename(name) and size is None
        for name, size in manifest_by_name.items()
    )
    if needs_tree_fallback:
        tree_url = f"{trimmed_base}/api/models/{repo_id}/tree/main"
        tree_payload = _http_get_json(tree_url, hf_token=hf_token, opener=active_opener)
        if isinstance(tree_payload, list):
            for item in tree_payload:
                if not isinstance(item, Mapping):
                    continue
                if item.get("type") not in (None, "file"):
                    continue
                path_name = item.get("path") or item.get("rfilename")
                if isinstance(path_name, str):
                    tree_size = _extract_entry_size(item)
                    if path_name not in manifest_by_name or manifest_by_name[path_name] is None:
                        manifest_by_name[path_name] = tree_size

    return [
        {"rfilename": name, "size": size}
        for name, size in sorted(manifest_by_name.items())
    ]


def select_downloadable_files(
    manifest_entries: Sequence[Mapping[str, Any]],
    expected_safetensors_bytes: int | None = None,
) -> list[dict[str, Any]]:
    """Filter a HuggingFace file manifest using a strict top-level allowlist.

    Rejects empty names, `.`, `..`, nested paths containing `/` or `\\`, and any
    non-safetensors weight/artifact files. Validates required config, tokenizer,
    safetensors, and sharded index files before returning.

    Used by:
      - ensure_model_present, unit tests.
    Calls:
      - _is_allowlisted_top_level_filename.
    """
    selected: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for entry in manifest_entries:
        rfilename = entry.get("rfilename")
        if not isinstance(rfilename, str) or not _is_allowlisted_top_level_filename(rfilename):
            continue
        if rfilename in seen_names:
            continue
        seen_names.add(rfilename)
        raw_size = entry.get("size")
        parsed_size = int(raw_size) if isinstance(raw_size, int) and not isinstance(raw_size, bool) else None
        selected.append({"rfilename": rfilename, "size": parsed_size})

    selected.sort(key=lambda item: item["rfilename"])
    selected_names = {item["rfilename"] for item in selected}

    for required_file in ("config.json", "tokenizer.json"):
        if required_file not in selected_names:
            raise ValueError(
                f"Remote manifest is missing required top-level file {required_file!r}"
            )

    safetensors_entries = [
        item for item in selected if item["rfilename"].endswith(".safetensors")
    ]
    if not safetensors_entries:
        raise ValueError("Remote manifest contains no top-level *.safetensors files")
    if len(safetensors_entries) > 1 and "model.safetensors.index.json" not in selected_names:
        raise ValueError(
            "Sharded remote manifest is missing required 'model.safetensors.index.json'"
        )

    if expected_safetensors_bytes is not None and all(
        item["size"] is not None for item in safetensors_entries
    ):
        manifest_bytes = sum(int(item["size"]) for item in safetensors_entries)
        if manifest_bytes != expected_safetensors_bytes:
            sys.stderr.write(
                f"[warn] Remote manifest *.safetensors size ({manifest_bytes} B) "
                f"differs from expected ({expected_safetensors_bytes} B)\n"
            )

    return selected


def _parse_content_range_header(header_value: str | None) -> tuple[int, int | None] | None:
    """Parse HTTP `Content-Range: bytes <start>-<end>/<total|*>` header.

    Used by:
      - download_file_resumable.
    Calls:
      - re.match.
    """
    if not header_value:
        return None
    match = re.match(
        r"^bytes\s+(?P<start>\d+)-(?P<end>\d+)/(?P<total>\d+|\*)$",
        header_value.strip(),
        re.IGNORECASE,
    )
    if match is None:
        return None
    start_offset = int(match.group("start"), 10)
    total_text = match.group("total")
    total_size = int(total_text, 10) if total_text.isdigit() else None
    return start_offset, total_size


def _parse_retry_after_seconds(headers: Any, default_delay: int) -> int:
    """Parse integer `Retry-After` header capped at `MAX_RETRY_AFTER_SECONDS`.

    Used by:
      - download_file_resumable.
    Calls:
      - None.
    """
    if headers is None:
        return default_delay
    raw_value = headers.get("Retry-After")
    if raw_value and str(raw_value).strip().isdigit():
        return min(int(str(raw_value).strip(), 10), MAX_RETRY_AFTER_SECONDS)
    return default_delay


def download_file_resumable(
    url: str,
    dest_path: Path,
    expected_size: int | None = None,
    hf_token: str | None = None,
    opener: urllib.request.OpenerDirector | None = None,
    chunk_bytes: int = DOWNLOAD_CHUNK_BYTES,
    retry_delays_seconds: Sequence[int] = DEFAULT_RETRY_DELAYS_SECONDS,
) -> int:
    """Download one file over HTTPS into `<dest_path>.part` with resume and atomic replace.

    Verifies HTTP `206` `Content-Range` start offset and total byte count before
    appending, restarts cleanly on `200` or `416`, retries transient errors with
    integer backoff, and refuses to rename truncated `.part` files.

    Used by:
      - ensure_model_present, unit tests.
    Calls:
      - _build_hf_url_opener, _parse_content_range_header, os.replace.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file() and expected_size is not None:
        if dest_path.stat().st_size == expected_size:
            return expected_size

    part_path = dest_path.parent / f"{dest_path.name}.part"
    active_opener = _build_hf_url_opener() if opener is None else opener
    max_attempts = max(1, len(retry_delays_seconds))
    last_error: Exception | None = None

    for attempt_index in range(max_attempts):
        offset = 0
        if part_path.is_file():
            offset = part_path.stat().st_size
            if expected_size is not None and offset == expected_size:
                os.replace(part_path, dest_path)
                return expected_size
            if expected_size is not None and offset > expected_size:
                part_path.unlink()
                offset = 0

        request_headers = {"User-Agent": DOWNLOAD_USER_AGENT}
        if hf_token and hf_token.strip():
            request_headers["Authorization"] = f"Bearer {hf_token.strip()}"
        if offset > 0:
            request_headers["Range"] = f"bytes={offset}-"

        request = urllib.request.Request(url, headers=request_headers, method="GET")
        try:
            with active_opener.open(request, timeout=DEFAULT_HTTP_TIMEOUT_SECONDS) as response:
                status_code = getattr(response, "status", response.getcode())
                response_headers = response.headers

                file_mode = "wb"
                target_total_size = expected_size

                if status_code == 206 and offset > 0:
                    parsed_range = _parse_content_range_header(
                        response_headers.get("Content-Range")
                    )
                    range_mismatch = (
                        parsed_range is None
                        or parsed_range[0] != offset
                        or (
                            expected_size is not None
                            and parsed_range[1] is not None
                            and parsed_range[1] != expected_size
                        )
                    )
                    if range_mismatch:
                        if part_path.is_file():
                            part_path.unlink()
                        offset = 0
                        last_error = RuntimeError(
                            f"Invalid Content-Range header for {dest_path.name}; restarting from byte 0"
                        )
                        continue
                    file_mode = "ab"
                    if target_total_size is None and parsed_range is not None:
                        target_total_size = parsed_range[1]
                else:
                    offset = 0
                    file_mode = "wb"
                    raw_content_length = response_headers.get("Content-Length")
                    if (
                        target_total_size is None
                        and raw_content_length
                        and str(raw_content_length).strip().isdigit()
                    ):
                        target_total_size = int(str(raw_content_length).strip(), 10)

                bytes_written = offset
                last_progress_ns = time.monotonic_ns()
                with part_path.open(file_mode) as out_handle:
                    while True:
                        chunk = response.read(chunk_bytes)
                        if not chunk:
                            break
                        out_handle.write(chunk)
                        bytes_written += len(chunk)
                        now_ns = time.monotonic_ns()
                        if now_ns - last_progress_ns >= 2_000_000_000:
                            last_progress_ns = now_ns
                            _print_download_progress(
                                dest_path.name, bytes_written, target_total_size
                            )

                final_size = part_path.stat().st_size
                if target_total_size is not None and final_size != target_total_size:
                    last_error = RuntimeError(
                        f"Incomplete download for {dest_path.name}: "
                        f"got {final_size} bytes, expected {target_total_size} bytes"
                    )
                    if (
                        final_size < target_total_size
                        and attempt_index + 1 < max_attempts
                    ):
                        time.sleep(retry_delays_seconds[attempt_index])
                        continue
                    raise last_error

                _print_download_progress(dest_path.name, final_size, target_total_size)
                os.replace(part_path, dest_path)
                return final_size

        except urllib.error.HTTPError as exc:
            if exc.code == 416 and part_path.is_file():
                part_path.unlink()
                last_error = RuntimeError(
                    f"HTTP 416 for {dest_path.name}; cleared .part file to restart"
                )
                continue
            if exc.code in (429,) or 500 <= exc.code <= 599:
                last_error = RuntimeError(
                    f"Transient HTTP {exc.code} downloading {dest_path.name}"
                )
                if attempt_index + 1 < max_attempts:
                    delay_seconds = _parse_retry_after_seconds(
                        exc.headers, retry_delays_seconds[attempt_index]
                    )
                    time.sleep(delay_seconds)
                    continue
                raise last_error from None
            raise RuntimeError(
                f"HTTP {exc.code} downloading {dest_path.name} from {url}"
            ) from None

        except (
            urllib.error.URLError,
            TimeoutError,
            http.client.HTTPException,
            ConnectionError,
            ssl.SSLError,
        ) as exc:
            last_error = RuntimeError(
                f"Network interruption downloading {dest_path.name}: {exc}"
            )
            if attempt_index + 1 < max_attempts:
                time.sleep(retry_delays_seconds[attempt_index])
                continue
            raise last_error from None

    raise RuntimeError(
        f"Failed to download {dest_path.name} after {max_attempts} attempts: {last_error}"
    )


def _print_download_progress(
    filename: str,
    downloaded_bytes: int,
    total_bytes: int | None,
) -> None:
    """Emit throttled pure-integer download progress without carriage-return spam.

    Used by:
      - download_file_resumable.
    Calls:
      - sys.stderr.write.
    """
    downloaded_mb = downloaded_bytes // 1_000_000
    if total_bytes is not None and total_bytes > 0:
        total_mb = (total_bytes + 500_000) // 1_000_000
        percent_int = min(100, (downloaded_bytes * 100) // total_bytes)
        sys.stderr.write(
            f"[download] {filename}: {downloaded_mb} / {total_mb} MB ({percent_int}%)\n"
        )
    else:
        sys.stderr.write(f"[download] {filename}: {downloaded_mb} MB\n")
    sys.stderr.flush()


def ensure_model_present(
    model_entry: ModelCatalogEntry,
    models_dir: Path,
    skip_download: bool = False,
    hf_token: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[Path, str]:
    """Ensure a model checkpoint is present locally, downloading it if needed.

    Used by:
      - main.
    Calls:
      - resolve_existing_model_dir, fetch_hf_model_manifest,
        select_downloadable_files, download_file_resumable, is_model_dir_complete.
    """
    existing_dir, source_kind = resolve_existing_model_dir(
        model_entry=model_entry,
        models_dir=models_dir,
        skip_download=skip_download,
        env=env,
    )
    if existing_dir is not None and source_kind is not None:
        return existing_dir, source_kind

    if skip_download:
        raise FileNotFoundError(
            f"Checkpoint {model_entry.model_key!r} not found under {models_dir} "
            "(or BITLOCK_MODELS_DIR / HF_HUB_CACHE) and --skip-download was set."
        )

    dest_dir = models_dir / model_entry.model_key
    dest_dir.mkdir(parents=True, exist_ok=True)
    opener = _build_hf_url_opener()
    manifest_entries = fetch_hf_model_manifest(
        repo_id=model_entry.repo_id,
        hf_token=hf_token,
        opener=opener,
    )
    selected_files = select_downloadable_files(
        manifest_entries=manifest_entries,
        expected_safetensors_bytes=model_entry.expected_safetensors_bytes,
    )

    remaining_download_bytes = 0
    for file_entry in selected_files:
        file_dest = dest_dir / file_entry["rfilename"]
        file_size = file_entry["size"]
        if file_size is None:
            continue
        if file_dest.is_file() and file_dest.stat().st_size == file_size:
            continue
        part_path = dest_dir / f"{file_entry['rfilename']}.part"
        existing_part = part_path.stat().st_size if part_path.is_file() else 0
        remaining_download_bytes += max(0, file_size - existing_part)

    free_disk_bytes = shutil.disk_usage(dest_dir).free
    required_disk_bytes = remaining_download_bytes + DOWNLOAD_DISK_HEADROOM_BYTES
    if free_disk_bytes < required_disk_bytes:
        raise RuntimeError(
            f"Insufficient disk space in {models_dir} to download {model_entry.model_key}: "
            f"need {format_si_bytes(required_disk_bytes)}, "
            f"have {format_si_bytes(free_disk_bytes)}."
        )

    for file_entry in selected_files:
        rfilename = file_entry["rfilename"]
        quoted_name = urllib.parse.quote(rfilename, safe="")
        download_url = (
            f"https://huggingface.co/{model_entry.repo_id}/resolve/main/{quoted_name}"
        )
        download_file_resumable(
            url=download_url,
            dest_path=dest_dir / rfilename,
            expected_size=file_entry["size"],
            hf_token=hf_token,
            opener=opener,
        )

    if not is_model_dir_complete(
        dest_dir,
        expected_safetensors_bytes=model_entry.expected_safetensors_bytes,
        require_exact_bytes=False,
    ):
        raise RuntimeError(
            f"Downloaded directory {dest_dir} failed completeness verification"
        )

    return dest_dir, "downloaded_hf"


# =============================================================================
# Section 5: Isolated 4-Stage Per-Model Runner
# =============================================================================


def run_quantize_stage(
    bitlock_bin: Path,
    orig_dir: Path,
    quant_dir: Path,
    report_out: Path,
    compute_units: str,
    max_memory: str,
    env: Mapping[str, str],
) -> dict[str, Any]:
    """Run Stage (a): `bitlock quantize-model` and record exact integer elapsed time.

    Reads the verified `quantize-model` JSON keys (`orig_bytes`, `out_safetensors_bytes`,
    `size_le_native`).

    Used by:
      - benchmark_single_model, unit tests.
    Calls:
      - _run_bitlock_json_command, time.monotonic_ns, sum_safetensors_bytes.
    """
    command_argv = [
        str(bitlock_bin),
        "quantize-model",
        "--input",
        str(orig_dir),
        "--output",
        str(quant_dir),
        "--format",
        "safetensors",
        "--accuracy-mode",
        "compact",
        "--max-memory",
        max_memory,
        "--compute-units",
        compute_units,
        "--report-out",
        str(report_out),
    ]
    start_ns = time.monotonic_ns()
    _, report, _, _ = _run_bitlock_json_command(
        command_argv=command_argv,
        report_out=report_out,
        env=env,
        allow_nonzero_with_report=False,
    )
    end_ns = time.monotonic_ns()
    quantize_elapsed_ms = (end_ns - start_ns + 500_000) // 1_000_000

    disk_orig_bytes = sum_safetensors_bytes(orig_dir)
    disk_quant_bytes = sum_safetensors_bytes(quant_dir)
    report_orig_bytes = int(report.get("orig_bytes", disk_orig_bytes))
    report_quant_bytes = int(report.get("out_safetensors_bytes", disk_quant_bytes))
    size_le_native = bool(report.get("size_le_native", False))
    if not size_le_native:
        raise RuntimeError(
            f"quantize-model reported size_le_native=false "
            f"(orig_bytes={report_orig_bytes}, out_safetensors_bytes={report_quant_bytes})"
        )

    return {
        "codec_family": str(report.get("codec_family", "")),
        "orig_bytes": report_orig_bytes,
        "out_safetensors_bytes": report_quant_bytes,
        "disk_orig_bytes": disk_orig_bytes,
        "disk_quant_bytes": disk_quant_bytes,
        "size_le_native": size_le_native,
        "encoded_count": int(report.get("encoded_count", 0)),
        "passthrough_count": int(report.get("passthrough_count", 0)),
        "quantize_elapsed_ms": quantize_elapsed_ms,
    }


def run_verify_stage(
    bitlock_bin: Path,
    quant_dir: Path,
    orig_dir: Path,
    report_out: Path,
    max_memory: str,
    env: Mapping[str, str],
) -> dict[str, Any]:
    """Run Stage (b): `bitlock verify` and check lossless round-trip + strict shrink.

    Reads the verified `verify` JSON keys (`original_bytes`, `quantized_bytes`,
    `strict_shrink_ok`, `outcome_lossless_match`, `aligned_256_ok`, `mismatches`).

    Used by:
      - benchmark_single_model, unit tests.
    Calls:
      - _run_bitlock_json_command.
    """
    command_argv = [
        str(bitlock_bin),
        "verify",
        "--input",
        str(quant_dir),
        "--original",
        str(orig_dir),
        "--max-memory",
        max_memory,
        "--report-out",
        str(report_out),
    ]
    return_code, report, _, _ = _run_bitlock_json_command(
        command_argv=command_argv,
        report_out=report_out,
        env=env,
        allow_nonzero_with_report=True,
    )

    outcome_lossless_match = bool(report.get("outcome_lossless_match", False))
    aligned_256_ok = bool(report.get("aligned_256_ok", False))
    strict_shrink_ok = bool(report.get("strict_shrink_ok", False))
    mismatches = report.get("mismatches", [])
    mismatches_empty = isinstance(mismatches, list) and len(mismatches) == 0
    original_bytes = int(report.get("original_bytes", 0))
    quantized_bytes = int(report.get("quantized_bytes", 0))

    passed = (
        return_code == 0
        and outcome_lossless_match
        and aligned_256_ok
        and strict_shrink_ok
        and mismatches_empty
        and quantized_bytes < original_bytes
    )

    return {
        "original_bytes": original_bytes,
        "quantized_bytes": quantized_bytes,
        "outcome_lossless_match": outcome_lossless_match,
        "bit_exact_match": bool(report.get("bit_exact_match", False)),
        "aligned_256_ok": aligned_256_ok,
        "strict_shrink_ok": strict_shrink_ok,
        "mismatches_count": len(mismatches) if isinstance(mismatches, list) else -1,
        "verify_status": "PASS" if passed else "FAIL",
    }


def run_model_bench_stage(
    bitlock_bin: Path,
    quant_dir: Path,
    report_out: Path,
    prompt_text: str,
    compute_units: str,
    env: Mapping[str, str],
    gen_tokens: int = DEFAULT_GEN_TOKENS,
    iters: int = DEFAULT_BENCH_ITERS,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> dict[str, Any]:
    """Run Stage (c): `bitlock model-bench` on the quantized checkpoint only.

    Converts the exact Decimal `tok_per_sec` median into integer `tok_per_sec_x100`
    and verifies zero scratch-unpack, stream-sync, or legacy float launches.

    Used by:
      - benchmark_single_model, unit tests.
    Calls:
      - _run_bitlock_json_command, _decimal_to_scaled_x100.
    """
    command_argv = [
        str(bitlock_bin),
        "model-bench",
        "--model",
        str(quant_dir),
        "--backend",
        "vulkan",
        "--graph",
        "--gen-tokens",
        str(gen_tokens),
        "--iters",
        str(iters),
        "--max-seq-len",
        str(max_seq_len),
        "--prompt",
        prompt_text,
        "--compute-units",
        compute_units,
        "--report-out",
        str(report_out),
    ]
    _, report, _, _ = _run_bitlock_json_command(
        command_argv=command_argv,
        report_out=report_out,
        env=env,
        allow_nonzero_with_report=False,
    )

    telemetry = report.get("telemetry")
    if not isinstance(telemetry, Mapping):
        telemetry = {}
    telemetry_clean = (
        int(telemetry.get("scratch_unpack_launches", -1)) == 0
        and int(telemetry.get("stream_sync_calls", -1)) == 0
        and int(telemetry.get("matrix_core_launches", -1)) == 0
        and int(telemetry.get("hipblaslt_float_launches", -1)) == 0
        and int(telemetry.get("embed_gpu_launches", -1)) == 0
    )

    sample_tokens = report.get("sample_generated_tokens", [])
    actual_sample_len = len(sample_tokens) if isinstance(sample_tokens, list) else 0
    min_expected_sample_len = min(16, gen_tokens)
    if actual_sample_len < min_expected_sample_len:
        raise RuntimeError(
            f"model-bench generated too few sample tokens: "
            f"actual_len={actual_sample_len}, minimum_required={min_expected_sample_len}"
        )

    tok_per_sec_x100 = _decimal_to_scaled_x100(report.get("tok_per_sec"), "tok_per_sec")
    if tok_per_sec_x100 <= 0:
        raise RuntimeError(
            f"model-bench reported non-positive tok_per_sec_x100={tok_per_sec_x100}"
        )

    use_speculative_burst = bool(report.get("use_speculative_burst", False))
    supports_mode_a_speculative = bool(report.get("supports_mode_a_speculative", False))

    return {
        "tok_per_sec_x100": tok_per_sec_x100,
        "tok_per_sec_display": format_scaled_x100(tok_per_sec_x100),
        "gen_tokens": int(report.get("gen_tokens", gen_tokens)),
        "timed_iters": int(report.get("timed_iters", iters)),
        "weight_vram_bytes": int(report.get("weight_vram_bytes", 0)),
        "supports_mode_a_speculative": supports_mode_a_speculative,
        "use_speculative_burst": use_speculative_burst,
        "decode_mode": "spec" if use_speculative_burst else "direct",
        "telemetry_clean": telemetry_clean,
    }


def _strip_forbidden_compare_fields(compare_block: dict[str, Any]) -> dict[str, Any]:
    """Immediately drop Rule-#1-forbidden speed-ratio fields from `compare_native`.

    Used by:
      - run_exactness_compare_stage.
    Calls:
      - None.
    """
    cleaned = dict(compare_block)
    cleaned.pop("speedup_vs_native", None)
    cleaned.pop("native_decode_tok_s", None)
    return cleaned


def run_exactness_compare_stage(
    bitlock_bin: Path,
    quant_dir: Path,
    orig_dir: Path,
    report_dir: Path,
    compute_units: str,
    env: Mapping[str, str],
    verify_tokens_per_prompt: int = DEFAULT_VERIFY_TOKENS_PER_PROMPT,
    verify_eager: bool = False,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> dict[str, Any]:
    """Run Stage (d): pure-Rust free-running greedy parity via `generate --compare-native`.

    Parses `--report-out` even on non-zero exit (because the binary may exit non-zero on
    internal throughput gates despite `flips_vs_native_vk == 0`), immediately strips
    `speedup_vs_native` and `native_decode_tok_s`, and normalizes `first_diff == -1` to
    `None`.

    Used by:
      - benchmark_single_model, unit tests.
    Calls:
      - _run_bitlock_json_command, _strip_forbidden_compare_fields.
    """
    modes_to_run = ("auto", "eager") if verify_eager else ("auto",)
    total_flips = 0
    total_compared_tokens = 0
    first_diff_overall: int | None = None
    prompt_source = "tokenizer_prompts"
    notes: list[str] = []
    all_prompts_passed = True

    for mode_name in modes_to_run:
        for prompt_index, prompt_text in enumerate(DEFAULT_EXACTNESS_PROMPTS):
            report_out = report_dir / f"compare_{mode_name}_prompt_{prompt_index}.json"
            base_argv = [
                str(bitlock_bin),
                "generate",
                "--model",
                str(quant_dir),
                "--compare-native",
                str(orig_dir),
                "--tokens",
                str(verify_tokens_per_prompt),
                "--max-seq-len",
                str(max_seq_len),
                "--mode",
                mode_name,
                "--greedy",
                "--ignore-eos",
                "--compute-units",
                compute_units,
                "--report-out",
                str(report_out),
            ]
            prompt_argv = base_argv + ["--prompt", prompt_text]

            try:
                return_code, report, _, _ = _run_bitlock_json_command(
                    command_argv=prompt_argv,
                    report_out=report_out,
                    env=env,
                    allow_nonzero_with_report=True,
                )
            except RuntimeError as exc:
                if "tokenizer" in str(exc).lower() or "ModelTokenizer" in str(exc):
                    prompt_source = "fallback_prompt_ids"
                    fallback_argv = base_argv + [
                        "--prompt-ids",
                        FALLBACK_EXACTNESS_PROMPT_IDS,
                    ]
                    return_code, report, _, _ = _run_bitlock_json_command(
                        command_argv=fallback_argv,
                        report_out=report_out,
                        env=env,
                        allow_nonzero_with_report=True,
                    )
                else:
                    raise

            raw_compare = report.get("compare_native")
            if not isinstance(raw_compare, dict):
                all_prompts_passed = False
                notes.append(
                    f"mode={mode_name} prompt={prompt_index}: missing compare_native block"
                )
                continue

            compare_block = _strip_forbidden_compare_fields(raw_compare)
            flips = int(compare_block.get("flips_vs_native_vk", -1))
            raw_first_diff = compare_block.get("first_diff", -1)
            normalized_first_diff = (
                None
                if raw_first_diff is None or int(raw_first_diff) == -1
                else int(raw_first_diff)
            )
            strict_shrink_ok = bool(compare_block.get("strict_shrink_ok", False))
            generated_count = int(report.get("generated_count", 0))

            if flips >= 0:
                total_flips += flips
            total_compared_tokens += max(0, generated_count)
            if normalized_first_diff is not None and first_diff_overall is None:
                first_diff_overall = normalized_first_diff

            prompt_passed = (
                flips == 0
                and strict_shrink_ok
                and generated_count == verify_tokens_per_prompt
            )
            if prompt_passed and return_code != 0:
                neutral_note = (
                    "binary exited non-zero on internal runtime gate despite 0 flips"
                )
                if neutral_note not in notes:
                    notes.append(neutral_note)
            if not prompt_passed:
                all_prompts_passed = False
                notes.append(
                    f"mode={mode_name} prompt={prompt_index}: "
                    f"flips={flips}, generated={generated_count}/{verify_tokens_per_prompt}, "
                    f"strict_shrink_ok={strict_shrink_ok}"
                )

    return {
        "exactness_flips": total_flips,
        "exactness_compared_tokens": total_compared_tokens,
        "exactness_first_diff": first_diff_overall,
        "exactness_prompt_source": prompt_source,
        "exactness_status": "PASS" if all_prompts_passed else "FAIL",
        "exactness_notes": notes,
    }


def benchmark_single_model(
    model_entry: ModelCatalogEntry,
    orig_dir: Path,
    source_kind: str,
    bitlock_bin: Path,
    ephemeral_root: Path,
    compute_units: str,
    max_memory: str,
    env: Mapping[str, str],
    verify_eager: bool = False,
) -> dict[str, Any]:
    """Execute all 4 benchmark stages for one model and clean up ephemeral files immediately.

    Used by:
      - main.
    Calls:
      - run_quantize_stage, run_verify_stage, run_model_bench_stage,
        run_exactness_compare_stage, compute_shrink_basis_points,
        format_basis_points_saved, format_elapsed_centiseconds, remove_directory_force.
    """
    model_work_dir = ephemeral_root / f"work_{model_entry.model_key}"
    quant_dir = model_work_dir / "quantized"
    reports_dir = model_work_dir / "reports"
    quant_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    try:
        quant_info = run_quantize_stage(
            bitlock_bin=bitlock_bin,
            orig_dir=orig_dir,
            quant_dir=quant_dir,
            report_out=reports_dir / "quantize.json",
            compute_units=compute_units,
            max_memory=max_memory,
            env=env,
        )
        verify_info = run_verify_stage(
            bitlock_bin=bitlock_bin,
            quant_dir=quant_dir,
            orig_dir=orig_dir,
            report_out=reports_dir / "verify.json",
            max_memory=max_memory,
            env=env,
        )

        bench_prompt = (
            TINYLLAMA_CHAT_PROMPT
            if model_entry.use_chat_template
            else SHARED_BENCHMARK_QUESTION
        )
        bench_info = run_model_bench_stage(
            bitlock_bin=bitlock_bin,
            quant_dir=quant_dir,
            report_out=reports_dir / "model_bench.json",
            prompt_text=bench_prompt,
            compute_units=compute_units,
            env=env,
            gen_tokens=DEFAULT_GEN_TOKENS,
            iters=DEFAULT_BENCH_ITERS,
            max_seq_len=DEFAULT_MAX_SEQ_LEN,
        )
        exactness_info = run_exactness_compare_stage(
            bitlock_bin=bitlock_bin,
            quant_dir=quant_dir,
            orig_dir=orig_dir,
            report_dir=reports_dir,
            compute_units=compute_units,
            env=env,
            verify_tokens_per_prompt=DEFAULT_VERIFY_TOKENS_PER_PROMPT,
            verify_eager=verify_eager,
            max_seq_len=DEFAULT_MAX_SEQ_LEN,
        )

        orig_bytes = (
            verify_info["original_bytes"]
            if verify_info["original_bytes"] > 0
            else quant_info["orig_bytes"]
        )
        quant_bytes = (
            verify_info["quantized_bytes"]
            if verify_info["quantized_bytes"] > 0
            else quant_info["out_safetensors_bytes"]
        )
        shrink_basis_points = compute_shrink_basis_points(orig_bytes, quant_bytes)

        return {
            "model_key": model_entry.model_key,
            "display_name": model_entry.display_name,
            "source_dtype": model_entry.source_dtype,
            "source_kind": source_kind,
            "orig_bytes": orig_bytes,
            "quant_bytes": quant_bytes,
            "shrink_basis_points": shrink_basis_points,
            "shrink_pct_display": format_basis_points_saved(shrink_basis_points),
            "weight_vram_bytes": bench_info["weight_vram_bytes"],
            "quantize_elapsed_ms": quant_info["quantize_elapsed_ms"],
            "quantize_elapsed_display": format_elapsed_centiseconds(
                quant_info["quantize_elapsed_ms"]
            ),
            "verify_outcome_lossless_match": verify_info["outcome_lossless_match"],
            "verify_aligned_256_ok": verify_info["aligned_256_ok"],
            "verify_strict_shrink_ok": verify_info["strict_shrink_ok"],
            "verify_status": verify_info["verify_status"],
            "tok_per_sec_x100": bench_info["tok_per_sec_x100"],
            "tok_per_sec_display": bench_info["tok_per_sec_display"],
            "gen_tokens": bench_info["gen_tokens"],
            "timed_iters": bench_info["timed_iters"],
            "supports_mode_a_speculative": bench_info["supports_mode_a_speculative"],
            "use_speculative_burst": bench_info["use_speculative_burst"],
            "decode_mode": bench_info["decode_mode"],
            "telemetry_clean": bench_info["telemetry_clean"],
            "exactness_flips": exactness_info["exactness_flips"],
            "exactness_compared_tokens": exactness_info["exactness_compared_tokens"],
            "exactness_first_diff": exactness_info["exactness_first_diff"],
            "exactness_prompt_source": exactness_info["exactness_prompt_source"],
            "exactness_status": exactness_info["exactness_status"],
            "exactness_notes": exactness_info["exactness_notes"],
        }
    finally:
        remove_directory_force(model_work_dir)


# =============================================================================
# Section 6: Rule-#1 Markdown & JSON Reporter + Self-Lint
# =============================================================================


def build_json_report(
    environment_info: Mapping[str, Any],
    benchmark_config: Mapping[str, Any],
    results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble the `schema_version = 1` pure-integer JSON benchmark report.

    Used by:
      - main, unit tests.
    Calls:
      - normalize_bitlock_version, assert_no_float_values.
    """
    env_dict = dict(environment_info)
    env_dict["bitlock_version"] = normalize_bitlock_version(
        str(env_dict.get("bitlock_version", ""))
    )

    result_list = [dict(item) for item in results]
    all_passed = bool(env_dict.get("gpu_verify_passed", False)) and bool(
        result_list
    ) and all(
        item.get("verify_status") == "PASS"
        and item.get("exactness_status") == "PASS"
        and item.get("telemetry_clean") is True
        and int(item.get("tok_per_sec_x100", 0)) > 0
        for item in result_list
    )

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generator": "scripts/community_benchmark.py",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "bitlock_version": env_dict["bitlock_version"],
            "os_name": str(env_dict.get("os_name", platform.system())),
            "os_release": str(env_dict.get("os_release", platform.release())),
            "machine_arch": str(env_dict.get("machine_arch", platform.machine())),
            "python_version": str(
                env_dict.get("python_version", platform.python_version())
            ),
            "host_ram_total_bytes": env_dict.get("host_ram_total_bytes"),
            "gpu_device_name": str(env_dict.get("gpu_device_name", "unknown")),
            "vulkan_api_version": env_dict.get("vulkan_api_version"),
            "vulkan_driver_name": env_dict.get("vulkan_driver_name"),
            "vulkan_driver_version": env_dict.get("vulkan_driver_version"),
            "configured_compute_units": str(
                env_dict.get("configured_compute_units", "auto")
            ),
            "estimated_compute_units": int(
                env_dict.get("estimated_compute_units", 0)
            ),
            "subgroup_size": int(env_dict.get("subgroup_size", 0)),
            "coop_int8_shape": str(env_dict.get("coop_int8_shape", "none")),
            "gpu_verify_passed": bool(env_dict.get("gpu_verify_passed", False)),
            "gpu_verify_elapsed_ms": int(env_dict.get("gpu_verify_elapsed_ms", 0)),
            "gpu_verify_nvfp4_mismatches": int(
                env_dict.get("gpu_verify_nvfp4_mismatches", 0)
            ),
            "gpu_verify_gptq_mismatches": int(
                env_dict.get("gpu_verify_gptq_mismatches", 0)
            ),
            "gpu_verify_int8_nans": int(env_dict.get("gpu_verify_int8_nans", 0)),
        },
        "benchmark_config": {
            "preset": str(benchmark_config.get("preset", "custom")),
            "gen_tokens": int(benchmark_config.get("gen_tokens", DEFAULT_GEN_TOKENS)),
            "iters": int(benchmark_config.get("iters", DEFAULT_BENCH_ITERS)),
            "max_seq_len": int(
                benchmark_config.get("max_seq_len", DEFAULT_MAX_SEQ_LEN)
            ),
            "verify_tokens_per_prompt": int(
                benchmark_config.get(
                    "verify_tokens_per_prompt", DEFAULT_VERIFY_TOKENS_PER_PROMPT
                )
            ),
            "verify_eager": bool(benchmark_config.get("verify_eager", False)),
            "max_memory": str(benchmark_config.get("max_memory", "auto")),
        },
        "results": result_list,
        "all_passed": all_passed,
    }
    assert_no_float_values(report)
    return report


def render_github_issue_markdown(json_report: Mapping[str, Any]) -> str:
    """Render a copy-paste-ready GitHub Issue Markdown report from `json_report`.

    Used by:
      - main, unit tests.
    Calls:
      - format_si_bytes, format_basis_points_saved, format_elapsed_centiseconds,
        format_scaled_x100, normalize_bitlock_version.
    """
    env = json_report["environment"]
    cfg = json_report["benchmark_config"]
    results = json_report["results"]

    bitlock_version = normalize_bitlock_version(str(env.get("bitlock_version", "")))
    os_summary = f"{env.get('os_name', 'unknown')} {env.get('machine_arch', 'unknown')}"
    python_version = str(env.get("python_version", "unknown"))
    gpu_name = str(env.get("gpu_device_name", "unknown"))

    driver_parts = [
        part
        for part in (
            env.get("vulkan_driver_name"),
            env.get("vulkan_driver_version"),
            f"API {env['vulkan_api_version']}" if env.get("vulkan_api_version") else None,
        )
        if part
    ]
    driver_summary = " / ".join(str(part) for part in driver_parts) if driver_parts else "unknown"

    configured_compute_units = str(env.get("configured_compute_units", "auto"))
    estimated_compute_units = int(env.get("estimated_compute_units", 0))
    display_compute_units = (
        configured_compute_units
        if configured_compute_units != "auto"
        else str(estimated_compute_units)
    )

    subgroup_size = int(env.get("subgroup_size", 0))
    coop_shape = str(env.get("coop_int8_shape", "none"))
    gpu_verify_label = "PASS" if env.get("gpu_verify_passed") else "FAIL"
    total_passthrough_mismatches = int(
        env.get("gpu_verify_nvfp4_mismatches", 0)
    ) + int(env.get("gpu_verify_gptq_mismatches", 0))
    int8_nans = int(env.get("gpu_verify_int8_nans", 0))

    verify_eager = bool(cfg.get("verify_eager", False))
    lines = [
        "### BitLock Community Benchmark Report",
        "",
        f"- **BitLock version:** `{bitlock_version}`",
        f"- **OS / Arch:** `{os_summary}` (`Python {python_version}`, stdlib-only)",
        f"- **GPU:** `{gpu_name}`",
        f"- **Vulkan driver / API:** `{driver_summary}`",
        f"- **Compute Units:** `{display_compute_units}` (`--compute-units {configured_compute_units}`)",
        f"- **Subgroup / CoopMat INT8:** `{subgroup_size}` / `{coop_shape}`",
        f"- **GPU self-test (`gpu-verify`):** `{gpu_verify_label}` "
        f"(`{total_passthrough_mismatches}` NVFP4/GPTQ mismatches, `{int8_nans}` INT8 NaNs)",
        f"- **Preset / Config:** `{cfg.get('preset', 'custom')}`, "
        f"`{cfg.get('gen_tokens', DEFAULT_GEN_TOKENS)}` decode tokens, "
        f"`{cfg.get('iters', DEFAULT_BENCH_ITERS)}`-iter median, "
        f"`max_seq_len={cfg.get('max_seq_len', DEFAULT_MAX_SEQ_LEN)}`",
        "",
        "| Model (Dtype) | Disk Size (Saved) | Quant Time | Lossless Verify | BitLock 256t | Decode Mode | Flips vs. Pure-Int VK |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for row in results:
        original_bytes_text = format_si_bytes(int(row["orig_bytes"]))
        quantized_bytes_text = format_si_bytes(int(row["quant_bytes"]))
        saved_percent_text = str(
            row.get("shrink_pct_display")
            or format_basis_points_saved(int(row["shrink_basis_points"]))
        )
        quantize_elapsed_text = str(
            row.get("quantize_elapsed_display")
            or format_elapsed_centiseconds(int(row["quantize_elapsed_ms"]))
        )
        tokens_per_second_text = str(
            row.get("tok_per_sec_display")
            or format_scaled_x100(int(row["tok_per_sec_x100"]))
        )
        flips = int(row["exactness_flips"])
        compared = int(row["exactness_compared_tokens"])
        exactness_status = str(row["exactness_status"])
        mode_tag = " (E+G)" if verify_eager else ""
        flips_cell = f"{flips} / {compared}{mode_tag} ({exactness_status})"

        lines.append(
            f"| {row['display_name']} | {original_bytes_text} -> {quantized_bytes_text} ({saved_percent_text}) "
            f"| {quantize_elapsed_text} | {row['verify_status']} | **{tokens_per_second_text} tok/s** "
            f"| {row['decode_mode']} | {flips_cell} |"
        )

    lines.extend(
        [
            "",
            "> *Notes:* All throughput numbers are BitLock Vulkan 1.3+ only "
            "(no PyTorch/HF baseline was run by this zero-dependency script). "
            "Exactness is verified free-running greedy against unmodified "
            "`.safetensors` on BitLock's pure-integer unquantized Vulkan path "
            "strictly for integer-op consistency (`0`-flip parity), never as a "
            "speed baseline.",
        ]
    )
    return "\n".join(lines) + "\n"


def _collect_json_strings(node: object, collected: list[str]) -> None:
    """Recursively collect all unescaped string keys and values from a JSON structure.

    Why required: `json.dumps` escapes Windows backslashes (`\\` -> `\\\\`), which
    would hide raw `C:\\Users\\<user>\\...` privacy leaks if only serialized JSON
    were scanned.

    Used by:
      - assert_rule_one_report_clean.
    Calls:
      - _collect_json_strings.
    """
    if isinstance(node, str):
        collected.append(node)
    elif isinstance(node, Mapping):
        for key, value in node.items():
            if isinstance(key, str):
                collected.append(key)
            _collect_json_strings(value, collected)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _collect_json_strings(item, collected)


def assert_rule_one_report_clean(
    markdown_text: str,
    json_report: Mapping[str, Any],
    env: Mapping[str, str] | None = None,
    home_dir: str | Path | None = None,
) -> None:
    """Enforce Rule-#1 terminology, zero-float JSON, and boundary-safe privacy lint.

    Why boundary-safe: Short usernames such as `USER="no"` must NOT false-trip on
    plain-English words like `"no PyTorch/HF"` or `"notes"`, while path segments like
    `"/no/"` or `"\\no\\"` and home paths are always caught across both Markdown and
    unescaped JSON values.

    Used by:
      - main, unit tests.
    Calls:
      - assert_no_float_values, _collect_json_strings.
    """
    assert_no_float_values(json_report)
    serialized_json = json.dumps(json_report, indent=2, sort_keys=True)
    unescaped_json_strings: list[str] = []
    _collect_json_strings(json_report, unescaped_json_strings)
    unescaped_json_text = "\n".join(unescaped_json_strings)
    combined_blobs = (
        ("markdown", markdown_text),
        ("json", serialized_json),
        ("json_values", unescaped_json_text),
    )

    for blob_label, blob_text in combined_blobs:
        lowered = blob_text.lower()
        for forbidden_substr in _FORBIDDEN_RULE_ONE_SUBSTRINGS:
            if forbidden_substr in lowered:
                raise ValueError(
                    f"Rule-#1 violation in {blob_label}: forbidden phrase {forbidden_substr!r}"
                )

        native_vk_match = _FORBIDDEN_NATIVE_VK_REGEX.search(blob_text)
        if native_vk_match is not None:
            raise ValueError(
                f"Rule-#1 violation in {blob_label}: forbidden label {native_vk_match.group(0)!r}"
            )

        for line_number, line in enumerate(blob_text.splitlines(), start=1):
            lower_line = line.lower()
            if (
                "vk" in lower_line
                or "passthrough" in lower_line
                or "pure-int" in lower_line
            ):
                speedup_match = _FORBIDDEN_SPEEDUP_MULTIPLIER_REGEX.search(line)
                if speedup_match is not None:
                    raise ValueError(
                        f"Rule-#1 violation in {blob_label} line {line_number}: "
                        f"forbidden speedup ratio {speedup_match.group(0)!r} alongside VK reference"
                    )

    source_env = os.environ if env is None else env
    resolved_home = str(Path.home() if home_dir is None else home_dir)
    hf_token = source_env.get("HF_TOKEN", "").strip()
    usernames = [
        value.strip()
        for value in (
            source_env.get("USER", ""),
            source_env.get("USERNAME", ""),
        )
        if value and value.strip()
    ]

    for blob_label, blob_text in combined_blobs:
        lowered = blob_text.lower()
        if len(resolved_home) >= 4 and resolved_home in blob_text:
            raise ValueError(
                f"Privacy violation in {blob_label}: home directory path leaked"
            )
        if len(hf_token) >= 4 and hf_token in blob_text:
            raise ValueError(
                f"Privacy violation in {blob_label}: HF_TOKEN value leaked"
            )
        for username in usernames:
            lower_user = username.lower()
            if f"/{lower_user}/" in lowered or f"\\{lower_user}\\" in lowered:
                raise ValueError(
                    f"Privacy violation in {blob_label}: username path segment leaked"
                )
            if len(username) >= 4:
                boundary_pattern = re.compile(
                    rf"(?<![A-Za-z0-9_]){re.escape(username)}(?![A-Za-z0-9_])",
                    re.IGNORECASE,
                )
                if boundary_pattern.search(blob_text):
                    raise ValueError(
                        f"Privacy violation in {blob_label}: username token leaked"
                    )


# =============================================================================
# Section 7: CLI Parser & main()
# =============================================================================


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser with all flags defined in Section 4.3.

    Used by:
      - main, unit tests.
    Calls:
      - argparse.ArgumentParser.
    """
    parser = argparse.ArgumentParser(
        prog="community_benchmark.py",
        description=(
            "BitLock zero-dependency Vulkan 1.3+ community benchmark runner "
            "(Python 3 standard library only)."
        ),
    )
    parser.add_argument(
        "--preset",
        choices=("quick", "standard", "full"),
        default="quick",
        help="Model preset to benchmark (default: quick).",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated subset of model keys (overrides --preset).",
    )
    parser.add_argument(
        "--models-dir",
        default="./models",
        help="Directory for downloaded/local checkpoints (default: ./models).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Fail fast if any selected checkpoint is missing locally; never hits network.",
    )
    parser.add_argument(
        "--compute-units",
        default="auto",
        help="GPU compute units ('auto', '0', or integer 1..=4096; default: auto).",
    )
    parser.add_argument(
        "--max-memory",
        default="auto",
        help="Memory budget passed to bitlock ('auto', bytes, or e.g. '12G'; default: auto).",
    )
    parser.add_argument(
        "--vulkan-device",
        default=None,
        help="Optional Vulkan GPU index or substring (sets BITLOCK_VULKAN_DEVICE).",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Parent directory for ephemeral quantization workspace (overrides /dev/shm/temp).",
    )
    parser.add_argument(
        "--bitlock-bin",
        default=None,
        help="Explicit path to compiled bitlock binary (overrides auto-discovery).",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build release bitlock binary offline via vendored Cargo before running.",
    )
    parser.add_argument(
        "--verify-eager",
        action="store_true",
        help="Run an additional eager exactness pass (+576 tokens per model).",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write pure-integer schema_version=1 JSON report.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned models, paths, and commands without network or GPU calls.",
    )
    return parser


def _resolve_selected_models(
    preset: str,
    explicit_models_csv: str | None,
) -> tuple[str, list[ModelCatalogEntry]]:
    """Resolve CLI `--models` or `--preset` into an ordered list of catalog entries.

    Used by:
      - main.
    Calls:
      - None.
    """
    if explicit_models_csv is not None:
        requested_keys = [
            item.strip() for item in explicit_models_csv.split(",") if item.strip()
        ]
        if not requested_keys:
            raise ValueError("--models must specify at least one catalog model key")
        invalid_keys = [key for key in requested_keys if key not in MODEL_CATALOG]
        if invalid_keys:
            valid_list = ", ".join(MODEL_CATALOG.keys())
            raise ValueError(
                f"Unknown --models key(s): {', '.join(invalid_keys)}. "
                f"Valid keys: {valid_list}"
            )
        deduped_keys = list(dict.fromkeys(requested_keys))
        return "custom", [MODEL_CATALOG[key] for key in deduped_keys]

    return preset, [MODEL_CATALOG[key] for key in PRESET_MODELS[preset]]


def _print_dry_run_plan(
    preset_label: str,
    selected_entries: Sequence[ModelCatalogEntry],
    models_dir: Path,
    skip_download: bool,
    compute_units: str,
    max_memory: str,
    verify_eager: bool,
    bitlock_bin: Path | None,
    clean_env: Mapping[str, str],
) -> None:
    """Print the complete dry-run plan without making network or GPU calls.

    Used by:
      - main.
    Calls:
      - format_si_bytes, resolve_existing_model_dir.
    """
    bitlock_display = str(bitlock_bin) if bitlock_bin is not None else "<bitlock>"
    total_expected_bytes = sum(
        entry.expected_safetensors_bytes for entry in selected_entries
    )
    print(f"BitLock Community Benchmark Dry-Run Plan (preset={preset_label})")
    print(f"  bitlock binary : {bitlock_display}")
    print(f"  models_dir     : {models_dir}")
    print(f"  skip_download  : {skip_download}")
    print(f"  compute_units  : {compute_units}")
    print(f"  max_memory     : {max_memory}")
    print(f"  verify_eager   : {verify_eager}")
    print(
        f"  total weights  : {format_si_bytes(total_expected_bytes)} "
        f"({total_expected_bytes} bytes across {len(selected_entries)} model(s))"
    )
    print("")

    for entry in selected_entries:
        existing_dir, source_kind = resolve_existing_model_dir(
            model_entry=entry,
            models_dir=models_dir,
            skip_download=skip_download,
            env=clean_env,
        )
        planned_dir = existing_dir if existing_dir is not None else (models_dir / entry.model_key)
        status_note = (
            f"FOUND ({source_kind}: {existing_dir})"
            if existing_dir is not None
            else (
                "MISSING (would fail with --skip-download)"
                if skip_download
                else f"WILL DOWNLOAD from https://huggingface.co/{entry.repo_id} -> {planned_dir}"
            )
        )
        print(f"- {entry.model_key} ({entry.display_name}, dtype={entry.source_dtype})")
        print(f"    repo_id   : {entry.repo_id}")
        print(
            f"    size      : {format_si_bytes(entry.expected_safetensors_bytes)} "
            f"({entry.shard_count} shard(s))"
        )
        print(f"    location  : {status_note}")
        print(
            f"    quantize  : {bitlock_display} quantize-model --input {planned_dir} "
            f"--output <ephemeral_quant_dir> --format safetensors --accuracy-mode compact "
            f"--max-memory {max_memory} --compute-units {compute_units} --report-out <tmp_quant.json>"
        )
        print(
            f"    verify    : {bitlock_display} verify --input <ephemeral_quant_dir> "
            f"--original {planned_dir} --max-memory {max_memory} --report-out <tmp_verify.json>"
        )
        print(
            f"    bench     : {bitlock_display} model-bench --model <ephemeral_quant_dir> "
            f"--backend vulkan --graph --gen-tokens {DEFAULT_GEN_TOKENS} "
            f"--iters {DEFAULT_BENCH_ITERS} --max-seq-len {DEFAULT_MAX_SEQ_LEN} "
            f"--compute-units {compute_units} --report-out <tmp_bench.json>"
        )
        exactness_modes = "auto + eager" if verify_eager else "auto"
        print(
            f"    exactness : {bitlock_display} generate --model <ephemeral_quant_dir> "
            f"--compare-native {planned_dir} --tokens {DEFAULT_VERIFY_TOKENS_PER_PROMPT} "
            f"--max-seq-len {DEFAULT_MAX_SEQ_LEN} --mode <{exactness_modes}> --greedy --ignore-eos "
            f"--compute-units {compute_units} --report-out <tmp_cmp.json>"
        )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the BitLock zero-dependency community benchmark runner.

    Used by:
      - Direct script execution (`python3 scripts/community_benchmark.py ...`).
    Calls:
      - build_argument_parser, validate_compute_units, validate_max_memory,
        discover_bitlock_binary, maybe_build_bitlock_binary, choose_ephemeral_workspace,
        register_cleanup_handlers, run_gpu_verify_stage, ensure_model_present,
        benchmark_single_model, build_json_report, render_github_issue_markdown,
        assert_rule_one_report_clean.
    """
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    try:
        compute_units = validate_compute_units(args.compute_units)
        max_memory = validate_max_memory(args.max_memory)
        preset_label, selected_entries = _resolve_selected_models(
            args.preset, args.models
        )
    except ValueError as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 2

    models_dir = Path(args.models_dir).expanduser().resolve()
    clean_env = build_clean_vulkan_environment(vulkan_device=args.vulkan_device)
    hf_token = clean_env.get("HF_TOKEN", "").strip() or None

    bitlock_bin: Path | None = None
    is_debug_build = False
    try:
        bitlock_bin, is_debug_build = discover_bitlock_binary(
            explicit_path=args.bitlock_bin
        )
    except FileNotFoundError as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 2

    if args.dry_run:
        _print_dry_run_plan(
            preset_label=preset_label,
            selected_entries=selected_entries,
            models_dir=models_dir,
            skip_download=args.skip_download,
            compute_units=compute_units,
            max_memory=max_memory,
            verify_eager=args.verify_eager,
            bitlock_bin=bitlock_bin,
            clean_env=clean_env,
        )
        return 0

    if args.build:
        bitlock_bin = maybe_build_bitlock_binary(env=clean_env)
        is_debug_build = False
    elif bitlock_bin is None:
        sys.stderr.write(
            "Error: bitlock binary not found. Build it offline with:\n"
            "  cargo build --release --offline --manifest-path engine/Cargo.toml\n"
            "or re-run this script with --build (or --bitlock-bin <path>).\n"
        )
        return 2

    if is_debug_build:
        sys.stderr.write(
            "[warn] Using DEBUG bitlock binary; decode throughput will be unrepresentative. "
            "Build a release binary with --build.\n"
        )

    largest_model_bytes = max(
        entry.expected_safetensors_bytes for entry in selected_entries
    )
    required_temp_bytes = compute_required_temp_bytes(largest_model_bytes)
    ephemeral_root = choose_ephemeral_workspace(
        required_temp_bytes=required_temp_bytes,
        explicit_work_dir=args.work_dir,
        env=clean_env,
    )
    register_cleanup_handlers(ephemeral_root)

    try:
        bitlock_version = probe_bitlock_version(bitlock_bin, env=clean_env)
        gpu_verify_info = run_gpu_verify_stage(
            bitlock_bin=bitlock_bin,
            ephemeral_root=ephemeral_root,
            compute_units=compute_units,
            max_memory=max_memory,
            env=clean_env,
        )
        vulkan_driver_info = probe_vulkan_driver_summary(
            selected_device_name=gpu_verify_info.get("device_name"),
            env=clean_env,
        )
        host_ram_total_bytes, _ = probe_host_memory_bytes()

        model_results: list[dict[str, Any]] = []
        for entry in selected_entries:
            orig_dir, source_kind = ensure_model_present(
                model_entry=entry,
                models_dir=models_dir,
                skip_download=args.skip_download,
                hf_token=hf_token,
                env=clean_env,
            )
            result = benchmark_single_model(
                model_entry=entry,
                orig_dir=orig_dir,
                source_kind=source_kind,
                bitlock_bin=bitlock_bin,
                ephemeral_root=ephemeral_root,
                compute_units=compute_units,
                max_memory=max_memory,
                env=clean_env,
                verify_eager=args.verify_eager,
            )
            model_results.append(result)

        environment_info = {
            "bitlock_version": bitlock_version,
            "os_name": platform.system(),
            "os_release": platform.release(),
            "machine_arch": platform.machine(),
            "python_version": platform.python_version(),
            "host_ram_total_bytes": host_ram_total_bytes,
            "gpu_device_name": gpu_verify_info["device_name"],
            "vulkan_api_version": vulkan_driver_info["vulkan_api_version"],
            "vulkan_driver_name": vulkan_driver_info["vulkan_driver_name"],
            "vulkan_driver_version": vulkan_driver_info["vulkan_driver_version"],
            "configured_compute_units": compute_units,
            "estimated_compute_units": gpu_verify_info["estimated_compute_units"],
            "subgroup_size": gpu_verify_info["subgroup_size"],
            "coop_int8_shape": gpu_verify_info["coop_int8_shape"],
            "gpu_verify_passed": gpu_verify_info["passed"],
            "gpu_verify_elapsed_ms": gpu_verify_info["elapsed_ms"],
            "gpu_verify_nvfp4_mismatches": gpu_verify_info[
                "nvfp4_passthrough_vs_u32_mismatches"
            ],
            "gpu_verify_gptq_mismatches": gpu_verify_info[
                "gptq_passthrough_vs_u32_mismatches"
            ],
            "gpu_verify_int8_nans": gpu_verify_info["int8_verify_nans"],
        }
        benchmark_config = {
            "preset": preset_label,
            "gen_tokens": DEFAULT_GEN_TOKENS,
            "iters": DEFAULT_BENCH_ITERS,
            "max_seq_len": DEFAULT_MAX_SEQ_LEN,
            "verify_tokens_per_prompt": DEFAULT_VERIFY_TOKENS_PER_PROMPT,
            "verify_eager": args.verify_eager,
            "max_memory": max_memory,
        }

        json_report = build_json_report(
            environment_info=environment_info,
            benchmark_config=benchmark_config,
            results=model_results,
        )
        markdown_report = render_github_issue_markdown(json_report)
        assert_rule_one_report_clean(
            markdown_text=markdown_report,
            json_report=json_report,
            env=clean_env,
        )

        if args.json_out:
            json_out_path = Path(args.json_out).expanduser().resolve()
            json_out_path.parent.mkdir(parents=True, exist_ok=True)
            json_out_path.write_text(
                json.dumps(json_report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        sys.stdout.write(markdown_report)
        sys.stdout.flush()
        return 0 if json_report["all_passed"] else 1
    finally:
        remove_directory_force(ephemeral_root)


if __name__ == "__main__":
    raise SystemExit(main())
