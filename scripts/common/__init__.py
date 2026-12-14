# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Shared verification, command-line execution, logit-equivalence metric, and benchmark-timing
package (`scripts/common`) imported across `scripts/*.py`, `integrations/lsi4_vllm/test_vllm_plugin.py`,
and `engine/run_benchmarks.py`.

Uses lazy `__getattr__` resolution for PyTorch-backed `metrics.py` symbols so pure-stdlib benchmark
harnesses (`cli_runner.py`, `extract_timing_and_speedup_summary`) import with zero PyTorch overhead.

Used by:
  - `scripts/{verify_model_equivalence.py, verify_external_checkpoint.py, verify_multimodal_and_moe_universality.py}`
  - `integrations/lsi4_vllm/test_vllm_plugin.py`
  - `engine/run_benchmarks.py`
Calls:
  - Re-exports symbols from `.cli_runner`, `.benchmark_timer`, and `.metrics`.
"""

from __future__ import annotations

from .benchmark_timer import (
    DEFAULT_BENCHMARK_PROMPT,
    extract_timing_and_speedup_summary,
    measure_decode_tok_s,
    measure_graphed_decode_tok_s,
)
from .cli_runner import (
    REPO_ROOT,
    detect_systemd_cgroup_256m,
    find_lsi4_bin,
    make_quantized_dir_suffix,
    quantize_checkpoint_via_cli,
    run_in_memory_max_cgroup,
    verify_checkpoint_via_cli,
)

_METRICS_EXPORTS = frozenset(
    {
        "DEFAULT_PROMPTS",
        "STANDARD_ZERO_DIV_OUTPUT_REFERRED_MODELS",
        "clipped_logit_gap",
        "compare_greedy_outputs",
        "configure_runtime_backend_env",
        "eval_greedy_prompts",
        "maybe_empty_cuda_cache",
    }
)


def __getattr__(name: str):
    """
    Lazily resolve PyTorch-dependent evaluation and logit-metric helpers from `.metrics`.

    Used by:
      - Python attribute / `from common import ...` resolution across `scripts/*.py`.
    Calls:
      - `scripts/common/metrics.py` (`getattr`)
    """
    if name in _METRICS_EXPORTS:
        from . import metrics

        return getattr(metrics, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_BENCHMARK_PROMPT",
    "DEFAULT_PROMPTS",
    "REPO_ROOT",
    "STANDARD_ZERO_DIV_OUTPUT_REFERRED_MODELS",
    "clipped_logit_gap",
    "compare_greedy_outputs",
    "configure_runtime_backend_env",
    "detect_systemd_cgroup_256m",
    "eval_greedy_prompts",
    "extract_timing_and_speedup_summary",
    "find_lsi4_bin",
    "make_quantized_dir_suffix",
    "maybe_empty_cuda_cache",
    "measure_decode_tok_s",
    "measure_graphed_decode_tok_s",
    "quantize_checkpoint_via_cli",
    "run_in_memory_max_cgroup",
    "verify_checkpoint_via_cli",
]
