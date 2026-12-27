# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Public `bitlock` Python helper package for the native Rust BitLock engine.

Provides pure-Python wrappers for `libbitlock` (`engine_runner`), `bitlock.yaml` loading
(`yaml_config`), architecture-aware `FP4` / dtype disable flags (`options`), and `.safetensors`
header/dtype inspection (`safetensors_utils`).

Used by:
  - `scripts/run_canonical_benchmark.py`, `scripts/run_canonical_stochastic_benchmark.py`, and `scripts/common/*`
  - External Python scripts calling `BitLockEngineRunner` via `ctypes`
Calls:
  - `.engine_runner`, `.options`, `.safetensors_utils`, `.yaml_config`
"""

from __future__ import annotations

from pathlib import Path

__version__ = (Path(__file__).resolve().parents[2] / "VERSION").read_text().strip()

from .engine_runner import BitLockEngineRunner
from .options import (
    arch_has_native_fp4_tensor_cores,
    default_disabled_mask_for_arch,
    detect_host_gpu_arch,
    resolve_disabled_mask_for_arch,
)
from .safetensors_utils import (
    E2M1_LUT,
    read_safetensors_header,
    resolve_checkpoint_dtype,
    resolve_config_dtype,
    total_safetensors_bytes,
)
from .yaml_config import (
    collect_disabled_dtypes,
    collect_enabled_dtypes,
    load_bitlock_yaml,
)

__all__ = [
    "__version__",
    "BitLockEngineRunner",
    "E2M1_LUT",
    "arch_has_native_fp4_tensor_cores",
    "collect_disabled_dtypes",
    "collect_enabled_dtypes",
    "default_disabled_mask_for_arch",
    "detect_host_gpu_arch",
    "load_bitlock_yaml",
    "read_safetensors_header",
    "resolve_checkpoint_dtype",
    "resolve_config_dtype",
    "resolve_disabled_mask_for_arch",
    "total_safetensors_bytes",
]
