# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Out-of-tree `vLLM` quantization plugin (`lsi4_vllm`) for lossless zero-decompression
`lsi4` version `0.3` checkpoints.

Re-exports the modular `shims` -> `config` -> `linear_method` -> `moe_method` components in
chronological dependency order while triggering `@register_quantization_config("lsi4")` on import.

Used by:
  - `integrations/python_autoload/sitecustomize.py` (`import lsi4_vllm` hook)
  - `integrations/lsi4_vllm/test_vllm_plugin.py`
  - External `vLLM` launches (`PYTHONPATH=integrations vllm serve <model_dir> --quantization lsi4`)
Calls:
  - Re-exports symbols from `.shims`, `.config`, `.linear_method`, and `.moe_method`.
"""

from __future__ import annotations

from lsi4_hf.engine_runner import BitLockEngineRunner

from .config import Lsi4VllmConfig
from .linear_method import Lsi4VllmLinearMethod
from .moe_method import Lsi4VllmMoeMethod
from .shims import (
    HAS_VLLM,
    QUANTIZATION_METHODS,
    register_quantization_config,
)

__all__ = [
    "BitLockEngineRunner",
    "HAS_VLLM",
    "Lsi4VllmConfig",
    "Lsi4VllmLinearMethod",
    "Lsi4VllmMoeMethod",
    "QUANTIZATION_METHODS",
    "register_quantization_config",
]
