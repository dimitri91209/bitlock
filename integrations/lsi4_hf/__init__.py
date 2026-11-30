# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Top-level HuggingFace Transformers integration package (`lsi4_hf`) for lossless
zero-decompression `quant_method: "lsi4"` checkpoints.

Uses lazy module-level `__getattr__` resolution so importing submodules such as
`lsi4_hf.options`, `lsi4_hf.yaml_config`, or `lsi4_hf.checkpoint_loader` incurs zero eager
PyTorch or HuggingFace `transformers` import overhead until quantization classes are accessed.

Chronological execution order in this module:
  1. Re-entrant registration lock (`_REG_LOCK`) and registration flags (`_REGISTERED`, `_REGISTERING`).
  2. `register_lsi4()`: idempotently imports `Lsi4Config` and `Lsi4HfQuantizer` to trigger
     `@register_quantization_config("lsi4")` and `@register_quantizer("lsi4")`, and appends
     `Lsi4Config` to `LOADING_ATTRIBUTES_CONFIG_TYPES`.
  3. `__getattr__(name)`: lazily resolves `Lsi4Config`, `Lsi4HfQuantizer`, `Lsi4Linear`,
     `Lsi4Embedding`, `Lsi4Conv{1d,2d,3d}`, `BitLockConv{1d,2d,3d}`, `Lsi4MoeExperts`, YAML helpers
     (`load_bitlock_yaml`, `collect_disabled_dtypes`, `collect_enabled_dtypes`), and
     architecture-aware `FP4` default/override helpers (`detect_host_gpu_arch`,
     `arch_has_native_fp4_tensor_cores`, `default_disabled_mask_for_arch`,
     `resolve_disabled_mask_for_arch`).

Used by:
  - `integrations/bitlock/__init__.py` (`BitLock*` aliases and shared option/YAML helpers)
  - `integrations/python_autoload/sitecustomize.py` (`register_lsi4` hook)
  - `scripts/{run_checkpoint.py, verify_model_equivalence.py, verify_external_checkpoint.py}`
Calls:
  - `.config:Lsi4Config`, `.quantizer:Lsi4HfQuantizer`,
    `.modules:{Lsi4Linear, Lsi4Embedding, Lsi4Conv1d, Lsi4Conv2d, Lsi4Conv3d, Lsi4MoeExperts}`,
    `.options`, `.yaml_config`, and `transformers.quantizers.auto`.
"""

from __future__ import annotations

import threading

_REG_LOCK = threading.RLock()
_REGISTERED = False
_REGISTERING = False


def register_lsi4() -> None:
    """
    Idempotently register `Lsi4Config`, `Lsi4HfQuantizer`, and loading-attribute support for
    `quant_method: "lsi4"` inside HuggingFace `transformers.quantizers.auto`.

    Used by:
      - `__getattr__` in this module
      - `integrations/bitlock/__init__.py:register_bitlock`
      - `integrations/python_autoload/sitecustomize.py`
    Calls:
      - `integrations/lsi4_hf/config.py:Lsi4Config`
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer`
    """
    global _REGISTERED, _REGISTERING
    with _REG_LOCK:
        if _REGISTERED or _REGISTERING:
            return
        _REGISTERING = True
        try:
            from .config import Lsi4Config  # triggers @register_quantization_config("lsi4")
            from .quantizer import Lsi4HfQuantizer  # triggers @register_quantizer("lsi4")
            import transformers.quantizers.auto as qa

            if Lsi4Config not in qa.LOADING_ATTRIBUTES_CONFIG_TYPES:
                qa.LOADING_ATTRIBUTES_CONFIG_TYPES = qa.LOADING_ATTRIBUTES_CONFIG_TYPES + (Lsi4Config,)
            _REGISTERED = True
        finally:
            _REGISTERING = False


def __getattr__(name: str):
    """
    Lazily import and return public classes and helpers on first attribute access.

    Used by:
      - Python import machinery (`from lsi4_hf import Lsi4Config, Lsi4Linear, ...`).
    Calls:
      - `register_lsi4`, `.config`, `.quantizer`, `.modules`, `.options`, `.yaml_config`.
    """
    if name == "Lsi4Config":
        register_lsi4()
        from .config import Lsi4Config

        return Lsi4Config
    if name == "Lsi4HfQuantizer":
        register_lsi4()
        from .quantizer import Lsi4HfQuantizer

        return Lsi4HfQuantizer
    if name in (
        "Lsi4Linear",
        "Lsi4Embedding",
        "Lsi4Conv1d",
        "Lsi4Conv2d",
        "Lsi4Conv3d",
        "BitLockConv1d",
        "BitLockConv2d",
        "BitLockConv3d",
        "Lsi4MoeExperts",
        "BitLockMoeExperts",
        "Lsi4MoeGroupedLinear",
        "BitLockMoeGroupedLinear",
        "Lsi4TopKRouter",
        "BitLockTopKRouter",
        "compute_lossless_topk_routing",
        "prebuild_all_lsi4_gpu_plans",
        "prebuild_model_moe_plans",
    ):
        from . import modules

        return getattr(modules, name)
    if name in ("load_bitlock_yaml", "collect_disabled_dtypes", "collect_enabled_dtypes"):
        from . import yaml_config

        return getattr(yaml_config, name)
    if name in ("BitLockEngineRunner", "assert_zero_rocm_loaded", "compare_native_vs_bitlock_engine"):
        from . import engine_runner

        return getattr(engine_runner, name)
    if name in (
        "arch_has_native_fp4_tensor_cores",
        "default_disabled_mask_for_arch",
        "detect_host_gpu_arch",
        "resolve_disabled_mask_for_arch",
    ):
        from . import options

        return getattr(options, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BitLockConv1d",
    "BitLockConv2d",
    "BitLockConv3d",
    "BitLockEngineRunner",
    "BitLockMoeExperts",
    "BitLockMoeGroupedLinear",
    "BitLockTopKRouter",
    "Lsi4Config",
    "Lsi4Conv1d",
    "Lsi4Conv2d",
    "Lsi4Conv3d",
    "Lsi4Embedding",
    "Lsi4HfQuantizer",
    "Lsi4Linear",
    "Lsi4MoeExperts",
    "Lsi4MoeGroupedLinear",
    "Lsi4TopKRouter",
    "arch_has_native_fp4_tensor_cores",
    "collect_disabled_dtypes",
    "collect_enabled_dtypes",
    "compute_lossless_topk_routing",
    "default_disabled_mask_for_arch",
    "detect_host_gpu_arch",
    "load_bitlock_yaml",
    "prebuild_all_lsi4_gpu_plans",
    "prebuild_model_moe_plans",
    "register_lsi4",
    "resolve_disabled_mask_for_arch",
]
