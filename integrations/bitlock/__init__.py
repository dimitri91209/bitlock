# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Public `bitlock` Python package re-exporting HuggingFace Transformers configuration, quantizer,
YAML loader, architecture-aware `FP4` capability helpers, and compressed `uint8` PyTorch module
classes (`BitLockLinear`, `BitLockEmbedding`, `BitLockConv1d`, `BitLockConv2d`, `BitLockConv3d`,
`BitLockMoeExperts`).

Chronological execution order in this module:
  1. Direct re-export of lightweight pure-Python entrypoints (`register_bitlock`,
     `load_bitlock_yaml`, `collect_disabled_dtypes`, `collect_enabled_dtypes`,
     `detect_host_gpu_arch`, `arch_has_native_fp4_tensor_cores`,
     `default_disabled_mask_for_arch`, `resolve_disabled_mask_for_arch`).
  2. Lazy `__getattr__` resolution for `BitLockConfig`, `BitLockQuantizer`, `BitLockLinear`,
     `BitLockEmbedding`, `BitLockConv{1d,2d,3d}`, and `BitLockMoeExperts` so importing `bitlock`
     stays fast until PyTorch or Transformers classes are accessed.

Used by:
  - `scripts/run_checkpoint.py` (`from bitlock import BitLockConfig, BitLockEmbedding, BitLockLinear, register_bitlock`)
  - External Python applications documented in `README.md`
Calls:
  - `integrations/lsi4_hf/__init__.py` (`register_lsi4`, `Lsi4Config`, `Lsi4HfQuantizer`)
  - `integrations/lsi4_hf/options.py` (architecture and `FP4` default/override helpers)
  - `integrations/lsi4_hf/modules.py` (`Lsi4Linear`, `Lsi4Embedding`, `BitLockConv1d`, `BitLockConv2d`, `BitLockConv3d`, `Lsi4MoeExperts`)
  - `integrations/lsi4_hf/yaml_config.py` (`load_bitlock_yaml`, `collect_disabled_dtypes`, `collect_enabled_dtypes`)
"""

from __future__ import annotations

from lsi4_hf import register_lsi4 as register_bitlock
from lsi4_hf.options import (
    arch_has_native_fp4_tensor_cores,
    default_disabled_mask_for_arch,
    detect_host_gpu_arch,
    resolve_disabled_mask_for_arch,
)
from lsi4_hf.yaml_config import (
    collect_disabled_dtypes,
    collect_enabled_dtypes,
    load_bitlock_yaml,
)


def __getattr__(name: str):
    """
    Lazily resolve `BitLock*` class aliases from `lsi4_hf` and `lsi4_hf.modules`.

    Used by:
      - Python attribute / `from bitlock import ...` resolution.
    Calls:
      - `lsi4_hf` and `lsi4_hf.modules`.
    """
    if name == "BitLockConfig":
        from lsi4_hf import Lsi4Config

        return Lsi4Config
    if name == "BitLockQuantizer":
        from lsi4_hf import Lsi4HfQuantizer

        return Lsi4HfQuantizer
    if name in (
        "BitLockLinear",
        "BitLockEmbedding",
        "BitLockConv1d",
        "BitLockConv2d",
        "BitLockConv3d",
        "Lsi4Conv1d",
        "Lsi4Conv2d",
        "Lsi4Conv3d",
        "BitLockMoeExperts",
        "BitLockMoeGroupedLinear",
        "BitLockTopKRouter",
        "Lsi4TopKRouter",
        "compute_lossless_topk_routing",
        "prebuild_all_lsi4_gpu_plans",
        "prebuild_model_moe_plans",
    ):
        from lsi4_hf import modules

        attr_map = {
            "BitLockLinear": modules.Lsi4Linear,
            "BitLockEmbedding": modules.Lsi4Embedding,
            "BitLockConv1d": modules.BitLockConv1d,
            "BitLockConv2d": modules.BitLockConv2d,
            "BitLockConv3d": modules.BitLockConv3d,
            "Lsi4Conv1d": modules.Lsi4Conv1d,
            "Lsi4Conv2d": modules.Lsi4Conv2d,
            "Lsi4Conv3d": modules.Lsi4Conv3d,
            "BitLockMoeExperts": modules.BitLockMoeExperts,
            "BitLockMoeGroupedLinear": modules.BitLockMoeGroupedLinear,
            "BitLockTopKRouter": modules.BitLockTopKRouter,
            "Lsi4TopKRouter": modules.Lsi4TopKRouter,
            "compute_lossless_topk_routing": modules.compute_lossless_topk_routing,
            "prebuild_all_lsi4_gpu_plans": modules.prebuild_all_lsi4_gpu_plans,
            "prebuild_model_moe_plans": modules.prebuild_model_moe_plans,
        }
        return attr_map[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BitLockConfig",
    "BitLockConv1d",
    "BitLockConv2d",
    "BitLockConv3d",
    "BitLockEmbedding",
    "BitLockLinear",
    "BitLockMoeExperts",
    "BitLockMoeGroupedLinear",
    "BitLockQuantizer",
    "BitLockTopKRouter",
    "Lsi4Conv1d",
    "Lsi4Conv2d",
    "Lsi4Conv3d",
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
    "register_bitlock",
    "resolve_disabled_mask_for_arch",
]
