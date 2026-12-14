# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
HuggingFace Transformers quantization configuration (`Lsi4Config`) registered under
`quant_method: "lsi4"` via `@register_quantization_config("lsi4")`.

Chronological execution order in this module:
  1. `Lsi4Config.__init__` resolves explicit checkpoint/constructor arguments (`accuracy_mode`,
     disabled data types, memory budgets, and backend preference) and falls back to `BITLOCK_*` /
     `LSI4_*` environment variables through `integrations/lsi4_hf/options.py`.
  2. `Lsi4Config.post_init` validates `accuracy_mode` against accepted lossless modes (`"compact"`,
     `"strict"`, and backward-compatible compact/strict mode strings).
  3. `Lsi4Config.accuracy_mode_code` and `Lsi4Config.get_loading_attributes` expose resolved C-ABI
     mode codes (`0` or `1`) and loading-time overrides consumed by `AutoModelForCausalLM.from_pretrained`.

Used by:
  - `integrations/lsi4_hf/__init__.py` (`register_lsi4`, `Lsi4Config` re-export)
  - `integrations/bitlock/__init__.py` (`BitLockConfig` alias)
  - `integrations/lsi4_hf/checkpoint_loader.py` (`prepare_bitlock_model_config`, `load_placed_checkpoint`)
  - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer.quantization_config`)
  - `scripts/{run_checkpoint.py, verify_model_equivalence.py, verify_external_checkpoint.py}`
Calls:
  - `transformers.quantizers.auto.register_quantization_config`
  - `integrations/lsi4_hf/options.py` (`BACKEND_ENV_KEYS`, `MEM_MAX_ENV_KEYS`, `VRAM_MAX_ENV_KEYS`,
    `accuracy_mode_code`, `normalize_disabled_dtypes_list`, `resolve_auto_or_env`,
    `validate_accuracy_mode`)
"""

from __future__ import annotations

from typing import Any

from transformers.quantizers.auto import register_quantization_config
from transformers.utils.quantization_config import QuantizationConfigMixin

from .options import (
    BACKEND_ENV_KEYS,
    MEM_MAX_ENV_KEYS,
    VRAM_MAX_ENV_KEYS,
    accuracy_mode_code,
    normalize_disabled_dtypes_list,
    resolve_auto_or_env,
    validate_accuracy_mode,
)

# Backward-compatible private alias retained for any caller importing `_resolve_auto_or_env` from `config.py`.
_resolve_auto_or_env = resolve_auto_or_env


@register_quantization_config("lsi4")
class Lsi4Config(QuantizationConfigMixin):
    """
    HuggingFace Transformers quantization configuration for lossless zero-decompression `lsi4`
    version `0.3` checkpoints (`BF16`, `FP16`, `FP32`, `FP8`, `NVFP4`, `INT8`, `INT4`, `GPTQ`, `AWQ`).

    Stores lossless `accuracy_mode` (compact `0.0`-ULP output-referred mode `"compact"` or
    bitwise-exact `"strict"`), disabled quantization
    data-type lists/masks, host RAM and GPU VRAM budgets, execution backend preference, optional
    load-time `dequantize` mode, and preserved upstream quantization block sizes.

    Used by:
      - `AutoConfig.from_pretrained` / `AutoModelForCausalLM.from_pretrained` when loading `"quant_method": "lsi4"`
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer`
    Calls:
      - `accuracy_mode_code`, `normalize_disabled_dtypes_list`, `resolve_auto_or_env`,
        `validate_accuracy_mode` (`options.py`)
    """

    def __init__(
        self,
        format_version: str = "0.3",
        accuracy_mode: str = "output_referred",
        disabled_dtypes: list[str] | str | None = None,
        disabled_dtypes_mask: int = 0,
        modules_to_not_convert: list[str] | None = None,
        dequantize: bool = False,
        max_memory: str | None = None,
        mem_max: str | None = None,
        vram_max: str = "auto",
        backend: str = "auto",
        strict_no_dense_fallback: bool = True,
        bitwise_strict: bool = False,
        upstream_quantization_config: dict[str, Any] | None = None,
        upstream_compression_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize `Lsi4Config` fields, resolve memory/backend environment defaults, and validate
        the lossless `accuracy_mode` setting.

        Used by:
          - `AutoConfig.from_pretrained` (`quantization_config` deserialization)
          - `integrations/lsi4_hf/checkpoint_loader.py` (`prepare_bitlock_model_config`, `load_placed_checkpoint`)
          - `scripts/{run_checkpoint.py, verify_model_equivalence.py, verify_external_checkpoint.py}`
        Calls:
          - `normalize_disabled_dtypes_list`, `resolve_auto_or_env` (`options.py`), `self.post_init`
        """
        self.quant_method = "lsi4"
        self.format_version = format_version
        self.accuracy_mode = str(accuracy_mode).strip()
        self.disabled_dtypes = normalize_disabled_dtypes_list(disabled_dtypes)
        self.disabled_dtypes_mask = int(disabled_dtypes_mask)
        self.modules_to_not_convert = modules_to_not_convert or []
        self.dequantize = bool(dequantize)

        explicit_mem = (
            str(max_memory).strip()
            if max_memory is not None and str(max_memory).strip()
            else (str(mem_max).strip() if mem_max is not None and str(mem_max).strip() else None)
        )
        self.max_memory = resolve_auto_or_env(explicit_mem, MEM_MAX_ENV_KEYS)
        self.mem_max = self.max_memory
        self.vram_max = resolve_auto_or_env(vram_max, VRAM_MAX_ENV_KEYS)
        self.backend = resolve_auto_or_env(backend, BACKEND_ENV_KEYS)
        self.strict_no_dense_fallback = bool(strict_no_dense_fallback)
        self.bitwise_strict = bool(bitwise_strict)
        self.upstream_quantization_config = dict(upstream_quantization_config or {})
        self.upstream_compression_config = dict(upstream_compression_config or {})
        self.weight_block_size = self.upstream_quantization_config.get(
            "weight_block_size",
            self.upstream_compression_config.get("weight_block_size", kwargs.get("weight_block_size")),
        )
        self.post_init()

    def post_init(self) -> None:
        """
        Validate `self.accuracy_mode` against accepted lossless mode names right after initialization.

        Used by:
          - `Lsi4Config.__init__`
        Calls:
          - `integrations/lsi4_hf/options.py:validate_accuracy_mode`
        """
        validate_accuracy_mode(self.accuracy_mode)

    @property
    def accuracy_mode_code(self) -> int:
        """
        Return the C-ABI `Lsi4RuntimeOpts.accuracy_mode` integer code (`0` for bitwise-exact
        `"strict"` modes, `1` for compact `0.0`-ULP output-referred `"compact"` modes).

        Used by:
          - External callers inspecting `Lsi4Config.accuracy_mode_code`.
        Calls:
          - `integrations/lsi4_hf/options.py:accuracy_mode_code`
        """
        return accuracy_mode_code(self.accuracy_mode)

    def get_loading_attributes(self) -> dict[str, Any]:
        """
        Return mutable loading-time configuration attributes forwarded by HuggingFace Transformers
        during `from_pretrained(..., quantization_config=...)` initialization.

        Used by:
          - `transformers.quantizers.auto` loading-attribute merger.
        Calls:
          - Reads instance fields initialized in `Lsi4Config.__init__`.
        """
        attrs: dict[str, Any] = {
            "dequantize": self.dequantize,
            "strict_no_dense_fallback": self.strict_no_dense_fallback,
        }
        if self.disabled_dtypes:
            attrs["disabled_dtypes"] = self.disabled_dtypes
        if self.disabled_dtypes_mask != 0:
            attrs["disabled_dtypes_mask"] = self.disabled_dtypes_mask
        if self.max_memory != "auto":
            attrs["max_memory"] = self.max_memory
            attrs["mem_max"] = self.max_memory
        if self.vram_max != "auto":
            attrs["vram_max"] = self.vram_max
        if self.backend != "auto":
            attrs["backend"] = self.backend
        return attrs


__all__ = [
    "Lsi4Config",
    "_resolve_auto_or_env",
]
