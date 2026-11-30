# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
`vLLM` quantization configuration (`Lsi4VllmConfig`) registered under `quant_method: "lsi4"`.

Chronological execution order in this module:
  1. `_is_1d_norm_module` classifies `1D` `BF16`/`FP16`/`FP32` layer normalization modules (while
     Mixture-of-Experts router gate classification is imported from `lsi4_hf.moe_experts.is_moe_router_gate`).
  2. `Lsi4VllmConfig.__init__` and `from_config` parse checkpoint quantization settings using
     shared option resolvers in `integrations/lsi4_hf/options.py` and enforce lossless mode
     codes `0..1` (`0` = strict bitwise lossless, `1` = compact value-exact lossless).
  3. Capability and metadata queries (`get_name`, `get_supported_act_dtypes`, `get_min_capability`,
     `get_config_filenames`) report supported activation data types and `model.lsi4.index.json`.
  4. `get_quant_method` preserves `1D` `BF16`/`FP16`/`FP32` normalization modules (`None`), routes
     skipped modules to `_VllmUnquantizedLinearMethod`, routes fused Mixture-of-Experts blocks to
     `Lsi4VllmMoeMethod`, and routes standard linear, lossless router gate, and `lm_head`
     projections to `Lsi4VllmLinearMethod`.

Used by:
  - `integrations/lsi4_vllm/__init__.py` (public re-export and `@register_quantization_config("lsi4")` trigger)
  - `integrations/lsi4_vllm/test_vllm_plugin.py`
  - Upstream `vllm` model loader when `--quantization lsi4` or `"quant_method": "lsi4"` is active
Calls:
  - `integrations/lsi4_hf/abi.py` (`ACCURACY_OUTPUT_REFERRED`, `ACCURACY_STRICT_BITWISE`)
  - `integrations/lsi4_hf/moe_experts.py` (`is_moe_router_gate`)
  - `integrations/lsi4_hf/options.py` (`accuracy_mode_code`, `backend_pref_code`,
    `normalize_disabled_dtypes_list`, `resolve_disabled_dtypes_mask`,
    `resolve_disabled_mask_for_arch`, `validate_accuracy_mode`)
  - `integrations/lsi4_vllm/shims.py` (`_VllmQuantizationConfig`, `_VllmUnquantizedLinearMethod`,
    `register_quantization_config`)
  - `integrations/lsi4_vllm/{linear_method.py, moe_method.py}`
"""

from __future__ import annotations

from typing import Any

import torch

from lsi4_hf.abi import ACCURACY_OUTPUT_REFERRED, ACCURACY_STRICT_BITWISE
from lsi4_hf.moe_experts import is_moe_router_gate
from lsi4_hf.options import (
    accuracy_mode_code,
    backend_pref_code,
    normalize_disabled_dtypes_list,
    resolve_disabled_dtypes_mask,
    resolve_disabled_mask_for_arch,
    validate_accuracy_mode,
)

from .shims import (
    _VllmQuantizationConfig,
    _VllmUnquantizedLinearMethod,
    register_quantization_config,
)


def _is_1d_norm_module(layer: torch.nn.Module, prefix: str) -> bool:
    """
    Return `True` when `layer` is a `1D` `BF16` / `FP16` / `FP32` normalization layer (`RMSNorm` or
    `LayerNorm`), which must remain unquantized in lossless native floating-point precision.

    Used by:
      - `Lsi4VllmConfig.get_quant_method` in this module.
    Calls:
      - `isinstance` and `layer` / `prefix` attribute inspection (`0` external calls).
    """
    norm_types: tuple[type, ...] = (torch.nn.LayerNorm,)
    rms_cls = getattr(torch.nn, "RMSNorm", None)
    if isinstance(rms_cls, type):
        norm_types = norm_types + (rms_cls,)
    if isinstance(layer, norm_types):
        return True
    cls_name = type(layer).__name__.lower()
    if "norm" in cls_name and "linear" not in cls_name:
        return True
    w = getattr(layer, "weight", None)
    if isinstance(w, torch.Tensor) and w.ndim == 1 and not hasattr(layer, "lsi4_desc"):
        return True
    pfx = prefix.lower()
    if (
        not isinstance(layer, torch.nn.Linear)
        and getattr(layer, "num_experts", None) is None
        and not hasattr(layer, "lsi4_desc")
        and (
            pfx.endswith("layernorm")
            or pfx.endswith(".norm")
            or pfx == "norm"
            or pfx.endswith(".q_norm")
            or pfx.endswith(".k_norm")
        )
    ):
        return True
    return False


@register_quantization_config("lsi4")
class Lsi4VllmConfig(_VllmQuantizationConfig):
    """
    `vLLM` `QuantizationConfig` implementation for lossless zero-decompression `lsi4` checkpoints
    (`BF16`, `FP16`, `FP32`, `FP8`, `NVFP4`, `INT8`, `INT4`, `GPTQ`, `AWQ`) strictly restricted to
    lossless accuracy mode codes `0` (`"strict"`) and `1` (`"compact"`).

    Used by:
      - Upstream `vLLM` model loader (`--quantization lsi4`) and `test_vllm_plugin.py`.
    Calls:
      - `normalize_disabled_dtypes_list`, `resolve_disabled_mask_for_arch`,
        `resolve_disabled_dtypes_mask`, `validate_accuracy_mode`, `accuracy_mode_code`,
        `backend_pref_code` (`lsi4_hf.options`)
      - `_is_1d_norm_module`, `is_moe_router_gate`, `Lsi4VllmLinearMethod`, `Lsi4VllmMoeMethod`
    """

    def __init__(
        self,
        disabled_dtypes: list[str] | str | None = None,
        disabled_dtypes_mask: int = 0,
        modules_to_not_convert: list[str] | None = None,
        accuracy_mode: str = "compact",
        max_memory: str | None = None,
        mem_max: str | None = None,
        vram_max: str = "auto",
        backend: str = "auto",
        enabled_dtypes: list[str] | str | None = None,
        enable_fp4: bool = False,
        target_arch: str | None = None,
    ) -> None:
        """
        Validate lossless `accuracy_mode`, compute effective disabled data-type bitmasks (including
        architecture-aware `FP4` defaults and overrides), and store memory/backend preferences.

        Used by:
          - `Lsi4VllmConfig.from_config` and direct callers in `test_vllm_plugin.py`.
        Calls:
          - `super().__init__`, `normalize_disabled_dtypes_list`, `resolve_disabled_mask_for_arch`,
            `resolve_disabled_dtypes_mask`, `validate_accuracy_mode`, `accuracy_mode_code`,
            `backend_pref_code`
        """
        super().__init__()
        self.disabled_dtypes = normalize_disabled_dtypes_list(disabled_dtypes)
        self.enabled_dtypes = normalize_disabled_dtypes_list(enabled_dtypes)
        if enable_fp4 and "fp4" not in [d.lower() for d in self.enabled_dtypes]:
            self.enabled_dtypes.append("fp4")
        self.target_arch = target_arch

        if target_arch is not None or self.enabled_dtypes:
            arch_mask = resolve_disabled_mask_for_arch(
                target_arch,
                cli_enable=self.enabled_dtypes,
                cli_disable=self.disabled_dtypes,
            )
            self.disabled_dtypes_mask = int(disabled_dtypes_mask) | arch_mask
            if self.enabled_dtypes:
                en_mask = resolve_disabled_dtypes_mask(0, self.enabled_dtypes)
                self.disabled_dtypes_mask &= ~en_mask
        else:
            self.disabled_dtypes_mask = resolve_disabled_dtypes_mask(disabled_dtypes_mask, self.disabled_dtypes)

        self.modules_to_not_convert = modules_to_not_convert or []
        self.accuracy_mode = str(accuracy_mode).strip()
        validate_accuracy_mode(self.accuracy_mode)
        self.accuracy_mode_code = int(accuracy_mode_code(self.accuracy_mode))
        if self.accuracy_mode_code not in (ACCURACY_STRICT_BITWISE, ACCURACY_OUTPUT_REFERRED):
            raise ValueError(
                f"Lsi4VllmConfig only supports lossless mode codes 0..1, got {self.accuracy_mode_code}"
            )
        self.max_memory = str(max_memory if max_memory is not None else (mem_max if mem_max is not None else "auto"))
        self.mem_max = self.max_memory
        self.vram_max = vram_max
        self.backend = backend
        self.backend_pref = backend_pref_code(backend)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Lsi4VllmConfig":
        """
        Instantiate `Lsi4VllmConfig` from the `"quantization_config"` dictionary inside `config.json`.

        Used by:
          - Upstream `vLLM` quantization-config factory and `test_vllm_plugin.py`.
        Calls:
          - `cls.__init__`
        """
        return cls(
            disabled_dtypes=config.get("disabled_dtypes"),
            disabled_dtypes_mask=int(config.get("disabled_dtypes_mask", 0)),
            modules_to_not_convert=config.get("modules_to_not_convert"),
            accuracy_mode=config.get("accuracy_mode", "compact"),
            max_memory=config.get("max_memory", config.get("mem_max", "auto")),
            vram_max=config.get("vram_max", "auto"),
            backend=config.get("backend", "auto"),
            enabled_dtypes=config.get("enabled_dtypes"),
            enable_fp4=bool(config.get("enable_fp4", False)),
            target_arch=config.get("target_arch"),
        )

    def get_name(self) -> str:
        """
        Return the canonical quantization method identifier `"lsi4"`.

        Used by:
          - Upstream `vLLM` quantization registry and `test_vllm_plugin.py`.
        Calls:
          - Returns constant `"lsi4"` (`0` external calls).
        """
        return "lsi4"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        """
        Return supported runtime activation data types (`BF16`, `FP16`, `FP32`).

        Used by:
          - Upstream `vLLM` model-dtype validation and `test_vllm_plugin.py`.
        Calls:
          - Returns `[torch.bfloat16, torch.float16, torch.float32]` (`0` external calls).
        """
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        """
        Return `0` so both AMD ROCm/HIP and CPU/Vulkan execution targets pass capability checks.

        Used by:
          - Upstream `vLLM` device capability validator.
        Calls:
          - Returns constant `0` (`0` external calls).
        """
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        """
        Return auxiliary BitLock checkpoint index filenames (`model.lsi4.index.json`).

        Used by:
          - Upstream `vLLM` checkpoint quantization-config discovery.
        Calls:
          - Returns `["model.lsi4.index.json"]` (`0` external calls).
        """
        return ["model.lsi4.index.json"]

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        """
        Select the quantization execution method for `layer` at `prefix`:
          - `None` for `1D` `BF16` / `FP16` / `FP32` normalization modules (`RMSNorm` / `LayerNorm`).
          - `_VllmUnquantizedLinearMethod` if `prefix` matches `self.modules_to_not_convert`.
          - `Lsi4VllmMoeMethod` if `layer` defines `num_experts` (fused Mixture-of-Experts block).
          - `Lsi4VllmLinearMethod` for standard linear, lossless router gate, and `lm_head` layers.

        Used by:
          - Upstream `vLLM` layer construction and `test_vllm_plugin.py`.
        Calls:
          - `_is_1d_norm_module`, `_VllmUnquantizedLinearMethod`, `Lsi4VllmMoeMethod`,
            `is_moe_router_gate`, `Lsi4VllmLinearMethod`
        """
        if _is_1d_norm_module(layer, prefix):
            return None
        for skip in self.modules_to_not_convert:
            if skip in prefix:
                return _VllmUnquantizedLinearMethod()
        if getattr(layer, "num_experts", None) is not None and not isinstance(layer, torch.nn.Linear):
            from .moe_method import Lsi4VllmMoeMethod

            return Lsi4VllmMoeMethod(self)
        from .linear_method import Lsi4VllmLinearMethod

        is_lm_head = prefix == "lm_head" or prefix.endswith(".lm_head")
        is_router_gate = (not is_lm_head) and is_moe_router_gate(prefix, layer)
        return Lsi4VllmLinearMethod(self, is_lm_head=is_lm_head, is_router_gate=is_router_gate)


__all__ = ["Lsi4VllmConfig"]
