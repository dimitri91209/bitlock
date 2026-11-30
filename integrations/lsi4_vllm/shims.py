# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Base quantization-interface shims and registration decorator (`register_quantization_config`)
for the out-of-tree `vLLM` BitLock (`lsi4`) plugin.

When `vllm` is installed in the active Python environment, binds directly to upstream
`vllm.model_executor.layers.quantization` and `vllm.model_executor.layers.linear` base classes
(`HAS_VLLM = True`). When `vllm` is absent, provides minimal method-compatible base classes
(`HAS_VLLM = False`) so standalone verification (`test_vllm_plugin.py`) executes end-to-end
against live `liblsi4.so` without requiring a full `vllm` wheel installation.

Chronological execution order in this module:
  1. Attempt upstream `vllm` base-class imports (`HAS_VLLM = True`), falling back to clean
     method-compatible base shims (`_VllmQuantizationConfig`, `_VllmQuantizeMethodBase`,
     `_VllmLinearMethodBase`, `_VllmUnquantizedLinearMethod`, `_VllmFusedMoEMethodBase`) when
     `vllm` is not installed (`HAS_VLLM = False`).
  2. Initialize `QUANTIZATION_METHODS` and define `@register_quantization_config(name)`.

Used by:
  - `integrations/lsi4_vllm/config.py` (`Lsi4VllmConfig`)
  - `integrations/lsi4_vllm/linear_method.py` (`Lsi4VllmLinearMethod`)
  - `integrations/lsi4_vllm/moe_method.py` (`Lsi4VllmMoeMethod`)
  - `integrations/lsi4_vllm/__init__.py` (public re-exports)
  - `integrations/lsi4_vllm/test_vllm_plugin.py`
Calls:
  - Optional upstream `vllm.model_executor.layers.quantization.register_quantization_config`
  - `torch.nn.functional.linear` (inside `_VllmUnquantizedLinearMethod` fallback)
"""

from __future__ import annotations

from typing import Any

import torch

try:
    from vllm.model_executor.layers.linear import (  # type: ignore
        LinearMethodBase as _VllmLinearMethodBase,
        UnquantizedLinearMethod as _VllmUnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization import (  # type: ignore
        register_quantization_config as _vllm_register,
    )
    from vllm.model_executor.layers.quantization.base_config import (  # type: ignore
        QuantizationConfig as _VllmQuantizationConfig,
        QuantizeMethodBase as _VllmQuantizeMethodBase,
    )

    try:
        from vllm.model_executor.layers.fused_moe.layer import (  # type: ignore
            FusedMoEMethodBase as _VllmFusedMoEMethodBase,
        )
    except ImportError:
        _VllmFusedMoEMethodBase = _VllmQuantizeMethodBase  # type: ignore[misc,assignment]

    HAS_VLLM = True
except ImportError:
    HAS_VLLM = False

    class _VllmQuantizationConfig:  # type: ignore[no-redef]
        """
        Standalone fallback mirror of `vllm.model_executor.layers.quantization.base_config.QuantizationConfig`.

        Used by:
          - `integrations/lsi4_vllm/config.py:Lsi4VllmConfig` when `HAS_VLLM == False`.
        Calls:
          - Abstract interface stubs (`0` external calls).
        """

        def get_name(self) -> str:
            """
            Return the quantization method name (overridden by `Lsi4VllmConfig.get_name`).

            Used by:
              - `_VllmQuantizationConfig` subclass contract.
            Calls:
              - Raises `NotImplementedError` (`0` external calls).
            """
            raise NotImplementedError

        def get_supported_act_dtypes(self) -> list[torch.dtype]:
            """
            Return supported activation `torch.dtype` values (overridden by `Lsi4VllmConfig`).

            Used by:
              - `_VllmQuantizationConfig` subclass contract.
            Calls:
              - Raises `NotImplementedError` (`0` external calls).
            """
            raise NotImplementedError

        @classmethod
        def get_min_capability(cls) -> int:
            """
            Return minimum GPU compute capability (overridden by `Lsi4VllmConfig.get_min_capability`).

            Used by:
              - `_VllmQuantizationConfig` subclass contract.
            Calls:
              - Raises `NotImplementedError` (`0` external calls).
            """
            raise NotImplementedError

        @staticmethod
        def get_config_filenames() -> list[str]:
            """
            Return checkpoint quantization config filenames (overridden by `Lsi4VllmConfig`).

            Used by:
              - `_VllmQuantizationConfig` subclass contract.
            Calls:
              - Returns empty list `[]` (`0` external calls).
            """
            return []

        @classmethod
        def from_config(cls, config: dict[str, Any]) -> "_VllmQuantizationConfig":
            """
            Construct config from checkpoint `quantization_config` dict (overridden by `Lsi4VllmConfig`).

            Used by:
              - `_VllmQuantizationConfig` subclass contract.
            Calls:
              - Raises `NotImplementedError` (`0` external calls).
            """
            raise NotImplementedError

        def get_quant_method(self, layer: torch.nn.Module, prefix: str):
            """
            Return quantization execution method for `layer` at `prefix` (overridden by `Lsi4VllmConfig`).

            Used by:
              - `_VllmQuantizationConfig` subclass contract.
            Calls:
              - Raises `NotImplementedError` (`0` external calls).
            """
            raise NotImplementedError

    class _VllmQuantizeMethodBase:  # type: ignore[no-redef]
        """
        Standalone fallback mirror of `vllm.model_executor.layers.quantization.base_config.QuantizeMethodBase`.

        Used by:
          - `_VllmLinearMethodBase` and `_VllmFusedMoEMethodBase` in this module when `HAS_VLLM == False`.
        Calls:
          - No-op base hooks (`0` external calls).
        """

        def create_weights(self, layer: torch.nn.Module, *args: Any, **kwargs: Any) -> None:
            """
            Register quantized parameter placeholders on `layer` (overridden by subclasses).

            Used by:
              - `_VllmQuantizeMethodBase` subclass contract.
            Calls:
              - No-op (`0` external calls).
            """
            pass

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            """
            Finalize loaded weight parameters on `layer` (overridden by subclasses).

            Used by:
              - `_VllmQuantizeMethodBase` subclass contract.
            Calls:
              - No-op (`0` external calls).
            """
            pass

    class _VllmLinearMethodBase(_VllmQuantizeMethodBase):  # type: ignore[no-redef]
        """
        Standalone fallback mirror of `vllm.model_executor.layers.linear.LinearMethodBase`.

        Used by:
          - `_VllmUnquantizedLinearMethod` in this module and `Lsi4VllmLinearMethod` when `HAS_VLLM == False`.
        Calls:
          - Abstract `apply` hook (`0` external calls).
        """

        def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            """
            Execute linear layer forward projection (overridden by `Lsi4VllmLinearMethod.apply`).

            Used by:
              - `_VllmLinearMethodBase` subclass contract.
            Calls:
              - Raises `NotImplementedError` (`0` external calls).
            """
            raise NotImplementedError

    class _VllmUnquantizedLinearMethod(_VllmLinearMethodBase):  # type: ignore[no-redef]
        """
        Standalone fallback executing standard `torch.nn.functional.linear` for skipped modules.

        Used by:
          - `integrations/lsi4_vllm/config.py:Lsi4VllmConfig.get_quant_method` when `HAS_VLLM == False`.
        Calls:
          - `torch.nn.functional.linear`
        """

        def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            """
            Compute dense `torch.nn.functional.linear(x, layer.weight, bias)` for skipped layers.

            Used by:
              - Unquantized linear layers matched by `modules_to_not_convert`.
            Calls:
              - `torch.nn.functional.linear`
            """
            return torch.nn.functional.linear(x, layer.weight, bias)

    class _VllmFusedMoEMethodBase(_VllmQuantizeMethodBase):  # type: ignore[no-redef]
        """
        Standalone fallback mirror of `vllm.model_executor.layers.fused_moe.layer.FusedMoEMethodBase`.

        Used by:
          - `integrations/lsi4_vllm/moe_method.py:Lsi4VllmMoeMethod` when `HAS_VLLM == False`.
        Calls:
          - Abstract `apply` hook (`0` external calls).
        """

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            **kwargs: Any,
        ) -> torch.Tensor:
            """
            Execute fused Mixture-of-Experts forward projection (overridden by `Lsi4VllmMoeMethod.apply`).

            Used by:
              - `_VllmFusedMoEMethodBase` subclass contract.
            Calls:
              - Raises `NotImplementedError` (`0` external calls).
            """
            raise NotImplementedError

    _FALLBACK_REGISTRY: dict[str, type] = {}

    def _vllm_register(name: str):
        """
        Fallback quantization-config decorator recording `name` inside `_FALLBACK_REGISTRY`.

        Used by:
          - `register_quantization_config._decorator` in this module when `HAS_VLLM == False`.
        Calls:
          - Defines and returns `_dec`.
        """
        def _dec(cls):
            """
            Store `cls` under `_FALLBACK_REGISTRY[name]` and return `cls` unchanged.

            Used by:
              - `_vllm_register(name)` inside `register_quantization_config._decorator`.
            Calls:
              - `_FALLBACK_REGISTRY.__setitem__` (`0` external calls).
            """
            _FALLBACK_REGISTRY[name] = cls
            return cls

        return _dec


QUANTIZATION_METHODS: dict[str, type] = {}


def register_quantization_config(name: str):
    """
    Register a quantization configuration class under `name` (such as `"lsi4"`) in both the local
    `QUANTIZATION_METHODS` map and upstream `vLLM` (ignoring duplicate-registration `ValueError`).

    Used by:
      - `integrations/lsi4_vllm/config.py:Lsi4VllmConfig`
    Calls:
      - `_vllm_register`
    """

    def _decorator(cls):
        """
        Insert `cls` into `QUANTIZATION_METHODS[name]` and invoke `_vllm_register(name)(cls)`.

        Used by:
          - `@register_quantization_config("lsi4")` on `Lsi4VllmConfig`.
        Calls:
          - `_vllm_register`
        """
        QUANTIZATION_METHODS[name] = cls
        if HAS_VLLM:
            try:
                _vllm_register(name)(cls)
            except ValueError:
                pass
        else:
            _vllm_register(name)(cls)
        return cls

    return _decorator


__all__ = [
    "HAS_VLLM",
    "QUANTIZATION_METHODS",
    "_VllmFusedMoEMethodBase",
    "_VllmLinearMethodBase",
    "_VllmQuantizationConfig",
    "_VllmQuantizeMethodBase",
    "_VllmUnquantizedLinearMethod",
    "register_quantization_config",
]
