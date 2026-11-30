# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Zero-overhead Python startup autoloader (`sitecustomize.py`) enabling unmodified HuggingFace
`AutoModelForCausalLM.from_pretrained`, `transformers serve`, and `vllm` processes to load
`quant_method: "lsi4"` checkpoints automatically when invoked with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./integrations/python_autoload`.

Chronological execution order in this module:
  1. Prepend `./integrations` to `sys.path` so `lsi4_hf`, `bitlock`, and `lsi4_vllm` are importable.
  2. Define `_Lsi4PostImportLoader` (wrapping upstream module loaders to trigger registration
     immediately after target modules finish executing) and `_Lsi4AutoRegisterFinder` (`MetaPathFinder`
     intercepting only the three target module names with zero overhead on unrelated imports).
  3. Apply registration immediately for any target module already in `sys.modules`, and install
     `_Lsi4AutoRegisterFinder` at index `0` of `sys.meta_path`.

Used by:
  - Python's built-in `site` startup hook whenever `integrations/python_autoload` is on `PYTHONPATH`
  - `scripts/{run_checkpoint.py, verify_model_equivalence.py, verify_external_checkpoint.py}`
  - Generated `runtime_configs/run_transformers_lsi4_serve.sh` serving scripts
Calls:
  - `integrations/lsi4_hf/__init__.py:register_lsi4`
  - `integrations/lsi4_hf/serving_compat.py:install_serving_compat`
  - `integrations/lsi4_vllm/__init__.py` (plugin registration on import)
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import sys
from pathlib import Path

_INTEGRATIONS_DIR = str(Path(__file__).resolve().parent.parent)
if _INTEGRATIONS_DIR not in sys.path:
    sys.path.insert(0, _INTEGRATIONS_DIR)


class _Lsi4PostImportLoader(importlib.abc.Loader):
    """
    Import loader wrapper that executes the original upstream module loader first and then
    registers the corresponding `lsi4` HuggingFace, `transformers serve`, or `vLLM` adapter.

    Used by:
      - `_Lsi4AutoRegisterFinder.find_spec` in this module.
    Calls:
      - `lsi4_hf.register_lsi4`, `lsi4_hf.serving_compat.install_serving_compat`, `import lsi4_vllm`.
    """

    def __init__(self, orig_loader: importlib.abc.Loader) -> None:
        """
        Store the wrapped upstream `importlib.abc.Loader` instance.

        Used by:
          - `_Lsi4AutoRegisterFinder.find_spec` in this module.
        Calls:
          - Stores `self._orig` (`0` external calls).
        """
        self._orig = orig_loader

    def create_module(self, spec: importlib.machinery.ModuleSpec):  # type: ignore[override]
        """
        Delegate module object creation to `self._orig.create_module(spec)` when defined.

        Used by:
          - Python's `importlib` module-loading machinery.
        Calls:
          - `self._orig.create_module`
        """
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module) -> None:  # type: ignore[override]
        """
        Execute `self._orig.exec_module(module)` and immediately register the matching `lsi4`
        HuggingFace quantizer, `transformers serve` adapter, or `vLLM` plugin.

        Used by:
          - Python's `importlib` module-loading machinery.
        Calls:
          - `self._orig.exec_module`, `lsi4_hf.register_lsi4`,
            `lsi4_hf.serving_compat.install_serving_compat`, `import lsi4_vllm`
        """
        self._orig.exec_module(module)
        if module.__name__ == "transformers.quantizers.auto":
            cmod = sys.modules.get("lsi4_hf.config")
            qmod = sys.modules.get("lsi4_hf.quantizer")
            if (cmod is None or hasattr(cmod, "Lsi4Config")) and (
                qmod is None or hasattr(qmod, "Lsi4HfQuantizer")
            ):
                import lsi4_hf

                lsi4_hf.register_lsi4()
        elif module.__name__ == "transformers.cli.serving.server":
            from lsi4_hf.serving_compat import install_serving_compat

            install_serving_compat()
        elif module.__name__ == "vllm.model_executor.layers.quantization":
            import lsi4_vllm  # noqa: F401


class _Lsi4AutoRegisterFinder(importlib.abc.MetaPathFinder):
    """
    `sys.meta_path` finder watching solely for `transformers.quantizers.auto`,
    `transformers.cli.serving.server`, and `vllm.model_executor.layers.quantization` so `lsi4`
    support activates lazily only when one of those frameworks is imported.

    Used by:
      - Python's `importlib` module-resolution pipeline via `sys.meta_path`.
    Calls:
      - `importlib.util.find_spec` and `_Lsi4PostImportLoader`.
    """

    _TARGETS = {
        "transformers.quantizers.auto",
        "transformers.cli.serving.server",
        "vllm.model_executor.layers.quantization",
    }
    _active = False

    def find_spec(self, fullname: str, path, target=None):  # type: ignore[override]
        """
        Intercept module resolution only for `_TARGETS` and wrap `spec.loader` in `_Lsi4PostImportLoader`.

        Used by:
          - Python's `importlib` meta-path lookup via `sys.meta_path`.
        Calls:
          - `importlib.util.find_spec`, `_Lsi4PostImportLoader`
        """
        if fullname not in self._TARGETS or self._active:
            return None
        self._active = True
        try:
            spec = importlib.util.find_spec(fullname)
            if spec is not None and spec.loader is not None:
                spec.loader = _Lsi4PostImportLoader(spec.loader)
            return spec
        finally:
            self._active = False


if "transformers.quantizers.auto" in sys.modules:
    import lsi4_hf

    lsi4_hf.register_lsi4()
if "transformers.cli.serving.server" in sys.modules:
    from lsi4_hf.serving_compat import install_serving_compat

    install_serving_compat()
if "vllm.model_executor.layers.quantization" in sys.modules:
    import lsi4_vllm  # noqa: F401
if not any(isinstance(f, _Lsi4AutoRegisterFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _Lsi4AutoRegisterFinder())
