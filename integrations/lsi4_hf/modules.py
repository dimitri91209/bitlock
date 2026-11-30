# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Backward-compatible aggregation and re-export hub for `integrations/lsi4_hf` PyTorch modules
and companion-tensor utilities.

Re-exports every symbol extracted into `companion_tensors.py`, `linear.py`, `embedding.py`,
`conv.py`, and `moe_experts.py` in chronological dependency order so existing callers importing
from `lsi4_hf.modules` continue to work without modification.

Used by:
  - `integrations/lsi4_hf/__init__.py` (`__getattr__` lazy re-exports)
  - `integrations/bitlock/__init__.py` (`__getattr__` lazy re-exports)
  - External callers importing `from lsi4_hf.modules import Lsi4Linear, Lsi4Embedding, Lsi4Conv2d, Lsi4MoeExperts, ...`
Calls:
  - Re-exports symbols from `.companion_tensors`, `.linear`, `.embedding`, `.conv`, and `.moe_experts`.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .abi import ensure_torch_custom_ops_registered
from .companion_tensors import (
    COMPANION_ATTRS,
    _ensure_precomputed_companions,
    build_aux_struct,
    build_aux_struct_from_mapping,
    ensure_precomputed_companions,
    resolve_exec_placement,
)
from .conv import (
    BitLockConv1d,
    BitLockConv2d,
    BitLockConv3d,
    Lsi4Conv1d,
    Lsi4Conv2d,
    Lsi4Conv3d,
    _Lsi4ConvNdBase,
)
from .embedding import Lsi4Embedding
from .linear import Lsi4Linear
from .moe_experts import (
    BitLockMoeExperts,
    BitLockMoeGroupedLinear,
    BitLockTopKRouter,
    Lsi4MoeExperts,
    Lsi4MoeGroupedLinear,
    Lsi4TopKRouter,
    _Lsi4SingleExpertMLP,
    compute_lossless_topk_routing,
    prebuild_model_moe_plans,
)


def prebuild_all_lsi4_gpu_plans(
    model: nn.Module,
    device: Optional[torch.device | str] = None,
) -> dict[str, int]:
    """
    Precompile custom `torch.library` ops plus cached GPU execution plans across every
    `Lsi4Linear`, `Lsi4Embedding`, `Lsi4Conv{1d,2d,3d}`, and Mixture-of-Experts module in `model`,
    synchronizing once at completion so `torch.cuda.CUDAGraph` capture and `torch.compile` see
    zero lazy allocations.

    Used by:
      - `scripts/common/benchmark_timer.py` (`graphed_greedy_generate`, `measure_graphed_decode_tok_s`)
      - Re-exported as `lsi4_hf.prebuild_all_lsi4_gpu_plans` and `bitlock.prebuild_all_lsi4_gpu_plans`
    Calls:
      - `ensure_torch_custom_ops_registered`, `prebuild_model_moe_plans`,
        `Lsi4Linear.prebuild_gpu_plan`, `Lsi4Embedding.prebuild_gpu_plan`,
        `_Lsi4ConvNdBase.prebuild_gpu_plan`, `torch.cuda.synchronize`
    """
    ensure_torch_custom_ops_registered()
    moe_info = dict(prebuild_model_moe_plans(model))
    linear_plans = 0
    embed_plans = 0
    conv_plans = 0
    target_dev = torch.device(device) if device is not None else None
    for _, mod in model.named_modules():
        if isinstance(mod, Lsi4Linear):
            if mod.prebuild_gpu_plan(target_dev):
                linear_plans += 1
        elif isinstance(mod, Lsi4Embedding):
            if mod.prebuild_gpu_plan(target_dev):
                embed_plans += 1
        elif isinstance(mod, _Lsi4ConvNdBase):
            if mod.prebuild_gpu_plan(target_dev):
                conv_plans += 1
    if torch.cuda.is_available() and (target_dev is None or target_dev.type == "cuda"):
        torch.cuda.synchronize(target_dev)
    moe_info["prebuilt_linear_plans"] = linear_plans
    moe_info["prebuilt_embed_plans"] = embed_plans
    moe_info["prebuilt_conv_plans"] = conv_plans
    return moe_info


__all__ = [
    "BitLockConv1d",
    "BitLockConv2d",
    "BitLockConv3d",
    "BitLockMoeExperts",
    "BitLockMoeGroupedLinear",
    "BitLockTopKRouter",
    "COMPANION_ATTRS",
    "Lsi4Conv1d",
    "Lsi4Conv2d",
    "Lsi4Conv3d",
    "Lsi4Embedding",
    "Lsi4Linear",
    "Lsi4MoeExperts",
    "Lsi4MoeGroupedLinear",
    "Lsi4TopKRouter",
    "_Lsi4ConvNdBase",
    "_Lsi4SingleExpertMLP",
    "_ensure_precomputed_companions",
    "build_aux_struct",
    "build_aux_struct_from_mapping",
    "compute_lossless_topk_routing",
    "ensure_precomputed_companions",
    "prebuild_all_lsi4_gpu_plans",
    "prebuild_model_moe_plans",
    "resolve_exec_placement",
]
