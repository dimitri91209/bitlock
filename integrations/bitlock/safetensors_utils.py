# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Lightweight `.safetensors` header, size, group-size, and config-dtype utilities used by
verification and benchmark scripts without requiring legacy v3 PyTorch/HF hooks.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

# Exact 16-entry signed 4-bit E2M1 lookup table (0..15) for NVFP4 fixtures.
E2M1_LUT: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def read_safetensors_header(shard_path: Path | str) -> dict[str, Any]:
    """Read only the 8-byte header length and JSON header dictionary of a `.safetensors` file."""
    with open(shard_path, "rb") as fh:
        hdr_len_bytes = fh.read(8)
        if len(hdr_len_bytes) < 8:
            raise ValueError(f"Truncated .safetensors header in {shard_path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        return json.loads(fh.read(hdr_len).decode("utf-8"))


def total_safetensors_bytes(model_dir: Path | str) -> int:
    """Sum the on-disk file sizes in bytes across all `*.safetensors` shards in `model_dir`."""
    return sum(p.stat().st_size for p in Path(model_dir).glob("*.safetensors"))


def resolve_config_dtype(cfg: Any, allow_float64: bool = False) -> Any:
    """Resolve a HuggingFace config's `dtype` / `torch_dtype` attribute into a `torch.dtype`."""
    import torch

    raw_dt = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None) or "bfloat16"
    if isinstance(raw_dt, torch.dtype):
        return raw_dt
    dt_map: dict[str, torch.dtype] = {
        "float32": torch.float32,
        "torch.float32": torch.float32,
        "float16": torch.float16,
        "torch.float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "torch.bfloat16": torch.bfloat16,
    }
    if allow_float64:
        dt_map["float64"] = torch.float64
        dt_map["torch.float64"] = torch.float64
    return dt_map.get(str(raw_dt), torch.bfloat16)


def resolve_checkpoint_dtype(src_dir: Path | str, allow_float64: bool = False) -> Any:
    """Load `AutoConfig.from_pretrained` from `src_dir` offline and return its resolved `torch.dtype`."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(src_dir), local_files_only=True)
    return resolve_config_dtype(cfg, allow_float64=allow_float64)


def _infer_group_size(dim_len: int, n_groups: int) -> int:
    """Infer exact group size from `(dim_len, n_groups)`."""
    if n_groups <= 1:
        return max(1, dim_len)
    if dim_len % n_groups == 0 and (dim_len // n_groups) % 16 == 0:
        return dim_len // n_groups
    for cand in (16, 32, 64, 128, 256, 512, 1024):
        if (dim_len + cand - 1) // cand == n_groups:
            return cand
    if dim_len % n_groups == 0:
        return dim_len // n_groups
    raw_ceil = (dim_len + n_groups - 1) // n_groups
    aligned16 = (raw_ceil + 15) & ~15
    if (dim_len + aligned16 - 1) // aligned16 == n_groups:
        return aligned16
    return max(1, raw_ceil)
