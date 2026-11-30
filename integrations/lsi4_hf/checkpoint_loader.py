# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Shared `.safetensors` header scanner, checkpoint data-type/configuration preparer, hybrid
graphics-processor video-memory + host random-access-memory model loader, and zero-decompression
residency auditor.

Chronological execution order in this module:
  1. `.safetensors` header & shard-size inspection (`SAFETENSORS_DTYPE_ELEM_BYTES`,
     `SAFETENSORS_DTYPE_TO_LSI4_CODE`, `read_safetensors_header`, `total_safetensors_bytes`,
     `scan_safetensors_lsi4_headers`) — reads only JSON headers without loading weight payloads.
  2. Checkpoint configuration & data-type resolution (`resolve_config_dtype`,
     `resolve_checkpoint_dtype`, `prepare_bitlock_model_config`).
  3. Host heap trimming & hybrid video-memory + host-memory placement (`trim_host_heap`,
     `module_tensor_bytes`, `hybrid_native_experts_forward`, `move_non_expert_backbone_to_cuda`,
     `load_placed_checkpoint`).
  4. Post-load compressed `uint8` residency and zero-dense-fallback verification
     (`audit_loaded_lsi4_model`).

Used by:
  - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer._process_model_before_weight_loading`)
  - `scripts/common/cli_runner.py` (`quantize_checkpoint_via_cli`)
  - `scripts/run_checkpoint.py` (`main`)
  - `scripts/verify_external_checkpoint.py` (`run_verification`, `_eval_bitlock_on_backend`)
  - `scripts/verify_model_equivalence.py` (`_audit_planes_and_descs`, `_load_native_oracle_model`,
    `_load_lsi4_model`, `verify_one_case`)
  - `engine/run_benchmarks.py` (`inspect_safetensors_slice_bytes`)
Calls:
  - Standard library `json`, `struct`, `gc`, `ctypes` (`libc.so.6:malloc_trim`)
  - `integrations/lsi4_hf/abi.py` (`DTYPE_*` integer codes)
  - Lazily imported `torch` and `transformers` (`AutoConfig`, `AutoModelForCausalLM`, `Lsi4Config`,
    `Lsi4Linear`, `Lsi4Embedding`) so pure-stdlib callers (`read_safetensors_header`) need no GPU/PyTorch setup.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import struct
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .abi import (
    DTYPE_BF16,
    DTYPE_F16,
    DTYPE_F32,
    DTYPE_F64,
    DTYPE_F8_E4M3,
    DTYPE_F8_E5M2,
    DTYPE_I32,
    DTYPE_I8,
    DTYPE_U32,
    DTYPE_U8,
)

if TYPE_CHECKING:
    import torch
    import torch.nn as nn


# --- Stage 1: `.safetensors` Header & Shard-Size Inspection (Zero Payload Reads) ---

# Element byte widths for standard `.safetensors` header `dtype` tags.
SAFETENSORS_DTYPE_ELEM_BYTES: dict[str, int] = {
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I8": 1,
    "U8": 1,
    "BF16": 2,
    "F16": 2,
    "I16": 2,
    "U16": 2,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}

# Mapping from `.safetensors` header `dtype` strings to canonical `Lsi4` C-ABI `DTYPE_*` codes.
SAFETENSORS_DTYPE_TO_LSI4_CODE: dict[str, int] = {
    "F8_E5M2": DTYPE_F8_E5M2,
    "F8_E4M3": DTYPE_F8_E4M3,
    "BF16": DTYPE_BF16,
    "F16": DTYPE_F16,
    "F32": DTYPE_F32,
    "F64": DTYPE_F64,
    "I8": DTYPE_I8,
    "U8": DTYPE_U8,
    "I32": DTYPE_I32,
    "U32": DTYPE_U32,
}


def read_safetensors_header(shard_path: Path | str) -> dict[str, Any]:
    """
    Read only the `8`-byte unsigned little-endian header length and UTF-8 JSON header dictionary
    of a single `.safetensors` file without reading any tensor payload bytes into host memory.

    Used by:
      - `scan_safetensors_lsi4_headers` in this module
      - `scripts/verify_model_equivalence.py:_audit_planes_and_descs`
      - `engine/run_benchmarks.py:inspect_safetensors_slice_bytes`
    Calls:
      - `open`, `struct.unpack("<Q", ...)`, `json.loads`
    """
    with open(shard_path, "rb") as fh:
        hdr_len_bytes = fh.read(8)
        if len(hdr_len_bytes) < 8:
            raise ValueError(f"Truncated .safetensors header in {shard_path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        return json.loads(fh.read(hdr_len).decode("utf-8"))


def total_safetensors_bytes(model_dir: Path | str) -> int:
    """
    Sum the on-disk file sizes in bytes across all `*.safetensors` shards in `model_dir`.

    Used by:
      - `load_placed_checkpoint` in this module
      - `scripts/common/cli_runner.py:quantize_checkpoint_via_cli`
      - `scripts/{verify_model_equivalence.py, verify_external_checkpoint.py}`
    Calls:
      - `Path.glob`, `Path.stat`
    """
    return sum(p.stat().st_size for p in Path(model_dir).glob("*.safetensors"))


def scan_safetensors_lsi4_headers(
    checkpoint_files: list[str] | dict[str, Any] | None,
    model_dir: Path | str | None = None,
) -> tuple[dict[str, int], set[str], dict[str, tuple[str, list[int]]]]:
    """
    Inspect the JSON headers of all `.safetensors` shards for a checkpoint and return
    `(planes_lengths, all_keys, tensor_meta)` without loading weight payloads:
      - `planes_lengths`: maps `<prefix>` -> exact byte length of `<prefix>.lsi4_planes`.
      - `all_keys`: set of every tensor key present across all shards.
      - `tensor_meta`: maps `<tensor_key>` -> `(safetensors_dtype_str, shape_list)`.

    Used by:
      - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
    Calls:
      - `read_safetensors_header`
    """
    if isinstance(checkpoint_files, dict):
        raw_files = list(checkpoint_files.values())
    elif checkpoint_files:
        raw_files = list(checkpoint_files)
    else:
        raw_files = []
    files = [Path(f) for f in raw_files if str(f).endswith(".safetensors")]
    if not files and model_dir is not None and Path(model_dir).is_dir():
        files = sorted(Path(model_dir).glob("*.safetensors"))

    planes_lengths: dict[str, int] = {}
    all_keys: set[str] = set()
    tensor_meta: dict[str, tuple[str, list[int]]] = {}
    for shard_file in files:
        if not shard_file.is_file():
            continue
        try:
            hdr = read_safetensors_header(shard_file)
        except Exception:
            continue
        for key, meta in hdr.items():
            if key == "__metadata__" or not isinstance(meta, dict):
                continue
            all_keys.add(key)
            dt = str(meta.get("dtype", ""))
            shp = list(meta.get("shape", []))
            if dt:
                tensor_meta[key] = (dt, shp)
            if key.endswith(".lsi4_planes"):
                offsets = meta.get("data_offsets")
                if isinstance(offsets, list) and len(offsets) == 2:
                    prefix = key[: -len(".lsi4_planes")]
                    planes_lengths[prefix] = int(offsets[1]) - int(offsets[0])
    return planes_lengths, all_keys, tensor_meta


# --- Stage 2: Checkpoint Configuration & Data-Type Resolution ---


def resolve_config_dtype(cfg: Any, allow_float64: bool = False) -> "torch.dtype":
    """
    Resolve a HuggingFace `PretrainedConfig` object's `dtype` or `torch_dtype` attribute into a
    `torch.dtype` (defaulting to `torch.bfloat16` when unset or unrecognized).

    Used by:
      - `resolve_checkpoint_dtype` in this module
      - `scripts/verify_model_equivalence.py:_load_native_oracle_model`
    Calls:
      - Lazily imports `torch` and maps canonical floating-point data-type strings.
    """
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


def resolve_checkpoint_dtype(src_dir: Path | str, allow_float64: bool = False) -> "torch.dtype":
    """
    Load `AutoConfig.from_pretrained` from `src_dir` offline and return its resolved `torch.dtype`.

    Used by:
      - `scripts/verify_external_checkpoint.py:run_verification`
    Calls:
      - `transformers.AutoConfig.from_pretrained`
      - `resolve_config_dtype`
    """
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(src_dir), local_files_only=True)
    return resolve_config_dtype(cfg, allow_float64=allow_float64)


def prepare_bitlock_model_config(
    model_path: Path | str,
    max_memory: str = "auto",
    vram_max: str = "auto",
    backend: str = "auto",
    disabled_dtypes: list[str] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """
    Load `AutoConfig` from `model_path` and apply runtime `max_memory`, `vram_max`, `backend`, and
    `disabled_dtypes` overrides onto `model_cfg.quantization_config` (or construct a fresh
    `Lsi4Config` in `load_kwargs` when `quantization_config` is absent).

    Used by:
      - `scripts/run_checkpoint.py:main`
    Calls:
      - `transformers.AutoConfig.from_pretrained`
      - `integrations/lsi4_hf/config.py:Lsi4Config`
    """
    from transformers import AutoConfig

    from . import register_lsi4

    register_lsi4()
    from .config import Lsi4Config

    is_local_dir = Path(model_path).is_dir()
    model_cfg = AutoConfig.from_pretrained(str(model_path), local_files_only=is_local_dir)
    existing_qc = getattr(model_cfg, "quantization_config", None)
    disabled_items = list(disabled_dtypes or [])

    if existing_qc is not None:
        if isinstance(existing_qc, dict):
            existing_qc["max_memory"] = max_memory
            existing_qc["mem_max"] = max_memory
            existing_qc["vram_max"] = vram_max
            existing_qc["backend"] = backend
            prev_dis = list(existing_qc.get("disabled_dtypes") or [])
            for item in disabled_items:
                if item not in prev_dis:
                    prev_dis.append(item)
            if prev_dis:
                existing_qc["disabled_dtypes"] = prev_dis
        else:
            existing_qc.max_memory = max_memory
            existing_qc.mem_max = max_memory
            existing_qc.vram_max = vram_max
            existing_qc.backend = backend
            prev_dis = list(getattr(existing_qc, "disabled_dtypes", None) or [])
            for item in disabled_items:
                if item not in prev_dis:
                    prev_dis.append(item)
            if prev_dis:
                existing_qc.disabled_dtypes = prev_dis
        load_kwargs: dict[str, Any] = {}
    else:
        load_kwargs = {
            "quantization_config": Lsi4Config(
                max_memory=max_memory,
                vram_max=vram_max,
                backend=backend,
                disabled_dtypes=disabled_items or None,
            )
        }
    return model_cfg, load_kwargs


# --- Stage 3: Host Heap Trimming & Hybrid VRAM + Host-RAM Checkpoint Placement ---


def trim_host_heap() -> None:
    """
    Run Python garbage collection and invoke GNU C library `malloc_trim(0)` on Linux to return
    freed host-allocator pages back to the operating system immediately after unloading large models.

    Used by:
      - `load_placed_checkpoint` in this module
      - `scripts/verify_external_checkpoint.py:run_verification`
    Calls:
      - `gc.collect`, `ctypes.CDLL("libc.so.6").malloc_trim(0)`
    """
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def module_tensor_bytes(mod: "nn.Module") -> int:
    """
    Compute total unique storage bytes across all materialized parameters and buffers inside `mod`
    (deduplicating shared `data_ptr()` storage and skipping `"meta"` tensors).

    Used by:
      - `load_placed_checkpoint` in this module.
    Calls:
      - `nn.Module.parameters`, `nn.Module.buffers`
    """
    seen: set[int] = set()
    total = 0
    for tensor in list(mod.parameters()) + list(mod.buffers()):
        if tensor.device.type == "meta":
            continue
        dp = int(tensor.data_ptr())
        if dp not in seen:
            seen.add(dp)
            total += int(tensor.numel()) * int(tensor.element_size())
    return total


def hybrid_native_experts_forward(
    self_exp: "nn.Module",
    hidden_states: "torch.Tensor",
    top_k_index: "torch.Tensor",
    top_k_weights: "torch.Tensor",
) -> "torch.Tensor":
    """
    Execute a native unquantized fused Mixture-of-Experts block whose 3D `gate_up_proj` / `down_proj`
    parameters reside in host random-access memory by streaming only the active routed experts per
    token batch onto GPU without exceeding graphics-processor video memory.

    Used by:
      - `load_placed_checkpoint` when placing oversized native Mixture-of-Experts oracle models.
    Calls:
      - `torch.nn.functional.one_hot`, `torch.nn.functional.linear`, `torch.Tensor.index_add_`
    """
    import torch
    import torch.nn.functional as F

    final_hidden_states = torch.zeros_like(hidden_states)
    dev = hidden_states.device
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=self_exp.num_experts).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx_t in expert_hit:
        expert_idx = int(expert_idx_t[0].item())
        if expert_idx >= self_exp.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        gu_w = self_exp.gate_up_proj[expert_idx].to(dev, non_blocking=True)
        gate, up = F.linear(current_state, gu_w).chunk(2, dim=-1)
        current_hidden_states = self_exp.act_fn(gate) * up
        dn_w = self_exp.down_proj[expert_idx].to(dev, non_blocking=True)
        current_hidden_states = F.linear(current_hidden_states, dn_w)
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
    return final_hidden_states


def move_non_expert_backbone_to_cuda(model: "nn.Module", device: str = "cuda:0") -> None:
    """
    Move input/output embeddings, normalization layers, rotary embeddings, attention blocks,
    router gates, and shared feed-forward projections onto `device` while leaving Mixture-of-Experts
    `layer.mlp.experts` blocks on host CPU for budgeted per-layer placement.

    Used by:
      - `load_placed_checkpoint` in this module.
    Calls:
      - `nn.Module.to(device)`
    """
    import torch.nn as nn

    base = getattr(model, "model", None) or getattr(model, "gpt_neox", None) or model
    for attr in ("lm_head", "embed_out"):
        sub = getattr(model, attr, None)
        if isinstance(sub, nn.Module):
            sub.to(device)
    for attr in ("embed_tokens", "norm", "rotary_emb"):
        sub = getattr(base, attr, None)
        if isinstance(sub, nn.Module):
            sub.to(device)

    layers = getattr(base, "layers", None)
    if layers is not None:
        for layer in layers:
            for child_name, child in layer.named_children():
                if child_name == "mlp":
                    for mlp_name, mlp_child in child.named_children():
                        if mlp_name != "experts":
                            mlp_child.to(device)
                else:
                    child.to(device)


def load_placed_checkpoint(
    model_dir: Path | str,
    dt: "torch.dtype" | str = "auto",
    vram_headroom_gb: float = 7.5,
    is_bitlock: bool = True,
    mem_max: str = "60G",
    dequantize: bool = False,
    backend: str = "auto",
    disabled_dtypes: list[str] | None = None,
    model_cfg: Any = None,
    extra_from_pretrained_kwargs: dict[str, Any] | None = None,
    audit_summary: bool = False,
    require_lsi4_layers: bool = False,
    device: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """
    Load a native or BitLock HuggingFace causal language model from `model_dir`, unifying:
      - Full-GPU placement (`device_map="cuda"` / `device`) when shard bytes fit within available
        graphics-processor video memory minus `vram_headroom_gb`.
      - Budgeted hybrid GPU + host-memory Mixture-of-Experts placement (`hybrid_vram_host`) when
        the checkpoint exceeds single-GPU capacity.
      - Pure host CPU placement (`device_map="cpu"`, zero GPU touch) when `backend == "cpu"` or
        `device == "cpu"`.
      - Optional post-load `audit_loaded_lsi4_model` residency verification merged into the
        returned metadata dictionary when `audit_summary=True`.

    Used by:
      - `scripts/run_checkpoint.py:main`
      - `scripts/verify_external_checkpoint.py` (`run_verification`, `_eval_bitlock_on_backend`)
      - `scripts/verify_model_equivalence.py` (`_load_lsi4_model`, `verify_one_case`)
    Calls:
      - `total_safetensors_bytes`, `prepare_bitlock_model_config`, `move_non_expert_backbone_to_cuda`,
        `module_tensor_bytes`, `hybrid_native_experts_forward`, `trim_host_heap`, `audit_loaded_lsi4_model`
      - `transformers.AutoModelForCausalLM.from_pretrained`, `integrations/lsi4_hf/config.py:Lsi4Config`
    """
    import torch
    from transformers import AutoModelForCausalLM

    from . import register_lsi4

    register_lsi4()
    from .config import Lsi4Config

    if audit_summary:
        from transformers.quantizers import AutoHfQuantizer

        assert AutoHfQuantizer.supports_quant_method({"quant_method": "lsi4"}), "lsi4 quantizer not registered!"

    model_path = Path(model_dir)
    is_local_dir = model_path.is_dir()
    shard_bytes = total_safetensors_bytes(model_path) if is_local_dir else 0

    norm_backend = str(backend or "auto").strip().lower()
    is_cpu_backend = norm_backend == "cpu"
    cfg_backend = "cpu" if is_cpu_backend else (norm_backend if norm_backend in ("hip", "vulkan", "auto") else "auto")
    if is_cpu_backend:
        eff_dev = "cpu"
    elif device is not None:
        eff_dev = str(device).strip()
    else:
        eff_dev = "cuda"
    is_cpu = is_cpu_backend or (eff_dev == "cpu") or (eff_dev.startswith("cuda") and not torch.cuda.is_available())

    if is_cpu:
        load_kwargs: dict[str, Any] = {"dtype": dt}
        if is_local_dir:
            load_kwargs["local_files_only"] = True
        eff_cfg = model_cfg
        if is_bitlock:
            if dequantize:
                load_kwargs["quantization_config"] = Lsi4Config(
                    dequantize=True,
                    mem_max=mem_max,
                    max_memory=mem_max,
                    vram_max="0",
                    backend="cpu",
                    disabled_dtypes=disabled_dtypes or None,
                )
            elif eff_cfg is None and not extra_from_pretrained_kwargs:
                eff_cfg, cfg_kw = prepare_bitlock_model_config(
                    model_path=model_path,
                    max_memory=mem_max,
                    vram_max="0",
                    backend="cpu",
                    disabled_dtypes=disabled_dtypes,
                )
                load_kwargs.update(cfg_kw)
        if eff_cfg is not None:
            load_kwargs["config"] = eff_cfg
        if extra_from_pretrained_kwargs:
            load_kwargs.update(extra_from_pretrained_kwargs)

        model = AutoModelForCausalLM.from_pretrained(str(model_path), device_map="cpu", **load_kwargs)
        model.eval()
        base = getattr(model, "model", None) or getattr(model, "gpt_neox", None) or model
        layers = getattr(base, "layers", [])
        cpu_expert_bytes = sum(
            module_tensor_bytes(layer.mlp.experts)
            for layer in layers
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts")
        )
        placement: dict[str, Any] = {
            "placement_mode": "full_cpu",
            "shard_bytes": shard_bytes,
            "gpu_expert_layers": 0,
            "cpu_expert_layers": len(layers),
            "gpu_expert_bytes": 0,
            "cpu_expert_bytes": cpu_expert_bytes,
        }
    else:
        headroom_bytes = int(float(vram_headroom_gb) * (1024**3))
        if eff_dev.startswith("cuda"):
            dev_idx = int(eff_dev.split(":")[1]) if ":" in eff_dev else 0
            target_cuda = f"cuda:{dev_idx}"
            total_vram = int(torch.cuda.get_device_properties(dev_idx).total_memory)
            use_hybrid = shard_bytes > max(1, total_vram - headroom_bytes)
        else:
            dev_idx = 0
            target_cuda = "cuda:0"
            use_hybrid = False

        load_kwargs = {"dtype": dt}
        if is_local_dir:
            load_kwargs["local_files_only"] = True
        eff_cfg = model_cfg
        if is_bitlock:
            if dequantize:
                load_kwargs["quantization_config"] = Lsi4Config(
                    dequantize=True,
                    mem_max=mem_max,
                    max_memory=mem_max,
                    vram_max="2G" if use_hybrid else "auto",
                    backend=cfg_backend,
                    disabled_dtypes=disabled_dtypes or None,
                )
            elif eff_cfg is None and not extra_from_pretrained_kwargs:
                eff_cfg, cfg_kw = prepare_bitlock_model_config(
                    model_path=model_path,
                    max_memory=mem_max,
                    vram_max="2G" if use_hybrid else "auto",
                    backend=cfg_backend,
                    disabled_dtypes=disabled_dtypes,
                )
                load_kwargs.update(cfg_kw)
        if eff_cfg is not None:
            load_kwargs["config"] = eff_cfg
        if extra_from_pretrained_kwargs:
            load_kwargs.update(extra_from_pretrained_kwargs)

        if not use_hybrid:
            if model_cfg is None:
                os.environ.pop("BITLOCK_VRAM_MAX", None)
            model = AutoModelForCausalLM.from_pretrained(str(model_path), device_map=eff_dev, **load_kwargs)
            model.eval()
            base = getattr(model, "model", None) or getattr(model, "gpt_neox", None) or model
            layers = getattr(base, "layers", [])
            placement = {
                "placement_mode": "full_cuda",
                "shard_bytes": shard_bytes,
                "gpu_expert_layers": len(layers),
                "cpu_expert_layers": 0,
                "gpu_expert_bytes": sum(
                    module_tensor_bytes(layer.mlp.experts)
                    for layer in layers
                    if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts")
                ),
                "cpu_expert_bytes": 0,
            }
        else:
            if is_bitlock and model_cfg is None:
                os.environ["BITLOCK_VRAM_MAX"] = "2G"
            eff_headroom_bytes = (
                max(headroom_bytes, int(11.0 * (1024**3)))
                if (is_bitlock and not dequantize)
                else headroom_bytes
            )
            model = AutoModelForCausalLM.from_pretrained(str(model_path), device_map="cpu", **load_kwargs)
            model.eval()
            move_non_expert_backbone_to_cuda(model, device=target_cuda)
            trim_host_heap()
            torch.cuda.empty_cache()

            base = getattr(model, "model", None) or getattr(model, "gpt_neox", None) or model
            layers = getattr(base, "layers", [])
            gpu_expert_layers = 0
            cpu_expert_layers = 0
            gpu_expert_bytes = 0
            cpu_expert_bytes = 0
            keep_moving = True

            for layer in layers:
                mlp = getattr(layer, "mlp", None)
                experts = getattr(mlp, "experts", None) if mlp is not None else None
                if experts is None:
                    continue
                exp_bytes = module_tensor_bytes(experts)
                free_hip, _ = torch.cuda.mem_get_info(dev_idx)
                if keep_moving and (free_hip - exp_bytes > eff_headroom_bytes):
                    experts.to(target_cuda)
                    gpu_expert_layers += 1
                    gpu_expert_bytes += exp_bytes
                else:
                    keep_moving = False
                    cpu_expert_layers += 1
                    cpu_expert_bytes += exp_bytes
                    if (
                        (not is_bitlock or dequantize)
                        and hasattr(experts, "gate_up_proj")
                        and not experts.gate_up_proj.is_cuda
                    ):
                        experts.forward = types.MethodType(hybrid_native_experts_forward, experts)

            trim_host_heap()
            torch.cuda.empty_cache()
            leftover_cpu = [
                name
                for name, param in list(model.named_parameters()) + list(model.named_buffers())
                if param.device.type != "cuda" and ".mlp.experts." not in name
            ]
            assert not leftover_cpu, f"Expected all non-expert tensors on CUDA, found CPU tensors: {leftover_cpu[:8]}"

            placement = {
                "placement_mode": "hybrid_vram_host",
                "shard_bytes": shard_bytes,
                "gpu_expert_layers": gpu_expert_layers,
                "cpu_expert_layers": cpu_expert_layers,
                "gpu_expert_bytes": gpu_expert_bytes,
                "cpu_expert_bytes": cpu_expert_bytes,
            }

    if audit_summary:
        audit = audit_loaded_lsi4_model(
            model,
            require_lsi4_layers=require_lsi4_layers,
            require_all_vram=(not is_cpu and placement["placement_mode"] == "full_cuda"),
            forbid_plain_linear=False,
        )
        if is_cpu:
            assert int(audit["vram_planes_bytes"]) == 0, (
                f"Expected 0 GPU VRAM plane bytes on CPU backend, got {audit['vram_planes_bytes']}"
            )
            if require_lsi4_layers:
                assert int(audit["cpu_planes_bytes"]) > 0, "Expected > 0 host CPU compressed plane bytes"
        return model, {**placement, **audit}

    return model, placement


# --- Stage 4: Post-Load Compressed `uint8` Residency & Zero-Dense-Fallback Audit ---


def audit_loaded_lsi4_model(
    model: "nn.Module",
    require_lsi4_layers: bool = True,
    require_all_vram: bool = False,
    forbid_plain_linear: bool = False,
    forbid_plain_conv: bool = False,
) -> dict[str, Any]:
    """
    Inspect every submodule in `model` and verify compressed `uint8` storage invariants:
      - Every `Lsi4Linear`, `Lsi4Embedding`, and `_Lsi4ConvNdBase` (`Lsi4Conv{1d,2d,3d}`) has
        `weight is None` (`0` dense float expansion) and `lsi4_planes.dtype == torch.uint8`.
      - When `require_all_vram=True`, asserts every `lsi4_planes` buffer resides in GPU video memory.
      - When `forbid_plain_linear=True`, asserts zero unconverted `nn.Linear` modules remain.
      - When `forbid_plain_conv=True`, asserts zero unconverted `nn.Conv{1d,2d,3d}` modules remain.
      - When `require_lsi4_layers=True`, asserts at least one compressed module was instantiated.

    Used by:
      - `scripts/run_checkpoint.py:main`
      - `scripts/verify_external_checkpoint.py:run_verification`
      - `scripts/verify_model_equivalence.py:_load_lsi4_model`
    Calls:
      - `nn.Module.named_modules`, `Lsi4Linear`, `Lsi4Embedding`, `_Lsi4ConvNdBase`
    """
    import torch
    import torch.nn as nn

    from .conv import _Lsi4ConvNdBase
    from .embedding import Lsi4Embedding
    from .linear import Lsi4Linear

    lsi4_modules = 0
    conv_modules = 0
    vram_planes_bytes = 0
    cpu_planes_bytes = 0
    host_plane_b_bytes = 0
    plain_linear_names: list[str] = []
    plain_conv_names: list[str] = []

    for name, mod in model.named_modules():
        if isinstance(mod, (Lsi4Linear, Lsi4Embedding, _Lsi4ConvNdBase)):
            lsi4_modules += 1
            if isinstance(mod, _Lsi4ConvNdBase):
                conv_modules += 1
            assert getattr(mod, "weight", None) is None, (
                f"{name}: dense weight must NOT exist on {type(mod).__name__}"
            )
            assert mod.lsi4_planes is not None and mod.lsi4_planes.dtype == torch.uint8, (
                f"{name}: lsi4_planes must be uint8"
            )
            if require_all_vram:
                assert mod.lsi4_planes.is_cuda, f"{name}: lsi4_planes must reside in GPU VRAM"
            nb = int(mod.lsi4_planes.numel())
            if mod.lsi4_planes.is_cuda:
                vram_planes_bytes += nb
            else:
                cpu_planes_bytes += nb
            pb_host = getattr(mod, "_lsi4_plane_b_host", None)
            if pb_host is not None:
                host_plane_b_bytes += int(pb_host.numel())
        elif isinstance(mod, nn.Linear):
            plain_linear_names.append(name)
        elif isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            plain_conv_names.append(name)

    if require_lsi4_layers:
        assert lsi4_modules > 0, "Expected at least 1 Lsi4Linear/Lsi4Embedding/Lsi4Conv module"
    if forbid_plain_linear:
        assert not plain_linear_names, f"Unexpected unconverted nn.Linear modules: {plain_linear_names[:8]}"
    if forbid_plain_conv:
        assert not plain_conv_names, f"Unexpected unconverted nn.Conv modules: {plain_conv_names[:8]}"

    return {
        "lsi4_module_count": lsi4_modules,
        "conv_module_count": conv_modules,
        "vram_planes_bytes": vram_planes_bytes,
        "cpu_planes_bytes": cpu_planes_bytes,
        "host_plane_b_bytes": host_plane_b_bytes,
    }


__all__ = [
    "SAFETENSORS_DTYPE_ELEM_BYTES",
    "SAFETENSORS_DTYPE_TO_LSI4_CODE",
    "audit_loaded_lsi4_model",
    "hybrid_native_experts_forward",
    "load_placed_checkpoint",
    "module_tensor_bytes",
    "move_non_expert_backbone_to_cuda",
    "prepare_bitlock_model_config",
    "read_safetensors_header",
    "resolve_checkpoint_dtype",
    "resolve_config_dtype",
    "scan_safetensors_lsi4_headers",
    "total_safetensors_bytes",
    "trim_host_heap",
]
