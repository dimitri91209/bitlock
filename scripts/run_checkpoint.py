#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Run a quantized BitLock (`lsi4`) dense or Mixture-of-Experts checkpoint directly in HuggingFace
Transformers with compressed `uint8` graphics-processor video-memory weights (`0` dense weight
decompression, cached `Lsi4MoeExpertsPlan` execution, lossless router gates, and `1D` `BF16` norms).

Examples:
  python3 scripts/run_checkpoint.py --config bitlock.yaml --prompt "What is 17 + 25?"
  python3 scripts/run_checkpoint.py --model ./models/tinyllama-bitlock --mem-max 60G

Chronological execution order in this script:
  1. Set offline HuggingFace / bytecode-free environment defaults and prepend `./scripts`,
     `./integrations`, and `./integrations/python_autoload` to `sys.path`.
  2. Import shared `bitlock.yaml` parser (`load_bitlock_yaml`), CLI flag normalizer
     (`collect_cli_quantize_flags`), runtime option resolvers (`apply_runtime_env_defaults`,
     `first_env_value`, `MEM_MAX_ENV_KEYS`), and checkpoint loader/auditor helpers
     (`prepare_bitlock_model_config`, `load_placed_checkpoint`, `audit_loaded_lsi4_model`).
  3. `_resolve_input_device` and `prebuild_c_abi_model_moe_plans`: resolve the active prompt device
     and verify native C-ABI `Lsi4MoeExpertsPlan` precompilation.
  4. `main()`: parses command-line flags, merges `bitlock.yaml` and environment budgets, loads the
     checkpoint into `AutoModelForCausalLM` via `load_placed_checkpoint`, prebuilds
     `BitLockMoeExperts` plans, audits compressed `uint8` residency + router gates + `1D` `BF16`
     norms, runs deterministic greedy generation, and prints token identifiers and decoded text.

Used by:
  - Direct command-line execution (`python3 scripts/run_checkpoint.py ...`) and verification smoke gates.
Calls:
  - `scripts/common/cli_runner.py` (`collect_cli_quantize_flags`)
  - `integrations/lsi4_hf/yaml_config.py` (`load_bitlock_yaml`)
  - `integrations/lsi4_hf/options.py` (`MEM_MAX_ENV_KEYS`, `apply_runtime_env_defaults`, `backend_pref_code`, `first_env_value`)
  - `integrations/lsi4_hf/checkpoint_loader.py` (`audit_loaded_lsi4_model`, `load_placed_checkpoint`,
    `prepare_bitlock_model_config`)
  - `integrations/lsi4_hf/abi.py` (`Lsi4RuntimeOpts`, `get_lib`, `model_prebuild_moe_plans`)
  - `integrations/bitlock/__init__.py` (`BitLockMoeExperts`, `prebuild_model_moe_plans`, `register_bitlock`)
  - `transformers.{AutoModelForCausalLM, AutoTokenizer}`
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPTS_DIR.parent
INTEGRATIONS_DIR = ROOT_DIR / "integrations"
AUTOLOAD_DIR = INTEGRATIONS_DIR / "python_autoload"
for _p in (str(SCRIPTS_DIR), str(INTEGRATIONS_DIR), str(AUTOLOAD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.cli_runner import collect_cli_quantize_flags
from lsi4_hf.abi import Lsi4RuntimeOpts, get_lib, model_prebuild_moe_plans
from lsi4_hf.checkpoint_loader import (
    audit_loaded_lsi4_model,
    load_placed_checkpoint,
    prepare_bitlock_model_config,
)
from lsi4_hf.options import (
    MEM_MAX_ENV_KEYS,
    apply_runtime_env_defaults,
    backend_pref_code,
    first_env_value,
    parse_size_bytes,
)
from lsi4_hf.yaml_config import load_bitlock_yaml


def _resolve_input_device(model: Any) -> Any:
    """
    Resolve the active embedding / prompt device (handling hybrid GPU + host-RAM MoE placement).

    Used by:
      - `main` in this script.
    Calls:
      - `model.get_input_embeddings` (`0` external library calls).
    """
    get_in_emb = getattr(model, "get_input_embeddings", None)
    if callable(get_in_emb):
        emb = get_in_emb()
        if emb is not None:
            planes = getattr(emb, "lsi4_planes", None)
            if planes is not None and planes.device.type != "meta":
                return planes.device
            weight = getattr(emb, "weight", None)
            if weight is not None and weight.device.type != "meta":
                return weight.device
    return model.device


def prebuild_c_abi_model_moe_plans(
    model_path: Path | str,
    backend: str = "auto",
    max_memory: str = "auto",
    vram_max: str = "auto",
) -> int:
    """
    Open `model_path` via `lsi4_model_open`, invoke `lsi4_model_prebuild_moe_plans` to verify
    C-ABI Mixture-of-Experts layer plan compilation, close the handle, and return the plan count.

    Used by:
      - `main` in this script (when `--c-abi-prebuild-moe` is passed).
    Calls:
      - `get_lib`, `backend_pref_code`, `parse_size_bytes`, `model_prebuild_moe_plans`,
        `liblsi4.so` (`lsi4_runtime_opts_default`, `lsi4_model_open`, `lsi4_model_close`)
    """
    lib = get_lib()
    opts = Lsi4RuntimeOpts()
    lib.lib.lsi4_runtime_opts_default(ctypes.byref(opts))
    opts.size_bytes = ctypes.sizeof(Lsi4RuntimeOpts)
    opts.backend_pref = backend_pref_code(backend)
    opts.honor_env = 1
    opts.accuracy_mode = 1
    opts.flags = 0b11
    opts.vram_max_bytes = parse_size_bytes(vram_max)
    opts.mem_max_bytes = parse_size_bytes(max_memory)

    out_model = ctypes.c_void_p(0)
    rc = lib.lib.lsi4_model_open(str(model_path).encode("utf-8"), ctypes.byref(opts), ctypes.byref(out_model))
    if rc != 0 or not out_model.value:
        raise RuntimeError(f"lsi4_model_open({model_path}) failed (rc={rc}): {lib.last_error()}")
    try:
        return model_prebuild_moe_plans(out_model, lib=lib)
    finally:
        lib.lib.lsi4_model_close(out_model)


def main() -> int:
    """
    Parse command-line and optional `bitlock.yaml` settings, load the quantized checkpoint with
    compressed `uint8` weights, prebuild cached `BitLockMoeExperts` plans, and run greedy generation.

    Used by:
      - `__main__` command-line entrypoint (`python3 scripts/run_checkpoint.py`).
    Calls:
      - `load_bitlock_yaml`, `collect_cli_quantize_flags`, `apply_runtime_env_defaults`,
        `prebuild_c_abi_model_moe_plans`, `register_bitlock`, `prepare_bitlock_model_config`,
        `AutoTokenizer.from_pretrained`, `load_placed_checkpoint`, `audit_loaded_lsi4_model`,
        `prebuild_model_moe_plans`, `_resolve_input_device`, `model.generate`
    """
    parser = argparse.ArgumentParser(description="Run a quantized BitLock checkpoint with greedy generation")
    parser.add_argument("--config", "-c", default=None, help="Path to bitlock.yaml")
    parser.add_argument("--model", "-m", default=None, help="Path to quantized checkpoint directory (overrides yaml `output`)")
    parser.add_argument("--prompt", "-p", default="Explain how evaporation drives the water cycle in one sentence:", help="Prompt text")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Maximum new tokens to generate")
    parser.add_argument("--max-memory", "--mem-max", dest="max_memory", default=None, help="Host RAM budget (e.g. 256M, 4G, 60G, auto)")
    parser.add_argument("--vram-max", default=None, help="VRAM budget (e.g. 8G, auto)")
    parser.add_argument("--backend", default=None, choices=["auto", "hip", "vulkan", "cpu"], help="Execution backend")
    parser.add_argument("--device", default="auto", help="Torch device (cuda, cpu, or auto)")
    parser.add_argument("--disable-dtypes", default=None, help="Comma-separated runtime disabled dtypes")
    parser.add_argument("--enable-dtypes", default=None, help="Comma-separated runtime enabled dtypes")
    parser.add_argument("--fp4", default=None, help="Explicit FP4 override (true or false)")
    parser.add_argument("--enable-fp4", action="store_true", help="Explicitly enable FP4 output planes")
    parser.add_argument(
        "--c-abi-prebuild-moe",
        action="store_true",
        help="Also verify C-ABI lsi4_model_prebuild_moe_plans on the checkpoint before generation",
    )
    parser.add_argument(
        "--hip-graph",
        action="store_true",
        help="Capture StaticCache single-token decode into a RDNA 4 HIP/CUDA graph and report tok/s",
    )
    args = parser.parse_args()

    yaml_cfg: dict = {}
    if args.config:
        yaml_cfg = load_bitlock_yaml(Path(args.config))

    rocm_path = yaml_cfg.get("rocm_path", "")
    if rocm_path and not os.environ.get("ROCM_PATH"):
        os.environ["ROCM_PATH"] = rocm_path

    model_dir = args.model or yaml_cfg.get("output") or yaml_cfg.get("input")
    if not model_dir:
        parser.error("Provide --model <dir> or --config <bitlock.yaml> with `output` set.")

    model_path = Path(model_dir)
    if not model_path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {model_path}")

    max_memory = (
        args.max_memory
        or yaml_cfg.get("max_memory")
        or yaml_cfg.get("mem_max")
        or first_env_value(MEM_MAX_ENV_KEYS)
        or "auto"
    )
    vram_max = args.vram_max or yaml_cfg.get("vram_max") or "auto"
    backend = args.backend or yaml_cfg.get("backend") or "auto"
    _, enabled_list, disabled_list = collect_cli_quantize_flags(args, yaml_cfg=yaml_cfg)

    apply_runtime_env_defaults(
        max_memory=max_memory,
        vram_max=vram_max,
        backend=backend,
        disabled_dtypes=disabled_list,
        enabled_dtypes=enabled_list or None,
    )

    if args.c_abi_prebuild_moe:
        c_abi_plans = prebuild_c_abi_model_moe_plans(
            model_path=model_path,
            backend=backend,
            max_memory=max_memory,
            vram_max=vram_max,
        )
        print(f"C-ABI prebuilt MoE plans: {c_abi_plans}")

    import time
    import torch
    from bitlock import (
        BitLockMoeExperts,
        prebuild_all_lsi4_gpu_plans,
        prebuild_model_moe_plans,
        register_bitlock,
    )
    from common.benchmark_timer import graphed_greedy_generate, measure_graphed_decode_tok_s
    from transformers import AutoTokenizer

    register_bitlock()
    if backend == "cpu":
        dev = "cpu"
    else:
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    model_cfg, load_kwargs = prepare_bitlock_model_config(
        model_path=model_path,
        max_memory=max_memory,
        vram_max=vram_max,
        backend=backend,
        disabled_dtypes=disabled_list,
    )

    tok = AutoTokenizer.from_pretrained(str(model_path))
    model, _ = load_placed_checkpoint(
        model_path,
        dt="auto",
        is_bitlock=True,
        mem_max=max_memory,
        backend=backend,
        model_cfg=model_cfg,
        extra_from_pretrained_kwargs=load_kwargs,
        device=dev,
    )

    audit_info = audit_loaded_lsi4_model(model, require_lsi4_layers=True)
    moe_info = prebuild_all_lsi4_gpu_plans(model) if args.hip_graph else prebuild_model_moe_plans(model)
    bitlock_layers = int(audit_info["lsi4_module_count"])
    moe_count = sum(1 for _, m in model.named_modules() if isinstance(m, BitLockMoeExperts))

    input_dev = _resolve_input_device(model)
    inp = tok(args.prompt, return_tensors="pt").to(input_dev)
    decode_tok_s: float | None = None
    if args.hip_graph:
        if input_dev.type != "cuda":
            raise RuntimeError("--hip-graph requires a CUDA/HIP device.")
        eos_id = getattr(model.generation_config, "eos_token_id", None)
        if isinstance(eos_id, (list, tuple)):
            eos_id = eos_id[0] if eos_id else None
        if eos_id is None:
            eos_id = tok.eos_token_id
        t_g0 = time.perf_counter()
        out = graphed_greedy_generate(
            model,
            inp["input_ids"],
            max_new_tokens=args.max_new_tokens,
            eos_token_id=eos_id,
        )
        t_elapsed = max(1e-9, time.perf_counter() - t_g0)
        n_gen = max(1, int(out.shape[1] - inp["input_ids"].shape[1]))
        decode_tok_s = measure_graphed_decode_tok_s(
            model,
            inp["input_ids"],
            gen_tokens=min(32, max(1, int(args.max_new_tokens))),
        )
        _ = (t_elapsed, n_gen)
    else:
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                top_k=None,
            )
    gen_ids = out[0][inp["input_ids"].shape[1] :].tolist()
    text = tok.decode(gen_ids, skip_special_tokens=True)
    print(f"Model: {model_path}")
    print(
        f"BitLock compressed layers: {bitlock_layers} | BitLockMoeExperts={moe_count} "
        f"(prebuilt={moe_info['prebuilt_moe_plans']}, router_gates={moe_info['router_gates']}, "
        f"norm_1d={moe_info['norm_1d_layers']}) | max_memory={max_memory} | backend={backend} | device={input_dev}"
    )
    if decode_tok_s is not None:
        print(f"HIP-Graph Decode Throughput: {decode_tok_s:.2f} tok/s")
    print(f"Prompt: {args.prompt!r}")
    print(f"Generated token IDs ({len(gen_ids)}): {gen_ids}")
    print(f"Output: {text}")
    return 0


__all__ = [
    "load_bitlock_yaml",
    "main",
    "prebuild_c_abi_model_moe_plans",
]

if __name__ == "__main__":
    raise SystemExit(main())
