#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Download pretrained HuggingFace causal language-model checkpoints into `test_models/` and
construct deterministic base-data-type variants (`float16`, `float32`, `float64`, `float8_e5m2`,
and `uint8`) for offline quantization and runtime equivalence testing.

Quarantine guarantee: `HF_HOME` and `HF_HUB_CACHE` are confined inside `test_models/.hf_cache`
before importing `huggingface_hub`, `transformers`, or `safetensors` so user home caches are
never touched.

Chronological execution order in this script:
  1. Isolate HuggingFace cache environment variables inside `test_models/.hf_cache` and define
     `HF_REPOS`, `DERIVED_VARIANTS`, and `SIDE_FILES`.
  2. Stage 1 — Repository download (`download_repo`): fetches `.safetensors` + tokenizer/config
     files from HuggingFace Hub into `test_models/<name>`.
  3. Stage 2 — Deterministic variant derivation (`_copy_side_files`, `_is_linear_weight`,
     `build_derived_variant`): converts `qwen3_0_6b_bf16` into exact `float16`, `float32`,
     `float64`, scaled `float8_e5m2`, and asymmetric `uint8` checkpoints.
  4. Stage 3 — Command-line entrypoint (`main`): runs Stage 1 downloads followed by Stage 2
     derivations and optional cache cleanup.

Used by:
  - One-time local test-model setup (`python3 scripts/fetch_test_models.py`) prior to running
    `scripts/run_canonical_benchmark.py`.
Calls:
  - `huggingface_hub.snapshot_download`
  - `safetensors.torch.{load_file, save_file}`
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
TEST_MODELS_DIR = ROOT_DIR / "test_models"
HF_CACHE_DIR = TEST_MODELS_DIR / ".hf_cache"

# Isolate HuggingFace Hub caches inside `test_models/.hf_cache` BEFORE importing Hub / PyTorch libraries.
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["HF_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

HF_REPOS: dict[str, str] = {
    "qwen3_0_6b_bf16": "Qwen/Qwen3-0.6B",
    "qwen3_4b_bf16": "Qwen/Qwen3-4B",
    "qwen3_4b_fp8": "Qwen/Qwen3-4B-FP8",
    "qwen2_5_3b_w8a8_i8": "RedHatAI/Qwen2.5-3B-Instruct-quantized.w8a8",
    "qwen2_5_3b_gptq_int4": "Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4",
    "qwen3_8b_nvfp4": "nvidia/Qwen3-8B-NVFP4",
}

DERIVED_VARIANTS: list[str] = [
    "qwen3_0_6b_fp16",
    "qwen3_0_6b_fp32",
    "qwen3_0_6b_f64",
    "qwen3_0_6b_f8_e5m2",
    "qwen3_0_6b_u8",
]

SIDE_FILES: list[str] = [
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
]


# --- Stage 1: HuggingFace Repository Download ---


def download_repo(name: str, repo_id: str, force: bool = False) -> Path:
    """
    Download `.safetensors`, `config.json`, and tokenizer files for `repo_id` into
    `test_models/<name>` (skipping legacy `.bin`/`.pt`/`.onnx` formats).

    Used by:
      - `main` in this script.
    Calls:
      - `huggingface_hub.snapshot_download`
    """
    out_dir = TEST_MODELS_DIR / name
    if out_dir.exists() and any(out_dir.glob("*.safetensors")) and not force:
        print(f"[fetch] {name}: already present at {out_dir}")
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[fetch] Downloading {repo_id} -> {out_dir} ...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(out_dir),
        cache_dir=str(HF_CACHE_DIR / "hub"),
        ignore_patterns=["*.bin", "*.pt", "*.pth", "*.msgpack", "*.h5", "*.onnx"],
    )
    local_hf_cache = out_dir / ".cache"
    if local_hf_cache.exists():
        shutil.rmtree(local_hf_cache)
    print(f"[fetch] Completed {name} ({repo_id})")
    return out_dir


# --- Stage 2: Deterministic Base-Data-Type Variant Construction ---


def _copy_side_files(src_dir: Path, dst_dir: Path) -> None:
    """
    Copy tokenizer, vocabulary, and generation configuration files from `src_dir` into `dst_dir`.

    Used by:
      - `build_derived_variant` in this script.
    Calls:
      - `shutil.copy2`
    """
    for fname in SIDE_FILES:
        src = src_dir / fname
        if src.exists():
            shutil.copy2(src, dst_dir / fname)


def _is_linear_weight(name: str, tensor: torch.Tensor) -> bool:
    """
    Return `True` for two-dimensional attention and feed-forward `.weight` matrices while keeping
    token embeddings (`embed_tokens`) and output heads (`lm_head.weight`) in native floating point.

    Used by:
      - `build_derived_variant` when building `qwen3_0_6b_f8_e5m2` and `qwen3_0_6b_u8`.
    Calls:
      - Pure Python string matching and `tensor.ndim`.
    """
    if tensor.ndim != 2 or not name.endswith(".weight"):
        return False
    if "embed_tokens" in name or name == "lm_head.weight":
        return False
    return (
        ".self_attn." in name
        or ".mlp." in name
        or ".attn." in name
    )


def build_derived_variant(base_dir: Path, variant: str, force: bool = False) -> Path:
    """
    Construct a deterministic `float16`, `float32`, `float64`, row-scaled `float8_e5m2`, or
    row-scaled asymmetric `uint8` (`weight_scale` + `qzeros`) checkpoint inside `test_models/<variant>`
    from `base_dir` (`qwen3_0_6b_bf16`).

    Used by:
      - `main` in this script.
    Calls:
      - `_copy_side_files`, `_is_linear_weight`, `safetensors.torch.{load_file, save_file}`
    """
    out_dir = TEST_MODELS_DIR / variant
    st_out = out_dir / "model.safetensors"
    if st_out.exists() and (out_dir / "config.json").exists() and not force:
        print(f"[derive] {variant}: already present at {out_dir}")
        return out_dir

    base_st = base_dir / "model.safetensors"
    if not base_st.exists():
        raise FileNotFoundError(f"Base checkpoint missing: {base_st}")

    out_dir.mkdir(parents=True, exist_ok=True)
    _copy_side_files(base_dir, out_dir)

    with open(base_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    tensors = load_file(str(base_st), device="cpu")
    out_tensors: dict[str, torch.Tensor] = {}

    if variant in ("qwen3_0_6b_fp16", "qwen3_0_6b_fp32", "qwen3_0_6b_f64"):
        dtype_map = {
            "qwen3_0_6b_fp16": (torch.float16, "float16"),
            "qwen3_0_6b_fp32": (torch.float32, "float32"),
            "qwen3_0_6b_f64": (torch.float64, "float64"),
        }
        target_dtype, dtype_str = dtype_map[variant]
        for k, t in tensors.items():
            out_tensors[k] = t.to(dtype=target_dtype).contiguous() if t.is_floating_point() else t.contiguous()
        cfg["dtype"] = dtype_str
        cfg["torch_dtype"] = dtype_str
        cfg["bitlock_source_dtype"] = dtype_str

    elif variant == "qwen3_0_6b_f8_e5m2":
        for k, t in tensors.items():
            if _is_linear_weight(k, t):
                tf = t.to(torch.float32)
                amax = tf.abs().amax(dim=-1, keepdim=True)
                # Normalize row magnitudes into [0, 16.0] within the normal exponent band of 8-bit E5M2 float.
                scale = (amax / 16.0).clamp(min=1e-12)
                q = (tf / scale).to(torch.float8_e5m2).contiguous()
                prefix = k[: -len(".weight")]
                out_tensors[k] = q
                out_tensors[f"{prefix}.weight_scale"] = scale.to(torch.float32).contiguous()
            else:
                out_tensors[k] = t.contiguous()
        cfg["bitlock_source_dtype"] = "F8_E5M2"

    elif variant == "qwen3_0_6b_u8":
        for k, t in tensors.items():
            if _is_linear_weight(k, t):
                tf = t.to(torch.float32)
                w_min = tf.amin(dim=-1, keepdim=True)
                w_max = tf.amax(dim=-1, keepdim=True)
                scale = ((w_max - w_min) / 255.0).clamp(min=1e-12)
                zp = ((-w_min) / scale).round().clamp(0, 255).to(torch.uint8)
                q = ((tf / scale) + zp.to(torch.float32)).round().clamp(0, 255).to(torch.uint8).contiguous()
                prefix = k[: -len(".weight")]
                out_tensors[k] = q
                out_tensors[f"{prefix}.weight_scale"] = scale.to(torch.float32).contiguous()
                out_tensors[f"{prefix}.qzeros"] = zp.contiguous()
            else:
                out_tensors[k] = t.contiguous()
        cfg["bitlock_source_dtype"] = "U8"

    else:
        raise ValueError(f"Unknown derived variant: {variant}")

    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")

    print(f"[derive] Writing {st_out} ({len(out_tensors)} tensors)...")
    save_file(out_tensors, str(st_out), metadata={"format": "pt", "bitlock_variant": variant})
    size_mb = st_out.stat().st_size / (1024 * 1024)
    print(f"[derive] Built {variant}: {size_mb:.1f} MiB")
    return out_dir


# --- Stage 3: Command-Line Orchestrator ---


def main() -> None:
    """
    Parse `--only`, `--force`, and `--cleanup-cache` options and prepare requested `test_models/`.

    Used by:
      - `__main__` command-line entrypoint (`python3 scripts/fetch_test_models.py`).
    Calls:
      - `argparse.ArgumentParser.parse_args`, `download_repo`, `build_derived_variant`, `shutil.rmtree`
    """
    parser = argparse.ArgumentParser(description="Fetch real HF test models and build deterministic base-dtype variants.")
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        help="Comma-separated list of model keys to prepare (or 'all', '0.6b', 'hf').",
    )
    parser.add_argument("--force", action="store_true", help="Re-download or rebuild existing models.")
    parser.add_argument("--cleanup-cache", action="store_true", help="Remove test_models/.hf_cache after download.")
    args = parser.parse_args()

    TEST_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    all_keys = list(HF_REPOS.keys()) + DERIVED_VARIANTS

    if args.only == "all":
        selected = all_keys
    elif args.only == "0.6b":
        selected = ["qwen3_0_6b_bf16"] + DERIVED_VARIANTS
    elif args.only == "hf":
        selected = list(HF_REPOS.keys())
    else:
        selected = [s.strip() for s in args.only.split(",") if s.strip()]
        for s in selected:
            if s not in all_keys:
                raise SystemExit(f"Unknown model key '{s}'. Valid keys: {all_keys}")

    if any(k in DERIVED_VARIANTS for k in selected) and "qwen3_0_6b_bf16" not in selected:
        selected = ["qwen3_0_6b_bf16"] + selected

    for key in selected:
        if key in HF_REPOS:
            download_repo(key, HF_REPOS[key], force=args.force)

    base_06b = TEST_MODELS_DIR / "qwen3_0_6b_bf16"
    for key in selected:
        if key in DERIVED_VARIANTS:
            build_derived_variant(base_06b, key, force=args.force)

    if args.cleanup_cache and HF_CACHE_DIR.exists():
        shutil.rmtree(HF_CACHE_DIR)
        print(f"[fetch] Cleaned {HF_CACHE_DIR}")


if __name__ == "__main__":
    main()
