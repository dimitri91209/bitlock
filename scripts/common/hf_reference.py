#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Stock HuggingFace `transformers` + PyTorch ROCm reference exporter (benchmark Row 1).

What this computes and why:
  For one unmodified `.safetensors` checkpoint, run stock `AutoModelForCausalLM` (zero BitLock
  modules, zero `lsi4_hf` imports, zero autoload hooks) and write a JSON reference containing:
    - the exact HF-tokenized prompt IDs (so every BitLock engine row decodes identical inputs),
    - free-running greedy tokens for those prompts (the cross-runtime parity reference),
    - `reps` independent pure post-prefill Eager and HIP-Graph (`StaticCache` + `CUDAGraph`)
      decode timings after symmetrical `>= 150 ms` GPU + PCIe steady-state warmup, TTFT / prefill
      on a fixed 128-token prompt, weight VRAM bytes, and disk bytes.
  Pre-quantized checkpoints (`GPTQ`, `NVFP4`, `FP8`, `INT8`) have no stock float-weight model, so
  their reference tokens come from the exact-`FP32` dequant oracle in
  `scripts/verify_model_equivalence.py`, and their timings use genuine native ROCm kernels
  (`torch._scaled_mm` / `torch._int_mm`) or are recorded as unsupported.

Used by:
  - `python3 scripts/verify_model_equivalence.py --export-hf-reference ...` (early `__main__` hook).
Calls:
  - `transformers.AutoModelForCausalLM`, `AutoTokenizer`, `StaticCache`,
    `common.benchmark_timer._run_symmetrical_warmup`, and (pre-quantized checkpoints only)
    `verify_model_equivalence._load_native_oracle_model` / `_build_native_rocm_bench_model`.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterator

TTFT_PROMPT_TOKENS = 128
TTFT_TEXT = (
    "The history of computing spans centuries, from mechanical calculators and punched cards to "
    "vacuum tubes, transistors, integrated circuits, and modern accelerators. Each generation "
    "traded size, power, and cost for speed, and each forced programmers to rethink how numbers "
    "are stored, moved, and combined. "
)


def _stats(samples: list[float]) -> dict[str, Any]:
    """Median / min / max of timing samples via sorting (zero float accumulation)."""
    vals = sorted(float(v) for v in samples)
    if not vals:
        return {"median": None, "min": None, "max": None, "samples": []}
    return {
        "median": vals[len(vals) // 2],
        "min": vals[0],
        "max": vals[-1],
        "samples": [float(v) for v in samples],
    }


def _is_prequant_checkpoint(src_dir: Path) -> bool:
    """Return True when `config.json` declares a quantization/compression config (pre-quantized input)."""
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    return bool(cfg.get("quantization_config") or cfg.get("compression_config")) or cfg.get(
        "lsi4_source_dtype"
    ) in ("F8_E5M2", "U8")


def _weight_bytes(model: Any) -> int:
    """Exact integer byte count of all unique parameters and buffers resident on `model`."""
    seen: set[int] = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t is None or id(t) in seen:
            continue
        seen.add(id(t))
        total += int(t.numel()) * int(t.element_size())
    return total


def _eager_decode_samples(model: Any, input_ids: Any, gen_tokens: int, reps: int) -> list[float]:
    """
    Measure `reps` pure post-prefill Eager `N = 1` greedy decode runs of `gen_tokens` steps
    after a symmetrical `>= 150 ms` GPU + PCIe steady-state warmup (zero prefill time inside
    timed decode, matching `BitLockEngineRunner.measure_decode_tok_s`).
    """
    import torch

    from common.benchmark_timer import STEADY_STATE_WARMUP_MIN_SEC, _run_symmetrical_warmup

    n_steps = max(1, int(gen_tokens))
    dev = input_ids.device
    is_cuda = (dev.type == "cuda") and torch.cuda.is_available()

    def _sync() -> None:
        if is_cuda:
            torch.cuda.synchronize(dev)

    def _full_pass() -> None:
        pre = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
        past = pre.past_key_values
        tok = pre.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for _ in range(n_steps):
            step = model(input_ids=tok, past_key_values=past, use_cache=True, logits_to_keep=1)
            past = step.past_key_values
            tok = step.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    with torch.no_grad():
        _run_symmetrical_warmup(
            step_fn=_full_pass,
            sync_fn=_sync,
            is_cuda=is_cuda,
            device=dev,
            stream=None,
            min_steps=1,
            min_warmup_sec=STEADY_STATE_WARMUP_MIN_SEC,
        )
        out: list[float] = []
        for _ in range(max(1, int(reps))):
            pre = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
            past = pre.past_key_values
            tok = pre.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            _sync()
            t0 = time.perf_counter()
            for _ in range(n_steps):
                step = model(input_ids=tok, past_key_values=past, use_cache=True, logits_to_keep=1)
                past = step.past_key_values
                tok = step.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            _sync()
            out.append(float(n_steps) / max(1e-9, time.perf_counter() - t0))
    return out


def _graphed_decode_samples(model: Any, input_ids: Any, gen_tokens: int, reps: int) -> list[float]:
    """
    Capture one `StaticCache` + `torch.cuda.CUDAGraph` single-token decode graph (zero `lsi4_hf`
    imports), run a symmetrical `>= 150 ms` GPU + PCIe warmup, and return `reps` pure post-prefill
    graphed decode throughput samples (`tok/s`).
    """
    import torch
    from transformers.cache_utils import StaticCache

    from common.benchmark_timer import STEADY_STATE_WARMUP_MIN_SEC, _run_symmetrical_warmup

    n_steps = max(1, int(gen_tokens))
    dev = input_ids.device
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("HIP/CUDA device required for CUDAGraph decode benchmark.")

    prompt_len = int(input_ids.shape[1])
    max_cache_len = prompt_len + n_steps + 8
    past_key_values = StaticCache(config=model.config, max_cache_len=max_cache_len)

    capture_stream = torch.cuda.Stream(device=dev)
    caller_stream = torch.cuda.current_stream(dev)
    capture_stream.wait_stream(caller_stream)

    with torch.no_grad(), torch.cuda.stream(capture_stream):
        tok_buf = torch.zeros((1, 1), dtype=torch.long, device=dev)
        warmup_out = None
        for _ in range(2):
            warmup_out = model(
                input_ids=tok_buf,
                past_key_values=past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
        past_key_values.reset()
        logits_buf = torch.empty_like(warmup_out.logits[:, -1, :])
    capture_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.no_grad():
        with torch.cuda.graph(graph, stream=capture_stream):
            step_out = model(
                input_ids=tok_buf,
                past_key_values=past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
            logits_buf.copy_(step_out.logits[:, -1, :])
            tok_buf.copy_(logits_buf.argmax(dim=-1, keepdim=True))
        with torch.cuda.stream(capture_stream):
            past_key_values.reset()
    capture_stream.synchronize()

    def _prefill_and_replay() -> None:
        with torch.no_grad(), torch.cuda.stream(capture_stream):
            past_key_values.reset()
            pre = model(
                input_ids=input_ids,
                past_key_values=past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
            tok_buf.copy_(pre.logits[:, -1, :].argmax(dim=-1, keepdim=True))
            for _ in range(n_steps):
                graph.replay()

    _run_symmetrical_warmup(
        step_fn=_prefill_and_replay,
        sync_fn=capture_stream.synchronize,
        is_cuda=True,
        device=dev,
        stream=capture_stream,
        min_steps=1,
        min_warmup_sec=STEADY_STATE_WARMUP_MIN_SEC,
    )

    out: list[float] = []
    for _ in range(max(1, int(reps))):
        with torch.no_grad(), torch.cuda.stream(capture_stream):
            past_key_values.reset()
            pre = model(
                input_ids=input_ids,
                past_key_values=past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
            tok_buf.copy_(pre.logits[:, -1, :].argmax(dim=-1, keepdim=True))
        capture_stream.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), torch.cuda.stream(capture_stream):
            for _ in range(n_steps):
                graph.replay()
        capture_stream.synchronize()
        out.append(float(n_steps) / max(1e-9, time.perf_counter() - t0))
    caller_stream.wait_stream(capture_stream)
    return out


def _ttft_samples(model: Any, input_ids: Any, reps: int) -> list[float]:
    """Prefill-to-first-token latency in ms: one full forward over the 128-token prompt plus greedy argmax."""
    import torch

    with torch.no_grad():
        model(input_ids, use_cache=True, logits_to_keep=1).logits[0, -1].argmax()
        torch.cuda.synchronize()
        out: list[float] = []
        for _ in range(max(1, int(reps))):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(input_ids, use_cache=True, logits_to_keep=1).logits[0, -1].argmax().item()
            torch.cuda.synchronize()
            out.append((time.perf_counter() - t0) * 1000.0)
    return out


@contextlib.contextmanager
def _fp32_blas_env_guard(src_dir: Path) -> Iterator[dict[str, str]]:
    """
    For `FP32` checkpoints only, route PyTorch ROCm `FP32` GEMM to `rocBLAS`'s native `f32_r`
    Tensile `SB` VALU kernels (`TORCH_BLAS_PREFER_HIPBLASLT=0 ROCBLAS_USE_HIPBLASLT=0`), restoring
    the caller's `os.environ` on exit so `BF16`/`FP16` runs in the same process are unaffected.

    Why: on `gfx1201` with TheRock `rocm10.2.0a20260924`, `hipBLASLt` fails `FP32` GEMM with
    `HIPBLAS_STATUS_NOT_SUPPORTED` (~14 ms host fallback penalty per call). `rocBLAS` dispatches
    true 24-bit `IEEE-754 FP32` VALU (`Cijk_..._SB_...`) at ~0.17 ms/call (~38 tok/s on TinyLlama-1.1B).
    Must execute before `torch` is imported when run in a fresh process.
    """
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    dtype = str(cfg.get("torch_dtype") or cfg.get("dtype") or "")
    applied: dict[str, str] = {}
    prior: dict[str, str | None] = {}
    keys = ("TORCH_BLAS_PREFER_HIPBLASLT", "ROCBLAS_USE_HIPBLASLT")
    if dtype in ("float32", "torch.float32"):
        if "torch" in sys.modules and not all(os.environ.get(k) == "0" for k in keys):
            print(
                "[HF REF] WARNING: torch already imported; FP32 BLAS routing vars must be set in the launching "
                "environment (TORCH_BLAS_PREFER_HIPBLASLT=0 ROCBLAS_USE_HIPBLASLT=0) to take effect.",
                flush=True,
            )
        for k in keys:
            prior[k] = os.environ.get(k)
            if k not in os.environ:
                os.environ[k] = "0"
            applied[k] = os.environ[k]
    try:
        yield applied
    finally:
        for k, old in prior.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def export_hf_reference(
    src_dir: Path,
    model_key: str,
    out_dir: Path,
    prompts: tuple[str, ...],
    max_new_tokens: int = 64,
    reps: int = 5,
    bench_tokens: int = 32,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run stock HF on `src_dir` and write `<out_dir>/<model_key>.json` (see module docstring)."""
    with _fp32_blas_env_guard(src_dir) as blas_env:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from common.benchmark_timer import DEFAULT_BENCHMARK_PROMPT

        tok = AutoTokenizer.from_pretrained(str(src_dir), local_files_only=True)
        prequant = _is_prequant_checkpoint(src_dir)
        if prequant:
            import verify_model_equivalence as vme

            model, dt = vme._load_native_oracle_model(src_dir, model_key, device=device)
            reference_kind = "fp32_dequant_oracle_in_hf"
        else:
            model = AutoModelForCausalLM.from_pretrained(
                str(src_dir), dtype="auto", device_map=device, local_files_only=True
            )
            model.eval()
            dt = next(model.parameters()).dtype
            reference_kind = "stock_hf"

        # Guarantee zero `lsi4_hf` / BitLock module contamination on stock-HF exports.
        if not prequant:
            assert "lsi4_hf" not in sys.modules, "lsi4_hf must not be imported during stock HF reference export"

        prompt_ids = [list(map(int, tok(p)["input_ids"])) for p in prompts]
        long_ids = list(map(int, tok(TTFT_TEXT * 8)["input_ids"]))[:TTFT_PROMPT_TOKENS]
        bench_ids = list(map(int, tok(DEFAULT_BENCHMARK_PROMPT)["input_ids"]))
        eos = tok.eos_token_id
        tokens: list[list[int]] = []
        with torch.no_grad():
            for ids in prompt_ids:
                inp = torch.tensor([ids], device=device)
                g = model.generate(
                    inp,
                    attention_mask=torch.ones_like(inp),
                    max_new_tokens=max_new_tokens,
                    max_length=None,
                    do_sample=False,
                    repetition_penalty=1.0,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=int(eos) if eos is not None else None,
                )
                tokens.append([int(x) for x in g[0, len(ids) :].tolist()])

        timing_mode = "pytorch_rocm_rocblas_fp32" if blas_env else "pytorch_rocm_hipblaslt"
        bench_model = model
        if prequant:
            del model
            gc.collect()
            torch.cuda.empty_cache()
            bench_model, timing_mode = vme._build_native_rocm_bench_model(src_dir, model_key, device=device)

        rec: dict[str, Any] = {
            "model": model_key,
            "reference_kind": reference_kind,
            "timing_mode": timing_mode,
            "blas_env": blas_env,
            "dtype": str(dt).replace("torch.", ""),
            "torch_version": torch.__version__,
            "max_new_tokens": max_new_tokens,
            "prompt_ids": prompt_ids,
            "tokens": tokens,
            "ttft_prompt_ids": long_ids,
            "bench_prompt_ids": bench_ids,
            "bench_tokens": bench_tokens,
            "reps": reps,
            "disk_bytes": sum(int(p.stat().st_size) for p in sorted(src_dir.glob("*.safetensors"))),
            "weight_vram_bytes": None,
            "decode_eager": _stats([]),
            "decode_graph": _stats([]),
            "graph_error": None,
            "ttft_ms": _stats([]),
            "prefill_tok_s_median": None,
        }
        if bench_model is not None:
            rec["weight_vram_bytes"] = _weight_bytes(bench_model)
            b_inp = torch.tensor([bench_ids], device=device)
            with torch.no_grad():
                rec["decode_eager"] = _stats(_eager_decode_samples(bench_model, b_inp, bench_tokens, reps))
                try:
                    rec["decode_graph"] = _stats(_graphed_decode_samples(bench_model, b_inp, bench_tokens, reps))
                except Exception as exc:  # noqa: BLE001 - e.g. OLMoE host sync blocks CUDAGraph capture
                    rec["graph_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                ttft = _stats(_ttft_samples(bench_model, torch.tensor([long_ids], device=device), reps))
                rec["ttft_ms"] = ttft
                rec["prefill_tok_s_median"] = (
                    float(len(long_ids)) * 1000.0 / ttft["median"] if ttft["median"] else None
                )
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{model_key}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(
            f"[HF REF] {model_key}: kind={reference_kind} timing={timing_mode} "
            f"eager={rec['decode_eager']['median']} graph={rec['decode_graph']['median']} "
            f"ttft_ms={rec['ttft_ms']['median']} graph_error={rec['graph_error']}",
            flush=True,
        )
        return rec


def main(argv: list[str]) -> None:
    """CLI: `--export-hf-reference --model-dir DIR --model-key KEY --out-dir DIR [--reps 5] [--max-new-tokens 64]`."""
    from common.engine_runner_cli import ENGINE_DEFAULT_PROMPTS

    p = argparse.ArgumentParser(description="Export stock HF reference tokens and timings (benchmark Row 1)")
    p.add_argument("--export-hf-reference", action="store_true")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--model-key", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--bench-tokens", type=int, default=32)
    args, _ = p.parse_known_args(argv)
    export_hf_reference(
        Path(args.model_dir),
        args.model_key,
        Path(args.out_dir),
        ENGINE_DEFAULT_PROMPTS,
        max_new_tokens=args.max_new_tokens,
        reps=args.reps,
        bench_tokens=args.bench_tokens,
    )
