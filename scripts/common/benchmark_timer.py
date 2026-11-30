# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Shared autoregressive decode tokens-per-second benchmark timer (`measure_decode_tok_s`) and
JSON report latency/speedup aggregator (`extract_timing_and_speedup_summary`).

Chronological execution order in this module:
  1. `DEFAULT_BENCHMARK_PROMPT` and `STEADY_STATE_WARMUP_MIN_SEC`: canonical decode prompt and
     minimum `150 ms` GPU + PCIe SMU clock warmup threshold.
  2. `_run_symmetrical_warmup`: shared GPU + PCIe steady-state warmup loop executed identically
     before timing both native `.safetensors` and BitLock runs across Eager and HIP-Graph paths.
  3. `_build_static_decode_graph`, `_run_graphed_steps`, `graphed_greedy_generate`, and
     `measure_graphed_decode_tok_s`: HIP-Graph (`StaticCache` + `torch.cuda.CUDAGraph`) capture,
     symmetrical `>= 150 ms` warmup, and median decode throughput measurement.
  4. `measure_decode_tok_s`: prebuilds GPU execution plans when CUDA/HIP is active, runs the
     identical `>= 150 ms` GPU + PCIe warmup, measures wall-clock duration across `iters` greedy
     decode runs of `gen_tokens` steps, and returns median tokens per second.
  5. `extract_timing_and_speedup_summary`: traverses nested benchmark JSON dictionaries to collect
     `*_ms` millisecond latencies and compute speedups relative to native 16-bit brain-float
     (`Native BF16`) matrix-matrix and matrix-vector baselines.

Used by:
  - `scripts/verify_model_equivalence.py` (`verify_one_case`)
  - `scripts/verify_external_checkpoint.py` (`run_verification`)
  - `engine/run_benchmarks.py` (`run_cpu_benchmark`, `run_gpu_verification`)
Calls:
  - `time.perf_counter` and lazily imported `torch.cuda.synchronize` / `model.generate`
    (so pure-stdlib callers such as `engine/run_benchmarks.py` need not import PyTorch).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_BENCHMARK_PROMPT = "Explain how evaporation drives the water cycle in one sentence:"
STEADY_STATE_WARMUP_MIN_SEC = 0.150


def _run_symmetrical_warmup(
    step_fn: Any,
    sync_fn: Any,
    is_cuda: bool,
    device: Any = None,
    stream: Any = None,
    min_steps: int = 1,
    min_warmup_sec: float = STEADY_STATE_WARMUP_MIN_SEC,
) -> None:
    """
    Execute identical steady-state GPU and PCIe warmup steps immediately before `time.perf_counter()`
    for both native `.safetensors` and BitLock runs across Eager and HIP-Graph timing paths.

    On CUDA/HIP devices with automatic power management (`auto` DPM), SMU clocks (`SCLK`, `MCLK`,
    `FCLK`) and the PCIe link (`2.5 GT/s` idle -> active link speed) require at least `150 ms` of
    continuous device execution plus host-device PCIe transfers to reach steady state.

    Used by:
      - `measure_graphed_decode_tok_s` and `measure_decode_tok_s` in this module.
    Calls:
      - `step_fn`, `sync_fn`, `time.perf_counter`, `torch.empty`, `torch.cuda.stream`
    """
    import torch

    steps_target = max(1, int(min_steps))
    pcie_host = None
    pcie_dev = None
    if is_cuda and device is not None:
        try:
            pcie_host = torch.empty((16384,), dtype=torch.float32, pin_memory=True)
        except Exception:
            pcie_host = torch.empty((16384,), dtype=torch.float32)
        pcie_host.zero_()
        if stream is not None:
            with torch.cuda.stream(stream):
                pcie_dev = torch.empty((16384,), dtype=torch.float32, device=device)
        else:
            pcie_dev = torch.empty((16384,), dtype=torch.float32, device=device)

    sync_fn()
    t_warm_start = time.perf_counter()
    steps_done = 0
    while True:
        step_fn()
        if pcie_dev is not None and pcie_host is not None:
            if stream is not None:
                with torch.cuda.stream(stream):
                    pcie_dev.copy_(pcie_host, non_blocking=True)
                    pcie_host.copy_(pcie_dev, non_blocking=True)
            else:
                pcie_dev.copy_(pcie_host, non_blocking=True)
                pcie_host.copy_(pcie_dev, non_blocking=True)
        sync_fn()
        steps_done += 1
        if not is_cuda:
            if steps_done >= steps_target:
                break
        elif steps_done >= steps_target and (time.perf_counter() - t_warm_start) >= float(min_warmup_sec):
            break


def _import_prebuild_all_plans():
    """Lazily import `prebuild_all_lsi4_gpu_plans` without forcing `torch` import for CLI-only callers."""
    try:
        from lsi4_hf import prebuild_all_lsi4_gpu_plans

        return prebuild_all_lsi4_gpu_plans
    except ImportError:
        integ_dir = str(Path(__file__).resolve().parent.parent.parent / "integrations")
        if integ_dir not in sys.path:
            sys.path.insert(0, integ_dir)
        from lsi4_hf import prebuild_all_lsi4_gpu_plans

        return prebuild_all_lsi4_gpu_plans


def _build_static_decode_graph(
    model: Any,
    input_ids: Any,
    max_new_tokens: int,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """
    Prebuild GPU linear/embed/MoE plans, warm up `StreamWorkspace` and `StaticCache` on a
    dedicated HIP/CUDA stream, and capture one-token autoregressive decode into `CUDAGraph`.
    """
    import torch
    from transformers.cache_utils import StaticCache

    dev = input_ids.device
    prebuild_all_plans = _import_prebuild_all_plans()
    prebuild_all_plans(model, device=dev)

    prompt_len = int(input_ids.shape[1])
    max_cache_len = prompt_len + max(1, int(max_new_tokens)) + 4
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
        last_logits = warmup_out.logits[:, -1, :]
        logits_buf = torch.empty_like(last_logits)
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
    return graph, capture_stream, caller_stream, past_key_values, tok_buf, logits_buf


def _run_graphed_steps(
    model: Any,
    input_ids: Any,
    n_new_tokens: int,
    graph: Any,
    capture_stream: Any,
    past_key_values: Any,
    tok_buf: Any,
    collect_ids: bool = True,
) -> Any:
    """Reset `StaticCache`, prefill `input_ids`, and replay `graph` for `n_new_tokens - 1` steps."""
    import torch

    out_gpu = None
    with torch.no_grad(), torch.cuda.stream(capture_stream):
        past_key_values.reset()
        if collect_ids:
            out_gpu = torch.empty((n_new_tokens,), dtype=torch.long, device=input_ids.device)
        prefill_out = model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
        tok0 = prefill_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tok_buf.copy_(tok0)
        if out_gpu is not None:
            out_gpu[0].copy_(tok_buf.view(()))
        for step in range(1, n_new_tokens):
            graph.replay()
            if out_gpu is not None:
                out_gpu[step].copy_(tok_buf.view(()))
    return out_gpu


def graphed_greedy_generate(
    model: Any,
    input_ids: Any,
    max_new_tokens: int,
    eos_token_id: int | None = None,
) -> Any:
    """
    Generate greedy tokens deterministically using `StaticCache`, eager prefill, and RDNA 4
    HIP-Graph (`torch.cuda.CUDAGraph`) decode with `0` per-step stream synchronizations.

    Used by:
      - `scripts/run_checkpoint.py` (`--hip-graph`)
      - Phase 5.4 parity verification gates
    Calls:
      - `_build_static_decode_graph`, `_run_graphed_steps`
    """
    import torch

    n_new = int(max_new_tokens)
    if n_new <= 0:
        return input_ids
    if input_ids.device.type != "cuda":
        raise RuntimeError("graphed_greedy_generate requires CUDA/HIP tensor input_ids.")

    graph, capture_stream, caller_stream, past_key_values, tok_buf, _ = _build_static_decode_graph(
        model, input_ids, n_new
    )
    out_gpu = _run_graphed_steps(
        model, input_ids, n_new, graph, capture_stream, past_key_values, tok_buf, collect_ids=True
    )
    caller_stream.wait_stream(capture_stream)
    caller_stream.synchronize()
    gen_list = out_gpu.tolist()
    if eos_token_id is not None:
        eos_i = int(eos_token_id)
        for idx, tid in enumerate(gen_list):
            if tid == eos_i:
                gen_list = gen_list[: idx + 1]
                break
    gen_t = torch.tensor([gen_list], dtype=input_ids.dtype, device=input_ids.device)
    return torch.cat([input_ids, gen_t], dim=1)


def measure_graphed_decode_tok_s(
    model: Any,
    input_ids: Any,
    gen_tokens: int = 32,
    warmup: int = 1,
    iters: int = 3,
) -> float:
    """
    Measure steady-state HIP-Graph (`StaticCache` + `torch.cuda.CUDAGraph`) decode throughput
    in tokens per second across `iters` runs after a symmetrical `>= 150 ms` GPU + PCIe warmup.

    Used by:
      - `scripts/verify_model_equivalence.py`
      - `scripts/verify_external_checkpoint.py`
      - `scripts/run_checkpoint.py` (`--hip-graph`)
    Calls:
      - `_build_static_decode_graph`, `_run_symmetrical_warmup`, `_run_graphed_steps`,
        `time.perf_counter`
    """
    import torch

    n_new = max(1, int(gen_tokens))
    is_cuda = (input_ids.device.type == "cuda") and torch.cuda.is_available()
    graph, capture_stream, caller_stream, past_key_values, tok_buf, _ = _build_static_decode_graph(
        model, input_ids, n_new
    )
    _run_symmetrical_warmup(
        step_fn=lambda: _run_graphed_steps(
            model, input_ids, n_new, graph, capture_stream, past_key_values, tok_buf, collect_ids=False
        ),
        sync_fn=capture_stream.synchronize,
        is_cuda=is_cuda,
        device=input_ids.device,
        stream=capture_stream,
        min_steps=max(1, int(warmup)),
        min_warmup_sec=STEADY_STATE_WARMUP_MIN_SEC,
    )

    times: list[float] = []
    for _ in range(max(1, int(iters))):
        capture_stream.synchronize()
        t0 = time.perf_counter()
        _run_graphed_steps(
            model, input_ids, n_new, graph, capture_stream, past_key_values, tok_buf, collect_ids=False
        )
        capture_stream.synchronize()
        times.append(max(1e-9, time.perf_counter() - t0))
    caller_stream.wait_stream(capture_stream)
    times.sort()
    median_elapsed = times[len(times) // 2]
    return round(float(n_new) / median_elapsed, 2)


def measure_decode_tok_s(
    model: Any,
    tok: Any,
    prompt: str = DEFAULT_BENCHMARK_PROMPT,
    gen_tokens: int = 32,
    device: str = "cuda",
    iters: int = 3,
) -> float:
    """
    Measure steady-state autoregressive greedy decode throughput in tokens per second:
      1. Tokenize `prompt` onto `device` and prebuild any `Lsi4` GPU execution plans when CUDA/HIP
         is active.
      2. Run symmetrical steady-state GPU + PCIe warmup passes of `gen_tokens` steps (`>= 150 ms`
         elapsed wall/device time on CUDA/HIP) via `_run_symmetrical_warmup` so KV caches,
         allocator blocks, SMU clocks, and PCIe link speed settle identically for native
         `.safetensors` and BitLock runs before timing starts.
      3. Run `iters` greedy decode passes of `gen_tokens` new tokens under `torch.no_grad()`,
         synchronizing around each timed run, and return the median `tok/s` rounded to 2 decimals.

    Used by:
      - `scripts/verify_model_equivalence.py` (`_eval_native_oracle`, `verify_one_case`)
      - `scripts/verify_external_checkpoint.py` (`run_verification`, `_eval_bitlock_on_backend`)
    Calls:
      - `_import_prebuild_all_plans`, `_run_symmetrical_warmup`, `tok(...)`, `model.generate(...)`,
        `torch.cuda.synchronize`, `time.perf_counter`
    """
    import torch

    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    n_new_target = max(1, int(gen_tokens))
    with torch.no_grad():
        inp = tok(prompt, return_tensors="pt").to(device)
        target_dev = inp["input_ids"].device
        if is_cuda:
            prebuild_all_plans = _import_prebuild_all_plans()
            prebuild_all_plans(model, device=target_dev)
        prompt_len = int(inp["input_ids"].shape[1])
        gen_kwargs: dict[str, Any] = {
            "do_sample": False,
            "repetition_penalty": 1.0,
            "temperature": None,
            "top_p": None,
            "top_k": None,
        }
        if tok.eos_token_id is not None:
            gen_kwargs["pad_token_id"] = int(tok.eos_token_id)

        def _sync_device() -> None:
            if is_cuda:
                torch.cuda.synchronize(target_dev)

        _run_symmetrical_warmup(
            step_fn=lambda: model.generate(
                **inp, min_new_tokens=n_new_target, max_new_tokens=n_new_target, **gen_kwargs
            ),
            sync_fn=_sync_device,
            is_cuda=is_cuda,
            device=target_dev,
            stream=None,
            min_steps=1,
            min_warmup_sec=STEADY_STATE_WARMUP_MIN_SEC,
        )

        tok_s_samples: list[float] = []
        for _ in range(max(1, int(iters))):
            if is_cuda:
                torch.cuda.synchronize(target_dev)
            t_start = time.perf_counter()
            out = model.generate(
                **inp, min_new_tokens=n_new_target, max_new_tokens=n_new_target, **gen_kwargs
            )
            if is_cuda:
                torch.cuda.synchronize(target_dev)
            elapsed = max(1e-9, time.perf_counter() - t_start)
            n_new = max(1, int(out.shape[1]) - prompt_len)
            tok_s_samples.append(float(n_new) / elapsed)

        tok_s_samples.sort()
        return round(tok_s_samples[len(tok_s_samples) // 2], 2)


def extract_timing_and_speedup_summary(rep: dict[str, Any]) -> dict[str, Any]:
    """
    Walk a structured CPU or GPU benchmark dictionary `rep`, collect all `*_ms` latency metrics
    and explicit `*speedup*` entries, and compute derived speedup ratios against `Native BF16`
    general matrix-matrix (`gemm`) and matrix-vector (`gemv`) baselines when present.

    Used by:
      - `engine/run_benchmarks.py` (`run_cpu_benchmark`, `run_gpu_verification`)
    Calls:
      - Recursive dictionary/list traversal (`0` external dependencies).
    """
    timings_ms: dict[str, float] = {}
    speedups: dict[str, float] = {}

    def _first_present(mapping: Any, keys: tuple[str, ...]) -> Any:
        """
        Return the first non-`None` value in `mapping` matching any key in `keys`.

        Used by:
          - `extract_timing_and_speedup_summary` in this module.
        Calls:
          - Dictionary membership lookup (`0` external calls).
        """
        if not isinstance(mapping, dict):
            return None
        for k in keys:
            if k in mapping and mapping[k] is not None:
                return mapping[k]
        return None

    def _walk(obj: Any, prefix: str = "") -> None:
        """
        Recursively traverse nested dictionaries/lists in `obj` to populate `timings_ms` and `speedups`.

        Used by:
          - `extract_timing_and_speedup_summary` in this module.
        Calls:
          - Recursive `_walk` traversal (`0` external calls).
        """
        if isinstance(obj, dict):
            for k, v in obj.items():
                key = f"{prefix}.{k}" if prefix else k
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    kl = k.lower()
                    if kl.endswith("_ms"):
                        timings_ms[key] = float(v)
                    elif "speedup" in kl:
                        speedups[key] = float(v)
                elif isinstance(v, (dict, list)):
                    _walk(v, key)
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk(item, f"{prefix}[{idx}]")

    _walk(rep)

    native_gemm = _first_present(rep, ("native_bf16_gemm_ms", "native_gemm_ms", "bf16_native_gemm_ms"))
    native_gemv = _first_present(rep, ("native_bf16_gemv_ms", "native_gemv_ms", "bf16_native_gemv_ms"))
    if native_gemm and float(native_gemm) > 0:
        for tk, tv in timings_ms.items():
            if "gemm" in tk.lower() and "native" not in tk.lower() and tv > 0:
                speedups.setdefault(f"derived_{tk}_vs_native_bf16", float(native_gemm) / tv)
    if native_gemv and float(native_gemv) > 0:
        for tk, tv in timings_ms.items():
            if "gemv" in tk.lower() and "native" not in tk.lower() and tv > 0:
                speedups.setdefault(f"derived_{tk}_vs_native_bf16", float(native_gemv) / tv)

    return {"timings_ms": timings_ms, "speedups_vs_native_bf16": speedups}


__all__ = [
    "DEFAULT_BENCHMARK_PROMPT",
    "STEADY_STATE_WARMUP_MIN_SEC",
    "extract_timing_and_speedup_summary",
    "graphed_greedy_generate",
    "measure_decode_tok_s",
    "measure_graphed_decode_tok_s",
]
