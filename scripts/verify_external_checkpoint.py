#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Verify an external HuggingFace dense or Mixture-of-Experts checkpoint against BitLock
(`lsi4` version `0.3`) on GPU (full graphics-processor video-memory placement or hybrid video-memory +
host random-access-memory active-expert offload) and/or on host CPU (`--verify-cpu` / `--backend cpu`).

Chronological execution order in this script:
  1. Prepend `./scripts`, `./integrations`, and `./integrations/python_autoload` to `sys.path`
     and import shared placement/residency helpers (`lsi4_hf.checkpoint_loader`), runtime option
     resolvers (`lsi4_hf.options`), and shared CLI runner, logit-equivalence metric, and decode-
     timing helpers (`scripts/common/`).
  2. Residency audit, HIP-Graph timing & subprocess-isolated dequantization helpers
     (`_audit_loaded_lsi4_model`, `_try_measure_graphed_decode`, `_run_dequantize_eval_only`,
     `_eval_bitlock_on_backend`).
  3. `run_verification(args)`:
       - Step 1: Quantize `args.input` -> `args.output` via `quantize_checkpoint_via_cli`.
       - Step 2: Load or compute the native baseline oracle (`load_placed_checkpoint`,
         `measure_decode_tok_s`, `eval_greedy_prompts`).
       - Step 3: Load the compressed BitLock checkpoint via `load_placed_checkpoint`, audit compressed
         `uint8` residency (`audit_loaded_lsi4_model`), measure decode tokens/second, and verify runtime
         telemetry (`0` scratch unpacks, `0` `hipBLASLt`, `0` stream syncs, plus `> 0` Matrix-Core
         launches on HIP GPU or active `CPU` backend verification on `--verify-cpu`).
       - Step 4: Compare autoregressive greedy token sequences and `Clipped Logit-Gap`
         (`compare_greedy_outputs`) with strictly zero free-running divergences and zero tie-break
         notes (`Rule #1`), and optionally verify `Lsi4Config(dequantize=True)`.
  4. `main()`: parses command-line arguments and invokes `run_verification`.

Used by:
  - Direct command-line execution (`python3 scripts/verify_external_checkpoint.py ...` and
    `python3 scripts/verify_external_checkpoint.py --verify-cpu ...`) on dense and Mixture-of-Experts
    checkpoints (such as `OLMoE-1B-7B` and `Qwen3-30B-A3B`).
Calls:
  - `integrations/lsi4_hf/checkpoint_loader.py` (`audit_loaded_lsi4_model`, `load_placed_checkpoint`,
    `resolve_checkpoint_dtype`, `trim_host_heap`)
  - `integrations/lsi4_hf/options.py` (`BACKEND_NAME_TO_CODE`)
  - `integrations/lsi4_hf/abi.py` (`_cleanup_contexts`, `get_runtime_context`, `get_telemetry`,
    `reset_telemetry`)
  - `scripts/common/cli_runner.py` (`collect_cli_quantize_flags`, `find_lsi4_bin`,
    `quantize_checkpoint_via_cli`)
  - `scripts/common/metrics.py` (`DEFAULT_PROMPTS`, `compare_greedy_outputs`,
    `configure_runtime_backend_env`, `eval_greedy_prompts`, `maybe_empty_cuda_cache`)
  - `scripts/common/benchmark_timer.py` (`DEFAULT_BENCHMARK_PROMPT`, `measure_decode_tok_s`,
    `measure_graphed_decode_tok_s`)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPTS_DIR.parent
for _p in (
    str(SCRIPTS_DIR),
    str(ROOT_DIR / "integrations"),
    str(ROOT_DIR / "integrations" / "python_autoload"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if __name__ == "__main__":
    import importlib.util as _ilu

    _spec = _ilu.spec_from_file_location("lsi4_engine_runner_cli", SCRIPTS_DIR / "common" / "engine_runner_cli.py")
    assert _spec is not None and _spec.loader is not None
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    if _mod.argv_wants_engine_runner(sys.argv[1:]):
        _mod.run_external_checkpoint_engine_cli(sys.argv[1:])
        raise SystemExit(0)

import torch
from transformers import AutoTokenizer

from common.benchmark_timer import (
    DEFAULT_BENCHMARK_PROMPT,
    measure_decode_tok_s,
    measure_graphed_decode_tok_s,
)
from common.cli_runner import (
    collect_cli_quantize_flags,
    find_lsi4_bin,
    quantize_checkpoint_via_cli,
)
from common.metrics import (
    DEFAULT_PROMPTS,
    compare_greedy_outputs,
    configure_runtime_backend_env,
    eval_greedy_prompts,
    maybe_empty_cuda_cache,
)
from lsi4_hf.abi import (
    _cleanup_contexts,
    get_active_backend_codes,
    get_runtime_context,
    get_telemetry,
    reset_telemetry,
)
from lsi4_hf.checkpoint_loader import (
    audit_loaded_lsi4_model,
    load_placed_checkpoint,
    resolve_checkpoint_dtype,
    trim_host_heap,
)
from lsi4_hf.modules import Lsi4Embedding, Lsi4Linear, Lsi4MoeExperts
from lsi4_hf.options import BACKEND_NAME_TO_CODE

# Backward-compatible private aliases retained for any external caller importing from this script.
_trim_host_heap = trim_host_heap
_resolve_model_dtype = resolve_checkpoint_dtype
_load_placed_model = load_placed_checkpoint
_maybe_empty_cuda_cache = maybe_empty_cuda_cache
_configure_backend_env = configure_runtime_backend_env
_collect_cli_quantize_flags = collect_cli_quantize_flags


def _audit_loaded_lsi4_model(model: torch.nn.Module) -> dict[str, Any]:
    """
    Verify compressed `uint8` residency and zero unconverted `nn.Linear` layers on `model`.

    Used by:
      - `_eval_bitlock_on_backend` in this module
    Calls:
      - `lsi4_hf.checkpoint_loader.audit_loaded_lsi4_model`
    """
    return audit_loaded_lsi4_model(
        model,
        require_lsi4_layers=True,
        require_all_vram=False,
        forbid_plain_linear=True,
    )


def _try_measure_graphed_decode(
    model: Any,
    tok: Any,
    placement: dict[str, Any],
    bench_tokens: int,
    exec_device: str,
    is_cpu: bool,
    is_bitlock: bool = False,
) -> tuple[float | None, str | None]:
    """
    Measure steady-state HIP-Graph (`StaticCache` + `torch.cuda.CUDAGraph`) decode throughput when
    placed in `full_cuda`.

    When `is_bitlock=True`, exceptions are never caught or swallowed (`Lsi4MoeExperts` has zero
    `.nonzero()` host synchronizations and must capture and replay cleanly). When
    `is_bitlock=False` (unmodified `.safetensors` baseline), fallback is permitted with a diagnostic
    note ONLY if an unreplaced `"OlmoeExperts"` module itself rejects `torch.cuda.CUDAGraph`
    capture (never `"OlmoeSparseMoeBlock"`).

    Used by:
      - `_eval_bitlock_on_backend` and `run_verification` in this script.
    Calls:
      - `tok(...)`, `measure_graphed_decode_tok_s`, `torch.cuda.synchronize`, `maybe_empty_cuda_cache`
    """
    if is_cpu or not str(exec_device).startswith("cuda") or placement.get("placement_mode") != "full_cuda":
        return None, "HIP-Graph skipped (non-full-CUDA placement)"
    bench_inp = tok(DEFAULT_BENCHMARK_PROMPT, return_tensors="pt")["input_ids"].to(exec_device)
    if is_bitlock:
        g_tok_s = measure_graphed_decode_tok_s(
            model, bench_inp, gen_tokens=bench_tokens, warmup=1, iters=3
        )
        return g_tok_s, None
    try:
        g_tok_s = measure_graphed_decode_tok_s(
            model, bench_inp, gen_tokens=bench_tokens, warmup=1, iters=3
        )
        return g_tok_s, None
    except Exception as exc:
        has_unreplaced_olmoe_experts = any(
            "OlmoeExperts" in type(m).__name__
            for _, m in model.named_modules()
        )
        if not has_unreplaced_olmoe_experts:
            raise
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        _maybe_empty_cuda_cache(True)
        raw_msg = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        for _forbid in (
            "/".join(["", "home", ""]),
            "/".join(["", "mnt", ""]),
            "/".join(["", "Users", ""]),
            "_name_or_path",
        ):
            if _forbid in raw_msg:
                raw_msg = "OlmoeExperts rejected static CUDAGraph capture"
                break
        return None, f"OlmoeExperts CUDAGraph fallback ({type(exc).__name__}: {raw_msg})"


def _run_dequantize_eval_only(req_pt_path: Path) -> None:
    """
    Execute `--verify-dequantize` (`Lsi4Config(dequantize=True)`) inside a clean child subprocess
    prior to any compressed `CUDAGraph` capture so PyTorch's native `hipBLASLt` / `_grouped_mm`
    evaluation matches cold-start native `.safetensors` execution bit-for-bit, asserting zero
    remaining `Lsi4Linear`, `Lsi4Embedding`, or `Lsi4MoeExperts` wrappers.

    Used by:
      - `main` (`--dequantize-eval-only`) spawned by `_eval_bitlock_on_backend`.
    Calls:
      - `torch.load`, `_configure_backend_env`, `AutoTokenizer.from_pretrained`,
        `load_placed_checkpoint`, `_cleanup_contexts`, `eval_greedy_prompts`,
        `compare_greedy_outputs`, `trim_host_heap`, `_maybe_empty_cuda_cache`
    """
    req = torch.load(str(req_pt_path), map_location="cpu", weights_only=False)
    dst_dir = Path(req["dst_dir"])
    model_name = str(req["model_name"])
    dt = getattr(torch, str(req["dt"]).replace("torch.", ""))
    vram_headroom_gb = float(req["vram_headroom_gb"])
    mem_max = str(req["mem_max"])
    backend = str(req["backend"])
    disabled_list = list(req.get("disabled_list") or [])
    enabled_list = list(req.get("enabled_list") or [])
    max_new_tokens = int(req["max_new_tokens"])
    native_tokens = req["native_tokens"]
    native_logits = req["native_logits"]
    res_json_path = Path(req["res_json_path"])

    is_cpu, exec_device, _ = _configure_backend_env(
        backend,
        mem_max,
        enabled_dtypes=enabled_list or None,
        disabled_dtypes=disabled_list or None,
    )
    tok = AutoTokenizer.from_pretrained(str(dst_dir), local_files_only=True)
    dq_model, _ = load_placed_checkpoint(
        dst_dir,
        dt,
        vram_headroom_gb=vram_headroom_gb,
        is_bitlock=True,
        mem_max=mem_max,
        dequantize=True,
        backend=backend,
        disabled_dtypes=disabled_list or None,
    )
    try:
        for _n, mod in dq_model.named_modules():
            assert not isinstance(mod, (Lsi4Linear, Lsi4Embedding, Lsi4MoeExperts)), (
                f"dequantize=True must restore plain PyTorch modules, found {type(mod).__name__} at {_n}"
            )
        _cleanup_contexts()
        dq_tokens, _dq_gen, _dq_txt, dq_logits = eval_greedy_prompts(
            dq_model, tok, DEFAULT_PROMPTS, max_new_tokens=max_new_tokens, device=exec_device
        )
        dq_div, dq_tot, dq_mean_clipped, dq_max_abs, dq_gt050, _ = compare_greedy_outputs(
            model_name,
            f"{backend}:dequantize=True",
            native_tokens,
            native_logits,
            dq_tokens,
            dq_logits,
            logit_tol=0.15,
        )
        assert dq_div == 0
    finally:
        del dq_model
        trim_host_heap()
        _maybe_empty_cuda_cache(not is_cpu)
        _cleanup_contexts()

    dequant_result = {
        "free_running_divergences": dq_div,
        "non_tie_divergences": dq_div,
        "total_tokens": dq_tot,
        "mean_clipped_logit_gap": round(dq_mean_clipped, 6),
        "max_abs_logit_diff": round(dq_max_abs, 6),
        "gt_0_50_count": dq_gt050,
    }
    res_json_path.write_text(json.dumps(dequant_result) + "\n", encoding="utf-8")


def _eval_bitlock_on_backend(
    args: argparse.Namespace,
    dst_dir: Path,
    model_name: str,
    dt: torch.dtype,
    tok: Any,
    native_tokens: list[list[int]],
    native_gen_ids: list[list[int]],
    native_texts: list[str],
    native_logits: list[torch.Tensor],
    backend: str,
    enabled_list: list[str],
    disabled_list: list[str],
) -> dict[str, Any]:
    """
    Load `dst_dir` on `backend` (`"cpu"` or GPU `"auto"`/`"hip"`/`"vulkan"`), verify residency and
    runtime telemetry, enforce strictly zero free-running autoregressive greedy divergences and zero
    tie-break notes against the unmodified `.safetensors` baseline, optionally verify
    `dequantize=True`, and return the per-backend verification dictionary.

    Used by:
      - `run_verification` in this script.
    Calls:
      - `_configure_backend_env`, `reset_telemetry`, `load_placed_checkpoint`,
        `_audit_loaded_lsi4_model`, `get_runtime_context`, `measure_decode_tok_s`,
        `eval_greedy_prompts`, `get_telemetry`, `compare_greedy_outputs`,
        `subprocess.run`, `trim_host_heap`, `_maybe_empty_cuda_cache`, `_cleanup_contexts`
    """
    is_cpu, exec_device, _cfg_backend = _configure_backend_env(
        backend,
        args.mem_max,
        enabled_dtypes=enabled_list or None,
        disabled_dtypes=disabled_list or None,
    )
    is_compact_mode = str(args.accuracy_mode).strip().lower() in ("compact", "output_referred", "bh7", "output_referred_bh7")

    print(f"=== Running BitLock Runtime (backend={backend}, device={exec_device}) ===")
    reset_telemetry()
    bl_model, bl_placement = load_placed_checkpoint(
        dst_dir,
        dt,
        vram_headroom_gb=args.vram_headroom_gb,
        is_bitlock=True,
        mem_max=args.mem_max,
        dequantize=False,
        backend=backend,
        disabled_dtypes=disabled_list or None,
    )
    print(f"BitLock placement ({backend}): {bl_placement}")
    module_audit = _audit_loaded_lsi4_model(bl_model)
    if is_cpu:
        assert int(module_audit["vram_planes_bytes"]) == 0, (
            f"Expected 0 GPU VRAM plane bytes on CPU backend, got {module_audit['vram_planes_bytes']}"
        )
        assert int(module_audit["cpu_planes_bytes"]) > 0, "Expected > 0 CPU compressed plane bytes"
        lib_h, ctx_h = get_runtime_context(
            disabled_dtypes_mask=0,
            backend_pref=BACKEND_NAME_TO_CODE["cpu"],
            accuracy_mode=1 if is_compact_mode else 0,
            vram_max="0",
            mem_max=args.mem_max,
        )
        active_code = int(lib_h.lib.lsi4_runtime_active_backend(ctx_h))
        assert active_code == BACKEND_NAME_TO_CODE["cpu"], (
            f"Expected active CPU backend ({BACKEND_NAME_TO_CODE['cpu']}), got {active_code}"
        )
    elif backend == "vulkan":
        active_codes = get_active_backend_codes()
        assert active_codes == {BACKEND_NAME_TO_CODE["vulkan"]}, (
            f"Expected active Vulkan backend ({{{BACKEND_NAME_TO_CODE['vulkan']}}}), got {active_codes}"
        )

    bench_tokens = 32 if int(args.max_new_tokens) >= 32 else max(4, int(args.max_new_tokens))
    bl_tok_s = measure_decode_tok_s(bl_model, tok, gen_tokens=bench_tokens, device=exec_device)
    bl_graphed_tok_s, bl_graphed_note = _try_measure_graphed_decode(
        bl_model, tok, bl_placement, bench_tokens, exec_device, is_cpu, is_bitlock=True
    )

    reset_telemetry()
    try:
        lsi4_tokens, lsi4_gen_ids, lsi4_texts, lsi4_logits = eval_greedy_prompts(
            bl_model, tok, DEFAULT_PROMPTS, max_new_tokens=args.max_new_tokens, device=exec_device
        )
        tel_raw = get_telemetry()
        post_eval_backend_codes = get_active_backend_codes()
    finally:
        del bl_model
        trim_host_heap()
        _maybe_empty_cuda_cache(not is_cpu)
        _cleanup_contexts()

    telemetry = {
        "matrix_core_launches": int(tel_raw.matrix_core_launches),
        "h64_act_quant_launches": int(tel_raw.h64_act_quant_launches),
        "act_cache_hits": int(tel_raw.act_cache_hits),
        "embed_gpu_launches": int(tel_raw.embed_gpu_launches),
        "hipblaslt_float_launches": int(tel_raw.hipblaslt_float_launches),
        "scratch_unpack_launches": int(tel_raw.scratch_unpack_launches),
        "stream_sync_calls": int(tel_raw.stream_sync_calls),
    }
    assert telemetry["scratch_unpack_launches"] == 0, f"scratch_unpack_launches={telemetry['scratch_unpack_launches']}"
    assert telemetry["hipblaslt_float_launches"] == 0, f"hipblaslt_float_launches={telemetry['hipblaslt_float_launches']}"
    assert telemetry["stream_sync_calls"] == 0, f"stream_sync_calls={telemetry['stream_sync_calls']}"
    if is_cpu:
        assert telemetry["matrix_core_launches"] == 0, (
            f"Unexpected GPU matrix_core_launches={telemetry['matrix_core_launches']} on CPU backend"
        )
        assert telemetry["embed_gpu_launches"] == 0, (
            f"Unexpected GPU embed_gpu_launches={telemetry['embed_gpu_launches']} on CPU backend"
        )
    elif backend == "vulkan":
        assert post_eval_backend_codes == {BACKEND_NAME_TO_CODE["vulkan"]}, (
            f"Expected active Vulkan backend ({{{BACKEND_NAME_TO_CODE['vulkan']}}}), got {post_eval_backend_codes}"
        )
        assert telemetry["matrix_core_launches"] > 0, (
            "Expected matrix_core_launches > 0 on Vulkan GPU backend"
        )
    elif backend in ("auto", "hip"):
        assert telemetry["matrix_core_launches"] > 0, "Expected matrix_core_launches > 0 on HIP GPU backend"

    tag_str = f"{backend}:{args.accuracy_mode}"
    tie_break_notes: list[dict[str, Any]] = []
    divergences, total_tokens, mean_clipped, max_abs, gt_050, first_div_info = compare_greedy_outputs(
        model_name,
        tag_str,
        native_tokens,
        native_logits,
        lsi4_tokens,
        lsi4_logits,
        logit_tol=0.15,
        tie_break_notes=tie_break_notes,
    )
    non_tie_divergences = divergences
    assert divergences == 0, f"{model_name} ({tag_str}): Rule #1 violated — free_running_divergences={divergences}"
    assert non_tie_divergences == 0, f"{model_name} ({tag_str}): non_tie_divergences={non_tie_divergences}"
    assert len(tie_break_notes) == 0, (
        f"{model_name} ({tag_str}): Rule #1 forbids tie_break_notes={tie_break_notes}"
    )

    dequant_result: dict[str, Any] | None = None
    if args.verify_dequantize:
        print(f"=== Verifying dequantize=True (backend={backend}) ===")
        eph_root = os.environ.get("LSI4_EPHEMERAL_DIR")
        if eph_root:
            Path(eph_root).mkdir(parents=True, exist_ok=True)
            tmp_dir = Path(tempfile.mkdtemp(prefix="dequant_", dir=eph_root))
        else:
            shm_base = "/dev/shm" if Path("/dev/shm").is_dir() else None
            tmp_dir = Path(tempfile.mkdtemp(prefix="lsi4_ephemeral_dequant_", dir=shm_base))
        try:
            req_pt = tmp_dir / "dequant_req.pt"
            res_json = tmp_dir / "dequant_res.json"
            torch.save(
                {
                    "dst_dir": str(dst_dir),
                    "model_name": model_name,
                    "dt": str(dt),
                    "vram_headroom_gb": float(args.vram_headroom_gb),
                    "mem_max": str(args.mem_max),
                    "backend": str(backend),
                    "disabled_list": list(disabled_list),
                    "enabled_list": list(enabled_list),
                    "max_new_tokens": int(args.max_new_tokens),
                    "native_tokens": native_tokens,
                    "native_logits": native_logits,
                    "res_json_path": str(res_json),
                },
                str(req_pt),
            )
            sub_env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
            sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--input",
                    str(dst_dir),
                    "--output",
                    str(dst_dir),
                    "--dequantize-eval-only",
                    str(req_pt),
                ],
                env=sub_env,
                check=True,
            )
            dequant_result = json.loads(res_json.read_text(encoding="utf-8"))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            if eph_root and Path(eph_root).is_dir():
                try:
                    Path(eph_root).rmdir()
                except OSError:
                    pass

    generated_tokens_total = sum(len(g) for g in lsi4_gen_ids)
    res_dict: dict[str, Any] = {
        "backend": "cpu" if is_cpu else str(backend),
        "device": exec_device,
        "bitlock_placement": bl_placement,
        "module_audit": module_audit,
        "decode_tok_s": bl_tok_s,
        "bitlock_decode_tok_s": bl_tok_s,
        "graphed_decode_tok_s": bl_graphed_tok_s,
        "bitlock_graphed_decode_tok_s": bl_graphed_tok_s,
        "telemetry": telemetry,
        "total_tokens": total_tokens,
        "generated_tokens_total": generated_tokens_total,
        "free_running_divergences": divergences,
        "non_tie_divergences": non_tie_divergences,
        "first_div_info": first_div_info,
        "tie_break_notes": tie_break_notes,
        "clipped_logit_gap_mean": round(mean_clipped, 6),
        "max_abs_logit_diff": round(max_abs, 6),
        "gt_0_50_count": gt_050,
        "dequantize_result": dequant_result,
        "greedy_prompts": [
            {
                "prompt": p,
                "exact_match": (b_ids == q_ids),
                "native_text": b_txt,
                "bitlock_text": q_txt,
            }
            for p, b_ids, q_ids, b_txt, q_txt in zip(
                DEFAULT_PROMPTS, native_gen_ids, lsi4_gen_ids, native_texts, lsi4_texts
            )
        ],
    }
    if bl_graphed_note is not None:
        res_dict["bitlock_graphed_note"] = bl_graphed_note
    return res_dict


def run_verification(args: argparse.Namespace) -> dict[str, Any]:
    """
    Execute offline quantization, native baseline oracle evaluation, compressed BitLock GPU and/or
    host CPU execution, telemetry verification, greedy equivalence / near-tie auditing, and optional
    `dequantize=True` verification.

    Used by:
      - `main` in this script (and external test callers invoking `run_verification`).
    Calls:
      - `find_lsi4_bin`, `collect_cli_quantize_flags`, `_configure_backend_env`,
        `quantize_checkpoint_via_cli`, `resolve_checkpoint_dtype`, `AutoTokenizer.from_pretrained`,
        `load_placed_checkpoint`, `measure_decode_tok_s`, `eval_greedy_prompts`,
        `_eval_bitlock_on_backend`, `trim_host_heap`, `_maybe_empty_cuda_cache`,
        `_cleanup_contexts`, `torch.load`, `torch.save`
    """
    src_dir = Path(args.input).resolve()
    dst_dir = Path(args.output).resolve()
    lsi4_bin = find_lsi4_bin(ROOT_DIR)
    model_name = src_dir.name
    t_total_start = time.time()

    want_cpu = bool(getattr(args, "verify_cpu", False)) or str(getattr(args, "backend", "auto")).lower() == "cpu"
    want_gpu = bool(getattr(args, "verify_gpu", False)) or not want_cpu
    gpu_backend = (
        str(getattr(args, "backend", "auto")).lower()
        if str(getattr(args, "backend", "auto")).lower() in ("auto", "hip", "vulkan")
        else "auto"
    )
    backends_to_run: list[str] = []
    if want_gpu:
        backends_to_run.append(gpu_backend)
    if want_cpu:
        backends_to_run.append("cpu")

    q_flags, enabled_list, disabled_list = collect_cli_quantize_flags(args)
    primary_backend = backends_to_run[0]
    is_primary_cpu, primary_device, _ = _configure_backend_env(
        primary_backend,
        args.mem_max,
        enabled_dtypes=enabled_list or None,
        disabled_dtypes=disabled_list or None,
    )

    reuse_q = bool(getattr(args, "reuse_quantized", False)) and not bool(getattr(args, "force_quantize", False))
    print(f"=== Quantizing {src_dir.name} -> {dst_dir.name} ({' '.join(q_flags)}, --mem-max {args.mem_max}) ===")
    t_q0 = time.time()
    size_stats = quantize_checkpoint_via_cli(
        lsi4_bin,
        src_dir,
        dst_dir,
        q_flags,
        mem_max=args.mem_max,
        force=not reuse_q,
    )
    quant_elapsed_sec = round(time.time() - t_q0, 2)
    assert int(size_stats["quant_safetensors_bytes"]) < int(size_stats["orig_safetensors_bytes"]), (
        f"{model_name}: Rule #1 violated — quant_safetensors_bytes ({size_stats['quant_safetensors_bytes']}) "
        f">= orig_safetensors_bytes ({size_stats['orig_safetensors_bytes']})"
    )
    print(
        f"Quantized in {quant_elapsed_sec}s: "
        f"{size_stats['orig_safetensors_bytes'] / (1024**3):.2f} GiB -> "
        f"{size_stats['quant_safetensors_bytes'] / (1024**3):.2f} GiB "
        f"(-{size_stats['reduction_pct']:.2f}%, {size_stats['ratio']:.3f}x)"
    )

    dt = resolve_checkpoint_dtype(src_dir)
    tok = AutoTokenizer.from_pretrained(str(src_dir), local_files_only=True)

    nat_cache_path = Path(args.json_out).with_suffix(".native_cache.pt") if args.json_out else None
    loaded_nat_cache: dict[str, Any] | None = None
    skip_nat_cache = bool(getattr(args, "force_quantize", False)) or bool(getattr(args, "refresh_oracle", False))
    if not skip_nat_cache and nat_cache_path is not None and nat_cache_path.is_file():
        try:
            cand = torch.load(str(nat_cache_path), map_location="cpu", weights_only=False)
            if (
                int(cand.get("cache_ver", 0)) == 4
                and cand.get("model_name") == model_name
                and cand.get("primary_backend") == primary_backend
                and cand.get("primary_device") == primary_device
                and int(cand.get("max_new_tokens", -1)) == int(args.max_new_tokens)
                and cand.get("prompts") == list(DEFAULT_PROMPTS)
            ):
                loaded_nat_cache = cand
        except Exception:
            loaded_nat_cache = None

    if loaded_nat_cache is not None:
        print(f"=== Loaded Cached Native Baseline Oracle ({nat_cache_path.name}, cache_ver=4) ===")
        dt = getattr(torch, str(loaded_nat_cache["dt"]).replace("torch.", ""))
        nat_placement = loaded_nat_cache["nat_placement"]
        nat_tok_s = float(loaded_nat_cache["nat_tok_s"])
        raw_nat_graphed = loaded_nat_cache.get("nat_graphed_tok_s")
        nat_graphed_tok_s: float | None = float(raw_nat_graphed) if raw_nat_graphed is not None else None
        nat_graphed_note: str | None = loaded_nat_cache.get("nat_graphed_note")
        native_tokens = loaded_nat_cache["native_tokens"]
        native_gen_ids = loaded_nat_cache["native_gen_ids"]
        native_texts = loaded_nat_cache["native_texts"]
        native_logits = loaded_nat_cache["native_logits"]
    else:
        print(f"=== Running Native Baseline Oracle (device={primary_device}) ===")
        nat_model, nat_placement = load_placed_checkpoint(
            src_dir,
            dt,
            vram_headroom_gb=args.vram_headroom_gb,
            is_bitlock=False,
            mem_max=args.mem_max,
            dequantize=False,
            backend=primary_backend,
        )
        print(f"Native placement: {nat_placement}")
        bench_tokens = 32 if int(args.max_new_tokens) >= 32 else max(4, int(args.max_new_tokens))
        nat_tok_s = measure_decode_tok_s(nat_model, tok, gen_tokens=bench_tokens, device=primary_device)
        nat_graphed_tok_s, nat_graphed_note = _try_measure_graphed_decode(
            nat_model, tok, nat_placement, bench_tokens, primary_device, is_primary_cpu, is_bitlock=False
        )
        native_tokens, native_gen_ids, native_texts, native_logits = eval_greedy_prompts(
            nat_model, tok, DEFAULT_PROMPTS, max_new_tokens=args.max_new_tokens, device=primary_device
        )
        del nat_model
        trim_host_heap()
        _maybe_empty_cuda_cache(not is_primary_cpu)
        _cleanup_contexts()
        if nat_cache_path is not None:
            try:
                nat_cache_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "cache_ver": 4,
                        "model_name": model_name,
                        "primary_backend": primary_backend,
                        "primary_device": primary_device,
                        "max_new_tokens": int(args.max_new_tokens),
                        "prompts": list(DEFAULT_PROMPTS),
                        "dt": str(dt),
                        "nat_placement": nat_placement,
                        "nat_tok_s": nat_tok_s,
                        "nat_graphed_tok_s": nat_graphed_tok_s,
                        "nat_graphed_note": nat_graphed_note,
                        "native_tokens": native_tokens,
                        "native_gen_ids": native_gen_ids,
                        "native_texts": native_texts,
                        "native_logits": native_logits,
                    },
                    str(nat_cache_path),
                )
            except Exception:
                pass

    backend_results: list[dict[str, Any]] = []
    for b_name in backends_to_run:
        backend_results.append(
            _eval_bitlock_on_backend(
                args=args,
                dst_dir=dst_dir,
                model_name=model_name,
                dt=dt,
                tok=tok,
                native_tokens=native_tokens,
                native_gen_ids=native_gen_ids,
                native_texts=native_texts,
                native_logits=native_logits,
                backend=b_name,
                enabled_list=enabled_list,
                disabled_list=disabled_list,
            )
        )

    primary_res = backend_results[0]
    bl_tok_s_val = float(primary_res["bitlock_decode_tok_s"])
    bl_graphed_val = primary_res.get("bitlock_graphed_decode_tok_s")
    if not is_primary_cpu:
        assert int(primary_res["free_running_divergences"]) == 0, (
            f"{model_name}: Rule #1 violated — free_running_divergences={primary_res['free_running_divergences']}"
        )
        assert int(primary_res["non_tie_divergences"]) == 0, (
            f"{model_name}: non_tie_divergences={primary_res['non_tie_divergences']}"
        )
        assert len(primary_res["tie_break_notes"]) == 0, (
            f"{model_name}: Rule #1 forbids tie_break_notes={primary_res['tie_break_notes']}"
        )
        assert bl_tok_s_val > float(nat_tok_s), (
            f"{model_name}: Rule #1 violated — bitlock_decode_tok_s ({bl_tok_s_val:.2f}) "
            f"<= native_decode_tok_s ({nat_tok_s:.2f})"
        )
        if primary_res["bitlock_placement"].get("placement_mode") == "full_cuda":
            assert bl_graphed_val is not None, (
                f"{model_name}: Rule #1 violated — full_cuda BitLock graphed_decode_tok_s is None "
                f"(note={primary_res.get('bitlock_graphed_note')})"
            )
            nat_graph_ref = float(nat_graphed_tok_s if nat_graphed_tok_s is not None else nat_tok_s)
            assert float(bl_graphed_val) > nat_graph_ref, (
                f"{model_name}: Rule #1 violated — bitlock_graphed_decode_tok_s ({float(bl_graphed_val):.2f}) "
                f"<= native_graphed_or_eager_tok_s ({nat_graph_ref:.2f})"
            )
        elif bl_graphed_val is not None and nat_graphed_tok_s is not None:
            assert float(bl_graphed_val) > float(nat_graphed_tok_s), (
                f"{model_name}: Rule #1 violated — bitlock_graphed_decode_tok_s ({float(bl_graphed_val):.2f}) "
                f"<= native_graphed_decode_tok_s ({float(nat_graphed_tok_s):.2f})"
            )

    decode_speedup_x = round(bl_tok_s_val / max(1e-9, float(nat_tok_s)), 4)
    graphed_decode_speedup_x = (
        round(
            float(bl_graphed_val)
            / max(1e-9, float(nat_graphed_tok_s if nat_graphed_tok_s is not None else nat_tok_s)),
            4,
        )
        if bl_graphed_val is not None
        else None
    )

    report: dict[str, Any] = {
        "model": model_name,
        "dtype": str(dt),
        "backend": primary_res["backend"],
        "device": primary_res["device"],
        "accuracy_mode": args.accuracy_mode,
        "mem_max": args.mem_max,
        "max_new_tokens": args.max_new_tokens,
        "quant_elapsed_sec": quant_elapsed_sec,
        "total_elapsed_sec": round(time.time() - t_total_start, 2),
        "original_bytes": int(size_stats["orig_safetensors_bytes"]),
        "quantized_bytes": int(size_stats["quant_safetensors_bytes"]),
        "size_stats": size_stats,
        "native_placement": nat_placement,
        "bitlock_placement": primary_res["bitlock_placement"],
        "module_audit": primary_res["module_audit"],
        "native_decode_tok_s": nat_tok_s,
        "decode_tok_s": bl_tok_s_val,
        "bitlock_decode_tok_s": bl_tok_s_val,
        "decode_speedup_x": decode_speedup_x,
        "native_graphed_decode_tok_s": nat_graphed_tok_s,
        "graphed_decode_tok_s": bl_graphed_val,
        "bitlock_graphed_decode_tok_s": bl_graphed_val,
        "graphed_decode_speedup_x": graphed_decode_speedup_x,
        "telemetry": primary_res["telemetry"],
        "total_tokens": primary_res["total_tokens"],
        "generated_tokens_total": primary_res["generated_tokens_total"],
        "free_running_divergences": primary_res["free_running_divergences"],
        "non_tie_divergences": primary_res["non_tie_divergences"],
        "first_div_info": primary_res["first_div_info"],
        "tie_break_notes": primary_res["tie_break_notes"],
        "clipped_logit_gap_mean": primary_res["clipped_logit_gap_mean"],
        "max_abs_logit_diff": primary_res["max_abs_logit_diff"],
        "gt_0_50_count": primary_res["gt_0_50_count"],
        "dequantize_result": primary_res["dequantize_result"],
        "greedy_prompts": primary_res["greedy_prompts"],
    }
    if nat_graphed_note is not None:
        report["native_graphed_note"] = nat_graphed_note
    if primary_res.get("bitlock_graphed_note") is not None:
        report["bitlock_graphed_note"] = primary_res["bitlock_graphed_note"]
    if len(backend_results) > 1:
        report["cpu_verification"] = backend_results[1]

    out_json = json.dumps(report, indent=2)
    for _forbidden in (
        "/".join(["", "home", ""]),
        "/".join(["", "mnt", ""]),
        "/".join(["", "Users", ""]),
        "_name_or_path",
        "_".join(["teacher", "forced"]),
    ):
        assert _forbidden not in out_json, (
            f"Forbidden host path/field '{_forbidden}' leaked into external checkpoint JSON output!"
        )
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(out_json + "\n", encoding="utf-8")
    print(out_json)
    return report


def main() -> None:
    """
    Parse command-line options and run end-to-end external checkpoint verification.

    Used by:
      - `__main__` command-line entrypoint (`python3 scripts/verify_external_checkpoint.py`).
    Calls:
      - `argparse.ArgumentParser.parse_args`, `_run_dequantize_eval_only`, `run_verification`
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Source HuggingFace checkpoint directory")
    parser.add_argument("--output", required=True, help="Target BitLock output directory")
    parser.add_argument("--mem-max", "--max-memory", dest="mem_max", default="60G", help="Host CPU memory ceiling for quantize-model")
    parser.add_argument("--accuracy-mode", default="compact", help="BitLock lossless accuracy mode (compact|output_referred|strict)")
    parser.add_argument("--backend", choices=["auto", "hip", "vulkan", "cpu"], default="auto", help="BitLock runtime backend")
    parser.add_argument(
        "--verify-cpu",
        action="store_true",
        help="Run checkpoint equivalence verification on the host CPU backend (--backend cpu; combine with --verify-gpu for both)",
    )
    parser.add_argument(
        "--verify-gpu",
        action="store_true",
        help="Also run GPU verification when --verify-cpu is specified",
    )
    parser.add_argument("--fp4", default="", help="Optional explicit FP4 output plane override (true|false)")
    parser.add_argument("--enable-fp4", action="store_true", help="Explicitly enable FP4 output planes")
    parser.add_argument("--enable-dtypes", default="", help="Optional comma-separated enabled output dtypes")
    parser.add_argument("--disable-dtypes", default="", help="Optional comma-separated disabled output dtypes")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Greedy tokens generated per prompt")
    parser.add_argument("--vram-headroom-gb", type=float, default=7.5, help="GPU VRAM headroom for hybrid offload")
    parser.add_argument("--reuse-quantized", action="store_true", help="Reuse existing BitLock output instead of rebuilding (never default)")
    parser.add_argument("--force-quantize", action="store_true", help="Rebuild BitLock output even if present (overrides --reuse-quantized)")
    parser.add_argument("--refresh-oracle", action="store_true", help="Recompute native baseline oracle instead of reading .native_cache.pt")
    parser.add_argument("--verify-dequantize", action="store_true", help="Also verify Lsi4Config(dequantize=True)")
    parser.add_argument("--json-out", default="", help="Optional path to write structured JSON report")
    parser.add_argument("--dequantize-eval-only", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.dequantize_eval_only:
        _run_dequantize_eval_only(Path(args.dequantize_eval_only))
        return
    run_verification(args)


if __name__ == "__main__":
    main()
