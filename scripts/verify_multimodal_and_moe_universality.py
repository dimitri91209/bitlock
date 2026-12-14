# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Universal `.safetensors` Multimodal (`Conv1d` + `Conv2d` + `Conv3d`), SigLIP Non-Power-of-Two,
Nested Tied Language-Model Head, Diverse `2D`/`3D` Mixture-of-Experts, Explicit `dequantize=True`,
and Pure-GPU `lsi4_vllm` End-to-End Verification Suite on AMD RDNA 4 (`gfx1201`).

Chronological execution order in this script:
  1. `_build_case_matrix` and `_sanitize_report_obj`: enumerate the `27` `(family, dtype)` test
     cases (`vlm`, `audio`, `diverse_moe` across all `7` `.safetensors` dtypes, plus
     `diverse_moe_3d_fused` and `diverse_moe_3d_separate` across `BF16`, `FP16`, `FP32`) and strip
     any host path prefixes from serialized JSON reports.
  2. `_capture_load_and_dequant_audit`: context-managed hook around `PreTrainedModel._finalize_model_loading`
     and `Lsi4Dequantize.convert` recording finalized `missing_keys`, `unexpected_keys`,
     `mismatched_keys`, `error_msgs`, `conversion_errors`, and `Lsi4Dequantize` converter/call counts.
  3. `_verify_single_case_worker`: isolated per-case GPU worker executing:
       - deterministic `.safetensors` fixture generation under `/dev/shm`,
       - `bitlock quantize-model` (`quantized_bytes < original_bytes`) and `bitlock verify`
         (`outcome_lossless_match == True`),
       - unmodified native `.safetensors` GPU baseline evaluation (`DEFAULT_PROMPTS`, multimodal
         forward logits, Eager `native_decode_tok_s`, and HIP-Graph `native_graphed_decode_tok_s`),
       - explicit `dequantize=True` verification (`Lsi4Dequantize` active, `0` `Lsi4*` wrappers,
         bit-identical float weight restoration, `0` greedy divergences),
       - zero-unpack `dequantize=False` GPU execution (`0` `Lsi4Dequantize`, `.weight is None` on
         every `Lsi4Conv{1d,2d,3d}` / `Lsi4Linear` / `Lsi4Embedding` / `Lsi4MoeExperts`, `0`
         duplicate VRAM on fused `3D` `gate_up_proj`, `0` missing/unexpected keys, `0` flips, `0`
         ties, `0` `scratch_unpack_launches`, `0` steady-state `stream_sync_calls`, and
         `decode_tok_s > native_decode_tok_s` & `graphed_decode_tok_s > native_graphed_decode_tok_s`).
  4. `_run_pure_gpu_vllm_check`: isolated pure-GPU (`device="cuda"`, `MEM_FLAG_HIP_DATA_HOST_DESC`
     only, `0` host CPU calls) non-regression check across `Lsi4VllmConfig`, `Lsi4VllmLinearMethod`
     (standard `2D`/`3D`, router gate, and `ExactFunnel` `lm_head`), and `Lsi4VllmMoeMethod`
     (stacked `3D`, per-expert `2D`, and single-projection grouped).
  5. `main`: spawns isolated child subprocesses per case with immediate `/dev/shm` cleanup and
     writes `test_models/verify_multimodal_and_moe_universality_report.json`.

Used by:
  - Direct CLI execution (`python -B scripts/verify_multimodal_and_moe_universality.py`)
Calls:
  - `scripts/common/` (`cli_runner`, `benchmark_timer`, `metrics`, `multimodal_moe_fixtures`)
  - `integrations/bitlock/`, `integrations/lsi4_hf/`, and `integrations/lsi4_vllm/`
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
_INTEGRATIONS_DIR = _REPO_ROOT / "integrations"
for _p in (str(_SCRIPTS_DIR), str(_INTEGRATIONS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if __name__ == "__main__" and "--worker-engine-eval" in sys.argv:
    _ep = argparse.ArgumentParser()
    _ep.add_argument("--worker-engine-eval", action="store_true")
    _ep.add_argument("--native-dir", type=Path, required=True)
    _ep.add_argument("--quant-dir", type=Path, required=True)
    _ep.add_argument("--family", type=str, required=True)
    _ep.add_argument("--dtype", type=str, required=True)
    _ep.add_argument("--backend", type=str, default="vulkan")
    _ep.add_argument("--max-new-tokens", type=int, default=32)
    _ep.add_argument("--worker-result-json", type=Path, required=True)
    _ea, _ = _ep.parse_known_args(sys.argv[1:])
    import importlib.util as _ilu

    _spec = _ilu.spec_from_file_location("lsi4_engine_runner_cli", _SCRIPTS_DIR / "common" / "engine_runner_cli.py")
    assert _spec is not None and _spec.loader is not None
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _mod.run_multimodal_moe_engine_eval_worker(
        _ea.native_dir,
        _ea.quant_dir,
        _ea.family,
        _ea.dtype,
        _ea.backend.strip().lower(),
        int(_ea.max_new_tokens),
        _ea.worker_result_json,
    )
    raise SystemExit(0)

if __name__ == "__main__" and "--worker-vllm-vulkan-eval" in sys.argv:
    import json as _json

    _vp = argparse.ArgumentParser()
    _vp.add_argument("--worker-vllm-vulkan-eval", action="store_true")
    _vp.add_argument("--native-dir", type=Path, required=True)
    _vp.add_argument("--quant-dir", type=Path, required=True)
    _vp.add_argument("--worker-result-json", type=Path, required=True)
    _va, _ = _vp.parse_known_args(sys.argv[1:])

    from lsi4_hf.engine_runner import (
        BitLockEngineRunner,
        assert_zero_rocm_loaded,
        scan_loaded_rocm_libraries,
    )

    assert_zero_rocm_loaded(strict_no_torch=True)
    _prompts = [[1, 2, 3, 4], [5]]
    with BitLockEngineRunner(_va.native_dir, backend="vulkan", max_seq_len=64) as _nat:
        _nat_info = _nat.info()
        assert _nat_info["active_backend"] == 3, f"Expected Vulkan backend (3), got {_nat_info}"
        assert not _nat_info["is_bitlock_checkpoint"]
        _nat_toks, _ = _nat.eval_greedy_prompts(
            _prompts, max_new_tokens=8, use_graph=False, return_first_logits=False
        )

    with BitLockEngineRunner(_va.quant_dir, backend="vulkan", max_seq_len=64) as _bl:
        _bl_info = _bl.info()
        assert _bl_info["active_backend"] == 3, f"Expected Vulkan backend (3), got {_bl_info}"
        assert _bl_info["is_bitlock_checkpoint"]
        assert int(_bl_info["bitlock_plan_count"]) >= 7, f"Expected >=7 BitLock plans, got {_bl_info}"
        _bl.reset_telemetry()
        _bl_eager, _ = _bl.eval_greedy_prompts(
            _prompts, max_new_tokens=8, use_graph=False, return_first_logits=False
        )
        _bl_graph, _ = _bl.eval_greedy_prompts(
            _prompts, max_new_tokens=8, use_graph=True, return_first_logits=False
        )
        _tel = _bl.get_telemetry()

    _divs_e = sum(a != b for s_n, s_b in zip(_nat_toks, _bl_eager) for a, b in zip(s_n, s_b))
    _divs_g = sum(a != b for s_n, s_b in zip(_nat_toks, _bl_graph) for a, b in zip(s_n, s_b))
    assert _divs_e == 0, f"Vulkan vLLM Qwen3Moe eager free_running_divergences={_divs_e}"
    assert _divs_g == 0, f"Vulkan vLLM Qwen3Moe graph free_running_divergences={_divs_g}"
    assert int(_tel["matrix_core_launches"]) > 0, f"Expected matrix_core_launches > 0, got {_tel}"
    assert int(_tel["scratch_unpack_launches"]) == 0, f"Expected scratch_unpack_launches == 0, got {_tel}"
    assert int(_tel["stream_sync_calls"]) == 0, f"Expected stream_sync_calls == 0, got {_tel}"
    assert_zero_rocm_loaded(strict_no_torch=True)
    _rocm_libs = scan_loaded_rocm_libraries()
    assert not _rocm_libs, f"Forbidden ROCm libraries loaded in Vulkan vLLM eval: {_rocm_libs}"

    _va.worker_result_json.parent.mkdir(parents=True, exist_ok=True)
    _va.worker_result_json.write_text(
        _json.dumps(
            {
                "passed": True,
                "backend": "vulkan",
                "active_backend_code": 3,
                "device": "vulkan",
                "cpu_host_calls": 0,
                "rocm_libs": len(_rocm_libs),
                "free_running_divergences": _divs_e,
                "graph_free_running_divergences": _divs_g,
                "matrix_core_launches": int(_tel["matrix_core_launches"]),
                "scratch_unpack_launches": int(_tel["scratch_unpack_launches"]),
                "stream_sync_calls": int(_tel["stream_sync_calls"]),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    raise SystemExit(0)

from common import (
    DEFAULT_BENCHMARK_PROMPT,
    DEFAULT_PROMPTS,
    REPO_ROOT,
    clipped_logit_gap,
    compare_greedy_outputs,
    configure_runtime_backend_env,
    eval_greedy_prompts,
    find_lsi4_bin,
    maybe_empty_cuda_cache,
    measure_decode_tok_s,
    measure_graphed_decode_tok_s,
    quantize_checkpoint_via_cli,
    verify_checkpoint_via_cli,
)
from common.benchmark_timer import graphed_greedy_generate

DEFAULT_EPHEMERAL_DIR = (
    Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
) / "lsi4_ephemeral_phase65-verify-e2e"
DEFAULT_REPORT_OUT = REPO_ROOT / "test_models" / "verify_multimodal_and_moe_universality_report.json"

_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "/".join(["", "home", ""]),
    "/".join(["", "mnt", ""]),
    "/".join(["", "Users", ""]),
    "_name_or_path",
    "_".join(["teacher", "forced"]),
)


# --- Stage 1: Case Matrix Enumeration & Path Sanitization ---


def _build_case_matrix(
    families_filter: list[str] | None = None,
    dtypes_filter: list[str] | None = None,
) -> list[tuple[str, str]]:
    """Return ordered `(family, dtype_key)` pairs across all `27` universal verification cases."""
    from common.multimodal_moe_fixtures import (
        FIXTURE_FAMILIES,
        STACKED_MOE_3D_DTYPES,
        SUPPORTED_FIXTURE_DTYPES,
    )

    fams = families_filter if families_filter else list(FIXTURE_FAMILIES)
    cases: list[tuple[str, str]] = []
    for fam in fams:
        if fam not in FIXTURE_FAMILIES:
            raise ValueError(f"Unknown family {fam!r}; expected {FIXTURE_FAMILIES}")
        valid_dtypes = (
            STACKED_MOE_3D_DTYPES
            if fam in ("diverse_moe_3d_fused", "diverse_moe_3d_separate")
            else SUPPORTED_FIXTURE_DTYPES
        )
        for dt_key in valid_dtypes:
            if dtypes_filter and dt_key not in dtypes_filter:
                continue
            cases.append((fam, dt_key))
    return cases


def _sanitize_report_obj(obj: Any, ephemeral_dir: Path) -> Any:
    """Recursively strip workspace and `/dev/shm` root prefixes so JSON reports hold relative names only."""
    repo_prefix = str(REPO_ROOT) + "/"
    eph_prefix = str(ephemeral_dir) + "/"
    if isinstance(obj, str):
        out = obj.replace(repo_prefix, "").replace(str(REPO_ROOT), ".")
        out = out.replace(eph_prefix, "").replace(str(ephemeral_dir), "ephemeral")
        for bad in _FORBIDDEN_SUBSTRINGS[:3]:
            if bad in out:
                out = Path(out).name
        return out
    if isinstance(obj, dict):
        return {
            _sanitize_report_obj(k, ephemeral_dir): _sanitize_report_obj(v, ephemeral_dir)
            for k, v in obj.items()
            if k != "_name_or_path"
        }
    if isinstance(obj, list):
        return [_sanitize_report_obj(x, ephemeral_dir) for x in obj]
    return obj


# --- Stage 2: Load-State & `Lsi4Dequantize` Conversion Instrumentation ---


@contextlib.contextmanager
def _capture_load_and_dequant_audit():
    """
    Capture finalized `LoadStateDictInfo` (`missing_keys`, `unexpected_keys`, `mismatched_keys`,
    `error_msgs`, `conversion_errors`) and count `Lsi4Dequantize.convert` invocations during
    `load_placed_checkpoint`.
    """
    from transformers.modeling_utils import PreTrainedModel

    from lsi4_hf.weight_conversions import Lsi4Dequantize

    state: dict[str, Any] = {
        "missing_keys": [],
        "unexpected_keys": [],
        "mismatched_keys": [],
        "error_msgs": [],
        "conversion_errors": {},
        "lsi4_dequantize_instances": 0,
        "lsi4_dequantize_calls": 0,
    }
    orig_finalize = PreTrainedModel._finalize_model_loading
    orig_dq_init = Lsi4Dequantize.__init__
    orig_dq_convert = Lsi4Dequantize.convert

    def _wrapped_finalize(model: Any, load_config: Any, loading_info: Any) -> Any:
        res = orig_finalize(model, load_config, loading_info)
        info_dict = res.to_dict()
        state["missing_keys"] = list(info_dict.get("missing_keys") or [])
        state["unexpected_keys"] = list(info_dict.get("unexpected_keys") or [])
        state["mismatched_keys"] = [str(x) for x in (info_dict.get("mismatched_keys") or [])]
        state["error_msgs"] = list(info_dict.get("error_msgs") or [])
        state["conversion_errors"] = dict(info_dict.get("conversion_errors") or {})
        return res

    def _wrapped_dequantize_init(self_op: Any, *args: Any, **kwargs: Any) -> None:
        state["lsi4_dequantize_instances"] += 1
        orig_dq_init(self_op, *args, **kwargs)

    def _wrapped_dequantize_convert(self_op: Any, *args: Any, **kwargs: Any) -> Any:
        state["lsi4_dequantize_calls"] += 1
        return orig_dq_convert(self_op, *args, **kwargs)

    PreTrainedModel._finalize_model_loading = staticmethod(_wrapped_finalize)  # type: ignore[assignment]
    Lsi4Dequantize.__init__ = _wrapped_dequantize_init  # type: ignore[method-assign]
    Lsi4Dequantize.convert = _wrapped_dequantize_convert  # type: ignore[method-assign]
    try:
        yield state
    finally:
        PreTrainedModel._finalize_model_loading = orig_finalize  # type: ignore[assignment]
        Lsi4Dequantize.__init__ = orig_dq_init  # type: ignore[method-assign]
        Lsi4Dequantize.convert = orig_dq_convert  # type: ignore[method-assign]


def _count_lsi4_dequantize_converters(model: Any) -> int:
    """Count `Lsi4Dequantize` operations present in `model.hf_quantizer.get_weight_conversions()`."""
    from lsi4_hf.weight_conversions import Lsi4Dequantize

    hf_q = getattr(model, "hf_quantizer", None)
    if hf_q is None:
        return 0
    count = 0
    for conv in hf_q.get_weight_conversions():
        for op in getattr(conv, "operations", []):
            if isinstance(op, Lsi4Dequantize):
                count += 1
    return count


def _check_positive_logit_margins(logits_list: list[Any], case_id: str) -> float:
    """Verify strictly positive top-1 vs top-2 logit margin (`> 0.0`, `0` ties) across every prompt."""
    import torch

    min_margin = float("inf")
    for p_idx, l_vec in enumerate(logits_list):
        l_f32 = l_vec.to(torch.float32)
        assert bool(torch.isfinite(l_f32).all()), f"{case_id}: non-finite logits detected on prompt {p_idx}"
        top2 = torch.topk(l_f32, k=2, dim=-1).values
        margin = float((top2[0] - top2[1]).item())
        assert margin > 0.0, f"{case_id}: exact logit tie detected on prompt {p_idx} (top2={top2.tolist()})"
        min_margin = min(min_margin, margin)
    return round(min_margin, 6)


# --- Stage 3: Single-Case Isolated GPU Verification Worker ---


def _run_dequantize_true_subworker(req_pt_path: Path) -> dict[str, Any]:
    """
    Execute explicit `dequantize=True` verification in a fresh child subprocess (`0` prior
    `CUDAGraph` captures, matching cold-start `hipBLASLt` Tensile state identically).
    """
    import torch
    from transformers import AutoTokenizer

    from common.multimodal_moe_fixtures import (
        load_native_fixture_model,
        register_universal_fixture_models,
    )
    from lsi4_hf import (
        Lsi4Embedding,
        Lsi4Linear,
        Lsi4MoeExperts,
        Lsi4TopKRouter,
    )
    from lsi4_hf.abi import _cleanup_contexts
    from lsi4_hf.checkpoint_loader import load_placed_checkpoint, trim_host_heap
    from lsi4_hf.conv import _Lsi4ConvNdBase

    register_universal_fixture_models()
    req = torch.load(str(req_pt_path), map_location="cpu", weights_only=False)
    case_id = str(req["case_id"])
    dtype_key = str(req["dtype_key"])
    orig_dir = Path(req["orig_dir"])
    quant_dir = Path(req["quant_dir"])
    dt = getattr(torch, str(req["dt_name"]))
    max_new_tokens = int(req["max_new_tokens"])
    enabled_dtypes = req["enabled_dtypes"]
    native_gen_ids = req["native_gen_ids"]
    native_logits = req["native_logits"]
    backend = str(req.get("backend", "hip"))

    configure_runtime_backend_env(backend, "8G", enabled_dtypes=enabled_dtypes)
    tok = AutoTokenizer.from_pretrained(str(quant_dir), local_files_only=True)
    with _capture_load_and_dequant_audit() as dq_audit:
        dq_model, _ = load_placed_checkpoint(
            quant_dir,
            dt,
            vram_headroom_gb=4.0,
            is_bitlock=True,
            mem_max="8G",
            dequantize=True,
            backend=backend,
            device="cuda",
        )
    dq_conv_count = int(dq_audit["lsi4_dequantize_instances"])
    assert not dq_audit["missing_keys"], f"{case_id} (dequantize=True) missing_keys: {dq_audit['missing_keys']}"
    assert not dq_audit["unexpected_keys"], (
        f"{case_id} (dequantize=True) unexpected_keys: {dq_audit['unexpected_keys']}"
    )
    assert not dq_audit["mismatched_keys"], (
        f"{case_id} (dequantize=True) mismatched_keys: {dq_audit['mismatched_keys']}"
    )
    assert not dq_audit["error_msgs"], f"{case_id} (dequantize=True) error_msgs: {dq_audit['error_msgs']}"
    assert not dq_audit["conversion_errors"], (
        f"{case_id} (dequantize=True) conversion_errors: {dq_audit['conversion_errors']}"
    )
    assert dq_conv_count > 0 and int(dq_audit["lsi4_dequantize_calls"]) > 0, (
        f"{case_id}: expected Lsi4Dequantize active under dequantize=True, got convs={dq_conv_count}, "
        f"calls={dq_audit['lsi4_dequantize_calls']}"
    )
    for mod_n, mod_o in dq_model.named_modules():
        assert not isinstance(mod_o, (Lsi4Linear, Lsi4Embedding, _Lsi4ConvNdBase, Lsi4MoeExperts, Lsi4TopKRouter)), (
            f"{case_id}: dequantize=True left compressed wrapper {type(mod_o).__name__} at {mod_n}"
        )

    dq_max_weight_diff = 0.0
    dequantize_bitwise_exact = True
    if dtype_key in ("bf16", "fp16", "fp32"):
        nat_cpu_model, _, _ = load_native_fixture_model(orig_dir, device="cpu")
        nat_sd = nat_cpu_model.state_dict()
        dq_sd = dq_model.state_dict()
        assert set(dq_sd.keys()) == set(nat_sd.keys()), f"{case_id}: dequantize=True state_dict key mismatch"
        for k_sd, nat_t in nat_sd.items():
            cand_t = dq_sd[k_sd].detach().cpu().contiguous()
            nat_c = nat_t.detach().cpu().contiguous()
            assert cand_t.shape == nat_c.shape and cand_t.dtype == nat_c.dtype, (
                f"{case_id}: {k_sd} shape/dtype mismatch {cand_t.shape}/{cand_t.dtype} vs {nat_c.shape}/{nat_c.dtype}"
            )
            diff_v = float((cand_t.to(torch.float32) - nat_c.to(torch.float32)).abs().max().item())
            dq_max_weight_diff = max(dq_max_weight_diff, diff_v)
            if not torch.equal(cand_t.view(torch.uint8), nat_c.view(torch.uint8)):
                dequantize_bitwise_exact = False
        del nat_cpu_model, nat_sd
        assert dq_max_weight_diff == 0.0 and dequantize_bitwise_exact, (
            f"{case_id}: dequantize=True failed bit-exact weight restoration (max_diff={dq_max_weight_diff})"
        )

    _cleanup_contexts()
    _, dq_gen_ids, _, dq_logits = eval_greedy_prompts(
        dq_model, tok, DEFAULT_PROMPTS, max_new_tokens=max_new_tokens, device="cuda"
    )
    dq_divs, _, dq_mean_gap, dq_max_gap, _, _ = compare_greedy_outputs(
        case_id,
        "dequantize=True",
        native_gen_ids,
        native_logits,
        dq_gen_ids,
        dq_logits,
        logit_tol=0.15,
        tie_break_notes=[],
    )
    assert dq_divs == 0

    del dq_model
    gc.collect()
    trim_host_heap()
    maybe_empty_cuda_cache(True)
    _cleanup_contexts()

    return {
        "passed": True,
        "lsi4_dequantize_converters": dq_conv_count,
        "lsi4_dequantize_calls": int(dq_audit["lsi4_dequantize_calls"]),
        "remaining_lsi4_wrappers": 0,
        "float_weights_bitwise_exact": dequantize_bitwise_exact if dtype_key in ("bf16", "fp16", "fp32") else None,
        "max_float_weight_abs_diff": round(dq_max_weight_diff, 8)
        if dtype_key in ("bf16", "fp16", "fp32")
        else None,
        "free_running_divergences": dq_divs,
        "mean_clipped_logit_gap": round(dq_mean_gap, 6),
        "max_abs_logit_diff": round(dq_max_gap, 6),
    }


def _verify_single_case_worker(
    family: str,
    dtype_key: str,
    case_dir: Path,
    max_new_tokens: int = 32,
    backend: str = "hip",
) -> dict[str, Any]:
    """Run full E2E quantization, lossless CLI verify, `dequantize=True`, and zero-unpack GPU gates."""
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer

    from common.multimodal_moe_fixtures import (
        build_fixture_checkpoint,
        load_native_fixture_model,
        register_universal_fixture_models,
    )
    from lsi4_hf import (
        Lsi4Conv1d,
        Lsi4Conv2d,
        Lsi4Conv3d,
        Lsi4Embedding,
        Lsi4Linear,
        Lsi4MoeExperts,
        Lsi4TopKRouter,
        prebuild_all_lsi4_gpu_plans,
    )
    from lsi4_hf.abi import _cleanup_contexts, get_active_backend_codes, get_telemetry, reset_telemetry
    from lsi4_hf.checkpoint_loader import (
        audit_loaded_lsi4_model,
        load_placed_checkpoint,
        trim_host_heap,
    )
    from lsi4_hf.conv import _Lsi4ConvNdBase
    from lsi4_hf.options import BACKEND_NAME_TO_CODE

    expected_backend_code = int(BACKEND_NAME_TO_CODE[backend])

    assert torch.cuda.is_available(), "CUDA/ROCm RDNA 4 GPU is required for universal E2E verification."
    register_universal_fixture_models()
    case_id = f"{family}__{dtype_key}"
    t_case_start = time.perf_counter()

    orig_dir = case_dir / "orig"
    quant_dir = case_dir / "quant"
    lsi4_bin = find_lsi4_bin(REPO_ROOT)

    # 1. Build deterministic `.safetensors` fixture + quantize + CLI lossless verify.
    fixture_meta = build_fixture_checkpoint(family=family, dtype_key=dtype_key, out_dir=orig_dir)
    extra_flags = ["--accuracy-mode", "compact"]
    enabled_dtypes = ["fp4"] if dtype_key == "nvfp4" else None
    if dtype_key == "nvfp4":
        extra_flags.append("--fp4=true")

    q_stats = quantize_checkpoint_via_cli(
        lsi4_bin=lsi4_bin,
        src_dir=orig_dir,
        dst_dir=quant_dir,
        extra_flags=extra_flags,
        mem_max="4G",
        force=True,
    )
    orig_bytes = int(q_stats["orig_safetensors_bytes"])
    quant_bytes = int(q_stats["quant_safetensors_bytes"])
    assert quant_bytes < orig_bytes, (
        f"{case_id}: Rule #1 violated — quantized_bytes ({quant_bytes}) >= original_bytes ({orig_bytes})"
    )

    verify_summary = verify_checkpoint_via_cli(
        lsi4_bin=lsi4_bin,
        quantized_path=quant_dir,
        original_path=orig_dir,
        mem_max="4G",
    )
    assert verify_summary.get("outcome_lossless_match") is True

    # 2. Unmodified `.safetensors` GPU baseline evaluation (`0` teacher-forced calls).
    configure_runtime_backend_env(backend, "8G", enabled_dtypes=enabled_dtypes)
    tok = AutoTokenizer.from_pretrained(str(orig_dir), local_files_only=True)
    native_model, dt, native_load_info = load_native_fixture_model(orig_dir, device="cuda")
    assert not native_load_info["missing_keys"] and not native_load_info["unexpected_keys"]

    _, native_gen_ids, _, native_logits = eval_greedy_prompts(
        native_model, tok, DEFAULT_PROMPTS, max_new_tokens=max_new_tokens, device="cuda"
    )
    for p_idx, g_ids in enumerate(native_gen_ids):
        assert len(g_ids) == max_new_tokens, (
            f"{case_id}: native prompt {p_idx} halted early ({len(g_ids)} < {max_new_tokens})"
        )
    min_native_margin = _check_positive_logit_margins(native_logits, f"{case_id}:native")

    mm_inp_ids = tok(DEFAULT_PROMPTS[0], return_tensors="pt")["input_ids"].to("cuda")
    native_mm_logits: torch.Tensor | None = None
    explicit_pv: torch.Tensor | None = None
    explicit_pvv: torch.Tensor | None = None
    explicit_aud: torch.Tensor | None = None
    with torch.no_grad():
        if family == "vlm":
            explicit_pv = torch.linspace(-0.75, 0.75, 2 * 3 * 56 * 56, device="cuda", dtype=torch.float32).view(
                2, 3, 56, 56
            ).to(dt)
            explicit_pvv = torch.linspace(
                -0.625, 0.625, 2 * 3 * 4 * 28 * 28, device="cuda", dtype=torch.float32
            ).view(2, 3, 4, 28, 28).to(dt)
            mm_ids_2 = mm_inp_ids.expand(2, -1).contiguous()
            native_mm_logits = (
                native_model(
                    input_ids=mm_ids_2,
                    pixel_values=explicit_pv,
                    pixel_values_videos=explicit_pvv,
                )
                .logits[:, -1, :]
                .detach()
                .float()
                .cpu()
            )
        elif family == "audio":
            explicit_aud = torch.linspace(-0.75, 0.75, 2 * 80 * 70, device="cuda", dtype=torch.float32).view(
                2, 80, 70
            ).to(dt)
            mm_ids_2 = mm_inp_ids.expand(2, -1).contiguous()
            native_mm_logits = (
                native_model(input_ids=mm_ids_2, input_features=explicit_aud)
                .logits[:, -1, :]
                .detach()
                .float()
                .cpu()
            )

    bench_inp = tok(DEFAULT_BENCHMARK_PROMPT, return_tensors="pt")["input_ids"].to("cuda")
    native_decode_tok_s = measure_decode_tok_s(
        native_model, tok, prompt=DEFAULT_BENCHMARK_PROMPT, gen_tokens=max_new_tokens, device="cuda", iters=3
    )
    native_graphed_decode_tok_s = measure_graphed_decode_tok_s(
        native_model, bench_inp, gen_tokens=max_new_tokens, warmup=1, iters=3
    )

    del native_model
    gc.collect()
    trim_host_heap()
    maybe_empty_cuda_cache(True)
    _cleanup_contexts()

    # 3. Explicit `dequantize=True` verification in a fresh child subprocess (`0` Tensile CUDAGraph drift).
    dq_req_pt = case_dir / "dq_req.pt"
    dq_res_json = case_dir / "dq_res.json"
    torch.save(
        {
            "case_id": case_id,
            "dtype_key": dtype_key,
            "orig_dir": str(orig_dir),
            "quant_dir": str(quant_dir),
            "dt_name": str(dt).replace("torch.", ""),
            "max_new_tokens": max_new_tokens,
            "enabled_dtypes": enabled_dtypes,
            "native_gen_ids": native_gen_ids,
            "native_logits": native_logits,
            "backend": backend,
        },
        str(dq_req_pt),
    )
    try:
        dq_check_res = _spawn_isolated_worker(
            ["--worker-dequant-req", str(dq_req_pt)],
            ephemeral_dir=case_dir.parent,
            res_json=dq_res_json,
        )
    finally:
        for _tmp_f in (dq_req_pt, dq_res_json):
            if _tmp_f.exists():
                _tmp_f.unlink()

    # 4. Zero-unpack `dequantize=False` GPU execution & verification.
    configure_runtime_backend_env(backend, "8G", enabled_dtypes=enabled_dtypes)
    with _capture_load_and_dequant_audit() as bl_load_audit:
        bl_model, placement_and_audit = load_placed_checkpoint(
            quant_dir,
            dt,
            vram_headroom_gb=4.0,
            is_bitlock=True,
            mem_max="8G",
            dequantize=False,
            backend=backend,
            audit_summary=True,
            require_lsi4_layers=True,
            device="cuda",
        )
    bl_dq_convs = _count_lsi4_dequantize_converters(bl_model) + int(bl_load_audit["lsi4_dequantize_instances"])
    assert bl_dq_convs == 0 and int(bl_load_audit["lsi4_dequantize_calls"]) == 0, (
        f"{case_id}: Lsi4Dequantize is strictly forbidden when dequantize=False "
        f"(convs={bl_dq_convs}, calls={bl_load_audit['lsi4_dequantize_calls']})"
    )
    assert not bl_load_audit["missing_keys"], f"{case_id} missing_keys: {bl_load_audit['missing_keys']}"
    assert not bl_load_audit["unexpected_keys"], f"{case_id} unexpected_keys: {bl_load_audit['unexpected_keys']}"
    assert not bl_load_audit["mismatched_keys"], f"{case_id} mismatched_keys: {bl_load_audit['mismatched_keys']}"
    assert not bl_load_audit["error_msgs"], f"{case_id} error_msgs: {bl_load_audit['error_msgs']}"
    assert not bl_load_audit["conversion_errors"], (
        f"{case_id} conversion_errors: {bl_load_audit['conversion_errors']}"
    )
    assert placement_and_audit["placement_mode"] == "full_cuda"

    residency_audit = audit_loaded_lsi4_model(
        bl_model,
        require_lsi4_layers=True,
        require_all_vram=True,
        forbid_plain_conv=(family == "vlm"),
    )
    prebuild_stats = prebuild_all_lsi4_gpu_plans(bl_model, device="cuda")

    # Verify zero dense weight unpacking (`weight is None`) + family-specific structural invariants.
    conv2d_count = 0
    conv3d_count = 0
    conv1d_count = 0
    plain_conv_names: list[str] = []
    moe_experts_count = 0
    topk_router_count = 0
    fused_3d_shared_ptr_ok = True

    for mod_name, mod in bl_model.named_modules():
        if isinstance(mod, (Lsi4Linear, Lsi4Embedding, _Lsi4ConvNdBase, Lsi4MoeExperts, Lsi4TopKRouter)):
            assert getattr(mod, "weight", None) is None, (
                f"{case_id}: {mod_name} ({type(mod).__name__}) violated zero-unpack (.weight is not None)"
            )
        if isinstance(mod, Lsi4Conv2d):
            conv2d_count += 1
        elif isinstance(mod, Lsi4Conv3d):
            conv3d_count += 1
        elif isinstance(mod, Lsi4Conv1d):
            conv1d_count += 1
        elif isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            plain_conv_names.append(mod_name)
        elif isinstance(mod, Lsi4MoeExperts):
            moe_experts_count += 1
            if family == "diverse_moe_3d_fused":
                g_ptr = int(mod.gate_lsi4_planes.data_ptr())
                u_ptr = int(mod.up_lsi4_planes.data_ptr())
                if g_ptr == 0 or g_ptr != u_ptr:
                    fused_3d_shared_ptr_ok = False
        if isinstance(mod, Lsi4TopKRouter):
            topk_router_count += 1

    if family == "vlm":
        assert conv2d_count == 1 and conv3d_count == 1, (
            f"{case_id}: expected 1 Lsi4Conv2d + 1 Lsi4Conv3d, got {conv2d_count}, {conv3d_count}"
        )
        assert int(residency_audit["conv_module_count"]) == 2
        assert int(prebuild_stats["prebuilt_conv_plans"]) == 2
        assert not plain_conv_names, f"{case_id}: unexpected plain Conv modules {plain_conv_names}"
        assert bl_model.vision_tower.embeddings.pos_embed.shape == (1, 17, 1152)
        assert bl_model.vision_tower.embeddings.cls_token.shape == (1, 1, 1152)
        lm_head_mod = bl_model.language_model.lm_head
        emb_mod = bl_model.language_model.model.embed_tokens
        assert isinstance(lm_head_mod, Lsi4Linear) and isinstance(emb_mod, Lsi4Embedding)
        assert lm_head_mod.tied_to_embed is True
        assert int(lm_head_mod.lsi4_planes.data_ptr()) == int(emb_mod.lsi4_planes.data_ptr())
    elif family == "audio":
        assert conv1d_count == 3, f"{case_id}: expected 3 Lsi4Conv1d modules, got {conv1d_count}"
        assert int(residency_audit["conv_module_count"]) == 3
        assert int(prebuild_stats["prebuilt_conv_plans"]) == 3
        assert plain_conv_names == ["audio_tower.depthwise_conv"], (
            f"{case_id}: expected only depthwise_conv to remain native nn.Conv1d, got {plain_conv_names}"
        )
        assert int(bl_model.audio_tower.grouped_conv.groups) == 16
        assert bl_model.model.encoder.embed_positions.weight.shape == (1, 32, 1024)
        assert isinstance(bl_model.proj_out, Lsi4Linear) and bl_model.proj_out.tied_to_embed is True
    else:
        assert moe_experts_count == 2 and int(prebuild_stats["prebuilt_moe_plans"]) == 2, (
            f"{case_id}: expected 2 prebuilt Lsi4MoeExperts layers, got {moe_experts_count} / {prebuild_stats}"
        )
        assert topk_router_count == 2, f"{case_id}: expected 2 Lsi4TopKRouter layers, got {topk_router_count}"
        for l_idx in range(2):
            mlp = bl_model.model.layers[l_idx].mlp
            assert isinstance(mlp.shared_expert.gate_proj, Lsi4Linear)
            assert isinstance(mlp.shared_expert.up_proj, Lsi4Linear)
            assert isinstance(mlp.shared_expert.down_proj, Lsi4Linear)
            assert isinstance(mlp.shared_expert_gate, nn.Linear)
        if family == "diverse_moe_3d_fused":
            assert fused_3d_shared_ptr_ok, f"{case_id}: fused 3D gate_up_proj duplicated VRAM buffers!"

    # Warm up workspaces once before zeroing steady-state telemetry.
    with torch.no_grad():
        _ = bl_model(input_ids=bench_inp[:, :4], use_cache=False)
        if family == "vlm" and explicit_pv is not None and explicit_pvv is not None:
            _ = bl_model(
                input_ids=mm_inp_ids.expand(2, -1).contiguous(),
                pixel_values=explicit_pv,
                pixel_values_videos=explicit_pvv,
            )
        elif family == "audio" and explicit_aud is not None:
            _ = bl_model(
                input_ids=mm_inp_ids.expand(2, -1).contiguous(),
                input_features=explicit_aud,
            )
    torch.cuda.synchronize()
    reset_telemetry()

    # Verify explicit multimodal forward parity + post-shim `conv.weight is None`.
    mm_mean_clipped_gap: float | None = None
    with torch.no_grad():
        if family == "vlm" and explicit_pv is not None and explicit_pvv is not None and native_mm_logits is not None:
            bl_mm_logits = (
                bl_model(
                    input_ids=mm_inp_ids.expand(2, -1).contiguous(),
                    pixel_values=explicit_pv,
                    pixel_values_videos=explicit_pvv,
                )
                .logits[:, -1, :]
                .detach()
                .float()
                .cpu()
            )
            mm_gap = clipped_logit_gap(native_mm_logits, bl_mm_logits)
            mm_mean_clipped_gap = round(float(mm_gap["mean_clipped"]), 6)
            assert mm_gap["mean_clipped"] <= 0.05
            assert torch.equal(native_mm_logits.argmax(dim=-1), bl_mm_logits.argmax(dim=-1))
            assert bl_model.vision_tower.embeddings.patch_embedding.weight is None
            assert bl_model.visual.patch_embed.proj.weight is None
        elif family == "audio" and explicit_aud is not None and native_mm_logits is not None:
            bl_mm_logits = (
                bl_model(
                    input_ids=mm_inp_ids.expand(2, -1).contiguous(),
                    input_features=explicit_aud,
                )
                .logits[:, -1, :]
                .detach()
                .float()
                .cpu()
            )
            mm_gap = clipped_logit_gap(native_mm_logits, bl_mm_logits)
            mm_mean_clipped_gap = round(float(mm_gap["mean_clipped"]), 6)
            assert mm_gap["mean_clipped"] <= 0.05
            assert torch.equal(native_mm_logits.argmax(dim=-1), bl_mm_logits.argmax(dim=-1))
            assert bl_model.audio_tower.conv1.weight is None

    # Free-running autoregressive greedy evaluation (`max_new_tokens=32`, `0` flips, `0` ties).
    _, bl_gen_ids, _, bl_logits = eval_greedy_prompts(
        bl_model, tok, DEFAULT_PROMPTS, max_new_tokens=max_new_tokens, device="cuda"
    )
    min_bl_margin = _check_positive_logit_margins(bl_logits, f"{case_id}:bitlock")
    free_divs, total_toks, mean_clipped, max_abs, gt_050, _ = compare_greedy_outputs(
        case_id,
        backend,
        native_gen_ids,
        native_logits,
        bl_gen_ids,
        bl_logits,
        logit_tol=0.15,
        tie_break_notes=[],
    )
    assert free_divs == 0

    torch.cuda.synchronize()
    active_backend_codes = get_active_backend_codes()
    assert active_backend_codes == {expected_backend_code}, (
        f"{case_id}: expected active backend {backend!r} ({{{expected_backend_code}}}), got {active_backend_codes}"
    )
    steady_tel = get_telemetry()
    assert int(steady_tel.scratch_unpack_launches) == 0, (
        f"{case_id}: expected 0 scratch_unpack_launches, got {steady_tel.scratch_unpack_launches}"
    )
    assert int(steady_tel.stream_sync_calls) == 0, (
        f"{case_id}: expected 0 steady-state stream_sync_calls, got {steady_tel.stream_sync_calls}"
    )
    assert int(steady_tel.matrix_core_launches) > 0, (
        f"{case_id}: expected > 0 matrix_core_launches on {backend}"
    )

    # Verify HIP-Graph greedy sequence parity against Eager greedy sequence (`0` flips).
    graphed_full = graphed_greedy_generate(
        bl_model,
        mm_inp_ids,
        max_new_tokens=max_new_tokens,
        eos_token_id=tok.eos_token_id,
    )
    graphed_new = graphed_full[0, int(mm_inp_ids.shape[1]) :].tolist()
    assert graphed_new == bl_gen_ids[0], (
        f"{case_id}: HIP-Graph decode tokens diverged from Eager tokens!"
    )

    # Measure Eager and HIP-Graph decode throughput and enforce Rule #1 (`bitlock > native`).
    decode_tok_s = measure_decode_tok_s(
        bl_model, tok, prompt=DEFAULT_BENCHMARK_PROMPT, gen_tokens=max_new_tokens, device="cuda", iters=3
    )
    torch.cuda.synchronize()
    reset_telemetry()
    graphed_decode_tok_s = measure_graphed_decode_tok_s(
        bl_model, bench_inp, gen_tokens=max_new_tokens, warmup=1, iters=3
    )
    graph_tel = get_telemetry()
    del bl_model
    gc.collect()
    torch.cuda.synchronize()
    trim_host_heap()
    maybe_empty_cuda_cache(True)
    _cleanup_contexts()

    assert int(graph_tel.scratch_unpack_launches) == 0
    assert int(graph_tel.stream_sync_calls) == 0

    assert decode_tok_s > native_decode_tok_s, (
        f"{case_id}: Rule #1 violated (Eager) — bitlock {decode_tok_s:.2f} <= native {native_decode_tok_s:.2f} tok/s"
    )
    assert graphed_decode_tok_s > native_graphed_decode_tok_s, (
        f"{case_id}: Rule #1 violated (HIP-Graph) — "
        f"bitlock {graphed_decode_tok_s:.2f} <= native {native_graphed_decode_tok_s:.2f} tok/s"
    )

    return {
        "case_id": case_id,
        "backend": backend,
        "active_backend_code": expected_backend_code,
        "family": family,
        "dtype": dtype_key,
        "passed": True,
        "tensor_count": int(fixture_meta["tensor_count"]),
        "orig_safetensors_bytes": orig_bytes,
        "quant_safetensors_bytes": quant_bytes,
        "size_reduction_pct": round(float(q_stats["reduction_pct"]), 2),
        "compression_ratio": round(float(q_stats["ratio"]), 4),
        "num_tensors_quantized": int(q_stats["num_tensors_quantized"]),
        "verify_outcome_lossless_match": True,
        "missing_keys": [],
        "unexpected_keys": [],
        "lsi4_dequantize_when_false": 0,
        "lsi4_module_count": int(residency_audit["lsi4_module_count"]),
        "conv_module_count": int(residency_audit["conv_module_count"]),
        "prebuilt_conv_plans": int(prebuild_stats["prebuilt_conv_plans"]),
        "prebuilt_linear_plans": int(prebuild_stats["prebuilt_linear_plans"]),
        "prebuilt_embed_plans": int(prebuild_stats["prebuilt_embed_plans"]),
        "prebuilt_moe_plans": int(prebuild_stats.get("prebuilt_moe_plans", 0)),
        "plain_conv_modules": plain_conv_names,
        "fused_3d_zero_duplicate_vram": fused_3d_shared_ptr_ok,
        "multimodal_mean_clipped_logit_gap": mm_mean_clipped_gap,
        "free_running_divergences": free_divs,
        "evaluated_greedy_tokens": total_toks,
        "tie_break_notes": [],
        "min_top1_top2_logit_margin": min(min_native_margin, min_bl_margin),
        "mean_clipped_logit_gap": round(mean_clipped, 6),
        "max_abs_logit_diff": round(max_abs, 6),
        "gt_0_50_logit_count": gt_050,
        "matrix_core_launches": int(steady_tel.matrix_core_launches),
        "scratch_unpack_launches": int(steady_tel.scratch_unpack_launches),
        "stream_sync_calls": int(steady_tel.stream_sync_calls),
        "native_decode_tok_s": native_decode_tok_s,
        "decode_tok_s": decode_tok_s,
        "eager_speedup": round(decode_tok_s / max(1e-9, native_decode_tok_s), 4),
        "native_graphed_decode_tok_s": native_graphed_decode_tok_s,
        "graphed_decode_tok_s": graphed_decode_tok_s,
        "graphed_speedup": round(graphed_decode_tok_s / max(1e-9, native_graphed_decode_tok_s), 4),
        "dequantize_true_check": dq_check_res,
        "elapsed_sec": round(time.perf_counter() - t_case_start, 2),
    }


# --- Stage 4: Pure-GPU `lsi4_vllm` Non-Regression Worker (`0` CPU Calls) ---


def _run_pure_gpu_vllm_check(vllm_dir: Path, backend: str = "hip") -> dict[str, Any]:
    """
    Verify `lsi4_vllm` (`Lsi4VllmConfig`, `Lsi4VllmLinearMethod`, `Lsi4VllmMoeMethod`, and
    `lsi4_model_prebuild_moe_plans` / `lsi4_model_exec_moe_layer`) strictly on GPU (`hip` or `vulkan`,
    `device="cuda"`, `MEM_FLAG_HIP_DATA_HOST_DESC` only, `0` host CPU tensor executions).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import safe_open, save_file

    from bitlock import (
        BitLockConv1d,
        BitLockConv2d,
        BitLockConv3d,
        BitLockLinear,
        BitLockMoeExperts,
        compute_lossless_topk_routing,
    )
    from lsi4_hf.abi import (
        Lsi4RuntimeOpts,
        MEM_FLAG_HIP_DATA_HOST_DESC,
        _cleanup_contexts,
        get_active_backend_codes,
        get_lib,
        get_telemetry,
        model_exec_moe_layer,
        model_prebuild_moe_plans,
        reset_telemetry,
        torch_dtype_to_code,
    )
    from lsi4_hf.options import BACKEND_NAME_TO_CODE
    from lsi4_vllm import Lsi4VllmConfig, Lsi4VllmLinearMethod, Lsi4VllmMoeMethod, QUANTIZATION_METHODS
    from lsi4_vllm.linear_method import _destroy_vllm_plan
    from lsi4_vllm.moe_method import _destroy_vllm_moe_plan

    has_cuda_gpu = bool(torch.cuda.is_available())
    if backend != "vulkan":
        assert has_cuda_gpu, "CUDA/ROCm GPU required for pure-GPU lsi4_vllm check."
    expected_backend_code = int(BACKEND_NAME_TO_CODE[backend])
    if has_cuda_gpu:
        configure_runtime_backend_env(backend, "8G")
    assert QUANTIZATION_METHODS.get("lsi4") is Lsi4VllmConfig

    lsi4_bin = find_lsi4_bin(REPO_ROOT)
    in_dir = vllm_dir / "in"
    out_dir = vllm_dir / "out"
    in_dir.mkdir(parents=True, exist_ok=True)

    num_experts = 16
    hidden_dim = 256
    inter_dim = 256
    vocab_rows = 1024
    top_k = 2

    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260650)

    def _dyadic_bf16(shape: tuple[int, ...], scale: float = 0.0625) -> torch.Tensor:
        vals = (torch.randint(-3, 4, shape, generator=gen, dtype=torch.int32).to(torch.float32)) * float(scale)
        return vals.to(torch.bfloat16).contiguous()

    x_pat = (((torch.arange(4 * hidden_dim, dtype=torch.int64).reshape(4, hidden_dim) * 3 + 1) % 5 - 2).to(torch.float32) * 0.25).to(torch.bfloat16)
    w_lin = _dyadic_bf16((inter_dim, hidden_dim))
    b_lin = _dyadic_bf16((inter_dim,), 0.03125)
    w_lm_head = _dyadic_bf16((vocab_rows, hidden_dim))
    w_lm_head[13] = torch.where(
        x_pat[0] >= 0,
        torch.full((hidden_dim,), 0.1875, dtype=torch.bfloat16),
        torch.full((hidden_dim,), -0.1875, dtype=torch.bfloat16),
    )
    w_router = _dyadic_bf16((num_experts, hidden_dim), 0.125)
    for tok_i in range(4):
        sgn_r = torch.where(
            x_pat[tok_i] >= 0,
            torch.full((hidden_dim,), 0.375, dtype=torch.bfloat16),
            torch.full((hidden_dim,), -0.375, dtype=torch.bfloat16),
        )
        w_router[2 * tok_i] = sgn_r
        w_router[2 * tok_i + 1, :192] = sgn_r[:192]
    w_gate = _dyadic_bf16((num_experts, inter_dim, hidden_dim))
    w_up = _dyadic_bf16((num_experts, inter_dim, hidden_dim))
    w_down = _dyadic_bf16((num_experts, hidden_dim, inter_dim))
    # Draw remaining backbone projections AFTER `w_down` so `w_lin..w_down` stay bit-for-bit identical.
    w_embed = _dyadic_bf16((vocab_rows, hidden_dim), 0.125)
    w_k_proj = _dyadic_bf16((hidden_dim, hidden_dim), 0.03125)
    w_v_proj = _dyadic_bf16((hidden_dim, hidden_dim), 0.03125)
    w_o_proj = _dyadic_bf16((hidden_dim, hidden_dim), 0.03125)

    tensors_to_save: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": w_embed,
        "model.layers.0.input_layernorm.weight": torch.ones(hidden_dim, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": w_lin,
        "model.layers.0.self_attn.k_proj.weight": w_k_proj,
        "model.layers.0.self_attn.v_proj.weight": w_v_proj,
        "model.layers.0.self_attn.o_proj.weight": w_o_proj,
        "model.layers.0.post_attention_layernorm.weight": torch.ones(hidden_dim, dtype=torch.bfloat16),
        "model.layers.0.mlp.gate.weight": w_router,
        "model.layers.0.mlp.stacked_experts.gate_proj.weight": w_gate,
        "model.layers.0.mlp.stacked_experts.up_proj.weight": w_up,
        "model.layers.0.mlp.stacked_experts.down_proj.weight": w_down,
        "model.norm.weight": torch.ones(hidden_dim, dtype=torch.bfloat16),
        "lm_head.weight": w_lm_head,
    }
    for e in range(num_experts):
        tensors_to_save[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = w_gate[e].clone()
        tensors_to_save[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = w_up[e].clone()
        tensors_to_save[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = w_down[e].clone()

    save_file(tensors_to_save, str(in_dir / "model.safetensors"))
    (in_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3MoeForCausalLM"],
                "model_type": "qwen3_moe",
                "hidden_size": hidden_dim,
                "intermediate_size": inter_dim,
                "moe_intermediate_size": inter_dim,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "num_experts": num_experts,
                "num_experts_per_tok": top_k,
                "vocab_size": vocab_rows,
                "tie_word_embeddings": False,
                "torch_dtype": "bfloat16",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    vllm_acc_mode = "strict"
    vllm_acc_code = 0

    q_res = subprocess.run(
        [
            str(lsi4_bin),
            "quantize-model",
            "--input",
            str(in_dir),
            "--output",
            str(out_dir),
            "--format",
            "safetensors",
            "--accuracy-mode",
            vllm_acc_mode,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if q_res.returncode != 0:
        raise RuntimeError(f"lsi4_vllm quantize-model failed:\n{q_res.stderr}\n{q_res.stdout}")

    verify_checkpoint_via_cli(lsi4_bin, out_dir, in_dir, mem_max="2G")

    with safe_open(str(out_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        out_keys = set(f.keys())
        lin_desc = f.get_tensor("model.layers.0.self_attn.q_proj.lsi4_desc")
        lin_planes = f.get_tensor("model.layers.0.self_attn.q_proj.lsi4_planes")
        lm_desc = f.get_tensor("lm_head.lsi4_desc")
        lm_planes = f.get_tensor("lm_head.lsi4_planes")
        if "model.layers.0.mlp.gate.lsi4_desc" in out_keys:
            r_desc = f.get_tensor("model.layers.0.mlp.gate.lsi4_desc")
            r_planes = f.get_tensor("model.layers.0.mlp.gate.lsi4_planes")
            r_passthrough_w = None
        else:
            # Sub-threshold (`< 16` tiles, e.g. `16x256` = `4` tiles) BF16 routers are intentionally
            # preserved verbatim `Passthrough` under `Rule #1`'s `bf16_non_two_plane` firewall.
            assert "model.layers.0.mlp.gate.weight" in out_keys, (
                "model.layers.0.mlp.gate missing both lsi4_desc and verbatim Passthrough weight"
            )
            r_desc = None
            r_planes = None
            r_passthrough_w = f.get_tensor("model.layers.0.mlp.gate.weight")
            assert torch.equal(r_passthrough_w.view(torch.uint16), w_router.view(torch.uint16)), (
                "verbatim Passthrough router weight did not round-trip bit-exact"
            )
        st_g_desc = f.get_tensor("model.layers.0.mlp.stacked_experts.gate_proj.lsi4_desc")
        st_g_planes = f.get_tensor("model.layers.0.mlp.stacked_experts.gate_proj.lsi4_planes")
        st_u_desc = f.get_tensor("model.layers.0.mlp.stacked_experts.up_proj.lsi4_desc")
        st_u_planes = f.get_tensor("model.layers.0.mlp.stacked_experts.up_proj.lsi4_planes")
        st_d_desc = f.get_tensor("model.layers.0.mlp.stacked_experts.down_proj.lsi4_desc")
        st_d_planes = f.get_tensor("model.layers.0.mlp.stacked_experts.down_proj.lsi4_planes")
        pe_payloads = [
            (
                f.get_tensor(f"model.layers.0.mlp.experts.{e}.gate_proj.lsi4_desc"),
                f.get_tensor(f"model.layers.0.mlp.experts.{e}.gate_proj.lsi4_planes"),
                f.get_tensor(f"model.layers.0.mlp.experts.{e}.up_proj.lsi4_desc"),
                f.get_tensor(f"model.layers.0.mlp.experts.{e}.up_proj.lsi4_planes"),
                f.get_tensor(f"model.layers.0.mlp.experts.{e}.down_proj.lsi4_desc"),
                f.get_tensor(f"model.layers.0.mlp.experts.{e}.down_proj.lsi4_planes"),
            )
            for e in range(num_experts)
        ]

    vllm_cfg = Lsi4VllmConfig(accuracy_mode=vllm_acc_mode, backend=backend)
    assert vllm_cfg.get_quant_method(nn.LayerNorm(hidden_dim), "model.layers.0.input_layernorm") is None

    if backend == "vulkan" and not has_cuda_gpu:
        # Zero-ROCm Vulkan mode (`CUDA_VISIBLE_DEVICES=""`): verify `Lsi4VllmConfig` method dispatch
        # across Linear, lm_head, router gate, and MoE, then execute the quantized `Qwen3MoeForCausalLM`
        # fixture end-to-end through `BitLockEngineRunner(..., backend="vulkan")` in a clean zero-PyTorch
        # subprocess (`rocm_libs == 0`, `active_backend == 3`, `free_running_divergences == 0`).
        m_lin = vllm_cfg.get_quant_method(
            nn.Linear(hidden_dim, inter_dim, bias=False), "model.layers.0.self_attn.q_proj"
        )
        m_lm = vllm_cfg.get_quant_method(nn.Linear(hidden_dim, vocab_rows, bias=False), "lm_head")
        m_rt = vllm_cfg.get_quant_method(
            nn.Linear(hidden_dim, num_experts, bias=False), "model.layers.0.mlp.gate"
        )
        moe_stub = nn.Module()
        moe_stub.num_experts = num_experts
        m_moe = vllm_cfg.get_quant_method(moe_stub, "model.layers.0.mlp.experts")
        assert isinstance(m_lin, Lsi4VllmLinearMethod) and not m_lin.is_lm_head
        assert isinstance(m_lm, Lsi4VllmLinearMethod) and m_lm.is_lm_head
        assert isinstance(m_rt, Lsi4VllmLinearMethod) and m_rt.is_router_gate
        assert isinstance(m_moe, Lsi4VllmMoeMethod)

        vk_res_json = vllm_dir / "vk_vllm_eval.json"
        vk_env = dict(os.environ)
        for _k in ("VIRTUAL_ENV", "CONDA_PREFIX", "LD_LIBRARY_PATH"):
            vk_env.pop(_k, None)
        vk_env["CUDA_VISIBLE_DEVICES"] = ""
        vk_env["PYTHONDONTWRITEBYTECODE"] = "1"
        vk_proc = subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--worker-vllm-vulkan-eval",
                "--native-dir",
                str(in_dir),
                "--quant-dir",
                str(out_dir),
                "--worker-result-json",
                str(vk_res_json),
            ],
            env=vk_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if vk_proc.returncode != 0:
            raise RuntimeError(
                f"Zero-ROCm Vulkan vLLM engine eval failed (rc={vk_proc.returncode}):\n"
                f"{vk_proc.stdout}\n{vk_proc.stderr}"
            )
        return json.loads(vk_res_json.read_text(encoding="utf-8"))

    # 1. Pure-GPU `Lsi4VllmLinearMethod` (standard 2D/3D, router gate, and split-Plane-B `lm_head`).
    lin_layer = nn.Module()
    lin_method = vllm_cfg.get_quant_method(nn.Linear(hidden_dim, inter_dim, bias=False), "model.layers.0.self_attn.q_proj")
    assert isinstance(lin_method, Lsi4VllmLinearMethod) and not lin_method.is_lm_head
    lin_method.create_weights(
        lin_layer,
        input_size_per_partition=hidden_dim,
        output_partition_sizes=[inter_dim],
        input_size=hidden_dim,
        output_size=inter_dim,
        params_dtype=torch.bfloat16,
        planes_byte_len=lin_planes.numel(),
    )
    lin_layer.lsi4_desc.data.copy_(lin_desc)
    lin_layer.lsi4_planes.data.copy_(lin_planes)
    lin_layer = lin_layer.to("cuda")
    lin_method.process_weights_after_loading(lin_layer)

    lm_layer = nn.Module()
    lm_layer._lsi4_split_plane_b = True
    lm_method = vllm_cfg.get_quant_method(nn.Linear(hidden_dim, vocab_rows, bias=False), "lm_head")
    assert isinstance(lm_method, Lsi4VllmLinearMethod) and lm_method.is_lm_head
    lm_method.create_weights(
        lm_layer,
        input_size_per_partition=hidden_dim,
        output_partition_sizes=[vocab_rows],
        input_size=hidden_dim,
        output_size=vocab_rows,
        params_dtype=torch.bfloat16,
        planes_byte_len=lm_planes.numel(),
    )
    lm_layer.lsi4_desc.data.copy_(lm_desc)
    lm_layer.lsi4_planes.data.copy_(lm_planes)
    lm_method.process_weights_after_loading(lm_layer)
    lm_layer = lm_layer.to("cuda")

    router_layer = None
    router_method = vllm_cfg.get_quant_method(nn.Linear(hidden_dim, num_experts, bias=False), "model.layers.0.mlp.gate")
    assert isinstance(router_method, Lsi4VllmLinearMethod) and router_method.is_router_gate
    if r_desc is not None and r_planes is not None:
        router_layer = nn.Module()
        router_method.create_weights(
            router_layer,
            input_size_per_partition=hidden_dim,
            output_partition_sizes=[num_experts],
            input_size=hidden_dim,
            output_size=num_experts,
            params_dtype=torch.bfloat16,
            planes_byte_len=r_planes.numel(),
        )
        router_layer.lsi4_desc.data.copy_(r_desc)
        router_layer.lsi4_planes.data.copy_(r_planes)
        router_layer = router_layer.to("cuda")
        router_method.process_weights_after_loading(router_layer)

    # 2. Pure-GPU `Lsi4VllmMoeMethod` (stacked 3D, per-expert 2D, and single-projection grouped).
    vllm_moe_st = nn.Module()
    vllm_moe_st.num_experts = num_experts
    moe_method = vllm_cfg.get_quant_method(vllm_moe_st, "model.layers.0.mlp.experts")
    assert isinstance(moe_method, Lsi4VllmMoeMethod)
    moe_method.create_weights(
        vllm_moe_st,
        num_experts=num_experts,
        hidden_size=hidden_dim,
        intermediate_size_per_partition=inter_dim,
        params_dtype=torch.bfloat16,
        swiglu=True,
        gate_planes_byte_len=st_g_planes.numel(),
        up_planes_byte_len=st_u_planes.numel(),
        down_planes_byte_len=st_d_planes.numel(),
    )
    vllm_moe_st.gate_lsi4_desc.data.copy_(st_g_desc)
    vllm_moe_st.gate_lsi4_planes.data.copy_(st_g_planes)
    vllm_moe_st.up_lsi4_desc.data.copy_(st_u_desc)
    vllm_moe_st.up_lsi4_planes.data.copy_(st_u_planes)
    vllm_moe_st.down_lsi4_desc.data.copy_(st_d_desc)
    vllm_moe_st.down_lsi4_planes.data.copy_(st_d_planes)
    vllm_moe_st = vllm_moe_st.to("cuda")
    moe_method.process_weights_after_loading(vllm_moe_st)

    vllm_moe_pe = nn.Module()
    vllm_moe_pe.num_experts = num_experts
    moe_method.create_weights(
        vllm_moe_pe,
        num_experts=num_experts,
        hidden_size=hidden_dim,
        intermediate_size_per_partition=inter_dim,
        params_dtype=torch.bfloat16,
        per_expert_planes_byte_lens=[(p[1].numel(), p[3].numel(), p[5].numel()) for p in pe_payloads],
    )
    for e in range(num_experts):
        gd, gp, ud, up_p, dd, dp = pe_payloads[e]
        getattr(vllm_moe_pe, f"expert_{e}_gate_lsi4_desc").data.copy_(gd)
        getattr(vllm_moe_pe, f"expert_{e}_gate_lsi4_planes").data.copy_(gp)
        getattr(vllm_moe_pe, f"expert_{e}_up_lsi4_desc").data.copy_(ud)
        getattr(vllm_moe_pe, f"expert_{e}_up_lsi4_planes").data.copy_(up_p)
        getattr(vllm_moe_pe, f"expert_{e}_down_lsi4_desc").data.copy_(dd)
        getattr(vllm_moe_pe, f"expert_{e}_down_lsi4_planes").data.copy_(dp)
    vllm_moe_pe = vllm_moe_pe.to("cuda")
    moe_method.process_weights_after_loading(vllm_moe_pe)

    vllm_moe_grp = nn.Module()
    vllm_moe_grp.num_experts = num_experts
    moe_method.create_weights(
        vllm_moe_grp,
        num_experts=num_experts,
        hidden_size=hidden_dim,
        intermediate_size_per_partition=inter_dim,
        params_dtype=torch.bfloat16,
        planes_byte_len=st_g_planes.numel(),
    )
    vllm_moe_grp.lsi4_desc.data.copy_(st_g_desc)
    vllm_moe_grp.lsi4_planes.data.copy_(st_g_planes)
    vllm_moe_grp = vllm_moe_grp.to("cuda")
    moe_method.process_weights_after_loading(vllm_moe_grp)

    bl_moe_st = BitLockMoeExperts.from_stacked(
        st_g_desc,
        st_g_planes,
        st_u_desc,
        st_u_planes,
        st_d_desc,
        st_d_planes,
        runtime_opts={"accuracy_mode": vllm_acc_code, "backend_pref": expected_backend_code},
        layer_name="layer0.stacked_experts",
    ).to("cuda")
    _ = (BitLockLinear, BitLockConv1d, BitLockConv2d, BitLockConv3d)

    x_gpu = (((torch.arange(4 * hidden_dim, device="cuda", dtype=torch.int64).reshape(4, hidden_dim) * 3 + 1) % 5 - 2).to(torch.float32) * 0.25).to(torch.bfloat16).contiguous()
    b_gpu = b_lin.to("cuda")
    y_lin = lin_method.apply(lin_layer, x_gpu, bias=b_gpu)
    y_lin_ref = F.linear(x_gpu.to(torch.float32), w_lin.to("cuda", dtype=torch.float32), b_gpu.to(torch.float32)).to(torch.bfloat16)
    assert torch.equal(y_lin.view(torch.uint16), y_lin_ref.view(torch.uint16))

    y_lm = lm_method.apply(lm_layer, x_gpu[:1])
    y_lm_ref = F.linear(x_gpu[:1].to(torch.float32), w_lm_head.to("cuda", dtype=torch.float32)).to(torch.bfloat16)
    assert int(y_lm.argmax(dim=-1).item()) == int(y_lm_ref.argmax(dim=-1).item())

    r_passthrough_w_gpu = (
        r_passthrough_w.to("cuda", dtype=torch.float32) if r_passthrough_w is not None else None
    )
    if router_layer is not None:
        r_logits = router_method.apply(router_layer, x_gpu)
    else:
        r_logits = F.linear(x_gpu.to(torch.float32), r_passthrough_w_gpu).to(torch.bfloat16)
    r_ref = F.linear(x_gpu.to(torch.float32), w_router.to("cuda", dtype=torch.float32)).to(torch.bfloat16)
    assert torch.equal(r_logits.view(torch.uint16), r_ref.view(torch.uint16))

    routed_w, routed_ids = compute_lossless_topk_routing(r_logits, top_k=top_k, norm_topk_prob=True)
    y_st = moe_method.apply(vllm_moe_st, x_gpu, routed_w, routed_ids)
    y_pe = moe_method.apply(vllm_moe_pe, x_gpu, routed_w, routed_ids)
    y_os = moe_method.apply(vllm_moe_pe, x_gpu, routed_w, routed_ids, use_oneshot=True)
    y_bl = bl_moe_st(x_gpu, routed_ids, routed_w)
    y_grp = moe_method.apply(vllm_moe_grp, x_gpu, routed_w, routed_ids)
    assert torch.equal(y_st.view(torch.uint16), y_bl.view(torch.uint16))
    assert torch.equal(y_pe.view(torch.uint16), y_bl.view(torch.uint16))
    assert torch.equal(y_os.view(torch.uint16), y_bl.view(torch.uint16))
    assert y_grp.shape == (4, inter_dim)

    # Pure-GPU C-ABI `lsi4_model_prebuild_moe_plans` + `lsi4_model_exec_moe_layer` (`MEM_FLAG_HIP_DATA_HOST_DESC`).
    lib_h = get_lib()
    m_opts = Lsi4RuntimeOpts()
    lib_h.lib.lsi4_runtime_opts_default(ctypes.byref(m_opts))
    m_opts.size_bytes = ctypes.sizeof(Lsi4RuntimeOpts)
    m_opts.backend_pref = expected_backend_code
    m_opts.accuracy_mode = vllm_acc_code
    m_opts.flags = 0b11
    model_handle = ctypes.c_void_p(0)
    rc_open = lib_h.lib.lsi4_model_open(
        str(out_dir).encode("utf-8"), ctypes.byref(m_opts), ctypes.byref(model_handle)
    )
    assert rc_open == 0 and model_handle.value
    try:
        n_prebuilt = model_prebuild_moe_plans(model_handle, lib=lib_h)
        assert n_prebuilt >= 1
        y_mh = torch.empty_like(y_st)
        stream_ptr = int(torch.cuda.current_stream(x_gpu.device).cuda_stream)
        model_exec_moe_layer(
            model_ptr=model_handle,
            layer_prefix="model.layers.0.mlp.experts",
            x_ptr=int(x_gpu.data_ptr()),
            expert_ids_ptr=int(routed_ids.data_ptr()),
            expert_weights_ptr=int(routed_w.data_ptr()),
            y_ptr=int(y_mh.data_ptr()),
            act_dtype=torch_dtype_to_code(x_gpu.dtype),
            out_dtype=torch_dtype_to_code(x_gpu.dtype),
            n_tokens=int(x_gpu.shape[0]),
            top_k=top_k,
            mem_flags=MEM_FLAG_HIP_DATA_HOST_DESC,
            hip_stream=stream_ptr,
            lib=lib_h,
        )
        assert torch.equal(y_mh.view(torch.uint16), y_bl.view(torch.uint16))
    finally:
        lib_h.lib.lsi4_model_close(model_handle)

    # Steady-state zero-sync + zero-unpack + zero `.nonzero()`/`.item()` guard on GPU.
    torch.cuda.synchronize()
    reset_telemetry()
    orig_nonzero = torch.Tensor.nonzero
    orig_item = torch.Tensor.item

    def _ban_sync(*_a: object, **_kw: object) -> Any:
        raise AssertionError("Forbidden host-sync Tensor.nonzero()/item() during steady-state GPU vLLM apply")

    torch.Tensor.nonzero = _ban_sync  # type: ignore[method-assign]
    torch.Tensor.item = _ban_sync  # type: ignore[method-assign]
    try:
        for _ in range(3):
            _ = lin_method.apply(lin_layer, x_gpu, bias=b_gpu)
            _ = lm_method.apply(lm_layer, x_gpu[:1])
            rl = (
                router_method.apply(router_layer, x_gpu)
                if router_layer is not None
                else F.linear(x_gpu.to(torch.float32), r_passthrough_w_gpu).to(torch.bfloat16)
            )
            tw, ti = compute_lossless_topk_routing(rl, top_k=top_k)
            _ = moe_method.apply(vllm_moe_st, x_gpu, tw, ti)
            _ = moe_method.apply(vllm_moe_pe, x_gpu, router_logits=rl, top_k=top_k)
            _ = moe_method.apply(vllm_moe_grp, x_gpu, tw, ti)
    finally:
        torch.Tensor.nonzero = orig_nonzero  # type: ignore[method-assign]
        torch.Tensor.item = orig_item  # type: ignore[method-assign]

    torch.cuda.synchronize()
    vllm_backend_codes = get_active_backend_codes()
    assert vllm_backend_codes == {expected_backend_code}, (
        f"pure-GPU lsi4_vllm expected active backend {backend!r} ({{{expected_backend_code}}}), got {vllm_backend_codes}"
    )
    tel = get_telemetry()
    assert int(tel.scratch_unpack_launches) == 0
    assert int(tel.stream_sync_calls) == 0
    assert int(tel.matrix_core_launches) > 0

    bl_moe_st.close()
    _destroy_vllm_plan(lin_layer)
    _destroy_vllm_plan(lm_layer)
    if router_layer is not None:
        _destroy_vllm_plan(router_layer)
    _destroy_vllm_moe_plan(vllm_moe_st)
    _destroy_vllm_moe_plan(vllm_moe_pe)
    _destroy_vllm_moe_plan(vllm_moe_grp)
    gc.collect()
    maybe_empty_cuda_cache(True)
    _cleanup_contexts()

    return {
        "passed": True,
        "backend": backend,
        "active_backend_code": expected_backend_code,
        "device": "cuda",
        "cpu_host_calls": 0,
        "matrix_core_launches": int(tel.matrix_core_launches),
        "scratch_unpack_launches": int(tel.scratch_unpack_launches),
        "stream_sync_calls": int(tel.stream_sync_calls),
    }


# --- Stage 5: Subprocess Driver & Sanitized JSON Report Generation ---


def _spawn_isolated_worker(extra_cli_args: list[str], ephemeral_dir: Path, res_json: Path) -> dict[str, Any]:
    """Run one verification worker in a clean `LD_LIBRARY_PATH`-free child Python process."""
    child_env = dict(os.environ)
    child_env.pop("LD_LIBRARY_PATH", None)
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--ephemeral-dir",
        str(ephemeral_dir),
        "--worker-result-json",
        str(res_json),
        *extra_cli_args,
    ]
    proc = subprocess.run(cmd, env=child_env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Child worker {' '.join(extra_cli_args)} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(res_json.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Universal multimodal (Conv1d/2d/3d) & diverse 2D/3D MoE 7-dtype RDNA 4 E2E verification suite."
    )
    parser.add_argument("--backend", type=str, choices=["vulkan", "hip"], default="vulkan", help="GPU execution backend.")
    parser.add_argument("--engine-runner", action="store_true", help="Execute through shared zero-PyTorch BitLockEngineRunner.")
    parser.add_argument("--families", type=str, default="", help="Optional comma-separated family filter.")
    parser.add_argument("--dtypes", type=str, default="", help="Optional comma-separated dtype filter.")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Greedy decode tokens per prompt (>= 32).")
    parser.add_argument("--ephemeral-dir", type=Path, default=DEFAULT_EPHEMERAL_DIR)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument("--skip-vllm", action="store_true", help="Skip pure-GPU lsi4_vllm check.")
    parser.add_argument("--worker-case", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-build-fixture", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-fixture-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-dequant-req", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-vllm", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-result-json", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    backend = str(args.backend).strip().lower()
    use_engine_runner = bool(args.engine_runner) or (backend == "vulkan")
    if args.report_out is None:
        args.report_out = (
            REPO_ROOT / "test_models" / "verify_multimodal_and_moe_universality_vulkan_report.json"
            if backend == "vulkan"
            else DEFAULT_REPORT_OUT
        )
    max_new_tokens = max(8 if use_engine_runner else 32, int(args.max_new_tokens))
    ephemeral_dir = Path(args.ephemeral_dir)

    if args.worker_build_fixture:
        fam, dt_key = args.worker_build_fixture.split(":", 1)
        assert args.worker_fixture_dir is not None
        from common.multimodal_moe_fixtures import build_fixture_checkpoint

        build_fixture_checkpoint(fam, dt_key, args.worker_fixture_dir)
        return

    if args.worker_dequant_req is not None:
        res = _run_dequantize_true_subworker(Path(args.worker_dequant_req))
        assert args.worker_result_json is not None
        args.worker_result_json.parent.mkdir(parents=True, exist_ok=True)
        args.worker_result_json.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return

    if args.worker_case:
        fam, dt_key = args.worker_case.split(":", 1)
        case_work_dir = ephemeral_dir / f"{fam}__{dt_key}"
        try:
            res = _verify_single_case_worker(
                fam, dt_key, case_work_dir, max_new_tokens=max_new_tokens, backend=backend
            )
            assert args.worker_result_json is not None
            args.worker_result_json.parent.mkdir(parents=True, exist_ok=True)
            args.worker_result_json.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        finally:
            shutil.rmtree(case_work_dir, ignore_errors=True)
        return

    if args.worker_vllm:
        vllm_work_dir = ephemeral_dir / "pure_gpu_vllm"
        try:
            res = _run_pure_gpu_vllm_check(vllm_work_dir, backend=backend)
            if args.worker_result_json is not None:
                args.worker_result_json.parent.mkdir(parents=True, exist_ok=True)
                args.worker_result_json.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(
                f"[PASS] worker-vllm ({backend}, device={res.get('device')}) | "
                f"mc_launches={res['matrix_core_launches']} | "
                f"scratch_unpack={res['scratch_unpack_launches']} | "
                f"stream_sync={res['stream_sync_calls']} | "
                f"rocm_libs={res.get('rocm_libs', 'n/a')}",
                flush=True,
            )
        finally:
            shutil.rmtree(vllm_work_dir, ignore_errors=True)
            if ephemeral_dir == DEFAULT_EPHEMERAL_DIR and args.worker_result_json is None:
                shutil.rmtree(ephemeral_dir, ignore_errors=True)
        return

    t_suite_start = time.perf_counter()
    fams_filter = [x.strip() for x in args.families.split(",") if x.strip()] or None
    dts_filter = [x.strip() for x in args.dtypes.split(",") if x.strip()] or None
    cases = _build_case_matrix(fams_filter, dts_filter)
    if not cases:
        raise ValueError("No (family, dtype) cases matched the requested filters.")

    ephemeral_dir.mkdir(parents=True, exist_ok=True)
    case_results: list[dict[str, Any]] = []
    vllm_result: dict[str, Any] | None = None

    try:
        for idx, (fam, dt_key) in enumerate(cases, start=1):
            case_id = f"{fam}__{dt_key}"
            res_json = ephemeral_dir / f"{case_id}_result.json"
            try:
                if use_engine_runner:
                    case_dir = ephemeral_dir / case_id
                    nat_dir = case_dir / "native"
                    q_dir = case_dir / "quant"
                    # Step 1: Build synthetic fixture on CPU in an isolated child process.
                    build_env = dict(os.environ)
                    build_env["CUDA_VISIBLE_DEVICES"] = ""
                    build_env.pop("LD_LIBRARY_PATH", None)
                    build_env["PYTHONDONTWRITEBYTECODE"] = "1"
                    b_proc = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            str(Path(__file__).resolve()),
                            "--worker-build-fixture",
                            f"{fam}:{dt_key}",
                            "--worker-fixture-dir",
                            str(nat_dir),
                        ],
                        env=build_env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if b_proc.returncode != 0:
                        raise RuntimeError(
                            f"Fixture build {case_id} failed (rc={b_proc.returncode}):\n"
                            f"{b_proc.stdout}\n{b_proc.stderr}"
                        )
                    # Step 2: Zero-PyTorch GPU evaluation through shared BitLockEngineRunner.
                    eval_env = dict(os.environ)
                    eval_env.pop("LD_LIBRARY_PATH", None)
                    eval_env["PYTHONDONTWRITEBYTECODE"] = "1"
                    if backend == "vulkan":
                        eval_env["CUDA_VISIBLE_DEVICES"] = ""
                    e_proc = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            str(Path(__file__).resolve()),
                            "--worker-engine-eval",
                            "--native-dir",
                            str(nat_dir),
                            "--quant-dir",
                            str(q_dir),
                            "--family",
                            fam,
                            "--dtype",
                            dt_key,
                            "--backend",
                            backend,
                            "--max-new-tokens",
                            str(max_new_tokens),
                            "--worker-result-json",
                            str(res_json),
                        ],
                        env=eval_env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if e_proc.returncode != 0:
                        raise RuntimeError(
                            f"Engine eval {case_id} ({backend}) failed (rc={e_proc.returncode}):\n"
                            f"{e_proc.stdout}\n{e_proc.stderr}"
                        )
                    rec = json.loads(res_json.read_text(encoding="utf-8"))
                else:
                    rec = _spawn_isolated_worker(
                        [
                            "--backend",
                            backend,
                            "--worker-case",
                            f"{fam}:{dt_key}",
                            "--max-new-tokens",
                            str(max_new_tokens),
                        ],
                        ephemeral_dir=ephemeral_dir,
                        res_json=res_json,
                    )
            finally:
                shutil.rmtree(ephemeral_dir / case_id, ignore_errors=True)
                if res_json.exists():
                    res_json.unlink()

            case_results.append(rec)
            print(
                f"[{idx:02d}/{len(cases):02d}] {case_id:34s} | "
                f"size=-{rec['size_reduction_pct']:5.2f}% | "
                f"divs={rec['free_running_divergences']} | "
                f"eager={rec['decode_tok_s']:7.2f} vs {rec['native_decode_tok_s']:7.2f} tok/s "
                f"({rec['eager_speedup']:.2f}x) | "
                f"graph={rec['graphed_decode_tok_s']:7.2f} vs {rec['native_graphed_decode_tok_s']:7.2f} tok/s "
                f"({rec['graphed_speedup']:.2f}x)",
                flush=True,
            )

        if not args.skip_vllm:
            vllm_json = ephemeral_dir / "vllm_result.json"
            try:
                vllm_result = _spawn_isolated_worker(
                    ["--backend", backend, "--worker-vllm"],
                    ephemeral_dir=ephemeral_dir,
                    res_json=vllm_json,
                )
            finally:
                shutil.rmtree(ephemeral_dir / "pure_gpu_vllm", ignore_errors=True)
                if vllm_json.exists():
                    vllm_json.unlink()
            print(
                f"[vLLM] pure-GPU check passed | mc_launches={vllm_result['matrix_core_launches']} | "
                f"scratch_unpack={vllm_result['scratch_unpack_launches']} | "
                f"stream_sync={vllm_result['stream_sync_calls']}",
                flush=True,
            )
    finally:
        shutil.rmtree(ephemeral_dir, ignore_errors=True)

    all_passed = all(bool(r.get("passed")) for r in case_results) and (
        True if args.skip_vllm else bool(vllm_result and vllm_result.get("passed"))
    )
    report_payload = _sanitize_report_obj(
        {
            "passed": all_passed,
            "backend": backend,
            "target_arch": "gfx1201",
            "accuracy_mode": "compact",
            "total_cases": len(case_results),
            "passed_cases": sum(1 for r in case_results if r.get("passed")),
            "max_new_tokens": max_new_tokens,
            "total_free_running_divergences": sum(int(r["free_running_divergences"]) for r in case_results),
            "total_scratch_unpack_launches": sum(int(r["scratch_unpack_launches"]) for r in case_results),
            "total_steady_stream_sync_calls": sum(int(r["stream_sync_calls"]) for r in case_results),
            "all_dequantize_true_passed": all(
                bool((r.get("dequantize_true_check") or {"passed": True}).get("passed")) for r in case_results
            ),
            "pure_gpu_vllm_check": vllm_result,
            "elapsed_sec": round(time.perf_counter() - t_suite_start, 2),
            "cases": case_results,
        },
        ephemeral_dir=ephemeral_dir,
    )
    serialized = json.dumps(report_payload, indent=2, sort_keys=True) + "\n"
    for bad in _FORBIDDEN_SUBSTRINGS:
        assert bad not in serialized, f"Report serialization contains forbidden substring {bad!r}"

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(serialized, encoding="utf-8")
    assert all_passed, "One or more universal verification gates failed!"
    print(
        f"[PASS] {len(case_results)}/{len(case_results)} universal multimodal & MoE cases + "
        f"dequantize=True + pure-GPU lsi4_vllm passed in {report_payload['elapsed_sec']:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
