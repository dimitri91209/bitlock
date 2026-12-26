# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Zero-PyTorch, zero-ROCm Python bindings (`BitLockEngineRunner`) for the shared backend-agnostic
full-model GPU execution engine (`engine/src/runtime/model_runner.rs` via `libbitlock.so`).

Design invariant:
  This module imports strictly Python standard-library modules (`ctypes`, `json`, `os`, `pathlib`,
  `sys`) and optional pure-Rust `tokenizers` — it NEVER imports `torch` or touches `torch.cuda`,
  guaranteeing zero `libamdhip64.so` dynamic library loads under `--backend vulkan` with
  `CUDA_VISIBLE_DEVICES="" env -u LD_LIBRARY_PATH`.

Used by:
  - `integrations/bitlock/__init__.py`
  - `scripts/run_canonical_benchmark.py`
Calls:
  - `libbitlock.so:bitlock_model_runner_{create,destroy,info,reset_telemetry,get_telemetry,generate_greedy,benchmark_decode}`.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

BACKEND_NAME_TO_CODE: dict[str, int] = {
    "auto": 0,
    "cpu": 1,
    "hip": 2,
    "rocm": 2,
    "vulkan": 3,
    "vk": 3,
}

ARCH_CODE_TO_NAME: dict[int, str] = {
    0: "Llama",
    1: "GPTNeoX",
    2: "Olmoe",
    3: "UniversalVlm",
    4: "UniversalAudio",
    5: "UniversalDiverseMoe",
}

ROCM_MAP_TOKENS: tuple[str, ...] = (
    "libamdhip64",
    "libhipblas",
    "librocblas",
    "librocm",
    "libhsa-runtime",
)


class BitLockModelRunnerInfoC(ctypes.Structure):
    """Exact 64-byte C-ABI structure matching `include/bitlock_runtime.h::BitLockModelRunnerInfo`."""

    _fields_ = [
        ("active_backend", ctypes.c_uint32),
        ("arch_code", ctypes.c_uint32),
        ("is_bitlock_checkpoint", ctypes.c_uint32),
        ("act_dtype", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("bitlock_plan_count", ctypes.c_uint32),
        ("native_raw_op_count", ctypes.c_uint32),
        ("weight_vram_bytes", ctypes.c_uint64),
        ("checkpoint_disk_bytes", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64),
    ]


class BitLockRuntimeTelemetryC(ctypes.Structure):
    """Exact 56-byte C-ABI structure matching `include/bitlock_runtime.h::BitLockRuntimeTelemetry`."""

    _fields_ = [
        ("matrix_core_launches", ctypes.c_uint64),
        ("h64_act_quant_launches", ctypes.c_uint64),
        ("act_cache_hits", ctypes.c_uint64),
        ("embed_gpu_launches", ctypes.c_uint64),
        ("hipblaslt_float_launches", ctypes.c_uint64),
        ("scratch_unpack_launches", ctypes.c_uint64),
        ("stream_sync_calls", ctypes.c_uint64),
    ]


assert ctypes.sizeof(BitLockModelRunnerInfoC) == 64
assert ctypes.sizeof(BitLockRuntimeTelemetryC) == 56

_RUNNER_LIB_CACHE: ctypes.CDLL | None = None


def _platform_shared_lib_names() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("bitlock.dll",)
    if sys.platform == "darwin":
        return ("libbitlock.dylib",)
    return ("libbitlock.so",)


def _find_libbitlock_so() -> Path:
    env_p = os.environ.get("BITLOCK_LIB_PATH") or os.environ.get("LIBBITLOCK_PATH")
    if env_p:
        p = Path(env_p)
        if p.is_file():
            return p
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parents[1]
    lib_names = _platform_shared_lib_names()
    search_dirs = (
        pkg_dir,
        repo_root / "engine" / "target" / "release",
        repo_root / "engine" / "bin",
        repo_root / "engine" / "target" / "debug",
    )
    cands = [
        d / name
        for d in search_dirs
        for name in lib_names
        if (d / name).is_file()
    ]
    if cands:
        return max(cands, key=lambda p: p.stat().st_mtime_ns)
    names_fmt = "/".join(lib_names)
    raise FileNotFoundError(
        f"{names_fmt} not found; build with `cargo build --release --offline` inside engine/"
    )


def _get_runner_lib() -> ctypes.CDLL:
    global _RUNNER_LIB_CACHE
    if _RUNNER_LIB_CACHE is not None:
        return _RUNNER_LIB_CACHE
    c = ctypes.CDLL(str(_find_libbitlock_so()))
    c_void_p = ctypes.c_void_p
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    c_i32 = ctypes.c_int32
    c_f32 = ctypes.c_float
    c_f64 = ctypes.c_double

    c.bitlock_last_error.argtypes = []
    c.bitlock_last_error.restype = ctypes.c_char_p

    c.bitlock_model_runner_create.argtypes = [ctypes.c_char_p, c_u32, c_u32, c_u64]
    c.bitlock_model_runner_create.restype = c_void_p

    c.bitlock_model_runner_destroy.argtypes = [c_void_p]
    c.bitlock_model_runner_destroy.restype = None

    c.bitlock_model_runner_info.argtypes = [c_void_p, ctypes.POINTER(BitLockModelRunnerInfoC)]
    c.bitlock_model_runner_info.restype = c_i32

    c.bitlock_model_runner_reset_telemetry.argtypes = [c_void_p]
    c.bitlock_model_runner_reset_telemetry.restype = c_i32

    c.bitlock_model_runner_get_telemetry.argtypes = [
        c_void_p,
        ctypes.POINTER(BitLockRuntimeTelemetryC),
    ]
    c.bitlock_model_runner_get_telemetry.restype = c_i32

    c.bitlock_model_runner_generate_greedy.argtypes = [
        c_void_p,
        ctypes.POINTER(c_u32),
        c_u32,
        c_u32,
        c_u32,
        ctypes.POINTER(c_u32),
        ctypes.POINTER(c_f32),
        ctypes.POINTER(c_f64),
        ctypes.POINTER(c_f64),
    ]
    c.bitlock_model_runner_generate_greedy.restype = c_i32

    c.bitlock_model_runner_benchmark_decode.argtypes = [
        c_void_p,
        ctypes.POINTER(c_u32),
        c_u32,
        c_u32,
        c_u32,
        c_u32,
        c_u32,
        ctypes.POINTER(c_f64),
        ctypes.POINTER(c_f64),
        ctypes.POINTER(c_f64),
    ]
    c.bitlock_model_runner_benchmark_decode.restype = c_i32

    _RUNNER_LIB_CACHE = c
    return c


def _last_error(lib: ctypes.CDLL) -> str:
    raw = lib.bitlock_last_error()
    return raw.decode("utf-8", errors="replace") if raw else "unknown libbitlock error"


def scan_loaded_rocm_libraries() -> list[str]:
    """Return sorted unique ROCm/HIP shared libraries currently mapped in `/proc/self/maps`."""
    maps_path = Path("/proc/self/maps")
    if not maps_path.is_file():
        return []
    found: set[str] = set()
    for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        tail = parts[-1]
        low = tail.lower()
        if any(tok in low for tok in ROCM_MAP_TOKENS):
            found.add(tail)
    return sorted(found)


def assert_zero_rocm_loaded(strict_no_torch: bool = False) -> None:
    """
    Verify that zero ROCm/HIP libraries (`libamdhip64.so`, `libhipblas*`, `librocblas*`, etc.)
    are loaded into the current process, and optionally that `torch` was never imported.
    """
    rocm_libs = scan_loaded_rocm_libraries()
    if rocm_libs:
        raise RuntimeError(
            f"Expected zero ROCm/HIP libraries on Vulkan backend, found: {rocm_libs}"
        )
    if strict_no_torch and "torch" in sys.modules:
        raise RuntimeError("Expected zero torch imports on pure-Vulkan engine runner path")


def encode_prompt_ids(model_dir: str | Path, prompt: str) -> list[int]:
    """
    Tokenize a text prompt without importing `torch`, using pure-Rust `tokenizers` (`tokenizer.json`)
    with fallback to `vocab.json` or deterministic byte tokens for synthetic fixtures.
    """
    mdir = Path(model_dir)
    tok_json = mdir / "tokenizer.json"
    if tok_json.is_file():
        try:
            from tokenizers import Tokenizer  # pure Rust, zero torch/ROCm dependency

            tok = Tokenizer.from_file(str(tok_json))
            ids = list(tok.encode(prompt).ids)
            if ids:
                return [int(x) for x in ids]
        except ImportError as exc:
            raise RuntimeError(
                f"tokenizer.json found at {tok_json}, but Python 'tokenizers' package is not installed in {sys.executable}; "
                "run with the approved venv Python so BPE prompts are not silently degraded to <unk>"
            ) from exc
        except Exception:
            pass
    # Fallback for custom/word-level synthetic fixture tokenizers without tokenizer.json
    vocab_json = mdir / "vocab.json"
    if vocab_json.is_file():
        vocab = json.loads(vocab_json.read_text(encoding="utf-8"))
        unk = int(vocab.get("<unk>", vocab.get("[UNK]", 0)))
        bos = vocab.get("<s>", vocab.get("<|bos|>", None))
        out: list[int] = [int(bos)] if bos is not None else []
        for word in prompt.strip().split():
            if word in vocab:
                out.append(int(vocab[word]))
            else:
                out.append(unk)
        if out:
            return out
    # Deterministic byte-modulo fallback bounded by vocab_size
    cfg_p = mdir / "config.json"
    vocab_sz = 256
    if cfg_p.is_file():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        vocab_sz = int(
            cfg.get("vocab_size")
            or cfg.get("text_config", {}).get("vocab_size")
            or 256
        )
    return [1 + (b % max(1, vocab_sz - 1)) for b in prompt.encode("utf-8")[:64]] or [1]


class BitLockEngineRunner:
    """
    Zero-PyTorch full-model GPU execution handle backed directly by `libbitlock.so::BitLockModelRunner`
    on either `--backend vulkan` (zero ROCm/HIP) or `--backend hip` (AMD RDNA 4).
    """

    def __init__(
        self,
        model_dir: str | Path,
        backend: str = "vulkan",
        max_seq_len: int = 256,
        vram_budget_bytes: int = 0,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.backend = backend.strip().lower()
        if self.backend not in BACKEND_NAME_TO_CODE:
            raise ValueError(f"Unsupported backend '{backend}' (expected vulkan|hip)")
        self.backend_code = BACKEND_NAME_TO_CODE[self.backend]
        self._lib = _get_runner_lib()
        self._handle = self._lib.bitlock_model_runner_create(
            str(self.model_dir).encode("utf-8"),
            ctypes.c_uint32(self.backend_code),
            ctypes.c_uint32(int(max_seq_len)),
            ctypes.c_uint64(int(vram_budget_bytes)),
        )
        if not self._handle:
            raise RuntimeError(
                f"bitlock_model_runner_create({self.model_dir}, backend={self.backend}) failed: "
                f"{_last_error(self._lib)}"
            )
        self._info = self._read_info()

    def _read_info(self) -> dict[str, Any]:
        c_info = BitLockModelRunnerInfoC()
        rc = self._lib.bitlock_model_runner_info(self._handle, ctypes.byref(c_info))
        if rc != 0:
            raise RuntimeError(f"bitlock_model_runner_info failed: {_last_error(self._lib)}")
        return {
            "active_backend": int(c_info.active_backend),
            "arch_code": int(c_info.arch_code),
            "arch_name": ARCH_CODE_TO_NAME.get(int(c_info.arch_code), "Unknown"),
            "is_bitlock_checkpoint": bool(c_info.is_bitlock_checkpoint),
            "act_dtype": int(c_info.act_dtype),
            "vocab_size": int(c_info.vocab_size),
            "hidden_size": int(c_info.hidden_size),
            "num_layers": int(c_info.num_layers),
            "max_seq_len": int(c_info.max_seq_len),
            "bitlock_plan_count": int(c_info.bitlock_plan_count),
            "native_raw_op_count": int(c_info.native_raw_op_count),
            "weight_vram_bytes": int(c_info.weight_vram_bytes),
            "checkpoint_disk_bytes": int(c_info.checkpoint_disk_bytes),
        }

    def info(self) -> dict[str, Any]:
        return dict(self._info)

    def reset_telemetry(self) -> None:
        rc = self._lib.bitlock_model_runner_reset_telemetry(self._handle)
        if rc != 0:
            raise RuntimeError(f"bitlock_model_runner_reset_telemetry failed: {_last_error(self._lib)}")

    def get_telemetry(self) -> dict[str, int]:
        tel = BitLockRuntimeTelemetryC()
        rc = self._lib.bitlock_model_runner_get_telemetry(self._handle, ctypes.byref(tel))
        if rc != 0:
            raise RuntimeError(f"bitlock_model_runner_get_telemetry failed: {_last_error(self._lib)}")
        return {
            "matrix_core_launches": int(tel.matrix_core_launches),
            "h64_act_quant_launches": int(tel.h64_act_quant_launches),
            "act_cache_hits": int(tel.act_cache_hits),
            "embed_gpu_launches": int(tel.embed_gpu_launches),
            "hipblaslt_float_launches": int(tel.hipblaslt_float_launches),
            "scratch_unpack_launches": int(tel.scratch_unpack_launches),
            "stream_sync_calls": int(tel.stream_sync_calls),
        }

    def generate_greedy(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 32,
        use_graph: bool = False,
        return_first_logits: bool = False,
    ) -> dict[str, Any]:
        pids = [int(x) for x in prompt_ids]
        p_arr = (ctypes.c_uint32 * len(pids))(*pids)
        out_toks = (ctypes.c_uint32 * max(1, int(max_new_tokens)))()
        vocab = int(self._info["vocab_size"])
        logits_arr = (ctypes.c_float * vocab)() if return_first_logits else None
        prefill_ms = ctypes.c_double(0.0)
        decode_ms = ctypes.c_double(0.0)
        rc = self._lib.bitlock_model_runner_generate_greedy(
            self._handle,
            p_arr,
            ctypes.c_uint32(len(pids)),
            ctypes.c_uint32(int(max_new_tokens)),
            ctypes.c_uint32(1 if use_graph else 0),
            out_toks,
            logits_arr if logits_arr is not None else ctypes.POINTER(ctypes.c_float)(),
            ctypes.byref(prefill_ms),
            ctypes.byref(decode_ms),
        )
        if rc != 0:
            raise RuntimeError(f"bitlock_model_runner_generate_greedy failed: {_last_error(self._lib)}")
        res: dict[str, Any] = {
            "generated_tokens": [int(out_toks[i]) for i in range(int(max_new_tokens))],
            "prefill_ms": float(prefill_ms.value),
            "decode_ms": float(decode_ms.value),
        }
        if logits_arr is not None:
            res["first_step_logits"] = [float(logits_arr[i]) for i in range(vocab)]
        return res

    def eval_greedy_prompts(
        self,
        prompts_or_ids: Sequence[str | Sequence[int]],
        max_new_tokens: int = 32,
        use_graph: bool = False,
        return_first_logits: bool = True,
    ) -> tuple[list[list[int]], list[list[float]]]:
        all_tokens: list[list[int]] = []
        all_logits: list[list[float]] = []
        for item in prompts_or_ids:
            pids = encode_prompt_ids(self.model_dir, item) if isinstance(item, str) else list(item)
            r = self.generate_greedy(
                pids,
                max_new_tokens=max_new_tokens,
                use_graph=use_graph,
                return_first_logits=return_first_logits,
            )
            all_tokens.append(r["generated_tokens"])
            if return_first_logits:
                all_logits.append(r["first_step_logits"])
        return all_tokens, all_logits

    def measure_decode_tok_s(
        self,
        prompt_ids: Sequence[int],
        gen_tokens: int = 32,
        warmup_ms: int = 150,
        min_iters: int = 8,
        use_graph: bool = False,
    ) -> dict[str, float]:
        pids = [int(x) for x in prompt_ids]
        p_arr = (ctypes.c_uint32 * len(pids))(*pids)
        tok_s = ctypes.c_double(0.0)
        mean_tok_s = ctypes.c_double(0.0)
        med_ms = ctypes.c_double(0.0)
        rc = self._lib.bitlock_model_runner_benchmark_decode(
            self._handle,
            p_arr,
            ctypes.c_uint32(len(pids)),
            ctypes.c_uint32(int(gen_tokens)),
            ctypes.c_uint32(int(warmup_ms)),
            ctypes.c_uint32(int(min_iters)),
            ctypes.c_uint32(1 if use_graph else 0),
            ctypes.byref(tok_s),
            ctypes.byref(mean_tok_s),
            ctypes.byref(med_ms),
        )
        if rc != 0:
            raise RuntimeError(f"bitlock_model_runner_benchmark_decode failed: {_last_error(self._lib)}")
        return {
            "tok_per_sec": float(tok_s.value),
            "mean_tok_per_sec": float(mean_tok_s.value),
            "median_iter_ms": float(med_ms.value),
        }

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.bitlock_model_runner_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> BitLockEngineRunner:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _sample_stats(samples: Sequence[float]) -> dict[str, Any]:
    """Return `{median, min, max, samples}` for timing samples (sorted-order median, no float sums)."""
    vals = sorted(float(v) for v in samples)
    if not vals:
        return {"median": 0.0, "min": 0.0, "max": 0.0, "samples": []}
    return {"median": vals[len(vals) // 2], "min": vals[0], "max": vals[-1], "samples": [float(v) for v in samples]}


def count_token_divergences(
    reference: Sequence[Sequence[int]],
    candidate: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """
    Compare free-running greedy token lists prompt by prompt over the reference length.
    A reference that stopped early at EOS (`len(ref) < len(cand)`) is compared up to `len(ref)`;
    a truncated candidate (`len(cand) < len(ref)`) counts all missing tokens (`len(ref) - len(cand)`)
    as divergences so truncated/empty outputs never pass silently.
    """
    diff_positions = 0
    diverged_prompts = 0
    total = 0
    first_idx: list[int | None] = []
    n_prompts = max(len(reference), len(candidate))
    for p_idx in range(n_prompts):
        if p_idx >= len(reference) or p_idx >= len(candidate):
            rem = len(reference[p_idx]) if p_idx < len(reference) else max(1, len(candidate[p_idx]))
            diff_positions += rem
            total += rem
            diverged_prompts += 1
            first_idx.append(0)
            continue
        ref = reference[p_idx]
        cand = candidate[p_idx]
        n_common = min(len(ref), len(cand))
        first: int | None = None
        for i in range(n_common):
            total += 1
            if int(ref[i]) != int(cand[i]):
                diff_positions += 1
                if first is None:
                    first = i
        if len(cand) < len(ref):
            missing = len(ref) - len(cand)
            total += missing
            diff_positions += missing
            if first is None:
                first = n_common
        if first is not None:
            diverged_prompts += 1
        first_idx.append(first)
    return {
        "diff_positions": diff_positions,
        "diverged_prompts": diverged_prompts,
        "compared_tokens": total,
        "first_divergence_index": first_idx,
    }


def _build_ttft_dict(r: BitLockEngineRunner, ttft_prompt_ids: Sequence[int] | None, reps: int) -> dict[str, Any] | None:
    """Measure TTFT (`ms`) and prefill throughput (`tok/s`) on `ttft_prompt_ids` after 1 warmup pass."""
    if not ttft_prompt_ids:
        return None
    tp = [int(x) for x in ttft_prompt_ids]
    r.generate_greedy(tp, max_new_tokens=1)
    ttft_ms = [r.generate_greedy(tp, max_new_tokens=1)["prefill_ms"] for _ in range(max(1, int(reps)))]
    st = _sample_stats(ttft_ms)
    return {
        "prompt_tokens": len(tp),
        "ttft_ms": st,
        "prefill_tok_s_median": (float(len(tp)) * 1000.0 / st["median"]) if st["median"] > 0 else 0.0,
    }


def _max_logit_diff_and_first_mismatch(
    ref_logits: Sequence[float],
    cand_logits: Sequence[float],
) -> tuple[float, int | None, float | None, float | None]:
    """Return `(max_abs_diff, first_bad_idx, ref_val, cand_val)` with strict NaN/Inf detection."""
    import math

    max_diff = 0.0
    first_bad: tuple[int, float, float] | None = None
    n = min(len(ref_logits), len(cand_logits))
    for idx in range(n):
        a = float(ref_logits[idx])
        b = float(cand_logits[idx])
        if math.isnan(a) or math.isnan(b):
            if not (math.isnan(a) and math.isnan(b)):
                max_diff = float("inf")
                if first_bad is None:
                    first_bad = (idx, a, b)
            continue
        if a != b:
            d = abs(a - b)
            if d > max_diff:
                max_diff = d
            if first_bad is None:
                first_bad = (idx, a, b)
    if len(ref_logits) != len(cand_logits):
        max_diff = float("inf")
        if first_bad is None:
            first_bad = (n, float("nan"), float("nan"))
    if first_bad is None:
        return max_diff, None, None, None
    return max_diff, first_bad[0], first_bad[1], first_bad[2]


def _assert_first_step_logits_exact(
    ref_logits: Sequence[float],
    cand_logits: Sequence[float],
    ref_tok: int,
    cand_tok: int,
    prompt_idx: int,
) -> None:
    """Fail immediately when first-step logits or greedy token diverge."""
    max_diff, bad_idx, ref_v, cand_v = _max_logit_diff_and_first_mismatch(ref_logits, cand_logits)
    if bad_idx is not None or int(ref_tok) != int(cand_tok):
        raise RuntimeError(
            f"FAIL-FAST logit mismatch on prompt {prompt_idx}: "
            f"max_first_logit_abs_diff={max_diff} first_bad_idx={bad_idx} "
            f"(native={ref_v}, bitlock={cand_v}) tok0=(native={ref_tok}, bitlock={cand_tok})"
        )


def _measure_loaded_runner_row(
    r: BitLockEngineRunner,
    prompt_id_lists: Sequence[Sequence[int]],
    *,
    max_new_tokens: int,
    bench_prompt: Sequence[int] | None,
    bench_tokens: int,
    warmup_ms: int,
    min_iters: int,
    reps: int,
    ttft_prompt_ids: Sequence[int] | None,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run full greedy eval + decode benchmarks on an already-loaded `BitLockEngineRunner`."""
    info = r.info()
    r.reset_telemetry()
    toks_eager, first_logits = r.eval_greedy_prompts(
        prompt_id_lists, max_new_tokens=max_new_tokens, use_graph=False, return_first_logits=True
    )
    toks_graph, _ = r.eval_greedy_prompts(
        prompt_id_lists, max_new_tokens=max_new_tokens, use_graph=True, return_first_logits=False
    )
    tel = r.get_telemetry()
    bp = [int(x) for x in bench_prompt] if bench_prompt is not None else list(prompt_id_lists[0])
    eager_s: list[float] = []
    graph_s: list[float] = []
    for _ in range(max(1, int(reps))):
        eager_s.append(
            r.measure_decode_tok_s(
                bp, gen_tokens=bench_tokens, warmup_ms=warmup_ms, min_iters=min_iters, use_graph=False
            )["tok_per_sec"]
        )
        graph_s.append(
            r.measure_decode_tok_s(
                bp, gen_tokens=bench_tokens, warmup_ms=warmup_ms, min_iters=min_iters, use_graph=True
            )["tok_per_sec"]
        )
    ttft = _build_ttft_dict(r, ttft_prompt_ids, reps)
    return {
        "info": info,
        "telemetry": tel,
        "tokens_eager": toks_eager,
        "tokens_graph": toks_graph,
        "first_logits": first_logits,
        "decode_eager": _sample_stats(eager_s),
        "decode_graph": _sample_stats(graph_s),
        "ttft": ttft,
        "env_overrides": dict(env_overrides or {}),
    }


def measure_engine_row(
    model_dir: str | Path,
    prompt_id_lists: Sequence[Sequence[int]],
    *,
    backend: str = "vulkan",
    max_new_tokens: int = 32,
    bench_prompt: Sequence[int] | None = None,
    bench_tokens: int = 32,
    warmup_ms: int = 150,
    min_iters: int = 8,
    max_seq_len: int = 256,
    reps: int = 1,
    ttft_prompt_ids: Sequence[int] | None = None,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Measure one benchmark row on `BitLockEngineRunner`: free-running greedy tokens (eager and
    graph), `reps` independent decode timings (each the runner's own median over `min_iters`),
    and optional TTFT / prefill throughput on `ttft_prompt_ids`.

    `env_overrides` (for example `{"BITLOCK_SELF_SPEC": "0"}`) is applied before the runner is
    created, because the Rust runtime reads these variables once at model construction, and is
    restored afterwards.
    """
    saved_env: dict[str, str | None] = {}
    for k, v in (env_overrides or {}).items():
        saved_env[k] = os.environ.get(k)
        os.environ[k] = v
    try:
        with BitLockEngineRunner(model_dir, backend=backend, max_seq_len=max_seq_len) as r:
            return _measure_loaded_runner_row(
                r,
                prompt_id_lists,
                max_new_tokens=max_new_tokens,
                bench_prompt=bench_prompt,
                bench_tokens=bench_tokens,
                warmup_ms=warmup_ms,
                min_iters=min_iters,
                reps=reps,
                ttft_prompt_ids=ttft_prompt_ids,
                env_overrides=env_overrides,
            )
    finally:
        for k, old in saved_env.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def compare_native_vs_bitlock_engine(
    native_dir: str | Path,
    quant_dir: str | Path,
    prompts_or_ids: Sequence[str | Sequence[int]],
    backend: str = "vulkan",
    max_new_tokens: int = 32,
    bench_tokens: int = 32,
    warmup_ms: int = 150,
    min_iters: int = 8,
    max_seq_len: int = 256,
    reps: int = 1,
    ttft_prompt_ids: Sequence[int] | None = None,
    bench_prompt_ids: Sequence[int] | None = None,
    reference_tokens: Sequence[Sequence[int]] | None = None,
    measure_no_spec: bool = False,
    native_row: dict[str, Any] | None = None,
    fail_fast_on_logit_diff: bool = True,
) -> dict[str, Any]:
    """
    Benchmark an unmodified native `.safetensors` checkpoint and a quantized BitLock checkpoint
    on `BitLockEngineRunner`:
      - When `native_row is None` and combined weights fit in `<= 8 GiB` on 32 GiB RDNA 4, hold
        both runners co-resident and interleave `nat_eager -> bl_eager -> nat_graph -> bl_graph`
        repetition by repetition at identical GPU thermal / SMU boost state.
      - For large checkpoints (`> 8 GiB` combined) or when `native_row` is supplied on diagnostic
        `--disable-*` cases, run one runner at a time so VRAM never holds both.
      - Optionally measure a BitLock ablation row with `BITLOCK_SELF_SPEC=0` (`measure_no_spec`).
    """
    prompt_id_lists: list[list[int]] = [
        encode_prompt_ids(native_dir, p) if isinstance(p, str) else [int(x) for x in p]
        for p in prompts_or_ids
    ]
    bp = [int(x) for x in bench_prompt_ids] if bench_prompt_ids is not None else list(prompt_id_lists[0])
    common = dict(
        backend=backend,
        max_new_tokens=max_new_tokens,
        bench_prompt=bp,
        bench_tokens=bench_tokens,
        warmup_ms=warmup_ms,
        min_iters=min_iters,
        max_seq_len=max_seq_len,
        reps=reps,
        ttft_prompt_ids=ttft_prompt_ids,
    )

    nat_disk = sum(int(p.stat().st_size) for p in Path(native_dir).glob("*.safetensors"))
    bl_disk = sum(int(p.stat().st_size) for p in Path(quant_dir).glob("*.safetensors"))
    paired_steady_state = (native_row is None) and ((nat_disk + bl_disk) <= (8 * 1024 * 1024 * 1024))

    if paired_steady_state:
        with BitLockEngineRunner(native_dir, backend=backend, max_seq_len=max_seq_len) as nat_r, \
             BitLockEngineRunner(quant_dir, backend=backend, max_seq_len=max_seq_len) as bl_r:
            nat_info = nat_r.info()
            assert not nat_info["is_bitlock_checkpoint"], (
                f"Native baseline '{native_dir}' must be unmodified .safetensors, not BitLock"
            )
            bl_info = bl_r.info()
            assert bl_info["is_bitlock_checkpoint"], (
                f"BitLock checkpoint '{quant_dir}' did not bind compressed BitLock plans"
            )
            if fail_fast_on_logit_diff and prompt_id_lists:
                p0_nat = nat_r.generate_greedy(
                    prompt_id_lists[0], max_new_tokens=1, use_graph=False, return_first_logits=True
                )
                p0_bl = bl_r.generate_greedy(
                    prompt_id_lists[0], max_new_tokens=1, use_graph=False, return_first_logits=True
                )
                _assert_first_step_logits_exact(
                    p0_nat.get("first_logits") or [],
                    p0_bl.get("first_logits") or [],
                    int((p0_nat.get("tokens") or [-1])[0]),
                    int((p0_bl.get("tokens") or [-1])[0]),
                    0,
                )
            nat_r.reset_telemetry()
            nat_toks_e, nat_logits = nat_r.eval_greedy_prompts(
                prompt_id_lists, max_new_tokens=max_new_tokens, use_graph=False, return_first_logits=True
            )
            nat_toks_g, _ = nat_r.eval_greedy_prompts(
                prompt_id_lists, max_new_tokens=max_new_tokens, use_graph=True, return_first_logits=False
            )
            nat_tel = nat_r.get_telemetry()

            bl_r.reset_telemetry()
            bl_toks_e, bl_logits = bl_r.eval_greedy_prompts(
                prompt_id_lists, max_new_tokens=max_new_tokens, use_graph=False, return_first_logits=True
            )
            if fail_fast_on_logit_diff:
                for p_idx, (nl, bl_l) in enumerate(zip(nat_logits, bl_logits)):
                    _assert_first_step_logits_exact(
                        nl,
                        bl_l,
                        int(nat_toks_e[p_idx][0]) if nat_toks_e[p_idx] else -1,
                        int(bl_toks_e[p_idx][0]) if bl_toks_e[p_idx] else -1,
                        p_idx,
                    )
            bl_toks_g, _ = bl_r.eval_greedy_prompts(
                prompt_id_lists, max_new_tokens=max_new_tokens, use_graph=True, return_first_logits=False
            )
            bl_tel = bl_r.get_telemetry()

            nat_eager_s: list[float] = []
            bl_eager_s: list[float] = []
            nat_graph_s: list[float] = []
            bl_graph_s: list[float] = []
            for _ in range(max(1, int(reps))):
                nat_eager_s.append(
                    nat_r.measure_decode_tok_s(
                        bp, gen_tokens=bench_tokens, warmup_ms=warmup_ms, min_iters=min_iters, use_graph=False
                    )["tok_per_sec"]
                )
                bl_eager_s.append(
                    bl_r.measure_decode_tok_s(
                        bp, gen_tokens=bench_tokens, warmup_ms=warmup_ms, min_iters=min_iters, use_graph=False
                    )["tok_per_sec"]
                )
                nat_graph_s.append(
                    nat_r.measure_decode_tok_s(
                        bp, gen_tokens=bench_tokens, warmup_ms=warmup_ms, min_iters=min_iters, use_graph=True
                    )["tok_per_sec"]
                )
                bl_graph_s.append(
                    bl_r.measure_decode_tok_s(
                        bp, gen_tokens=bench_tokens, warmup_ms=warmup_ms, min_iters=min_iters, use_graph=True
                    )["tok_per_sec"]
                )
            nat_ttft = _build_ttft_dict(nat_r, ttft_prompt_ids, reps)
            bl_ttft = _build_ttft_dict(bl_r, ttft_prompt_ids, reps)

        nat = {
            "info": nat_info,
            "telemetry": nat_tel,
            "tokens_eager": nat_toks_e,
            "tokens_graph": nat_toks_g,
            "first_logits": nat_logits,
            "decode_eager": _sample_stats(nat_eager_s),
            "decode_graph": _sample_stats(nat_graph_s),
            "ttft": nat_ttft,
            "env_overrides": {},
        }
        bl = {
            "info": bl_info,
            "telemetry": bl_tel,
            "tokens_eager": bl_toks_e,
            "tokens_graph": bl_toks_g,
            "first_logits": bl_logits,
            "decode_eager": _sample_stats(bl_eager_s),
            "decode_graph": _sample_stats(bl_graph_s),
            "ttft": bl_ttft,
            "env_overrides": {},
        }
    else:
        if fail_fast_on_logit_diff and prompt_id_lists:
            if native_row is not None:
                p0_nat_logits = (native_row.get("first_logits") or [[]])[0]
                p0_nat_tok = int((native_row.get("tokens_eager") or [[-1]])[0][0])
            else:
                with BitLockEngineRunner(native_dir, backend=backend, max_seq_len=max_seq_len) as nat_probe:
                    nat_probe_info = nat_probe.info()
                    assert not nat_probe_info["is_bitlock_checkpoint"], (
                        f"Native baseline '{native_dir}' must be unmodified .safetensors, not BitLock"
                    )
                    p0_nat = nat_probe.generate_greedy(
                        prompt_id_lists[0], max_new_tokens=1, use_graph=False, return_first_logits=True
                    )
                    p0_nat_logits = p0_nat.get("first_logits") or []
                    p0_nat_tok = int((p0_nat.get("tokens") or [-1])[0])
            with BitLockEngineRunner(quant_dir, backend=backend, max_seq_len=max_seq_len) as bl_r:
                bl_info = bl_r.info()
                assert bl_info["is_bitlock_checkpoint"], (
                    f"BitLock checkpoint '{quant_dir}' did not bind compressed BitLock plans"
                )
                p0_bl = bl_r.generate_greedy(
                    prompt_id_lists[0], max_new_tokens=1, use_graph=False, return_first_logits=True
                )
                _assert_first_step_logits_exact(
                    p0_nat_logits,
                    p0_bl.get("first_logits") or [],
                    p0_nat_tok,
                    int((p0_bl.get("tokens") or [-1])[0]),
                    0,
                )
                # First-step logits match: reuse the already-loaded quantized runner immediately.
                bl = _measure_loaded_runner_row(
                    bl_r,
                    prompt_id_lists,
                    max_new_tokens=max_new_tokens,
                    bench_prompt=bp,
                    bench_tokens=bench_tokens,
                    warmup_ms=warmup_ms,
                    min_iters=min_iters,
                    reps=reps,
                    ttft_prompt_ids=ttft_prompt_ids,
                )
            nat = native_row if native_row is not None else measure_engine_row(native_dir, prompt_id_lists, **common)
            assert not nat["info"]["is_bitlock_checkpoint"], (
                f"Native baseline '{native_dir}' must be unmodified .safetensors, not BitLock"
            )
        else:
            nat = native_row if native_row is not None else measure_engine_row(native_dir, prompt_id_lists, **common)
            assert not nat["info"]["is_bitlock_checkpoint"], (
                f"Native baseline '{native_dir}' must be unmodified .safetensors, not BitLock"
            )
            bl = measure_engine_row(quant_dir, prompt_id_lists, **common)
            assert bl["info"]["is_bitlock_checkpoint"], (
                f"BitLock checkpoint '{quant_dir}' did not bind compressed BitLock plans"
            )

    no_spec = (
        measure_engine_row(quant_dir, prompt_id_lists, env_overrides={"BITLOCK_SELF_SPEC": "0"}, **common)
        if measure_no_spec
        else None
    )

    vs_native_eager = count_token_divergences(nat["tokens_eager"], bl["tokens_eager"])
    vs_native_graph = count_token_divergences(nat["tokens_eager"], bl["tokens_graph"])

    max_logit_diff = 0.0
    nat_first_logits = nat.get("first_logits") or []
    bl_first_logits = bl.get("first_logits") or []
    for p_idx, (nl, bl_l) in enumerate(zip(nat_first_logits, bl_first_logits)):
        if fail_fast_on_logit_diff:
            _assert_first_step_logits_exact(
                nl,
                bl_l,
                int(nat["tokens_eager"][p_idx][0]) if nat["tokens_eager"][p_idx] else -1,
                int(bl["tokens_eager"][p_idx][0]) if bl["tokens_eager"][p_idx] else -1,
                p_idx,
            )
        d, _, _, _ = _max_logit_diff_and_first_mismatch(nl, bl_l)
        if d > max_logit_diff:
            max_logit_diff = d

    def _vs_ref(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None or reference_tokens is None:
            return None
        return {
            "eager": count_token_divergences(reference_tokens, row["tokens_eager"]),
            "graph": count_token_divergences(reference_tokens, row["tokens_graph"]),
        }

    def _slim(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        return {k: v for k, v in row.items() if k not in ("first_logits",)}

    out: dict[str, Any] = {
        "backend": backend,
        "free_running_divergences": vs_native_eager["diff_positions"],
        "graph_free_running_divergences": vs_native_graph["diff_positions"],
        "total_tokens": vs_native_eager["compared_tokens"],
        "max_first_logit_abs_diff": max_logit_diff,
        "native_decode_tok_s": nat["decode_eager"]["median"],
        "decode_tok_s": bl["decode_eager"]["median"],
        "native_graphed_decode_tok_s": nat["decode_graph"]["median"],
        "graphed_decode_tok_s": bl["decode_graph"]["median"],
        "native_info": nat["info"],
        "bitlock_info": bl["info"],
        "telemetry": bl["telemetry"],
        "rocm_libraries_loaded": scan_loaded_rocm_libraries(),
        "rows": {"engine_native": _slim(nat), "engine_bitlock": _slim(bl), "engine_bitlock_no_spec": _slim(no_spec)},
        "divergence_vs_engine_native": {"eager": vs_native_eager, "graph": vs_native_graph},
        "divergence_vs_hf_reference": {
            "engine_native": _vs_ref(nat),
            "engine_bitlock": _vs_ref(bl),
            "engine_bitlock_no_spec": _vs_ref(no_spec),
        },
        "native_row_cache": nat,
    }
    if no_spec is not None:
        out["no_spec_divergence_vs_engine_native"] = {
            "eager": count_token_divergences(nat["tokens_eager"], no_spec["tokens_eager"]),
            "graph": count_token_divergences(nat["tokens_eager"], no_spec["tokens_graph"]),
        }
    return out


__all__ = [
    "ARCH_CODE_TO_NAME",
    "BACKEND_NAME_TO_CODE",
    "BitLockEngineRunner",
    "BitLockModelRunnerInfoC",
    "BitLockRuntimeTelemetryC",
    "assert_zero_rocm_loaded",
    "compare_native_vs_bitlock_engine",
    "count_token_divergences",
    "encode_prompt_ids",
    "measure_engine_row",
    "scan_loaded_rocm_libraries",
]
