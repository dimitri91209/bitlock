# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Zero-PyTorch, zero-ROCm Python bindings (`BitLockEngineRunner`) for the shared backend-agnostic
full-model GPU execution engine (`engine/src/runtime/model_runner.rs` via `liblsi4.so`).

Design invariant:
  This module imports strictly Python standard-library modules (`ctypes`, `json`, `os`, `pathlib`,
  `sys`) and optional pure-Rust `tokenizers` — it NEVER imports `torch` or touches `torch.cuda`,
  guaranteeing zero `libamdhip64.so` dynamic library loads under `--backend vulkan` with
  `CUDA_VISIBLE_DEVICES="" env -u LD_LIBRARY_PATH`.

Used by:
  - `integrations/lsi4_hf/__init__.py`
  - `scripts/{verify_model_equivalence.py, verify_external_checkpoint.py, verify_multimodal_and_moe_universality.py}`
  - `integrations/lsi4_vllm/`
Calls:
  - `liblsi4.so:lsi4_model_runner_{create,destroy,info,reset_telemetry,get_telemetry,generate_greedy,benchmark_decode}`.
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


class Lsi4ModelRunnerInfoC(ctypes.Structure):
    """Exact 64-byte C-ABI structure matching `include/lsi4_runtime.h::Lsi4ModelRunnerInfo`."""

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


class Lsi4RuntimeTelemetryC(ctypes.Structure):
    """Exact 56-byte C-ABI structure matching `include/lsi4_runtime.h::Lsi4RuntimeTelemetry`."""

    _fields_ = [
        ("matrix_core_launches", ctypes.c_uint64),
        ("h64_act_quant_launches", ctypes.c_uint64),
        ("act_cache_hits", ctypes.c_uint64),
        ("embed_gpu_launches", ctypes.c_uint64),
        ("hipblaslt_float_launches", ctypes.c_uint64),
        ("scratch_unpack_launches", ctypes.c_uint64),
        ("stream_sync_calls", ctypes.c_uint64),
    ]


assert ctypes.sizeof(Lsi4ModelRunnerInfoC) == 64
assert ctypes.sizeof(Lsi4RuntimeTelemetryC) == 56

_RUNNER_LIB_CACHE: ctypes.CDLL | None = None


def _find_liblsi4_so() -> Path:
    env_p = os.environ.get("LSI4_LIB_PATH") or os.environ.get("BITLOCK_LIB_PATH")
    if env_p:
        p = Path(env_p)
        if p.is_file():
            return p
    repo_root = Path(__file__).resolve().parents[2]
    for cand in (
        repo_root / "engine" / "target" / "release" / "liblsi4.so",
        repo_root / "engine" / "target" / "debug" / "liblsi4.so",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "liblsi4.so not found; build engine/target/release/liblsi4.so with cargo build --release --offline"
    )


def _get_runner_lib() -> ctypes.CDLL:
    global _RUNNER_LIB_CACHE
    if _RUNNER_LIB_CACHE is not None:
        return _RUNNER_LIB_CACHE
    c = ctypes.CDLL(str(_find_liblsi4_so()))
    c_void_p = ctypes.c_void_p
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    c_i32 = ctypes.c_int32
    c_f32 = ctypes.c_float
    c_f64 = ctypes.c_double

    c.lsi4_last_error.argtypes = []
    c.lsi4_last_error.restype = ctypes.c_char_p

    c.lsi4_model_runner_create.argtypes = [ctypes.c_char_p, c_u32, c_u32, c_u64]
    c.lsi4_model_runner_create.restype = c_void_p

    c.lsi4_model_runner_destroy.argtypes = [c_void_p]
    c.lsi4_model_runner_destroy.restype = None

    c.lsi4_model_runner_info.argtypes = [c_void_p, ctypes.POINTER(Lsi4ModelRunnerInfoC)]
    c.lsi4_model_runner_info.restype = c_i32

    c.lsi4_model_runner_reset_telemetry.argtypes = [c_void_p]
    c.lsi4_model_runner_reset_telemetry.restype = c_i32

    c.lsi4_model_runner_get_telemetry.argtypes = [
        c_void_p,
        ctypes.POINTER(Lsi4RuntimeTelemetryC),
    ]
    c.lsi4_model_runner_get_telemetry.restype = c_i32

    c.lsi4_model_runner_generate_greedy.argtypes = [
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
    c.lsi4_model_runner_generate_greedy.restype = c_i32

    c.lsi4_model_runner_benchmark_decode.argtypes = [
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
    c.lsi4_model_runner_benchmark_decode.restype = c_i32

    _RUNNER_LIB_CACHE = c
    return c


def _last_error(lib: ctypes.CDLL) -> str:
    raw = lib.lsi4_last_error()
    return raw.decode("utf-8", errors="replace") if raw else "unknown liblsi4 error"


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
    Zero-PyTorch full-model GPU execution handle backed directly by `liblsi4.so::Lsi4ModelRunner`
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
        self._handle = self._lib.lsi4_model_runner_create(
            str(self.model_dir).encode("utf-8"),
            ctypes.c_uint32(self.backend_code),
            ctypes.c_uint32(int(max_seq_len)),
            ctypes.c_uint64(int(vram_budget_bytes)),
        )
        if not self._handle:
            raise RuntimeError(
                f"lsi4_model_runner_create({self.model_dir}, backend={self.backend}) failed: "
                f"{_last_error(self._lib)}"
            )
        self._info = self._read_info()

    def _read_info(self) -> dict[str, Any]:
        c_info = Lsi4ModelRunnerInfoC()
        rc = self._lib.lsi4_model_runner_info(self._handle, ctypes.byref(c_info))
        if rc != 0:
            raise RuntimeError(f"lsi4_model_runner_info failed: {_last_error(self._lib)}")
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
        rc = self._lib.lsi4_model_runner_reset_telemetry(self._handle)
        if rc != 0:
            raise RuntimeError(f"lsi4_model_runner_reset_telemetry failed: {_last_error(self._lib)}")

    def get_telemetry(self) -> dict[str, int]:
        tel = Lsi4RuntimeTelemetryC()
        rc = self._lib.lsi4_model_runner_get_telemetry(self._handle, ctypes.byref(tel))
        if rc != 0:
            raise RuntimeError(f"lsi4_model_runner_get_telemetry failed: {_last_error(self._lib)}")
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
        rc = self._lib.lsi4_model_runner_generate_greedy(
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
            raise RuntimeError(f"lsi4_model_runner_generate_greedy failed: {_last_error(self._lib)}")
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
        rc = self._lib.lsi4_model_runner_benchmark_decode(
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
            raise RuntimeError(f"lsi4_model_runner_benchmark_decode failed: {_last_error(self._lib)}")
        return {
            "tok_per_sec": float(tok_s.value),
            "mean_tok_per_sec": float(mean_tok_s.value),
            "median_iter_ms": float(med_ms.value),
        }

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.lsi4_model_runner_destroy(self._handle)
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
) -> dict[str, Any]:
    """
    Execute an unmodified native `.safetensors` baseline and a compressed BitLock checkpoint
    sequentially through `BitLockEngineRunner` on the exact same GPU backend (`vulkan` or `hip`),
    measuring free-running greedy token parity (0 ties/teacher-forced) and Eager + Graph `tok/s`.
    """
    prompt_id_lists: list[list[int]] = [
        encode_prompt_ids(native_dir, p) if isinstance(p, str) else [int(x) for x in p]
        for p in prompts_or_ids
    ]
    bench_prompt = prompt_id_lists[0]

    # Measure decode throughput under symmetric GPU thermal/boost state when combined weights fit
    # comfortably in VRAM (<= 8 GiB on 32 GiB RDNA 4); fall back to sequential runs for large models.
    nat_disk = sum(p.stat().st_size for p in Path(native_dir).glob("*.safetensors"))
    bl_disk = sum(p.stat().st_size for p in Path(quant_dir).glob("*.safetensors"))
    paired_steady_state = (nat_disk + bl_disk) <= (8 * 1024 * 1024 * 1024)

    if paired_steady_state:
        with BitLockEngineRunner(native_dir, backend=backend, max_seq_len=max_seq_len) as nat, \
             BitLockEngineRunner(quant_dir, backend=backend, max_seq_len=max_seq_len) as bl:
            nat_info = nat.info()
            assert not nat_info["is_bitlock_checkpoint"], (
                f"Native baseline '{native_dir}' must be unmodified .safetensors, not BitLock"
            )
            bl_info = bl.info()
            assert bl_info["is_bitlock_checkpoint"], (
                f"BitLock checkpoint '{quant_dir}' did not bind compressed BitLock plans"
            )
            nat_tokens_eager, nat_logits = nat.eval_greedy_prompts(
                prompt_id_lists,
                max_new_tokens=max_new_tokens,
                use_graph=False,
                return_first_logits=True,
            )
            bl.reset_telemetry()
            bl_tokens_eager, bl_logits = bl.eval_greedy_prompts(
                prompt_id_lists,
                max_new_tokens=max_new_tokens,
                use_graph=False,
                return_first_logits=True,
            )
            bl_tokens_graph, _ = bl.eval_greedy_prompts(
                prompt_id_lists,
                max_new_tokens=max_new_tokens,
                use_graph=True,
                return_first_logits=False,
            )
            bl_tel = bl.get_telemetry()
            nat_eager = nat.measure_decode_tok_s(
                bench_prompt,
                gen_tokens=bench_tokens,
                warmup_ms=warmup_ms,
                min_iters=min_iters,
                use_graph=False,
            )
            bl_eager = bl.measure_decode_tok_s(
                bench_prompt,
                gen_tokens=bench_tokens,
                warmup_ms=warmup_ms,
                min_iters=min_iters,
                use_graph=False,
            )
            nat_graph = nat.measure_decode_tok_s(
                bench_prompt,
                gen_tokens=bench_tokens,
                warmup_ms=warmup_ms,
                min_iters=min_iters,
                use_graph=True,
            )
            bl_graph = bl.measure_decode_tok_s(
                bench_prompt,
                gen_tokens=bench_tokens,
                warmup_ms=warmup_ms,
                min_iters=min_iters,
                use_graph=True,
            )
    else:
        with BitLockEngineRunner(native_dir, backend=backend, max_seq_len=max_seq_len) as nat:
            nat_info = nat.info()
            assert not nat_info["is_bitlock_checkpoint"], (
                f"Native baseline '{native_dir}' must be unmodified .safetensors, not BitLock"
            )
            nat_tokens_eager, nat_logits = nat.eval_greedy_prompts(
                prompt_id_lists,
                max_new_tokens=max_new_tokens,
                use_graph=False,
                return_first_logits=True,
            )
            nat_eager = nat.measure_decode_tok_s(
                bench_prompt,
                gen_tokens=bench_tokens,
                warmup_ms=warmup_ms,
                min_iters=min_iters,
                use_graph=False,
            )
            nat_graph = nat.measure_decode_tok_s(
                bench_prompt,
                gen_tokens=bench_tokens,
                warmup_ms=warmup_ms,
                min_iters=min_iters,
                use_graph=True,
            )

        with BitLockEngineRunner(quant_dir, backend=backend, max_seq_len=max_seq_len) as bl:
            bl_info = bl.info()
            assert bl_info["is_bitlock_checkpoint"], (
                f"BitLock checkpoint '{quant_dir}' did not bind compressed BitLock plans"
            )
            bl.reset_telemetry()
            bl_tokens_eager, bl_logits = bl.eval_greedy_prompts(
                prompt_id_lists,
                max_new_tokens=max_new_tokens,
                use_graph=False,
                return_first_logits=True,
            )
            bl_tokens_graph, _ = bl.eval_greedy_prompts(
                prompt_id_lists,
                max_new_tokens=max_new_tokens,
                use_graph=True,
                return_first_logits=False,
            )
            bl_tel = bl.get_telemetry()
            bl_eager = bl.measure_decode_tok_s(
                bench_prompt,
                gen_tokens=bench_tokens,
                warmup_ms=warmup_ms,
                min_iters=min_iters,
                use_graph=False,
            )
            bl_graph = bl.measure_decode_tok_s(
                bench_prompt,
                gen_tokens=bench_tokens,
                warmup_ms=warmup_ms,
                min_iters=min_iters,
                use_graph=True,
            )

    divs_eager = 0
    divs_graph = 0
    total_tokens = 0
    for nt, bt_e, bt_g in zip(nat_tokens_eager, bl_tokens_eager, bl_tokens_graph):
        for a, b_e, b_g in zip(nt, bt_e, bt_g):
            total_tokens += 1
            if a != b_e:
                divs_eager += 1
            if a != b_g:
                divs_graph += 1

    max_logit_diff = 0.0
    for nl, bl_l in zip(nat_logits, bl_logits):
        for a, b in zip(nl, bl_l):
            d = abs(a - b)
            if d > max_logit_diff:
                max_logit_diff = d

    return {
        "backend": backend,
        "free_running_divergences": divs_eager,
        "graph_free_running_divergences": divs_graph,
        "total_tokens": total_tokens,
        "max_first_logit_abs_diff": max_logit_diff,
        "native_decode_tok_s": nat_eager["tok_per_sec"],
        "decode_tok_s": bl_eager["tok_per_sec"],
        "native_graphed_decode_tok_s": nat_graph["tok_per_sec"],
        "graphed_decode_tok_s": bl_graph["tok_per_sec"],
        "native_info": nat_info,
        "bitlock_info": bl_info,
        "telemetry": bl_tel,
        "rocm_libraries_loaded": scan_loaded_rocm_libraries(),
    }


__all__ = [
    "ARCH_CODE_TO_NAME",
    "BACKEND_NAME_TO_CODE",
    "BitLockEngineRunner",
    "Lsi4ModelRunnerInfoC",
    "Lsi4RuntimeTelemetryC",
    "assert_zero_rocm_loaded",
    "compare_native_vs_bitlock_engine",
    "encode_prompt_ids",
    "scan_loaded_rocm_libraries",
]
