# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Zero-PyTorch, zero-ROCm Python bindings (`NextGenVulkanRunner`) for the next-generation
lossless Vulkan `1.3+` runtime (`engine/src/next_gen_runtime/c_abi.rs` via `liblsi4.so`).

Design invariant:
  Imports strictly Python standard-library modules (`ctypes`, `os`, `pathlib`) — NEVER imports
  `torch` or loads `libamdhip64.so`.

Used by:
  - Standalone zero-PyTorch Python inference / L3 verification harnesses (`unwired/python/runtime/`).
Calls:
  - `liblsi4.so:lsi4_nextgen_{load_model,model_info,free_model,generate_greedy,generate_graphed,run_multimodal_convs}`.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path


class Lsi4NextGenModelInfoC(ctypes.Structure):
    """Exact C-ABI struct matching `include/lsi4_nextgen_runtime.h::Lsi4NextGenModelInfo`."""

    _fields_ = [
        ("total_file_bytes", ctypes.c_uint64),
        ("vram_weight_bytes", ctypes.c_uint64),
        ("vocab_size", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("num_hidden_layers", ctypes.c_uint32),
        ("num_experts", ctypes.c_uint32),
        ("is_nextgen_quantized", ctypes.c_uint32),
        ("supports_mode_a_speculative", ctypes.c_uint32),
    ]


def _resolve_liblsi4_path() -> Path:
    env_lib = os.environ.get("LSI4_LIB_PATH")
    if env_lib and Path(env_lib).is_file():
        return Path(env_lib)
    repo_root = Path(__file__).resolve().parents[3]
    for profile in ("release", "debug"):
        cand = repo_root / "engine" / "target" / profile / "liblsi4.so"
        if cand.is_file():
            return cand
    raise FileNotFoundError("Could not locate liblsi4.so in engine/target/{release,debug}")


class NextGenVulkanRunner:
    """Context-managed wrapper around `Lsi4NextGenModelHandle` in `liblsi4.so`."""

    def __init__(self, model_dir: str | Path, max_seq_len: int = 2048, max_batch_n: int = 64) -> None:
        self._lib = ctypes.CDLL(str(_resolve_liblsi4_path()))
        self._lib.lsi4_nextgen_load_model.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        self._lib.lsi4_nextgen_load_model.restype = ctypes.c_void_p
        self._lib.lsi4_nextgen_model_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(Lsi4NextGenModelInfoC),
        ]
        self._lib.lsi4_nextgen_model_info.restype = ctypes.c_int32
        self._lib.lsi4_nextgen_free_model.argtypes = [ctypes.c_void_p]
        self._lib.lsi4_nextgen_free_model.restype = None
        self._lib.lsi4_nextgen_generate_greedy.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.lsi4_nextgen_generate_greedy.restype = ctypes.c_int32
        self._lib.lsi4_nextgen_generate_graphed.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.lsi4_nextgen_generate_graphed.restype = ctypes.c_int32
        self._lib.lsi4_nextgen_run_multimodal_convs.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        self._lib.lsi4_nextgen_run_multimodal_convs.restype = ctypes.c_int32

        raw_path = str(Path(model_dir).resolve()).encode("utf-8")
        self._handle = self._lib.lsi4_nextgen_load_model(
            raw_path, ctypes.c_uint32(max_seq_len), ctypes.c_uint32(max_batch_n)
        )
        if not self._handle:
            raise RuntimeError(f"lsi4_nextgen_load_model failed for {model_dir}")

    def info(self) -> dict[str, int | bool]:
        out = Lsi4NextGenModelInfoC()
        rc = self._lib.lsi4_nextgen_model_info(self._handle, ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"lsi4_nextgen_model_info failed with rc={rc}")
        return {
            "total_file_bytes": int(out.total_file_bytes),
            "vram_weight_bytes": int(out.vram_weight_bytes),
            "vocab_size": int(out.vocab_size),
            "hidden_size": int(out.hidden_size),
            "num_hidden_layers": int(out.num_hidden_layers),
            "num_experts": int(out.num_experts),
            "is_nextgen_quantized": bool(out.is_nextgen_quantized),
            "supports_mode_a_speculative": bool(out.supports_mode_a_speculative),
        }

    def generate_greedy(self, prompt_ids: list[int], max_new_tokens: int = 64) -> tuple[list[int], float]:
        n_prompt = len(prompt_ids)
        c_prompt = (ctypes.c_uint32 * n_prompt)(*prompt_ids)
        c_out = (ctypes.c_uint32 * max_new_tokens)()
        c_count = ctypes.c_uint32(0)
        c_tok_s = ctypes.c_double(0.0)
        rc = self._lib.lsi4_nextgen_generate_greedy(
            self._handle,
            c_prompt,
            ctypes.c_uint32(n_prompt),
            ctypes.c_uint32(max_new_tokens),
            c_out,
            ctypes.byref(c_count),
            ctypes.byref(c_tok_s),
        )
        if rc != 0:
            raise RuntimeError(f"lsi4_nextgen_generate_greedy failed with rc={rc}")
        return [int(c_out[i]) for i in range(int(c_count.value))], float(c_tok_s.value)

    def run_multimodal_convs(self) -> dict[str, int]:
        c_num = ctypes.c_uint32(0)
        c_hash = ctypes.c_uint64(0)
        c_elems = ctypes.c_uint64(0)
        rc = self._lib.lsi4_nextgen_run_multimodal_convs(
            self._handle,
            ctypes.byref(c_num),
            ctypes.byref(c_hash),
            ctypes.byref(c_elems),
        )
        if rc != 0:
            raise RuntimeError(f"lsi4_nextgen_run_multimodal_convs failed with rc={rc}")
        return {
            "num_convs": int(c_num.value),
            "output_hash_u64": int(c_hash.value),
            "total_elems": int(c_elems.value),
        }

    def generate_graphed(
        self, prompt_ids: list[int], max_new_tokens: int = 64, enable_speculative: bool = True
    ) -> tuple[list[int], float]:
        n_prompt = len(prompt_ids)
        c_prompt = (ctypes.c_uint32 * n_prompt)(*prompt_ids)
        c_out = (ctypes.c_uint32 * max_new_tokens)()
        c_count = ctypes.c_uint32(0)
        c_tok_s = ctypes.c_double(0.0)
        rc = self._lib.lsi4_nextgen_generate_graphed(
            self._handle,
            c_prompt,
            ctypes.c_uint32(n_prompt),
            ctypes.c_uint32(max_new_tokens),
            ctypes.c_uint32(1 if enable_speculative else 0),
            c_out,
            ctypes.byref(c_count),
            ctypes.byref(c_tok_s),
        )
        if rc != 0:
            raise RuntimeError(f"lsi4_nextgen_generate_graphed failed with rc={rc}")
        return [int(c_out[i]) for i in range(int(c_count.value))], float(c_tok_s.value)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.lsi4_nextgen_free_model(self._handle)
            self._handle = None

    def __enter__(self) -> "NextGenVulkanRunner":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
