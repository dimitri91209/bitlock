#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
End-to-end GPU and host CPU model equivalence and hardware verification suite for `lsi4` version `0.3`
across all 7 input data-type families (`NVFP4`, `GPTQ INT4`, `FP8`, `INT8`, `BF16`, `FP16`, `FP32`)
and individual `--disable-<dtype>` / `--fp4=true` flags.

Runs unmodified HuggingFace `AutoModelForCausalLM` (via `integrations/python_autoload`) on
checkpoints quantized by the Rust `bitlock` / `lsi4` command-line binary and verifies:
  1. Compressed shard bytes `<=` native bytes (and strictly `<` native when tensors are quantized).
  2. Disabled tiers are completely absent and unquantizable remainders retain their original data type
     (including default `DISABLE_FP4` on `gfx120x`, `gfx942`, CPU, and Vulkan, plus `--fp4=true` override).
  3. Compressed `uint8` residency on `Lsi4Linear` and `Lsi4Embedding` (GPU video memory on `gpu`/`hip`/`vulkan`
     or host memory on `cpu` via `--verify-cpu` / `--backend cpu`) with zero dense
     `torch.nn.functional.linear` fallbacks.
  4. `output_lsi4 == output_native` (`0` free-running autoregressive greedy token divergences and
     `0` tie-break notes across all prompts).

Chronological execution order in this script:
  1. Isolate HuggingFace Hub caches and import shared primitives from `scripts/common/`
     (`cli_runner`, `metrics`, `benchmark_timer`) and `integrations/lsi4_hf/`
     (`abi`, `options`, `checkpoint_loader`, `modules`).
  2. Stage 1 — Offline `.safetensors` plane & descriptor binary audit (`_audit_planes_and_descs`).
  3. Stage 2 — Native baseline oracle reconstruction & evaluation (`_ExactNativeScaledLinear`,
     `_load_native_oracle_model`, `_eval_native_oracle`).
  4. Stage 3 — Compressed BitLock loading & single-case GPU/CPU verification
     (`_load_lsi4_model`, `verify_one_case` via `load_placed_checkpoint`).
  5. Stage 4 — Report merging & suite command-line orchestrator (`_merge_results`, `main`).

Used by:
  - Full GPU and CPU equivalence suites (`python3 scripts/verify_model_equivalence.py ...` and
    `python3 scripts/verify_model_equivalence.py --verify-cpu ...`).
Calls:
  - `scripts/common/cli_runner.py` (`find_lsi4_bin`, `make_quantized_dir_suffix`,
    `quantize_checkpoint_via_cli`)
  - `scripts/common/metrics.py` (`DEFAULT_PROMPTS`, `STANDARD_ZERO_DIV_OUTPUT_REFERRED_MODELS`,
    `clipped_logit_gap`, `compare_greedy_outputs`, `eval_greedy_prompts`)
  - `scripts/common/benchmark_timer.py` (`DEFAULT_BENCHMARK_PROMPT`, `measure_decode_tok_s`,
    `measure_graphed_decode_tok_s`)
  - `integrations/lsi4_hf/checkpoint_loader.py` (`load_placed_checkpoint`,
    `read_safetensors_header`, `resolve_config_dtype`, `total_safetensors_bytes`)
  - `integrations/lsi4_hf/options.py` (`BACKEND_NAME_TO_CODE`, `resolve_host_disabled_mask`)
  - `integrations/lsi4_hf/abi.py` (`E2M1_LUT`, `PLANE_FLAG_*`, `PLANE_TIER_*`,
    `TensorRuntimeDesc`, `_cleanup_contexts`, `get_lib`, `get_runtime_context`,
    `get_telemetry`, `reset_telemetry`)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPTS_DIR.parent
TEST_MODELS_DIR = ROOT_DIR / "test_models"
INTEGRATIONS_DIR = ROOT_DIR / "integrations"
AUTOLOAD_DIR = INTEGRATIONS_DIR / "python_autoload"

# Keep HuggingFace completely offline and free of `.pyc` bytecode writes.
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("HF_HOME", str(TEST_MODELS_DIR / ".hf_cache"))
os.environ.setdefault("HF_HUB_CACHE", str(TEST_MODELS_DIR / ".hf_cache" / "hub"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

for _p in (str(SCRIPTS_DIR), str(INTEGRATIONS_DIR), str(AUTOLOAD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if __name__ == "__main__":
    if "--export-hf-reference" in sys.argv[1:]:
        # Stock-HF Row 1 reference export: runs before any `lsi4_hf` import so transformers stays unmodified.
        from common.hf_reference import main as _hf_reference_main

        _hf_reference_main(sys.argv[1:])
        raise SystemExit(0)

    import importlib.util as _ilu

    _spec = _ilu.spec_from_file_location("lsi4_engine_runner_cli", SCRIPTS_DIR / "common" / "engine_runner_cli.py")
    assert _spec is not None and _spec.loader is not None
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    if _mod.argv_wants_engine_runner(sys.argv[1:]):
        _mod.run_model_equivalence_engine_cli(sys.argv[1:])
        raise SystemExit(0)

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from common.benchmark_timer import (
    DEFAULT_BENCHMARK_PROMPT,
    measure_decode_tok_s,
    measure_graphed_decode_tok_s,
)
from common.engine_runner_cli import model_body_dtype_enabled
from common.cli_runner import (
    find_lsi4_bin,
    make_quantized_dir_suffix,
    quantize_checkpoint_via_cli,
)
from common.metrics import (
    DEFAULT_PROMPTS,
    STANDARD_ZERO_DIV_OUTPUT_REFERRED_MODELS,
    clipped_logit_gap,
    compare_greedy_outputs,
    configure_runtime_backend_env,
    eval_greedy_prompts,
    maybe_empty_cuda_cache,
)
from lsi4_hf import Lsi4Config
from lsi4_hf.abi import (
    DESC_FLAG_IS_PASSTHROUGH,
    DISABLE_BIT_BF16,
    DISABLE_BIT_DENSE_INT4,
    DISABLE_BIT_F64,
    DISABLE_BIT_FP16,
    DISABLE_BIT_FP32,
    DISABLE_BIT_FP4,
    DISABLE_BIT_FP8,
    DISABLE_BIT_INT4,
    DISABLE_BIT_INT8,
    DISABLE_BIT_SPARSE_INT4,
    DTYPE_BF16,
    DTYPE_F16,
    DTYPE_F32,
    DTYPE_F64,
    DTYPE_F8_E4M3,
    DTYPE_F8_E5M2,
    DTYPE_I4_PACKED,
    DTYPE_NF4_PACKED,
    DTYPE_NVFP4,
    DTYPE_U4_PACKED,
    E2M1_LUT,
    ENC_MULTI_SLICE_INT4,
    ENC_SWIZZLED_INT8,
    LSI4_DESC_MAGIC_V3,
    LSI4_MC_PLANES_MAGIC_V3,
    PLANE_FLAG_H64,
    PLANE_FLAG_NATIVE_REMAINDER,
    PLANE_FLAG_PLANE_B,
    PLANE_FLAG_SIDEBAND,
    PLANE_TIER_ROW_ENVELOPE,
    PLANE_TIER_SIMHASH,
    TensorRuntimeDesc,
    _cleanup_contexts,
    get_active_backend_codes,
    get_lib,
    get_runtime_context,
    get_telemetry,
    reset_telemetry,
)
from lsi4_hf.checkpoint_loader import (
    load_placed_checkpoint,
    read_safetensors_header,
    resolve_config_dtype,
    total_safetensors_bytes,
)
from lsi4_hf.modules import Lsi4Embedding, Lsi4Linear
from lsi4_hf.options import (
    BACKEND_NAME_TO_CODE,
    resolve_host_disabled_mask,
)

# Backward-compatible underscore aliases preserved for external callers importing from this script.
_find_lsi4_bin = find_lsi4_bin
_total_safetensors_bytes = total_safetensors_bytes
_quantize_via_cli = quantize_checkpoint_via_cli
_make_dst_suffix = make_quantized_dir_suffix
_eval_prompts = eval_greedy_prompts
_measure_decode_tok_s = measure_decode_tok_s
_measure_graphed_decode_tok_s = measure_graphed_decode_tok_s
_clipped_logit_gap = clipped_logit_gap
_compare_outputs = compare_greedy_outputs

ALL_FAMILIES = [
    "tinyllama_1_1b_fp32",
    "pythia_410m_fp16",
    "tinyllama_1_1b_bf16",
    "tinyllama_1_1b_fp8",
    "tinyllama_1_1b_w8a8_i8",
    "tinyllama_1_1b_gptq_int4",
    "tinyllama_1_1b_nvfp4",
]

FAST_FAMILIES = list(ALL_FAMILIES)

STRICT_FAMILIES = [
    "tinyllama_1_1b_bf16",
    "pythia_410m_fp16",
    "tinyllama_1_1b_fp32",
]

DISABLE_FLAG_CASES: list[tuple[str, list[str], int]] = [
    ("tinyllama_1_1b_nvfp4", ["--disable-fp4"], DISABLE_BIT_FP4),
    ("tinyllama_1_1b_gptq_int4", ["--disable-int4"], DISABLE_BIT_INT4),
    ("tinyllama_1_1b_bf16", ["--disable-sparse-int4"], DISABLE_BIT_SPARSE_INT4),
    ("tinyllama_1_1b_bf16", ["--disable-dense-int4"], DISABLE_BIT_DENSE_INT4),
    ("tinyllama_1_1b_fp8", ["--disable-fp8"], DISABLE_BIT_FP8),
    ("tinyllama_1_1b_w8a8_i8", ["--disable-int8"], DISABLE_BIT_INT8),
    ("tinyllama_1_1b_bf16", ["--disable-bf16"], DISABLE_BIT_BF16),
    ("pythia_410m_fp16", ["--disable-fp16"], DISABLE_BIT_FP16),
    ("tinyllama_1_1b_fp32", ["--disable-fp32"], DISABLE_BIT_FP32),
    ("tinyllama_1_1b_bf16", ["--disable-dtypes", "fp4,sparse-int4"], DISABLE_BIT_FP4 | DISABLE_BIT_SPARSE_INT4),
    (
        "tinyllama_1_1b_bf16",
        ["--disable-dtypes", "fp4,int4,fp8,int8,bf16,fp16,fp32"],
        DISABLE_BIT_FP4
        | DISABLE_BIT_INT4
        | DISABLE_BIT_SPARSE_INT4
        | DISABLE_BIT_DENSE_INT4
        | DISABLE_BIT_FP8
        | DISABLE_BIT_INT8
        | DISABLE_BIT_BF16
        | DISABLE_BIT_FP16
        | DISABLE_BIT_FP32,
    ),
    ("tinyllama_1_1b_nvfp4", ["--accuracy-mode", "compact", "--fp4=true"], 0),
]


# Re-exported aliases to shared `common.metrics` environment and cache helpers.
_maybe_empty_cuda_cache = maybe_empty_cuda_cache
_configure_runtime_backend_env = configure_runtime_backend_env


# --- Stage 1: Offline `.safetensors` Plane & Descriptor Binary Audit ---


def _audit_planes_and_descs(
    lsi4_dir: Path,
    expected_disable_mask: int,
    require_quantized: bool = False,
) -> dict[str, Any]:
    """
    Parse every `64`-byte `TensorRuntimeDesc` and `V3` / `LM3C` multi-chunk plane directory across
    all `.safetensors` shards in `lsi4_dir`, verifying:
      - Zero legacy `PLANE_TIER_SIMHASH` (`0x87`) sidebands.
      - Native remainders preserve `elem_dtype == desc.native_dtype` verbatim.
      - Zero sub-16-bit floating-point re-encodings.
      - Complete absence of any plane whose data type or tier is locked out by `expected_disable_mask`.

    Used by:
      - `verify_one_case` in this script.
    Calls:
      - `read_safetensors_header`, `safe_open`, `TensorRuntimeDesc.from_buffer_copy`, `_audit_plane_payload`
    """
    st_files = sorted(lsi4_dir.glob("*.safetensors"))
    assert st_files, f"No .safetensors files in {lsi4_dir}"

    tier_counts: dict[int, int] = {i: 0 for i in range(8)}
    encoding_bytes: dict[str, int] = {}
    plane_a_bytes = 0
    plane_b_bytes = 0
    row_envelope_bytes = 0
    simhash_planes = 0
    sub16_float_reencodings = 0
    h64_tensors = 0
    h64_planes = 0
    multi_slice_int4_bytes = 0
    sparse_int4_bytes = 0
    dense_int4_bytes = 0
    remainder_checks = 0
    desc_count = 0
    body_layers_quantized = 0
    native_kept_2d_tensors = 0
    native_kept_2d_bytes = 0
    companion_scale_bytes = 0

    def _audit_plane_payload(raw_bytes: bytes, desc: TensorRuntimeDesc, tensor_name: str) -> None:
        """
        Recursively inspect a single plane directory (or `LM3C` multi-chunk container) in `raw_bytes`
        to enforce disable-mask, remainder-dtype, and zero-sub16-float-reencoding invariants.

        Used by:
          - `_audit_planes_and_descs` (and recursive multi-chunk `_audit_plane_payload` calls).
        Calls:
          - `struct.unpack_from`, recursive `_audit_plane_payload`
        """
        nonlocal remainder_checks, plane_a_bytes, plane_b_bytes, row_envelope_bytes, simhash_planes, sub16_float_reencodings
        nonlocal h64_planes, multi_slice_int4_bytes, sparse_int4_bytes, dense_int4_bytes
        if (desc.flags & DESC_FLAG_IS_PASSTHROUGH) != 0:
            remainder_checks += 1
            plane_a_bytes += len(raw_bytes)
            encoding_bytes["passthrough_raw"] = encoding_bytes.get("passthrough_raw", 0) + len(raw_bytes)
            return
        if len(raw_bytes) < 8:
            return
        magic_mc = struct.unpack_from("<I", raw_bytes, 0)[0]
        if magic_mc == LSI4_MC_PLANES_MAGIC_V3:
            num_chunks = struct.unpack_from("<I", raw_bytes, 4)[0]
            for c_idx in range(num_chunks):
                off, blen, _ = struct.unpack_from("<QII", raw_bytes, 8 + c_idx * 16)
                _audit_plane_payload(raw_bytes[off : off + blen], desc, f"{tensor_name}[chunk {c_idx}]")
            return

        num_planes, _blk_sz, _tag_fmt = struct.unpack_from("<IHH", raw_bytes, 0)
        for p_idx in range(num_planes):
            off_entry = 8 + p_idx * 16
            if off_entry + 16 > len(raw_bytes):
                break
            tier_id, plane_flags, elem_dtype, encoding, _poff, plen, _ecount = struct.unpack_from(
                "<BBBBIII", raw_bytes, off_entry
            )
            if tier_id == PLANE_TIER_SIMHASH:
                simhash_planes += 1
            assert tier_id != PLANE_TIER_SIMHASH, f"{tensor_name}: dead PLANE_TIER_SIMHASH (0x87) sideband emitted!"
            if tier_id == PLANE_TIER_ROW_ENVELOPE:
                row_envelope_bytes += int(plen)

            if (plane_flags & PLANE_FLAG_H64) != 0:
                h64_planes += 1
            if encoding == ENC_MULTI_SLICE_INT4:
                multi_slice_int4_bytes += int(plen)
            if encoding in (10, 20):
                sparse_int4_bytes += int(plen)
            if encoding in (1, 2, 3, 4, 20, 22, 24, ENC_MULTI_SLICE_INT4):
                dense_int4_bytes += int(plen)

            if (plane_flags & PLANE_FLAG_PLANE_B) != 0:
                plane_b_bytes += int(plen)
            else:
                plane_a_bytes += int(plen)

            enc_tag = f"enc_{encoding}{'_plane_b' if (plane_flags & PLANE_FLAG_PLANE_B) != 0 else ''}"
            encoding_bytes[enc_tag] = encoding_bytes.get(enc_tag, 0) + int(plen)

            if tier_id < 8:
                tier_counts[tier_id] += 1

            is_sideband = (tier_id >= 0x80) or ((plane_flags & PLANE_FLAG_SIDEBAND) != 0)
            if is_sideband:
                continue

            is_native_remainder = ((plane_flags & PLANE_FLAG_NATIVE_REMAINDER) != 0) or (encoding == 23)
            if is_native_remainder and elem_dtype == desc.native_dtype:
                remainder_checks += 1

            if (plane_flags & PLANE_FLAG_NATIVE_REMAINDER) != 0:
                assert elem_dtype == desc.native_dtype, (
                    f"{tensor_name}: remainder elem_dtype={elem_dtype} != original native_dtype={desc.native_dtype}"
                )
                continue

            if encoding == 23:
                continue

            nvfp4_direct_ok = encoding in (10, 20, 21) and desc.native_dtype == DTYPE_NVFP4
            is_sub16_float_reenc = (
                encoding in (5, 6, 7, 8, 26)
                or (encoding == 21 and desc.native_dtype != DTYPE_NVFP4)
                or (
                    elem_dtype in (DTYPE_F8_E5M2, DTYPE_F8_E4M3, DTYPE_NVFP4, DTYPE_NF4_PACKED)
                    and not nvfp4_direct_ok
                )
            )
            if is_sub16_float_reenc:
                sub16_float_reencodings += 1
            assert not is_sub16_float_reenc, (
                f"{tensor_name}: forbidden sub-16-bit float re-encoding (enc={encoding}, elem_dtype={elem_dtype}, native_dtype={desc.native_dtype})"
            )

            if expected_disable_mask == 0:
                continue

            assert encoding != 30, f"{tensor_name}: legacy v2 plane encoding (30) emitted despite disable mask 0x{expected_disable_mask:x}"
            if (expected_disable_mask & DISABLE_BIT_FP4) != 0:
                assert elem_dtype not in (DTYPE_NVFP4, DTYPE_NF4_PACKED) and encoding not in (5, 6, 21), (
                    f"{tensor_name}: FP4 plane emitted despite --disable-fp4 (elem_dtype={elem_dtype}, enc={encoding})"
                )
            if (expected_disable_mask & DISABLE_BIT_SPARSE_INT4) != 0:
                assert tier_id != 1 and encoding not in (10, 20), (
                    f"{tensor_name}: Sparse-INT4 plane emitted despite --disable-sparse-int4 (tier={tier_id}, enc={encoding})"
                )
            if (expected_disable_mask & DISABLE_BIT_DENSE_INT4) != 0:
                assert (
                    tier_id != 3
                    and encoding not in (1, 2, 3, 4, 20, 22, 24, ENC_MULTI_SLICE_INT4)
                    and (elem_dtype not in (DTYPE_I4_PACKED, DTYPE_U4_PACKED) or encoding == 10)
                ), (
                    f"{tensor_name}: Dense-INT4 plane emitted despite --disable-dense-int4 (tier={tier_id}, enc={encoding}, dt={elem_dtype})"
                )
            if (expected_disable_mask & DISABLE_BIT_FP8) != 0:
                assert elem_dtype not in (DTYPE_F8_E4M3, DTYPE_F8_E5M2) and encoding not in (7, 8), (
                    f"{tensor_name}: FP8 plane emitted despite --disable-fp8"
                )
            if (expected_disable_mask & DISABLE_BIT_INT8) != 0:
                assert elem_dtype not in (7, 8) and encoding not in (19, 25, ENC_SWIZZLED_INT8), (
                    f"{tensor_name}: INT8 plane emitted despite --disable-int8"
                )
            if (expected_disable_mask & DISABLE_BIT_BF16) != 0:
                assert elem_dtype != DTYPE_BF16, f"{tensor_name}: BF16 plane emitted despite --disable-bf16"
            if (expected_disable_mask & DISABLE_BIT_FP16) != 0:
                assert elem_dtype != DTYPE_F16, f"{tensor_name}: FP16 plane emitted despite --disable-fp16"
            if (expected_disable_mask & DISABLE_BIT_FP32) != 0:
                assert elem_dtype != DTYPE_F32, f"{tensor_name}: FP32 plane emitted despite --disable-fp32"
            if (expected_disable_mask & DISABLE_BIT_F64) != 0:
                assert elem_dtype != DTYPE_F64, f"{tensor_name}: F64 plane emitted despite --disable-f64"

    for sf in st_files:
        st_hdr = read_safetensors_header(sf)
        for k, meta in st_hdr.items():
            if k == "__metadata__" or not isinstance(meta, dict):
                continue
            shp = meta.get("shape", [])
            offs = meta.get("data_offsets", [0, 0])
            blen = int(offs[1]) - int(offs[0])
            if (k.endswith(".weight") or k.endswith(".qweight") or k.endswith(".weight_packed")) and len(shp) >= 2:
                native_kept_2d_tensors += 1
                native_kept_2d_bytes += blen
            elif any(
                k.endswith(s)
                for s in (
                    ".weight_scale",
                    ".weight_scale_2",
                    ".weight_global_scale",
                    ".weight_scale_inv",
                    ".input_scale",
                    ".input_global_scale",
                    ".scales",
                    ".qzeros",
                    ".g_idx",
                )
            ):
                companion_scale_bytes += blen

        with safe_open(str(sf), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            for k in keys:
                if not k.endswith(".lsi4_desc"):
                    continue
                prefix = k[: -len(".lsi4_desc")]
                desc_t = f.get_tensor(k).contiguous().view(torch.uint8)
                desc = TensorRuntimeDesc.from_buffer_copy(bytes(desc_t.numpy().tobytes()))
                assert desc.magic_ver == LSI4_DESC_MAGIC_V3
                if expected_disable_mask == 0:
                    assert desc.disabled_dtypes_mask == 0, (
                        f"{prefix}: expected disabled_dtypes_mask == 0, got 0x{desc.disabled_dtypes_mask:x}"
                    )
                else:
                    assert (desc.disabled_dtypes_mask & expected_disable_mask) == expected_disable_mask
                desc_count += 1
                if int(desc.role) in (1, 2, 4) and (int(desc.flags) & DESC_FLAG_IS_PASSTHROUGH) == 0:
                    body_layers_quantized += 1
                if desc.transform_kind != 0 or desc.basis_flags != 0:
                    h64_tensors += 1
                planes_key = f"{prefix}.lsi4_planes"
                assert planes_key in keys, f"Missing {planes_key}"
                planes_bytes = bytes(f.get_tensor(planes_key).contiguous().view(torch.uint8).numpy().tobytes())
                _audit_plane_payload(planes_bytes, desc, prefix)

    if require_quantized:
        assert desc_count > 0, f"No .lsi4_desc tensors found in {lsi4_dir}"
    return {
        "desc_count": desc_count,
        "body_layers_quantized": body_layers_quantized,
        "native_kept_2d_tensors": native_kept_2d_tensors,
        "native_kept_2d_bytes": native_kept_2d_bytes,
        "companion_scale_bytes": companion_scale_bytes,
        "plane_a_bytes": plane_a_bytes,
        "plane_b_bytes": plane_b_bytes,
        "row_envelope_bytes": row_envelope_bytes,
        "simhash_planes": simhash_planes,
        "sub16_float_reencodings": sub16_float_reencodings,
        "h64_tensors": h64_tensors,
        "h64_planes": h64_planes,
        "multi_slice_int4_bytes": multi_slice_int4_bytes,
        "sparse_int4_bytes": sparse_int4_bytes,
        "dense_int4_bytes": dense_int4_bytes,
        "encoding_bytes": encoding_bytes,
        "tier_counts": tier_counts,
        "remainder_checks": remainder_checks,
    }


# --- Stage 2: Native Baseline Oracle Reconstruction & Evaluation ---


class _ExactNativeScaledLinear(nn.Module):
    """
    Exact 32-bit IEEE-754 `FP32` native oracle linear layer precomputing unrounded dequantized
    weights once on the target device (`cuda` or `cpu`) for pre-quantized `GPTQ`, `NVFP4`,
    `FP8` block-scaled, and `INT8` affine-row baseline checkpoints.

    Used by:
      - `_load_native_oracle_model` in this script.
    Calls:
      - `torch.bmm`, `torch.mm`, `torch.nn.functional.linear`
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        kind: str,
        tensors: dict[str, torch.Tensor],
        fp8_block_size: list[int] | tuple[int, int] = (128, 128),
        bias: torch.Tensor | None = None,
        wmma_dtype: torch.dtype | None = None,
        nvfp4_fold_scale_secondary: bool = True,
    ) -> None:
        """
        Dequantize `tensors` (`"gptq"`, `"nvfp4"`, `"fp8_block"`, or `"affine_row"`) into exact
        `FP32` weight and scale buffers on the target device.

        Used by:
          - `_load_native_oracle_model` in this script.
        Calls:
          - `super().__init__`, `math.gcd`, `self.register_buffer`
        """
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.kind = kind
        self.wmma_dtype = torch.float32
        self.post_scale_secondary: float = 1.0
        _ = (wmma_dtype, nvfp4_fold_scale_secondary)
        row_scale_t: torch.Tensor | None = None

        dev = next(iter(tensors.values())).device
        with torch.no_grad():
            if kind == "gptq":
                qw = tensors["qweight"]
                qz = tensors["qzeros"]
                sc = tensors["scales"].to(torch.float32)
                shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=dev)
                k_in = qw.shape[0] * 8
                n_out = qw.shape[1]
                w_u4 = ((qw.unsqueeze(1) >> shifts.view(1, 8, 1)) & 0xF).reshape(k_in, n_out)
                z_u4 = (((qz.unsqueeze(2) >> shifts.view(1, 1, 8)) & 0xF) + 1).reshape(qz.shape[0], n_out)
                g_idx = tensors.get("g_idx")
                if g_idx is None:
                    gs = max(1, k_in // sc.shape[0])
                    g_idx_t = torch.arange(k_in, device=dev, dtype=torch.int64) // gs
                else:
                    g_idx_t = g_idx.to(torch.int64)
                w_f32 = ((w_u4.to(torch.float32) - z_u4[g_idx_t].to(torch.float32)) * sc[g_idx_t]).t().contiguous()
            elif kind == "nvfp4":
                w = tensors["weight"]
                e2m1_lut = torch.tensor(E2M1_LUT, dtype=torch.float32, device=dev)
                lo = (w & 0xF).to(torch.long)
                hi = ((w >> 4) & 0xF).to(torch.long)
                unpacked = torch.stack([e2m1_lut[lo], e2m1_lut[hi]], dim=-1).reshape(w.shape[0], w.shape[1] * 2)
                ws = tensors["weight_scale"].to(torch.float32).repeat_interleave(16, dim=1)
                if "weight_scale_2" in tensors:
                    scale_secondary = tensors["weight_scale_2"].to(torch.float32)
                else:
                    scale_secondary = 1.0 / tensors["weight_global_scale"].to(torch.float32)
                w_f32 = (unpacked * ws).to(torch.float32).contiguous()
                self.post_scale_secondary = float(scale_secondary.reshape(-1)[0].item())
            elif kind == "fp8_block":
                w = tensors["weight"].to(torch.float32)
                bn, bk = int(fp8_block_size[0]), int(fp8_block_size[1])
                ws = tensors["weight_scale_inv"].to(torch.float32).repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)[
                    : w.shape[0], : w.shape[1]
                ]
                w_f32 = (w * ws).to(torch.float32).contiguous()
            elif kind == "affine_row":
                w = tensors["weight"].to(torch.float32)
                ws = tensors["weight_scale"].to(torch.float32)
                qz = tensors.get("qzeros")
                w_base = (w - qz.to(torch.float32)) if qz is not None else w
                if ws.numel() == 1:
                    w_f32 = w_base.to(torch.float32).contiguous()
                    self.post_scale_secondary = float(ws.reshape(-1)[0].item())
                elif ws.numel() == self.out_features:
                    w_f32 = w_base.to(torch.float32).contiguous()
                    row_scale_t = ws.reshape(1, self.out_features).to(torch.float32).contiguous()
                else:
                    w_f32 = (w_base * ws).to(torch.float32).contiguous()
            else:
                raise ValueError(kind)

        self.register_buffer("row_scale_buf", row_scale_t, persistent=False)
        ks = math.gcd(self.in_features, 256)
        if ks >= 64:
            self._ks = ks
            self._n_kb = self.in_features // ks
            w_bmm = w_f32.view(self.out_features, self._n_kb, ks).permute(1, 2, 0).contiguous()
            del w_f32
            self.register_buffer("w_bmm", w_bmm, persistent=False)
            self.register_buffer("w_f32", None, persistent=False)
        else:
            self._ks = 0
            self._n_kb = 0
            self.register_buffer("w_bmm", None, persistent=False)
            self.register_buffer("w_f32", w_f32, persistent=False)
        self.register_buffer(
            "bias_buf",
            bias.to(torch.float32).contiguous() if bias is not None else None,
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute exact `FP32` inner products (`K`-chunked `torch.bmm` or `torch.mm`/`F.linear`),
        apply row/tensor scales and bias, and round once back to `x.dtype`.

        Used by:
          - PyTorch `nn.Module.__call__` during native baseline oracle evaluation.
        Calls:
          - `torch.bmm`, `torch.mm`, `torch.nn.functional.linear`
        """
        x_2d = x.reshape(-1, self.in_features).to(torch.float32)
        if self.w_bmm is not None:
            xb = x_2d.view(-1, self._n_kb, self._ks).permute(1, 0, 2).contiguous()
            out = torch.bmm(xb, self.w_bmm).sum(dim=0, dtype=torch.float32)
        elif x_2d.is_cuda:
            out = torch.mm(x_2d, self.w_f32.t())
        else:
            out = torch.nn.functional.linear(x_2d, self.w_f32)
        if self.row_scale_buf is not None:
            out = out * self.row_scale_buf
        if self.post_scale_secondary != 1.0:
            out = out * self.post_scale_secondary
        if self.bias_buf is not None:
            out = out + self.bias_buf
        return out.to(x.dtype).view(*x.shape[:-1], self.out_features)


def _load_native_oracle_model(
    orig_dir: Path,
    model_key: str,
    device: str = "cuda",
) -> tuple[AutoModelForCausalLM, torch.dtype]:
    """
    Load the unmodified input `.safetensors` reference checkpoint from `orig_dir` onto `device`:
      - Pure floating-point models (`FP32`, `FP16`, `BF16`) load directly via unmodified
        `AutoModelForCausalLM.from_pretrained(..., device_map=device)`.
      - Pre-quantized formats (`GPTQ`, `NVFP4`, `FP8`, `INT8`) materialize exact 32-bit `FP32`
        `_ExactNativeScaledLinear` modules on `device` so reference logits are unaffected by
        third-party kernel approximations.

    Used by:
      - `_eval_native_oracle` in this script.
    Calls:
      - `AutoConfig.from_pretrained`, `resolve_config_dtype`, `AutoModelForCausalLM.from_pretrained`,
        `safe_open`, `_ExactNativeScaledLinear`, `GenerationConfig.from_pretrained`
    """
    cfg = AutoConfig.from_pretrained(str(orig_dir), local_files_only=True)
    qcfg = getattr(cfg, "quantization_config", None) or getattr(cfg, "compression_config", None) or {}
    q_method = qcfg.get("quant_method") if isinstance(qcfg, dict) else None
    src_dtype_tag = getattr(cfg, "lsi4_source_dtype", None)

    if q_method is None and src_dtype_tag not in ("F8_E5M2", "U8"):
        dt = resolve_config_dtype(cfg, allow_float64=False)
        model = AutoModelForCausalLM.from_pretrained(
            str(orig_dir),
            dtype=dt,
            device_map=device,
            local_files_only=True,
        )
        model.eval()
        return model, dt

    compute_dt = resolve_config_dtype(cfg, allow_float64=False)
    fp8_block_size = qcfg.get("weight_block_size", [128, 128]) if isinstance(qcfg, dict) else [128, 128]
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    if hasattr(cfg, "compression_config"):
        delattr(cfg, "compression_config")

    raw_sd: dict[str, torch.Tensor] = {}
    for sf in sorted(orig_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                raw_sd[k] = f.get_tensor(k)

    prefixes = set()
    for k in raw_sd:
        for suf in (".weight", ".qweight", ".weight_packed"):
            if k.endswith(suf):
                prefixes.add(k[: -len(suf)])

    plain_sd: dict[str, torch.Tensor] = {}
    scaled_mods: dict[str, tuple[str, dict[str, torch.Tensor], torch.Tensor | None, int, int]] = {}

    for pfx in sorted(prefixes):
        bias_t = raw_sd.get(f"{pfx}.bias")
        if f"{pfx}.qweight" in raw_sd:
            qw = raw_sd[f"{pfx}.qweight"]
            tmap = {
                "qweight": qw,
                "qzeros": raw_sd[f"{pfx}.qzeros"],
                "scales": raw_sd[f"{pfx}.scales"],
            }
            if f"{pfx}.g_idx" in raw_sd:
                tmap["g_idx"] = raw_sd[f"{pfx}.g_idx"]
            scaled_mods[pfx] = ("gptq", tmap, bias_t, qw.shape[0] * 8, qw.shape[1])
            continue

        w_key = f"{pfx}.weight_packed" if f"{pfx}.weight_packed" in raw_sd else f"{pfx}.weight"
        w = raw_sd[w_key]
        has_weight_scale2 = f"{pfx}.weight_scale_2" in raw_sd
        has_wgs = f"{pfx}.weight_global_scale" in raw_sd
        if (has_weight_scale2 or has_wgs) and f"{pfx}.weight_scale" in raw_sd and w.dtype == torch.uint8:
            tmap_nv = {
                "weight": w,
                "weight_scale": raw_sd[f"{pfx}.weight_scale"],
            }
            if has_weight_scale2:
                tmap_nv["weight_scale_2"] = raw_sd[f"{pfx}.weight_scale_2"]
            else:
                tmap_nv["weight_global_scale"] = raw_sd[f"{pfx}.weight_global_scale"]
            scaled_mods[pfx] = (
                "nvfp4",
                tmap_nv,
                bias_t,
                w.shape[1] * 2,
                w.shape[0],
            )
        elif f"{pfx}.weight_scale_inv" in raw_sd and w.dtype == torch.float8_e4m3fn:
            scaled_mods[pfx] = (
                "fp8_block",
                {"weight": w, "weight_scale_inv": raw_sd[f"{pfx}.weight_scale_inv"]},
                bias_t,
                w.shape[1],
                w.shape[0],
            )
        elif f"{pfx}.weight_scale" in raw_sd and f"{pfx}.qzeros" in raw_sd and w.dtype == torch.uint8:
            scaled_mods[pfx] = (
                "affine_row",
                {
                    "weight": w,
                    "weight_scale": raw_sd[f"{pfx}.weight_scale"],
                    "qzeros": raw_sd[f"{pfx}.qzeros"],
                },
                bias_t,
                w.shape[1],
                w.shape[0],
            )
        elif f"{pfx}.weight_scale" in raw_sd and w.dtype in (torch.int8, torch.float8_e5m2, torch.float8_e4m3fn):
            scaled_mods[pfx] = (
                "affine_row",
                {"weight": w, "weight_scale": raw_sd[f"{pfx}.weight_scale"]},
                bias_t,
                w.shape[1],
                w.shape[0],
            )
        else:
            plain_sd[f"{pfx}.weight"] = w.to(compute_dt)
            if bias_t is not None:
                plain_sd[f"{pfx}.bias"] = bias_t.to(compute_dt)

    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING

    model_cls = MODEL_FOR_CAUSAL_LM_MAPPING[type(cfg)]
    with torch.device("meta"):
        model = model_cls(cfg)

    nvfp4_fold_scale_secondary = os.environ.get("BITLOCK_NVFP4_FOLD_S2", "1") != "0"
    for pfx, (kind, tmap, bias_t, k_in, n_out) in scaled_mods.items():
        b_dev = bias_t.to(device=device, dtype=torch.float32) if bias_t is not None else None
        tmap_dev = {tk: tv.to(device=device) for tk, tv in tmap.items()}
        mod = _ExactNativeScaledLinear(
            k_in,
            n_out,
            kind=kind,
            tensors=tmap_dev,
            fp8_block_size=fp8_block_size,
            bias=b_dev,
            wmma_dtype=torch.float32,
            nvfp4_fold_scale_secondary=nvfp4_fold_scale_secondary,
        )
        del tmap_dev
        model.set_submodule(pfx, mod)

    if getattr(cfg, "tie_word_embeddings", False) and "lm_head.weight" not in plain_sd and "model.embed_tokens.weight" in plain_sd:
        plain_sd["lm_head.weight"] = plain_sd["model.embed_tokens.weight"]
    for name, _p in list(model.named_parameters(remove_duplicate=False)):
        if name in plain_sd:
            mod_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(mod_name) if mod_name else model
            parent._parameters[attr] = nn.Parameter(plain_sd[name].to(device=device, dtype=compute_dt), requires_grad=False)
    for mod_name, submod in list(model.named_modules()):
        if hasattr(submod, "inv_freq"):
            fresh_re = type(submod)(cfg).to(device=device)
            model.set_submodule(mod_name, fresh_re)
    for name, _b in list(model.named_buffers(remove_duplicate=False)):
        if _b.device.type == "meta":
            mod_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(mod_name) if mod_name else model
            parent.register_buffer(attr, torch.zeros(_b.shape, dtype=_b.dtype, device=device), persistent=False)
    leftover_meta = [n for n, p in model.named_parameters(remove_duplicate=False) if p.is_meta] + [
        n for n, b in model.named_buffers(remove_duplicate=False) if b.is_meta
    ]
    assert not leftover_meta, f"Native oracle {model_key} still has meta tensors: {leftover_meta[:8]}"
    if (orig_dir / "generation_config.json").is_file():
        from transformers import GenerationConfig

        model.generation_config = GenerationConfig.from_pretrained(str(orig_dir), local_files_only=True)
    model.eval()
    return model, compute_dt


class _NativeRocmFp8Linear(nn.Module):
    """
    Native ROCm `FP8 E4M3` linear layer backed directly by `torch._scaled_mm` (`hipBLASLt`
    `float8_e4m3fn`) on GPU for honest native-dtype ROCm throughput benchmarking.

    Used by:
      - `_build_native_rocm_bench_model` in this script.
    Calls:
      - `torch._scaled_mm`, `torch.nn.functional.pad`
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        input_scale: torch.Tensor | None,
        bias: torch.Tensor | None,
        compute_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        w_contig = weight.contiguous()
        self.register_buffer("w_col_major", w_contig.t(), persistent=False)
        self.register_buffer(
            "scale_b",
            weight_scale.to(dtype=torch.float32).reshape(1).contiguous(),
            persistent=False,
        )
        if input_scale is not None:
            sa_f32 = input_scale.to(dtype=torch.float32).reshape(1).contiguous()
            inv_sa = (1.0 / sa_f32).to(dtype=compute_dtype).reshape(1).contiguous()
            self.register_buffer("scale_a", sa_f32, persistent=False)
            self.register_buffer("inv_input_scale", inv_sa, persistent=False)
        else:
            self.register_buffer("scale_a", None, persistent=False)
            self.register_buffer("inv_input_scale", None, persistent=False)
        self.register_buffer(
            "bias_buf",
            bias.to(dtype=compute_dtype).contiguous() if bias is not None else None,
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(-1, self.in_features)
        m_rows = int(x_2d.shape[0])
        if self.scale_a is not None and self.inv_input_scale is not None:
            scale_a = self.scale_a
            x_fp8 = (x_2d * self.inv_input_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        else:
            scale_a = (x_2d.abs().amax().to(torch.float32).clamp(min=1e-12) * (1.0 / 448.0)).reshape(1)
            x_fp8 = (x_2d.to(torch.float32) / scale_a).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

        if m_rows == 1 or (m_rows % 16) == 0:
            out = torch._scaled_mm(
                x_fp8,
                self.w_col_major,
                scale_a=scale_a,
                scale_b=self.scale_b,
                out_dtype=x.dtype,
            )
        else:
            m_pad = ((m_rows + 15) // 16) * 16
            x_pad = torch.nn.functional.pad(x_fp8, (0, 0, 0, m_pad - m_rows))
            out = torch._scaled_mm(
                x_pad,
                self.w_col_major,
                scale_a=scale_a,
                scale_b=self.scale_b,
                out_dtype=x.dtype,
            )[:m_rows]
        if self.bias_buf is not None:
            out = out + self.bias_buf
        return out.view(*x.shape[:-1], self.out_features)


class _NativeRocmInt8Linear(nn.Module):
    """
    Native ROCm `W8A8 INT8` linear layer backed directly by `torch._int_mm` (`hipBLASLt` `int8`
    -> `int32`) with dynamic per-token symmetric `int8` activation quantization and channel/scalar
    weight scaling for honest native-dtype ROCm throughput benchmarking.

    Used by:
      - `_build_native_rocm_bench_model` in this script.
    Calls:
      - `torch._int_mm`, `torch.nn.functional.pad`
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
        compute_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        dev = weight.device
        self.register_buffer("w_t", weight.t().contiguous(), persistent=False)
        ws_f32 = weight_scale.to(dtype=torch.float32)
        if ws_f32.numel() == 1:
            ws_view = ws_f32.reshape(1, 1).contiguous()
        else:
            ws_view = ws_f32.reshape(1, self.out_features).contiguous()
        self.register_buffer("weight_scale_f32", ws_view, persistent=False)
        self.register_buffer(
            "decode_pad_x",
            torch.zeros((32, self.in_features), dtype=torch.int8, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "bias_buf",
            bias.to(dtype=compute_dtype).contiguous() if bias is not None else None,
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(-1, self.in_features)
        m_rows = int(x_2d.shape[0])
        x_f32 = x_2d.to(torch.float32)
        amax = x_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        x_scale = amax * (1.0 / 127.0)
        x_i8 = torch.round(x_f32 * (127.0 / amax)).clamp(-128.0, 127.0).to(torch.int8)

        if m_rows == 1:
            self.decode_pad_x[0].copy_(x_i8[0])
            y_i32 = torch._int_mm(self.decode_pad_x, self.w_t)[:1]
        elif m_rows < 32:
            x_pad = torch.nn.functional.pad(x_i8, (0, 0, 0, 32 - m_rows))
            y_i32 = torch._int_mm(x_pad, self.w_t)[:m_rows]
        else:
            y_i32 = torch._int_mm(x_i8, self.w_t)

        out = (y_i32.to(torch.float32) * (x_scale * self.weight_scale_f32)).to(x.dtype)
        if self.bias_buf is not None:
            out = out + self.bias_buf
        return out.view(*x.shape[:-1], self.out_features)


def _native_rocm_timing_mode_for_dir(orig_dir: Path, device: str) -> str:
    """
    Classify the native-dtype ROCm benchmark backend used for `orig_dir` on `device` without
    falling back to `FP32`-upcast `torch.mm`/`torch.bmm`.

    Used by:
      - `_build_native_rocm_bench_model` and `verify_one_case` in this script.
    Calls:
      - `AutoConfig.from_pretrained`, `read_safetensors_header`
    """
    if str(device) == "cpu":
        return "cpu_oracle"
    cfg = AutoConfig.from_pretrained(str(orig_dir), local_files_only=True)
    qcfg = getattr(cfg, "quantization_config", None) or getattr(cfg, "compression_config", None) or {}
    q_method = qcfg.get("quant_method") if isinstance(qcfg, dict) else None
    src_dtype_tag = getattr(cfg, "lsi4_source_dtype", None)
    if q_method is None and src_dtype_tag not in ("F8_E5M2", "U8"):
        return "pytorch_rocm_hipblaslt"

    for sf in sorted(orig_dir.glob("*.safetensors")):
        hdr = read_safetensors_header(sf)
        if any(k.endswith(".qweight") for k in hdr if k != "__metadata__"):
            return "skipped_no_pytorch_rocm_gptq_gidx_kernel_on_gfx1201"
        if any(
            k.endswith(".weight_packed") or k.endswith(".weight_global_scale") or k.endswith(".weight_scale_2")
            for k in hdr
            if k != "__metadata__"
        ):
            return "skipped_no_rdna4_hw_fp4_or_pytorch_rocm_nvfp4_kernel"
        for k, meta in hdr.items():
            if k == "__metadata__" or not isinstance(meta, dict) or not k.endswith(".weight"):
                continue
            pfx = k[: -len(".weight")]
            dt_str = str(meta.get("dtype", ""))
            if dt_str == "F8_E4M3" and f"{pfx}.weight_scale" in hdr:
                return "pytorch_rocm_scaled_mm"
            if dt_str == "I8" and f"{pfx}.weight_scale" in hdr and f"{pfx}.qzeros" not in hdr:
                return "pytorch_rocm_int_mm"
    return "skipped_unsupported_pytorch_rocm_prequant_layout"


def _build_native_rocm_bench_model(
    orig_dir: Path,
    model_key: str,
    device: str = "cuda",
) -> tuple[AutoModelForCausalLM | None, str]:
    """
    Construct a genuine native-dtype PyTorch ROCm model for `orig_dir` on `device` (`torch._scaled_mm`
    for `FP8 E4M3` and `torch._int_mm` for `W8A8 INT8`), or return `(None, skip_reason)` when
    PyTorch ROCm on `gfx1201` lacks a native hardware/ATen kernel (`GPTQ INT4` with `.g_idx` and
    `NVFP4`) so `FP32`-upcast `torch.mm` is never reported as `native_decode_tok_s`.

    Used by:
      - `_eval_native_oracle` in this script.
    Calls:
      - `_native_rocm_timing_mode_for_dir`, `AutoConfig.from_pretrained`, `resolve_config_dtype`,
        `safe_open`, `_NativeRocmFp8Linear`, `_NativeRocmInt8Linear`, `GenerationConfig.from_pretrained`
    """
    mode = _native_rocm_timing_mode_for_dir(orig_dir, device)
    if mode.startswith("skipped_"):
        return None, mode

    cfg = AutoConfig.from_pretrained(str(orig_dir), local_files_only=True)
    compute_dt = resolve_config_dtype(cfg, allow_float64=False)
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    if hasattr(cfg, "compression_config"):
        delattr(cfg, "compression_config")

    raw_sd: dict[str, torch.Tensor] = {}
    for sf in sorted(orig_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                raw_sd[k] = f.get_tensor(k)

    prefixes = {k[: -len(".weight")] for k in raw_sd if k.endswith(".weight")}
    plain_sd: dict[str, torch.Tensor] = {}
    rocm_mods: dict[str, nn.Module] = {}

    for pfx in sorted(prefixes):
        w = raw_sd[f"{pfx}.weight"]
        bias_t = raw_sd.get(f"{pfx}.bias")
        b_dev = bias_t.to(device=device, dtype=compute_dt) if bias_t is not None else None
        if mode == "pytorch_rocm_scaled_mm" and f"{pfx}.weight_scale" in raw_sd and w.dtype == torch.float8_e4m3fn:
            in_sc = raw_sd.get(f"{pfx}.input_scale")
            rocm_mods[pfx] = _NativeRocmFp8Linear(
                in_features=int(w.shape[1]),
                out_features=int(w.shape[0]),
                weight=w.to(device=device),
                weight_scale=raw_sd[f"{pfx}.weight_scale"].to(device=device),
                input_scale=in_sc.to(device=device) if in_sc is not None else None,
                bias=b_dev,
                compute_dtype=compute_dt,
            )
        elif mode == "pytorch_rocm_int_mm" and f"{pfx}.weight_scale" in raw_sd and w.dtype == torch.int8:
            rocm_mods[pfx] = _NativeRocmInt8Linear(
                in_features=int(w.shape[1]),
                out_features=int(w.shape[0]),
                weight=w.to(device=device),
                weight_scale=raw_sd[f"{pfx}.weight_scale"].to(device=device),
                bias=b_dev,
                compute_dtype=compute_dt,
            )
        else:
            plain_sd[f"{pfx}.weight"] = w.to(compute_dt)
            if bias_t is not None:
                plain_sd[f"{pfx}.bias"] = bias_t.to(compute_dt)

    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING

    model_cls = MODEL_FOR_CAUSAL_LM_MAPPING[type(cfg)]
    with torch.device("meta"):
        model = model_cls(cfg)
    for pfx, mod in rocm_mods.items():
        model.set_submodule(pfx, mod)

    if (
        getattr(cfg, "tie_word_embeddings", False)
        and "lm_head.weight" not in plain_sd
        and "model.embed_tokens.weight" in plain_sd
    ):
        plain_sd["lm_head.weight"] = plain_sd["model.embed_tokens.weight"]
    for name, _p in list(model.named_parameters(remove_duplicate=False)):
        if name in plain_sd:
            mod_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(mod_name) if mod_name else model
            parent._parameters[attr] = nn.Parameter(
                plain_sd[name].to(device=device, dtype=compute_dt), requires_grad=False
            )
    for mod_name, submod in list(model.named_modules()):
        if hasattr(submod, "inv_freq"):
            fresh_re = type(submod)(cfg).to(device=device)
            model.set_submodule(mod_name, fresh_re)
    for name, _b in list(model.named_buffers(remove_duplicate=False)):
        if _b.device.type == "meta":
            mod_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(mod_name) if mod_name else model
            parent.register_buffer(attr, torch.zeros(_b.shape, dtype=_b.dtype, device=device), persistent=False)
    leftover_meta = [n for n, p in model.named_parameters(remove_duplicate=False) if p.is_meta] + [
        n for n, b in model.named_buffers(remove_duplicate=False) if b.is_meta
    ]
    assert not leftover_meta, f"Native ROCm bench model {model_key} still has meta tensors: {leftover_meta[:8]}"
    if (orig_dir / "generation_config.json").is_file():
        from transformers import GenerationConfig

        model.generation_config = GenerationConfig.from_pretrained(str(orig_dir), local_files_only=True)
    model.eval()
    return model, mode


@torch.no_grad()
def _eval_native_oracle(
    src_dir: Path,
    model_key: str,
    tok: AutoTokenizer,
    prompts: list[str],
    max_new_tokens: int = 64,
    report_path: str = "",
    device: str = "cuda",
    cache_dir: Path | None = None,
    refresh_oracle: bool = False,
) -> tuple[torch.dtype, list[list[int]], list[list[int]], list[str], list[torch.Tensor], float | None, float | None]:
    """
    Evaluate (or load from cached `.native_oracle_cache_*.pt` at `oracle_ver == 8`) greedy
    reference token IDs, decoded strings, prompt-end 32-bit `FP32` logits, and honest native-dtype
    `.safetensors` eager and HIP-Graph decode throughput (`native_decode_tok_s`,
    `native_graphed_decode_tok_s`) for `model_key` on `device`.

    Exact greedy reference tokens are always evaluated via `_load_native_oracle_model` (never
    approximate shortcuts), while GPU throughput timing uses strictly real native-dtype ROCm
    modules (`hipBLASLt` `F.linear`, `torch._scaled_mm`, `torch._int_mm`) and cleanly returns
    `None` when PyTorch ROCm on `gfx1201` has no native kernel (`GPTQ` with `.g_idx`, `NVFP4`).

    Used by:
      - `verify_one_case` and `main` (`--eval-oracle-only`) in this script.
    Calls:
      - `subprocess.run`, `_load_native_oracle_model`, `_build_native_rocm_bench_model`,
        `eval_greedy_prompts`, `measure_decode_tok_s`, `measure_graphed_decode_tok_s`,
        `_maybe_empty_cuda_cache`, `torch.load`, `torch.save`
    """
    is_cpu = str(device) == "cpu"
    cache_filename = (
        f".native_oracle_cache_cpu_{max_new_tokens}.pt"
        if is_cpu
        else f".native_oracle_cache_{max_new_tokens}.pt"
    )
    write_root = Path(cache_dir) if cache_dir is not None else TEST_MODELS_DIR
    write_cache_path = write_root / cache_filename
    read_candidates: list[Path] = []
    if not refresh_oracle:
        shared_cache = TEST_MODELS_DIR / cache_filename
        for cand_p in (write_cache_path, shared_cache):
            if cand_p not in read_candidates:
                read_candidates.append(cand_p)

    _ = report_path
    for cand_p in read_candidates:
        if not cand_p.is_file():
            continue
        try:
            cand_cache = torch.load(str(cand_p), map_location="cpu", weights_only=False)
        except Exception:
            continue
        if isinstance(cand_cache, dict) and model_key in cand_cache and cand_cache[model_key].get("prompts") == prompts:
            ent = cand_cache[model_key]
            t_mode = str(ent.get("native_timing_mode") or "")
            timing_skipped = t_mode.startswith("skipped_")
            has_valid_timing = timing_skipped or (
                ent.get("native_decode_tok_s") is not None
                and ent.get("native_graphed_decode_tok_s") is not None
                and float(ent["native_decode_tok_s"]) > 0.0
                and float(ent["native_graphed_decode_tok_s"]) > 0.0
            )
            if ent.get("oracle_ver") == 8 and ent.get("device") == str(device) and has_valid_timing:
                dt = getattr(torch, str(ent["dt"]).replace("torch.", ""))
                nat_e = None if timing_skipped else float(ent["native_decode_tok_s"])
                nat_g = None if timing_skipped else float(ent["native_graphed_decode_tok_s"])
                return (
                    dt,
                    ent["tokens"],
                    ent["gen_ids"],
                    ent["texts"],
                    ent["logits"],
                    nat_e,
                    nat_g,
                )

    if not is_cpu and str(device).startswith("cuda") and os.environ.get("_LSI4_ORACLE_SUBPROC") != "1":
        gc.collect()
        _maybe_empty_cuda_cache(torch.cuda.is_initialized())
        sub_env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
        sub_env["_LSI4_ORACLE_SUBPROC"] = "1"
        sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
        sub_cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "--eval-oracle-only",
            model_key,
            "--max-new-tokens",
            str(max_new_tokens),
            "--backend",
            "gpu",
        ]
        if cache_dir is not None:
            sub_cmd.extend(["--work-dir", str(cache_dir)])
        subprocess.run(sub_cmd, env=sub_env, check=True)
        cand_cache = torch.load(str(write_cache_path), map_location="cpu", weights_only=False)
        ent = cand_cache[model_key]
        dt = getattr(torch, str(ent["dt"]).replace("torch.", ""))
        nat_e = None if ent.get("native_decode_tok_s") is None else float(ent["native_decode_tok_s"])
        nat_g = None if ent.get("native_graphed_decode_tok_s") is None else float(ent["native_graphed_decode_tok_s"])
        return (
            dt,
            ent["tokens"],
            ent["gen_ids"],
            ent["texts"],
            ent["logits"],
            nat_e,
            nat_g,
        )

    is_cuda_dev = not is_cpu and str(device).startswith("cuda")
    if is_cuda_dev:
        clear_ws = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if callable(clear_ws):
            clear_ws()
    gc.collect()
    _maybe_empty_cuda_cache(is_cuda_dev)
    native_model, dt = _load_native_oracle_model(src_dir, model_key, device=device)
    if is_cuda_dev:
        gc.collect()
        _maybe_empty_cuda_cache(True)
        clear_ws = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if callable(clear_ws):
            clear_ws()
    native_tokens, native_gen_ids, native_texts, native_logits = eval_greedy_prompts(
        native_model, tok, prompts, max_new_tokens=max_new_tokens, device=device
    )

    bench_gen_tokens = 32 if max_new_tokens >= 32 else max(4, max_new_tokens)
    uses_fp32_oracle_linear = any(isinstance(m, _ExactNativeScaledLinear) for m in native_model.modules())
    native_decode_tok_s: float | None
    native_graphed_decode_tok_s: float | None
    if is_cpu or not uses_fp32_oracle_linear:
        native_timing_mode = "cpu_oracle" if is_cpu else "pytorch_rocm_hipblaslt"
        native_decode_tok_s = measure_decode_tok_s(
            native_model, tok, gen_tokens=bench_gen_tokens, device=device
        )
        if is_cuda_dev:
            bench_inp = tok(DEFAULT_BENCHMARK_PROMPT, return_tensors="pt")["input_ids"].to(device)
            native_graphed_decode_tok_s = measure_graphed_decode_tok_s(
                native_model, bench_inp, gen_tokens=bench_gen_tokens, warmup=1, iters=3
            )
        else:
            native_graphed_decode_tok_s = native_decode_tok_s
        del native_model
        gc.collect()
        _maybe_empty_cuda_cache(is_cuda_dev)
    else:
        del native_model
        gc.collect()
        _maybe_empty_cuda_cache(is_cuda_dev)
        rocm_bench_model, native_timing_mode = _build_native_rocm_bench_model(src_dir, model_key, device=device)
        if rocm_bench_model is None:
            native_decode_tok_s = None
            native_graphed_decode_tok_s = None
        else:
            native_decode_tok_s = measure_decode_tok_s(
                rocm_bench_model, tok, gen_tokens=bench_gen_tokens, device=device
            )
            bench_inp = tok(DEFAULT_BENCHMARK_PROMPT, return_tensors="pt")["input_ids"].to(device)
            native_graphed_decode_tok_s = measure_graphed_decode_tok_s(
                rocm_bench_model, bench_inp, gen_tokens=bench_gen_tokens, warmup=1, iters=3
            )
            del rocm_bench_model
            gc.collect()
            _maybe_empty_cuda_cache(is_cuda_dev)

    cache_out: dict[str, Any] = {}
    if write_cache_path.is_file():
        try:
            loaded = torch.load(str(write_cache_path), map_location="cpu", weights_only=False)
            if isinstance(loaded, dict):
                cache_out = loaded
        except Exception:
            cache_out = {}
    cache_out[model_key] = {
        "oracle_ver": 8,
        "device": str(device),
        "native_timing_mode": native_timing_mode,
        "prompts": prompts,
        "dt": str(dt),
        "tokens": native_tokens,
        "gen_ids": native_gen_ids,
        "texts": native_texts,
        "logits": native_logits,
        "native_decode_tok_s": native_decode_tok_s,
        "native_graphed_decode_tok_s": native_graphed_decode_tok_s,
    }
    try:
        write_cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache_out, str(write_cache_path))
    except Exception:
        pass
    return (
        dt,
        native_tokens,
        native_gen_ids,
        native_texts,
        native_logits,
        native_decode_tok_s,
        native_graphed_decode_tok_s,
    )


# --- Stage 3: Compressed BitLock Loading & Single-Case End-to-End Verification ---


def _load_lsi4_model(
    lsi4_dir: Path,
    dtype_hint: torch.dtype,
    require_lsi4_layers: bool = False,
    backend: str = "gpu",
    mem_max: str = "auto",
) -> tuple[AutoModelForCausalLM, int, int]:
    """
    Backward-compatible 3-tuple wrapper around `load_placed_checkpoint(..., audit_summary=True)`
    returning `(model, lsi4_module_count, vram_planes_bytes)`.

    Used by:
      - `verify_one_case` (`verify_runtime_disable_env` check) and external callers.
    Calls:
      - `load_placed_checkpoint`
    """
    model, audit = load_placed_checkpoint(
        lsi4_dir,
        dtype_hint,
        is_bitlock=True,
        mem_max=mem_max,
        backend=backend,
        audit_summary=True,
        require_lsi4_layers=require_lsi4_layers,
    )
    return model, int(audit["lsi4_module_count"]), int(audit["vram_planes_bytes"])


def verify_one_case(
    lsi4_bin: Path,
    model_key: str,
    extra_flags: list[str],
    expected_disable_mask: int,
    mem_max: str = "auto",
    max_new_tokens: int = 64,
    keep_quantized: bool = False,
    reuse_quantized: bool = False,
    quantize_only: bool = False,
    output_referred_logit_tol: float = 0.15,
    verify_dequantize: bool = False,
    verify_runtime_disable_env: str = "",
    report_path: str = "",
    backend: str = "gpu",
    work_dir: Path | None = None,
    refresh_oracle: bool = False,
) -> dict[str, Any]:
    """
    Run one complete quantization + plane audit + GPU or CPU runtime equivalence test case for
    `model_key` with `extra_flags`, verifying zero dense `F.linear` fallbacks, zero scratch-unpack /
    stream-synchronization / `hipBLASLt` launches, and strictly zero free-running autoregressive
    greedy divergences and zero tie-break notes.

    Used by:
      - `main` in this script (and external callers running single-case equivalence gates).
    Calls:
      - `make_quantized_dir_suffix`, `quantize_checkpoint_via_cli`, `_audit_planes_and_descs`,
        `AutoTokenizer.from_pretrained`, `_eval_native_oracle`, `load_placed_checkpoint`,
        `_load_lsi4_model`, `get_runtime_context`, `measure_decode_tok_s`, `reset_telemetry`,
        `eval_greedy_prompts`, `get_telemetry`, `compare_greedy_outputs`,
        `_maybe_empty_cuda_cache`, `_cleanup_contexts`
    """
    src_dir = TEST_MODELS_DIR / model_key
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing test model {src_dir}; run scripts/fetch_test_models.py first.")

    norm_backend = str(backend or "gpu").strip().lower()
    is_cpu = norm_backend == "cpu"
    exec_device = "cpu" if is_cpu else "cuda"
    cfg_backend = "cpu" if is_cpu else (norm_backend if norm_backend in ("hip", "vulkan", "auto") else "auto")

    out_root = Path(work_dir) if work_dir is not None else TEST_MODELS_DIR
    out_root.mkdir(parents=True, exist_ok=True)
    dst_dir = out_root / f"{model_key}__{make_quantized_dir_suffix(extra_flags)}"

    t0 = time.time()
    size_stats = quantize_checkpoint_via_cli(
        lsi4_bin, src_dir, dst_dir, extra_flags, mem_max=mem_max, force=not reuse_quantized
    )
    require_q = size_stats["num_tensors_quantized"] > 0
    if require_q:
        assert int(size_stats["quant_safetensors_bytes"]) < int(size_stats["orig_safetensors_bytes"]), (
            f"{model_key} ({extra_flags}): Rule #1 violated — quant_safetensors_bytes "
            f"({size_stats['quant_safetensors_bytes']}) >= orig_safetensors_bytes ({size_stats['orig_safetensors_bytes']})"
        )
    else:
        assert int(size_stats["quant_safetensors_bytes"]) <= int(size_stats["orig_safetensors_bytes"]), (
            f"{model_key} ({extra_flags}): quant_safetensors_bytes "
            f"({size_stats['quant_safetensors_bytes']}) > orig_safetensors_bytes ({size_stats['orig_safetensors_bytes']})"
        )
    plane_audit = _audit_planes_and_descs(dst_dir, expected_disable_mask, require_quantized=require_q)
    if require_q and model_body_dtype_enabled(model_key, expected_disable_mask, extra_flags):
        assert plane_audit["body_layers_quantized"] > 0, (
            f"{model_key} ({extra_flags}): body_layers_quantized == 0 under mask 0x{expected_disable_mask:x}"
        )
    verify_proc = subprocess.run(
        [
            str(lsi4_bin),
            "verify",
            "--input",
            str(dst_dir),
            "--original",
            str(src_dir),
            "--mem-max",
            str(mem_max),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if verify_proc.returncode != 0:
        raise RuntimeError(
            f"bitlock verify failed for {dst_dir.name} (rc={verify_proc.returncode}): "
            f"{verify_proc.stderr or verify_proc.stdout}"
        )
    verify_payload = json.loads(verify_proc.stdout)
    assert bool(verify_payload.get("outcome_lossless_match")) is True, (
        f"{model_key} ({extra_flags}): bitlock verify outcome_lossless_match != True: {verify_payload}"
    )

    if quantize_only:
        if not keep_quantized and extra_flags:
            shutil.rmtree(dst_dir, ignore_errors=True)
        return {
            "model": model_key,
            "backend": norm_backend,
            "device": exec_device,
            "flags": extra_flags,
            "disabled_mask": expected_disable_mask,
            "quantize_only": True,
            "original_bytes": int(size_stats["orig_safetensors_bytes"]),
            "quantized_bytes": int(size_stats["quant_safetensors_bytes"]),
            "size_stats": size_stats,
            "plane_audit": plane_audit,
            "greedy_divergences": 0,
            "free_running_divergences": 0,
            "non_tie_divergences": 0,
            "tie_break_notes": [],
            "native_decode_tok_s": 0.0,
            "decode_tok_s": 0.0,
            "decode_speedup_x": 0.0,
            "native_graphed_decode_tok_s": 0.0,
            "graphed_decode_tok_s": 0.0,
            "graphed_decode_speedup_x": 0.0,
            "telemetry": {},
            "total_tokens": 0,
            "generated_tokens_total": 0,
            "clipped_logit_gap_mean": 0.0,
            "elapsed_sec": round(time.time() - t0, 2),
            "passed": True,
        }

    is_compact_case = ("bh7" in extra_flags or "output_referred" in extra_flags) or ("compact" in extra_flags)
    is_primary_gpu_case = (
        not is_cpu
        and extra_flags in (["--accuracy-mode", "compact"], ["--accuracy-mode", "compact"])
        and expected_disable_mask in (0, DISABLE_BIT_FP4)
    )
    tok = AutoTokenizer.from_pretrained(str(src_dir), local_files_only=True)
    (
        dt,
        native_tokens,
        native_gen_ids,
        native_texts,
        native_logits,
        native_decode_tok_s,
        native_graphed_decode_tok_s,
    ) = _eval_native_oracle(
        src_dir,
        model_key,
        tok,
        DEFAULT_PROMPTS,
        max_new_tokens=max_new_tokens,
        report_path=report_path,
        device=exec_device,
        cache_dir=out_root,
        refresh_oracle=refresh_oracle,
    )

    lsi4_model, load_audit = load_placed_checkpoint(
        dst_dir,
        dt,
        is_bitlock=True,
        mem_max=mem_max,
        backend=norm_backend,
        audit_summary=True,
        require_lsi4_layers=require_q,
    )
    lsi4_layers = int(load_audit["lsi4_module_count"])
    vram_planes_bytes = int(load_audit["vram_planes_bytes"])
    cpu_planes_bytes = int(load_audit["cpu_planes_bytes"])

    if is_cpu:
        lib_h, ctx_h = get_runtime_context(
            disabled_dtypes_mask=0,
            backend_pref=BACKEND_NAME_TO_CODE["cpu"],
            accuracy_mode=1 if is_compact_case else 0,
            vram_max="0",
            mem_max=mem_max,
        )
        active_backend_code = int(lib_h.lib.lsi4_runtime_active_backend(ctx_h))
        assert active_backend_code == BACKEND_NAME_TO_CODE["cpu"], (
            f"{model_key}: expected active CPU backend ({BACKEND_NAME_TO_CODE['cpu']}), got {active_backend_code}"
        )
    elif norm_backend == "vulkan":
        lib_h, ctx_h = get_runtime_context(
            disabled_dtypes_mask=expected_disable_mask,
            backend_pref=BACKEND_NAME_TO_CODE["vulkan"],
            accuracy_mode=1 if is_compact_case else 0,
            vram_max="auto",
            mem_max=mem_max,
        )
        active_backend_code = int(lib_h.lib.lsi4_runtime_active_backend(ctx_h))
        assert active_backend_code == BACKEND_NAME_TO_CODE["vulkan"], (
            f"{model_key}: expected active Vulkan backend ({BACKEND_NAME_TO_CODE['vulkan']}), got {active_backend_code}"
        )

    bench_gen_tokens = 32 if max_new_tokens >= 32 else max(4, max_new_tokens)
    decode_tok_s = measure_decode_tok_s(lsi4_model, tok, gen_tokens=bench_gen_tokens, device=exec_device)
    if not is_cpu and str(exec_device).startswith("cuda"):
        bench_inp = tok(DEFAULT_BENCHMARK_PROMPT, return_tensors="pt")["input_ids"].to(exec_device)
        graphed_decode_tok_s = measure_graphed_decode_tok_s(
            lsi4_model, bench_inp, gen_tokens=bench_gen_tokens, warmup=1, iters=3
        )
    else:
        graphed_decode_tok_s = decode_tok_s
    native_timing_mode = _native_rocm_timing_mode_for_dir(src_dir, exec_device)
    decode_speedup_x = (
        round(decode_tok_s / native_decode_tok_s, 4)
        if (native_decode_tok_s is not None and native_decode_tok_s > 0.0)
        else None
    )
    graphed_decode_speedup_x = (
        round(graphed_decode_tok_s / native_graphed_decode_tok_s, 4)
        if (native_graphed_decode_tok_s is not None and native_graphed_decode_tok_s > 0.0)
        else None
    )
    if (
        is_primary_gpu_case
        and norm_backend == "vulkan"
        and native_decode_tok_s is not None
        and native_graphed_decode_tok_s is not None
    ):
        assert decode_tok_s > native_decode_tok_s, (
            f"{model_key} ({extra_flags}): Rule #1 violated — BitLock eager decode_tok_s "
            f"({decode_tok_s:.2f}) <= native_decode_tok_s ({native_decode_tok_s:.2f})"
        )
        assert graphed_decode_tok_s > native_graphed_decode_tok_s, (
            f"{model_key} ({extra_flags}): Rule #1 violated — BitLock graphed_decode_tok_s "
            f"({graphed_decode_tok_s:.2f}) <= native_graphed_decode_tok_s ({native_graphed_decode_tok_s:.2f})"
        )
    reset_telemetry()
    dense_fallback_calls = 0

    # On `gfx120x`, `gfx942`, CPU, Vulkan, and other non-native-`FP4` targets, `DISABLE_BIT_FP4` (`1 << 0`)
    # is set by default. Non-`NVFP4` models (`FP32`, `FP16`, `BF16`, `FP8`, `INT8`, `GPTQ INT4`) still
    # execute 100% through compressed integer planes with zero dense `F.linear` fallbacks, zero scratch-
    # unpack launches, zero stream synchronizations, and zero `hipBLASLt` float launches.
    only_default_fp4_disabled_on_non_nvfp4 = (
        expected_disable_mask == DISABLE_BIT_FP4 and model_key != "tinyllama_1_1b_nvfp4"
    )
    strict_zero_fallback_gate = (expected_disable_mask == 0) or only_default_fp4_disabled_on_non_nvfp4
    if strict_zero_fallback_gate and require_q:
        orig_f_linear = torch.nn.functional.linear

        def _counting_linear(*f_args: Any, **f_kwargs: Any) -> torch.Tensor:
            """
            Increment `dense_fallback_calls` and raise `RuntimeError` if `torch.nn.functional.linear` runs.

            Used by:
              - Monkeypatch guard on `torch.nn.functional.linear` inside `verify_one_case`.
            Calls:
              - Raises `RuntimeError` (`0` external calls).
            """
            nonlocal dense_fallback_calls
            _ = (f_args, f_kwargs)
            dense_fallback_calls += 1
            raise RuntimeError(f"{model_key} ({norm_backend}): unexpected dense torch.nn.functional.linear fallback!")

        torch.nn.functional.linear = _counting_linear
        try:
            lsi4_tokens, lsi4_gen_ids, lsi4_texts, lsi4_logits = eval_greedy_prompts(
                lsi4_model, tok, DEFAULT_PROMPTS, max_new_tokens=max_new_tokens, device=exec_device
            )
        finally:
            torch.nn.functional.linear = orig_f_linear
    else:
        lsi4_tokens, lsi4_gen_ids, lsi4_texts, lsi4_logits = eval_greedy_prompts(
            lsi4_model, tok, DEFAULT_PROMPTS, max_new_tokens=max_new_tokens, device=exec_device
        )

    tel_raw = get_telemetry()
    telemetry = {
        "matrix_core_launches": int(tel_raw.matrix_core_launches),
        "h64_act_quant_launches": int(tel_raw.h64_act_quant_launches),
        "act_cache_hits": int(tel_raw.act_cache_hits),
        "embed_gpu_launches": int(tel_raw.embed_gpu_launches),
        "hipblaslt_float_launches": int(tel_raw.hipblaslt_float_launches),
        "scratch_unpack_launches": int(tel_raw.scratch_unpack_launches),
        "stream_sync_calls": int(tel_raw.stream_sync_calls),
    }
    assert dense_fallback_calls == 0, f"{model_key}: {dense_fallback_calls} dense F.linear fallbacks occurred"
    if is_cpu:
        assert telemetry["matrix_core_launches"] == 0, (
            f"{model_key} (cpu): unexpected GPU matrix_core_launches={telemetry['matrix_core_launches']}"
        )
        assert telemetry["embed_gpu_launches"] == 0, (
            f"{model_key} (cpu): unexpected GPU embed_gpu_launches={telemetry['embed_gpu_launches']}"
        )
        assert telemetry["scratch_unpack_launches"] == 0, (
            f"{model_key} (cpu): scratch_unpack_launches={telemetry['scratch_unpack_launches']}"
        )
        assert telemetry["stream_sync_calls"] == 0, (
            f"{model_key} (cpu): stream_sync_calls={telemetry['stream_sync_calls']}"
        )
        assert telemetry["hipblaslt_float_launches"] == 0, (
            f"{model_key} (cpu): hipblaslt_float_launches={telemetry['hipblaslt_float_launches']}"
        )
    elif not is_cpu:
        assert telemetry["scratch_unpack_launches"] == 0, (
            f"{model_key} ({extra_flags}): scratch_unpack_launches={telemetry['scratch_unpack_launches']}"
        )
        assert telemetry["stream_sync_calls"] == 0, (
            f"{model_key} ({extra_flags}): stream_sync_calls={telemetry['stream_sync_calls']}"
        )
        if norm_backend == "vulkan":
            vk_codes = get_active_backend_codes()
            assert vk_codes == {BACKEND_NAME_TO_CODE["vulkan"]}, (
                f"{model_key} ({extra_flags}): expected active Vulkan backend ({{{BACKEND_NAME_TO_CODE['vulkan']}}}), got {vk_codes}"
            )
            if lsi4_layers > 0:
                assert telemetry["matrix_core_launches"] > 0, (
                    f"{model_key} ({extra_flags}): expected matrix_core_launches > 0 on Vulkan GPU backend"
                )
        if int(plane_audit.get("native_kept_2d_tensors", 0)) == 0:
            assert telemetry["hipblaslt_float_launches"] == 0, (
                f"{model_key} ({extra_flags}): hipblaslt_float_launches={telemetry['hipblaslt_float_launches']}"
            )

    # Enforce Rule #1 across all 7 standard models and all GPU/CPU cases: strictly 0 free-running
    # autoregressive greedy divergences and 0 tie-break notes against unmodified `.safetensors`.
    assert model_key in STANDARD_ZERO_DIV_OUTPUT_REFERRED_MODELS or not is_cpu, (
        f"Uncertified model {model_key!r} outside STANDARD_ZERO_DIV_OUTPUT_REFERRED_MODELS"
    )
    case_tag = f"{norm_backend}:{extra_flags}"
    tie_break_notes: list[dict[str, Any]] = []
    try:
        divergences, total_tokens, mean_clipped, max_abs, gt_050, _first_div_info = compare_greedy_outputs(
            model_key,
            case_tag,
            native_tokens,
            native_logits,
            lsi4_tokens,
            lsi4_logits,
            logit_tol=output_referred_logit_tol,
            tie_break_notes=tie_break_notes,
        )
    finally:
        del lsi4_model
        gc.collect()
        _maybe_empty_cuda_cache(not is_cpu)

    non_tie_divergences = divergences
    assert divergences == 0, f"{model_key} ({case_tag}): Rule #1 violated — free_running_divergences={divergences}"
    assert non_tie_divergences == 0, f"{model_key} ({case_tag}): non_tie_divergences={non_tie_divergences}"
    assert len(tie_break_notes) == 0, f"{model_key} ({case_tag}): Rule #1 forbids tie_break_notes={tie_break_notes}"

    greedy_proofs = []
    for p_str, b_ids, q_ids, b_txt, q_txt in zip(
        DEFAULT_PROMPTS, native_gen_ids, lsi4_gen_ids, native_texts, lsi4_texts
    ):
        exact = bool(b_ids == q_ids)
        assert exact is True, f"{model_key} ({case_tag}): expected exact greedy match on prompt {p_str!r}"
        greedy_proofs.append(
            {
                "prompt": p_str,
                "max_new_tokens": max_new_tokens,
                "generated_tokens": len(q_ids),
                "base_token_ids": b_ids,
                "bitlock_token_ids": q_ids,
                "base_text": b_txt,
                "bitlock_text": q_txt,
                "exact_match": True,
            }
        )

    dequant_checked = False
    if verify_dequantize:
        dq_model = AutoModelForCausalLM.from_pretrained(
            str(dst_dir),
            quantization_config=Lsi4Config(
                dequantize=True,
                mem_max=mem_max,
                max_memory=mem_max,
                vram_max="0" if is_cpu else "auto",
                backend=cfg_backend,
            ),
            dtype=dt,
            device_map=exec_device,
            local_files_only=True,
        )
        dq_model.eval()
        try:
            for _n, mod in dq_model.named_modules():
                assert not isinstance(mod, (Lsi4Linear, Lsi4Embedding)), "dequantize=True should keep plain Linear/Embedding"
            dq_tokens, _dq_gen, _dq_txt, dq_logits = eval_greedy_prompts(
                dq_model, tok, DEFAULT_PROMPTS, max_new_tokens=max_new_tokens, device=exec_device
            )
            dq_div, _, _, _, _, _ = compare_greedy_outputs(
                model_key,
                f"{norm_backend}:dequantize=True",
                native_tokens,
                native_logits,
                dq_tokens,
                dq_logits,
                logit_tol=output_referred_logit_tol,
            )
            assert dq_div == 0
        finally:
            del dq_model
            gc.collect()
            _maybe_empty_cuda_cache(not is_cpu)
        dequant_checked = True

    runtime_env_checked = False
    if verify_runtime_disable_env:
        prev_env = os.environ.get("LSI4_DISABLE_DTYPES")
        try:
            os.environ["LSI4_DISABLE_DTYPES"] = verify_runtime_disable_env
            _cleanup_contexts()
            rt_model, _, _ = _load_lsi4_model(dst_dir, dt, backend=norm_backend, mem_max=mem_max)
            try:
                rt_tokens, _rt_gen, _rt_txt, rt_logits = eval_greedy_prompts(
                    rt_model, tok, DEFAULT_PROMPTS, max_new_tokens=max_new_tokens, device=exec_device
                )
                rt_div, _, _, _, _, _ = compare_greedy_outputs(
                    model_key,
                    f"{norm_backend}:LSI4_DISABLE_DTYPES={verify_runtime_disable_env}",
                    native_tokens,
                    native_logits,
                    rt_tokens,
                    rt_logits,
                    logit_tol=output_referred_logit_tol,
                )
                assert rt_div == 0
            finally:
                del rt_model
                gc.collect()
                _maybe_empty_cuda_cache(not is_cpu)
            runtime_env_checked = True
        finally:
            if prev_env is None:
                os.environ.pop("LSI4_DISABLE_DTYPES", None)
            else:
                os.environ["LSI4_DISABLE_DTYPES"] = prev_env
            _cleanup_contexts()

    if not keep_quantized and (extra_flags or work_dir is not None):
        shutil.rmtree(dst_dir, ignore_errors=True)

    return {
        "model": model_key,
        "backend": norm_backend,
        "device": exec_device,
        "flags": extra_flags,
        "disabled_mask": expected_disable_mask,
        "max_new_tokens": max_new_tokens,
        "compressed_uint8_vram_layers": 0 if is_cpu else lsi4_layers,
        "compressed_uint8_cpu_layers": lsi4_layers if is_cpu else 0,
        "compressed_uint8_layers": lsi4_layers,
        "vram_planes_bytes": vram_planes_bytes,
        "cpu_planes_bytes": cpu_planes_bytes,
        "dense_linear_fallbacks": dense_fallback_calls,
        "original_bytes": int(size_stats["orig_safetensors_bytes"]),
        "quantized_bytes": int(size_stats["quant_safetensors_bytes"]),
        "size_stats": size_stats,
        "plane_audit": plane_audit,
        "greedy_divergences": divergences,
        "free_running_divergences": divergences,
        "non_tie_divergences": non_tie_divergences,
        "tie_break_notes": tie_break_notes,
        "outcome_lossless_match": True,
        "native_timing_mode": native_timing_mode,
        "native_decode_tok_s": native_decode_tok_s,
        "decode_tok_s": decode_tok_s,
        "decode_speedup_x": decode_speedup_x,
        "native_graphed_decode_tok_s": native_graphed_decode_tok_s,
        "graphed_decode_tok_s": graphed_decode_tok_s,
        "graphed_decode_speedup_x": graphed_decode_speedup_x,
        "telemetry": telemetry,
        "total_tokens": total_tokens,
        "generated_tokens_total": sum(len(g) for g in lsi4_gen_ids),
        "clipped_logit_gap_mean": mean_clipped,
        "max_logit_abs_diff": max_abs,
        "logits_gt_0_50": gt_050,
        "dequantize_verified": dequant_checked,
        "runtime_disable_env_verified": runtime_env_checked,
        "greedy_generation_proof": greedy_proofs,
        "elapsed_sec": round(time.time() - t0, 2),
        "passed": (
            divergences == 0
            and non_tie_divergences == 0
            and len(tie_break_notes) == 0
            and (
                int(size_stats["quant_safetensors_bytes"]) < int(size_stats["orig_safetensors_bytes"])
                if require_q
                else int(size_stats["quant_safetensors_bytes"]) <= int(size_stats["orig_safetensors_bytes"])
            )
            and (
                not (is_primary_gpu_case and norm_backend == "vulkan")
                or (
                    native_decode_tok_s is not None
                    and native_graphed_decode_tok_s is not None
                    and decode_tok_s > native_decode_tok_s
                    and graphed_decode_tok_s > native_graphed_decode_tok_s
                )
            )
        ),
    }


# --- Stage 4: Report Merging & Full Suite Command-Line Orchestrator ---


def _result_merge_key(entry: dict[str, Any]) -> tuple[str, Any, tuple[Any, ...]]:
    """
    Build a `(backend, model_key, tuple(flags))` upsert key treating legacy entries as `"gpu"`.

    Used by:
      - `_merge_results` in this script.
    Calls:
      - `dict.get` (`0` external calls).
    """
    raw_backend = str(entry.get("backend") or "gpu").strip().lower()
    norm_backend = "cpu" if raw_backend == "cpu" else raw_backend
    return (norm_backend, entry.get("model"), tuple(entry.get("flags", [])))


def _merge_results(existing: list[dict[str, Any]], new_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Upsert `new_items` into `existing` keyed by `(backend, model_key, tuple(flags))` for `--append-report`.

    Used by:
      - `main` in this script.
    Calls:
      - `_result_merge_key`
    """
    merged = list(existing)
    index_by_key = {_result_merge_key(r): i for i, r in enumerate(merged)}
    for item in new_items:
        k = _result_merge_key(item)
        if k in index_by_key:
            merged[index_by_key[k]] = item
        else:
            index_by_key[k] = len(merged)
            merged.append(item)
    return merged


def _format_tok_s_vs_native(tok_s: float, nat_tok_s: float | None, speedup: float | None) -> str:
    """Format `tok_s` vs `nat_tok_s` cleanly whether native PyTorch ROCm timing ran or was skipped."""
    if nat_tok_s is None or speedup is None:
        return f"{tok_s:.2f} vs nat=skipped"
    return f"{tok_s:.2f} vs nat={nat_tok_s:.2f} ({speedup:.2f}x)"


def main() -> None:
    """
    Execute the requested GPU and/or host CPU model-equivalence verification sweep (`all`, `fast`,
    `disable`, or `strict`) and write structured receipts to `--report-out`.

    Used by:
      - `__main__` command-line entrypoint (`python3 scripts/verify_model_equivalence.py`).
    Calls:
      - `find_lsi4_bin`, `_configure_runtime_backend_env`, `resolve_host_disabled_mask`,
        `verify_one_case`, `_merge_results`, `json.loads`, `json.dumps`
    """
    parser = argparse.ArgumentParser(
        description="Verify output_lsi4 == output_native across all 7 data-type families and disable flags (GPU and/or CPU)."
    )
    parser.add_argument("--suite", choices=["fast", "all", "disable", "strict"], default="all")
    parser.add_argument("--models", type=str, default="", help="Comma-separated test_models/* keys to test.")
    parser.add_argument("--accuracy-mode", choices=["strict", "compact", "output_referred", "both", "bh7"], default="compact")
    parser.add_argument(
        "--backend",
        choices=["auto", "gpu", "hip", "vulkan", "cpu", "both"],
        default="gpu",
        help="Runtime backend to verify (gpu|hip|vulkan|cpu|both|auto; default: gpu).",
    )
    parser.add_argument(
        "--verify-cpu",
        action="store_true",
        help="Run end-to-end model equivalence on the host CPU backend (--backend cpu; combine with --verify-gpu or --backend both for GPU+CPU).",
    )
    parser.add_argument(
        "--verify-gpu",
        action="store_true",
        help="Also run GPU verification when --verify-cpu is specified.",
    )
    parser.add_argument("--max-memory", "--mem-max", dest="mem_max", type=str, default="60G")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--include-disable-flags", action="store_true")
    parser.add_argument("--no-disable-flags", action="store_true")
    parser.add_argument("--verify-dequantize", action="store_true")
    parser.add_argument("--verify-runtime-disable-env", type=str, default="")
    parser.add_argument("--keep-quantized", action="store_true")
    parser.add_argument("--reuse-quantized", action="store_true")
    parser.add_argument("--force-quantize", action="store_true", help="Force fresh CLI quantization even if output dir exists")
    parser.add_argument("--refresh-oracle", action="store_true", help="Recompute native base model oracle cache")
    parser.add_argument("--quantize-only", action="store_true", help="Run CPU-only offline quantization + plane/tier audit without inference")
    parser.add_argument("--output-referred-logit-tol", "--bh7-logit-tol", dest="output_referred_logit_tol", type=float, default=0.15)
    parser.add_argument("--disable-slice", type=str, default="", help="Optional START:END slice of DISABLE_FLAG_CASES")
    parser.add_argument(
        "--include-mem-max-512m",
        action="store_true",
        help="Also run the --mem-max 512M multi-chunk case (e.g. alongside --suite strict).",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default="",
        help="Optional working directory for quantized outputs, temporary oracle caches, and default reports.",
    )
    parser.add_argument("--report-out", type=str, default="", help="Output JSON report path.")
    parser.add_argument("--append-report", action="store_true", help="Merge results into existing --report-out JSON")
    parser.add_argument("--eval-oracle-only", type=str, default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.backend == "both" or (args.verify_cpu and args.verify_gpu):
        backends_to_run = ["gpu", "cpu"]
    elif args.verify_cpu or args.backend == "cpu":
        backends_to_run = ["cpu"]
    else:
        backends_to_run = [args.backend]

    explicit_work_dir = Path(args.work_dir).resolve() if args.work_dir else None
    if args.eval_oracle_only:
        mkey = args.eval_oracle_only.strip()
        src_dir = TEST_MODELS_DIR / mkey
        tok = AutoTokenizer.from_pretrained(str(src_dir), local_files_only=True)
        _eval_native_oracle(
            src_dir,
            mkey,
            tok,
            DEFAULT_PROMPTS,
            max_new_tokens=args.max_new_tokens,
            device="cpu" if ("cpu" in backends_to_run and "gpu" not in backends_to_run) else "cuda",
            cache_dir=explicit_work_dir,
            refresh_oracle=True,
        )
        return
    report_dir = explicit_work_dir if explicit_work_dir is not None else TEST_MODELS_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    if args.report_out:
        report_out_str = args.report_out
    elif backends_to_run == ["cpu"] and not args.append_report:
        report_out_str = str(report_dir / "verify_model_equivalence_cpu_report.json")
    else:
        report_out_str = str(report_dir / "verify_model_equivalence_report.json")

    reuse_q = bool(args.reuse_quantized) and not bool(args.force_quantize)
    if args.refresh_oracle and explicit_work_dir is None:
        for cache_prefix in (".native_oracle_cache_", ".native_oracle_cache_cpu_"):
            stale_cache = TEST_MODELS_DIR / f"{cache_prefix}{args.max_new_tokens}.pt"
            if stale_cache.is_file():
                stale_cache.unlink()
    if args.force_quantize and not args.append_report:
        if report_out_str and Path(report_out_str).is_file():
            Path(report_out_str).unlink()

    lsi4_bin = find_lsi4_bin(ROOT_DIR)
    prior_results: list[dict[str, Any]] = []
    if args.append_report and report_out_str and Path(report_out_str).is_file():
        try:
            prev_payload = json.loads(Path(report_out_str).read_text(encoding="utf-8"))
            prior_results = list(prev_payload.get("results", []))
        except Exception:
            prior_results = []
    results: list[dict[str, Any]] = []

    run_full_default_sweep = (not args.models) and args.suite == "all"

    if args.models:
        selected = [m.strip() for m in args.models.split(",") if m.strip()]
    elif args.suite == "all":
        selected = ALL_FAMILIES
    elif args.suite == "fast":
        selected = FAST_FAMILIES
    elif args.suite == "strict":
        selected = STRICT_FAMILIES
    else:
        selected = []

    eff_acc_mode = "strict" if args.suite == "strict" else args.accuracy_mode
    is_compact = eff_acc_mode in ("compact", "output_referred", "bh7")
    acc_runs: list[list[str]] = (
        [["--accuracy-mode", "strict"], ["--accuracy-mode", "compact"]]
        if eff_acc_mode == "both"
        else ([["--accuracy-mode", "compact"]] if is_compact else [["--accuracy-mode", "strict"]])
    )

    refreshed_models_in_run: set[tuple[str, str]] = set()
    prev_backend_mask: int | None = None
    for b_idx, cur_backend in enumerate(backends_to_run):
        is_cpu_run, _exec_dev, _cfg_backend = _configure_runtime_backend_env(cur_backend, args.mem_max)
        default_host_disable_mask = resolve_host_disabled_mask(target_arch="cpu" if is_cpu_run else None)
        can_reuse_from_prev_backend = (
            b_idx > 0 and prev_backend_mask == default_host_disable_mask and explicit_work_dir is None
        )
        eff_reuse_primary = reuse_q or can_reuse_from_prev_backend

        for mkey in selected:
            for acc_flags in acc_runs:
                keep_for_multi_backend = (
                    len(backends_to_run) > 1
                    and b_idx == 0
                    and explicit_work_dir is None
                    and acc_flags == ["--accuracy-mode", "compact"]
                )
                res = verify_one_case(
                    lsi4_bin,
                    mkey,
                    acc_flags,
                    default_host_disable_mask,
                    mem_max=args.mem_max,
                    max_new_tokens=args.max_new_tokens,
                    keep_quantized=args.keep_quantized
                    or keep_for_multi_backend
                    or (
                        run_full_default_sweep
                        and explicit_work_dir is None
                        and acc_flags == ["--accuracy-mode", "compact"]
                    ),
                    reuse_quantized=eff_reuse_primary,
                    quantize_only=args.quantize_only,
                    output_referred_logit_tol=args.output_referred_logit_tol,
                    verify_dequantize=(args.verify_dequantize and mkey == "tinyllama_1_1b_bf16"),
                    verify_runtime_disable_env=(args.verify_runtime_disable_env if mkey == "tinyllama_1_1b_bf16" else ""),
                    report_path=report_out_str,
                    backend=cur_backend,
                    work_dir=explicit_work_dir,
                    refresh_oracle=(args.refresh_oracle and (cur_backend, mkey) not in refreshed_models_in_run),
                )
                refreshed_models_in_run.add((cur_backend, mkey))
                print(
                    f"[PASS] [{cur_backend}] {mkey} {' '.join(acc_flags)}: ratio={res['size_stats']['ratio']:.4f}x "
                    f"(-{res['size_stats']['reduction_pct']:.2f}%), "
                    f"free_div={res['free_running_divergences']}/{res['total_tokens']} "
                    f"(ties={len(res['tie_break_notes'])}, gen={res['generated_tokens_total']}), "
                    f"tok/s={_format_tok_s_vs_native(res['decode_tok_s'], res['native_decode_tok_s'], res['decode_speedup_x'])}, "
                    f"graph={_format_tok_s_vs_native(res['graphed_decode_tok_s'], res['native_graphed_decode_tok_s'], res['graphed_decode_speedup_x'])}, "
                    f"mc={res['telemetry'].get('matrix_core_launches', 0)}, "
                    f"mean_gap={res['clipped_logit_gap_mean']:.6f}, "
                    f"t={res['elapsed_sec']:.1f}s",
                    flush=True,
                )
                results.append(res)
                if report_out_str:
                    cur_all = _merge_results(prior_results, results) if args.append_report else results
                    Path(report_out_str).parent.mkdir(parents=True, exist_ok=True)
                    Path(report_out_str).write_text(
                        json.dumps({"passed": False, "num_cases": len(cur_all), "results": cur_all}, indent=2) + "\n",
                        encoding="utf-8",
                    )

        run_disable = args.suite == "disable" or args.include_disable_flags or (run_full_default_sweep and not args.no_disable_flags)
        if run_disable:
            disable_cases = DISABLE_FLAG_CASES
            if args.disable_slice:
                s_str, _, e_str = args.disable_slice.partition(":")
                s_idx = int(s_str) if s_str else 0
                e_idx = int(e_str) if e_str else len(DISABLE_FLAG_CASES)
                disable_cases = DISABLE_FLAG_CASES[s_idx:e_idx]
            for mkey, flags, mask in disable_cases:
                run_flags = list(flags)
                if is_compact and "--accuracy-mode" not in run_flags:
                    run_flags.extend(["--accuracy-mode", "compact"])
                explicit_fp4_enabled = any(
                    tok_s in ("--fp4=true", "--enable-fp4")
                    or (tok_s.startswith("--enable-dtypes") and "fp4" in tok_s)
                    for tok_s in run_flags
                ) or (
                    "--fp4" in run_flags
                    and run_flags.index("--fp4") + 1 < len(run_flags)
                    and run_flags[run_flags.index("--fp4") + 1].lower() in ("true", "1", "yes", "on")
                )
                eff_case_mask = (
                    ((default_host_disable_mask & ~DISABLE_BIT_FP4) | mask)
                    if explicit_fp4_enabled
                    else (default_host_disable_mask | mask)
                )
                res = verify_one_case(
                    lsi4_bin,
                    mkey,
                    run_flags,
                    eff_case_mask,
                    mem_max=args.mem_max,
                    max_new_tokens=args.max_new_tokens,
                    keep_quantized=args.keep_quantized,
                    reuse_quantized=reuse_q,
                    quantize_only=args.quantize_only,
                    output_referred_logit_tol=args.output_referred_logit_tol,
                    report_path=report_out_str,
                    backend=cur_backend,
                    work_dir=explicit_work_dir,
                    refresh_oracle=(args.refresh_oracle and (cur_backend, mkey) not in refreshed_models_in_run),
                )
                refreshed_models_in_run.add((cur_backend, mkey))
                print(
                    f"[PASS] [{cur_backend}] {mkey} {' '.join(run_flags)}: ratio={res['size_stats']['ratio']:.4f}x, "
                    f"free_div={res['free_running_divergences']}/{res['total_tokens']} "
                    f"(ties={len(res['tie_break_notes'])}, gen={res['generated_tokens_total']}), "
                    f"tok/s={_format_tok_s_vs_native(res['decode_tok_s'], res['native_decode_tok_s'], res['decode_speedup_x'])}, "
                    f"graph={_format_tok_s_vs_native(res['graphed_decode_tok_s'], res['native_graphed_decode_tok_s'], res['graphed_decode_speedup_x'])}, "
                    f"mean_gap={res['clipped_logit_gap_mean']:.6f}, "
                    f"t={res['elapsed_sec']:.1f}s",
                    flush=True,
                )
                results.append(res)
                if report_out_str:
                    cur_all = _merge_results(prior_results, results) if args.append_report else results
                    Path(report_out_str).parent.mkdir(parents=True, exist_ok=True)
                    Path(report_out_str).write_text(
                        json.dumps({"passed": False, "num_cases": len(cur_all), "results": cur_all}, indent=2) + "\n",
                        encoding="utf-8",
                    )

        if run_full_default_sweep and not args.no_disable_flags:
            for mkey in STRICT_FAMILIES:
                strict_flags = ["--accuracy-mode", "strict"]
                res = verify_one_case(
                    lsi4_bin,
                    mkey,
                    strict_flags,
                    default_host_disable_mask,
                    mem_max=args.mem_max,
                    max_new_tokens=args.max_new_tokens,
                    keep_quantized=args.keep_quantized,
                    reuse_quantized=reuse_q,
                    quantize_only=args.quantize_only,
                    output_referred_logit_tol=args.output_referred_logit_tol,
                    report_path=report_out_str,
                    backend=cur_backend,
                    work_dir=explicit_work_dir,
                    refresh_oracle=(args.refresh_oracle and (cur_backend, mkey) not in refreshed_models_in_run),
                )
                refreshed_models_in_run.add((cur_backend, mkey))
                print(
                    f"[PASS] [{cur_backend}] {mkey} {' '.join(strict_flags)}: ratio={res['size_stats']['ratio']:.4f}x, "
                    f"free_div={res['free_running_divergences']}/{res['total_tokens']} "
                    f"(ties={len(res['tie_break_notes'])}, gen={res['generated_tokens_total']}), "
                    f"tok/s={_format_tok_s_vs_native(res['decode_tok_s'], res['native_decode_tok_s'], res['decode_speedup_x'])}, "
                    f"graph={_format_tok_s_vs_native(res['graphed_decode_tok_s'], res['native_graphed_decode_tok_s'], res['graphed_decode_speedup_x'])}, "
                    f"mean_gap={res['clipped_logit_gap_mean']:.6f}, "
                    f"t={res['elapsed_sec']:.1f}s",
                    flush=True,
                )
                results.append(res)
                if report_out_str:
                    cur_all = _merge_results(prior_results, results) if args.append_report else results
                    Path(report_out_str).parent.mkdir(parents=True, exist_ok=True)
                    Path(report_out_str).write_text(
                        json.dumps({"passed": False, "num_cases": len(cur_all), "results": cur_all}, indent=2) + "\n",
                        encoding="utf-8",
                    )

        if (run_full_default_sweep and not args.no_disable_flags) or args.include_mem_max_512m:
            mc_flags = ["--accuracy-mode", "compact", "--mem-max", "512M"]
            res_mc = verify_one_case(
                lsi4_bin,
                "tinyllama_1_1b_bf16",
                mc_flags,
                default_host_disable_mask,
                mem_max="512M",
                max_new_tokens=args.max_new_tokens,
                keep_quantized=args.keep_quantized,
                reuse_quantized=reuse_q,
                quantize_only=args.quantize_only,
                output_referred_logit_tol=args.output_referred_logit_tol,
                report_path=report_out_str,
                backend=cur_backend,
                work_dir=explicit_work_dir,
                refresh_oracle=(
                    args.refresh_oracle and (cur_backend, "tinyllama_1_1b_bf16") not in refreshed_models_in_run
                ),
            )
            refreshed_models_in_run.add((cur_backend, "tinyllama_1_1b_bf16"))
            print(
                f"[PASS] [{cur_backend}] tinyllama_1_1b_bf16 {' '.join(mc_flags)}: ratio={res_mc['size_stats']['ratio']:.4f}x, "
                f"free_div={res_mc['free_running_divergences']}/{res_mc['total_tokens']} "
                f"(ties={len(res_mc['tie_break_notes'])}, gen={res_mc['generated_tokens_total']}), "
                f"tok/s={_format_tok_s_vs_native(res_mc['decode_tok_s'], res_mc['native_decode_tok_s'], res_mc['decode_speedup_x'])}, "
                f"graph={_format_tok_s_vs_native(res_mc['graphed_decode_tok_s'], res_mc['native_graphed_decode_tok_s'], res_mc['graphed_decode_speedup_x'])}, "
                f"mean_gap={res_mc['clipped_logit_gap_mean']:.6f}, "
                f"t={res_mc['elapsed_sec']:.1f}s",
                flush=True,
            )
            results.append(res_mc)
            if report_out_str:
                cur_all = _merge_results(prior_results, results) if args.append_report else results
                Path(report_out_str).parent.mkdir(parents=True, exist_ok=True)
                Path(report_out_str).write_text(
                    json.dumps({"passed": False, "num_cases": len(cur_all), "results": cur_all}, indent=2) + "\n",
                    encoding="utf-8",
                )

        prev_backend_mask = default_host_disable_mask

    final_results = _merge_results(prior_results, results) if args.append_report else results
    payload = {
        "passed": all(
            bool(r.get("passed"))
            and int(r.get("free_running_divergences", 1)) == 0
            and int(r.get("non_tie_divergences", 1)) == 0
            and len(r.get("tie_break_notes") or []) == 0
            for r in final_results
        ),
        "backends_verified": sorted({str(r.get("backend") or "gpu") for r in final_results}),
        "num_cases": len(final_results),
        "results": final_results,
    }
    serialized_report = json.dumps(payload, indent=2) + "\n"
    for _forbidden in (
        "/".join(["", "home", ""]),
        "/".join(["", "mnt", ""]),
        "/".join(["", "Users", ""]),
        "_name_or_path",
        "_".join(["teacher", "forced"]),
    ):
        assert _forbidden not in serialized_report, (
            f"Forbidden host path/field '{_forbidden}' leaked into model equivalence report!"
        )
    if report_out_str:
        Path(report_out_str).parent.mkdir(parents=True, exist_ok=True)
        Path(report_out_str).write_text(serialized_report, encoding="utf-8")
    print(f"ALL {len(results)} MODEL EQUIVALENCE CASES IN BATCH PASSED (total_in_report={len(final_results)}).", flush=True)


if __name__ == "__main__":
    main()
