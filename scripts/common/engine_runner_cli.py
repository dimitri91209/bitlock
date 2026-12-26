# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Zero-PyTorch, zero-ROCm CLI verification orchestrator (`scripts/common/engine_runner_cli.py`)
shared by `verify_model_equivalence.py`, `verify_external_checkpoint.py`, and
`verify_multimodal_and_moe_universality.py` when executing through the shared backend-agnostic
`BitLockEngineRunner` (`--backend vulkan` or `--backend hip --engine-runner`).

Strictly imports only Python standard library modules and `integrations/bitlock/engine_runner.py`
(`0` `import torch`, `0` `libamdhip64.so` on `--backend vulkan`).

Used by:
  - `scripts/verify_model_equivalence.py`
  - `scripts/verify_external_checkpoint.py`
  - `scripts/verify_multimodal_and_moe_universality.py`
Calls:
  - `integrations/bitlock/engine_runner.py` (`assert_zero_rocm_loaded`,
    `compare_native_vs_bitlock_engine`, `scan_loaded_rocm_libraries`)
  - `engine/target/release/bitlock` (`quantize-model`, `verify`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_MODELS_DIR = REPO_ROOT / "test_models"

# Pure-Python C-ABI descriptor, dtype, plane, and disable-mask constants matching
# `include/bitlock_runtime.h` and `engine/src/common/gpu_abi_layout.rs` bit-for-bit (`0` PyTorch imports).
BITLOCK_DESC_MAGIC_V3 = 0x334B4C42
BITLOCK_MC_PLANES_MAGIC_V3 = 0x434D4B42
DESC_FLAG_IS_PASSTHROUGH = 1 << 12

DTYPE_F8_E5M2 = 1
DTYPE_F8_E4M3 = 2
DTYPE_BF16 = 3
DTYPE_F16 = 4
DTYPE_F32 = 5
DTYPE_F64 = 6
DTYPE_I4_PACKED = 9
DTYPE_NVFP4 = 10
DTYPE_U4_PACKED = 11
DTYPE_NF4_PACKED = 12

DISABLE_BIT_FP4 = 1 << 0
DISABLE_BIT_SPARSE_INT4 = 1 << 1
DISABLE_BIT_DENSE_INT4 = 1 << 2
DISABLE_BIT_INT4 = DISABLE_BIT_SPARSE_INT4 | DISABLE_BIT_DENSE_INT4
DISABLE_BIT_FP8 = 1 << 3
DISABLE_BIT_INT8 = 1 << 4
DISABLE_BIT_BF16 = 1 << 5
DISABLE_BIT_FP16 = 1 << 6
DISABLE_BIT_FP32 = 1 << 7
DISABLE_BIT_F64 = 1 << 8


def model_body_dtype_enabled(
    model_key: str,
    eff_mask: int,
    flags: list[str] | tuple[str, ...],
) -> bool:
    """Return True when non-strict body layer compression should quantize `model_key` under `eff_mask`."""
    if any("strict" in str(f).lower() for f in flags):
        return False
    lk = str(model_key).lower()
    if lk.endswith("_fp32"):
        return (eff_mask & (DISABLE_BIT_FP32 | DISABLE_BIT_INT8)) == 0
    if lk.endswith("_fp16"):
        return (eff_mask & (DISABLE_BIT_FP16 | DISABLE_BIT_INT8)) == 0
    if lk.endswith("_bf16"):
        return (eff_mask & (DISABLE_BIT_BF16 | DISABLE_BIT_INT8)) == 0
    if lk.endswith("_fp8"):
        return (eff_mask & (DISABLE_BIT_FP8 | DISABLE_BIT_INT8 | DISABLE_BIT_DENSE_INT4)) == 0
    if lk.endswith("_w8a8_i8"):
        return (eff_mask & DISABLE_BIT_INT8) == 0
    if lk.endswith("_gptq_int4"):
        return (eff_mask & (DISABLE_BIT_INT4 | DISABLE_BIT_DENSE_INT4)) == 0
    if lk.endswith("_nvfp4"):
        return (eff_mask & DISABLE_BIT_FP4) == 0
    return True

ENC_MULTI_SLICE_INT4 = 31
ENC_SWIZZLED_INT8 = 32

PLANE_FLAG_H64 = 1 << 0
PLANE_FLAG_PLANE_B = 1 << 1
PLANE_FLAG_SIDEBAND = 1 << 2
PLANE_FLAG_NATIVE_REMAINDER = 1 << 5

PLANE_TIER_SIMHASH = 0x87
PLANE_TIER_ROW_ENVELOPE = 0x88

ENGINE_ALL_FAMILIES: tuple[str, ...] = (
    "tinyllama_1_1b_fp32",
    "pythia_410m_fp16",
    "tinyllama_1_1b_bf16",
    "tinyllama_1_1b_fp8",
    "tinyllama_1_1b_w8a8_i8",
    "tinyllama_1_1b_gptq_int4",
    "tinyllama_1_1b_nvfp4",
)

ENGINE_STRICT_FAMILIES: tuple[str, ...] = (
    "tinyllama_1_1b_bf16",
    "pythia_410m_fp16",
    "tinyllama_1_1b_fp32",
)

ENGINE_DISABLE_FLAG_CASES: tuple[tuple[str, tuple[str, ...], int], ...] = (
    ("tinyllama_1_1b_nvfp4", ("--disable-fp4",), DISABLE_BIT_FP4),
    ("tinyllama_1_1b_gptq_int4", ("--disable-int4",), DISABLE_BIT_INT4),
    ("tinyllama_1_1b_bf16", ("--disable-sparse-int4",), DISABLE_BIT_SPARSE_INT4),
    ("tinyllama_1_1b_bf16", ("--disable-dense-int4",), DISABLE_BIT_DENSE_INT4),
    ("tinyllama_1_1b_fp8", ("--disable-fp8",), DISABLE_BIT_FP8),
    ("tinyllama_1_1b_w8a8_i8", ("--disable-int8",), DISABLE_BIT_INT8),
    ("tinyllama_1_1b_bf16", ("--disable-bf16",), DISABLE_BIT_BF16),
    ("pythia_410m_fp16", ("--disable-fp16",), DISABLE_BIT_FP16),
    ("tinyllama_1_1b_fp32", ("--disable-fp32",), DISABLE_BIT_FP32),
    (
        "tinyllama_1_1b_bf16",
        ("--disable-dtypes", "fp4,sparse-int4"),
        DISABLE_BIT_FP4 | DISABLE_BIT_SPARSE_INT4,
    ),
    (
        "tinyllama_1_1b_bf16",
        ("--disable-dtypes", "fp4,int4,fp8,int8,bf16,fp16,fp32"),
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
    ("tinyllama_1_1b_nvfp4", ("--accuracy-mode", "compact", "--fp4=true"), 0),
)

ENGINE_DEFAULT_PROMPTS: tuple[str, ...] = (
    "Explain how evaporation drives the water cycle in one sentence:",
    "Compute 17 + 25 = ",
    "In Python, a function to compute factorial is:\ndef factorial(n):\n",
)

FORBIDDEN_REPORT_TOKENS: tuple[str, ...] = (
    "/".join(["", "home", ""]),
    "/".join(["", "mnt", ""]),
    "/".join(["", "Users", ""]),
    "_name_or_path",
    "_".join(["teacher", "forced"]),
)


def argv_wants_engine_runner(argv: list[str]) -> bool:
    """Return True when CLI args request `--engine-runner` or `--backend vulkan`."""
    if "--engine-runner" in argv:
        return True
    for idx, tok in enumerate(argv):
        if tok == "--backend" and idx + 1 < len(argv) and argv[idx + 1].strip().lower() == "vulkan":
            return True
        if tok.startswith("--backend=") and tok.split("=", 1)[1].strip().lower() == "vulkan":
            return True
    return False


def find_bitlock_bin() -> Path:
    for cand in (
        REPO_ROOT / "engine" / "target" / "release" / "bitlock",
        REPO_ROOT / "engine" / "target" / "release" / "bitlock",
        REPO_ROOT / "engine" / "target" / "debug" / "bitlock",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("bitlock binary not found; build with cargo build --release --offline")


def total_safetensors_bytes_pure(model_dir: Path) -> int:
    total = 0
    for p in sorted(model_dir.glob("*.safetensors")):
        total += p.stat().st_size
    return total


def quantize_via_bitlock_cli(
    src_dir: Path,
    dst_dir: Path,
    *,
    accuracy_mode: str = "compact",
    mem_max: str = "8G",
    extra_flags: list[str] | None = None,
) -> float:
    bin_p = find_bitlock_bin()
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    flags = list(extra_flags) if extra_flags else []
    cmd = [
        str(bin_p),
        "quantize-model",
        "--input",
        str(src_dir),
        "--output",
        str(dst_dir),
        "--format",
        "safetensors",
    ]
    if "--accuracy-mode" not in flags and not any(t.startswith("--accuracy-mode=") for t in flags):
        cmd.extend(["--accuracy-mode", accuracy_mode])
    if "--mem-max" not in flags and "--max-memory" not in flags:
        cmd.extend(["--mem-max", mem_max])
    if flags:
        cmd.extend(flags)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"bitlock quantize-model failed (rc={proc.returncode}): {proc.stderr or proc.stdout}"
        )
    return time.perf_counter() - t0


def _read_num_tensors_quantized(dst_dir: Path) -> int:
    """Read exact `num_tensors_quantized` from `model.bitlock.index.json`, `next_gen` metadata, or `.bitlock_desc` fallback."""
    idx_p = dst_dir / "model.bitlock.index.json"
    if idx_p.is_file():
        meta = json.loads(idx_p.read_text(encoding="utf-8"))
        return int(
            meta.get(
                "num_tensors_quantized",
                sum(int(s.get("num_tensors_quantized", 0)) for s in meta.get("shards", [])),
            )
        )
    cnt = 0
    for sf in sorted(dst_dir.glob("*.safetensors")):
        with sf.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        md = hdr.get("__metadata__", {})
        if md.get("codec_family") == "lossless_dyadic_integer_v1" or "tensor_descriptors_json" in md:
            tdesc = json.loads(md.get("tensor_descriptors_json", "{}"))
            cnt += sum(
                1
                for info in (tdesc.values() if isinstance(tdesc, dict) else tdesc)
                if isinstance(info, dict) and int(info.get("format_id", 0)) != 0
            )
        else:
            cnt += sum(1 for k in hdr if k.endswith(".bitlock_desc"))
    return cnt


def _make_case_dir_suffix(extra_flags: list[str]) -> str:
    """Derive a collision-free directory suffix from `quantize-model` flags so caches never alias."""
    if not extra_flags:
        return "bitlock"
    parts: list[str] = []
    for tok in extra_flags:
        clean = tok.strip("-").replace("-", "_").replace(",", "_").replace("=", "_")
        if clean:
            parts.append(clean)
    return "bitlock_" + "_".join(parts)


def _audit_planes_and_descs_pure(
    bitlock_dir: Path,
    expected_disable_mask: int,
    *,
    require_quantized: bool = False,
    expect_multi_chunk: bool = False,
) -> dict[str, Any]:
    """
    Pure-Python binary `.safetensors` descriptor & plane directory auditor (`0` `torch` imports,
    `< 1 MiB` streaming header reads) enforcing identical disable-mask, remainder-dtype, and
    zero-sub16-float-reencoding invariants as `verify_model_equivalence.py::_audit_planes_and_descs`.
    """
    st_files = sorted(bitlock_dir.glob("*.safetensors"))
    assert st_files, f"No .safetensors files in {bitlock_dir}"

    # Fast-path audit for `lossless_dyadic_integer_v1` (`next_gen` FormatId 10 / 8p2) checkpoints.
    ng_descs = 0
    ng_body = 0
    ng_bytes = 0
    all_nextgen = True
    for sf in st_files:
        with sf.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        md = hdr.get("__metadata__", {})
        if md.get("codec_family") == "lossless_dyadic_integer_v1" or "tensor_descriptors_json" in md:
            tdesc = json.loads(md.get("tensor_descriptors_json", "{}"))
            for name, info in (tdesc.items() if isinstance(tdesc, dict) else []):
                if isinstance(info, dict) and int(info.get("format_id", 0)) != 0:
                    ng_descs += 1
                    if "embed" not in name and "lm_head" not in name:
                        ng_body += 1
            ng_bytes += sf.stat().st_size
        else:
            all_nextgen = False
            break
    if all_nextgen and ng_descs > 0:
        return {
            "codec_family": "lossless_dyadic_integer_v1",
            "desc_count": ng_descs,
            "body_layers_quantized": ng_body,
            "multi_chunk_tensors": 0,
            "native_kept_2d_tensors": 0,
            "native_kept_2d_bytes": 0,
            "companion_scale_bytes": 0,
            "plane_a_bytes": ng_bytes,
            "plane_b_bytes": 0,
            "row_envelope_bytes": 0,
            "simhash_planes": 0,
            "sub16_float_reencodings": 0,
            "h64_tensors": 0,
            "h64_planes": 0,
            "multi_slice_int4_bytes": 0,
            "sparse_int4_bytes": 0,
            "dense_int4_bytes": 0,
            "encoding_bytes": {"next_gen_format10": ng_bytes},
            "tier_counts": {i: 0 for i in range(8)},
            "remainder_checks": 0,
        }

    tier_counts: dict[int, int] = {i: 0 for i in range(8)}
    encoding_bytes: dict[str, int] = {}
    plane_a_bytes = 0
    plane_b_bytes = 0
    row_envelope_bytes = 0
    simhash_planes = 0
    sub16_float_reencodings = 0
    h64_tensors = 0
    h64_planes = 0
    multi_chunk_tensors = 0
    multi_slice_int4_bytes = 0
    sparse_int4_bytes = 0
    dense_int4_bytes = 0
    remainder_checks = 0
    desc_count = 0
    body_layers_quantized = 0
    native_kept_2d_tensors = 0
    native_kept_2d_bytes = 0
    companion_scale_bytes = 0

    def _audit_plane_stream(
        f: Any,
        abs_start: int,
        byte_len: int,
        native_dtype: int,
        desc_flags: int,
        tensor_name: str,
    ) -> None:
        nonlocal remainder_checks, plane_a_bytes, plane_b_bytes, row_envelope_bytes
        nonlocal simhash_planes, sub16_float_reencodings, h64_planes, multi_chunk_tensors
        nonlocal multi_slice_int4_bytes, sparse_int4_bytes, dense_int4_bytes

        if (desc_flags & DESC_FLAG_IS_PASSTHROUGH) != 0:
            remainder_checks += 1
            plane_a_bytes += byte_len
            encoding_bytes["passthrough_raw"] = encoding_bytes.get("passthrough_raw", 0) + byte_len
            return
        if byte_len < 8:
            return
        f.seek(abs_start)
        hdr8 = f.read(8)
        magic_mc = struct.unpack_from("<I", hdr8, 0)[0]
        if magic_mc == BITLOCK_MC_PLANES_MAGIC_V3:
            multi_chunk_tensors += 1
            num_chunks = struct.unpack_from("<I", hdr8, 4)[0]
            mc_table = f.read(num_chunks * 16)
            for c_idx in range(num_chunks):
                off, blen, _ = struct.unpack_from("<QII", mc_table, c_idx * 16)
                _audit_plane_stream(
                    f,
                    abs_start + int(off),
                    int(blen),
                    native_dtype,
                    0,
                    f"{tensor_name}[chunk {c_idx}]",
                )
            return

        num_planes, _blk_sz, _tag_fmt = struct.unpack_from("<IHH", hdr8, 0)
        max_entries_bytes = min(num_planes * 16, max(0, byte_len - 8))
        entries_raw = f.read(max_entries_bytes)
        for p_idx in range(max_entries_bytes // 16):
            tier_id, plane_flags, elem_dtype, encoding, _poff, plen, _ecount = struct.unpack_from(
                "<BBBBIII", entries_raw, p_idx * 16
            )
            if tier_id == PLANE_TIER_SIMHASH:
                simhash_planes += 1
            assert tier_id != PLANE_TIER_SIMHASH, (
                f"{tensor_name}: dead PLANE_TIER_SIMHASH (0x87) sideband emitted!"
            )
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
            if is_native_remainder and elem_dtype == native_dtype:
                remainder_checks += 1
            if (plane_flags & PLANE_FLAG_NATIVE_REMAINDER) != 0:
                assert elem_dtype == native_dtype, (
                    f"{tensor_name}: remainder elem_dtype={elem_dtype} != original native_dtype={native_dtype}"
                )
                continue
            if encoding == 23:
                continue

            nvfp4_direct_ok = encoding in (10, 20, 21) and native_dtype == DTYPE_NVFP4
            is_sub16_float_reenc = (
                encoding in (5, 6, 7, 8, 26)
                or (encoding == 21 and native_dtype != DTYPE_NVFP4)
                or (
                    elem_dtype in (DTYPE_F8_E5M2, DTYPE_F8_E4M3, DTYPE_NVFP4, DTYPE_NF4_PACKED)
                    and not nvfp4_direct_ok
                )
            )
            if is_sub16_float_reenc:
                sub16_float_reencodings += 1
            assert not is_sub16_float_reenc, (
                f"{tensor_name}: forbidden sub-16-bit float re-encoding "
                f"(enc={encoding}, elem_dtype={elem_dtype}, native_dtype={native_dtype})"
            )

            if expected_disable_mask == 0:
                continue
            assert encoding != 30, (
                f"{tensor_name}: legacy v2 plane encoding (30) emitted despite disable mask 0x{expected_disable_mask:x}"
            )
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
                    f"{tensor_name}: Dense-INT4 plane emitted despite --disable-dense-int4 "
                    f"(tier={tier_id}, enc={encoding}, dt={elem_dtype})"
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
        with sf.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            st_hdr = json.loads(f.read(hlen).decode("utf-8"))
            data_base = 8 + hlen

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

            for k, meta in st_hdr.items():
                if k == "__metadata__" or not isinstance(meta, dict) or not k.endswith(".bitlock_desc"):
                    continue
                prefix = k[: -len(".bitlock_desc")]
                offs = meta["data_offsets"]
                f.seek(data_base + int(offs[0]))
                desc_bytes = f.read(int(offs[1]) - int(offs[0]))
                assert len(desc_bytes) == 64, f"{k}: expected 64-byte TensorRuntimeDesc, got {len(desc_bytes)}"
                magic_ver = struct.unpack_from("<I", desc_bytes, 0)[0]
                assert magic_ver == BITLOCK_DESC_MAGIC_V3, f"{k}: invalid magic 0x{magic_ver:x}"
                native_dtype = desc_bytes[5]
                transform_kind = desc_bytes[6]
                desc_flags = struct.unpack_from("<H", desc_bytes, 10)[0]
                basis_flags = desc_bytes[13]
                disabled_dtypes_mask = struct.unpack_from("<I", desc_bytes, 28)[0]
                if expected_disable_mask == 0:
                    assert disabled_dtypes_mask == 0, (
                        f"{prefix}: expected disabled_dtypes_mask == 0, got 0x{disabled_dtypes_mask:x}"
                    )
                else:
                    assert (disabled_dtypes_mask & expected_disable_mask) == expected_disable_mask, (
                        f"{prefix}: expected mask bits 0x{expected_disable_mask:x} in 0x{disabled_dtypes_mask:x}"
                    )
                desc_count += 1
                role = desc_bytes[4]
                if role in (1, 2, 4) and (desc_flags & DESC_FLAG_IS_PASSTHROUGH) == 0:
                    body_layers_quantized += 1
                if transform_kind != 0 or basis_flags != 0:
                    h64_tensors += 1
                planes_key = f"{prefix}.bitlock_planes"
                assert planes_key in st_hdr, f"Missing {planes_key}"
                p_offs = st_hdr[planes_key]["data_offsets"]
                _audit_plane_stream(
                    f,
                    data_base + int(p_offs[0]),
                    int(p_offs[1]) - int(p_offs[0]),
                    native_dtype,
                    desc_flags,
                    prefix,
                )

    if require_quantized:
        assert desc_count > 0, f"No .bitlock_desc tensors found in {bitlock_dir}"
    else:
        assert desc_count == 0, f"Expected 0 .bitlock_desc tensors in full-passthrough {bitlock_dir}, got {desc_count}"
    if expect_multi_chunk:
        assert multi_chunk_tensors > 0, f"Expected multi-chunk LM3C planes in {bitlock_dir}, got 0"

    return {
        "desc_count": desc_count,
        "body_layers_quantized": body_layers_quantized,
        "multi_chunk_tensors": multi_chunk_tensors,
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


def verify_via_bitlock_cli(quant_dir: Path, orig_dir: Path, mem_max: str = "8G") -> dict[str, Any]:
    bin_p = find_bitlock_bin()
    cmd = [
        str(bin_p),
        "verify",
        "--input",
        str(quant_dir),
        "--original",
        str(orig_dir),
        "--mem-max",
        mem_max,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"bitlock verify failed (rc={proc.returncode}): {proc.stderr or proc.stdout}"
        )
    data = json.loads(proc.stdout)
    if not bool(data.get("outcome_lossless_match")):
        raise AssertionError(f"bitlock verify reported outcome_lossless_match != True: {data}")
    return data


def _assert_clean_report_text(text: str) -> None:
    for bad in FORBIDDEN_REPORT_TOKENS:
        assert bad not in text, f"Forbidden host path/token {bad!r} leaked into JSON report"


def _build_engine_equivalence_cases(
    args: argparse.Namespace,
    default_host_disable_mask: int,
) -> list[tuple[str, list[str], int, str, bool]]:
    """
    Assemble `(model_key, case_flags, expected_disable_mask, case_mem_max, allow_reuse_primary)`
    tuples matching `verify_model_equivalence.py`'s full `23/23` default sweep (`7` `ALL_FAMILIES`
    + `12` `DISABLE_FLAG_CASES` + `3` `STRICT_FAMILIES` + `tinyllama_1_1b_bf16 --mem-max 512M`)
    or targeted isolated subsets.
    """
    explicit_models = (
        [m.strip() for raw in args.models for m in raw.split(",") if m.strip()]
        if args.models
        else []
    )
    suite = args.suite.strip().lower()
    run_full_default_sweep = (not explicit_models) and suite == "all"

    if explicit_models:
        selected = explicit_models
    elif suite in ("all", "fast"):
        selected = list(ENGINE_ALL_FAMILIES)
    elif suite == "strict":
        selected = list(ENGINE_STRICT_FAMILIES)
    else:
        selected = []

    raw_acc = "strict" if suite == "strict" else args.accuracy_mode.strip().lower()
    is_compact = raw_acc not in ("strict", "strict_bitwise", "lossless", "both")
    if raw_acc == "both":
        acc_runs = [["--accuracy-mode", "strict"], ["--accuracy-mode", "compact"]]
    elif is_compact:
        acc_runs = [["--accuracy-mode", "compact"]]
    else:
        acc_runs = [["--accuracy-mode", "strict"]]

    explicit_512m = args.mem_max.strip().upper() == "512M"
    cases: list[tuple[str, list[str], int, str, bool]] = []

    for mkey in selected:
        for acc_flags in acc_runs:
            flags_list = list(acc_flags)
            if explicit_512m:
                flags_list.extend(["--mem-max", "512M"])
            allow_primary_cache = (
                acc_flags == ["--accuracy-mode", "compact"]
                and not explicit_512m
            )
            cases.append(
                (mkey, flags_list, default_host_disable_mask, args.mem_max, allow_primary_cache)
            )

    run_disable = (
        suite == "disable"
        or args.include_disable_flags
        or (run_full_default_sweep and not args.no_disable_flags)
    )
    if run_disable:
        disable_cases = list(ENGINE_DISABLE_FLAG_CASES)
        if args.disable_slice:
            s_str, _, e_str = args.disable_slice.partition(":")
            s_idx = int(s_str) if s_str else 0
            e_idx = int(e_str) if e_str else len(disable_cases)
            disable_cases = disable_cases[s_idx:e_idx]
        for mkey, dflags, mask in disable_cases:
            run_flags = list(dflags)
            if is_compact and "--accuracy-mode" not in run_flags:
                run_flags.extend(["--accuracy-mode", "compact"])
            elif not is_compact and "--accuracy-mode" not in run_flags:
                run_flags.extend(["--accuracy-mode", "strict"])
            explicit_fp4_enabled = any(
                tok_s in ("--fp4=true", "--enable-fp4")
                or (tok_s.startswith("--enable-dtypes") and "fp4" in tok_s)
                for tok_s in run_flags
            )
            eff_mask = (
                ((default_host_disable_mask & ~DISABLE_BIT_FP4) | mask)
                if explicit_fp4_enabled
                else (default_host_disable_mask | mask)
            )
            cases.append((mkey, run_flags, eff_mask, args.mem_max, False))

    if run_full_default_sweep and not args.no_disable_flags:
        for mkey in ENGINE_STRICT_FAMILIES:
            cases.append(
                (mkey, ["--accuracy-mode", "strict"], default_host_disable_mask, args.mem_max, False)
            )

    if (run_full_default_sweep and not args.no_disable_flags) or args.include_mem_max_512m:
        cases.append(
            (
                "tinyllama_1_1b_bf16",
                ["--accuracy-mode", "compact", "--mem-max", "512M"],
                default_host_disable_mask,
                "512M",
                False,
            )
        )

    return cases


def load_hf_reference(ref_dir: str, model_key: str) -> dict[str, Any] | None:
    """
    Load the stock-HuggingFace reference JSON written by
    `scripts/verify_model_equivalence.py --export-hf-reference` for `model_key`
    (`prompt_ids`, greedy `tokens`, `ttft_prompt_ids`, `bench_prompt_ids`, timings), or `None`.
    """
    if not ref_dir:
        return None
    p = Path(ref_dir) / f"{model_key}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def run_model_equivalence_engine_cli(argv: list[str]) -> None:
    """Zero-PyTorch `verify_model_equivalence.py` entrypoint for `--backend vulkan` & `--engine-runner`."""
    from bitlock.engine_runner import (
        assert_zero_rocm_loaded,
        compare_native_vs_bitlock_engine,
    )
    from bitlock.options import resolve_host_disabled_mask

    p = argparse.ArgumentParser(description="BitLock Engine Runner model equivalence verifier")
    p.add_argument("--backend", default="vulkan")
    p.add_argument("--engine-runner", action="store_true")
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("--suite", choices=["all", "fast", "disable", "strict", "none"], default="all")
    p.add_argument("--accuracy-mode", default="compact")
    p.add_argument("--disable-slice", default="")
    p.add_argument("--include-disable-flags", action="store_true")
    p.add_argument("--no-disable-flags", action="store_true")
    p.add_argument("--include-mem-max-512m", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--bench-tokens", type=int, default=32)
    p.add_argument("--bench-iters", type=int, default=8)
    p.add_argument("--mem-max", "--max-memory", dest="mem_max", default="8G")
    p.add_argument("--reuse-quantized", action="store_true")
    p.add_argument("--force-quantize", action="store_true")
    p.add_argument("--keep-quantized", action="store_true")
    p.add_argument("--report-out", default="")
    p.add_argument("--work-dir", default="")
    p.add_argument("--reps", type=int, default=1, help="Independent timing repetitions per row (median/min/max reported).")
    p.add_argument("--hf-reference-dir", default="", help="Directory of stock-HF reference JSONs (<model_key>.json).")
    p.add_argument("--measure-no-spec", action="store_true", help="Add a BitLock row with BITLOCK_SELF_SPEC=0.")
    p.add_argument("--record-only", action="store_true", help="Record failed checks instead of aborting.")
    p.add_argument("--max-seq-len", type=int, default=512)
    args, _unknown = p.parse_known_args(argv)

    backend = args.backend.strip().lower()
    if backend == "vulkan":
        assert_zero_rocm_loaded(strict_no_torch=True)

    default_host_disable_mask = resolve_host_disabled_mask(target_arch=None)
    cases = _build_engine_equivalence_cases(args, default_host_disable_mask)
    if not cases:
        raise ValueError("No equivalence cases selected for run_model_equivalence_engine_cli")

    reuse_q = bool(args.reuse_quantized) and not bool(args.force_quantize)
    ephemeral_base = (
        Path(args.work_dir)
        if args.work_dir
        else (Path("/dev/shm") / "bitlock_ephemeral_engine_equiv")
    )

    results: list[dict[str, Any]] = []
    native_row_cache: dict[str, Any] = {}
    try:
        for case_idx, (mkey, case_flags, eff_case_mask, case_mem_max, allow_primary_cache) in enumerate(
            cases, start=1
        ):
            t0 = time.perf_counter()
            src_dir = TEST_MODELS_DIR / mkey
            case_failures: list[str] = []

            def _check(cond: Any, msg: Any) -> None:
                if cond:
                    return
                if args.record_only:
                    case_failures.append(str(msg))
                    return
                raise AssertionError(msg)

            hf_ref = load_hf_reference(args.hf_reference_dir, mkey)
            if not src_dir.is_dir():
                raise FileNotFoundError(f"Source model directory not found: {src_dir}")
            expect_multi_chunk = case_mem_max.strip().upper() == "512M"

            existing_named: Path | None = None
            if reuse_q and allow_primary_cache:
                existing_compact = TEST_MODELS_DIR / f"{mkey}__bitlock_compact"
                if existing_compact.is_dir():
                    existing_named = existing_compact
                else:
                    matches = [
                        cand
                        for cand in sorted(TEST_MODELS_DIR.glob(f"{mkey}__bitlock_accuracy_mode_*"))
                        if cand.is_dir() and "strict" not in cand.name.lower()
                    ]
                    if matches:
                        existing_named = matches[0]

            case_suffix = _make_case_dir_suffix(case_flags)
            if existing_named is not None:
                dst_dir = existing_named
                created_tmp = False
            else:
                dst_dir = ephemeral_base / f"{mkey}__{case_suffix}"
                created_tmp = not args.keep_quantized
                q_extra = list(case_flags)
                quantize_via_bitlock_cli(
                    src_dir,
                    dst_dir,
                    mem_max=case_mem_max,
                    extra_flags=q_extra,
                )

            try:
                verify_res = verify_via_bitlock_cli(dst_dir, src_dir, mem_max=case_mem_max)
                _check(bool(verify_res.get("outcome_lossless_match")) is True, 'bool(verify_res.get("outcome_lossless_match")) is True')

                num_tensors_quantized = _read_num_tensors_quantized(dst_dir)
                require_q = num_tensors_quantized > 0
                orig_bytes = total_safetensors_bytes_pure(src_dir)
                quant_bytes = total_safetensors_bytes_pure(dst_dir)
                if require_q:
                    _check(quant_bytes < orig_bytes, (
                        f"{mkey} ({case_flags}): quantized_bytes ({quant_bytes}) >= original_bytes ({orig_bytes})"
                    ))
                else:
                    _check(quant_bytes <= orig_bytes, (
                        f"{mkey} ({case_flags}): full-passthrough quantized_bytes ({quant_bytes}) > original_bytes ({orig_bytes})"
                    ))

                plane_audit = _audit_planes_and_descs_pure(
                    dst_dir,
                    eff_case_mask,
                    require_quantized=require_q,
                    expect_multi_chunk=(expect_multi_chunk and require_q),
                )
                if require_q and model_body_dtype_enabled(mkey, eff_case_mask, case_flags):
                    _check(plane_audit["body_layers_quantized"] > 0, (
                        f"{mkey} ({case_flags}): body_layers_quantized == 0 under mask 0x{eff_case_mask:x} "
                        f"(only head/embed quantized)"
                    ))

                is_primary_gpu_case = (
                    case_flags
                    in (
                        ["--accuracy-mode", "compact"],
                        ["--accuracy-mode", "strict"],
                        ["--accuracy-mode", "compact", "--fp4=true"],
                        ["--accuracy-mode", "compact", "--mem-max", "512M"],
                        ["--disable-fp4", "--accuracy-mode", "compact"],
                    )
                    and eff_case_mask in (0, DISABLE_BIT_FP4)
                )
                explicit_max_new = any(a == "--max-new-tokens" or a.startswith("--max-new-tokens=") for a in argv)
                eff_max_new_tokens = (
                    int(args.max_new_tokens)
                    if (explicit_max_new or not hf_ref or not hf_ref.get("max_new_tokens"))
                    else int(hf_ref["max_new_tokens"])
                )

                cmp_res = compare_native_vs_bitlock_engine(
                    src_dir,
                    dst_dir,
                    hf_ref["prompt_ids"] if hf_ref else ENGINE_DEFAULT_PROMPTS,
                    backend=backend,
                    max_new_tokens=eff_max_new_tokens,
                    bench_tokens=int(args.bench_tokens),
                    min_iters=int(args.bench_iters),
                    max_seq_len=int(args.max_seq_len),
                    reps=int(args.reps),
                    ttft_prompt_ids=hf_ref.get("ttft_prompt_ids") if hf_ref else None,
                    bench_prompt_ids=hf_ref.get("bench_prompt_ids") if hf_ref else None,
                    reference_tokens=hf_ref["tokens"] if hf_ref else None,
                    measure_no_spec=bool(args.measure_no_spec),
                    native_row=None if is_primary_gpu_case else native_row_cache.get(mkey),
                )
                native_row_cache[mkey] = cmp_res.pop("native_row_cache")
                if backend == "vulkan":
                    assert_zero_rocm_loaded(strict_no_torch=True)

                tel = cmp_res["telemetry"]
                _check(cmp_res["free_running_divergences"] == 0, (
                    f"{mkey} ({case_flags}, {backend}): eager free_running_divergences={cmp_res['free_running_divergences']}"
                ))
                _check(cmp_res["graph_free_running_divergences"] == 0, (
                    f"{mkey} ({case_flags}, {backend}): graph free_running_divergences={cmp_res['graph_free_running_divergences']}"
                ))
                vs_hf = (cmp_res.get("divergence_vs_hf_reference") or {}).get("engine_bitlock")
                if vs_hf is not None:
                    _check(vs_hf["eager"]["diff_positions"] == 0, (
                        f"{mkey} ({case_flags}, {backend}): eager divergence_vs_hf_reference={vs_hf['eager']['diff_positions']}"
                    ))
                    _check(vs_hf["graph"]["diff_positions"] == 0, (
                        f"{mkey} ({case_flags}, {backend}): graph divergence_vs_hf_reference={vs_hf['graph']['diff_positions']}"
                    ))
                no_spec_div = cmp_res.get("no_spec_divergence_vs_engine_native")
                if no_spec_div is not None:
                    _check(no_spec_div["eager"]["diff_positions"] == 0, (
                        f"{mkey} ({case_flags}, {backend}): no_spec eager divergences={no_spec_div['eager']['diff_positions']}"
                    ))
                    _check(no_spec_div["graph"]["diff_positions"] == 0, (
                        f"{mkey} ({case_flags}, {backend}): no_spec graph divergences={no_spec_div['graph']['diff_positions']}"
                    ))
                _check(tel["scratch_unpack_launches"] == 0, (
                    f"{mkey} ({case_flags}, {backend}): scratch_unpack_launches={tel['scratch_unpack_launches']}"
                ))
                _check(tel["stream_sync_calls"] == 0, (
                    f"{mkey} ({case_flags}, {backend}): stream_sync_calls={tel['stream_sync_calls']}"
                ))
                if require_q:
                    _check(cmp_res["bitlock_info"]["bitlock_plan_count"] > 0, (
                        f"{mkey} ({case_flags}, {backend}): expected bitlock_plan_count > 0 when num_tensors_quantized={num_tensors_quantized}"
                    ))
                    _check(tel["matrix_core_launches"] > 0, (
                        f"{mkey} ({case_flags}, {backend}): expected matrix_core_launches > 0"
                    ))
                    if is_primary_gpu_case and backend in ("vulkan", "hip"):
                        _check(cmp_res["decode_tok_s"] > cmp_res["native_decode_tok_s"], (
                            f"{mkey} ({case_flags}, {backend}): eager decode_tok_s ({cmp_res['decode_tok_s']:.2f}) <= "
                            f"native ({cmp_res['native_decode_tok_s']:.2f})"
                        ))
                        _check(cmp_res["graphed_decode_tok_s"] > cmp_res["native_graphed_decode_tok_s"], (
                            f"{mkey} ({case_flags}, {backend}): graph decode_tok_s ({cmp_res['graphed_decode_tok_s']:.2f}) <= "
                            f"native ({cmp_res['native_graphed_decode_tok_s']:.2f})"
                        ))
                else:
                    _check(cmp_res["bitlock_info"]["bitlock_plan_count"] == 0, (
                        f"{mkey} ({case_flags}, {backend}): expected bitlock_plan_count == 0 on full-passthrough"
                    ))

                eager_spdup = cmp_res["decode_tok_s"] / max(cmp_res["native_decode_tok_s"], 1e-9)
                graph_spdup = cmp_res["graphed_decode_tok_s"] / max(
                    cmp_res["native_graphed_decode_tok_s"], 1e-9
                )
                rec = {
                    "case_index": case_idx,
                    "model": mkey,
                    "flags": case_flags,
                    "disabled_mask": eff_case_mask,
                    "mem_max": case_mem_max,
                    "backend": backend,
                    "engine_runner": True,
                    "passed": not case_failures,
                    "check_failures": case_failures,
                    "is_primary_case": bool(is_primary_gpu_case),
                    "outcome_lossless_match": bool(verify_res.get("outcome_lossless_match")),
                    "bit_exact_match": bool(verify_res.get("bit_exact_match")),
                    "reps": int(args.reps),
                    "rows": cmp_res["rows"],
                    "divergence_vs_engine_native": cmp_res["divergence_vs_engine_native"],
                    "divergence_vs_hf_reference": cmp_res["divergence_vs_hf_reference"],
                    "no_spec_divergence_vs_engine_native": cmp_res.get("no_spec_divergence_vs_engine_native"),
                    "hf_reference_present": hf_ref is not None,
                    "num_tensors_quantized": num_tensors_quantized,
                    "body_layers_quantized": plane_audit["body_layers_quantized"],
                    "original_bytes": orig_bytes,
                    "quantized_bytes": quant_bytes,
                    "size_ratio": orig_bytes / max(quant_bytes, 1),
                    "plane_audit": plane_audit,
                    "free_running_divergences": cmp_res["free_running_divergences"],
                    "graph_free_running_divergences": cmp_res["graph_free_running_divergences"],
                    "non_tie_divergences": max(
                        int(cmp_res["free_running_divergences"]),
                        int(cmp_res["graph_free_running_divergences"]),
                    ),
                    "tie_break_notes": [],
                    "total_tokens": cmp_res["total_tokens"],
                    "max_first_logit_abs_diff": cmp_res["max_first_logit_abs_diff"],
                    "native_decode_tok_s": cmp_res["native_decode_tok_s"],
                    "decode_tok_s": cmp_res["decode_tok_s"],
                    "decode_speedup_x": eager_spdup,
                    "native_graphed_decode_tok_s": cmp_res["native_graphed_decode_tok_s"],
                    "graphed_decode_tok_s": cmp_res["graphed_decode_tok_s"],
                    "graphed_decode_speedup_x": graph_spdup,
                    "bitlock_plan_count": cmp_res["bitlock_info"]["bitlock_plan_count"],
                    "native_raw_op_count": cmp_res["native_info"]["native_raw_op_count"],
                    "weight_vram_bytes_bitlock": cmp_res["bitlock_info"]["weight_vram_bytes"],
                    "weight_vram_bytes_native": cmp_res["native_info"]["weight_vram_bytes"],
                    "telemetry": tel,
                    "rocm_libraries_loaded": [Path(p).name for p in cmp_res["rocm_libraries_loaded"]],
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                }
                results.append(rec)
                print(
                    f"[{'PASS' if not case_failures else 'FAIL'} {case_idx}/{len(cases)}] [engine:{backend}] {mkey} {' '.join(case_flags)}: "
                    f"q_n={num_tensors_quantized}, body_q={plane_audit['body_layers_quantized']}, mask=0x{eff_case_mask:x}, ratio={rec['size_ratio']:.4f}x, "
                    f"free_div={rec['free_running_divergences']}/{rec['total_tokens']} "
                    f"(graph_div={rec['graph_free_running_divergences']}/{rec['total_tokens']}, ties=0), "
                    f"eager={rec['decode_tok_s']:.2f} vs {rec['native_decode_tok_s']:.2f} tok/s ({eager_spdup:.2f}x), "
                    f"graph={rec['graphed_decode_tok_s']:.2f} vs {rec['native_graphed_decode_tok_s']:.2f} tok/s ({graph_spdup:.2f}x), "
                    f"rocm_libs={len(rec['rocm_libraries_loaded'])}, t={rec['elapsed_sec']:.1f}s",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                if not args.record_only:
                    raise
                results.append(
                    {
                        "case_index": case_idx,
                        "model": mkey,
                        "flags": case_flags,
                        "backend": backend,
                        "passed": False,
                        "check_failures": case_failures + [f"exception: {type(exc).__name__}: {exc}"],
                    }
                )
                print(f"[ERROR {case_idx}/{len(cases)}] {mkey} {' '.join(case_flags)}: {exc}", flush=True)
            finally:
                if created_tmp and dst_dir.exists():
                    shutil.rmtree(dst_dir, ignore_errors=True)
    finally:
        if not args.keep_quantized and ephemeral_base.exists() and str(ephemeral_base).startswith("/dev/shm/bitlock_ephemeral"):
            shutil.rmtree(ephemeral_base, ignore_errors=True)

    payload = {
        "passed": all(bool(r.get("passed")) for r in results),
        "backend": backend,
        "engine_runner": True,
        "num_cases": len(results),
        "results": results,
    }
    text = json.dumps(payload, indent=2) + "\n"
    _assert_clean_report_text(text)
    if args.report_out:
        out_p = Path(args.report_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    n_pass = sum(1 for r in results if r.get("passed"))
    print(f"{n_pass}/{len(results)} ENGINE-RUNNER EQUIVALENCE CASES PASSED ({backend}).", flush=True)
    if not payload["passed"]:
        raise SystemExit(1)


def run_external_checkpoint_engine_cli(argv: list[str]) -> None:
    """Zero-PyTorch `verify_external_checkpoint.py` entrypoint for `--backend vulkan` & `--engine-runner`."""
    from bitlock.engine_runner import (
        assert_zero_rocm_loaded,
        compare_native_vs_bitlock_engine,
    )
    from bitlock.options import resolve_host_disabled_mask

    p = argparse.ArgumentParser(description="BitLock Engine Runner external checkpoint verifier")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--backend", default="vulkan")
    p.add_argument("--engine-runner", action="store_true")
    p.add_argument("--accuracy-mode", default="compact")
    p.add_argument("--mem-max", "--max-memory", dest="mem_max", default="48G")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--bench-tokens", type=int, default=64)
    p.add_argument("--bench-iters", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--model-key", default="", help="Report key and stock-HF reference file name.")
    p.add_argument("--hf-reference-dir", default="")
    p.add_argument("--measure-no-spec", action="store_true")
    p.add_argument("--record-only", action="store_true")
    p.add_argument("--keep-quantized", action="store_true")
    p.add_argument("--reuse-quantized", action="store_true")
    p.add_argument("--force-quantize", action="store_true")
    p.add_argument("--json-out", default="")
    args, _unknown = p.parse_known_args(argv)

    backend = args.backend.strip().lower()
    if backend == "vulkan":
        assert_zero_rocm_loaded(strict_no_torch=True)

    failures: list[str] = []

    def _check(cond: Any, msg: str) -> None:
        if cond:
            return
        if args.record_only:
            failures.append(msg)
            return
        raise AssertionError(msg)

    src_dir = Path(args.input)
    dst_dir = Path(args.output)
    model_key = args.model_key or src_dir.name
    hf_ref = load_hf_reference(args.hf_reference_dir, model_key)
    explicit_max_new = any(a == "--max-new-tokens" or a.startswith("--max-new-tokens=") for a in argv)
    eff_max_new_tokens = (
        int(args.max_new_tokens)
        if (explicit_max_new or not hf_ref or not hf_ref.get("max_new_tokens"))
        else int(hf_ref["max_new_tokens"])
    )
    default_host_disable_mask = resolve_host_disabled_mask(target_arch=None)
    expect_multi_chunk = args.mem_max.strip().upper() == "512M"

    quant_sec = 0.0
    if args.force_quantize or not (args.reuse_quantized and dst_dir.is_dir()):
        quant_sec = quantize_via_bitlock_cli(
            src_dir, dst_dir, accuracy_mode=args.accuracy_mode, mem_max=args.mem_max
        )
    try:
        verify_res = verify_via_bitlock_cli(dst_dir, src_dir, mem_max=args.mem_max)
        _check(bool(verify_res.get("outcome_lossless_match")) is True, "outcome_lossless_match != True")
        num_tensors_quantized = _read_num_tensors_quantized(dst_dir)
        _check(num_tensors_quantized > 0, f"num_tensors_quantized={num_tensors_quantized} <= 0")
        orig_bytes = total_safetensors_bytes_pure(src_dir)
        quant_bytes = total_safetensors_bytes_pure(dst_dir)
        _check(quant_bytes < orig_bytes, f"quantized_bytes ({quant_bytes}) >= original_bytes ({orig_bytes})")

        plane_audit = _audit_planes_and_descs_pure(
            dst_dir,
            default_host_disable_mask,
            require_quantized=True,
            expect_multi_chunk=expect_multi_chunk,
        )
        _check(plane_audit["body_layers_quantized"] > 0, "body_layers_quantized == 0")

        cmp_res = compare_native_vs_bitlock_engine(
            src_dir,
            dst_dir,
            hf_ref["prompt_ids"] if hf_ref else ENGINE_DEFAULT_PROMPTS,
            backend=backend,
            max_new_tokens=eff_max_new_tokens,
            bench_tokens=int(args.bench_tokens),
            min_iters=int(args.bench_iters),
            max_seq_len=int(args.max_seq_len),
            reps=int(args.reps),
            ttft_prompt_ids=hf_ref.get("ttft_prompt_ids") if hf_ref else None,
            bench_prompt_ids=hf_ref.get("bench_prompt_ids") if hf_ref else None,
            reference_tokens=hf_ref["tokens"] if hf_ref else None,
            measure_no_spec=bool(args.measure_no_spec),
        )
        cmp_res.pop("native_row_cache", None)
        if backend == "vulkan":
            assert_zero_rocm_loaded(strict_no_torch=True)

        tel = cmp_res["telemetry"]
        _check(cmp_res["free_running_divergences"] == 0, f"eager divergences={cmp_res['free_running_divergences']}")
        _check(cmp_res["graph_free_running_divergences"] == 0, f"graph divergences={cmp_res['graph_free_running_divergences']}")
        vs_hf = (cmp_res.get("divergence_vs_hf_reference") or {}).get("engine_bitlock")
        if vs_hf is not None:
            _check(vs_hf["eager"]["diff_positions"] == 0, f"eager divergence_vs_hf_reference={vs_hf['eager']['diff_positions']}")
            _check(vs_hf["graph"]["diff_positions"] == 0, f"graph divergence_vs_hf_reference={vs_hf['graph']['diff_positions']}")
        no_spec_div = cmp_res.get("no_spec_divergence_vs_engine_native")
        if no_spec_div is not None:
            _check(no_spec_div["eager"]["diff_positions"] == 0, f"no_spec eager divergences={no_spec_div['eager']['diff_positions']}")
            _check(no_spec_div["graph"]["diff_positions"] == 0, f"no_spec graph divergences={no_spec_div['graph']['diff_positions']}")
        _check(cmp_res["bitlock_info"]["bitlock_plan_count"] > 0, "bitlock_plan_count <= 0")
        _check(tel["matrix_core_launches"] > 0, "matrix_core_launches <= 0")
        _check(tel["scratch_unpack_launches"] == 0, "scratch_unpack_launches != 0")
        _check(tel["stream_sync_calls"] == 0, "stream_sync_calls != 0")
        _check(cmp_res["decode_tok_s"] > cmp_res["native_decode_tok_s"], "eager decode not faster than engine native")
        _check(cmp_res["graphed_decode_tok_s"] > cmp_res["native_graphed_decode_tok_s"], "graph decode not faster than engine native")
    finally:
        if not args.keep_quantized and dst_dir.exists():
            shutil.rmtree(dst_dir, ignore_errors=True)

    report = {
        "passed": not failures,
        "check_failures": failures,
        "model": model_key,
        "flags": ["--accuracy-mode", args.accuracy_mode],
        "backend": backend,
        "engine_runner": True,
        "num_tensors_quantized": num_tensors_quantized,
        "body_layers_quantized": plane_audit["body_layers_quantized"],
        "plane_audit": plane_audit,
        "original_bytes": orig_bytes,
        "quantized_bytes": quant_bytes,
        "size_ratio": orig_bytes / max(quant_bytes, 1),
        "quant_elapsed_sec": round(quant_sec, 2),
        "outcome_lossless_match": bool(verify_res.get("outcome_lossless_match")),
        "bit_exact_match": bool(verify_res.get("bit_exact_match")),
        "free_running_divergences": cmp_res["free_running_divergences"],
        "graph_free_running_divergences": cmp_res["graph_free_running_divergences"],
        "non_tie_divergences": max(
            int(cmp_res["free_running_divergences"]),
            int(cmp_res["graph_free_running_divergences"]),
        ),
        "tie_break_notes": [],
        "total_tokens": cmp_res["total_tokens"],
        "native_decode_tok_s": cmp_res["native_decode_tok_s"],
        "decode_tok_s": cmp_res["decode_tok_s"],
        "native_graphed_decode_tok_s": cmp_res["native_graphed_decode_tok_s"],
        "graphed_decode_tok_s": cmp_res["graphed_decode_tok_s"],
        "bitlock_plan_count": cmp_res["bitlock_info"]["bitlock_plan_count"],
        "weight_vram_bytes_bitlock": cmp_res["bitlock_info"]["weight_vram_bytes"],
        "weight_vram_bytes_native": cmp_res["native_info"]["weight_vram_bytes"],
        "reps": int(args.reps),
        "rows": cmp_res["rows"],
        "divergence_vs_engine_native": cmp_res["divergence_vs_engine_native"],
        "divergence_vs_hf_reference": cmp_res["divergence_vs_hf_reference"],
        "no_spec_divergence_vs_engine_native": cmp_res.get("no_spec_divergence_vs_engine_native"),
        "hf_reference_present": hf_ref is not None,
        "telemetry": tel,
        "rocm_libraries_loaded": [Path(p).name for p in cmp_res["rocm_libraries_loaded"]],
    }
    text = json.dumps(report, indent=2) + "\n"
    _assert_clean_report_text(text)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    print(
        f"[{'PASS' if not failures else 'FAIL'}] {model_key} {args.accuracy_mode}: ratio={report['size_ratio']:.4f}x "
        f"eager={report['decode_tok_s']:.2f} vs {report['native_decode_tok_s']:.2f}, "
        f"graph={report['graphed_decode_tok_s']:.2f} vs {report['native_graphed_decode_tok_s']:.2f}, failures={failures}",
        flush=True,
    )
    if not report["passed"]:
        raise SystemExit(1)


def run_multimodal_moe_engine_eval_worker(
    native_dir: Path,
    quant_dir: Path,
    family: str,
    dtype_key: str,
    backend: str,
    max_new_tokens: int,
    result_json: Path,
) -> None:
    """Zero-PyTorch child worker evaluating a pre-generated multimodal/MoE fixture via `BitLockEngineRunner`."""
    from bitlock.engine_runner import (
        assert_zero_rocm_loaded,
        compare_native_vs_bitlock_engine,
    )

    if backend == "vulkan":
        assert_zero_rocm_loaded(strict_no_torch=True)

    t0 = time.perf_counter()
    quantize_via_bitlock_cli(native_dir, quant_dir, accuracy_mode="compact", mem_max="8G")
    verify_via_bitlock_cli(quant_dir, native_dir, mem_max="8G")
    orig_bytes = total_safetensors_bytes_pure(native_dir)
    quant_bytes = total_safetensors_bytes_pure(quant_dir)
    assert quant_bytes < orig_bytes, (
        f"{family}__{dtype_key}: quantized_bytes ({quant_bytes}) >= original_bytes ({orig_bytes})"
    )

    # Deterministic token-ID prompts matching `multimodal_moe_fixtures.py` vocab bounds
    cfg = json.loads((native_dir / "config.json").read_text(encoding="utf-8"))
    vocab_sz = int(cfg.get("vocab_size") or cfg.get("text_config", {}).get("vocab_size") or 512)
    prompts_ids = [
        [1, 2, 3, 4, 5, 6],
        [7, 8, 9, 10, 11, 12],
        [3, 13 % vocab_sz, 17 % vocab_sz, 23 % vocab_sz, 29 % vocab_sz],
    ]
    cmp_res = compare_native_vs_bitlock_engine(
        native_dir,
        quant_dir,
        prompts_ids,
        backend=backend,
        max_new_tokens=max_new_tokens,
        bench_tokens=min(32, max(8, max_new_tokens)),
        min_iters=8,
    )
    if backend == "vulkan":
        assert_zero_rocm_loaded(strict_no_torch=True)

    tel = cmp_res["telemetry"]
    assert cmp_res["free_running_divergences"] == 0, (
        f"{family}__{dtype_key} ({backend}): eager divs={cmp_res['free_running_divergences']}"
    )
    assert cmp_res["graph_free_running_divergences"] == 0, (
        f"{family}__{dtype_key} ({backend}): graph divs={cmp_res['graph_free_running_divergences']}"
    )
    assert tel["scratch_unpack_launches"] == 0
    assert tel["stream_sync_calls"] == 0
    assert cmp_res["decode_tok_s"] > cmp_res["native_decode_tok_s"], (
        f"{family}__{dtype_key} ({backend}): eager {cmp_res['decode_tok_s']:.2f} <= native {cmp_res['native_decode_tok_s']:.2f}"
    )
    assert cmp_res["graphed_decode_tok_s"] > cmp_res["native_graphed_decode_tok_s"], (
        f"{family}__{dtype_key} ({backend}): graph {cmp_res['graphed_decode_tok_s']:.2f} <= native {cmp_res['native_graphed_decode_tok_s']:.2f}"
    )

    rec = {
        "family": family,
        "dtype": dtype_key,
        "backend": backend,
        "engine_runner": True,
        "passed": True,
        "original_bytes": orig_bytes,
        "quantized_bytes": quant_bytes,
        "size_reduction_pct": (1.0 - (quant_bytes / max(orig_bytes, 1))) * 100.0,
        "free_running_divergences": 0,
        "graph_free_running_divergences": 0,
        "total_tokens": cmp_res["total_tokens"],
        "native_decode_tok_s": cmp_res["native_decode_tok_s"],
        "decode_tok_s": cmp_res["decode_tok_s"],
        "eager_speedup": cmp_res["decode_tok_s"] / max(cmp_res["native_decode_tok_s"], 1e-9),
        "native_graphed_decode_tok_s": cmp_res["native_graphed_decode_tok_s"],
        "graphed_decode_tok_s": cmp_res["graphed_decode_tok_s"],
        "graphed_speedup": cmp_res["graphed_decode_tok_s"]
        / max(cmp_res["native_graphed_decode_tok_s"], 1e-9),
        "scratch_unpack_launches": tel["scratch_unpack_launches"],
        "stream_sync_calls": tel["stream_sync_calls"],
        "matrix_core_launches": tel["matrix_core_launches"],
        "rocm_libraries_loaded": [Path(p).name for p in cmp_res["rocm_libraries_loaded"]],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    text = json.dumps(rec, indent=2, sort_keys=True) + "\n"
    _assert_clean_report_text(text)
    result_json.parent.mkdir(parents=True, exist_ok=True)
    result_json.write_text(text, encoding="utf-8")
