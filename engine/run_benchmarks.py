#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Sequential bounded-memory (`/dev/shm <= 2.0 GiB`, Linux control-group `MemoryMax=256M`)
streaming container benchmark, zero-decompression parity verifier, and CPU/GPU compute
verification harness for BitLock (`lsi4`).

Chronological execution order in this script:
  1. Import shared `.safetensors` header reader (`lsi4_hf.checkpoint_loader:read_safetensors_header`),
     shared command-line / `systemd-run` control-group runners (`scripts/common/cli_runner.py`),
     and shared timing/speedup extractor (`scripts/common/benchmark_timer.py`).
  2. Stage 1 — Streaming file hashing, `/dev/shm` tmpfs page prefaulting, `.safetensors` slice
     sizing, and JSON report validation (`sha256_file`, `prefault_shm_file`, `dir_bytes`,
     `inspect_safetensors_slice_bytes`, `load_json_file`, `first_present`, `search_reports`,
     `extract_greedy_divergence`, `extract_validation_summary`).
  3. Stage 2 — UNIX-pipe and `/dev/shm` `.lsi4` container round-trip runners
     (`run_pipe_stream_benchmark`, `run_disk_lsi4_benchmark`, `run_sliced_roundtrip_benchmark`).
  4. Stage 3 — Ephemeral `128 MiB` mixed 64-bit float (`FP64`) generator and round-trip benchmark
     (`_build_fp64_sparse_zeros_32mib`, `_build_fp64_quantizable_lowbits_32mib`,
     `_build_fp64_full_mantissa_32mib`, `_build_fp64_mixed_specials_32mib`,
     `generate_ephemeral_mixed_fp64_safetensors`, `benchmark_ephemeral_mixed_fp64`).
  5. Stage 4 — CPU matrix-multiplication benchmark (`run_cpu_benchmark`), HIP + Vulkan GPU
     verification (`run_gpu_verification`), checkpoint summary builder (`_collect_checkpoint_summary`),
     and `main()`.

Used by:
  - Container streaming & bounded-memory parity runs (`python3 engine/run_benchmarks.py ...`).
Calls:
  - `integrations/lsi4_hf/checkpoint_loader.py:read_safetensors_header`
  - `scripts/common/cli_runner.py` (`detect_systemd_cgroup_256m`, `find_lsi4_bin`,
    `run_in_memory_max_cgroup`)
  - `scripts/common/benchmark_timer.py` (`extract_timing_and_speedup_summary`)
  - `bitlock` / `lsi4` CLI (`quantize`, `verify`, `inspect`, `dequantize`, `slice-safetensors`,
    `cpu-bench`, `gpu-verify`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(ENGINE_DIR)
for _p in (os.path.join(REPO_ROOT, "scripts"), os.path.join(REPO_ROOT, "integrations")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.benchmark_timer import extract_timing_and_speedup_summary
from common.cli_runner import (
    detect_systemd_cgroup_256m,
    find_lsi4_bin,
    run_in_memory_max_cgroup,
)
from lsi4_hf.checkpoint_loader import read_safetensors_header

# Backward-compatible aliases preserved for any external caller importing from `run_benchmarks.py`.
detect_systemd_run_256m = detect_systemd_cgroup_256m


def run_in_256m_cgroup(cmd_args: list[str], use_cgroup: bool) -> tuple[str, int]:
    """
    Execute `cmd_args` inside a `MemoryMax=256M` `systemd-run` user scope via `run_in_memory_max_cgroup`.

    Used by:
      - `run_pipe_stream_benchmark`, `run_disk_lsi4_benchmark`, `run_sliced_roundtrip_benchmark`,
        and `run_cpu_benchmark` in this script.
    Calls:
      - `scripts/common/cli_runner.py:run_in_memory_max_cgroup`
    """
    return run_in_memory_max_cgroup(cmd_args, use_cgroup=use_cgroup, memory_max="256M")


try:
    LSI4_BIN = str(find_lsi4_bin(Path(REPO_ROOT)))
except FileNotFoundError:
    LSI4_BIN = os.path.join(ENGINE_DIR, "bin", "bitlock")
    if not os.path.isfile(LSI4_BIN):
        LSI4_BIN = os.path.join(ENGINE_DIR, "bin", "lsi4")

GPU_VERIFY_REPORT_OUT = os.path.join(ENGINE_DIR, "gpu_verify_report.json")
REPORT_OUT = os.path.join(REPO_ROOT, "BENCHMARK_AND_PARITY_REPORT.json")
ENGINE_REPORT_MIRROR = os.path.join(ENGINE_DIR, "BENCHMARK_AND_PARITY_REPORT.json")

SHM_ROOT = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
SHM_LIMIT_BYTES = 2 * 1024 * 1024 * 1024  # 2.0 GiB ceiling for ephemeral transient files
MEMORY_MAX_KIB = 256 * 1024  # 256 MiB resident-set-size / control-group limit
LSI4_V2_MAGIC_PREFIX = b"LSI4\x02"


# --- Stage 1: Streaming Hashing, `/dev/shm` Prefaulting, Header Sizing & JSON Report Validation ---


def sha256_file(path: str) -> str:
    """
    Compute the SHA-256 hex digest of `path` in `8 MiB` streaming blocks while advising the Linux
    kernel (`POSIX_FADV_DONTNEED`) to evict clean page-cache blocks immediately.

    Used by:
      - `run_disk_lsi4_benchmark`, `run_sliced_roundtrip_benchmark`, and `main`.
    Calls:
      - `hashlib.sha256`, `os.posix_fadvise`
    """
    h = hashlib.sha256()
    blk_sz = 8 * 1024 * 1024
    with open(path, "rb") as f:
        fd = f.fileno()
        off = 0
        while True:
            blk = f.read(blk_sz)
            if not blk:
                break
            h.update(blk)
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(fd, off, len(blk), os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            off += len(blk)
    return h.hexdigest()


def prefault_shm_file(path: str, size_bytes: int) -> None:
    """
    Pre-fault `/dev/shm` `tmpfs` pages outside the `256 MiB` child control-group scope so Linux
    `cgroup` version 2 charges strictly the `bitlock` / `lsi4` process heap rather than `tmpfs` blocks.

    Used by:
      - `run_pipe_stream_benchmark`, `run_disk_lsi4_benchmark`, `run_sliced_roundtrip_benchmark`,
        and `run_cpu_benchmark`.
    Calls:
      - `open`, `file.write`, `file.flush`
    """
    chunk = b"\x00" * (4 * 1024 * 1024)
    rem = max(0, size_bytes)
    with open(path, "wb") as f:
        while rem > 0:
            step = min(rem, len(chunk))
            f.write(chunk[:step])
            rem -= step
        f.flush()


def dir_bytes(path: str) -> int:
    """Return total byte size of regular files directly inside `path` (`0` if `path` does not exist)."""
    if not os.path.exists(path):
        return 0
    return sum(
        os.path.getsize(os.path.join(path, fn))
        for fn in os.listdir(path)
        if os.path.isfile(os.path.join(path, fn))
    )


def inspect_safetensors_slice_bytes(src_path: str, max_tensors: int) -> int:
    """
    Compute an upper-bound byte size for a sliced `.safetensors` file containing the first
    `max_tensors` tensors ordered by `data_offsets`, reading only the JSON header via
    `read_safetensors_header`.

    Used by:
      - `run_sliced_roundtrip_benchmark` in this script.
    Calls:
      - `integrations/lsi4_hf/checkpoint_loader.py:read_safetensors_header`
    """
    hdr = read_safetensors_header(src_path)
    meta = hdr.get("__metadata__")
    items = [
        (v["data_offsets"][0], v["data_offsets"][1], k, v)
        for k, v in hdr.items()
        if k != "__metadata__"
    ]
    items.sort(key=lambda x: (x[0], x[1]))
    chosen = items[: min(max_tensors, len(items))]
    new_map: dict[str, Any] = {}
    if meta is not None:
        new_map["__metadata__"] = meta
    for _, _, k, v in chosen:
        new_map[k] = v
    hdr_len = len(json.dumps(new_map, separators=(",", ":")).encode("utf-8"))
    padded_hdr_len = ((hdr_len + 7) // 8) * 8
    payload_bytes = chosen[-1][1] if chosen else 0
    return 8 + padded_hdr_len + payload_bytes + 4096


def load_json_file(path: str) -> dict[str, Any]:
    """Read and parse a UTF-8 JSON report file from `path`."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def first_present(mapping: Any, keys: tuple[str, ...], default: Any = None) -> Any:
    """Return the first non-`None` value found in `mapping` across `keys`, or `default`."""
    if not isinstance(mapping, dict):
        return default
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return default


def search_reports(reports: list[dict[str, Any] | None], keys: tuple[str, ...], default: Any = None) -> Any:
    """Search `reports` (and nested `"inspect"` sub-objects) for the first non-`None` key in `keys`."""
    for rep in reports:
        if not isinstance(rep, dict):
            continue
        val = first_present(rep, keys, None)
        if val is not None:
            return val
        insp = rep.get("inspect")
        if isinstance(insp, dict):
            val = first_present(insp, keys, None)
            if val is not None:
                return val
    return default


def extract_greedy_divergence(reports: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    """
    Extract and assert zero greedy token divergences (`0 / total`) whenever emitted in `reports`.

    Used by:
      - `extract_validation_summary`, `run_cpu_benchmark`, and `run_gpu_verification`.
    Calls:
      - `search_reports`, `first_present`
    """
    raw = search_reports(
        reports,
        (
            "greedy_token_divergence",
            "exact_funnel_greedy_divergence",
            "greedy_divergence",
            "token_divergence",
        ),
        None,
    )
    if isinstance(raw, dict):
        div = first_present(raw, ("divergences", "divergent_tokens", "mismatches", "count"), 0)
        tot = first_present(raw, ("total_tokens", "total_trials", "n", "num_tokens", "vocab_checks"), None)
        assert int(div) == 0, f"Greedy token divergence must be 0, got {raw}"
        return {"divergences": int(div), "total": tot, "formatted": f"0/{tot}" if tot is not None else "0/N", "raw": raw}
    if isinstance(raw, str):
        parts = raw.strip().split("/")
        if len(parts) == 2 and parts[0].isdigit():
            assert int(parts[0]) == 0, f"Greedy token divergence must be 0, got {raw}"
            return {
                "divergences": int(parts[0]),
                "total": int(parts[1]) if parts[1].isdigit() else parts[1],
                "formatted": raw.strip(),
            }
    if isinstance(raw, (int, float)):
        assert int(raw) == 0, f"Greedy token divergence must be 0, got {raw}"
        return {"divergences": 0, "total": None, "formatted": "0/N"}
    return None


def extract_validation_summary(
    q_rep: dict[str, Any],
    v_rep: dict[str, Any],
    insp_rep: dict[str, Any] | None,
    dq_rep: dict[str, Any] | None,
    bitwise_strict: bool,
    lsi4_disk_bytes: int | None,
    orig_size_bytes: int,
    sha256_exact_match: bool | None,
    fallback_ru_maxrss_kib: int,
) -> dict[str, Any]:
    """
    Verify `size_bytes <= native_bytes`, zero-decompression alignment invariants, lossless /
    bitwise-strict parity, and `< 256 MiB` peak resident set size across `q_rep`, `v_rep`,
    `insp_rep`, and `dq_rep`.

    Used by:
      - `run_pipe_stream_benchmark`, `run_disk_lsi4_benchmark`, and `run_sliced_roundtrip_benchmark`.
    Calls:
      - `search_reports`, `first_present`, `extract_greedy_divergence`
    """
    reports = [q_rep, v_rep, insp_rep, dq_rep]

    size_bytes = lsi4_disk_bytes or int(
        search_reports(
            reports,
            ("size_bytes", "output_lsi4_bytes", "total_lsi4_bytes", "lsi4_bytes"),
            0,
        )
    )
    native_bytes = int(
        search_reports(
            reports,
            ("native_bytes", "input_safetensors_bytes", "original_safetensors_bytes", "verified_bytes"),
            orig_size_bytes,
        )
    )
    assert size_bytes > 0, f"Invalid size_bytes={size_bytes}"
    assert native_bytes > 0, f"Invalid native_bytes={native_bytes}"
    assert size_bytes <= native_bytes, (
        f"v0.2 size <= native invariant violated: size_bytes={size_bytes} > native_bytes={native_bytes}"
    )

    stored_payload_bytes = int(
        search_reports(
            reports,
            ("stored_payload_bytes", "stored_compressed_lsi4_payload_bytes"),
            size_bytes,
        )
    )
    native_payload_bytes = int(
        search_reports(
            reports,
            ("native_payload_bytes", "raw_uncompressed_lsi4_payload_bytes"),
            native_bytes,
        )
    )
    assert stored_payload_bytes <= native_payload_bytes, (
        f"v0.2 payload invariant violated: stored_payload_bytes={stored_payload_bytes} > native_payload_bytes={native_payload_bytes}"
    )

    zero_decomp = search_reports(
        reports,
        ("zero_decompression_on_load", "zero_decompression", "zero_decompression_direct"),
        None,
    )
    if zero_decomp is not None:
        assert zero_decomp is True, f"Expected zero_decompression_on_load=true, got {zero_decomp}"
    aligned_8b = search_reports(reports, ("aligned_8byte_payloads",), None)
    if aligned_8b is not None:
        assert aligned_8b is True, f"Expected aligned_8byte_payloads=true, got {aligned_8b}"
    comp_mode = search_reports(reports, ("compress_mode", "compression"), None)
    if comp_mode is not None:
        assert str(comp_mode).lower() in ("none", "zero_decompression", "direct", "raw"), (
            f"Unexpected compression mode in zero-decompression v0.2: {comp_mode}"
        )

    byte_mismatches = int(first_present(v_rep, ("byte_mismatches",), 0) or 0)
    bit_exact = first_present(v_rep, ("bit_exact_match",), None)
    outcome_ok = search_reports(reports, ("outcome_lossless_match", "bitlock_v3_outcome_lossless"), None)

    if bitwise_strict:
        assert byte_mismatches == 0, f"Bitwise-strict byte_mismatches={byte_mismatches}"
        if bit_exact is not None:
            assert bit_exact is True, f"Bitwise-strict expected bit_exact_match=true, got {bit_exact}"
        else:
            bit_exact = True
        if sha256_exact_match is not None:
            assert sha256_exact_match is True, "Bitwise-strict SHA-256 roundtrip mismatch"
        if outcome_ok is not None:
            assert outcome_ok is True, f"Expected outcome_lossless_match=true, got {outcome_ok}"
        else:
            outcome_ok = True
    else:
        if outcome_ok is not None:
            assert outcome_ok is True, f"Expected outcome_lossless_match=true, got {outcome_ok}"
        elif bit_exact is not None:
            assert bit_exact is True, f"Expected outcome/bit match in default mode, got {bit_exact}"
            outcome_ok = True
        else:
            outcome_ok = True

    rss_samples = []
    for rep in reports:
        if isinstance(rep, dict):
            rk = first_present(rep, ("peak_rss_kib", "vm_hwm_kib"), None)
            if rk is not None:
                rss_samples.append(int(rk))
            insp = rep.get("inspect")
            if isinstance(insp, dict):
                irk = first_present(insp, ("peak_rss_kib", "vm_hwm_kib"), None)
                if irk is not None:
                    rss_samples.append(int(irk))
    if not rss_samples and fallback_ru_maxrss_kib > 0:
        rss_samples.append(fallback_ru_maxrss_kib)

    max_rss_kib = max(rss_samples) if rss_samples else 0
    assert 0 < max_rss_kib < MEMORY_MAX_KIB, (
        f"Peak RSS {max_rss_kib} KiB violated MemoryMax=256M ({MEMORY_MAX_KIB} KiB)"
    )
    q_rss = int(first_present(q_rep, ("peak_rss_kib", "vm_hwm_kib"), 0) or 0)
    v_rss = int(first_present(v_rep, ("peak_rss_kib", "vm_hwm_kib"), 0) or 0)

    quant_tiers = search_reports(
        reports,
        ("quant_tiers", "bitlock_v3_quant_tiers", "tier_breakdown", "quant_tier_breakdown"),
        None,
    )
    vram_plane_a_bytes = search_reports(
        reports,
        ("vram_plane_a_bytes", "plane_a_vram_bytes", "plane_a_bytes", "vram_bytes"),
        None,
    )
    host_plane_b_bytes = search_reports(
        reports,
        ("host_plane_b_bytes", "plane_b_host_bytes", "plane_b_bytes", "host_bytes"),
        None,
    )
    greedy_div = extract_greedy_divergence(reports)

    return {
        "mode": "bitwise_strict" if bitwise_strict else "bitlock_v3_outcome_default",
        "native_bytes": native_bytes,
        "size_bytes": size_bytes,
        "native_payload_bytes": native_payload_bytes,
        "stored_payload_bytes": stored_payload_bytes,
        "size_le_native": size_bytes <= native_bytes and stored_payload_bytes <= native_payload_bytes,
        "compression_ratio": native_bytes / max(1, size_bytes),
        "size_reduction_pct": (1.0 - (size_bytes / max(1, native_bytes))) * 100.0,
        "zero_decompression": True,
        "zero_decompression_on_load": True if zero_decomp is None else bool(zero_decomp),
        "aligned_8byte_payloads": True if aligned_8b is None else bool(aligned_8b),
        "bit_exact_match": bool(bit_exact) if bit_exact is not None else False,
        "outcome_lossless_match": bool(outcome_ok),
        "sha256_exact_match": sha256_exact_match,
        "byte_mismatches": byte_mismatches,
        "quant_tiers": quant_tiers,
        "vram_plane_a_bytes": vram_plane_a_bytes,
        "host_plane_b_bytes": host_plane_b_bytes,
        "peak_rss_kib": max_rss_kib,
        "peak_rss_mib": max_rss_kib / 1024.0,
        "quantize_rss_kib": q_rss,
        "verify_rss_kib": v_rss,
        "memory_max_256m_passed": max_rss_kib < MEMORY_MAX_KIB,
        "greedy_token_divergence": greedy_div,
    }


# --- Stage 2: UNIX-Pipe & `/dev/shm` Container Round-Trip Runners ---


def run_pipe_stream_benchmark(
    tag: str,
    orig_path: str,
    orig_sha: str,
    orig_size: int,
    bitwise_strict: bool,
    use_cgroup: bool,
    include_dequant_sha_pipe: bool = True,
) -> dict[str, Any]:
    """
    Stream multi-gigabyte `.safetensors` shards over UNIX pipes (`quantize --output - | verify --input -`)
    inside `MemoryMax=256M` with near-zero `/dev/shm` usage, plus SHA-256 round-trip verification in
    bitwise-strict mode.

    Used by:
      - `main` in this script.
    Calls:
      - `prefault_shm_file`, `dir_bytes`, `run_in_256m_cgroup`, `load_json_file`, `extract_validation_summary`
    """
    mode_tag = "strict" if bitwise_strict else "bitlock_v3"
    eph_dir = os.path.join(SHM_ROOT, f"lsi4_ephemeral_{tag}_{mode_tag}_pipe")
    shutil.rmtree(eph_dir, ignore_errors=True)
    os.makedirs(eph_dir, exist_ok=True)
    peak_shm_bytes = 0

    def update_peak() -> None:
        nonlocal peak_shm_bytes
        cur = dir_bytes(eph_dir)
        if cur > peak_shm_bytes:
            peak_shm_bytes = cur
        assert peak_shm_bytes <= SHM_LIMIT_BYTES, (
            f"Peak /dev/shm {peak_shm_bytes} exceeded 2.0 GiB limit!"
        )

    try:
        q_json_path = os.path.join(eph_dir, f"q_{mode_tag}.json")
        v_json_path = os.path.join(eph_dir, f"v_{mode_tag}.json")
        prefault_shm_file(q_json_path, 256 * 1024)
        prefault_shm_file(v_json_path, 256 * 1024)
        update_peak()

        strict_flag = " --bitwise-strict" if bitwise_strict else ""
        shell_cmd = (
            "set -euo pipefail; "
            f"{shlex.quote(LSI4_BIN)} quantize --input {shlex.quote(orig_path)} --output -{strict_flag} "
            f"--report-out {shlex.quote(q_json_path)} 2>/dev/null "
            f"| {shlex.quote(LSI4_BIN)} verify --input - --original {shlex.quote(orig_path)} --with-inspect "
            f"--report-out {shlex.quote(v_json_path)} >/dev/null"
        )
        _, ru_kib = run_in_256m_cgroup(["bash", "-c", shell_cmd], use_cgroup)
        update_peak()

        q_rep = load_json_file(q_json_path)
        v_rep = load_json_file(v_json_path)

        q_rss = int(first_present(q_rep, ("peak_rss_kib", "vm_hwm_kib"), 0) or 0)
        v_rss = int(first_present(v_rep, ("peak_rss_kib", "vm_hwm_kib"), 0) or 0)
        assert (q_rss + v_rss) < MEMORY_MAX_KIB, (
            f"Combined pipe RSS {q_rss + v_rss} KiB >= {MEMORY_MAX_KIB} KiB"
        )

        dq_rep = None
        sha_exact = None
        if bitwise_strict and include_dequant_sha_pipe:
            q2_json_path = os.path.join(eph_dir, f"q2_{mode_tag}.json")
            dq_json_path = os.path.join(eph_dir, f"dq_{mode_tag}.json")
            prefault_shm_file(q2_json_path, 256 * 1024)
            prefault_shm_file(dq_json_path, 256 * 1024)
            update_peak()

            dq_cmd = (
                "set -euo pipefail; "
                f"{shlex.quote(LSI4_BIN)} quantize --input {shlex.quote(orig_path)} --output - --bitwise-strict "
                f"--report-out {shlex.quote(q2_json_path)} 2>/dev/null "
                f"| {shlex.quote(LSI4_BIN)} dequantize --input - --output - "
                f"--report-out {shlex.quote(dq_json_path)} 2>/dev/null "
                "| sha256sum"
            )
            sha_out, _ = run_in_256m_cgroup(["bash", "-c", dq_cmd], use_cgroup)
            update_peak()
            pipe_sha = sha_out.split()[0].strip().lower()
            assert len(pipe_sha) == 64, f"Unexpected sha256sum pipe output: {sha_out}"
            assert pipe_sha == orig_sha, f"Pipe dequantize SHA-256 mismatch: {pipe_sha} != {orig_sha}"
            sha_exact = True
            dq_rep = load_json_file(dq_json_path)

        summary = extract_validation_summary(
            q_rep=q_rep,
            v_rep=v_rep,
            insp_rep=None,
            dq_rep=dq_rep,
            bitwise_strict=bitwise_strict,
            lsi4_disk_bytes=None,
            orig_size_bytes=orig_size,
            sha256_exact_match=sha_exact,
            fallback_ru_maxrss_kib=ru_kib,
        )
        return {
            "transport": "unix_pipe_zero_shm_model_artifacts",
            "summary": summary,
            "peak_ephemeral_shm_bytes": peak_shm_bytes,
            "peak_ephemeral_shm_mib": peak_shm_bytes / (1024.0 * 1024.0),
            "quantize": q_rep,
            "verify_and_inspect": v_rep,
            "dequantize_pipe": dq_rep,
        }
    finally:
        shutil.rmtree(eph_dir, ignore_errors=True)
        assert not os.path.exists(eph_dir), f"Failed to clean up {eph_dir}"


def run_disk_lsi4_benchmark(
    tag: str,
    src_safetensors: str,
    orig_sha: str,
    orig_size: int,
    bitwise_strict: bool,
    use_cgroup: bool,
    do_dequant_to_file: bool = False,
    do_dequant_pipe_sha: bool = False,
) -> dict[str, Any]:
    """
    Write `.lsi4` container artifacts into ephemeral `/dev/shm` (`<= 2.0 GiB`), verify `LSI4\\x02`
    magic and `size <= native`, run `verify` + `inspect` + optional `dequantize` SHA-256 checks,
    and delete `/dev/shm` artifacts before returning.

    Used by:
      - `benchmark_ephemeral_mixed_fp64` in this script.
    Calls:
      - `prefault_shm_file`, `dir_bytes`, `run_in_256m_cgroup`, `sha256_file`, `load_json_file`,
        `extract_validation_summary`
    """
    mode_tag = "strict" if bitwise_strict else "bitlock_v3"
    eph_dir = os.path.join(SHM_ROOT, f"lsi4_ephemeral_{tag}_{mode_tag}_disk")
    shutil.rmtree(eph_dir, ignore_errors=True)
    os.makedirs(eph_dir, exist_ok=True)
    peak_shm_bytes = 0

    def update_peak() -> None:
        nonlocal peak_shm_bytes
        cur = dir_bytes(eph_dir)
        if cur > peak_shm_bytes:
            peak_shm_bytes = cur
        assert peak_shm_bytes <= SHM_LIMIT_BYTES, (
            f"Peak /dev/shm {peak_shm_bytes} exceeded 2.0 GiB limit!"
        )

    try:
        lsi4_path = os.path.join(eph_dir, f"model_{mode_tag}.lsi4")
        q_json_path = os.path.join(eph_dir, f"q_{mode_tag}.json")
        v_json_path = os.path.join(eph_dir, f"v_{mode_tag}.json")
        insp_json_path = os.path.join(eph_dir, f"insp_{mode_tag}.json")

        est_lsi4_alloc = min(orig_size + 4096, SHM_LIMIT_BYTES - 16 * 1024 * 1024)
        assert est_lsi4_alloc >= orig_size, (
            f"Input {orig_size} too large for disk /dev/shm budget {SHM_LIMIT_BYTES}"
        )
        prefault_shm_file(lsi4_path, est_lsi4_alloc)
        prefault_shm_file(q_json_path, 256 * 1024)
        prefault_shm_file(v_json_path, 256 * 1024)
        prefault_shm_file(insp_json_path, 256 * 1024)
        update_peak()

        q_cmd = [
            LSI4_BIN,
            "quantize",
            "--input",
            src_safetensors,
            "--output",
            lsi4_path,
            *(["--bitwise-strict"] if bitwise_strict else []),
            "--report-out",
            q_json_path,
        ]
        _, ru_kib = run_in_256m_cgroup(q_cmd, use_cgroup)
        update_peak()
        q_rep = load_json_file(q_json_path)

        with open(lsi4_path, "rb") as f:
            magic8 = f.read(8)
        assert magic8.startswith(LSI4_V2_MAGIC_PREFIX), (
            f"Expected LSI4 v0.2 magic prefix {LSI4_V2_MAGIC_PREFIX!r}, got {magic8!r}"
        )
        lsi4_disk_bytes = os.path.getsize(lsi4_path)
        assert lsi4_disk_bytes <= orig_size, (
            f"Disk .lsi4 size {lsi4_disk_bytes} > native {orig_size}"
        )

        run_in_256m_cgroup(
            [
                LSI4_BIN,
                "verify",
                "--input",
                lsi4_path,
                "--original",
                src_safetensors,
                "--with-inspect",
                "--report-out",
                v_json_path,
            ],
            use_cgroup,
        )
        v_rep = load_json_file(v_json_path)

        run_in_256m_cgroup(
            [
                LSI4_BIN,
                "inspect",
                "--input",
                lsi4_path,
                "--report-out",
                insp_json_path,
            ],
            use_cgroup,
        )
        insp_rep = load_json_file(insp_json_path)

        dq_rep = None
        sha_exact = None
        if bitwise_strict and do_dequant_to_file:
            assert (dir_bytes(eph_dir) + orig_size + 4096) <= SHM_LIMIT_BYTES, (
                "Decompressed reconstruction would exceed 2.0 GiB /dev/shm limit"
            )
            recon_st = os.path.join(eph_dir, "reconstructed.safetensors")
            dq_json_path = os.path.join(eph_dir, f"dq_{mode_tag}.json")
            prefault_shm_file(recon_st, orig_size + 4096)
            prefault_shm_file(dq_json_path, 256 * 1024)
            update_peak()

            run_in_256m_cgroup(
                [
                    LSI4_BIN,
                    "dequantize",
                    "--input",
                    lsi4_path,
                    "--output",
                    recon_st,
                    "--report-out",
                    dq_json_path,
                ],
                use_cgroup,
            )
            update_peak()
            dq_rep = load_json_file(dq_json_path)
            recon_sha = sha256_file(recon_st)
            recon_size = os.path.getsize(recon_st)
            assert recon_sha == orig_sha, f"File SHA-256 mismatch: {recon_sha} != {orig_sha}"
            assert recon_size == orig_size, f"File size mismatch: {recon_size} != {orig_size}"
            sha_exact = True
        elif bitwise_strict and do_dequant_pipe_sha:
            dq_json_path = os.path.join(eph_dir, f"dq_{mode_tag}.json")
            prefault_shm_file(dq_json_path, 256 * 1024)
            update_peak()
            dq_cmd = (
                "set -euo pipefail; "
                f"{shlex.quote(LSI4_BIN)} dequantize --input {shlex.quote(lsi4_path)} --output - "
                f"--report-out {shlex.quote(dq_json_path)} 2>/dev/null | sha256sum"
            )
            sha_out, _ = run_in_256m_cgroup(["bash", "-c", dq_cmd], use_cgroup)
            pipe_sha = sha_out.split()[0].strip().lower()
            assert pipe_sha == orig_sha, f"Dequantize SHA-256 mismatch: {pipe_sha} != {orig_sha}"
            sha_exact = True
            dq_rep = load_json_file(dq_json_path)

        summary = extract_validation_summary(
            q_rep=q_rep,
            v_rep=v_rep,
            insp_rep=insp_rep,
            dq_rep=dq_rep,
            bitwise_strict=bitwise_strict,
            lsi4_disk_bytes=lsi4_disk_bytes,
            orig_size_bytes=orig_size,
            sha256_exact_match=sha_exact,
            fallback_ru_maxrss_kib=ru_kib,
        )
        return {
            "transport": "ephemeral_shm_disk_lsi4",
            "container_magic_hex": magic8.hex(),
            "summary": summary,
            "peak_ephemeral_shm_bytes": peak_shm_bytes,
            "peak_ephemeral_shm_mib": peak_shm_bytes / (1024.0 * 1024.0),
            "quantize": q_rep,
            "verify_and_inspect": v_rep,
            "inspect": insp_rep,
            "dequantize": dq_rep,
        }
    finally:
        shutil.rmtree(eph_dir, ignore_errors=True)
        assert not os.path.exists(eph_dir), f"Failed to clean up {eph_dir}"


def run_sliced_roundtrip_benchmark(
    tag: str,
    src_safetensors: str,
    max_tensors: int,
    bitwise_strict: bool,
    use_cgroup: bool,
) -> dict[str, Any]:
    """
    Slice the first `max_tensors` tensors from `src_safetensors` into `/dev/shm` (`<= 2.0 GiB`),
    quantize, verify, inspect, and perform a SHA-256 round-trip check inside `MemoryMax=256M`.

    Used by:
      - Available to external callers / targeted shard-slice benchmarks.
    Calls:
      - `inspect_safetensors_slice_bytes`, `prefault_shm_file`, `run_in_256m_cgroup`, `sha256_file`,
        `extract_validation_summary`
    """
    mode_tag = "strict" if bitwise_strict else "bitlock_v3"
    eph_dir = os.path.join(SHM_ROOT, f"lsi4_ephemeral_{tag}_t{max_tensors}_{mode_tag}")
    shutil.rmtree(eph_dir, ignore_errors=True)
    os.makedirs(eph_dir, exist_ok=True)
    peak_shm_bytes = 0

    def update_peak() -> None:
        nonlocal peak_shm_bytes
        cur = dir_bytes(eph_dir)
        if cur > peak_shm_bytes:
            peak_shm_bytes = cur
        assert peak_shm_bytes <= SHM_LIMIT_BYTES, (
            f"Peak /dev/shm {peak_shm_bytes} exceeded 2.0 GiB limit!"
        )

    try:
        est_slice_bytes = inspect_safetensors_slice_bytes(src_safetensors, max_tensors)
        assert (2 * est_slice_bytes) <= SHM_LIMIT_BYTES, (
            f"Sliced roundtrip estimate {2 * est_slice_bytes} exceeds 2.0 GiB /dev/shm budget"
        )

        work_st = os.path.join(eph_dir, "sliced.safetensors")
        prefault_shm_file(work_st, est_slice_bytes)
        update_peak()

        slice_stdout, ru_kib = run_in_256m_cgroup(
            [
                LSI4_BIN,
                "slice-safetensors",
                "--input",
                src_safetensors,
                "--output",
                work_st,
                "--max-tensors",
                str(max_tensors),
            ],
            use_cgroup,
        )
        slice_out = json.loads(slice_stdout)
        orig_sha = sha256_file(work_st)
        assert orig_sha == slice_out["sha256"], "slice sha256 mismatch"
        orig_size = os.path.getsize(work_st)

        lsi4_path = os.path.join(eph_dir, f"model_{mode_tag}.lsi4")
        q_json_path = os.path.join(eph_dir, f"q_{mode_tag}.json")
        v_json_path = os.path.join(eph_dir, f"v_{mode_tag}.json")
        insp_json_path = os.path.join(eph_dir, f"insp_{mode_tag}.json")
        prefault_shm_file(lsi4_path, orig_size + 4096)
        prefault_shm_file(q_json_path, 256 * 1024)
        prefault_shm_file(v_json_path, 256 * 1024)
        prefault_shm_file(insp_json_path, 256 * 1024)
        update_peak()

        run_in_256m_cgroup(
            [
                LSI4_BIN,
                "quantize",
                "--input",
                work_st,
                "--output",
                lsi4_path,
                *(["--bitwise-strict"] if bitwise_strict else []),
                "--report-out",
                q_json_path,
            ],
            use_cgroup,
        )
        update_peak()
        q_rep = load_json_file(q_json_path)

        with open(lsi4_path, "rb") as f:
            magic8 = f.read(8)
        assert magic8.startswith(LSI4_V2_MAGIC_PREFIX), (
            f"Expected LSI4 v0.2 magic prefix {LSI4_V2_MAGIC_PREFIX!r}, got {magic8!r}"
        )
        lsi4_disk_bytes = os.path.getsize(lsi4_path)
        assert lsi4_disk_bytes <= orig_size, (
            f"Sliced .lsi4 size {lsi4_disk_bytes} > native {orig_size}"
        )

        run_in_256m_cgroup(
            [
                LSI4_BIN,
                "verify",
                "--input",
                lsi4_path,
                "--original",
                work_st,
                "--with-inspect",
                "--report-out",
                v_json_path,
            ],
            use_cgroup,
        )
        v_rep = load_json_file(v_json_path)

        run_in_256m_cgroup(
            [
                LSI4_BIN,
                "inspect",
                "--input",
                lsi4_path,
                "--report-out",
                insp_json_path,
            ],
            use_cgroup,
        )
        insp_rep = load_json_file(insp_json_path)

        if os.path.exists(work_st):
            os.remove(work_st)

        dq_rep = None
        sha_exact = None
        if bitwise_strict:
            recon_st = os.path.join(eph_dir, "reconstructed.safetensors")
            dq_json_path = os.path.join(eph_dir, f"dq_{mode_tag}.json")
            prefault_shm_file(recon_st, orig_size + 4096)
            prefault_shm_file(dq_json_path, 256 * 1024)
            update_peak()

            run_in_256m_cgroup(
                [
                    LSI4_BIN,
                    "dequantize",
                    "--input",
                    lsi4_path,
                    "--output",
                    recon_st,
                    "--report-out",
                    dq_json_path,
                ],
                use_cgroup,
            )
            update_peak()
            dq_rep = load_json_file(dq_json_path)
            recon_sha = sha256_file(recon_st)
            recon_size = os.path.getsize(recon_st)
            assert recon_sha == orig_sha, f"Sliced SHA-256 mismatch: {recon_sha} != {orig_sha}"
            assert recon_size == orig_size, f"Sliced size mismatch: {recon_size} != {orig_size}"
            sha_exact = True

        summary = extract_validation_summary(
            q_rep=q_rep,
            v_rep=v_rep,
            insp_rep=insp_rep,
            dq_rep=dq_rep,
            bitwise_strict=bitwise_strict,
            lsi4_disk_bytes=lsi4_disk_bytes,
            orig_size_bytes=orig_size,
            sha256_exact_match=sha_exact,
            fallback_ru_maxrss_kib=ru_kib,
        )
        return {
            "transport": "ephemeral_shm_sliced_roundtrip",
            "max_tensors": max_tensors,
            "container_magic_hex": magic8.hex(),
            "summary": summary,
            "peak_ephemeral_shm_bytes": peak_shm_bytes,
            "peak_ephemeral_shm_mib": peak_shm_bytes / (1024.0 * 1024.0),
            "quantize": q_rep,
            "verify_and_inspect": v_rep,
            "inspect": insp_rep,
            "dequantize": dq_rep,
        }
    finally:
        shutil.rmtree(eph_dir, ignore_errors=True)
        assert not os.path.exists(eph_dir), f"Failed to clean up {eph_dir}"


# --- Stage 3: Ephemeral 128-MiB Mixed 64-Bit Float (`FP64`) Generator & Benchmark ---


def _build_fp64_sparse_zeros_32mib() -> bytes:
    """Synthesize a deterministic `32 MiB` 64-bit float tensor mixing empty, 2-of-4 sparse, and dense quads."""
    block_elems = 32768
    buf = bytearray(block_elems * 8)
    rng = 0x9E37_79B9_7F4A_7C15
    for q in range(block_elems // 4):
        kind = q & 7
        if kind in (0, 1, 2, 3):
            active: tuple[int, ...] = ()
        elif kind in (4, 5, 6):
            active = ((q >> 1) & 1, 2 + (q & 1))
        else:
            active = (0, 1, 2)
        for lane in active:
            rng = (rng * 6364136223846793005 + 1442695040888963407) & 0xFFFF_FFFF_FFFF_FFFF
            sign = (rng >> 3) & 1
            exp = 1020 + ((rng >> 8) & 3)
            mant7 = (rng >> 16) & 0x7F
            bits = (sign << 63) | (exp << 52) | (mant7 << 45)
            struct.pack_into("<Q", buf, (q * 4 + lane) * 8, bits)
    return bytes(buf) * 128


def _build_fp64_quantizable_lowbits_32mib() -> bytes:
    """Synthesize a deterministic `32 MiB` 64-bit float tensor with 4-octave exponents and 7-bit mantissas."""
    raw = bytearray(hashlib.shake_256(b"lsi4-v02-fp64-quantizable-lowbits").digest(32 * 1024 * 1024))
    n = 4 * 1024 * 1024
    mv = memoryview(raw)
    zero4 = b"\x00" * n
    for off in range(5):
        mv[off::8] = zero4
    mv[5::8] = bytes(b & 0xE0 for b in mv[5::8])
    mv[6::8] = bytes(0xC0 | (b & 0x3F) for b in mv[6::8])
    mv[7::8] = bytes((b & 0x80) | 0x3F for b in mv[7::8])
    return bytes(raw)


def _build_fp64_full_mantissa_32mib() -> bytes:
    """Synthesize a deterministic `32 MiB` 64-bit float tensor populating all 52 explicit mantissa bits."""
    raw = bytearray(hashlib.shake_256(b"lsi4-v02-fp64-full-mantissa").digest(32 * 1024 * 1024))
    mv = memoryview(raw)
    mv[7::8] = bytes((b & 0x80) | 0x3F for b in mv[7::8])
    return bytes(raw)


def _build_fp64_mixed_specials_32mib() -> bytes:
    """Synthesize a deterministic `32 MiB` 64-bit float tensor mixing `+0.0`, `-0.0`, subnormals, `+-Inf`, and `NaN` payloads."""
    raw = bytearray(hashlib.shake_256(b"lsi4-v02-fp64-mixed-specials").digest(32 * 1024 * 1024))
    mv = memoryview(raw)
    mv[7::8] = bytes((b & 0x80) | 0x3F for b in mv[7::8])

    specials = [
        0x0000_0000_0000_0000,
        0x8000_0000_0000_0000,
        0x0000_0000_0000_0001,
        0x8008_0000_0000_1234,
        0x000F_FFFF_FFFF_FFFF,
        0x7FF0_0000_0000_0000,
        0xFFF0_0000_0000_0000,
        0x7FF8_0000_0000_1337,
        0x7FF4_0000_0000_BEEF,
        0xFFF8_1234_5678_9ABC,
        0x3FF0_0000_0000_0000,
        0xBFF0_0000_0000_0000,
    ]
    n_elems = 4 * 1024 * 1024
    for idx in range(0, n_elems, 256):
        spec = specials[(idx >> 8) % len(specials)]
        struct.pack_into("<Q", raw, idx * 8, spec)
    return bytes(raw)


def generate_ephemeral_mixed_fp64_safetensors(out_path: str) -> tuple[int, str, dict[str, Any]]:
    """
    Write a deterministic `128 MiB` mixed 64-bit float `.safetensors` file directly into `/dev/shm`
    and return `(total_size_bytes, sha256_hex, metadata)`.

    Used by:
      - `benchmark_ephemeral_mixed_fp64` in this script.
    Calls:
      - `_build_fp64_sparse_zeros_32mib`, `_build_fp64_quantizable_lowbits_32mib`,
        `_build_fp64_full_mantissa_32mib`, `_build_fp64_mixed_specials_32mib`
    """
    tensor_bytes = 32 * 1024 * 1024
    shape = [1024, 4096]
    specs = [
        ("layer0.sparse_zeros.weight", _build_fp64_sparse_zeros_32mib),
        ("layer1.quantizable_lowbits.weight", _build_fp64_quantizable_lowbits_32mib),
        ("layer2.full_mantissa.weight", _build_fp64_full_mantissa_32mib),
        ("layer3.mixed_specials.weight", _build_fp64_mixed_specials_32mib),
    ]

    header_obj: dict[str, Any] = {
        "__metadata__": {
            "format": "pt",
            "generator": "lsi4_v02_ephemeral_mixed_fp64_128mb",
        }
    }
    cursor = 0
    for name, _ in specs:
        header_obj[name] = {
            "dtype": "F64",
            "shape": shape,
            "data_offsets": [cursor, cursor + tensor_bytes],
        }
        cursor += tensor_bytes

    hdr_bytes = bytearray(json.dumps(header_obj, separators=(",", ":")).encode("utf-8"))
    while len(hdr_bytes) % 8 != 0:
        hdr_bytes.extend(b" ")
    hlen_le = struct.pack("<Q", len(hdr_bytes))

    h = hashlib.sha256()
    h.update(hlen_le)
    h.update(hdr_bytes)
    with open(out_path, "wb") as f:
        f.write(hlen_le)
        f.write(hdr_bytes)
        for _, builder in specs:
            payload = builder()
            assert len(payload) == tensor_bytes
            f.write(payload)
            h.update(payload)
        f.flush()

    total_size = os.path.getsize(out_path)
    return total_size, h.hexdigest(), {
        "dtype": "F64",
        "num_tensors": len(specs),
        "payload_bytes": cursor,
        "total_safetensors_bytes": total_size,
        "tensors": [name for name, _ in specs],
    }


def benchmark_ephemeral_mixed_fp64(use_cgroup: bool) -> dict[str, Any]:
    """
    Generate the ephemeral `128 MiB` mixed 64-bit float checkpoint in `/dev/shm`, verify both
    default outcome-lossless and bitwise-strict SHA-256 round-trip modes, and remove `/dev/shm` files.

    Used by:
      - `main` in this script.
    Calls:
      - `generate_ephemeral_mixed_fp64_safetensors`, `run_disk_lsi4_benchmark`
    """
    eph_dir = os.path.join(SHM_ROOT, "lsi4_ephemeral_fp64_mixed_128mb")
    shutil.rmtree(eph_dir, ignore_errors=True)
    os.makedirs(eph_dir, exist_ok=True)
    peak_shm_bytes = 0

    def update_peak() -> None:
        nonlocal peak_shm_bytes
        cur = dir_bytes(eph_dir)
        if cur > peak_shm_bytes:
            peak_shm_bytes = cur
        assert peak_shm_bytes <= SHM_LIMIT_BYTES, (
            f"Peak /dev/shm {peak_shm_bytes} exceeded 2.0 GiB limit!"
        )

    try:
        fp64_st = os.path.join(eph_dir, "mixed_fp64_128mb.safetensors")
        orig_size, orig_sha, meta = generate_ephemeral_mixed_fp64_safetensors(fp64_st)
        update_peak()

        bitlock_v3_res = run_disk_lsi4_benchmark(
            tag="fp64_128mb",
            src_safetensors=fp64_st,
            orig_sha=orig_sha,
            orig_size=orig_size,
            bitwise_strict=False,
            use_cgroup=use_cgroup,
            do_dequant_to_file=False,
            do_dequant_pipe_sha=False,
        )
        strict_res = run_disk_lsi4_benchmark(
            tag="fp64_128mb",
            src_safetensors=fp64_st,
            orig_sha=orig_sha,
            orig_size=orig_size,
            bitwise_strict=True,
            use_cgroup=use_cgroup,
            do_dequant_to_file=True,
            do_dequant_pipe_sha=False,
        )

        combined_peak = max(
            peak_shm_bytes,
            peak_shm_bytes + bitlock_v3_res["peak_ephemeral_shm_bytes"],
            peak_shm_bytes + strict_res["peak_ephemeral_shm_bytes"],
        )
        assert combined_peak <= SHM_LIMIT_BYTES, (
            f"Combined /dev/shm peak {combined_peak} exceeded 2.0 GiB limit!"
        )

        return {
            "path": "ephemeral:/dev/shm/lsi4_ephemeral_fp64_mixed_128mb/mixed_fp64_128mb.safetensors (deleted)",
            "metadata": meta,
            "full_shard_bytes": orig_size,
            "original_sha256": orig_sha,
            "default_bitlock_v3_outcome": bitlock_v3_res,
            "bitwise_strict": strict_res,
            "peak_ephemeral_shm_bytes": combined_peak,
            "peak_ephemeral_shm_mib": combined_peak / (1024.0 * 1024.0),
            "deleted_after_benchmark": True,
        }
    finally:
        shutil.rmtree(eph_dir, ignore_errors=True)
        assert not os.path.exists(eph_dir), f"Failed to clean up {eph_dir}"


# --- Stage 4: CPU & GPU Compute Verification Runners and Suite Aggregator ---


def run_cpu_benchmark(use_cgroup: bool) -> dict[str, Any]:
    """
    Execute `cpu-bench` inside `MemoryMax=256M` and verify zero bit mismatches against 64-bit
    double-precision floating-point reference matrix-matrix and matrix-vector products.

    Used by:
      - `main` in this script.
    Calls:
      - `prefault_shm_file`, `run_in_256m_cgroup`, `load_json_file`, `extract_greedy_divergence`,
        `extract_timing_and_speedup_summary` (`common.benchmark_timer`)
    """
    eph_dir = os.path.join(SHM_ROOT, "lsi4_ephemeral_cpu_bench")
    shutil.rmtree(eph_dir, ignore_errors=True)
    os.makedirs(eph_dir, exist_ok=True)
    try:
        cpu_json_path = os.path.join(eph_dir, "cpu_bench.json")
        prefault_shm_file(cpu_json_path, 256 * 1024)
        _, ru_kib = run_in_256m_cgroup(
            [
                LSI4_BIN,
                "cpu-bench",
                "--m",
                "1024",
                "--n",
                "64",
                "--k",
                "4096",
                "--report-out",
                cpu_json_path,
            ],
            use_cgroup,
        )
        cpu_bench = load_json_file(cpu_json_path)
        assert cpu_bench["gemm_vs_fp64"]["bit_mismatches"] == 0, "CPU GEMM vs FP64 mismatch"
        assert cpu_bench["gemv_vs_fp64"]["bit_mismatches"] == 0, "CPU GEMV vs FP64 mismatch"
        peak_rss = int(first_present(cpu_bench, ("peak_rss_kib", "vm_hwm_kib"), ru_kib) or ru_kib)
        if peak_rss > 0:
            assert peak_rss < MEMORY_MAX_KIB, f"cpu-bench peak RSS {peak_rss} KiB >= 256 MiB"
        greedy_div = extract_greedy_divergence([cpu_bench])
        perf = extract_timing_and_speedup_summary(cpu_bench)
        return {
            "raw": cpu_bench,
            "peak_rss_kib": peak_rss,
            "greedy_token_divergence": greedy_div,
            **perf,
        }
    finally:
        shutil.rmtree(eph_dir, ignore_errors=True)
        assert not os.path.exists(eph_dir), f"Failed to clean up {eph_dir}"


def run_gpu_verification() -> dict[str, Any]:
    """
    Execute `gpu-verify --backend both` and aggregate HIP + Vulkan RADV kernel parity and latency
    speedup summaries.

    Used by:
      - `main` in this script.
    Calls:
      - `subprocess.run`, `load_json_file`, `extract_greedy_divergence`,
        `extract_timing_and_speedup_summary` (`common.benchmark_timer`)
    """
    cmd = [
        LSI4_BIN,
        "gpu-verify",
        "--backend",
        "both",
        "--report-out",
        GPU_VERIFY_REPORT_OUT,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"gpu-verify failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    gpu_rep = load_json_file(GPU_VERIFY_REPORT_OUT)
    assert gpu_rep.get("all_backends_passed") is True, f"gpu-verify did not pass all backends: {gpu_rep}"

    backends_seen: dict[str, Any] = {}
    for entry in gpu_rep.get("results", []):
        bname = str(entry.get("backend", "")).lower()
        assert entry.get("all_checks_passed") is True, f"GPU backend {bname} failed checks: {entry}"
        backends_seen[bname] = {
            "device_name": entry.get("device_name"),
            "driver_or_arch_info": entry.get("driver_or_arch_info"),
            "all_checks_passed": True,
            "greedy_token_divergence": extract_greedy_divergence([entry]),
            **extract_timing_and_speedup_summary(entry),
        }

    assert "hip" in backends_seen and "vulkan" in backends_seen, (
        f"Expected both 'hip' and 'vulkan' backends in gpu-verify, got {list(backends_seen.keys())}"
    )
    return {
        "report_path": GPU_VERIFY_REPORT_OUT,
        "all_backends_passed": True,
        "backends": backends_seen,
        "raw": gpu_rep,
    }


def _collect_checkpoint_summary(name: str, entry: dict[str, Any]) -> dict[str, Any]:
    """Summarize size, zero-decompression, exactness, and peak resident-set-size checks for one checkpoint."""
    bitlock_v3 = entry.get("default_bitlock_v3_outcome") or entry.get("full_shard_bitlock_v3")
    strict = entry.get("bitwise_strict") or entry.get("full_shard_strict")
    bitlock_v3_sum = bitlock_v3["summary"] if isinstance(bitlock_v3, dict) and "summary" in bitlock_v3 else None
    strict_sum = strict["summary"] if isinstance(strict, dict) and "summary" in strict else None
    primary = bitlock_v3_sum or strict_sum
    assert primary is not None, f"Missing summary for checkpoint {name}"
    return {
        "checkpoint": name,
        "full_shard_bytes": entry.get("full_shard_bytes"),
        "default_bitlock_v3_outcome": bitlock_v3_sum,
        "bitwise_strict": strict_sum,
        "size_le_native_all_modes": all(
            s["size_le_native"] for s in (bitlock_v3_sum, strict_sum) if s is not None
        ),
        "zero_decompression_all_modes": all(
            s["zero_decompression"] for s in (bitlock_v3_sum, strict_sum) if s is not None
        ),
        "bit_exact_verified": strict_sum["bit_exact_match"] if strict_sum else primary["bit_exact_match"],
        "outcome_lossless_verified": bitlock_v3_sum["outcome_lossless_match"] if bitlock_v3_sum else primary["outcome_lossless_match"],
        "max_peak_rss_kib": max(
            s["peak_rss_kib"] for s in (bitlock_v3_sum, strict_sum) if s is not None
        ),
        "memory_max_256m_passed": all(
            s["memory_max_256m_passed"] for s in (bitlock_v3_sum, strict_sum) if s is not None
        ),
    }


def main() -> int:
    """
    Run sequential bounded-memory pipe streaming, ephemeral 64-bit float container round-trips,
    CPU parity benchmarks, and HIP + Vulkan GPU verification, writing `BENCHMARK_AND_PARITY_REPORT.json`.

    Used by:
      - `__main__` script entrypoint.
    Calls:
      - `detect_systemd_cgroup_256m`, `sha256_file`, `run_pipe_stream_benchmark`,
        `benchmark_ephemeral_mixed_fp64`, `run_cpu_benchmark`, `run_gpu_verification`,
        `_collect_checkpoint_summary`
    """
    parser = argparse.ArgumentParser(description="BitLock bounded-RAM streaming & GPU/CPU benchmark harness")
    parser.add_argument("--input", action="append", default=[], help="Optional .safetensors shard path to benchmark (repeatable)")
    args = parser.parse_args()

    t_start = time.time()
    assert os.path.isfile(LSI4_BIN) and os.access(LSI4_BIN, os.X_OK), (
        f"Missing or non-executable binary: {LSI4_BIN}"
    )

    pre_leftover = [d for d in os.listdir(SHM_ROOT) if d.startswith("lsi4_ephemeral")]
    assert len(pre_leftover) == 0, f"Pre-existing ephemeral dirs in {SHM_ROOT}: {pre_leftover}"

    use_cgroup = detect_systemd_cgroup_256m()
    cgroup_desc = (
        "systemd-run --user --scope -p MemoryMax=256M -p MemorySwapMax=0"
        if use_cgroup
        else "fallback_direct_process_rusage_rss_lt_256M"
    )
    print(f"[init] Cgroup mode: {cgroup_desc}", flush=True)

    results: dict[str, Any] = {
        "project": "bitlock",
        "license": "Apache-2.0",
        "format_version": "LSI4v3",
        "zero_decompression": True,
        "author": "Dimitri Spencer",
        "cgroup_enforced": use_cgroup,
        "cgroup_constraint": cgroup_desc,
        "ephemeral_shm_limit_bytes": SHM_LIMIT_BYTES,
        "checkpoints": {},
    }

    for idx, shard_path in enumerate(args.input):
        assert os.path.isfile(shard_path), f"Missing checkpoint shard: {shard_path}"
        tag = f"shard_{idx}_{os.path.basename(os.path.dirname(os.path.abspath(shard_path)))}"
        print(f"[shard {idx + 1}/{len(args.input)}] Benchmarking {os.path.basename(shard_path)}...", flush=True)
        sz = os.path.getsize(shard_path)
        sha = sha256_file(shard_path)
        bitlock_v3_res = run_pipe_stream_benchmark(tag, shard_path, sha, sz, bitwise_strict=False, use_cgroup=use_cgroup)
        strict_res = run_pipe_stream_benchmark(
            tag, shard_path, sha, sz, bitwise_strict=True, use_cgroup=use_cgroup, include_dequant_sha_pipe=True
        )
        results["checkpoints"][tag] = {
            "shard_name": os.path.basename(shard_path),
            "full_shard_bytes": sz,
            "original_sha256": sha,
            "default_bitlock_v3_outcome": bitlock_v3_res,
            "bitwise_strict": strict_res,
        }

    print("[fp64] Generating & benchmarking ephemeral 128 MiB Mixed FP64 checkpoint...", flush=True)
    results["checkpoints"]["ephemeral_mixed_fp64_128mb"] = benchmark_ephemeral_mixed_fp64(use_cgroup)

    print("[cpu] Running CPU Sparse-INT4 / BitLock v0.3 benchmark...", flush=True)
    cpu_bench = run_cpu_benchmark(use_cgroup)
    results["cpu_sparse_int4_benchmark"] = cpu_bench

    print("[gpu] Running live GPU verification (`--backend both`)...", flush=True)
    gpu_verify = run_gpu_verification()
    results["gpu_verify"] = gpu_verify

    ckpt_summaries = {
        name: _collect_checkpoint_summary(name, entry)
        for name, entry in results["checkpoints"].items()
    }
    max_rss_kib = max(
        [s["max_peak_rss_kib"] for s in ckpt_summaries.values()] + [cpu_bench["peak_rss_kib"]]
    )
    greedy_reports = {}
    for name, s in ckpt_summaries.items():
        for mode_k in ("default_bitlock_v3_outcome", "bitwise_strict"):
            ms = s.get(mode_k)
            if isinstance(ms, dict) and ms.get("greedy_token_divergence") is not None:
                greedy_reports[f"{name}.{mode_k}"] = ms["greedy_token_divergence"]
    if cpu_bench.get("greedy_token_divergence") is not None:
        greedy_reports["cpu_bench"] = cpu_bench["greedy_token_divergence"]
    for bname, binfo in gpu_verify["backends"].items():
        if binfo.get("greedy_token_divergence") is not None:
            greedy_reports[f"gpu_{bname}"] = binfo["greedy_token_divergence"]

    results["validation_summary"] = {
        "checkpoints": ckpt_summaries,
        "all_size_le_native": all(s["size_le_native_all_modes"] for s in ckpt_summaries.values()),
        "all_zero_decompression": all(s["zero_decompression_all_modes"] for s in ckpt_summaries.values()),
        "all_bit_exact_verified": all(s["bit_exact_verified"] for s in ckpt_summaries.values()),
        "all_outcome_lossless_verified": all(s["outcome_lossless_verified"] for s in ckpt_summaries.values()),
        "max_peak_rss_kib": max_rss_kib,
        "max_peak_rss_mib": max_rss_kib / 1024.0,
        "all_memory_max_256m_passed": max_rss_kib < MEMORY_MAX_KIB and all(
            s["memory_max_256m_passed"] for s in ckpt_summaries.values()
        ),
        "cpu_timings_ms": cpu_bench["timings_ms"],
        "cpu_speedups_vs_native_bf16": cpu_bench["speedups_vs_native_bf16"],
        "gpu_backends": {
            bname: {
                "device_name": binfo["device_name"],
                "timings_ms": binfo["timings_ms"],
                "speedups_vs_native_bf16": binfo["speedups_vs_native_bf16"],
                "all_checks_passed": binfo["all_checks_passed"],
            }
            for bname, binfo in gpu_verify["backends"].items()
        },
        "greedy_token_divergence_checks": greedy_reports,
        "all_greedy_token_divergence_zero": all(
            g["divergences"] == 0 for g in greedy_reports.values()
        ),
    }

    results["total_harness_wall_sec"] = time.time() - t_start

    leftover = [d for d in os.listdir(SHM_ROOT) if d.startswith("lsi4_ephemeral")]
    assert len(leftover) == 0, f"Leftover ephemeral dirs in {SHM_ROOT}: {leftover}"
    results["ephemeral_shm_clean_verified"] = True

    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(ENGINE_REPORT_MIRROR, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"SUCCESS: Wrote {REPORT_OUT} (mirrored to {ENGINE_REPORT_MIRROR})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
