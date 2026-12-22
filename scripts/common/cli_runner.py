# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Shared command-line binary discovery, `bitlock quantize-model` / `bitlock verify` runners, and
bounded-memory Linux `systemd-run` control-group (`cgroup` version 2) execution utilities.

Chronological execution order in this module:
  1. `find_lsi4_bin`: locates the newest compiled `bitlock` / `lsi4` Rust binary.
  2. `collect_cli_quantize_flags`, `make_quantized_dir_suffix`, and `quantize_checkpoint_via_cli`:
     normalize command-line / `bitlock.yaml` data-type enable/disable flags, derive deterministic
     output directory suffixes, invoke `quantize-model`, and audit compressed shard size invariants
     (`quant_safetensors_bytes <= orig_safetensors_bytes`).
  3. `detect_systemd_cgroup_256m`, `run_in_memory_max_cgroup`, and `verify_checkpoint_via_cli`:
     probe and enforce strict `systemd-run --user --scope -p MemoryMax=<CAP> -p MemorySwapMax=0`
     resident-memory ceilings and verify lossless checkpoint round-trips (`outcome_lossless_match`).

Used by:
  - `integrations/lsi4_vllm/test_vllm_plugin.py` (`find_lsi4_bin`)
  - `scripts/run_checkpoint.py` (`collect_cli_quantize_flags`)
  - `scripts/verify_model_equivalence.py` (`find_lsi4_bin`, `make_quantized_dir_suffix`,
    `quantize_checkpoint_via_cli`)
  - `scripts/verify_external_checkpoint.py` (`collect_cli_quantize_flags`, `find_lsi4_bin`,
    `quantize_checkpoint_via_cli`)
  - `scripts/verify_multimodal_and_moe_universality.py` (`find_lsi4_bin`,
    `quantize_checkpoint_via_cli`, `verify_checkpoint_via_cli`)
  - `engine/run_benchmarks.py` (`find_lsi4_bin`, `detect_systemd_cgroup_256m`,
    `run_in_memory_max_cgroup`)
Calls:
  - `integrations/lsi4_hf/checkpoint_loader.py:total_safetensors_bytes`
  - `integrations/lsi4_hf/yaml_config.py` (`collect_disabled_dtypes`, `collect_enabled_dtypes`)
  - Standard library `subprocess.run`, `resource.getrusage`, `shutil`, `json`, `pathlib.Path`
"""

from __future__ import annotations

import json
import os
try:
    import resource
except ImportError:  # Windows has no POSIX `resource` module
    resource = None  # type: ignore[assignment]
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_INTEGRATIONS_DIR = str(REPO_ROOT / "integrations")
if _INTEGRATIONS_DIR not in sys.path:
    sys.path.insert(0, _INTEGRATIONS_DIR)


def find_lsi4_bin(repo_root: Path | None = None) -> Path:
    """
    Locate the compiled `bitlock` or `lsi4` command-line executable from explicit environment
    overrides (`BITLOCK_BIN_PATH`, `LSI4_BIN_PATH`) or the newest binary under
    `engine/{target/release, bin, target/debug}/`.

    Used by:
      - `integrations/lsi4_vllm/test_vllm_plugin.py:main`
      - `scripts/verify_model_equivalence.py:main`
      - `scripts/verify_external_checkpoint.py:run_verification`
      - `engine/run_benchmarks.py`
    Calls:
      - `os.environ.get`, `Path.is_file`, `Path.stat`
    """
    env_bin = os.environ.get("BITLOCK_BIN_PATH") or os.environ.get("LSI4_BIN_PATH")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)

    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    exe_names = ("bitlock.exe", "lsi4.exe") if sys.platform == "win32" else ("bitlock", "lsi4")
    search_dirs = (
        root / "engine" / "target" / "release",
        root / "engine" / "bin",
        root / "engine" / "target" / "debug",
    )
    cands = [
        d / name
        for d in search_dirs
        for name in exe_names
        if (d / name).is_file()
    ]
    if cands:
        return max(cands, key=lambda p: p.stat().st_mtime_ns)
    raise FileNotFoundError(
        f"{'/'.join(exe_names)} binary not found in engine/{{target/release,bin,target/debug}}."
    )


def collect_cli_quantize_flags(
    args: Any,
    yaml_cfg: dict[str, Any] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """
    Build `(quantize_cli_flags, enabled_dtypes_list, disabled_dtypes_list)` from parsed CLI `args`
    (`--accuracy-mode`, `--fp4`, `--enable-fp4`, `--enable-dtypes`, `--disable-dtypes`) and an
    optional `bitlock.yaml` configuration dictionary (`yaml_cfg`).

    Used by:
      - `scripts/run_checkpoint.py:main`
      - `scripts/verify_external_checkpoint.py:run_verification`
    Calls:
      - `collect_disabled_dtypes`, `collect_enabled_dtypes` (`lsi4_hf.yaml_config`, when `yaml_cfg` is given).
    """
    q_flags: list[str] = []
    acc_mode = getattr(args, "accuracy_mode", None)
    if acc_mode:
        q_flags.extend(["--accuracy-mode", str(acc_mode)])

    enable_fp4_bool = bool(getattr(args, "enable_fp4", False))
    raw_fp4 = getattr(args, "fp4", None)
    fp4_opt = str(raw_fp4 or "").strip().lower()
    raw_en = str(getattr(args, "enable_dtypes", "") or "").strip()
    raw_dis = str(getattr(args, "disable_dtypes", "") or "").strip()

    if enable_fp4_bool or fp4_opt in ("true", "1", "yes", "on"):
        q_flags.append("--fp4=true")
    elif fp4_opt in ("false", "0", "no", "off"):
        q_flags.append("--fp4=false")

    if raw_en:
        q_flags.extend(["--enable-dtypes", raw_en])
    if raw_dis:
        q_flags.extend(["--disable-dtypes", raw_dis])

    if yaml_cfg is not None:
        from lsi4_hf.yaml_config import collect_disabled_dtypes, collect_enabled_dtypes

        disabled_list = collect_disabled_dtypes(yaml_cfg, cli_disable_csv=raw_dis or None)
        enabled_list = collect_enabled_dtypes(
            yaml_cfg,
            cli_enable_csv=raw_en or None,
            cli_fp4=True if enable_fp4_bool else raw_fp4,
        )
        if enable_fp4_bool or fp4_opt in ("true", "1", "yes", "on"):
            disabled_list = [d for d in disabled_list if d.lower() != "fp4"]
        elif fp4_opt in ("false", "0", "no", "off") and "fp4" not in [d.lower() for d in disabled_list]:
            disabled_list.append("fp4")
        return q_flags, enabled_list, disabled_list

    enabled_list = []
    disabled_list = []
    if enable_fp4_bool or fp4_opt in ("true", "1", "yes", "on"):
        enabled_list.append("fp4")
    elif fp4_opt in ("false", "0", "no", "off"):
        disabled_list.append("fp4")
    if raw_en:
        enabled_list.extend(t.strip() for t in raw_en.split(",") if t.strip())
    if raw_dis:
        disabled_list.extend(t.strip() for t in raw_dis.split(",") if t.strip())
    return q_flags, enabled_list, disabled_list


def make_quantized_dir_suffix(extra_flags: list[str]) -> str:
    """
    Build a filesystem-safe directory suffix (`"lsi4"` or `"lsi4_<flags>"`) from `quantize-model`
    command-line flags so distinct quantization configurations do not overwrite one another.

    Used by:
      - `scripts/verify_model_equivalence.py:verify_one_case`
    Calls:
      - Pure Python string sanitization.
    """
    if not extra_flags:
        return "lsi4"
    parts: list[str] = []
    for tok in extra_flags:
        clean = tok.strip("-").replace("-", "_").replace(",", "_")
        if clean:
            parts.append(clean)
    return "lsi4_" + "_".join(parts)


def quantize_checkpoint_via_cli(
    lsi4_bin: Path,
    src_dir: Path,
    dst_dir: Path,
    extra_flags: list[str],
    mem_max: str = "auto",
    force: bool = False,
) -> dict[str, Any]:
    """
    Quantize HuggingFace checkpoint `src_dir` into `dst_dir` using `<lsi4_bin> quantize-model`
    (reusing `dst_dir` when `model.lsi4.index.json` exists and `force=False`), verify that
    compressed `.safetensors` bytes never exceed source `.safetensors` bytes, verify strict size
    reduction whenever at least one tensor was quantized, and return byte-size and Plane-A/Plane-B
    compression statistics.

    Used by:
      - `scripts/verify_model_equivalence.py:verify_one_case`
      - `scripts/verify_external_checkpoint.py:run_verification`
    Calls:
      - `subprocess.run` (`quantize-model`)
      - `integrations/lsi4_hf/checkpoint_loader.py:total_safetensors_bytes`
    """
    if dst_dir.exists() and (dst_dir / "model.lsi4.index.json").is_file() and not force:
        pass
    else:
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        cmd = [
            str(lsi4_bin),
            "quantize-model",
            "--input",
            str(src_dir),
            "--output",
            str(dst_dir),
            "--format",
            "safetensors",
            "--mem-max",
            mem_max,
            *extra_flags,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"lsi4 quantize-model failed ({res.returncode}):\n{res.stderr}\n{res.stdout}")

    from lsi4_hf.checkpoint_loader import total_safetensors_bytes

    orig_bytes = total_safetensors_bytes(src_dir)
    quant_bytes = total_safetensors_bytes(dst_dir)
    assert quant_bytes <= orig_bytes, f"Size invariant violated for {dst_dir.name}: {quant_bytes} > {orig_bytes}"

    idx_path = dst_dir / "model.lsi4.index.json"
    idx_meta = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.is_file() else {}
    num_quantized = int(
        idx_meta.get(
            "num_tensors_quantized",
            sum(int(s.get("num_tensors_quantized", 0)) for s in idx_meta.get("shards", [])),
        )
    )
    vram_plane_a_bytes = int(idx_meta.get("vram_plane_a_bytes", 0))
    host_plane_b_bytes = int(idx_meta.get("host_plane_b_bytes", 0))
    if num_quantized > 0:
        assert quant_bytes < orig_bytes, (
            f"Expected compressed size < native when tensors quantized in {dst_dir.name}: {quant_bytes} vs {orig_bytes}"
        )

    cfg = json.loads((dst_dir / "config.json").read_text(encoding="utf-8"))
    qcfg = cfg.get("quantization_config", {})
    assert qcfg.get("quant_method") == "lsi4", f"Bad quant_method in {dst_dir}: {qcfg}"

    return {
        "orig_safetensors_bytes": orig_bytes,
        "quant_safetensors_bytes": quant_bytes,
        "num_tensors_quantized": num_quantized,
        "vram_plane_a_bytes": vram_plane_a_bytes,
        "host_plane_b_bytes": host_plane_b_bytes,
        "ratio": orig_bytes / max(1, quant_bytes),
        "reduction_pct": (1.0 - (quant_bytes / max(1, orig_bytes))) * 100.0,
    }


_SYSTEMD_CGROUP_PROBE_CACHE: bool | None = None


def detect_systemd_cgroup_256m() -> bool:
    """
    Probe once per process whether user-session `systemd-run --user --scope -p MemoryMax=256M
    -p MemorySwapMax=0` is operational on the current Linux host.

    Used by:
      - `verify_checkpoint_via_cli` in this module
      - `engine/run_benchmarks.py:main`
    Calls:
      - `shutil.which`, `subprocess.run`
    """
    global _SYSTEMD_CGROUP_PROBE_CACHE
    if _SYSTEMD_CGROUP_PROBE_CACHE is not None:
        return _SYSTEMD_CGROUP_PROBE_CACHE
    if shutil.which("systemd-run") is None:
        _SYSTEMD_CGROUP_PROBE_CACHE = False
        return False
    probe = subprocess.run(
        [
            "systemd-run",
            "--user",
            "--scope",
            "-p",
            "MemoryMax=256M",
            "-p",
            "MemorySwapMax=0",
            "true",
        ],
        capture_output=True,
        text=True,
    )
    _SYSTEMD_CGROUP_PROBE_CACHE = probe.returncode == 0
    return _SYSTEMD_CGROUP_PROBE_CACHE


def run_in_memory_max_cgroup(
    cmd_args: list[str],
    use_cgroup: bool,
    memory_max: str = "256M",
) -> tuple[str, int]:
    """
    Execute `cmd_args` inside a strict `systemd-run --user --scope -p MemoryMax=<memory_max>
    -p MemorySwapMax=0` scope (when `use_cgroup=True`) or directly as a child process, returning
    `(stdout_stripped, child_maxrss_kib)`.

    Used by:
      - `verify_checkpoint_via_cli` in this module
      - `engine/run_benchmarks.py` (`run_pipe_stream_benchmark`, `run_disk_lsi4_benchmark`,
        `run_sliced_roundtrip_benchmark`, `run_cpu_benchmark`)
    Calls:
      - `subprocess.run`, `resource.getrusage`
    """
    if use_cgroup:
        wrapped = [
            "systemd-run",
            "--user",
            "--scope",
            "-p",
            f"MemoryMax={memory_max}",
            "-p",
            "MemorySwapMax=0",
            *cmd_args,
        ]
    else:
        wrapped = cmd_args

    proc = subprocess.run(wrapped, capture_output=True, text=True)
    if resource is not None:
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        ru_maxrss_kib = int(ru.ru_maxrss)
    else:
        ru_maxrss_kib = 0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(wrapped)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout.strip(), ru_maxrss_kib


def verify_checkpoint_via_cli(
    lsi4_bin: Path,
    quantized_path: Path,
    original_path: Path,
    mem_max: str = "auto",
    with_inspect: bool = False,
    report_out: Path | None = None,
) -> dict[str, Any]:
    """
    Verify that `quantized_path` (`.safetensors` directory/shard or `.lsi4` container) round-trips
    losslessly against `original_path` by invoking `<lsi4_bin> verify --input ... --original ...
    --max-memory ...` inside a bounded `systemd-run --user --scope` control group, parsing the JSON
    verdict, and asserting `returncode == 0` and `outcome_lossless_match is True`.

    Used by:
      - `scripts/verify_multimodal_and_moe_universality.py`
    Calls:
      - `detect_systemd_cgroup_256m`, `run_in_memory_max_cgroup`, `json.loads`
    """
    eff_mem = str(mem_max or "auto").strip() or "auto"
    cmd_args: list[str] = [
        str(lsi4_bin),
        "verify",
        "--input",
        str(quantized_path),
        "--original",
        str(original_path),
        "--max-memory",
        eff_mem,
    ]
    if with_inspect:
        cmd_args.append("--with-inspect")
    if report_out is not None:
        Path(report_out).parent.mkdir(parents=True, exist_ok=True)
        cmd_args.extend(["--report-out", str(report_out)])

    cgroup_cap = "8G" if eff_mem.lower() == "auto" else eff_mem
    stdout_str, maxrss_kib = run_in_memory_max_cgroup(
        cmd_args,
        use_cgroup=detect_systemd_cgroup_256m(),
        memory_max=cgroup_cap,
    )
    if report_out is not None and Path(report_out).is_file():
        raw_json = Path(report_out).read_text(encoding="utf-8")
    else:
        raw_json = stdout_str

    summary: dict[str, Any] = json.loads(raw_json)
    assert bool(summary.get("outcome_lossless_match")) is True, (
        f"bitlock verify failed outcome_lossless_match for {quantized_path.name}: {summary}"
    )
    summary.setdefault("returncode", 0)
    summary.setdefault("child_maxrss_kib", maxrss_kib)
    return summary


__all__ = [
    "REPO_ROOT",
    "collect_cli_quantize_flags",
    "detect_systemd_cgroup_256m",
    "find_lsi4_bin",
    "make_quantized_dir_suffix",
    "quantize_checkpoint_via_cli",
    "run_in_memory_max_cgroup",
    "verify_checkpoint_via_cli",
]
