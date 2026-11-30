# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Canonical configuration-option, byte-size, target-architecture, disabled/enabled data-type,
accuracy-mode, backend-preference, and environment-variable parsers shared across HuggingFace
Transformers, BitLock, vLLM, and command-line verification scripts.

Chronological execution order in this module:
  1. Option constants, environment-variable lookup tuples, compiler-verified native-`FP4`
     architecture set, and pure-Python data-type bitmask table (evaluated at import time).
  2. Environment-variable and byte-size string parsers (`first_env_value`, `parse_size_bytes`,
     `resolve_auto_or_env`, `resolve_runtime_memory_budgets`).
  3. Host GPU architecture discovery and native-`FP4` Tensor/Matrix-Core capability predicates
     (`format_kfd_gfx_target_version`, `detect_kfd_sysfs_gfx_arch`, `detect_host_gpu_arch`,
     `arch_has_native_fp4_tensor_cores`, `default_disabled_mask_for_arch`).
  4. Disabled/enabled data-type bitmask, lossless accuracy-mode, and execution-backend resolvers
     (`normalize_disabled_dtypes_list`, `parse_dtypes_csv_mask`, `resolve_disabled_dtypes_mask`,
     `resolve_disabled_mask_for_arch`, `resolve_host_disabled_mask`, `validate_accuracy_mode`,
     `accuracy_mode_code`, `backend_pref_code`).
  5. Process environment-variable synchronization (`apply_runtime_env_defaults`) executed
     by command-line scripts prior to model initialization.

Used by:
  - `integrations/lsi4_hf/abi.py` (`get_runtime_context`, `parse_size_bytes` re-export)
  - `integrations/lsi4_hf/config.py` (`Lsi4Config.__init__`, `Lsi4Config.post_init`)
  - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer`, `Lsi4Dequantize`)
  - `integrations/lsi4_hf/__init__.py` and `integrations/bitlock/__init__.py` (public re-exports)
  - `integrations/lsi4_vllm/config.py` (`Lsi4VllmConfig.__init__`)
  - `scripts/run_checkpoint.py` (`main`)
  - `scripts/verify_model_equivalence.py` (`main`)
Calls:
  - Standard library `os.environ` and `pathlib.Path` lookups (`0` circular imports or `ctypes` library loads).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# Accepted lossless `accuracy_mode` strings across configuration files, HuggingFace configs, vLLM
# configs, and command-line flags (0.0-ULP weight exactness across `BF16`, `FP16`, `FP32`, `FP8`,
# `NVFP4`, `INT8`, `INT4`, `GPTQ`, and `AWQ`):
#   - Code `0` (`STRICT_ACCURACY_MODES`): bitwise-exact round-trip preserving negative zero `-0.0`
#     and distinct `NaN` bit payloads verbatim without Two-Plane Exact-Funnel splitting.
#   - Code `1` (`"compact"` and compact output-referred accuracy-mode aliases, default): lossless
#     `0.0`-ULP finite values canonicalizing `-0.0` to `+0.0`, normalizing `NaN` payloads, and
#     enabling Two-Plane Exact-Funnel screening on language-model vocabulary output heads.
SUPPORTED_ACCURACY_MODES: tuple[str, ...] = (
    "strict",
    "bh7",
    "compact",
    "lossless",
    "strict_bitwise",
    "output_referred_bh7",
)

STRICT_ACCURACY_MODES: frozenset[str] = frozenset({"strict", "strict_bitwise", "lossless"})

# Canonical C-application-binary-interface execution-backend codes matching `Lsi4BackendPref` in `include/lsi4_runtime.h`.
BACKEND_NAME_TO_CODE: dict[str, int] = {
    "auto": 0,
    "cpu": 1,
    "hip": 2,
    "vulkan": 3,
}

# Ordered environment-variable fallback keys checked whenever an option is unset or set to `"auto"`.
MEM_MAX_ENV_KEYS: tuple[str, ...] = (
    "BITLOCK_MAX_MEMORY",
    "BITLOCK_MEM_MAX",
    "LSI4_MAX_MEMORY",
    "LSI4_MEM_MAX",
)
VRAM_MAX_ENV_KEYS: tuple[str, ...] = ("BITLOCK_VRAM_MAX", "LSI4_VRAM_MAX")
BACKEND_ENV_KEYS: tuple[str, ...] = ("BITLOCK_BACKEND", "LSI4_BACKEND")
TARGET_ARCH_ENV_KEYS: tuple[str, ...] = ("BITLOCK_TARGET_ARCH", "LSI4_TARGET_ARCH")
DISABLE_DTYPES_ENV_KEYS: tuple[str, ...] = ("LSI4_DISABLE_DTYPES", "BITLOCK_DISABLE_DTYPES")
ENABLE_DTYPES_ENV_KEYS: tuple[str, ...] = ("LSI4_ENABLE_DTYPES", "BITLOCK_ENABLE_DTYPES")

# Compiler-verified GPU target architectures possessing native hardware `FP4` (`NVFP4` / `E2M1`)
# Tensor or Matrix-Core instructions (`engine/src/common/hardware_specs.rs::arch_has_native_fp4_tensor_cores`):
#   - AMD Instinct CDNA 4 (`gfx950`: `v_mfma_f32_16x16x128_f8f6f4`)
#   - AMD `gfx1250` / `gfx1250-strict` / `gfx1251` (`v_wmma_f32_16x16x128_f8f6f4`, `v_wmma_scale_f32_16x16x128_f8f6f4`)
#   - NVIDIA Blackwell (`sm_100`, `sm_100a`, `sm_101`, `sm_103`, `sm_120`, `sm_120a`, `sm_121`)
# All other targets — including AMD RDNA 4 `gfx120x` (`gfx1200`, `gfx1201`), AMD CDNA 3 (`gfx942`),
# CPU (`x86_64`, `aarch64`), Vulkan, and `None` — default to `DISABLE_FP4_BIT = 1 << 0`.
NATIVE_FP4_TENSOR_CORE_ARCHES: frozenset[str] = frozenset(
    {
        "gfx950",
        "gfx1250",
        "gfx1250-strict",
        "gfx1251",
        "sm_100",
        "sm_100a",
        "sm_101",
        "sm_103",
        "sm_120",
        "sm_120a",
        "sm_121",
    }
)

# Bit 0 (`1 << 0`) of `Lsi4DisabledDtypeBits` (`DISABLE_FP4` in `engine/src/common/disable_flags.rs`).
_DISABLE_FP4_BIT: int = 1 << 0

# Pure-Python token-to-bitmask lookup table matching `DisabledDtypesMask::from_csv` in
# `engine/src/common/disable_flags.rs` bit-for-bit without requiring `liblsi4.so` or PyTorch at import time.
_DTYPE_TOKEN_TO_MASK: dict[str, int] = {
    "fp4": 1 << 0,
    "nvfp4": 1 << 0,
    "e2m1": 1 << 0,
    "nf4": 1 << 0,
    "f4": 1 << 0,
    "sparse-int4": 1 << 1,
    "sparse_int4": 1 << 1,
    "sparse-i4": 1 << 1,
    "sparse_i4": 1 << 1,
    "2of4": 1 << 1,
    "2:4": 1 << 1,
    "dense-int4": 1 << 2,
    "dense_int4": 1 << 2,
    "dense-i4": 1 << 2,
    "dual-int4": 1 << 2,
    "dual_int4": 1 << 2,
    "int4": (1 << 1) | (1 << 2),
    "i4": (1 << 1) | (1 << 2),
    "u4": (1 << 1) | (1 << 2),
    "uint4": (1 << 1) | (1 << 2),
    "fp8": 1 << 3,
    "f8": 1 << 3,
    "e4m3": 1 << 3,
    "e5m2": 1 << 3,
    "f8_e4m3": 1 << 3,
    "f8_e5m2": 1 << 3,
    "ue4m3": 1 << 3,
    "int8": 1 << 4,
    "i8": 1 << 4,
    "u8": 1 << 4,
    "uint8": 1 << 4,
    "bf16": 1 << 5,
    "bfloat16": 1 << 5,
    "fp16": 1 << 6,
    "f16": 1 << 6,
    "float16": 1 << 6,
    "half": 1 << 6,
    "fp32": 1 << 7,
    "f32": 1 << 7,
    "float32": 1 << 7,
    "float": 1 << 7,
    "fp64": 1 << 8,
    "f64": 1 << 8,
    "float64": 1 << 8,
    "double": 1 << 8,
}

# Binary (`GiB`/`MiB`/`KiB`/`G`/`M`/`K`) and decimal (`GB`/`MB`/`KB`/`B`) byte-unit multipliers,
# ordered longest-suffix-first so three-letter suffixes match before single-letter suffixes.
_BYTE_UNIT_MULTIPLIERS: tuple[tuple[str, int], ...] = (
    ("GIB", 1024**3),
    ("MIB", 1024**2),
    ("KIB", 1024),
    ("GB", 1000**3),
    ("MB", 1000**2),
    ("KB", 1000),
    ("G", 1024**3),
    ("M", 1024**2),
    ("K", 1024),
    ("B", 1),
)


def first_env_value(env_keys: tuple[str, ...]) -> str | None:
    """
    Return the first non-empty stripped environment-variable string from `env_keys`, or `None` if unset.

    Used by:
      - `resolve_auto_or_env`, `resolve_runtime_memory_budgets`, `detect_host_gpu_arch`, and
        `resolve_host_disabled_mask` in this module
      - `integrations/lsi4_hf/abi.py:get_runtime_context`
    Calls:
      - `os.environ.get`
    """
    for key in env_keys:
        raw_val = os.environ.get(key)
        if raw_val and raw_val.strip():
            return raw_val.strip()
    return None


def parse_size_bytes(val: str | int | None) -> int:
    """
    Convert a human-readable memory-budget setting (such as `"60G"`, `"512M"`, `"256MiB"`, `"auto"`,
    `None`, or a raw integer) into an exact non-negative integer byte count (`0` means automatic budget).

    Binary suffixes (`G`/`GiB`, `M`/`MiB`, `K`/`KiB`) multiply by powers of `1,024`, while decimal
    suffixes (`GB`, `MB`, `KB`) multiply by powers of `1,000`, matching the Rust `size_parser` semantics.

    Used by:
      - `resolve_runtime_memory_budgets` in this module
      - `integrations/lsi4_hf/abi.py:get_runtime_context` (and re-exported as `lsi4_hf.abi.parse_size_bytes`)
    Calls:
      - Pure Python string/float/integer conversion (`0` external calls).
    """
    if val is None:
        return 0
    if isinstance(val, int):
        return max(0, val)
    text = str(val).strip()
    if not text or text.lower() == "auto":
        return 0
    text_upper = text.upper()
    for suffix, multiplier in _BYTE_UNIT_MULTIPLIERS:
        if text_upper.endswith(suffix):
            numeric_part = text_upper[: -len(suffix)].strip()
            return int(float(numeric_part) * multiplier)
    return int(text)


def resolve_auto_or_env(explicit: str | None, env_keys: tuple[str, ...]) -> str:
    """
    Return `explicit` when it is non-empty and not `"auto"`; otherwise return the first non-empty
    environment variable in `env_keys`, defaulting to `"auto"` when neither is set.

    Used by:
      - `integrations/lsi4_hf/config.py:Lsi4Config.__init__`
      - `scripts/run_checkpoint.py:main`
    Calls:
      - `first_env_value`
    """
    cleaned = str(explicit).strip() if explicit is not None else ""
    if cleaned and cleaned.lower() != "auto":
        return cleaned
    env_match = first_env_value(env_keys)
    if env_match is not None:
        return env_match
    return cleaned or "auto"


def resolve_runtime_memory_budgets(
    vram_max: str | int | None = None,
    mem_max: str | int | None = None,
    max_memory: str | int | None = None,
) -> tuple[int, int]:
    """
    Resolve graphics-processor video-memory (`vram_bytes`) and host random-access-memory (`mem_bytes`)
    ceilings in bytes from explicit arguments or `BITLOCK_*` / `LSI4_*` environment variables.

    Used by:
      - `integrations/lsi4_hf/abi.py:get_runtime_context`
    Calls:
      - `first_env_value`
      - `parse_size_bytes`
    """
    vram_source = vram_max if vram_max is not None else first_env_value(VRAM_MAX_ENV_KEYS)
    mem_explicit = max_memory if max_memory is not None else mem_max
    mem_source = mem_explicit if mem_explicit is not None else first_env_value(MEM_MAX_ENV_KEYS)
    return parse_size_bytes(vram_source), parse_size_bytes(mem_source)


def format_kfd_gfx_target_version(ver: int) -> str | None:
    """
    Map a Linux Kernel Fusion Driver (`KFD`) decimal `gfx_target_version` integer onto its canonical
    AMD `gfx` target string (`120001` -> `"gfx1201"`, `90500` -> `"gfx950"`, `120500` -> `"gfx1250"`),
    matching `engine/src/common/hardware_specs.rs::format_kfd_gfx_target_version` bit-for-bit.

    Used by:
      - `detect_kfd_sysfs_gfx_arch` in this module and unit tests.
    Calls:
      - Pure Python integer division and formatting (`0` external calls).
    """
    if ver <= 0:
        return None
    known_map = {
        120001: "gfx1201",
        120000: "gfx1200",
        90402: "gfx942",
        90500: "gfx950",
        120500: "gfx1250",
        120501: "gfx1251",
    }
    if ver in known_map:
        return known_map[ver]
    major = ver // 10000
    minor = (ver // 100) % 100
    stepping = ver % 100
    if major > 0:
        return f"gfx{major}{minor:x}{stepping:x}"
    return None


def detect_kfd_sysfs_gfx_arch(nodes_root: Path | str | None = None) -> str | None:
    """
    Inspect Linux Kernel Fusion Driver topology nodes (`/sys/class/kfd/kfd/topology/nodes/*/properties`)
    in deterministic sorted order and return the first non-zero GPU `gfx` architecture string, matching
    `engine/src/common/hardware_specs.rs::detect_kfd_sysfs_gfx_arch`.

    Used by:
      - `detect_host_gpu_arch` in this module.
    Calls:
      - `Path.is_dir`, `Path.iterdir`, `Path.read_text`, `format_kfd_gfx_target_version`
    """
    sysfs_nodes = (
        Path(nodes_root)
        if nodes_root is not None
        else Path("/sys/class/kfd/kfd/topology/nodes")
    )
    if not sysfs_nodes.is_dir():
        return None
    try:
        entries = sorted(sysfs_nodes.iterdir(), key=lambda p: p.name)
    except OSError:
        return None
    for entry in entries:
        prop_path = entry / "properties"
        try:
            txt = prop_path.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in txt.splitlines():
            if line.startswith("gfx_target_version "):
                rest = line[len("gfx_target_version ") :].strip()
                try:
                    ver = int(rest)
                except ValueError:
                    continue
                arch = format_kfd_gfx_target_version(ver)
                if arch is not None:
                    return arch
    return None


def detect_host_gpu_arch() -> str | None:
    """
    Detect the active target GPU/accelerator architecture, checking explicit `BITLOCK_TARGET_ARCH`
    and `LSI4_TARGET_ARCH` environment overrides first before scanning Linux KFD sysfs topology nodes,
    matching `engine/src/common/hardware_specs.rs::detect_host_gpu_arch`.

    Used by:
      - `resolve_host_disabled_mask` in this module
      - `scripts/verify_model_equivalence.py:main`
    Calls:
      - `first_env_value`
      - `detect_kfd_sysfs_gfx_arch`
    """
    env_arch = first_env_value(TARGET_ARCH_ENV_KEYS)
    if env_arch is not None and env_arch.lower() != "auto":
        return env_arch
    return detect_kfd_sysfs_gfx_arch()


def arch_has_native_fp4_tensor_cores(arch: str | None) -> bool:
    """
    Return `True` ONLY when `arch` has compiler-verified native `FP4` (`NVFP4` / `E2M1`) Tensor or
    Matrix-Core instructions (`gfx950`, `gfx1250`, `gfx1250-strict`, `gfx1251`, and NVIDIA Blackwell
    `sm_100`/`sm_100a`/`sm_101`/`sm_103`/`sm_120`/`sm_120a`/`sm_121`).

    Returns `False` on `gfx1200`, `gfx1201` (`gfx120x` RDNA 4), `gfx942` (CDNA 3), `cpu`, `vulkan`,
    `None`, and all other architectures so `FP4` (`NVFP4` / `NF4`) output planes default to disabled
    unless explicitly enabled via `--fp4=true` / `--enable-fp4` or `enable.fp4: true` in `bitlock.yaml`.

    Used by:
      - `default_disabled_mask_for_arch` in this module
      - External callers via `lsi4_hf.arch_has_native_fp4_tensor_cores` / `bitlock.arch_has_native_fp4_tensor_cores`
    Calls:
      - Membership check against `NATIVE_FP4_TENSOR_CORE_ARCHES`.
    """
    if not arch:
        return False
    base = str(arch).strip().lower().split(":", 1)[0].strip()
    return base in NATIVE_FP4_TENSOR_CORE_ARCHES


def default_disabled_mask_for_arch(target_arch: str | None) -> int:
    """
    Return the architecture-default disabled data-type bitmask: `0` on compiler-verified native-`FP4`
    Matrix/Tensor-Core architectures (`gfx950`, `gfx1250`/`gfx1251`, Blackwell `sm_100`/`sm_120`) and
    `DISABLE_FP4` (`1 << 0`) on `gfx120x` (`gfx1200`/`gfx1201`), `gfx942`, `cpu`, `vulkan`, `None`,
    and all other architectures, matching `engine/src/common/disable_flags.rs::default_disabled_mask_for_arch`.

    Used by:
      - `resolve_disabled_mask_for_arch` in this module
      - `scripts/verify_model_equivalence.py`
    Calls:
      - `arch_has_native_fp4_tensor_cores`
    """
    return 0 if arch_has_native_fp4_tensor_cores(target_arch) else _DISABLE_FP4_BIT


def normalize_disabled_dtypes_list(
    disabled_dtypes: list[str] | tuple[str, ...] | str | None,
) -> list[str]:
    """
    Normalize a comma-, semicolon-, or whitespace-separated string or sequence of quantization
    data-type names (for example `"fp4,sparse-int4"` or `["fp4", "int8"]`) into a list of stripped
    non-empty strings.

    Used by:
      - `parse_dtypes_csv_mask` in this module
      - `integrations/lsi4_hf/config.py:Lsi4Config.__init__`
      - `integrations/lsi4_vllm/config.py:Lsi4VllmConfig.__init__`
    Calls:
      - Pure Python string splitting and whitespace stripping.
    """
    if disabled_dtypes is None:
        return []
    if isinstance(disabled_dtypes, str):
        normalized_sep = disabled_dtypes.replace(";", ",").replace(" ", ",")
        return [token.strip() for token in normalized_sep.split(",") if token.strip()]
    out: list[str] = []
    for item in disabled_dtypes:
        item_str = str(item).replace(";", ",").replace(" ", ",")
        for token in item_str.split(","):
            cleaned = token.strip()
            if cleaned:
                out.append(cleaned)
    return out


def parse_dtypes_csv_mask(
    dtypes: int | list[str] | tuple[str, ...] | str | None,
    strict: bool = True,
) -> int:
    """
    Convert an integer bitmask, comma/semicolon/whitespace-delimited string, or sequence of data-type
    names into a `9`-bit `DisabledDtypesMask` integer matching Rust `DisabledDtypesMask::from_csv`
    (`strict=True`, raising `ValueError` on unknown tokens) and C-ABI `lsi4_parse_disabled_dtypes`
    (`strict=False`, returning `0` on parse error) bit-for-bit without loading `liblsi4.so`.

    Used by:
      - `resolve_disabled_dtypes_mask`, `resolve_disabled_mask_for_arch`, and
        `resolve_host_disabled_mask` in this module.
    Calls:
      - `normalize_disabled_dtypes_list` and `_DTYPE_TOKEN_TO_MASK` lookup.
    """
    if dtypes is None:
        return 0
    if isinstance(dtypes, int):
        return int(dtypes)
    mask = 0
    for raw_tok in normalize_disabled_dtypes_list(dtypes):
        tok = raw_tok.lower()
        if tok == "none":
            continue
        bit = _DTYPE_TOKEN_TO_MASK.get(tok)
        if bit is None:
            if strict:
                raise ValueError(f"Unknown dtype in disable/enable dtypes: '{raw_tok}'")
            return 0
        mask |= bit
    return mask


def resolve_disabled_dtypes_mask(
    disabled_dtypes_mask: int = 0,
    disabled_dtypes: list[str] | tuple[str, ...] | str | None = None,
) -> int:
    """
    Combine an explicit integer `disabled_dtypes_mask` bitmask with optional named disabled data-type
    tokens via `parse_dtypes_csv_mask(..., strict=False)` (preserving exact C-ABI parity with
    `lsi4_parse_disabled_dtypes` without loading `liblsi4.so`).

    Used by:
      - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer.validate_environment`,
        `Lsi4HfQuantizer._runtime_opts_dict`, `Lsi4Dequantize.convert`)
      - `integrations/lsi4_vllm/config.py` (`Lsi4VllmConfig.__init__`)
    Calls:
      - `parse_dtypes_csv_mask`
    """
    base_mask = int(disabled_dtypes_mask)
    if not disabled_dtypes:
        return base_mask
    return base_mask | parse_dtypes_csv_mask(disabled_dtypes, strict=False)


def resolve_disabled_mask_for_arch(
    target_arch: str | None,
    env_disable: int | list[str] | tuple[str, ...] | str | None = 0,
    env_enable: int | list[str] | tuple[str, ...] | str | None = 0,
    yaml_disable: int | list[str] | tuple[str, ...] | str | None = 0,
    yaml_enable: int | list[str] | tuple[str, ...] | str | None = 0,
    cli_disable: int | list[str] | tuple[str, ...] | str | None = 0,
    cli_enable: int | list[str] | tuple[str, ...] | str | None = 0,
) -> int:
    """
    Resolve the effective disabled data-type bitmask for `target_arch`, applying environment
    (`LSI4_ENABLE_DTYPES` / `LSI4_DISABLE_DTYPES`), YAML (`enable:` / `disable:`), and command-line
    (`--fp4=true` / `--enable-*` / `--disable-*`) overrides in increasing precedence order, matching
    `engine/src/common/disable_flags.rs::resolve_disabled_mask_for_arch` bit-for-bit.

    Exactness: Starts from `default_disabled_mask_for_arch(target_arch)`, then applies `&= ~enable`
    followed by `|= disable` at each precedence tier (`env -> yaml -> cli`) so explicit `--fp4=true`
    or `enable.fp4: true` clears `DISABLE_FP4` to `0` on `gfx1201`, while `--fp4=false` or
    `--disable-fp4` sets `DISABLE_FP4` even on `gfx950` / `gfx1250` / `sm_100`.

    Used by:
      - `resolve_host_disabled_mask` in this module and unit tests.
    Calls:
      - `default_disabled_mask_for_arch`, `parse_dtypes_csv_mask`
    """
    mask = default_disabled_mask_for_arch(target_arch)
    mask &= ~parse_dtypes_csv_mask(env_enable)
    mask |= parse_dtypes_csv_mask(env_disable)
    mask &= ~parse_dtypes_csv_mask(yaml_enable)
    mask |= parse_dtypes_csv_mask(yaml_disable)
    mask &= ~parse_dtypes_csv_mask(cli_enable)
    mask |= parse_dtypes_csv_mask(cli_disable)
    return mask


def resolve_host_disabled_mask(
    yaml_cfg: dict[str, Any] | None = None,
    cli_disable: int | list[str] | tuple[str, ...] | str | None = 0,
    cli_enable: int | list[str] | tuple[str, ...] | str | None = 0,
    target_arch: str | None = None,
) -> int:
    """
    Resolve the effective disabled data-type bitmask on the current host by combining explicit or
    YAML `target_arch` (or live `detect_host_gpu_arch()`), process environment variables
    (`LSI4_ENABLE_DTYPES`/`BITLOCK_ENABLE_DTYPES` and `LSI4_DISABLE_DTYPES`/`BITLOCK_DISABLE_DTYPES`),
    `yaml_cfg` (`enable:` / `disable:`), and command-line enable/disable overrides.

    Used by:
      - `scripts/verify_model_equivalence.py:main`
    Calls:
      - `detect_host_gpu_arch`, `first_env_value`, `resolve_disabled_mask_for_arch`,
        and `integrations/lsi4_hf/yaml_config.py:{collect_disabled_dtypes, collect_enabled_dtypes}`.
    """
    yaml_arch = None
    if yaml_cfg and yaml_cfg.get("target_arch"):
        raw_ya = str(yaml_cfg["target_arch"]).strip()
        if raw_ya and raw_ya.lower() != "auto":
            yaml_arch = raw_ya
    eff_arch = (
        target_arch
        if (target_arch and str(target_arch).strip().lower() != "auto")
        else (yaml_arch if yaml_arch is not None else detect_host_gpu_arch())
    )
    env_disable_csv = first_env_value(DISABLE_DTYPES_ENV_KEYS)
    env_enable_csv = first_env_value(ENABLE_DTYPES_ENV_KEYS)
    yaml_disable_tokens: list[str] = []
    yaml_enable_tokens: list[str] = []
    if yaml_cfg:
        from .yaml_config import collect_disabled_dtypes, collect_enabled_dtypes

        yaml_disable_tokens = collect_disabled_dtypes(yaml_cfg)
        yaml_enable_tokens = collect_enabled_dtypes(yaml_cfg)
    return resolve_disabled_mask_for_arch(
        eff_arch,
        env_disable=env_disable_csv,
        env_enable=env_enable_csv,
        yaml_disable=yaml_disable_tokens,
        yaml_enable=yaml_enable_tokens,
        cli_disable=cli_disable,
        cli_enable=cli_enable,
    )


def validate_accuracy_mode(mode_str: str) -> None:
    """
    Verify that `mode_str` (after case-insensitive whitespace trimming) is one of the accepted
    lossless `SUPPORTED_ACCURACY_MODES`, raising `ValueError` otherwise.

    Used by:
      - `integrations/lsi4_hf/config.py:Lsi4Config.post_init`
      - `integrations/lsi4_vllm/config.py:Lsi4VllmConfig.__init__`
    Calls:
      - Membership check against `SUPPORTED_ACCURACY_MODES`.
    """
    norm = str(mode_str).strip().lower() if mode_str is not None else ""
    if norm not in SUPPORTED_ACCURACY_MODES:
        raise ValueError(f"Unsupported lsi4 accuracy_mode: {mode_str}")


def accuracy_mode_code(mode_str: str) -> int:
    """
    Map a lossless `accuracy_mode` string to its `Lsi4RuntimeOpts.accuracy_mode` integer code:
    `0` for bitwise-strict modes (`"strict"`, `"strict_bitwise"`, `"lossless"`) and `1` for compact
    `0.0`-ULP output-referred dyadic-integer modes (`"compact"` and backward-compatible compact aliases).

    Used by:
      - `integrations/lsi4_hf/config.py` (`Lsi4Config.accuracy_mode_code`)
      - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer`, `Lsi4Dequantize`)
      - `integrations/lsi4_vllm/config.py` (`Lsi4VllmConfig.__init__`)
    Calls:
      - Membership check against `STRICT_ACCURACY_MODES`.
    """
    norm = str(mode_str).strip().lower() if mode_str is not None else "bh7"
    return 0 if norm in STRICT_ACCURACY_MODES else 1


def backend_pref_code(backend_str: str | None) -> int:
    """
    Map an execution-backend name (`"auto"`, `"cpu"`, `"hip"`, `"vulkan"`) to its integer code
    (`0`, `1`, `2`, `3`) matching `Lsi4BackendPref` in `include/lsi4_runtime.h`, defaulting to `0` (`auto`).

    Used by:
      - `integrations/lsi4_hf/abi.py:get_runtime_context`
      - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer`, `Lsi4Dequantize`)
      - `integrations/lsi4_vllm/config.py` (`Lsi4VllmConfig.__init__`)
    Calls:
      - Dictionary lookup on `BACKEND_NAME_TO_CODE`.
    """
    if not backend_str:
        return 0
    return BACKEND_NAME_TO_CODE.get(str(backend_str).strip().lower(), 0)


def apply_runtime_env_defaults(
    max_memory: str = "auto",
    vram_max: str = "auto",
    backend: str = "auto",
    disabled_dtypes: list[str] | None = None,
    enabled_dtypes: list[str] | None = None,
    target_arch: str | None = None,
) -> None:
    """
    Export resolved host-memory, video-memory, backend, target-architecture, enabled-data-type, and
    disabled-data-type settings into `os.environ` (`BITLOCK_*` and `LSI4_*`) so downstream HuggingFace
    autoloaders and `liblsi4.so` contexts inherit consistent runtime budgets and `FP4` overrides.

    Used by:
      - `scripts/run_checkpoint.py:main`
      - `scripts/verify_model_equivalence.py:main`
    Calls:
      - `os.environ.__setitem__`
    """
    os.environ["BITLOCK_MAX_MEMORY"] = max_memory
    os.environ["BITLOCK_MEM_MAX"] = max_memory
    if max_memory != "auto":
        os.environ["LSI4_MAX_MEMORY"] = max_memory
        os.environ["LSI4_MEM_MAX"] = max_memory
    if vram_max:
        os.environ["BITLOCK_VRAM_MAX"] = vram_max
    if backend:
        os.environ["BITLOCK_BACKEND"] = backend
    if target_arch and str(target_arch).strip() and str(target_arch).strip().lower() != "auto":
        arch_clean = str(target_arch).strip()
        os.environ["BITLOCK_TARGET_ARCH"] = arch_clean
        os.environ["LSI4_TARGET_ARCH"] = arch_clean
    if enabled_dtypes:
        csv_enabled = ",".join(enabled_dtypes)
        os.environ["LSI4_ENABLE_DTYPES"] = csv_enabled
        os.environ["BITLOCK_ENABLE_DTYPES"] = csv_enabled
    if disabled_dtypes:
        csv_disabled = ",".join(disabled_dtypes)
        os.environ["LSI4_DISABLE_DTYPES"] = csv_disabled
        os.environ["BITLOCK_DISABLE_DTYPES"] = csv_disabled


__all__ = [
    "BACKEND_ENV_KEYS",
    "BACKEND_NAME_TO_CODE",
    "DISABLE_DTYPES_ENV_KEYS",
    "ENABLE_DTYPES_ENV_KEYS",
    "MEM_MAX_ENV_KEYS",
    "NATIVE_FP4_TENSOR_CORE_ARCHES",
    "STRICT_ACCURACY_MODES",
    "SUPPORTED_ACCURACY_MODES",
    "TARGET_ARCH_ENV_KEYS",
    "VRAM_MAX_ENV_KEYS",
    "accuracy_mode_code",
    "apply_runtime_env_defaults",
    "arch_has_native_fp4_tensor_cores",
    "backend_pref_code",
    "default_disabled_mask_for_arch",
    "detect_host_gpu_arch",
    "detect_kfd_sysfs_gfx_arch",
    "first_env_value",
    "format_kfd_gfx_target_version",
    "normalize_disabled_dtypes_list",
    "parse_dtypes_csv_mask",
    "parse_size_bytes",
    "resolve_auto_or_env",
    "resolve_disabled_dtypes_mask",
    "resolve_disabled_mask_for_arch",
    "resolve_host_disabled_mask",
    "resolve_runtime_memory_budgets",
    "validate_accuracy_mode",
]
