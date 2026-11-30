# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Dependency-free parser for the repository-root `bitlock.yaml` configuration file.

Parses top-level scalar keys (`input`, `output`, `max_memory`, `vram_max`, `target_arch`, `mode`,
`format`, `backend`, `rocm_path`), top-level data-type overrides (such as `fp4: true` or
`fp4: false`), nested `enable:` and `disable:` boolean toggles (`fp4`, `int4`, `sparse_int4`,
`dense_int4`, `fp8`, `int8`, `bf16`, `fp16`, `fp32`, `f64`), and inline or block `enable_dtypes` /
`disable_dtypes` lists without requiring PyYAML or external third-party packages.

Chronological execution order in this module:
  1. Valid data-type key table (`_DTYPE_TOGGLE_KEYS`), line-level comment stripping
     (`_strip_yaml_comment`), quote removal (`_unquote`), and boolean parsing (`_parse_yaml_bool`).
  2. Full file/string parsing (`parse_bitlock_yaml_str`, `load_bitlock_yaml`) producing a normalized
     Python dictionary matching `engine/src/cli/yaml_config.rs` (`false` inside `disable:` and
     `enable:` sections remains neutral; only `true` activates that bit).
  3. Disabled and enabled data-type flag aggregation (`collect_disabled_dtypes`,
     `collect_enabled_dtypes`) merging section booleans, list items, and optional command-line CSVs.

Used by:
  - `scripts/run_checkpoint.py` (`main`, plus re-export `load_bitlock_yaml`)
  - `integrations/lsi4_hf/options.py` (`resolve_host_disabled_mask`)
  - `integrations/lsi4_hf/__init__.py` and `integrations/bitlock/__init__.py` (public re-exports)
Calls:
  - Standard library `pathlib.Path.read_text` and pure Python string parsing (`0` external dependencies).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Canonical data-type toggle keys accepted inside `disable:`, `enable:`, and top-level `<dtype>: bool`
# entries (`fp64` normalizes to `f64` to match `engine/src/cli/yaml_config.rs`).
_DTYPE_TOGGLE_KEYS: frozenset[str] = frozenset(
    {
        "fp4",
        "int4",
        "sparse_int4",
        "dense_int4",
        "fp8",
        "int8",
        "bf16",
        "fp16",
        "fp32",
        "f64",
        "fp64",
    }
)


def _strip_yaml_comment(line: str) -> str:
    """
    Remove trailing `# ...` comments from a single YAML line while preserving `#` characters
    enclosed inside single-quoted or double-quoted string literals.

    Used by:
      - `parse_bitlock_yaml_str` in this module.
    Calls:
      - Character-by-character quote-state scan (`0` external calls).
    """
    in_single_quote = False
    in_double_quote = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double_quote:
            in_single_quote = not in_single_quote
        elif ch == '"' and not in_single_quote:
            in_double_quote = not in_double_quote
        elif ch == "#" and not in_single_quote and not in_double_quote:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _unquote(val: str) -> str:
    """
    Strip leading and trailing whitespace and remove matching outer single or double quotes.

    Used by:
      - `parse_bitlock_yaml_str` in this module.
    Calls:
      - Pure Python string slicing.
    """
    stripped = val.strip()
    if len(stripped) >= 2 and (
        (stripped[0] == '"' and stripped[-1] == '"')
        or (stripped[0] == "'" and stripped[-1] == "'")
    ):
        return stripped[1:-1]
    return stripped


def _parse_yaml_bool(raw: str, line_no: int) -> bool:
    """
    Parse a YAML boolean literal (`true`/`yes`/`on`/`1` vs `false`/`no`/`off`/`0`), raising
    `ValueError` on invalid boolean text to match `engine/src/cli/yaml_config.rs::parse_bool`.

    Used by:
      - `parse_bitlock_yaml_str` in this module.
    Calls:
      - Pure Python lowercase string matching.
    """
    norm = _unquote(raw).lower()
    if norm in ("true", "yes", "on", "1"):
        return True
    if norm in ("false", "no", "off", "0"):
        return False
    raise ValueError(f"line {line_no}: invalid boolean '{raw.strip()}' in config YAML")


def parse_bitlock_yaml_str(content: str) -> dict[str, Any]:
    """
    Parse a UTF-8 `bitlock.yaml` document string into a normalized dictionary containing scalar keys
    (`input`, `output`, `max_memory`, `vram_max`, `target_arch`, `mode`, `format`, `backend`,
    `rocm_path`), `disable` and `enable` boolean dictionaries, `disable_dtypes` and `enable_dtypes`
    string lists, and `serve` settings.

    Precedence & neutrality rules (matching `engine/src/cli/yaml_config.rs` verbatim):
      - Inside `disable:` and `enable:` sections, `false` is neutral (`setdefault(..., False)`) and
        never overwrites an active `True` bit; only `true` activates that disable or enable bit.
      - At top level, `<dtype>: true` (for example `fp4: true`) sets `cfg["enable"][dtype] = True`,
        while `<dtype>: false` (for example `fp4: false`) sets `cfg["disable"][dtype] = True`.

    Used by:
      - `load_bitlock_yaml` in this module and unit tests.
    Calls:
      - `_strip_yaml_comment`, `_unquote`, `_parse_yaml_bool`
    """
    cfg: dict[str, Any] = {
        "disable": {},
        "disable_dtypes": [],
        "enable": {},
        "enable_dtypes": [],
    }
    section: str | None = None
    section_indent = 0

    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        clean = _strip_yaml_comment(raw_line)
        trimmed = clean.strip()
        if not trimmed:
            continue

        indent = len(clean) - len(clean.lstrip())
        if indent <= section_indent and not trimmed.startswith("-"):
            section = None

        if trimmed.startswith("-") and section in ("disable_dtypes", "enable_dtypes"):
            item = _unquote(trimmed[1:])
            if item:
                cfg[section].append(item)
            continue

        if ":" not in trimmed:
            continue

        raw_key, raw_val = trimmed.split(":", 1)
        key = raw_key.strip().lower().replace("-", "_")
        val = raw_val.strip()

        if section in ("disable", "enable") and indent > section_indent:
            if key not in _DTYPE_TOGGLE_KEYS:
                raise ValueError(f"line {line_no}: unknown {section} key '{key}'")
            norm_key = "f64" if key == "fp64" else key
            is_on = _parse_yaml_bool(val, line_no)
            if is_on:
                cfg[section][norm_key] = True
            else:
                cfg[section].setdefault(norm_key, False)
            continue

        if section == "serve" and indent > section_indent:
            cfg.setdefault("serve", {})[key] = _unquote(val)
            continue

        if section is not None and indent > section_indent:
            continue

        if not val and key in ("disable", "enable", "serve", "disable_dtypes", "enable_dtypes"):
            section = key
            section_indent = indent
            continue

        if key in ("disable_dtypes", "enable_dtypes"):
            inner = val[1:-1] if (val.startswith("[") and val.endswith("]")) else val
            cfg[key].extend(_unquote(token) for token in inner.split(",") if _unquote(token))
        elif key in _DTYPE_TOGGLE_KEYS:
            norm_key = "f64" if key == "fp64" else key
            is_on = _parse_yaml_bool(val, line_no)
            if is_on:
                cfg["enable"][norm_key] = True
            else:
                cfg["disable"][norm_key] = True
        elif key in ("target_arch", "arch"):
            cfg["target_arch"] = _unquote(val)
        else:
            cfg[key] = _unquote(val)

    return cfg


def load_bitlock_yaml(path: Path | str) -> dict[str, Any]:
    """
    Read and parse a `bitlock.yaml` file on disk into a normalized configuration dictionary.

    Hyphens in YAML keys are normalized to underscores so `max-memory` and `max_memory` map
    uniformly to `cfg["max_memory"]`, matching `engine/src/cli/yaml_config.rs`.

    Used by:
      - `scripts/run_checkpoint.py:main`
      - External Python callers via `bitlock.load_bitlock_yaml` / `lsi4_hf.load_bitlock_yaml`
    Calls:
      - `Path.read_text`
      - `parse_bitlock_yaml_str`
    """
    yaml_path = Path(path)
    return parse_bitlock_yaml_str(yaml_path.read_text(encoding="utf-8"))


def collect_disabled_dtypes(
    yaml_cfg: dict[str, Any] | None = None,
    cli_disable_csv: str | None = None,
) -> list[str]:
    """
    Merge active `disable:` boolean entries (`True` only; `False` is neutral; underscores such as
    `sparse_int4` normalize to `sparse-int4`), `disable_dtypes` list items from `yaml_cfg`, and
    comma-separated command-line `--disable-dtypes` tokens into a deduplicated ordered list.

    Used by:
      - `scripts/run_checkpoint.py:main`
      - `integrations/lsi4_hf/options.py:resolve_host_disabled_mask`
    Calls:
      - Pure Python dictionary and string iteration.
    """
    disabled_list: list[str] = []
    if yaml_cfg:
        for key, enabled in (yaml_cfg.get("disable") or {}).items():
            if enabled:
                canonical = str(key).replace("_", "-")
                if canonical not in disabled_list:
                    disabled_list.append(canonical)
        for token in yaml_cfg.get("disable_dtypes") or []:
            cleaned = str(token).strip().lower().replace("_", "-")
            if cleaned and cleaned not in disabled_list:
                disabled_list.append(cleaned)
    if cli_disable_csv:
        for token in cli_disable_csv.split(","):
            cleaned = token.strip().lower().replace("_", "-")
            if cleaned and cleaned not in disabled_list:
                disabled_list.append(cleaned)
    return disabled_list


def collect_enabled_dtypes(
    yaml_cfg: dict[str, Any] | None = None,
    cli_enable_csv: str | None = None,
    cli_fp4: bool | str | None = None,
) -> list[str]:
    """
    Merge active `enable:` boolean entries (`True` only; `False` is neutral; underscores such as
    `sparse_int4` normalize to `sparse-int4`), `enable_dtypes` list items from `yaml_cfg`,
    comma-separated command-line `--enable-dtypes` tokens, and optional `cli_fp4` (`--fp4` /
    `--enable-fp4` `NVFP4` override) into a deduplicated ordered list.

    Used by:
      - `scripts/run_checkpoint.py:main`
      - `integrations/lsi4_hf/options.py:resolve_host_disabled_mask`
      - External Python callers overriding architecture-default `DISABLE_FP4` (`enable.fp4: true`).
    Calls:
      - Pure Python dictionary and string iteration.
    """
    enabled_list: list[str] = []
    if yaml_cfg:
        for key, enabled in (yaml_cfg.get("enable") or {}).items():
            if enabled:
                canonical = str(key).replace("_", "-")
                if canonical not in enabled_list:
                    enabled_list.append(canonical)
        for token in yaml_cfg.get("enable_dtypes") or []:
            cleaned = str(token).strip().lower().replace("_", "-")
            if cleaned and cleaned not in enabled_list:
                enabled_list.append(cleaned)
    if cli_enable_csv:
        for token in cli_enable_csv.split(","):
            cleaned = token.strip().lower().replace("_", "-")
            if cleaned and cleaned not in enabled_list:
                enabled_list.append(cleaned)
    if cli_fp4 is True or (
        isinstance(cli_fp4, str) and cli_fp4.strip().lower() in ("true", "1", "yes", "on")
    ):
        if "fp4" not in enabled_list:
            enabled_list.append("fp4")
    elif cli_fp4 is False or (
        isinstance(cli_fp4, str) and cli_fp4.strip().lower() in ("false", "0", "no", "off")
    ):
        enabled_list = [tok for tok in enabled_list if tok != "fp4"]
    return enabled_list


__all__ = [
    "collect_disabled_dtypes",
    "collect_enabled_dtypes",
    "load_bitlock_yaml",
    "parse_bitlock_yaml_str",
]
