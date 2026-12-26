#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""Generate unified gpu_vulkan/shader_manifest.json indexing all live SPIR-V shaders.

Scans gpu_vulkan/bin/ and every gpu_vulkan/next_gen/*/bin/ folder, excluding
gpu_vulkan/dead_shaders/, validates that every live .spv stem is unique and has
a valid SPIR-V magic word (0x07230203), and writes gpu_vulkan/shader_manifest.json.

Used by: Vulkan runtime shader discovery (`engine/src/backends/vulkan/shader_manifest.rs`).
Calls: Standard library only (`json`, `pathlib`, `struct`, `sys`).
"""

from __future__ import annotations

import json
import pathlib
import struct
import sys

SPIRV_MAGIC = 0x07230203
SCHEMA = "bitlock_shader_manifest_v1"


def classify_family(rel_posix: str) -> str:
    """Derive a plain-English shader family label from a path relative to gpu_vulkan/."""
    parts = rel_posix.split("/")
    if len(parts) >= 3 and parts[0] == "next_gen":
        return parts[1]
    if len(parts) >= 2 and parts[0] == "bin":
        return "legacy_bin"
    return parts[0]


def generate_manifest(gpu_vulkan_root: pathlib.Path) -> dict:
    """Scan all live .spv binaries under gpu_vulkan_root and build the manifest dict."""
    shaders: dict[str, dict] = {}
    duplicates: list[tuple[str, str, str]] = []
    invalid: list[str] = []

    for spv_path in sorted(gpu_vulkan_root.rglob("*.spv")):
        if "dead_shaders" in spv_path.parts:
            continue
        rel_posix = spv_path.relative_to(gpu_vulkan_root).as_posix()
        stem = spv_path.stem
        size_bytes = spv_path.stat().st_size
        if size_bytes < 20 or (size_bytes % 4) != 0:
            invalid.append(f"{rel_posix}: bad length {size_bytes}")
            continue
        with spv_path.open("rb") as fh:
            magic = struct.unpack("<I", fh.read(4))[0]
        if magic != SPIRV_MAGIC:
            invalid.append(f"{rel_posix}: bad SPIR-V magic 0x{magic:08x}")
            continue
        if stem in shaders:
            duplicates.append((stem, shaders[stem]["path"], rel_posix))
            continue
        shaders[stem] = {
            "path": rel_posix,
            "family": classify_family(rel_posix),
            "bytes": size_bytes,
        }

    if invalid:
        raise RuntimeError("Invalid SPIR-V binaries found:\n  " + "\n  ".join(invalid))
    if duplicates:
        lines = [f"{s}: {a} vs {b}" for s, a, b in duplicates]
        raise RuntimeError("Duplicate shader stems found:\n  " + "\n  ".join(lines))

    return {
        "schema": SCHEMA,
        "shader_count": len(shaders),
        "shaders": dict(sorted(shaders.items())),
    }


def main() -> int:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    gpu_vulkan_root = repo_root / "gpu_vulkan"
    out_path = gpu_vulkan_root / "shader_manifest.json"
    manifest = generate_manifest(gpu_vulkan_root)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {out_path} ({manifest['shader_count']} live shaders).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
