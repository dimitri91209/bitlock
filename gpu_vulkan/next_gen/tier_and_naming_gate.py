#!/usr/bin/env python3
"""Shared DRY Mechanical Gate for Layout-A shader organization, naming, SPIR-V tier capabilities,
stale .spv hygiene, and banned preprocessor branching across all 7 gpu_vulkan/next_gen/ dtype families.

Used by:
  - gpu_vulkan/next_gen/build_and_audit.py (bf16)
  - gpu_vulkan/next_gen/{fp16,fp32,fp8,int8,gptq_int4,nvfp4}/build_and_audit.py
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True

VALID_DTYPES = frozenset({"bf16", "fp16", "fp32", "fp8", "int8", "gptq_int4", "nvfp4"})
VALID_TIERS = frozenset({"tier_a_coopmat", "tier_b_sdot", "tier_c_core13"})
VALID_ROLES = frozenset({
    "gemv",
    "gemm",
    "moe",
    "epilogue",
    "stage_a",
    "lmhead",
    "embed",
    "speculative",
    "vision",
    "qwen4",
    "qwen4_qsa",
})

BANNED_FILENAME_SUBSTRINGS = (
    "8p2",
    "_o1",
    "_s8_",
    "core3",
    "_swar",
    "_mad",
    "_lb",
    "_hc_",
    "_wave32",
)
BANNED_FILENAME_REGEXES = (
    re.compile(r"(?:^|_)ple_"),
    re.compile(r"(?:^|_)s8(?:\.comp|_|$)"),
)

OP_CAP_COOP_RE = re.compile(r"^\s*OpCapability\s+CooperativeMatrixKHR\b", re.MULTILINE)
OP_CAP_DOT_RE = re.compile(r"^\s*OpCapability\s+DotProduct\b", re.MULTILINE)
OP_SPEC_ID_RE = re.compile(r"^\s*OpDecorate\s+%\S+\s+SpecId\s+(\d+)\b", re.MULTILINE)

# Universal 5 dynamically probed INT8_PRIORITY cooperative matrix shapes (Core Rule 16).
INT8_PRIORITY_COOPMAT_SHAPES = (
    (16, 16, 32),
    (16, 16, 16),
    (8, 16, 32),
    (8, 8, 32),
    (8, 16, 16),
)
TIER_A_SUBGROUP_SIZES = (16, 32, 64)
TIER_BC_SUBGROUP_SIZES = (8, 16, 32, 64)

BANNED_PREPROC_BRANCH_RE = re.compile(
    r"^\s*#\s*(?:if|ifdef|ifndef|elif)\b.*\b(?:SPEC_LOCAL_SIZE_X|SPEC_SG_SIZE|BITLOCK_VK_LOCAL_SIZE_X)\b",
    re.MULTILINE,
)

# Zero-LUT Mechanical Gate (Core Rule 1 & gpu_vulkan/AGENTS.md §3):
# Bans memory/LDS/VRAM/const-array lookup tables in active GPU shaders while explicitly
# allowing single-instruction pure-ALU in-register u32 constant bit-shifts.
_GLSL_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_GLSL_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
BANNED_CONST_ARRAY_RE = re.compile(
    r"\bconst\s+[A-Za-z0-9_]+\s*(?:\[\s*\d*\s*\]\s+[A-Za-z0-9_]+|[A-Za-z0-9_]+\s*\[)"
)
BANNED_ARRAY_CTOR_RE = re.compile(
    r"\b(?:u?int|float|i?vec[234]|uvec[234]|int8_t|uint8_t|int16_t|uint16_t)\s*\[\s*\d*\s*\]\s*\("
)
BANNED_BRACE_ARRAY_INIT_RE = re.compile(r"\[\s*\d*\s*\]\s*=\s*\{")
BANNED_SHARED_LUT_DECL_RE = re.compile(
    r"\bshared\s+[A-Za-z0-9_]+\s*"
    r"(?:\[\s*\d+\s*\]\s+[A-Za-z0-9_]*(?:lut|lookup_table|pdep_tbl|pdep_table)[A-Za-z0-9_]*"
    r"|[A-Za-z0-9_]*(?:lut|lookup_table|pdep_tbl|pdep_table)[A-Za-z0-9_]*\s*\[)",
    re.IGNORECASE,
)
BANNED_LUT_SYMBOL_RE = re.compile(
    r"\b(?:SHARED_PDEP_LUT_BASE|init_subtractive_pdep4_1bit_lut|"
    r"decode_subtractive_low_diff_quad_pdep_lut|"
    r"decode_subtractive_half_tile_quad_swar_to_lds_pdep_lut|"
    r"use_pdep_lut|pdep_lut_base|pdep4_1bit_lut)\b"
)
SPIRV_ARRAY_TYPE_RE = re.compile(r"^\s*(%\S+)\s*=\s*OpTypeArray\b", re.MULTILINE)
SPIRV_CONST_COMPOSITE_RE = re.compile(
    r"^\s*(%\S+)\s*=\s*OpConstantComposite\s+(%\S+)\b", re.MULTILINE
)
SPIRV_PTR_TYPE_RE = re.compile(
    r"^\s*(%\S+)\s*=\s*OpTypePointer\s+(Private|UniformConstant)\s+(%\S+)\b",
    re.MULTILINE,
)
SPIRV_GLOBAL_VAR_RE = re.compile(
    r"^\s*(%\S+)\s*=\s*OpVariable\s+(%\S+)\s+(Private|UniformConstant)\b",
    re.MULTILINE,
)
_SCANNED_INCLUDE_DIRS: set[Path] = set()


def _strip_glsl_comments(text: str) -> str:
    return _GLSL_LINE_COMMENT_RE.sub("", _GLSL_BLOCK_COMMENT_RE.sub("", text))


def validate_zero_lut_source(file_path: str | os.PathLike[str]) -> None:
    """Enforce the mandatory 0-LUT policy on a GLSL shader or header source file.

    Bans GLSL const arrays, array constructor/brace LUT initializers, shared LUT declarations,
    and legacy PDEP4 LUT symbols. Single-instruction in-register u32 constant bit-shifts
    (e.g., 0xE994A550u >> ..., 0xC8643210u >> ...) are pure ALU and explicitly allowed.
    """
    p = Path(file_path)
    if not p.is_file():
        return
    stripped = _strip_glsl_comments(p.read_text(encoding="utf-8"))
    for label, pat in (
        ("banned GLSL const-array LUT declaration", BANNED_CONST_ARRAY_RE),
        ("banned GLSL array-constructor LUT literal", BANNED_ARRAY_CTOR_RE),
        ("banned GLSL brace-initialized array LUT", BANNED_BRACE_ARRAY_INIT_RE),
        ("banned shared-memory LUT array declaration", BANNED_SHARED_LUT_DECL_RE),
        ("banned PDEP4 LUT symbol", BANNED_LUT_SYMBOL_RE),
    ):
        m = pat.search(stripped)
        assert m is None, (
            f"{p}: Zero-LUT policy violation ({label}): {m.group(0).strip()!r}"
        )


def validate_zero_lut_spirv(dtype: str, rel_path: str, spirv_asm: str) -> None:
    """Enforce the mandatory 0-LUT policy on disassembled SPIR-V (0 array LUTs)."""
    array_types = set(SPIRV_ARRAY_TYPE_RE.findall(spirv_asm))
    if not array_types:
        return
    for const_id, ty_id in SPIRV_CONST_COMPOSITE_RE.findall(spirv_asm):
        assert ty_id not in array_types, (
            f"{dtype}/{rel_path}: Zero-LUT SPIR-V violation: {const_id} = OpConstantComposite "
            f"of OpTypeArray {ty_id} (const-array LUT banned)"
        )
    ptr_to_arr = {
        ptr_id: (storage_cls, pointee_ty)
        for ptr_id, storage_cls, pointee_ty in SPIRV_PTR_TYPE_RE.findall(spirv_asm)
        if pointee_ty in array_types
    }
    for var_id, ptr_id, storage_cls in SPIRV_GLOBAL_VAR_RE.findall(spirv_asm):
        assert ptr_id not in ptr_to_arr, (
            f"{dtype}/{rel_path}: Zero-LUT SPIR-V violation: {var_id} = OpVariable "
            f"({storage_cls}) of OpTypeArray via {ptr_id} (const/global array LUT banned)"
        )


def scan_zero_lut_tree(root_dir: str | os.PathLike[str]) -> None:
    """Scan all .comp and .glsl files under root_dir for Zero-LUT policy violations."""
    root = Path(root_dir)
    if not root.is_dir():
        return
    for dirpath, _, filenames in os.walk(root):
        for fn in sorted(filenames):
            if fn.endswith((".comp", ".glsl")):
                validate_zero_lut_source(Path(dirpath) / fn)


def validate_layout_a_path_and_name(dtype: str, rel_path: str, use_coop: bool) -> None:
    """Validate that a shader relative path conforms to Layout A (<tier>/<role>/<filename>) and naming rules."""
    assert dtype in VALID_DTYPES, f"Unknown next_gen dtype: {dtype!r}"
    norm = rel_path.replace("\\", "/")
    parts = norm.split("/")
    assert len(parts) == 3, (
        f"{dtype}/{norm}: Layout A requires exactly 3 path components "
        f"<tier_dir>/<role_dir>/<filename>, got {len(parts)}"
    )
    tier_dir, role_dir, filename = parts

    assert tier_dir in VALID_TIERS, f"{dtype}/{norm}: invalid tier dir {tier_dir!r}"
    assert role_dir in VALID_ROLES, f"{dtype}/{norm}: invalid role dir {role_dir!r}"
    assert filename.endswith(".comp"), f"{dtype}/{norm}: filename must end with .comp"

    if tier_dir == "tier_a_coopmat":
        assert filename.endswith("_coop.comp"), (
            f"{dtype}/{norm}: tier_a_coopmat shader must end with '_coop.comp'"
        )
        assert use_coop is True, (
            f"{dtype}/{norm}: tier_a_coopmat shader must have use_coop=True"
        )
    elif tier_dir == "tier_b_sdot":
        assert filename.endswith("_sdot.comp"), (
            f"{dtype}/{norm}: tier_b_sdot shader must end with '_sdot.comp'"
        )
        assert use_coop is False, (
            f"{dtype}/{norm}: tier_b_sdot shader must have use_coop=False"
        )
    elif tier_dir == "tier_c_core13":
        assert filename.endswith("_core13.comp"), (
            f"{dtype}/{norm}: tier_c_core13 shader must end with '_core13.comp'"
        )
        assert use_coop is False, (
            f"{dtype}/{norm}: tier_c_core13 shader must have use_coop=False"
        )

    allowed_prefixes = [f"{role_dir}_{dtype}_"]
    if dtype == "int8":
        allowed_prefixes.append(f"{role_dir}_u8_")
    elif dtype == "bf16":
        # Core Rule 2: canonical cross-dtype prefill Stage A & MoE alignment shaders housed under bf16/
        # (shared -I bf16/include across all 7 dtypes with 0 edits to locked build_and_audit.py).
        if role_dir == "stage_a":
            allowed_prefixes.append("stage_a_prefill_")
        elif role_dir == "moe":
            allowed_prefixes.append("moe_align_tiles_")
    assert any(filename.startswith(prefix) for prefix in allowed_prefixes), (
        f"{dtype}/{norm}: filename must start with one of {allowed_prefixes}"
    )

    for token in BANNED_FILENAME_SUBSTRINGS:
        assert token not in filename, (
            f"{dtype}/{norm}: filename contains banned shorthand token {token!r}"
        )
    for pat in BANNED_FILENAME_REGEXES:
        assert pat.search(filename) is None, (
            f"{dtype}/{norm}: filename matches banned shorthand pattern {pat.pattern!r}"
        )

    next_gen_root = Path(__file__).resolve().parent
    src_path = next_gen_root / dtype / norm
    if src_path.is_file():
        validate_zero_lut_source(src_path)
    inc_dir = (next_gen_root / dtype / "include").resolve()
    if inc_dir.is_dir() and inc_dir not in _SCANNED_INCLUDE_DIRS:
        scan_zero_lut_tree(inc_dir)
        _SCANNED_INCLUDE_DIRS.add(inc_dir)


def validate_universal_spec_const_matrix(
    dtype: str,
    rel_path: str,
    spv_path: str | os.PathLike[str],
    use_coop: bool,
    spirv_asm: str | None = None,
) -> None:
    """Statically validate SPIR-V across all 5 INT8_PRIORITY CoopMat shapes x SG{16,32,64} (Tier A)
    or SG{8,16,32,64} (Tier B/C) via `spirv-opt --freeze-spec-const` + `spirv-val` (Core Rule 16).
    """
    spv = Path(spv_path)
    if not spv.is_file():
        return
    spec_ids: set[int] | None = None
    if spirv_asm is not None:
        spec_ids = {int(s) for s in OP_SPEC_ID_RE.findall(spirv_asm)}
        if use_coop:
            missing_ids = sorted({0, 1, 2, 5} - spec_ids)
            assert not missing_ids, (
                f"{dtype}/{rel_path}: Tier A CoopMat shader missing dynamic SpecId(s) {missing_ids} "
                f"(Core Rule 16 requires SpecId 0..2 & 5 across all 5 INT8_PRIORITY shapes)"
            )
        else:
            assert 5 in spec_ids, (
                f"{dtype}/{rel_path}: shader missing LocalSizeId SpecId 5 (Core Rule 16)"
            )

    spv_bytes = spv.read_bytes()
    norm = rel_path.replace("\\", "/")
    tier_dir = norm.split("/")[0]
    if use_coop:
        configs = [
            (cm_m, cm_n, cm_k, sg, 3)
            for (cm_m, cm_n, cm_k) in INT8_PRIORITY_COOPMAT_SHAPES
            for sg in TIER_A_SUBGROUP_SIZES
        ]
    else:
        storage_flags = 2 if tier_dir == "tier_b_sdot" else 0
        configs = [(16, 16, 16, sg, storage_flags) for sg in TIER_BC_SUBGROUP_SIZES]

    def _check_one(cfg: tuple[int, int, int, int, int]) -> None:
        cm_m, cm_n, cm_k, sg, sflags = cfg
        id_vals = ((0, cm_m), (1, cm_n), (2, cm_k), (3, sg), (4, sflags))
        if spec_ids is not None:
            id_vals = tuple((k, v) for k, v in id_vals if k in spec_ids)
        spec_arg = " ".join(f"{k}:{v}" for k, v in id_vals)
        opt_cmd = ["spirv-opt"]
        if spec_arg:
            opt_cmd.append(f"--set-spec-const-default-value={spec_arg}")
        opt_cmd.extend(["--freeze-spec-const", "-", "-o", "-"])
        opt = subprocess.run(
            opt_cmd,
            input=spv_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert opt.returncode == 0, (
            f"{dtype}/{rel_path}: spirv-opt --freeze-spec-const failed for "
            f"shape=({cm_m},{cm_n},{cm_k}) SG={sg}:\n{opt.stderr.decode('utf-8', errors='replace')}"
        )
        val = subprocess.run(
            ["spirv-val", "--target-env", "vulkan1.3", "-"],
            input=opt.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert val.returncode == 0, (
            f"{dtype}/{rel_path}: spirv-val failed for frozen shape=({cm_m},{cm_n},{cm_k}) SG={sg}:\n"
            f"{val.stderr.decode('utf-8', errors='replace')}"
        )

    workers = min(len(configs), 8)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_check_one, configs))
    else:
        for cfg in configs:
            _check_one(cfg)


def validate_spirv_tier_capabilities(
    dtype: str, rel_path: str, spirv_asm: str, use_coop: bool
) -> None:
    """Verify emitted SPIR-V OpCapability lines match the shader's Layout-A tier directory and use_coop flag."""
    norm = rel_path.replace("\\", "/")
    tier_dir = norm.split("/")[0]
    has_coop = OP_CAP_COOP_RE.search(spirv_asm) is not None
    has_dot = OP_CAP_DOT_RE.search(spirv_asm) is not None

    if tier_dir == "tier_a_coopmat":
        assert has_coop and use_coop is True, (
            f"{dtype}/{norm}: tier_a_coopmat requires OpCapability CooperativeMatrixKHR "
            f"(has_coop={has_coop}, use_coop={use_coop})"
        )
    elif tier_dir == "tier_b_sdot":
        assert (not has_coop) and has_dot and use_coop is False, (
            f"{dtype}/{norm}: tier_b_sdot requires OpCapability DotProduct and 0 CooperativeMatrixKHR "
            f"(has_coop={has_coop}, has_dot={has_dot}, use_coop={use_coop})"
        )
    elif tier_dir == "tier_c_core13":
        assert (not has_coop) and (not has_dot) and use_coop is False, (
            f"{dtype}/{norm}: tier_c_core13 forbids CooperativeMatrixKHR and DotProduct "
            f"(has_coop={has_coop}, has_dot={has_dot}, use_coop={use_coop})"
        )
    else:
        raise AssertionError(f"{dtype}/{norm}: invalid tier_dir {tier_dir!r}")

    validate_zero_lut_spirv(dtype, norm, spirv_asm)
    if os.environ.get("BITLOCK_SKIP_SPEC_MATRIX_GATE") != "1":
        spv_path = Path(__file__).resolve().parent / dtype / "bin" / (Path(norm).stem + ".spv")
        validate_universal_spec_const_matrix(dtype, norm, spv_path, use_coop, spirv_asm=spirv_asm)


def check_no_stale_spv_in_bin(bin_dir: str | os.PathLike[str], expected_stems: list[str] | set[str]) -> None:
    """Verify bin_dir contains exactly the expected .spv stems (0 stale/orphan binaries)."""
    bin_path = Path(bin_dir)
    actual_stems = {p.stem for p in bin_path.glob("*.spv")} if bin_path.is_dir() else set()
    expected = set(expected_stems)
    stale = sorted(actual_stems - expected)
    missing = sorted(expected - actual_stems)
    assert not stale, f"{bin_path}: stale .spv files found: {stale}"
    assert not missing, f"{bin_path}: missing expected .spv files: {missing}"


def validate_universal_subgroup_audit_sizes(
    dtype: str, rel_path: str, sg_sizes: tuple[int, ...] | list[int], use_coop: bool
) -> None:
    """Mechanically ban (32,)-only shaders (Core Rule 16): require universal multi-S audit coverage."""
    actual = set(sg_sizes)
    required = {16, 32, 64} if use_coop else {8, 16, 32, 64}
    missing = sorted(required - actual)
    assert not missing, (
        f"{dtype}/{rel_path}: non-universal audit_sg_sizes={tuple(sg_sizes)} "
        f"(use_coop={use_coop} requires at least {tuple(sorted(required))}, missing {missing})"
    )


def scan_banned_preprocessor_branching(root_dir: str | os.PathLike[str]) -> None:
    """Enforce Core Rule 16: ban #if/#ifdef/#ifndef/#elif on SPEC_LOCAL_SIZE_X/SPEC_SG_SIZE/BITLOCK_VK_LOCAL_SIZE_X."""
    root = Path(root_dir)
    for dirpath, _, filenames in os.walk(root):
        for fn in sorted(filenames):
            if not fn.endswith((".comp", ".glsl")):
                continue
            if fn == "common_types.glsl":
                continue
            full = Path(dirpath) / fn
            text = full.read_text(encoding="utf-8")
            m = BANNED_PREPROC_BRANCH_RE.search(text)
            assert m is None, (
                f"{full}: banned preprocessor workgroup/subgroup branching (Core Rule 16): {m.group(0).strip()!r}"
            )
            validate_zero_lut_source(full)
