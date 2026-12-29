#!/usr/bin/env python3
"""L0 Build & Audit Gate for gpu_vulkan/next_gen/int8/ (Vulkan 1.3+ / SPIR-V 1.6 / RADV gfx1201).

Compiles all next-gen INT8 Format 7 (Int8Centered7BitSwarTile / Split-Draft INT8) shaders into
gpu_vulkan/next_gen/int8/bin/*.spv, validates with spirv-val, audits SPIR-V disassembly
(0 OpTypeFloat, 0 OpUDiv/OpUMod/OpFDiv/Fma, 0 OpCapability Int64, LocalSizeId present,
0 banned shorthand/ABI tokens), and verifies Mesa RADV gfx1201 pipeline creation via
gpu_vulkan/next_gen/build_and_audit.py --child (0 spills, LDS <= 16,384 B,
Pre-Sched VGPRs <= 48/72, ISA < 24 KB).
"""
from concurrent.futures import ThreadPoolExecutor
import os
import re
import subprocess
import sys

sys.dont_write_bytecode = True

INT8_ROOT = os.path.dirname(os.path.abspath(__file__))
NEXT_GEN_ROOT = os.path.dirname(INT8_ROOT)
BF16_INC_DIR = os.path.join(NEXT_GEN_ROOT, "bf16", "include")
INT8_INC_DIR = os.path.join(INT8_ROOT, "include")
INT8_BIN_DIR = os.path.join(INT8_ROOT, "bin")
PARENT_AUDIT = os.path.join(NEXT_GEN_ROOT, "build_and_audit.py")
if NEXT_GEN_ROOT not in sys.path:
    sys.path.insert(0, NEXT_GEN_ROOT)
from tier_and_naming_gate import (
    check_no_stale_spv_in_bin,
    scan_banned_preprocessor_branching,
    validate_layout_a_path_and_name,
    validate_spirv_tier_capabilities,
    validate_universal_subgroup_audit_sizes,
)

LAYOUT_BINDINGS = {"A": 4, "B": 6, "C": 3, "D": 5, "E": 7}

INT8_SHADERS = [
    ("tier_b_sdot/gemv/gemv_int8_split_exact_n1_sdot.comp",                                "E", 128, (8, 16, 32, 64), False, False, 64, 24576),
    ("tier_b_sdot/gemv/gemv_int8_split_draft_n1_sdot.comp",                                "B", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/gemv/gemv_int8_split_draft_n1_core13.comp",                            "B", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_a_coopmat/gemm/gemm_int8_split_draft_dual_window_verify_coop.comp",             "B", 256, (16, 32, 64),    True,  False, 72, 24576),
    ("tier_a_coopmat/gemm/gemm_int8_split_draft_n16_verify_coop.comp",                     "B", 256, (16, 32, 64),    True,  False, 72, 24576),
    ("tier_b_sdot/gemm/gemm_int8_split_draft_verify_sdot.comp",                            "B", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/gemm/gemm_int8_split_draft_verify_core13.comp",                        "B", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/epilogue/epilogue_int8_splitk_scale_rne_core13.comp",                  "B",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/epilogue/epilogue_int8_nonfinite_ieee754_core13.comp",                 "B",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_a_coopmat/moe/moe_int8_gemm_3d_split_draft_dual_window_coop.comp",              "E", 256, (16, 32, 64),    True,  False, 72, 24576),
    ("tier_b_sdot/moe/moe_int8_gemm_3d_split_draft_sdot.comp",                             "E", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/moe/moe_int8_gemm_3d_split_draft_core13.comp",                         "E", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_b_sdot/moe/moe_int8_gemv_3d_exact_n1_sdot.comp",                                "E", 128, (8, 16, 32, 64), False, False, 64, 24576),
    ("tier_b_sdot/moe/moe_int8_gemv_3d_draft_n1_sdot.comp",                                "B", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/gemv/gemv_int8_passthrough_core13.comp",                               "B", 256, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/gemv/gemv_u8_passthrough_core13.comp",                                 "B", 256, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_a_coopmat/gemm/gemm_int8_passthrough_coop.comp",                                "B", 256, (16, 32, 64),    True,  False, 72, 24576),
    ("tier_c_core13/moe/moe_int8_gemm_3d_passthrough_core13.comp",                         "E", 256, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/epilogue/epilogue_int8_kulisch_cold_moe_passthrough_core13.comp",      "E",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/epilogue/epilogue_int8_kulisch_cold_passthrough_core13.comp",          "B",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/epilogue/epilogue_u8_kulisch_cold_passthrough_core13.comp",            "B",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/epilogue/epilogue_int8_kulisch_cold_split_draft_core13.comp",          "E",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/epilogue/epilogue_int8_kulisch_cold_moe_split_draft_core13.comp",      "E",  64, (8, 16, 32, 64), False, False, 48, 24576),
]

BANNED_TOKEN_RE = re.compile(
    r"\b(reserved_zero|reserved_pad|scale_word_offset|csr_entries_word_off|"
    r"tail_csr_entries_word_off|tail_csr_rowptr_word_off|(?:sp[0-3]|bsel|pack432|pack0e)(?:_[A-Za-z0-9]+)?)\b"
)


def check_orphans_and_naming():
    scan_banned_preprocessor_branching(INT8_ROOT)
    for entry in INT8_SHADERS:
        validate_layout_a_path_and_name("int8", entry[0], entry[4])
        validate_universal_subgroup_audit_sizes("int8", entry[0], entry[3], entry[4])
    registered = {e[0] for e in INT8_SHADERS}
    on_disk = set()
    for dirpath, _, filenames in os.walk(INT8_ROOT):
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            if fn.endswith(".comp"):
                on_disk.add(os.path.relpath(full, INT8_ROOT).replace(os.sep, "/"))
            if fn.endswith((".comp", ".glsl")):
                text = re.sub(r"//[^\n]*", "", open(full, "r", encoding="utf-8").read())
                hits = sorted(set(m.group(0) for m in BANNED_TOKEN_RE.finditer(text)))
                assert not hits, f"{full}: banned token(s) {hits}"
    assert not (on_disk - registered), f"Unaudited orphan .comp under int8/: {sorted(on_disk - registered)}"
    assert not (registered - on_disk), f"Missing registered .comp under int8/: {sorted(registered - on_disk)}"


def audit_one(entry):
    rel, layout_key, local_x, sg_sizes, use_coop, use_bf16, max_vgprs, max_isa = entry
    src = os.path.join(INT8_ROOT, rel)
    stem = os.path.splitext(os.path.basename(rel))[0]
    os.makedirs(INT8_BIN_DIR, exist_ok=True)
    spv = os.path.join(INT8_BIN_DIR, stem + ".spv")

    subprocess.run(
        ["glslc", "-O", "--target-env=vulkan1.3", "--target-spv=spv1.6",
         f"-I{INT8_INC_DIR}", f"-I{BF16_INC_DIR}", src, "-o", spv],
        check=True,
    )
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", spv], check=True)
    asm = subprocess.check_output(["spirv-dis", spv], text=True)

    assert len(re.findall(r"\bOpTypeFloat\b", asm)) == 0, f"{stem}: OpTypeFloat forbidden"
    assert len(re.findall(r"\b(OpUDiv|OpSDiv|OpFDiv|OpUMod|OpSMod|OpSRem|OpFMod|OpFRem)\b", asm)) == 0, f"{stem}: Div/Mod"
    assert len(re.findall(r"\bOpExtInst\b.*\bFma\b", asm)) == 0, f"{stem}: Fma"
    assert len(re.findall(r"\bOpCapability\s+Int64\b", asm)) == 0, f"{stem}: Int64"
    assert len(re.findall(r"\bLocalSizeId\b", asm)) >= 1, f"{stem}: LocalSizeId missing"
    validate_spirv_tier_capabilities("int8", rel, asm, use_coop)

    worst_vgprs = worst_pre = worst_lds = worst_isa = 0
    for sg in sg_sizes:
        env = os.environ.copy()
        env["RADV_DEBUG"] = "shaderstats"
        env["MESA_SHADER_CACHE_DISABLE"] = "1"
        proc = subprocess.run(
            [sys.executable, PARENT_AUDIT, "--child", spv, str(LAYOUT_BINDINGS[layout_key]),
             str(local_x), str(sg), "1" if use_coop else "0", "1" if use_bf16 else "0"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        assert proc.returncode == 0, f"{stem} (S={sg}) RADV failed:\n{proc.stdout}"

        def parse_int(pat):
            m = re.search(pat, proc.stdout)
            return int(m.group(1)) if m else -1

        vgprs = parse_int(r"\bVGPRs:\s*(\d+)")
        pre_vgprs = parse_int(r"Pre-Sched VGPRs:\s*(\d+)")
        spilled_v = parse_int(r"Spilled VGPRs:\s*(\d+)")
        spilled_s = parse_int(r"Spilled SGPRs:\s*(\d+)")
        lds = parse_int(r"LDS size:\s*(\d+)")
        code_sz = parse_int(r"Code size:\s*(\d+)")

        assert spilled_v == 0 and spilled_s == 0, f"{stem} (S={sg}): spills (V={spilled_v}, S={spilled_s})"
        assert pre_vgprs <= max_vgprs, f"{stem} (S={sg}): Pre-Sched VGPRs {pre_vgprs} > {max_vgprs}"
        assert vgprs <= (96 if sg == 32 else max_vgprs), f"{stem} (S={sg}): VGPRs {vgprs}"
        assert lds <= 16384, f"{stem} (S={sg}): LDS {lds} > 16384"
        assert code_sz <= max_isa, f"{stem} (S={sg}): ISA {code_sz} > {max_isa}"
        worst_vgprs = max(worst_vgprs, vgprs)
        worst_pre = max(worst_pre, pre_vgprs)
        worst_lds = max(worst_lds, lds)
        worst_isa = max(worst_isa, code_sz)

    sg_str = ",".join(str(s) for s in sg_sizes)
    return f"[PASS] {stem:62s} | S=[{sg_str:11s}] | VGPRs={worst_vgprs:2d} (Pre={worst_pre:2d}) | LDS={worst_lds:5d} B | ISA={worst_isa:5d} B | F=0"


def main():
    check_orphans_and_naming()
    targets = INT8_SHADERS
    is_single = len(sys.argv) >= 3 and sys.argv[1] == "--single"
    if is_single:
        stem = sys.argv[2]
        targets = [e for e in INT8_SHADERS if os.path.splitext(os.path.basename(e[0]))[0] == stem]
        assert targets, f"Unknown INT8 shader stem: {stem}"
    max_jobs = int(os.environ.get("BITLOCK_AUDIT_JOBS", "16"))
    workers = max(1, min(max_jobs, os.cpu_count() or 1, len(targets)))
    if workers > 1 and len(targets) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            lines = list(pool.map(audit_one, targets))
    else:
        lines = [audit_one(entry) for entry in targets]
    for line in lines:
        print(line)
    if not is_single:
        check_no_stale_spv_in_bin(
            INT8_BIN_DIR,
            [os.path.splitext(os.path.basename(e[0]))[0] for e in INT8_SHADERS],
        )
    print(f"ALL {len(targets)} INT8 NEXT-GEN SHADERS PASSED L0 SPIR-V + RADV GFX1201 AUDIT!")


if __name__ == "__main__":
    main()
