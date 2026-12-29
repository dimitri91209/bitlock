#!/usr/bin/env python3
"""L0 Build & Audit Gate for gpu_vulkan/next_gen/fp16/ (Vulkan 1.3+ / SPIR-V 1.6 / RADV gfx1201).

Compiles all next-gen FP16 Format 11 & Passthrough shaders into gpu_vulkan/next_gen/fp16/bin/*.spv,
validates with spirv-val, audits SPIR-V disassembly (0 OpTypeFloat, 0 OpUDiv/OpUMod/OpFDiv/Fma,
0 OpCapability Int64, LocalSizeId present, 0 banned shorthand/ABI tokens), and verifies Mesa RADV
gfx1201 pipeline creation via gpu_vulkan/next_gen/build_and_audit.py --child (0 spills, LDS <= 16,384 B,
Pre-Sched VGPRs <= 48/72, ISA < 24 KB).
"""
from concurrent.futures import ThreadPoolExecutor
import os
import re
import subprocess
import sys

sys.dont_write_bytecode = True

FP16_ROOT = os.path.dirname(os.path.abspath(__file__))
NEXT_GEN_ROOT = os.path.dirname(FP16_ROOT)
BF16_INC_DIR = os.path.join(NEXT_GEN_ROOT, "bf16", "include")
FP16_INC_DIR = os.path.join(FP16_ROOT, "include")
FP16_BIN_DIR = os.path.join(FP16_ROOT, "bin")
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

FP16_SHADERS = [
    ("tier_c_core13/stage_a/stage_a_fp16_activation_preslice_draft_core13.comp",                          "A",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/stage_a/stage_a_fp16_activation_preslice_subtractive_four_octave_core13.comp",        "A",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_b_sdot/gemv/gemv_fp16_draft_subtractive_four_octave_sdot.comp",                                "B", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/gemv/gemv_fp16_draft_subtractive_four_octave_core13.comp",                            "B", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/gemv/gemv_fp16_passthrough_core13.comp",                                              "B", 256, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_a_coopmat/gemm/gemm_fp16_subtractive_four_octave_dual_window_verify_coop.comp",                "B", 256, (16, 32, 64),    True,  False, 72, 24576),
    ("tier_a_coopmat/gemm/gemm_fp16_subtractive_four_octave_n16_verify_coop.comp",                        "B", 256, (16, 32, 64),    True,  False, 72, 24576),
    ("tier_a_coopmat/gemm/gemm_fp16_subtractive_four_octave_deep_bands_coop.comp",                        "B", 256, (16, 32, 64),    True,  False, 72, 24576),
    ("tier_b_sdot/gemm/gemm_fp16_subtractive_four_octave_verify_sdot.comp",                               "B", 256, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/gemm/gemm_fp16_subtractive_four_octave_verify_core13.comp",                           "B", 256, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_a_coopmat/gemm/gemm_fp16_passthrough_coop.comp",                                               "B", 128, (16, 32, 64),    True,  False, 72, 24576),
    ("tier_c_core13/embed/embed_fp16_gather_subtractive_four_octave_core13.comp",                         "B",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/epilogue/epilogue_fp16_splitk_rne_core13.comp",                                       "A", 128, (8, 16, 32, 64), False, False, 48, 16384),
    ("tier_c_core13/epilogue/epilogue_fp16_kulisch_cold_subtractive_core13.comp",                         "B",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/epilogue/epilogue_fp16_kulisch_cold_subtractive_moe_core13.comp",                     "E",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/epilogue/epilogue_fp16_fixed128_splitk_rne_core13.comp",                              "C", 128, (8, 16, 32, 64), False, False, 48, 16384),
    ("tier_c_core13/epilogue/epilogue_fp16_subtractive_nonfinite_ieee754_core13.comp",                    "B",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/moe/moe_fp16_pack_routes_core13.comp",                                                "B",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/moe/moe_fp16_combine_fixed128_core13.comp",                                           "B",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_a_coopmat/moe/moe_fp16_gemm_3d_subtractive_four_octave_dual_window_coop.comp",                 "B", 256, (16, 32, 64),    True,  False, 72, 24576),
    ("tier_a_coopmat/moe/moe_fp16_gemm_3d_subtractive_four_octave_multimode_ragged_coop.comp",            "B", 256, (16, 32, 64),    True,  False, 72, 24576),
    ("tier_c_core13/moe/moe_fp16_gemm_3d_subtractive_four_octave_deep_bands_core13.comp",                 "B", 256, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_b_sdot/moe/moe_fp16_gemm_3d_subtractive_four_octave_sdot.comp",                                "B", 256, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/moe/moe_fp16_gemm_3d_subtractive_four_octave_core13.comp",                            "B", 256, (8, 16, 32, 64), False, False, 48, 24576),
    ("tier_c_core13/moe/moe_fp16_gemm_3d_passthrough_core13.comp",                                        "B", 256, (8, 16, 32, 64), False, False, 48, 24576),
]

BANNED_TOKEN_RE = re.compile(
    r"\b(reserved_zero|reserved_pad|scale_word_offset|csr_entries_word_off|"
    r"tail_csr_entries_word_off|tail_csr_rowptr_word_off|(?:sp[0-3]|bsel|pack432|pack0e)(?:_[A-Za-z0-9]+)?)\b"
)


def check_orphans_and_naming():
    scan_banned_preprocessor_branching(FP16_ROOT)
    for entry in FP16_SHADERS:
        validate_layout_a_path_and_name("fp16", entry[0], entry[4])
        validate_universal_subgroup_audit_sizes("fp16", entry[0], entry[3], entry[4])
    registered = {e[0] for e in FP16_SHADERS}
    on_disk = set()
    for dirpath, _, filenames in os.walk(FP16_ROOT):
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            if fn.endswith(".comp"):
                on_disk.add(os.path.relpath(full, FP16_ROOT).replace(os.sep, "/"))
            if fn.endswith((".comp", ".glsl")):
                text = re.sub(r"//[^\n]*", "", open(full, "r", encoding="utf-8").read())
                hits = sorted(set(m.group(0) for m in BANNED_TOKEN_RE.finditer(text)))
                assert not hits, f"{full}: banned token(s) {hits}"
    assert not (on_disk - registered), f"Unaudited orphan .comp under fp16/: {sorted(on_disk - registered)}"
    assert not (registered - on_disk), f"Missing registered .comp under fp16/: {sorted(registered - on_disk)}"


def audit_one(entry):
    rel, layout_key, local_x, sg_sizes, use_coop, use_bf16, max_vgprs, max_isa = entry
    src = os.path.join(FP16_ROOT, rel)
    stem = os.path.splitext(os.path.basename(rel))[0]
    os.makedirs(FP16_BIN_DIR, exist_ok=True)
    spv = os.path.join(FP16_BIN_DIR, stem + ".spv")

    subprocess.run(
        ["glslc", "-O", "--target-env=vulkan1.3", "--target-spv=spv1.6",
         f"-I{FP16_INC_DIR}", f"-I{BF16_INC_DIR}", src, "-o", spv],
        check=True,
    )
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", spv], check=True)
    asm = subprocess.check_output(["spirv-dis", spv], text=True)

    assert len(re.findall(r"\bOpTypeFloat\b", asm)) == 0, f"{stem}: OpTypeFloat forbidden"
    assert len(re.findall(r"\b(OpUDiv|OpSDiv|OpFDiv|OpUMod|OpSMod|OpSRem|OpFMod|OpFRem)\b", asm)) == 0, f"{stem}: Div/Mod"
    assert len(re.findall(r"\bOpExtInst\b.*\bFma\b", asm)) == 0, f"{stem}: Fma"
    assert len(re.findall(r"\bOpCapability\s+Int64\b", asm)) == 0, f"{stem}: Int64"
    assert len(re.findall(r"\bLocalSizeId\b", asm)) >= 1, f"{stem}: LocalSizeId missing"
    validate_spirv_tier_capabilities("fp16", rel, asm, use_coop)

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
        phys_vgpr_cap = 96 if (sg == 32 or use_coop) else max_vgprs
        assert vgprs <= phys_vgpr_cap, f"{stem} (S={sg}): VGPRs {vgprs} > {phys_vgpr_cap}"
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
    targets = FP16_SHADERS
    is_single = len(sys.argv) >= 3 and sys.argv[1] == "--single"
    if is_single:
        stem = sys.argv[2]
        targets = [e for e in FP16_SHADERS if os.path.splitext(os.path.basename(e[0]))[0] == stem]
        assert targets, f"Unknown FP16 shader stem: {stem}"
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
            FP16_BIN_DIR,
            [os.path.splitext(os.path.basename(e[0]))[0] for e in FP16_SHADERS],
        )
    print(f"ALL {len(targets)} FP16 NEXT-GEN SHADERS PASSED L0 SPIR-V + RADV GFX1201 AUDIT!")


if __name__ == "__main__":
    main()
