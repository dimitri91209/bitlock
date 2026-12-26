#!/usr/bin/env python3
"""L0 Build & Audit Gate for gpu_vulkan/next_gen/bf16/ (Vulkan 1.3+ / SPIR-V 1.6 / RADV gfx1201).

Compiles all next-gen BF16 shaders to gpu_vulkan/next_gen/bf16/bin/*.spv, validates with spirv-val,
audits SPIR-V disassembly (0 OpTypeFloat across 100% of non-backbone shaders including all
passthrough shaders; 0 OpUDiv/OpUMod/OpFDiv/Fma; 0 OpCapability Int64;
LocalSizeId present; 0 banned #if/#ifdef SPEC_LOCAL_SIZE_X / SPEC_SG_SIZE preprocessor branching),
and runs Mesa RADV gfx1201 pipeline creation with VkPipelineShaderStageRequiredSubgroupSizeCreateInfo
across multi-S (S in {8, 16, 32, 64}) + shaderstats verification (0 spills, LDS <= 16,384 B,
VGPR caps <= 48 GEMV/Funnel/StageA/Reduce, <= 72 GEMM/CoopMat, ISA < 24 KB).
"""
import ctypes
import glob
import json
import os
import re
import subprocess
import sys

sys.dont_write_bytecode = True

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(ROOT, "..", ".."))
BF16_ROOT = os.path.join(ROOT, "bf16")
INC_DIR = os.path.join(BF16_ROOT, "include")
BIN_DIR = os.path.join(BF16_ROOT, "bin")
EXTRA_SHADERS_JSON = os.path.join(ROOT, "NEXT_GEN_EXTRA_SHADERS.json")
ALLOWLIST_JSON = os.path.join(ROOT, "SLICE_CLEANUP_ALLOWLIST.json")

# Frozen pre-existing de6eaf3 structural/naming debt items scheduled for monotonic ratchet removal.
# Builders remove resolved keys from SLICE_CLEANUP_ALLOWLIST.json; adding new keys or re-tagging
# fails immediately, leaving stale keys fails immediately, and `--strict-no-allowlist` requires `{}`.
FROZEN_INITIAL_ALLOWLIST = {
    ("conv1d_before_3d_moe_lowering", "engine/src/next_gen_codec/quantize_model.rs"): "Slice 1A",
    ("dedicated_subtractive_abi_structs", "engine/src/next_gen_codec/binary_format.rs"): "Slice 1A",
    ("dedicated_subtractive_abi_structs", "engine/src/next_gen_runtime/abi.rs"): "Slice 1A",
    ("dedicated_subtractive_abi_structs", "gpu_vulkan/next_gen/bf16/include/subtractive_seven_octave_abi.glsl"): "Slice 1A",
    ("dual_decoder_uber_shader", "gpu_vulkan/next_gen/bf16/gemm/gemm_subtractive_seven_octave_dual_window_verify_coop.comp"): "Slice 2",
    ("dual_decoder_uber_shader", "gpu_vulkan/next_gen/bf16/gemm/gemm_subtractive_seven_octave_n16_verify_coop.comp"): "Slice 2",
    ("dual_decoder_uber_shader", "gpu_vulkan/next_gen/bf16/gemv/gemv_bf16_draft_subtractive_seven_octave.comp"): "Slice 3",
    ("hijacked_abi_field_or_shorthand", "engine/src/next_gen_codec/subtractive_seven_octave.rs"): "Slice 1A",
    ("hijacked_abi_field_or_shorthand", "engine/src/next_gen_codec/verify_lossless.rs"): "Slice 1A",
    ("hijacked_abi_field_or_shorthand", "engine/src/next_gen_runtime/abi.rs"): "Slice 1A",
    ("hijacked_abi_field_or_shorthand", "engine/src/next_gen_runtime/dispatch_matrix.rs"): "Slice 1A",
    ("hijacked_abi_field_or_shorthand", "engine/src/next_gen_runtime/embed_and_lm_head.rs"): "Slice 1A",
    ("hijacked_abi_field_or_shorthand", "gpu_vulkan/next_gen/bf16/embed_funnel/embed_gather_subtractive_seven_octave.comp"): "Slice 1A",
    ("hijacked_abi_field_or_shorthand", "gpu_vulkan/next_gen/bf16/gemm/gemm_subtractive_seven_octave_deep_bands_coop.comp"): "Slice 1A",
    ("hijacked_abi_field_or_shorthand", "gpu_vulkan/next_gen/bf16/gemm/gemm_subtractive_seven_octave_dual_window_verify_coop.comp"): "Slice 1A",
    ("hijacked_abi_field_or_shorthand", "gpu_vulkan/next_gen/bf16/gemm/gemm_subtractive_seven_octave_n16_verify_coop.comp"): "Slice 1A",
    ("hijacked_abi_field_or_shorthand", "gpu_vulkan/next_gen/bf16/gemv/gemv_bf16_draft_subtractive_seven_octave.comp"): "Slice 3",
    ("hijacked_abi_field_or_shorthand", "gpu_vulkan/next_gen/bf16/include/subtractive_seven_octave_tile_decode.glsl"): "Slice 2",
    ("hijacked_abi_field_or_shorthand", "gpu_vulkan/next_gen/bf16/stage_a/act_preslice_bf16.comp"): "Slice 1A",
    ("moe_3d_coop_subtractive_wired", "engine/src/next_gen_runtime/dispatch_matrix.rs"): "Slice 5A",
    ("ragged_boundary_continue_skip", "gpu_vulkan/next_gen/bf16/gemv/gemv_bf16_draft_subtractive_seven_octave.comp"): "Slice 3",
    ("universal_vulkan13_spec_sizing", "engine/src/next_gen_runtime/subtractive_seven_octave/mod.rs"): "Slice 5C",
}

# (relative_path, layout_key, local_x, audit_sg_sizes, use_coop, use_bf16, max_vgprs, max_isa_bytes)
# Notes on audit_sg_sizes:
#   - Subgroup-agnostic shaders are audited across S in (8, 16, 32, 64) (RADV pins RequiredSubgroupSize
#     for hardware-supported S in {32, 64} and compiles SpecId 3 = 8, 16 for portability verification).
#   - Wave32-specialized fast shaders (guarded by `subgroup_size == 32` at runtime with subgroup-agnostic
#     fallbacks) and RDNA4 Wave32 CoopMat shaders are audited at S = 32 (and S = 64 where supported).
SHADERS = [
    ("stage_a/act_preslice_bf16.comp",             "A",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("embed_funnel/embed_gather.comp",             "B",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("embed_funnel/embed_gather_subtractive_seven_octave.comp", "B", 64, (8, 16, 32, 64), False, False, 48, 24576),
    ("embed_funnel/embed_gather_passthrough.comp", "B",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("embed_funnel/argmax_f32_rows.comp",          "D", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("embed_funnel/funnel_pass1_draft_8p2_o1.comp","B", 128, (32,),           False, False, 48, 24576),
    ("embed_funnel/funnel_pass1_draft_8p2_coop.comp","B",256,(32,),           True,  False, 64, 24576),
    ("embed_funnel/funnel_pass2_filter.comp",      "D", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("embed_funnel/funnel_pass3_survivors.comp",   "B",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("gemv/gemv_bf16_draft.comp",                  "B", 256, (8, 16, 32, 64), False, False, 48, 24576),
    ("gemv/gemv_bf16_draft_mode_a_6p4.comp",       "B", 128, (32,),           False, False, 48, 24576),
    ("gemv/gemv_bf16_draft_bitnest1r.comp",        "B", 128, (32,),           False, False, 48, 24576),
    ("gemv/gemv_bf16_draft_subtractive_seven_octave.comp", "B", 128, (32,),   False, False, 48, 24576),
    ("gemv/gemv_bitnest1r_twin_n2_draft.comp",     "B", 128, (32,),           False, False, 48, 24576),
    ("gemv/gemv_bf16_full.comp",                   "B", 256, (8, 16, 32, 64), False, False, 48, 24576),
    ("gemv/gemv_bf16_full_mode_a_6p4.comp",        "B", 128, (32,),           False, False, 48, 24576),
    ("gemv/gemv_bf16_format4_swar.comp",           "B", 128, (32,),           False, False, 48, 24576),
    ("gemv/gemv_bf16_passthrough.comp",            "B", 256, (8, 16, 32, 64), False, False, 48, 24576),
    ("gemm/gemm_bf16_bfp16_coop.comp",             "B", 256, (16, 32, 64),    True,  False, 72, 24576),
    ("gemm/gemm_bf16_mode_a_swar_coop.comp",       "B", 256, (32,),           True,  False, 72, 24576),
    ("gemm/gemm_bitnest1r_colpacked_a0a1a2_verify_coop.comp", "B", 256, (32,), True, False, 72, 24576),
    ("gemm/gemm_bitnest1r_colpacked_a0a1_verify_coop.comp",   "B", 256, (32,), True, False, 72, 24576),
    ("gemm/gemm_bitnest1r_n16_verify_coop.comp",              "B", 256, (32,), True, False, 72, 24576),
    ("gemm/gemm_subtractive_seven_octave_dual_window_verify_coop.comp", "B", 256, (32,), True, False, 72, 24576),
    ("gemm/gemm_subtractive_seven_octave_n16_verify_coop.comp",         "B", 256, (32,), True, False, 72, 24576),
    ("gemm/gemm_subtractive_seven_octave_deep_bands_coop.comp",         "B", 256, (32,), True, False, 72, 24576),
    ("gemm/gemm_bf16_karatsuba_coop.comp",         "B", 128, (16, 32, 64),    True,  False, 72, 24576),
    ("gemm/gemm_bf16_passthrough_coop.comp",       "B", 128, (16, 32, 64),    True,  False, 72, 24576),
    ("epilogue/splitk_reduce_sticky_i64.comp",     "C", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("epilogue/epilogue_subtractive_splitk_rne.comp", "C", 128, (8, 16, 32, 64), False, False, 48, 16384),
    ("epilogue/epilogue_mode_a_swar_cold_csr_rne.comp", "B", 128, (8, 16, 32, 64), False, False, 48, 16384),
    ("epilogue/epilogue_bitnest1r_cold_csr_rne.comp",   "B", 128, (8, 16, 32, 64), False, False, 48, 16384),
    ("epilogue/epilogue_bitnest1r_cold_only.comp",      "A", 256, (8, 16, 32, 64), False, False, 48, 16384),
    ("embed_funnel/funnel_bitnest1r_pass1_draft_coop.comp", "B", 256, (32,),           True,  False, 72, 24576),
    ("embed_funnel/funnel_bitnest1r_pass2_filter.comp",     "D", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("embed_funnel/funnel_bitnest1r_pass3_survivors.comp",  "B", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("moe/moe_pack_routes_bf16.comp",              "B",  64, (8, 16, 32, 64), False, False, 48, 24576),
    ("moe/moe_group_routes_bf16.comp",             "B",  64, (32,),           False, False, 48, 24576),
    ("moe/moe_gemm_3d_bf16.comp",                  "B", 128, (32,),           False, False, 48, 24576),
    ("moe/moe_gemm_3d_bf16_coop.comp",             "B", 128, (16, 32, 64),    True,  False, 72, 24576),
    ("moe/moe_gemm_3d_bf16_passthrough.comp",      "B", 256, (8, 16, 32, 64), False, False, 48, 24576),
    ("moe/moe_combine_sticky_i32.comp",            "B", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("moe/moe_combine_sticky_i64.comp",            "B", 128, (8, 16, 32, 64), False, False, 48, 24576),
    ("speculative/spec_verify_and_kv_rollback.comp","D", 64, (8, 16, 32, 64), False, False, 48, 24576),
]

LAYOUT_BINDINGS = {"A": 4, "B": 6, "C": 3, "D": 5}

VK_STRUCTURE_TYPE_APPLICATION_INFO = 0
VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1
VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2
VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3
VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16
VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18
VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29
VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30
VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32
VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000
VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR = 1000141000
VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO = 1000225001
VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES = 1000284002
VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES = 1000284004
VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR = 1000506000
VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020
VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT = 0x00000002
VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7


def make_api_version(major, minor, patch):
    return (major << 22) | (minor << 12) | patch


class VkApplicationInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p),
                ("pApplicationName", ctypes.c_char_p), ("applicationVersion", ctypes.c_uint32),
                ("pEngineName", ctypes.c_char_p), ("engineVersion", ctypes.c_uint32),
                ("apiVersion", ctypes.c_uint32)]

class VkInstanceCreateInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                ("pApplicationInfo", ctypes.POINTER(VkApplicationInfo)),
                ("enabledLayerCount", ctypes.c_uint32), ("ppEnabledLayerNames", ctypes.POINTER(ctypes.c_char_p)),
                ("enabledExtensionCount", ctypes.c_uint32), ("ppEnabledExtensionNames", ctypes.POINTER(ctypes.c_char_p))]

class VkDeviceQueueCreateInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                ("queueFamilyIndex", ctypes.c_uint32), ("queueCount", ctypes.c_uint32),
                ("pQueuePriorities", ctypes.POINTER(ctypes.c_float))]

class VkPhysicalDeviceVulkan12Features(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p)] + [(f"f{i}", ctypes.c_uint32) for i in range(47)]

class VkPhysicalDeviceVulkan13Features(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p)] + [(f"f{i}", ctypes.c_uint32) for i in range(15)]

class VkPhysicalDeviceCoopMatFeatures(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p),
                ("cooperativeMatrix", ctypes.c_uint32),
                ("cooperativeMatrixRobustBufferAccess", ctypes.c_uint32)]

class VkPhysicalDeviceShaderBfloat16Features(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p),
                ("shaderBFloat16Type", ctypes.c_uint32),
                ("shaderBFloat16DotProduct", ctypes.c_uint32),
                ("shaderBFloat16CooperativeMatrix", ctypes.c_uint32)]

class VkPhysicalDeviceFeatures2(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("features", ctypes.c_uint32 * 55)]

class VkDeviceCreateInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                ("queueCreateInfoCount", ctypes.c_uint32), ("pQueueCreateInfos", ctypes.POINTER(VkDeviceQueueCreateInfo)),
                ("enabledLayerCount", ctypes.c_uint32), ("ppEnabledLayerNames", ctypes.POINTER(ctypes.c_char_p)),
                ("enabledExtensionCount", ctypes.c_uint32), ("ppEnabledExtensionNames", ctypes.POINTER(ctypes.c_char_p)),
                ("pEnabledFeatures", ctypes.c_void_p)]

class VkDescriptorSetLayoutBinding(ctypes.Structure):
    _fields_ = [("binding", ctypes.c_uint32), ("descriptorType", ctypes.c_int), ("descriptorCount", ctypes.c_uint32),
                ("stageFlags", ctypes.c_uint32), ("pImmutableSamplers", ctypes.c_void_p)]

class VkDescriptorSetLayoutCreateInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                ("bindingCount", ctypes.c_uint32), ("pBindings", ctypes.POINTER(VkDescriptorSetLayoutBinding))]

class VkPushConstantRange(ctypes.Structure):
    _fields_ = [("stageFlags", ctypes.c_uint32), ("offset", ctypes.c_uint32), ("size", ctypes.c_uint32)]

class VkPipelineLayoutCreateInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                ("setLayoutCount", ctypes.c_uint32), ("pSetLayouts", ctypes.POINTER(ctypes.c_uint64)),
                ("pushConstantRangeCount", ctypes.c_uint32), ("pPushConstantRanges", ctypes.POINTER(VkPushConstantRange))]

class VkShaderModuleCreateInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                ("codeSize", ctypes.c_size_t), ("pCode", ctypes.POINTER(ctypes.c_uint32))]

class VkSpecializationMapEntry(ctypes.Structure):
    _fields_ = [("constantID", ctypes.c_uint32), ("offset", ctypes.c_uint32), ("size", ctypes.c_size_t)]

class VkSpecializationInfo(ctypes.Structure):
    _fields_ = [("mapEntryCount", ctypes.c_uint32), ("pMapEntries", ctypes.POINTER(VkSpecializationMapEntry)),
                ("dataSize", ctypes.c_size_t), ("pData", ctypes.c_void_p)]

class VkPipelineShaderStageRequiredSubgroupSizeCreateInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p),
                ("requiredSubgroupSize", ctypes.c_uint32)]

class VkPipelineShaderStageCreateInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                ("stage", ctypes.c_uint32), ("module", ctypes.c_uint64), ("pName", ctypes.c_char_p),
                ("pSpecializationInfo", ctypes.POINTER(VkSpecializationInfo))]

class VkComputePipelineCreateInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                ("stage", VkPipelineShaderStageCreateInfo), ("layout", ctypes.c_uint64),
                ("basePipelineHandle", ctypes.c_uint64), ("basePipelineIndex", ctypes.c_int32)]


def scan_banned_preprocessor_branching():
    """Static Core Rule 16 gate: reject #if/#ifdef/#ifndef/#elif branching on SPEC_LOCAL_SIZE_X / SPEC_SG_SIZE."""
    banned_re = re.compile(
        r"^\s*#\s*(if|ifdef|ifndef|elif)\b.*\b(SPEC_LOCAL_SIZE_X|SPEC_SG_SIZE|BITLOCK_VK_LOCAL_SIZE_X)\b"
    )
    violations = []
    for dirpath, _, filenames in os.walk(BF16_ROOT):
        for fn in sorted(filenames):
            if not (fn.endswith(".comp") or fn.endswith(".glsl")):
                continue
            path = os.path.join(dirpath, fn)
            with open(path, "r", encoding="utf-8") as f:
                for lineno, line in enumerate(f, 1):
                    if banned_re.search(line):
                        violations.append(f"{os.path.relpath(path, BF16_ROOT)}:{lineno}: {line.strip()}")
    if violations:
        raise AssertionError("Core Rule 16 banned workgroup/subgroup preprocessor branching:\n  " + "\n  ".join(violations))


_COMMENT_OR_STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*[\s\S]*?\*/')


def _strip_c_rust_comments(src: str) -> str:
    """Strip C/GLSL/Rust // and /* ... */ comments while preserving string literals and line numbers."""
    def _repl(match):
        tok = match.group(0)
        if tok.startswith('"'):
            return tok
        return "\n" * tok.count("\n")
    return _COMMENT_OR_STRING_RE.sub(_repl, src)


def _extract_brace_sections(code: str, trigger_re: re.Pattern) -> list:
    """Return (lineno, line_text) tuples inside any statement/block triggered by trigger_re.

    Stops strictly at the matching closing `}` (never bleeding into a trailing `} else { ... }`
    branch) and skips bare Rust function-parameter declarations (`ident: Type,`) so generic
    shared functions are only audited on their subtractive-triggered branches.
    """
    lines = code.splitlines()
    param_decl_re = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*:\s*[^=;{]+,\s*$")
    selected = {}
    i = 0
    n = len(lines)
    while i < n:
        if param_decl_re.match(lines[i]):
            i += 1
            continue
        m = trigger_re.search(lines[i])
        if m:
            brace_depth = 0
            paren_depth = 0
            seen_open = False
            j = i
            while j < n:
                line = lines[j]
                scan_offset = m.end() if j == i else 0
                scan_str = line[scan_offset:]
                closed_at = None
                for offset_idx, ch in enumerate(scan_str):
                    if ch == "(":
                        paren_depth += 1
                    elif ch == ")":
                        paren_depth = max(0, paren_depth - 1)
                    elif ch == "{":
                        brace_depth += 1
                        seen_open = True
                    elif ch == "}":
                        if seen_open:
                            brace_depth -= 1
                            if brace_depth <= 0:
                                closed_at = scan_offset + offset_idx
                                break
                if closed_at is not None:
                    prefix = line[:closed_at]
                    if prefix.strip():
                        selected[j] = prefix
                    break
                selected[j] = line
                if not seen_open and paren_depth == 0 and ";" in scan_str:
                    break
                j += 1
            i = max(i + 1, j + 1)
        else:
            i += 1
    return [(idx + 1, selected[idx]) for idx in sorted(selected)]


def _extract_fn_body(code: str, fn_sig_substr: str) -> str:
    """Extract the brace-balanced body of the first function matching fn_sig_substr."""
    start = code.find(fn_sig_substr)
    if start == -1:
        return ""
    brace_open = code.find("{", start)
    if brace_open == -1:
        return ""
    depth = 0
    for idx in range(brace_open, len(code)):
        ch = code[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return code[start:idx + 1]
    return code[start:]


def load_all_shaders() -> list:
    """Load locked BASE_SHADERS + unlocked NEXT_GEN_EXTRA_SHADERS.json with strict caps and 0 orphan .comp files."""
    all_shaders = list(SHADERS)
    seen_rel = {entry[0] for entry in all_shaders}

    assert os.path.isfile(EXTRA_SHADERS_JSON), (
        f"missing required shader registry file: {os.path.relpath(EXTRA_SHADERS_JSON, REPO_ROOT)}"
    )
    with open(EXTRA_SHADERS_JSON, "r", encoding="utf-8") as f:
        raw_extra = json.load(f)
    assert isinstance(raw_extra, list), "NEXT_GEN_EXTRA_SHADERS.json must be a JSON list"

    for idx, item in enumerate(raw_extra):
        if isinstance(item, dict):
            req_keys = ("rel", "layout_key", "local_x", "audit_sg_sizes", "use_coop", "use_bf16", "max_vgprs", "max_isa_bytes")
            missing = [k for k in req_keys if k not in item]
            assert not missing, f"NEXT_GEN_EXTRA_SHADERS.json[{idx}] missing keys: {missing}"
            rel = item["rel"]
            layout_key = item["layout_key"]
            local_x = item["local_x"]
            audit_sg_sizes = tuple(item["audit_sg_sizes"])
            use_coop = item["use_coop"]
            use_bf16 = item["use_bf16"]
            max_vgprs = item["max_vgprs"]
            max_isa_bytes = item["max_isa_bytes"]
        elif isinstance(item, list) and len(item) == 8:
            rel, layout_key, local_x, sg_list, use_coop, use_bf16, max_vgprs, max_isa_bytes = item
            audit_sg_sizes = tuple(sg_list)
        else:
            raise AssertionError(
                f"NEXT_GEN_EXTRA_SHADERS.json[{idx}] must be an 8-field object or 8-element array"
            )

        assert isinstance(rel, str) and rel.endswith(".comp") and not os.path.isabs(rel) and ".." not in rel.split("/"), (
            f"NEXT_GEN_EXTRA_SHADERS.json[{idx}] invalid relative shader path: {rel!r}"
        )
        norm_rel = rel.replace("\\", "/")
        assert norm_rel not in seen_rel, f"NEXT_GEN_EXTRA_SHADERS.json[{idx}] duplicate shader: {norm_rel}"
        assert layout_key in LAYOUT_BINDINGS, (
            f"NEXT_GEN_EXTRA_SHADERS.json[{idx}] ({norm_rel}) invalid layout_key={layout_key!r}"
        )
        assert local_x in (64, 128, 256), (
            f"NEXT_GEN_EXTRA_SHADERS.json[{idx}] ({norm_rel}) local_x={local_x} must be in (64, 128, 256)"
        )
        assert isinstance(use_coop, bool), f"NEXT_GEN_EXTRA_SHADERS.json[{idx}] ({norm_rel}) use_coop must be bool"
        assert use_bf16 is False, (
            f"NEXT_GEN_EXTRA_SHADERS.json[{idx}] ({norm_rel}) use_bf16 must be false (0 OpTypeFloat mandate)"
        )
        assert len(audit_sg_sizes) >= 1 and all(isinstance(s, int) and s in (8, 16, 32, 64) for s in audit_sg_sizes), (
            f"NEXT_GEN_EXTRA_SHADERS.json[{idx}] ({norm_rel}) invalid audit_sg_sizes={audit_sg_sizes}"
        )
        assert 32 in audit_sg_sizes, (
            f"NEXT_GEN_EXTRA_SHADERS.json[{idx}] ({norm_rel}) audit_sg_sizes must include 32"
        )
        vgpr_limit = 72 if use_coop else 48
        assert isinstance(max_vgprs, int) and 0 < max_vgprs <= vgpr_limit, (
            f"NEXT_GEN_EXTRA_SHADERS.json[{idx}] ({norm_rel}) max_vgprs={max_vgprs} exceeds cap {vgpr_limit}"
        )
        assert isinstance(max_isa_bytes, int) and 0 < max_isa_bytes <= 24576, (
            f"NEXT_GEN_EXTRA_SHADERS.json[{idx}] ({norm_rel}) max_isa_bytes={max_isa_bytes} exceeds 24576"
        )
        seen_rel.add(norm_rel)
        all_shaders.append((norm_rel, layout_key, local_x, audit_sg_sizes, use_coop, use_bf16, max_vgprs, max_isa_bytes))

    disk_comps = set()
    for dirpath, _, filenames in os.walk(BF16_ROOT):
        for fn in sorted(filenames):
            if fn.endswith(".comp"):
                disk_comps.add(os.path.relpath(os.path.join(dirpath, fn), BF16_ROOT).replace(os.sep, "/"))

    orphans = sorted(disk_comps - seen_rel)
    missing_on_disk = sorted(seen_rel - disk_comps)
    if orphans:
        raise AssertionError(
            "Unaudited orphan .comp shader(s) under gpu_vulkan/next_gen/bf16/ (register in NEXT_GEN_EXTRA_SHADERS.json):\n  "
            + "\n  ".join(orphans)
        )
    if missing_on_disk:
        raise AssertionError(
            "Registered shader(s) missing on disk under gpu_vulkan/next_gen/bf16/:\n  "
            + "\n  ".join(missing_on_disk)
        )
    return all_shaders


def load_active_allowlist() -> dict:
    """Load SLICE_CLEANUP_ALLOWLIST.json and enforce monotonic subset of FROZEN_INITIAL_ALLOWLIST."""
    assert os.path.isfile(ALLOWLIST_JSON), (
        f"missing required allowlist file: {os.path.relpath(ALLOWLIST_JSON, REPO_ROOT)}"
    )
    with open(ALLOWLIST_JSON, "r", encoding="utf-8") as f:
        raw = json.load(f)
    assert isinstance(raw, dict), "SLICE_CLEANUP_ALLOWLIST.json must be a JSON object"

    active = {}
    for raw_key, target_slice in raw.items():
        assert isinstance(raw_key, str) and "::" in raw_key, (
            f"SLICE_CLEANUP_ALLOWLIST.json invalid key format (expected 'check_id::repo_rel_path'): {raw_key!r}"
        )
        check_id, rel = raw_key.split("::", 1)
        active[(check_id, rel)] = target_slice

    illegal_items = sorted(set(active.items()) - set(FROZEN_INITIAL_ALLOWLIST.items()))
    if illegal_items:
        lines = [f"[{cid}] {rel} -> {sl!r}" for (cid, rel), sl in illegal_items]
        raise AssertionError(
            "SLICE_CLEANUP_ALLOWLIST.json monotonic ratchet violation (cannot add new debt keys or re-tag slices):\n  "
            + "\n  ".join(lines)
        )
    return active


def scan_core_rules_and_format10_gates(all_shaders: list, strict_no_allowlist: bool = False):
    """Static Core Rules 2/4 & FormatId 10 structural/naming gates (0 arbitrary line-count caps)."""
    findings = []  # list of (check_id, repo_rel_path, detail)
    active_allowlist = load_active_allowlist()

    all_nextgen_glsl = []
    for dirpath, _, filenames in os.walk(BF16_ROOT):
        for fn in sorted(filenames):
            if fn.endswith((".comp", ".glsl")):
                all_nextgen_glsl.append(os.path.join(dirpath, fn))

    # 1. dual_decoder_uber_shader (exclude single-purpose Pass 1B *_deep_bands*.comp)
    non_mm_banned_re = re.compile(
        r"\b("
        r"decode_subtractive_half_tile_general_fallback_to_lds|"
        r"SUPERBLOCK_MODE_DUAL_DENSE|"
        r"SUPERBLOCK_MODE_QUAD_DENSE|"
        r"PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES|"
        r"PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD"
        r")\b"
    )
    mm_banned_re = re.compile(
        r"\b("
        r"decode_subtractive_half_tile_quad_swar_to_lds|"
        r"use_fast_swar|"
        r"build_subtractive_eight_nibble_masks|"
        r"deposit_four_1bit_lanes_pure_alu"
        r")\b|!\s*has_non_primary_mode\w*\s*&&\s*!\s*has_ragged_zero_pad\b"
    )
    shader_dir_re = re.compile(r"^gpu_vulkan/next_gen/bf16/(gemm|gemv|moe)/.*\.comp$")
    for path in all_nextgen_glsl:
        rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, "/")
        base = os.path.basename(path)
        if not (shader_dir_re.match(rel) and "subtractive" in rel):
            continue
        if "_deep_bands" in base:
            continue
        code = _strip_c_rust_comments(open(path, "r", encoding="utf-8").read())
        is_mm = "_multimode_ragged" in base
        pat = mm_banned_re if is_mm else non_mm_banned_re
        hits = sorted(set(m.group(0) for m in pat.finditer(code)))
        if hits:
            role = "_multimode_ragged" if is_mm else "Mode-0 fast-path"
            findings.append((
                "dual_decoder_uber_shader",
                rel,
                f"{role} shader contains banned symbol(s): {', '.join(hits)}",
            ))

    # 2. ragged_boundary_continue_skip
    ragged_continue_re = re.compile(
        r"(?:has_ragged_zero_pad|is_ragged(?:_tile)?|row_limit\s*<\s*16u?\s*\|\|\s*col_limit\s*<\s*64u?)"
        r"(?:[^\n;]*|\s*[^;{}]*\{\s*)\bcontinue\s*;"
    )
    for path in all_nextgen_glsl:
        rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, "/")
        code = _strip_c_rust_comments(open(path, "r", encoding="utf-8").read())
        matches = list(ragged_continue_re.finditer(code))
        if matches:
            lines_hit = sorted(set(code[:m.start()].count("\n") + 1 for m in matches))
            findings.append((
                "ragged_boundary_continue_skip",
                rel,
                f"ragged tile continue-skip at line(s) {', '.join(str(x) for x in lines_hit)}",
            ))

    # 3a. hijacked_abi_field_or_shorthand
    hijack_re = re.compile(
        r"\b("
        r"reserved_zero|"
        r"csr_entries_word_off|"
        r"tail_csr_entries_word_off|"
        r"tail_csr_rowptr_word_off|"
        r"reserved_pad|"
        r"scale_word_offset|"
        r"(?:sp[0-3]|bsel|pack432|pack0e)(?:_[A-Za-z0-9]+)?"
        r")\b|"
        r"\b(?:BUF1_HDR_OFF_MODE_DIR_U32|BUF2_HDR_OFF_TAIL_ROWPTR_U32|BUF2_HDR_OFF_TAIL_SECOND_U32)\b|"
        r"primary_weight_buf\.data\[\s*15u?\s*\]"
    )
    deep_bands_splitk_re = re.compile(r"\bsplit_k_tiles_per_slice\b")
    rust_deep_splitk_hijack_re = re.compile(
        r"\bsplit_k_tiles_per_slice\b[^\n;]*(?:output_slice_index|deep_slice_base)|"
        r"(?:output_slice_index|deep_slice_base)[^\n;]*\bsplit_k_tiles_per_slice\b"
    )

    def _scan_full_file_hijack(path, check_deep_splitk: bool = False):
        rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, "/")
        code = _strip_c_rust_comments(open(path, "r", encoding="utf-8").read())
        hits = []
        for lineno, line in enumerate(code.splitlines(), 1):
            for m in hijack_re.finditer(line):
                hits.append((lineno, m.group(0)))
            if check_deep_splitk:
                for m in deep_bands_splitk_re.finditer(line):
                    hits.append((lineno, m.group(0)))
            elif rust_deep_splitk_hijack_re.search(line):
                hits.append((lineno, "split_k_tiles_per_slice"))
        if hits:
            toks = sorted(set(t for _, t in hits))
            lns = sorted(set(l for l, _ in hits))
            findings.append((
                "hijacked_abi_field_or_shorthand",
                rel,
                f"banned token(s) [{', '.join(toks)}] at line(s) {', '.join(str(x) for x in lns)}",
            ))

    def _scan_section_hijack(path, trigger_re, check_stage_a_reserved_pad: bool = False):
        if not os.path.isfile(path):
            return
        rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, "/")
        code = _strip_c_rust_comments(open(path, "r", encoding="utf-8").read())
        hits = []
        for lineno, line in _extract_brace_sections(code, trigger_re):
            for m in hijack_re.finditer(line):
                hits.append((lineno, m.group(0)))
            if rust_deep_splitk_hijack_re.search(line):
                hits.append((lineno, "split_k_tiles_per_slice"))
        if check_stage_a_reserved_pad and re.search(r"\bis_subtractive_seven_octave\b", code):
            for lineno, line in enumerate(code.splitlines(), 1):
                if re.search(r"\bpc\.reserved_pad\b", line) and "!is_subtractive_seven_octave" not in line:
                    hits.append((lineno, "pc.reserved_pad"))
        if hits:
            toks = sorted(set(t for _, t in hits))
            lns = sorted(set(l for l, _ in hits))
            findings.append((
                "hijacked_abi_field_or_shorthand",
                rel,
                f"banned token(s) [{', '.join(toks)}] at line(s) {', '.join(str(x) for x in lns)}",
            ))

    for path in all_nextgen_glsl:
        rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, "/")
        if "subtractive" in rel:
            _scan_full_file_hijack(path, check_deep_splitk=("deep_bands" in os.path.basename(path)))

    _scan_section_hijack(
        os.path.join(BF16_ROOT, "stage_a", "act_preslice_bf16.comp"),
        re.compile(r"\bis_subtractive_seven_octave\b"),
        check_stage_a_reserved_pad=True,
    )

    fmt10_rust_globs = [
        os.path.join(REPO_ROOT, "engine/src/next_gen_codec/subtractive_seven_octave.rs"),
        os.path.join(REPO_ROOT, "engine/src/next_gen_codec/subtractive_seven_octave/**/*.rs"),
        os.path.join(REPO_ROOT, "engine/src/next_gen_runtime/subtractive_seven_octave/**/*.rs"),
    ]
    fmt10_rust_files = sorted(set(p for g in fmt10_rust_globs for p in glob.glob(g, recursive=True)))
    for path in fmt10_rust_files:
        _scan_full_file_hijack(path)

    rust_section_trigger = re.compile(
        r"\b("
        r"is_subtractive_seven_octave|"
        r"configure_subtractive\w*|"
        r"deep_bands_dir_word_off|"
        r"deep_bands_groups_word_off|"
        r"has_deep_bands|"
        r"Bf16SubtractiveSevenOctave|"
        r"BUF1_FLAG_SUBTRACTIVE_SEVEN_OCTAVE|"
        r"BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS|"
        r"BUF1_FLAG_HAS_NON_PRIMARY_MODES|"
        r"BUF1_FLAG_HAS_NONFINITE\w*|"
        r"Subtractive\w*Header|"
        r"subtractive_seven_octave"
        r")\b"
    )
    for rel_rs in (
        "engine/src/next_gen_codec/binary_format.rs",
        "engine/src/next_gen_codec/verify_lossless.rs",
        "engine/src/next_gen_runtime/abi.rs",
        "engine/src/next_gen_runtime/embed_and_lm_head.rs",
        "engine/src/next_gen_runtime/dispatch_matrix.rs",
    ):
        _scan_section_hijack(os.path.join(REPO_ROOT, rel_rs), rust_section_trigger)

    # 3b. dedicated_subtractive_abi_structs (Slice 1A)
    codec_abi_sources = [os.path.join(REPO_ROOT, "engine/src/next_gen_codec/binary_format.rs")] + sorted(
        glob.glob(os.path.join(REPO_ROOT, "engine/src/next_gen_codec/subtractive_seven_octave/**/*.rs"), recursive=True)
    )
    codec_abi_text = "\n".join(
        _strip_c_rust_comments(open(p, "r", encoding="utf-8").read())
        for p in codec_abi_sources
        if os.path.isfile(p)
    )
    rt_abi_sources = [os.path.join(REPO_ROOT, "engine/src/next_gen_runtime/abi.rs")] + sorted(
        glob.glob(os.path.join(REPO_ROOT, "engine/src/next_gen_runtime/subtractive_seven_octave/**/*.rs"), recursive=True)
    )
    rt_abi_text = "\n".join(
        _strip_c_rust_comments(open(p, "r", encoding="utf-8").read())
        for p in rt_abi_sources
        if os.path.isfile(p)
    )
    combined_abi_text = codec_abi_text + "\n" + rt_abi_text

    def _has_struct_or_reexport(local_text: str, name: str) -> bool:
        if re.search(rf"\bstruct\s+{name}\b", local_text):
            return True
        if re.search(rf"\bstruct\s+{name}\b", combined_abi_text) and re.search(
            rf"\bpub\s+(?:use|type)\b[^;]*\b{name}\b", local_text
        ):
            return True
        return False

    missing_codec_structs = [
        name for name in ("SubtractiveSevenOctaveBuffer1Header", "SubtractiveSevenOctaveBuffer2Header")
        if not _has_struct_or_reexport(codec_abi_text, name)
    ]
    if missing_codec_structs:
        findings.append((
            "dedicated_subtractive_abi_structs",
            "engine/src/next_gen_codec/binary_format.rs",
            f"missing dedicated codec struct(s): {', '.join(missing_codec_structs)}",
        ))

    missing_rt_structs = [
        name for name in (
            "SubtractiveSevenOctaveBuffer1Header",
            "SubtractiveSevenOctaveBuffer2Header",
            "SubtractiveSevenOctavePushConstants",
        )
        if not _has_struct_or_reexport(rt_abi_text, name)
    ]
    if missing_rt_structs:
        findings.append((
            "dedicated_subtractive_abi_structs",
            "engine/src/next_gen_runtime/abi.rs",
            f"missing dedicated runtime struct(s): {', '.join(missing_rt_structs)}",
        ))

    glsl_abi_rel = "gpu_vulkan/next_gen/bf16/include/subtractive_seven_octave_abi.glsl"
    glsl_abi_path = os.path.join(REPO_ROOT, glsl_abi_rel)
    if not os.path.isfile(glsl_abi_path):
        findings.append((
            "dedicated_subtractive_abi_structs",
            glsl_abi_rel,
            "missing dedicated FormatId 10 GLSL ABI header",
        ))
    else:
        glsl_abi_code = _strip_c_rust_comments(open(glsl_abi_path, "r", encoding="utf-8").read())
        if "SubtractiveSevenOctavePushConstants" not in glsl_abi_code and "push_constant" not in glsl_abi_code:
            findings.append((
                "dedicated_subtractive_abi_structs",
                glsl_abi_rel,
                "dedicated FormatId 10 GLSL ABI header must define SubtractiveSevenOctavePushConstants / push_constant layout",
            ))

    # 4a. conv1d_before_3d_moe_lowering (Slice 1A)
    qm_rel = "engine/src/next_gen_codec/quantize_model.rs"
    qm_path = os.path.join(REPO_ROOT, qm_rel)
    qm_code = _strip_c_rust_comments(open(qm_path, "r", encoding="utf-8").read())
    cascade_start = qm_code.find("for name in all_names")
    cascade_slice = qm_code[cascade_start:] if cascade_start != -1 else qm_code
    bf16_start = cascade_slice.find('meta.dtype == "BF16"')
    bf16_slice = cascade_slice[bf16_start:] if bf16_start != -1 else cascade_slice
    pos_conv = bf16_slice.find("classify_conv_lowering(")
    pos_moe = bf16_slice.find("is_native_3d_moe_tensor(")
    if pos_conv == -1 or (pos_moe != -1 and pos_conv > pos_moe):
        findings.append((
            "conv1d_before_3d_moe_lowering",
            qm_rel,
            "classify_conv_lowering( must appear before is_native_3d_moe_tensor( in the BF16 tensor-classification cascade",
        ))

    # 4b. moe_3d_coop_subtractive_wired (Slice 5A)
    dm_rel = "engine/src/next_gen_runtime/dispatch_matrix.rs"
    dm_path = os.path.join(REPO_ROOT, dm_rel)
    dm_code = _strip_c_rust_comments(open(dm_path, "r", encoding="utf-8").read())
    moe_fn_body = _extract_fn_body(dm_code, "fn record_moe_3d_bf16_impl(")
    batched_moe_body = _extract_fn_body(dm_code, "fn can_use_batched_moe_coop(")
    moe_wired_re = re.compile(r"\b(Bf16SubtractiveSevenOctave|is_subtractive_seven_octave)\b")

    rt_sub_files = sorted(glob.glob(
        os.path.join(REPO_ROOT, "engine/src/next_gen_runtime/subtractive_seven_octave/**/*.rs"),
        recursive=True,
    ))
    rt_sub_codes = [_strip_c_rust_comments(open(p, "r", encoding="utf-8").read()) for p in rt_sub_files]

    has_moe_dispatch = bool(moe_wired_re.search(moe_fn_body)) or any(
        moe_wired_re.search(c) and ("moe_3d" in c or "record_moe_3d" in c) for c in rt_sub_codes
    )
    has_batched_coop_gate = bool(moe_wired_re.search(batched_moe_body)) or any(
        moe_wired_re.search(c) and ("can_use_batched_moe_coop" in c or "moe_group_routes" in c) for c in rt_sub_codes
    )
    has_moe_coop_shader = any(
        re.match(r"^moe/.*subtractive.*coop.*\.comp$", entry[0]) for entry in all_shaders
    )
    if not (has_moe_dispatch and has_batched_coop_gate and has_moe_coop_shader):
        missing_parts = []
        if not has_batched_coop_gate:
            missing_parts.append("can_use_batched_moe_coop")
        if not has_moe_dispatch:
            missing_parts.append("record_moe_3d_bf16_impl")
        if not has_moe_coop_shader:
            missing_parts.append("registered moe/*subtractive*coop*.comp shader")
        findings.append((
            "moe_3d_coop_subtractive_wired",
            dm_rel,
            "missing FormatId 10 3D MoE CoopMat wiring: " + ", ".join(missing_parts),
        ))

    # 7. universal_vulkan13_spec_sizing (Core Rule 16 & Rule #1: dynamic SpecId 0..5 Tier A shapes + Tier B/C SG 8..64)
    sub_mod_rel = "engine/src/next_gen_runtime/subtractive_seven_octave/mod.rs"
    joined_rt_sub = "\n".join(rt_sub_codes)
    hardcoded_cm16_only = bool(
        re.search(r"cm_m\s*==\s*16\s*&&\s*[^\n;]*cm_n\s*==\s*16\s*&&\s*[^\n;]*cm_k\s*==\s*16", joined_rt_sub)
    )
    hardcoded_sg32_reject = bool(re.search(r"subgroup_size\s*!=\s*32", joined_rt_sub))

    sub_coop_shaders = [
        entry for entry in all_shaders
        if entry[4] and re.match(r"^(gemm|moe)/.*subtractive.*coop.*\.comp$", entry[0])
    ]
    non_dynamic_coop = []
    for entry in sub_coop_shaders:
        comp_path = os.path.join(BF16_ROOT, entry[0])
        comp_code = _strip_c_rust_comments(open(comp_path, "r", encoding="utf-8").read())
        if not all(tok in comp_code for tok in ("SPEC_CM_M", "SPEC_CM_N", "SPEC_CM_K")):
            non_dynamic_coop.append(f"{entry[0]}(missing SPEC_CM_M/N/K)")
        elif 64 not in entry[3]:
            non_dynamic_coop.append(f"{entry[0]}(audit_sg_sizes={entry[3]} missing S=64)")

    has_2d_tier_bc_sg_agnostic = any(
        (not entry[4])
        and tuple(entry[3]) == (8, 16, 32, 64)
        and re.match(r"^(gemv|gemm)/.*subtractive.*\.comp$", entry[0])
        and "draft" not in entry[0]
        for entry in all_shaders
    )
    has_draft_tier_bc_sg_agnostic = any(
        (not entry[4])
        and tuple(entry[3]) == (8, 16, 32, 64)
        and re.match(r"^gemv/.*draft.*subtractive.*\.comp$", entry[0])
        for entry in all_shaders
    )
    has_moe_tier_bc_sg_agnostic = any(
        (not entry[4])
        and tuple(entry[3]) == (8, 16, 32, 64)
        and re.match(r"^moe/.*subtractive.*\.comp$", entry[0])
        for entry in all_shaders
    )

    spec_sizing_gaps = []
    if hardcoded_cm16_only:
        spec_sizing_gaps.append("hardcoded cm == (16,16,16) gate in subtractive_seven_octave runtime")
    if hardcoded_sg32_reject:
        spec_sizing_gaps.append("hardcoded subgroup_size != 32 rejection in subtractive_seven_octave runtime")
    if non_dynamic_coop:
        spec_sizing_gaps.append("non-dynamic CoopMat shaders: " + ", ".join(non_dynamic_coop))
    if not has_2d_tier_bc_sg_agnostic:
        spec_sizing_gaps.append("missing 2D Verify Tier B/C S=(8,16,32,64) shader")
    if not has_draft_tier_bc_sg_agnostic:
        spec_sizing_gaps.append("missing N=1 Draft Tier B/C S=(8,16,32,64) shader")
    if not has_moe_tier_bc_sg_agnostic:
        spec_sizing_gaps.append("missing 3D MoE Tier B/C S=(8,16,32,64) shader")

    if spec_sizing_gaps:
        findings.append((
            "universal_vulkan13_spec_sizing",
            sub_mod_rel,
            "Core Rule 16 universal Vulkan 1.3+ dynamic sizing incomplete: " + "; ".join(spec_sizing_gaps),
        ))

    detected_keys = {(cid, rel) for cid, rel, _ in findings}
    stale_keys = sorted(set(active_allowlist.keys()) - detected_keys)

    allowlisted_active = []
    unallowlisted = []
    for check_id, rel, detail in findings:
        key = (check_id, rel)
        if not strict_no_allowlist and key in active_allowlist:
            allowlisted_active.append((check_id, rel, active_allowlist[key], detail))
        else:
            unallowlisted.append((check_id, rel, active_allowlist.get(key, FROZEN_INITIAL_ALLOWLIST.get(key, "UNALLOWLISTED")), detail))

    if strict_no_allowlist:
        msgs = [f"[{cid}] ({target}) {rel}: {det}" for cid, rel, target, det in unallowlisted]
        if active_allowlist:
            msgs.append(
                f"SLICE_CLEANUP_ALLOWLIST.json still holds {len(active_allowlist)} entries (--strict-no-allowlist requires 0)"
            )
        if msgs:
            raise AssertionError(
                f"Core Rules & FormatId 10 structural/naming gates failed (--strict-no-allowlist, {len(unallowlisted)} violation(s)):\n  "
                + "\n  ".join(msgs)
            )
        print("[GATE] Core Rules & FormatId 10 structural/naming gates: 0 violations, 0 allowlisted debt (--strict-no-allowlist PASS)")
        return

    if unallowlisted:
        msgs = [f"[{cid}] {rel}: {det}" for cid, rel, _, det in unallowlisted]
        raise AssertionError(
            f"Core Rules & FormatId 10 structural/naming gates failed ({len(unallowlisted)} un-allowlisted violation(s)):\n  "
            + "\n  ".join(msgs)
        )

    if stale_keys:
        msgs = [f"[{cid}] {rel} (was {active_allowlist[(cid, rel)]})" for cid, rel in stale_keys]
        raise AssertionError(
            f"SLICE_CLEANUP_ALLOWLIST.json contains {len(stale_keys)} stale resolved key(s) — delete them to ratchet debt down:\n  "
            + "\n  ".join(msgs)
        )

    if active_allowlist:
        by_slice = {}
        for _, _, target_slice, _ in allowlisted_active:
            by_slice[target_slice] = by_slice.get(target_slice, 0) + 1
        slice_summary = ", ".join(f"{k}: {v}" for k, v in sorted(by_slice.items())) or "0 active"
        print(
            f"[GATE] Core Rules & FormatId 10 structural/naming gates: 0 un-allowlisted violations, 0 stale keys "
            f"(SLICE_CLEANUP_ALLOWLIST.json active debt: {len(allowlisted_active)}/{len(FROZEN_INITIAL_ALLOWLIST)} -> {slice_summary})"
        )
    else:
        print("[GATE] Core Rules & FormatId 10 structural/naming gates: 0 violations, 0 allowlisted debt")


def run_radv_child(spv_path: str, n_bindings: int, local_x: int, sg_size: int, use_coop: bool, use_bf16: bool):
    vk = ctypes.CDLL("libvulkan.so.1")
    for fn, args in [
        ("vkCreateInstance", [ctypes.c_void_p]*3),
        ("vkEnumeratePhysicalDevices", [ctypes.c_void_p]*3),
        ("vkGetPhysicalDeviceFeatures2", [ctypes.c_void_p]*2),
        ("vkGetPhysicalDeviceProperties", [ctypes.c_void_p]*2),
        ("vkCreateDevice", [ctypes.c_void_p]*4),
        ("vkCreateDescriptorSetLayout", [ctypes.c_void_p]*4),
        ("vkCreatePipelineLayout", [ctypes.c_void_p]*4),
        ("vkCreateShaderModule", [ctypes.c_void_p]*4),
        ("vkCreateComputePipelines", [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]),
    ]:
        getattr(vk, fn).argtypes = args

    app = VkApplicationInfo(sType=VK_STRUCTURE_TYPE_APPLICATION_INFO, pApplicationName=b"nextgen_l0",
                            applicationVersion=1, pEngineName=b"nextgen", engineVersion=1,
                            apiVersion=make_api_version(1, 3, 0))
    ici = VkInstanceCreateInfo(sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, pApplicationInfo=ctypes.pointer(app))
    inst = ctypes.c_void_p()
    assert vk.vkCreateInstance(ctypes.byref(ici), None, ctypes.byref(inst)) == 0
    cnt = ctypes.c_uint32(0)
    vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(cnt), None)
    devs = (ctypes.c_void_p * cnt.value)()
    vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(cnt), devs)
    pdev = devs[0]
    for i in range(cnt.value):
        buf = (ctypes.c_char * 1024)()
        vk.vkGetPhysicalDeviceProperties(devs[i], buf)
        if b"RADV" in bytes(buf[:300]) or b"AMD" in bytes(buf[:300]):
            pdev = devs[i]
            break

    bf16_feat = VkPhysicalDeviceShaderBfloat16Features(
        sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR
    )
    cm_feat = VkPhysicalDeviceCoopMatFeatures(
        sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        pNext=ctypes.cast(ctypes.pointer(bf16_feat), ctypes.c_void_p) if use_bf16 else None,
    )
    v13_next = None
    if use_coop:
        v13_next = ctypes.cast(ctypes.pointer(cm_feat), ctypes.c_void_p)
    elif use_bf16:
        v13_next = ctypes.cast(ctypes.pointer(bf16_feat), ctypes.c_void_p)

    v13 = VkPhysicalDeviceVulkan13Features(sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
                                           pNext=v13_next)
    v12 = VkPhysicalDeviceVulkan12Features(sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                           pNext=ctypes.cast(ctypes.pointer(v13), ctypes.c_void_p))
    f2 = VkPhysicalDeviceFeatures2(sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                   pNext=ctypes.cast(ctypes.pointer(v12), ctypes.c_void_p))
    vk.vkGetPhysicalDeviceFeatures2(pdev, ctypes.byref(f2))

    exts = []
    if use_coop:
        exts.append(b"VK_KHR_cooperative_matrix")
    if use_bf16:
        exts.append(b"VK_KHR_shader_bfloat16")
    ext_arr = (ctypes.c_char_p * len(exts))(*exts) if exts else None
    prio = ctypes.c_float(1.0)
    qci = VkDeviceQueueCreateInfo(sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                  queueFamilyIndex=0, queueCount=1, pQueuePriorities=ctypes.pointer(prio))
    dci = VkDeviceCreateInfo(sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                             pNext=ctypes.cast(ctypes.pointer(f2), ctypes.c_void_p),
                             queueCreateInfoCount=1, pQueueCreateInfos=ctypes.pointer(qci),
                             enabledExtensionCount=len(exts), ppEnabledExtensionNames=ext_arr)
    dev = ctypes.c_void_p()
    assert vk.vkCreateDevice(pdev, ctypes.byref(dci), None, ctypes.byref(dev)) == 0

    bindings = (VkDescriptorSetLayoutBinding * n_bindings)(
        *[VkDescriptorSetLayoutBinding(b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, None) for b in range(n_bindings)]
    )
    dsl_ci = VkDescriptorSetLayoutCreateInfo(sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                             bindingCount=n_bindings, pBindings=bindings)
    dsl = ctypes.c_uint64()
    assert vk.vkCreateDescriptorSetLayout(dev, ctypes.byref(dsl_ci), None, ctypes.byref(dsl)) == 0

    pcr = VkPushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 0, 128)
    pl_ci = VkPipelineLayoutCreateInfo(sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                       setLayoutCount=1, pSetLayouts=ctypes.pointer(dsl),
                                       pushConstantRangeCount=1, pPushConstantRanges=ctypes.pointer(pcr))
    playout = ctypes.c_uint64()
    assert vk.vkCreatePipelineLayout(dev, ctypes.byref(pl_ci), None, ctypes.byref(playout)) == 0

    raw = open(spv_path, "rb").read()
    words = (ctypes.c_uint32 * (len(raw) // 4)).from_buffer_copy(raw)
    sm_ci = VkShaderModuleCreateInfo(sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                     codeSize=len(raw), pCode=words)
    smod = ctypes.c_uint64()
    assert vk.vkCreateShaderModule(dev, ctypes.byref(sm_ci), None, ctypes.byref(smod)) == 0

    storage_flags = 3 | (32 if use_bf16 else 0)
    spec_vals = (ctypes.c_uint32 * 6)(16, 16, 16, sg_size, storage_flags, local_x)
    entries = (VkSpecializationMapEntry * 6)(*[VkSpecializationMapEntry(i, i * 4, 4) for i in range(6)])
    spec_info = VkSpecializationInfo(mapEntryCount=6, pMapEntries=entries, dataSize=24,
                                     pData=ctypes.cast(spec_vals, ctypes.c_void_p))

    # Chain VkPipelineShaderStageRequiredSubgroupSizeCreateInfo on RADV-supported wave sizes (32, 64).
    req_sg_info = VkPipelineShaderStageRequiredSubgroupSizeCreateInfo(
        sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        pNext=None,
        requiredSubgroupSize=sg_size,
    )
    pin_hw_sg = sg_size in (32, 64)
    stage_flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT if (pin_hw_sg and local_x % sg_size == 0) else 0
    stage = VkPipelineShaderStageCreateInfo(
        sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        pNext=ctypes.cast(ctypes.pointer(req_sg_info), ctypes.c_void_p) if pin_hw_sg else None,
        flags=stage_flags,
        stage=VK_SHADER_STAGE_COMPUTE_BIT, module=smod, pName=b"main",
        pSpecializationInfo=ctypes.pointer(spec_info),
    )
    cp_ci = VkComputePipelineCreateInfo(sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                        stage=stage, layout=playout)
    pipe = ctypes.c_uint64()
    rc = vk.vkCreateComputePipelines(dev, ctypes.c_uint64(0), 1, ctypes.byref(cp_ci), None, ctypes.byref(pipe))
    assert rc == 0, f"vkCreateComputePipelines failed (sg_size={sg_size}, local_x={local_x}): {rc}"


def audit_one(entry_tuple):
    rel, layout_key, local_x, audit_sg_sizes, use_coop, use_bf16, max_vgprs, max_isa = entry_tuple
    src = os.path.join(BF16_ROOT, rel)
    stem = os.path.splitext(os.path.basename(rel))[0]
    spv = os.path.join(BIN_DIR, stem + ".spv")

    subprocess.run(["glslc", "-O", "--target-env=vulkan1.3", "--target-spv=spv1.6",
                    f"-I{INC_DIR}", src, "-o", spv], check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", spv], check=True)
    asm = subprocess.check_output(["spirv-dis", spv], text=True)

    floats = len(re.findall(r"\bOpTypeFloat\b", asm))
    divs = len(re.findall(r"\b(OpUDiv|OpSDiv|OpFDiv|OpUMod|OpSMod|OpSRem|OpFMod|OpFRem)\b", asm))
    fmas = len(re.findall(r"\bOpExtInst\b.*\bFma\b", asm))
    i64 = len(re.findall(r"\bOpCapability\s+Int64\b", asm))
    loc_id = len(re.findall(r"\bLocalSizeId\b", asm))

    assert floats == 0, f"{stem}: OpTypeFloat={floats} (strictly forbidden across all non-backbone shaders)"
    assert divs == 0, f"{stem}: Div/Mod={divs}"
    assert fmas == 0, f"{stem}: Fma={fmas}"
    assert i64 == 0, f"{stem}: Int64={i64}"
    assert loc_id >= 1, f"{stem}: LocalSizeId missing"

    per_sg = {}
    worst_vgprs = 0
    worst_pre = 0
    worst_lds = 0
    worst_isa = 0
    for sg_size in audit_sg_sizes:
        env = os.environ.copy()
        env["RADV_DEBUG"] = "shaderstats"
        env["MESA_SHADER_CACHE_DISABLE"] = "1"
        proc = subprocess.run([
            sys.executable, os.path.abspath(__file__), "--child",
            spv, str(LAYOUT_BINDINGS[layout_key]), str(local_x), str(sg_size),
            "1" if use_coop else "0", "1" if use_bf16 else "0",
        ], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.returncode == 0, f"{stem} (S={sg_size}) RADV failed:\n{proc.stdout}"

        def parse_int(pat):
            m = re.search(pat, proc.stdout)
            return int(m.group(1)) if m else -1

        vgprs = parse_int(r"\bVGPRs:\s*(\d+)")
        pre_vgprs = parse_int(r"Pre-Sched VGPRs:\s*(\d+)")
        spilled_v = parse_int(r"Spilled VGPRs:\s*(\d+)")
        spilled_s = parse_int(r"Spilled SGPRs:\s*(\d+)")
        lds = parse_int(r"LDS size:\s*(\d+)")
        code_sz = parse_int(r"Code size:\s*(\d+)")

        # On RDNA 4 (gfx1201):
        #   - Wave64 (S=64) and default-wave (S=8,16): 48 VGPRs = 100% occupancy (32 half-waves/SIMD),
        #     so physical VGPRs <= max_vgprs (48 GEMV / 72 GEMM) AND Pre-Sched VGPRs <= max_vgprs.
        #   - Wave32 (S=32 pinned via RequiredSubgroupSize): 16 Wave32 slots/SIMD x 96 VGPRs = 1536 VGPRs
        #     (100% MAX occupancy!), so ACO intentionally slack-schedules up to 96 physical VGPRs even for
        #     12-VGPR shaders; enforce Pre-Sched VGPRs <= max_vgprs AND physical VGPRs <= 96 (0 occupancy cliff).
        assert spilled_v == 0 and spilled_s == 0, f"{stem} (S={sg_size}): spills detected (V={spilled_v}, S={spilled_s})"
        assert lds <= 16384, f"{stem} (S={sg_size}): LDS {lds} > 16384"
        assert pre_vgprs <= max_vgprs, f"{stem} (S={sg_size}): Pre-Sched VGPRs {pre_vgprs} > {max_vgprs}"
        phys_vgpr_cap = 96 if (sg_size == 32 or use_coop) else max_vgprs
        assert vgprs <= phys_vgpr_cap, f"{stem} (S={sg_size}): VGPRs {vgprs} > {phys_vgpr_cap}"
        assert code_sz <= max_isa, f"{stem} (S={sg_size}): ISA {code_sz} > {max_isa}"

        per_sg[str(sg_size)] = {
            "vgprs": vgprs, "pre_sched_vgprs": pre_vgprs, "lds_bytes": lds, "isa_bytes": code_sz,
        }
        worst_vgprs = max(worst_vgprs, vgprs)
        worst_pre = max(worst_pre, pre_vgprs)
        worst_lds = max(worst_lds, lds)
        worst_isa = max(worst_isa, code_sz)

    entry = {
        "shader": stem, "layout": layout_key, "spv_bytes": os.path.getsize(spv),
        "vgprs": worst_vgprs, "pre_sched_vgprs": worst_pre, "lds_bytes": worst_lds, "isa_bytes": worst_isa,
        "audit_sg_sizes": list(audit_sg_sizes), "per_sg": per_sg,
        "spills": 0, "floats": floats, "divs": 0, "int64": 0, "local_size_id": loc_id,
    }
    sg_list = ",".join(str(s) for s in audit_sg_sizes)
    print(f"[PASS] {stem:32s} | S=[{sg_list:11s}] | VGPRs={worst_vgprs:2d} (Pre={worst_pre:2d}) | LDS={worst_lds:5d} B | ISA={worst_isa:5d} B | F={floats}")
    return entry


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--child":
        run_radv_child(
            sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]),
            sys.argv[6] == "1", sys.argv[7] == "1" if len(sys.argv) > 7 else False,
        )
        return

    args = sys.argv[1:]
    strict_no_allowlist = "--strict-no-allowlist" in args
    filtered_args = [a for a in args if a != "--strict-no-allowlist"]

    os.makedirs(BIN_DIR, exist_ok=True)
    all_shaders = load_all_shaders()
    scan_banned_preprocessor_branching()
    scan_core_rules_and_format10_gates(all_shaders, strict_no_allowlist=strict_no_allowlist)

    if len(filtered_args) >= 2 and filtered_args[0] == "--single":
        target = filtered_args[1]
        matched = [e for e in all_shaders if os.path.splitext(os.path.basename(e[0]))[0] == target]
        assert matched, f"unknown shader stem: {target}"
        audit_one(matched[0])
        return

    report = [audit_one(e) for e in all_shaders]
    out_json = os.path.join(ROOT, "NEXT_GEN_SPIRV_AUDIT.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nALL {len(report)}/{len(all_shaders)} NEXT-GEN BF16 SHADERS PASSED L0 MULTI-S SPIR-V + RADV gfx1201 GATES!")


if __name__ == "__main__":
    main()
