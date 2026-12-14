#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Standalone and `vLLM`-integrated end-to-end verification suite for `integrations/lsi4_vllm`
executing compressed `lsi4_desc` + `lsi4_planes` tensors through live `liblsi4.so`.

Chronological execution order in this script:
  1. Prepend `./integrations` and `./scripts` to `sys.path` and import `find_lsi4_bin` from
     `scripts/common/cli_runner.py` plus `Lsi4VllmConfig` / `Lsi4VllmLinearMethod` from `lsi4_vllm`.
  2. `main()`:
       - Verifies `"lsi4"` registration in `QUANTIZATION_METHODS` and `Lsi4VllmConfig` method routing.
       - Quantizes deterministic `16`-bit brain-float (`bfloat16`) `[128 x 256]` linear weight + bias
         and `[256 x 256]` `lm_head` vocabulary projection tensors via the real `bitlock` / `lsi4`
         command-line binary, verifies `Lsi4VllmLinearMethod.apply` parity against
         `torch.nn.functional.linear`, and audits cached `Lsi4LinearPlan` pointers plus
         `stream_sync_calls == 0` steady-state decode telemetry across both standard linear and
         `is_lm_head=True` Exact-Funnel layers.
       - When `test_models/qwen3_0_6b_bf16` is present on disk, verifies real `q_proj` execution parity.

Used by:
  - Phase verification gates (`python3 integrations/lsi4_vllm/test_vllm_plugin.py`).
Calls:
  - `scripts/common/cli_runner.py:find_lsi4_bin`
  - `integrations/lsi4_hf/abi.py` (`get_runtime_context`, `get_telemetry`, `reset_telemetry`,
    `torch_dtype_to_code`)
  - `integrations/lsi4_hf/companion_tensors.py` (`resolve_exec_placement`)
  - `integrations/lsi4_vllm` (`Lsi4VllmConfig`, `Lsi4VllmLinearMethod`, `_destroy_vllm_plan`)
  - `engine/target/release/bitlock` (`quantize-model` subprocess) and `liblsi4.so`
"""

from __future__ import annotations

import ctypes
import gc
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
INTEGRATIONS_DIR = ROOT_DIR / "integrations"
SCRIPTS_DIR = ROOT_DIR / "scripts"
for _path_entry in (str(INTEGRATIONS_DIR), str(SCRIPTS_DIR)):
    if _path_entry not in sys.path:
        sys.path.insert(0, _path_entry)

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from bitlock import (
    BitLockLinear,
    BitLockMoeExperts,
    BitLockMoeGroupedLinear,
    compute_lossless_topk_routing,
    prebuild_model_moe_plans,
)
from common.cli_runner import find_lsi4_bin
from lsi4_hf import BitLockMoeExperts as HfBitLockMoeExperts, Lsi4MoeExperts
from lsi4_hf.abi import (
    Lsi4MoeExpertTripletC,
    Lsi4MoeProjInputC,
    Lsi4RuntimeOpts,
    MEM_FLAG_ALL_HOST,
    MEM_FLAG_HIP_DATA_HOST_DESC,
    get_lib,
    get_runtime_context,
    get_telemetry,
    model_exec_moe_layer,
    model_prebuild_moe_plans,
    reset_telemetry,
    torch_dtype_to_code,
)
from lsi4_hf.companion_tensors import resolve_exec_placement
from lsi4_vllm import (
    HAS_VLLM,
    QUANTIZATION_METHODS,
    Lsi4VllmConfig,
    Lsi4VllmLinearMethod,
    Lsi4VllmMoeMethod,
)
from lsi4_vllm.linear_method import _destroy_vllm_plan
from lsi4_vllm.moe_method import _destroy_vllm_moe_plan

# Backward-compatible private alias retained for any external caller importing `_find_lsi4_bin`.
_find_lsi4_bin = find_lsi4_bin


def main() -> None:
    """
    Run `lsi4_vllm` plugin registration, CLI quantization, cached `Lsi4LinearPlan` lifecycle checks,
    zero-host-sync steady-state decode telemetry checks, and live `liblsi4.so` forward parity checks.

    Used by:
      - `__main__` script entrypoint.
    Calls:
      - `find_lsi4_bin`, `Lsi4VllmConfig`, `Lsi4VllmLinearMethod`, `_destroy_vllm_plan`,
        `reset_telemetry`, `get_telemetry`, `subprocess.run`, `safe_open`,
        `_run_moe_and_bitlock_equivalence_checks`.
    """
    assert "lsi4" in QUANTIZATION_METHODS
    cfg = Lsi4VllmConfig.from_config({"disabled_dtypes": ["fp4"], "accuracy_mode": "output_referred"})
    assert cfg.get_name() == "lsi4"
    assert torch.bfloat16 in cfg.get_supported_act_dtypes()

    dummy_linear = torch.nn.Linear(64, 64, bias=False)
    method = cfg.get_quant_method(dummy_linear, "model.layers.0.self_attn.q_proj")
    assert isinstance(method, Lsi4VllmLinearMethod)
    lm_method = cfg.get_quant_method(dummy_linear, "lm_head")
    assert isinstance(lm_method, Lsi4VllmLinearMethod) and lm_method.is_lm_head

    # Quantize deterministic 16-bit brain-float linear and `lm_head` tensors via the real `bitlock`/`lsi4` CLI.
    lsi4_bin = find_lsi4_bin(ROOT_DIR)
    with tempfile.TemporaryDirectory(prefix="lsi4_vllm_test_") as tmpd:
        tmp = Path(tmpd)
        in_dir = tmp / "in"
        out_dir = tmp / "out"
        in_dir.mkdir()
        torch.manual_seed(42)
        w = torch.randn((128, 256), dtype=torch.bfloat16)
        b = torch.randn((128,), dtype=torch.bfloat16)
        w_lm = torch.randn((256, 256), dtype=torch.bfloat16)
        save_file(
            {
                "model.layers.0.proj.weight": w,
                "model.layers.0.proj.bias": b,
                "lm_head.weight": w_lm,
            },
            str(in_dir / "model.safetensors"),
        )
        (in_dir / "config.json").write_text(
            '{"architectures":["Qwen3ForCausalLM"],"hidden_size":256,"vocab_size":256,"tie_word_embeddings":false}\n'
        )

        res = subprocess.run(
            [
                str(lsi4_bin),
                "quantize-model",
                "--input",
                str(in_dir),
                "--output",
                str(out_dir),
                "--format",
                "safetensors",
                "--accuracy-mode",
                "output_referred",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"lsi4 quantize-model failed:\n{res.stderr}\n{res.stdout}")

        with safe_open(str(out_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            desc_t = f.get_tensor("model.layers.0.proj.lsi4_desc")
            planes_t = f.get_tensor("model.layers.0.proj.lsi4_planes")
            bias_t = f.get_tensor("model.layers.0.proj.bias")
            lm_desc_t = f.get_tensor("lm_head.lsi4_desc")
            lm_planes_t = f.get_tensor("lm_head.lsi4_planes")

        quant_cfg = Lsi4VllmConfig(accuracy_mode="output_referred")
        layer = torch.nn.Module()
        method_default = quant_cfg.get_quant_method(layer, "model.layers.0.proj")
        method_default.create_weights(
            layer,
            input_size_per_partition=256,
            output_partition_sizes=[128],
            input_size=256,
            output_size=128,
            params_dtype=torch.bfloat16,
            planes_byte_len=planes_t.numel(),
        )
        layer.lsi4_desc.data.copy_(desc_t)
        layer.lsi4_planes.data.copy_(planes_t)
        method_default.process_weights_after_loading(layer)

        lm_layer = torch.nn.Module()
        method_lm = quant_cfg.get_quant_method(lm_layer, "lm_head")
        assert method_lm.is_lm_head
        method_lm.create_weights(
            lm_layer,
            input_size_per_partition=256,
            output_partition_sizes=[256],
            input_size=256,
            output_size=256,
            params_dtype=torch.bfloat16,
            planes_byte_len=lm_planes_t.numel(),
        )
        lm_layer.lsi4_desc.data.copy_(lm_desc_t)
        lm_layer.lsi4_planes.data.copy_(lm_planes_t)
        method_lm.process_weights_after_loading(lm_layer)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        layer = layer.to(device)
        lm_layer = lm_layer.to(device)
        bias_dev = bias_t.to(device)
        x = torch.randn((3, 256), dtype=torch.bfloat16, device=device)
        y_lsi4 = method_default.apply(layer, x, bias=bias_dev)
        y_ref = torch.nn.functional.linear(x, w.to(device), bias_dev)
        max_err = float((y_lsi4.float() - y_ref.float()).abs().max().item())
        rel_err = max_err / max(1e-6, float(y_ref.float().abs().max().item()))
        print(f"[lsi4_vllm] HAS_VLLM={HAS_VLLM}, device={device}, max_abs_diff={max_err:.6e}, rel_diff={rel_err:.6e}")
        assert rel_err < 2e-2, f"vLLM Lsi4Linear relative mismatch: {rel_err} (abs={max_err})"

        # Two-Plane ExactFunnel (`lm_head`) skips Plane-B residuals on provably dominated non-winning
        # vocabulary rows while evaluating surviving candidate rows (including the greedy Top-1 argmax)
        # to full precision and matching `lsi4_exec_lm_head_funnel_desc` bit-for-bit across all 256 rows.
        y_lm = method_lm.apply(lm_layer, x)
        y_lm_ref = torch.nn.functional.linear(x, w_lm.to(device))
        assert torch.equal(y_lm.argmax(dim=-1), y_lm_ref.argmax(dim=-1)), (
            f"vLLM lm_head greedy Top-1 argmax mismatch: {y_lm.argmax(dim=-1)} vs {y_lm_ref.argmax(dim=-1)}"
        )
        top_idx = y_lm_ref.argmax(dim=-1, keepdim=True)
        lm_top_err = float((y_lm.gather(-1, top_idx).float() - y_lm_ref.gather(-1, top_idx).float()).abs().max().item())
        lm_top_rel = lm_top_err / max(1e-6, float(y_lm_ref.float().abs().max().item()))
        assert lm_top_rel < 1e-2, f"vLLM lm_head Top-1 logit relative mismatch: {lm_top_rel} (abs={lm_top_err})"

        x_2d_lm = x.reshape(-1, 256).contiguous()
        lm_planes_c = lm_layer.lsi4_planes.contiguous()
        y_lm_desc = torch.empty_like(y_lm)
        lm_mem_flags, lm_stream_ptr, lm_dev_id, _, _ = resolve_exec_placement(x_2d_lm, lm_planes_c)
        lm_lib, lm_ctx = get_runtime_context(
            disabled_dtypes_mask=quant_cfg.disabled_dtypes_mask,
            backend_pref=quant_cfg.backend_pref,
            accuracy_mode=quant_cfg.accuracy_mode_code,
            device_id=lm_dev_id,
            vram_max=quant_cfg.vram_max,
            mem_max=getattr(quant_cfg, "max_memory", quant_cfg.mem_max),
        )
        lm_act_code = torch_dtype_to_code(x_2d_lm.dtype)
        rc_desc = lm_lib.lib.lsi4_exec_lm_head_funnel_desc(
            lm_ctx,
            ctypes.byref(lm_layer._lsi4_host_desc),
            ctypes.c_void_p(lm_planes_c.data_ptr()),
            lm_planes_c.numel(),
            None,
            ctypes.c_void_p(x_2d_lm.data_ptr()),
            ctypes.c_void_p(y_lm_desc.data_ptr()),
            lm_act_code,
            lm_act_code,
            int(x_2d_lm.shape[0]),
            lm_mem_flags,
            ctypes.c_void_p(lm_stream_ptr),
            None,
        )
        assert rc_desc == 0, f"lsi4_exec_lm_head_funnel_desc failed (rc={rc_desc}): {lm_lib.last_error()}"
        plan_vs_desc_diff = float((y_lm.float() - y_lm_desc.float()).abs().max().item())
        assert plan_vs_desc_diff == 0.0 and torch.equal(y_lm.view(torch.uint16), y_lm_desc.view(torch.uint16)), (
            f"Expected bit-exact 0.0 plan-vs-descriptor funnel diff across all 256 rows, got {plan_vs_desc_diff}"
        )

        # Verify 3D non-contiguous activation view handling through cached plans.
        x_3d_noncontig = torch.randn((2, 4, 256), dtype=torch.bfloat16, device=device)[:, ::2, :]
        assert not x_3d_noncontig.is_contiguous()
        y_3d = method_default.apply(layer, x_3d_noncontig, bias=bias_dev)
        y_3d_contig = method_default.apply(layer, x_3d_noncontig.contiguous(), bias=bias_dev)
        assert torch.equal(y_3d.view(torch.uint16), y_3d_contig.view(torch.uint16))
        y_3d_ref = torch.nn.functional.linear(x_3d_noncontig, w.to(device), bias_dev)
        err_3d = float((y_3d.float() - y_3d_ref.float()).abs().max().item())
        rel_err_3d = err_3d / max(1e-6, float(y_3d_ref.float().abs().max().item()))
        assert y_3d.shape == (2, 2, 128) and rel_err_3d < 2e-2, f"3D rel_err={rel_err_3d} (abs={err_3d})"

        if device == "cuda":
            assert getattr(layer, "_lsi4_plan_ptr", 0) != 0, "Expected compiled Lsi4LinearPlan on GPU linear layer"
            assert getattr(layer, "_lsi4_plan_is_funnel", True) is False
            assert getattr(lm_layer, "_lsi4_plan_ptr", 0) != 0, "Expected compiled Lsi4LinearPlan on GPU lm_head layer"
            assert getattr(lm_layer, "_lsi4_plan_is_funnel", False) is True

            # Pre-allocate decode step activations so steady-state forward passes perform zero host syncs.
            decode_xs = [torch.randn((1, 256), dtype=torch.bfloat16, device=device) for _ in range(4)]
            _ = method_default.apply(layer, decode_xs[0], bias=bias_dev)
            _ = method_lm.apply(lm_layer, decode_xs[0])
            torch.cuda.synchronize()
            reset_telemetry()

            plan_ptr_before = int(layer._lsi4_plan_ptr)
            lm_plan_ptr_before = int(lm_layer._lsi4_plan_ptr)
            for x_step in decode_xs:
                out_lin = method_default.apply(layer, x_step, bias=bias_dev)
                out_lm = method_lm.apply(lm_layer, x_step)
                assert out_lin.shape == (1, 128) and out_lm.shape == (1, 256)

            tel = get_telemetry()
            assert int(layer._lsi4_plan_ptr) == plan_ptr_before
            assert int(lm_layer._lsi4_plan_ptr) == lm_plan_ptr_before
            assert int(tel.stream_sync_calls) == 0, (
                f"Expected 0 stream_sync_calls across cached steady-state decode passes, got {tel.stream_sync_calls}"
            )
            print(
                f"[lsi4_vllm] cached GPU plans verified: linear_plan=0x{plan_ptr_before:x}, "
                f"lm_head_plan=0x{lm_plan_ptr_before:x}, stream_sync_calls={int(tel.stream_sync_calls)}"
            )

            # Verify load-time pre-compilation when weights already reside on GPU in process_weights_after_loading.
            pre_gpu_layer = torch.nn.Module()
            method_pre = quant_cfg.get_quant_method(pre_gpu_layer, "lm_head")
            method_pre.create_weights(
                pre_gpu_layer,
                input_size_per_partition=256,
                output_partition_sizes=[256],
                input_size=256,
                output_size=256,
                params_dtype=torch.bfloat16,
                planes_byte_len=lm_planes_t.numel(),
            )
            pre_gpu_layer = pre_gpu_layer.to(device)
            pre_gpu_layer.lsi4_desc.data.copy_(lm_desc_t.to(device))
            pre_gpu_layer.lsi4_planes.data.copy_(lm_planes_t.to(device))
            method_pre.process_weights_after_loading(pre_gpu_layer)
            assert getattr(pre_gpu_layer, "_lsi4_plan_ptr", 0) != 0

            _destroy_vllm_plan(pre_gpu_layer)
            assert getattr(pre_gpu_layer, "_lsi4_plan_ptr", 0) == 0
            del pre_gpu_layer
            gc.collect()

    real_st = ROOT_DIR / "test_models" / "qwen3_0_6b_bf16__lsi4_accuracy_mode_bh7" / "model.safetensors"
    if not real_st.is_file():
        real_st = ROOT_DIR / "test_models" / "qwen3_0_6b_bf16__lsi4" / "model.safetensors"
    orig_st = ROOT_DIR / "test_models" / "qwen3_0_6b_bf16" / "model.safetensors"
    if real_st.is_file() and orig_st.is_file():
        with safe_open(str(real_st), framework="pt", device="cpu") as f:
            desc_t = f.get_tensor("model.layers.0.self_attn.q_proj.lsi4_desc")
            planes_t = f.get_tensor("model.layers.0.self_attn.q_proj.lsi4_planes")
        with safe_open(str(orig_st), framework="pt", device="cpu") as f:
            w_orig = f.get_tensor("model.layers.0.self_attn.q_proj.weight")
        layer = torch.nn.Module()
        method_real = Lsi4VllmConfig().get_quant_method(layer, "model.layers.0.self_attn.q_proj")
        method_real.create_weights(
            layer,
            input_size_per_partition=1024,
            output_partition_sizes=[2048],
            input_size=1024,
            output_size=2048,
            params_dtype=torch.bfloat16,
            planes_byte_len=planes_t.numel(),
        )
        layer.lsi4_desc.data.copy_(desc_t)
        layer.lsi4_planes.data.copy_(planes_t)
        method_real.process_weights_after_loading(layer)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        layer = layer.to(device)
        torch.manual_seed(7)
        x = torch.randn((2, 1024), dtype=torch.bfloat16, device=device)
        y_real = method_real.apply(layer, x)
        y_ref_real = torch.nn.functional.linear(x, w_orig.to(device))
        real_err = float((y_real.float() - y_ref_real.float()).abs().max().item())
        assert y_real.shape == (2, 2048) and torch.isfinite(y_real).all() and real_err < 1e-2, f"real q_proj err={real_err}"
        print(f"[lsi4_vllm] real q_proj execution passed: shape={tuple(y_real.shape)}, max_abs_diff={real_err:.6e}")

    _run_moe_and_bitlock_equivalence_checks(lsi4_bin)
    print("[lsi4_vllm] PASSED")


def _ref_swiglu_moe(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """
    Exact IEEE-754 `FP32` / `BF16` reference SwiGLU Mixture-of-Experts evaluator.

    Used by:
      - `_run_moe_and_bitlock_equivalence_checks` in this script.
    Calls:
      - `torch.nn.functional.linear`, `torch.nn.functional.silu`
    """
    n_tok, hidden = x.shape
    num_exp = w_gate.shape[0]
    tk = topk_ids.shape[1]
    acc = torch.zeros((n_tok, hidden), dtype=torch.float32, device=x.device)
    for tok in range(n_tok):
        for slot in range(tk):
            eid = int(topk_ids[tok, slot].item())
            ew = float(topk_weights[tok, slot].item())
            if ew == 0.0 or eid < 0 or eid >= num_exp:
                continue
            xt = x[tok : tok + 1].to(dtype=torch.float32)
            g = torch.nn.functional.linear(xt, w_gate[eid].to(dtype=torch.float32))
            u = torch.nn.functional.linear(xt, w_up[eid].to(dtype=torch.float32))
            inter = (torch.nn.functional.silu(g) * u).to(dtype=x.dtype).to(dtype=torch.float32)
            d = torch.nn.functional.linear(inter, w_down[eid].to(dtype=torch.float32))
            acc[tok : tok + 1] = acc[tok : tok + 1] + d * ew
    return acc.to(dtype=x.dtype)


def _run_moe_and_bitlock_equivalence_checks(lsi4_bin: Path) -> None:
    """
    Verify C-ABI struct sizes, lossless `0..1` mode enforcement, `1D` `BF16` norm & router gate
    routing, `BitLockMoeExperts` (stacked, per-expert, and one-shot `lsi4_exec_moe_experts`),
    `Lsi4VllmMoeMethod` (stacked, per-expert, one-shot, `router_logits`, and `Lsi4MoeGroupedPlan`),
    `lsi4_model_prebuild_moe_plans` / `lsi4_model_exec_moe_layer`, `0` `.nonzero()` / `.item()`
    host syncs, `stream_sync_calls == 0`, and exact `abs_diff == 0.0` equivalence.

    Used by:
      - `main` in this script.
    Calls:
      - `Lsi4VllmConfig`, `Lsi4VllmLinearMethod`, `Lsi4VllmMoeMethod`, `BitLockMoeExperts`,
        `BitLockMoeGroupedLinear`, `BitLockLinear`, `prebuild_model_moe_plans`,
        `compute_lossless_topk_routing`, `_ref_swiglu_moe`, `get_lib`, `model_prebuild_moe_plans`,
        `model_exec_moe_layer`, `reset_telemetry`, `get_telemetry`, `_destroy_vllm_moe_plan`,
        `subprocess.run`, `safe_open`, `save_file`
    """
    assert ctypes.sizeof(Lsi4MoeProjInputC) == 40
    assert ctypes.sizeof(Lsi4MoeExpertTripletC) == 120
    assert BitLockMoeExperts is Lsi4MoeExperts and HfBitLockMoeExperts is Lsi4MoeExperts

    # 1. Verify lossless mode codes 0..1 only, 1D BF16 norm preservation, router gate, and MoE routing.
    cfg_strict = Lsi4VllmConfig(accuracy_mode="strict")
    cfg_compact = Lsi4VllmConfig(accuracy_mode="compact")
    assert cfg_strict.accuracy_mode_code == 0
    assert cfg_compact.accuracy_mode_code == 1
    try:
        _ = Lsi4VllmConfig(accuracy_mode="lossy_fp4")
        raise AssertionError("Expected ValueError for non-lossless accuracy_mode")
    except ValueError:
        pass

    norm_1d = torch.nn.LayerNorm(64, dtype=torch.bfloat16)
    assert cfg_compact.get_quant_method(norm_1d, "model.layers.0.input_layernorm") is None
    rms_stub = torch.nn.Module()
    rms_stub.register_parameter(
        "weight", torch.nn.Parameter(torch.ones(64, dtype=torch.bfloat16), requires_grad=False)
    )
    assert cfg_compact.get_quant_method(rms_stub, "model.layers.0.post_attention_layernorm") is None

    router_stub = torch.nn.Linear(64, 4, bias=False, dtype=torch.bfloat16)
    router_method = cfg_compact.get_quant_method(router_stub, "model.layers.0.mlp.gate")
    assert isinstance(router_method, Lsi4VllmLinearMethod)
    assert router_method.is_router_gate is True and router_method.is_lm_head is False

    moe_stub = torch.nn.Module()
    moe_stub.num_experts = 4
    moe_method_check = cfg_compact.get_quant_method(moe_stub, "model.layers.0.mlp.experts")
    assert isinstance(moe_method_check, Lsi4VllmMoeMethod)

    # 2. Quantize deterministic dyadic BF16 + random BF16 MoE + router + 1D norm tensors via bitlock CLI.
    num_experts = 16
    hidden_dim = 64
    inter_dim = 64
    n_tokens = 4
    top_k = 2
    device = "cuda" if torch.cuda.is_available() else "cpu"

    idx_3d = torch.arange(num_experts * inter_dim * hidden_dim, dtype=torch.int64).reshape(
        num_experts, inter_dim, hidden_dim
    )
    w_gate_dyadic = (((idx_3d * 5 + 3) % 5 - 2).to(torch.float32) * 0.0625).to(torch.bfloat16).contiguous()
    w_up_dyadic = (((idx_3d * 7 + 1) % 5 - 2).to(torch.float32) * 0.0625).to(torch.bfloat16).contiguous()
    w_down_dyadic = (
        (((idx_3d.transpose(1, 2).contiguous() * 11 + 2) % 5 - 2).to(torch.float32) * 0.0625)
        .to(torch.bfloat16)
        .contiguous()
    )
    r_idx = torch.arange(num_experts * hidden_dim, dtype=torch.int64).reshape(num_experts, hidden_dim)
    w_router = (((r_idx * 3 + 1) % 5 - 2).to(torch.float32) * 0.125).to(torch.bfloat16).contiguous()
    w_norm_1d = (torch.ones(hidden_dim, dtype=torch.float32) * 0.5).to(torch.bfloat16).contiguous()

    torch.manual_seed(123)
    # Non-dyadic arbitrary-mantissa BF16 weights bounded within <= 5 binary octaves ([0.0625, 1.0])
    # so strict lossless Matrix-Core tiles (subfmt 20/21, 0 slow VALU fallback) shrink [64, 64] below native BF16.
    def _rand_bounded_bf16(shape: tuple[int, ...]) -> torch.Tensor:
        """
        Sample non-dyadic `BF16` weights with random `±1` signs and continuous magnitudes in `[0.0625, 1.0]`.

        Used by:
          - `_run_moe_and_bitlock_equivalence_checks` in this script.
        Calls:
          - `torch.randint`, `torch.rand`
        """
        sgn = (torch.randint(0, 2, shape, dtype=torch.int32) * 2 - 1).to(torch.float32)
        mag = torch.rand(shape, dtype=torch.float32) * 0.9375 + 0.0625
        return (sgn * mag).to(torch.bfloat16).contiguous()

    w_gate_rand = _rand_bounded_bf16((num_experts, inter_dim, hidden_dim))
    w_up_rand = _rand_bounded_bf16((num_experts, inter_dim, hidden_dim))
    w_down_rand = _rand_bounded_bf16((num_experts, hidden_dim, inter_dim))

    with tempfile.TemporaryDirectory(prefix="lsi4_vllm_moe_") as tmpd:
        tmp = Path(tmpd)
        in_dir = tmp / "in"
        out_dir = tmp / "out"
        in_dir.mkdir()

        tensors_to_save: dict[str, torch.Tensor] = {
            "model.layers.0.input_layernorm.weight": w_norm_1d,
            "model.layers.0.mlp.gate.weight": w_router,
            "model.layers.0.mlp.stacked_experts.gate_proj.weight": w_gate_dyadic,
            "model.layers.0.mlp.stacked_experts.up_proj.weight": w_up_dyadic,
            "model.layers.0.mlp.stacked_experts.down_proj.weight": w_down_dyadic,
            "model.layers.1.mlp.stacked_experts.gate_proj.weight": w_gate_rand,
            "model.layers.1.mlp.stacked_experts.up_proj.weight": w_up_rand,
            "model.layers.1.mlp.stacked_experts.down_proj.weight": w_down_rand,
        }
        for e in range(num_experts):
            tensors_to_save[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = w_gate_dyadic[e].clone()
            tensors_to_save[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = w_up_dyadic[e].clone()
            tensors_to_save[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = w_down_dyadic[e].clone()
            tensors_to_save[f"model.layers.1.mlp.experts.{e}.gate_proj.weight"] = w_gate_rand[e].clone()
            tensors_to_save[f"model.layers.1.mlp.experts.{e}.up_proj.weight"] = w_up_rand[e].clone()
            tensors_to_save[f"model.layers.1.mlp.experts.{e}.down_proj.weight"] = w_down_rand[e].clone()

        save_file(tensors_to_save, str(in_dir / "model.safetensors"))
        (in_dir / "config.json").write_text(
            '{"architectures":["Qwen3MoeForCausalLM"],"hidden_size":64,"moe_intermediate_size":64,'
            '"num_experts":16,"num_experts_per_tok":2,"vocab_size":256,"tie_word_embeddings":false}\n'
        )

        res = subprocess.run(
            [
                str(lsi4_bin),
                "quantize-model",
                "--input",
                str(in_dir),
                "--output",
                str(out_dir),
                "--format",
                "safetensors",
                "--accuracy-mode",
                "strict",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"bitlock quantize-model (MoE) failed:\n{res.stderr}\n{res.stdout}")

        with safe_open(str(out_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            q_norm_1d = f.get_tensor("model.layers.0.input_layernorm.weight")
            assert q_norm_1d.dtype == torch.bfloat16 and torch.equal(q_norm_1d, w_norm_1d), (
                "1D BF16 norm must remain bit-identical BF16"
            )
            r_desc = f.get_tensor("model.layers.0.mlp.gate.lsi4_desc")
            r_planes = f.get_tensor("model.layers.0.mlp.gate.lsi4_planes")

            st0_g_desc = f.get_tensor("model.layers.0.mlp.stacked_experts.gate_proj.lsi4_desc")
            st0_g_planes = f.get_tensor("model.layers.0.mlp.stacked_experts.gate_proj.lsi4_planes")
            st0_u_desc = f.get_tensor("model.layers.0.mlp.stacked_experts.up_proj.lsi4_desc")
            st0_u_planes = f.get_tensor("model.layers.0.mlp.stacked_experts.up_proj.lsi4_planes")
            st0_d_desc = f.get_tensor("model.layers.0.mlp.stacked_experts.down_proj.lsi4_desc")
            st0_d_planes = f.get_tensor("model.layers.0.mlp.stacked_experts.down_proj.lsi4_planes")

            pe0 = [
                (
                    f.get_tensor(f"model.layers.0.mlp.experts.{e}.gate_proj.lsi4_desc"),
                    f.get_tensor(f"model.layers.0.mlp.experts.{e}.gate_proj.lsi4_planes"),
                    f.get_tensor(f"model.layers.0.mlp.experts.{e}.up_proj.lsi4_desc"),
                    f.get_tensor(f"model.layers.0.mlp.experts.{e}.up_proj.lsi4_planes"),
                    f.get_tensor(f"model.layers.0.mlp.experts.{e}.down_proj.lsi4_desc"),
                    f.get_tensor(f"model.layers.0.mlp.experts.{e}.down_proj.lsi4_planes"),
                )
                for e in range(num_experts)
            ]

            st1_g_desc = f.get_tensor("model.layers.1.mlp.stacked_experts.gate_proj.lsi4_desc")
            st1_g_planes = f.get_tensor("model.layers.1.mlp.stacked_experts.gate_proj.lsi4_planes")
            st1_u_desc = f.get_tensor("model.layers.1.mlp.stacked_experts.up_proj.lsi4_desc")
            st1_u_planes = f.get_tensor("model.layers.1.mlp.stacked_experts.up_proj.lsi4_planes")
            st1_d_desc = f.get_tensor("model.layers.1.mlp.stacked_experts.down_proj.lsi4_desc")
            st1_d_planes = f.get_tensor("model.layers.1.mlp.stacked_experts.down_proj.lsi4_planes")
            pe1 = [
                (
                    f.get_tensor(f"model.layers.1.mlp.experts.{e}.gate_proj.lsi4_desc"),
                    f.get_tensor(f"model.layers.1.mlp.experts.{e}.gate_proj.lsi4_planes"),
                    f.get_tensor(f"model.layers.1.mlp.experts.{e}.up_proj.lsi4_desc"),
                    f.get_tensor(f"model.layers.1.mlp.experts.{e}.up_proj.lsi4_planes"),
                    f.get_tensor(f"model.layers.1.mlp.experts.{e}.down_proj.lsi4_desc"),
                    f.get_tensor(f"model.layers.1.mlp.experts.{e}.down_proj.lsi4_planes"),
                )
                for e in range(num_experts)
            ]

        # Build BitLockMoeExperts (per-expert & stacked), BitLockMoeGroupedLinear, and Lsi4VllmMoeMethod layers.
        rt_opts_strict = {"accuracy_mode": 0}
        bl_moe_pe = BitLockMoeExperts(
            num_experts=num_experts,
            hidden_dim=hidden_dim,
            intermediate_dim=inter_dim,
            act_fn=torch.nn.SiLU(),
            dtype=torch.bfloat16,
            device="cpu",
            runtime_opts=rt_opts_strict,
            layer_name="layer0.experts",
        )
        for e in range(num_experts):
            gd, gp, ud, up_p, dd, dp = pe0[e]
            exp_sub = bl_moe_pe._modules[str(e)]
            g_lin = BitLockLinear(hidden_dim, inter_dim, planes_byte_len=gp.numel(), runtime_opts=rt_opts_strict)
            u_lin = BitLockLinear(hidden_dim, inter_dim, planes_byte_len=up_p.numel(), runtime_opts=rt_opts_strict)
            d_lin = BitLockLinear(inter_dim, hidden_dim, planes_byte_len=dp.numel(), runtime_opts=rt_opts_strict)
            g_lin.set_lsi4_payload(gd, gp)
            u_lin.set_lsi4_payload(ud, up_p)
            d_lin.set_lsi4_payload(dd, dp)
            exp_sub.gate_proj = g_lin
            exp_sub.up_proj = u_lin
            exp_sub.down_proj = d_lin

        bl_moe_st = BitLockMoeExperts.from_stacked(
            st0_g_desc,
            st0_g_planes,
            st0_u_desc,
            st0_u_planes,
            st0_d_desc,
            st0_d_planes,
            runtime_opts=rt_opts_strict,
            layer_name="layer0.stacked_experts",
        )
        bl_grouped = BitLockMoeGroupedLinear(
            num_experts=num_experts,
            in_features=hidden_dim,
            out_features=inter_dim,
            planes_byte_len=st0_g_planes.numel(),
            runtime_opts=rt_opts_strict,
            layer_name="layer0.grouped_gate",
        )
        bl_grouped.set_lsi4_payload(st0_g_desc, st0_g_planes)

        # Verify CPU BitLockMoeExperts before moving to GPU.
        x_idx = torch.arange(n_tokens * hidden_dim, dtype=torch.int64).reshape(n_tokens, hidden_dim)
        x_cpu = (((x_idx * 3 + 1) % 5 - 2).to(torch.float32) * 0.25).to(torch.bfloat16).contiguous()
        eids_cpu = torch.tensor([[2, 0], [1, 3], [3, 1], [2, 0]], dtype=torch.int32)
        ew_cpu = torch.tensor([[0.75, 0.25], [0.50, 0.50], [0.25, 0.75], [0.0, -0.0]], dtype=torch.float32)
        y_ref_cpu = _ref_swiglu_moe(x_cpu, w_gate_dyadic, w_up_dyadic, w_down_dyadic, eids_cpu, ew_cpu)
        y_bl_cpu = bl_moe_pe(x_cpu, eids_cpu, ew_cpu)
        cpu_diff = float((y_bl_cpu.float() - y_ref_cpu.float()).abs().max().item())
        assert cpu_diff == 0.0 and torch.equal(y_bl_cpu.view(torch.uint16), y_ref_cpu.view(torch.uint16)), (
            f"CPU BitLockMoeExperts expected exact 0.0 diff, got {cpu_diff}"
        )
        assert int(y_bl_cpu.view(torch.uint16)[3].to(torch.int32).max().item()) == 0, (
            "Zero-weight token 3 must be exact +0.0 (0x0000)"
        )

        # Move BitLock modules and vLLM layers onto active device (GPU on gfx1201).
        bl_moe_pe = bl_moe_pe.to(device)
        bl_moe_st = bl_moe_st.to(device)
        bl_grouped = bl_grouped.to(device)

        wrapper_model = torch.nn.Module()
        wrapper_model.norm = torch.nn.LayerNorm(hidden_dim, dtype=torch.bfloat16, device=device)
        r_lin_mod = BitLockLinear(
            hidden_dim,
            num_experts,
            planes_byte_len=r_planes.numel(),
            runtime_opts=rt_opts_strict,
            layer_name="model.layers.0.mlp.gate",
        )
        r_lin_mod.set_lsi4_payload(r_desc, r_planes)
        wrapper_model.add_module("gate", r_lin_mod.to(device))
        wrapper_model.experts = bl_moe_pe
        wrapper_model.stacked_experts = bl_moe_st
        moe_pre_stats = prebuild_model_moe_plans(wrapper_model)
        assert moe_pre_stats["moe_layers"] == 2 and moe_pre_stats["prebuilt_moe_plans"] == 2
        assert moe_pre_stats["router_gates"] == 1 and moe_pre_stats["norm_1d_layers"] >= 1

        # Build vLLM router + vLLM MoE layers (stacked, per-expert, and single-projection grouped).
        vllm_cfg = Lsi4VllmConfig(accuracy_mode="strict")
        vllm_router_layer = torch.nn.Module()
        vllm_router_method = vllm_cfg.get_quant_method(vllm_router_layer, "model.layers.0.mlp.gate")
        vllm_router_method.create_weights(
            vllm_router_layer,
            input_size_per_partition=hidden_dim,
            output_partition_sizes=[num_experts],
            input_size=hidden_dim,
            output_size=num_experts,
            params_dtype=torch.bfloat16,
            planes_byte_len=r_planes.numel(),
        )
        vllm_router_layer.lsi4_desc.data.copy_(r_desc)
        vllm_router_layer.lsi4_planes.data.copy_(r_planes)
        vllm_router_layer = vllm_router_layer.to(device)
        vllm_router_method.process_weights_after_loading(vllm_router_layer)

        vllm_moe_st = torch.nn.Module()
        vllm_moe_st.num_experts = num_experts
        vllm_moe_method = vllm_cfg.get_quant_method(vllm_moe_st, "model.layers.0.mlp.experts")
        assert isinstance(vllm_moe_method, Lsi4VllmMoeMethod)
        vllm_moe_method.create_weights(
            vllm_moe_st,
            num_experts=num_experts,
            hidden_size=hidden_dim,
            intermediate_size_per_partition=inter_dim,
            params_dtype=torch.bfloat16,
            swiglu=True,
            gate_planes_byte_len=st0_g_planes.numel(),
            up_planes_byte_len=st0_u_planes.numel(),
            down_planes_byte_len=st0_d_planes.numel(),
        )
        vllm_moe_st.gate_lsi4_desc.data.copy_(st0_g_desc)
        vllm_moe_st.gate_lsi4_planes.data.copy_(st0_g_planes)
        vllm_moe_st.up_lsi4_desc.data.copy_(st0_u_desc)
        vllm_moe_st.up_lsi4_planes.data.copy_(st0_u_planes)
        vllm_moe_st.down_lsi4_desc.data.copy_(st0_d_desc)
        vllm_moe_st.down_lsi4_planes.data.copy_(st0_d_planes)
        vllm_moe_st = vllm_moe_st.to(device)
        vllm_moe_method.process_weights_after_loading(vllm_moe_st)

        vllm_moe_pe = torch.nn.Module()
        vllm_moe_pe.num_experts = num_experts
        vllm_moe_method.create_weights(
            vllm_moe_pe,
            num_experts=num_experts,
            hidden_size=hidden_dim,
            intermediate_size_per_partition=inter_dim,
            params_dtype=torch.bfloat16,
            per_expert_planes_byte_lens=[(p[1].numel(), p[3].numel(), p[5].numel()) for p in pe0],
        )
        for e in range(num_experts):
            gd, gp, ud, up_p, dd, dp = pe0[e]
            getattr(vllm_moe_pe, f"expert_{e}_gate_lsi4_desc").data.copy_(gd)
            getattr(vllm_moe_pe, f"expert_{e}_gate_lsi4_planes").data.copy_(gp)
            getattr(vllm_moe_pe, f"expert_{e}_up_lsi4_desc").data.copy_(ud)
            getattr(vllm_moe_pe, f"expert_{e}_up_lsi4_planes").data.copy_(up_p)
            getattr(vllm_moe_pe, f"expert_{e}_down_lsi4_desc").data.copy_(dd)
            getattr(vllm_moe_pe, f"expert_{e}_down_lsi4_planes").data.copy_(dp)
        vllm_moe_pe = vllm_moe_pe.to(device)
        vllm_moe_method.process_weights_after_loading(vllm_moe_pe)

        vllm_moe_grp = torch.nn.Module()
        vllm_moe_grp.num_experts = num_experts
        vllm_moe_method.create_weights(
            vllm_moe_grp,
            num_experts=num_experts,
            hidden_size=hidden_dim,
            intermediate_size_per_partition=inter_dim,
            params_dtype=torch.bfloat16,
            planes_byte_len=st0_g_planes.numel(),
        )
        vllm_moe_grp.lsi4_desc.data.copy_(st0_g_desc)
        vllm_moe_grp.lsi4_planes.data.copy_(st0_g_planes)
        vllm_moe_grp = vllm_moe_grp.to(device)
        vllm_moe_method.process_weights_after_loading(vllm_moe_grp)

        x_dev = x_cpu.to(device)
        eids_dev = eids_cpu.to(device)
        ew_dev = ew_cpu.to(device)
        y_ref_dev = y_ref_cpu.to(device)

        y_pe = bl_moe_pe(x_dev, eids_dev, ew_dev)
        y_st = bl_moe_st(x_dev, eids_dev, ew_dev)
        y_os = bl_moe_pe.forward_oneshot(x_dev, eids_dev, ew_dev)
        y_vllm_st = vllm_moe_method.apply(vllm_moe_st, x_dev, ew_dev, eids_dev)
        y_vllm_pe = vllm_moe_method.apply(vllm_moe_pe, x_dev, ew_dev, eids_dev)
        y_vllm_os = vllm_moe_method.apply(vllm_moe_pe, x_dev, ew_dev, eids_dev, use_oneshot=True)
        y_grp_bl = bl_grouped(x_dev, eids_dev, ew_dev)
        y_grp_vllm = vllm_moe_method.apply(vllm_moe_grp, x_dev, ew_dev, eids_dev)

        for label, cand in (
            ("BitLockMoeExperts(per_expert)", y_pe),
            ("BitLockMoeExperts(stacked)", y_st),
            ("BitLockMoeExperts(oneshot)", y_os),
            ("Lsi4VllmMoeMethod(stacked)", y_vllm_st),
            ("Lsi4VllmMoeMethod(per_expert)", y_vllm_pe),
            ("Lsi4VllmMoeMethod(oneshot)", y_vllm_os),
        ):
            abs_d = float((cand.float() - y_ref_dev.float()).abs().max().item())
            assert abs_d == 0.0 and torch.equal(cand.view(torch.uint16), y_ref_dev.view(torch.uint16)), (
                f"{label} expected bit-exact abs_diff == 0.0, got {abs_d}"
            )
        assert torch.equal(y_grp_bl.view(torch.uint16), y_grp_vllm.view(torch.uint16))

        # Verify lossless router gate + lossless top_k routing parity (abs_diff == 0.0).
        r_logits = vllm_router_method.apply(vllm_router_layer, x_dev)
        r_logits_ref = torch.nn.functional.linear(x_dev.float(), w_router.to(device).float()).to(torch.bfloat16)
        router_diff = float((r_logits.float() - r_logits_ref.float()).abs().max().item())
        assert router_diff == 0.0, f"Router gate expected abs_diff == 0.0, got {router_diff}"
        routed_w, routed_ids = compute_lossless_topk_routing(r_logits, top_k=top_k, norm_topk_prob=True)
        y_routed_bl = bl_moe_pe(x_dev, routed_ids, routed_w)
        y_routed_vllm = vllm_moe_method.apply(
            vllm_moe_st, x_dev, router_logits=r_logits, top_k=top_k, renormalize=True
        )
        assert torch.equal(y_routed_bl.view(torch.uint16), y_routed_vllm.view(torch.uint16))

        # Verify random BF16 MoE bit-identity across BitLockMoeExperts, Lsi4VllmMoeMethod, and lsi4_exec_moe_experts.
        bl_moe_rand = BitLockMoeExperts.from_stacked(
            st1_g_desc,
            st1_g_planes,
            st1_u_desc,
            st1_u_planes,
            st1_d_desc,
            st1_d_planes,
            runtime_opts=rt_opts_strict,
            layer_name="layer1.stacked_experts",
        ).to(device)
        vllm_moe_rand = torch.nn.Module()
        vllm_moe_rand.num_experts = num_experts
        vllm_moe_method.create_weights(
            vllm_moe_rand,
            num_experts=num_experts,
            hidden_size=hidden_dim,
            intermediate_size_per_partition=inter_dim,
            params_dtype=torch.bfloat16,
            per_expert_planes_byte_lens=[(p[1].numel(), p[3].numel(), p[5].numel()) for p in pe1],
        )
        for e in range(num_experts):
            gd, gp, ud, up_p, dd, dp = pe1[e]
            getattr(vllm_moe_rand, f"expert_{e}_gate_lsi4_desc").data.copy_(gd)
            getattr(vllm_moe_rand, f"expert_{e}_gate_lsi4_planes").data.copy_(gp)
            getattr(vllm_moe_rand, f"expert_{e}_up_lsi4_desc").data.copy_(ud)
            getattr(vllm_moe_rand, f"expert_{e}_up_lsi4_planes").data.copy_(up_p)
            getattr(vllm_moe_rand, f"expert_{e}_down_lsi4_desc").data.copy_(dd)
            getattr(vllm_moe_rand, f"expert_{e}_down_lsi4_planes").data.copy_(dp)
        vllm_moe_rand = vllm_moe_rand.to(device)
        vllm_moe_method.process_weights_after_loading(vllm_moe_rand)

        x_rand = torch.randn((5, hidden_dim), dtype=torch.bfloat16, device=device)
        y_rand_bl = bl_moe_rand(x_rand, routed_ids[:1].expand(5, -1).contiguous(), routed_w[:1].expand(5, -1).contiguous())
        y_rand_os = bl_moe_rand.forward_oneshot(
            x_rand, routed_ids[:1].expand(5, -1).contiguous(), routed_w[:1].expand(5, -1).contiguous()
        )
        y_rand_vllm = vllm_moe_method.apply(
            vllm_moe_rand,
            x_rand,
            routed_w[:1].expand(5, -1).contiguous(),
            routed_ids[:1].expand(5, -1).contiguous(),
        )
        assert torch.equal(y_rand_bl.view(torch.uint16), y_rand_os.view(torch.uint16))
        assert torch.equal(y_rand_bl.view(torch.uint16), y_rand_vllm.view(torch.uint16))
        y_rand_ref = _ref_swiglu_moe(
            x_rand,
            w_gate_rand.to(device),
            w_up_rand.to(device),
            w_down_rand.to(device),
            routed_ids[:1].expand(5, -1).contiguous(),
            routed_w[:1].expand(5, -1).contiguous(),
        )
        rand_rel = float((y_rand_bl.float() - y_rand_ref.float()).abs().max().item()) / max(
            1e-6, float(y_rand_ref.float().abs().max().item())
        )
        assert rand_rel < 1e-2, f"Random BF16 MoE rel_err={rand_rel}"

        # Verify C-ABI model-handle MoE prebuild + layer execution (`lsi4_model_prebuild_moe_plans` / `lsi4_model_exec_moe_layer`).
        lib_h = get_lib()
        m_opts = Lsi4RuntimeOpts()
        lib_h.lib.lsi4_runtime_opts_default(ctypes.byref(m_opts))
        m_opts.size_bytes = ctypes.sizeof(Lsi4RuntimeOpts)
        m_opts.accuracy_mode = 0
        m_opts.flags = 0b11
        model_handle = ctypes.c_void_p(0)
        rc_open = lib_h.lib.lsi4_model_open(
            str(out_dir).encode("utf-8"), ctypes.byref(m_opts), ctypes.byref(model_handle)
        )
        assert rc_open == 0 and model_handle.value, f"lsi4_model_open failed: {lib_h.last_error()}"
        try:
            n_prebuilt = model_prebuild_moe_plans(model_handle, lib=lib_h)
            assert n_prebuilt >= 2, f"Expected >= 2 prebuilt MoE plans, got {n_prebuilt}"
            y_mhandle = torch.empty_like(y_pe)
            mh_mem = MEM_FLAG_HIP_DATA_HOST_DESC if device == "cuda" else MEM_FLAG_ALL_HOST
            mh_stream = int(torch.cuda.current_stream(x_dev.device).cuda_stream) if device == "cuda" else 0
            model_exec_moe_layer(
                model_ptr=model_handle,
                layer_prefix="model.layers.0.mlp.experts",
                x_ptr=int(x_dev.data_ptr()),
                expert_ids_ptr=int(eids_dev.data_ptr()),
                expert_weights_ptr=int(ew_dev.data_ptr()),
                y_ptr=int(y_mhandle.data_ptr()),
                act_dtype=torch_dtype_to_code(x_dev.dtype),
                out_dtype=torch_dtype_to_code(x_dev.dtype),
                n_tokens=n_tokens,
                top_k=top_k,
                mem_flags=mh_mem,
                hip_stream=mh_stream,
                lib=lib_h,
            )
            mh_diff = float((y_mhandle.float() - y_ref_dev.float()).abs().max().item())
            assert mh_diff == 0.0, f"lsi4_model_exec_moe_layer expected abs_diff == 0.0, got {mh_diff}"
        finally:
            lib_h.lib.lsi4_model_close(model_handle)

        # Steady-state GPU zero-sync + zero-.nonzero()/.item() guard across all MoE paths.
        if device == "cuda":
            step_xs = [torch.randn((2, hidden_dim), dtype=torch.bfloat16, device=device) for _ in range(4)]
            # Warmup once so workspaces and one-shot caches are allocated.
            _r0 = vllm_router_method.apply(vllm_router_layer, step_xs[0])
            _w0, _i0 = compute_lossless_topk_routing(_r0, top_k=top_k)
            _ = bl_moe_pe(step_xs[0], _i0, _w0)
            _ = bl_moe_st(step_xs[0], _i0, _w0)
            _ = bl_moe_pe.forward_oneshot(step_xs[0], _i0, _w0)
            _ = vllm_moe_method.apply(vllm_moe_st, step_xs[0], _w0, _i0)
            _ = vllm_moe_method.apply(vllm_moe_pe, step_xs[0], _w0, _i0)
            _ = vllm_moe_method.apply(vllm_moe_grp, step_xs[0], _w0, _i0)
            torch.cuda.synchronize()
            reset_telemetry()

            orig_nonzero = torch.Tensor.nonzero
            orig_item = torch.Tensor.item

            def _forbid_nonzero(self_t: torch.Tensor, *a: object, **kw: object) -> torch.Tensor:
                """
                Raise `AssertionError` if `.nonzero()` is invoked during steady-state GPU MoE execution.

                Used by:
                  - Monkeypatch guard on `torch.Tensor.nonzero` in `_run_moe_and_bitlock_equivalence_checks`.
                Calls:
                  - Raises `AssertionError` (`0` external calls).
                """
                raise AssertionError("Forbidden .nonzero() host sync during steady-state MoE forward!")

            def _forbid_item(self_t: torch.Tensor) -> float:
                """
                Raise `AssertionError` if `.item()` is invoked during steady-state GPU MoE execution.

                Used by:
                  - Monkeypatch guard on `torch.Tensor.item` in `_run_moe_and_bitlock_equivalence_checks`.
                Calls:
                  - Raises `AssertionError` (`0` external calls).
                """
                raise AssertionError("Forbidden .item() host sync during steady-state MoE forward!")

            pe_plan_before = int(bl_moe_pe._plan_ptr)
            vllm_plan_before = int(vllm_moe_pe._lsi4_moe_plan_ptr)
            assert pe_plan_before != 0 and vllm_plan_before != 0

            torch.Tensor.nonzero = _forbid_nonzero  # type: ignore[method-assign]
            torch.Tensor.item = _forbid_item  # type: ignore[method-assign]
            try:
                for xs in step_xs:
                    rl = vllm_router_method.apply(vllm_router_layer, xs)
                    tw, ti = compute_lossless_topk_routing(rl, top_k=top_k)
                    o1 = bl_moe_pe(xs, ti, tw)
                    o2 = bl_moe_st(xs, ti, tw)
                    o3 = bl_moe_pe.forward_oneshot(xs, ti, tw)
                    o4 = vllm_moe_method.apply(vllm_moe_st, xs, tw, ti)
                    o5 = vllm_moe_method.apply(vllm_moe_pe, xs, router_logits=rl, top_k=top_k)
                    o6 = vllm_moe_method.apply(vllm_moe_grp, xs, tw, ti)
                    assert o1.shape == (2, hidden_dim) and o2.shape == (2, hidden_dim)
                    assert o3.shape == (2, hidden_dim) and o4.shape == (2, hidden_dim)
                    assert o5.shape == (2, hidden_dim) and o6.shape == (2, inter_dim)
            finally:
                torch.Tensor.nonzero = orig_nonzero  # type: ignore[method-assign]
                torch.Tensor.item = orig_item  # type: ignore[method-assign]

            moe_tel = get_telemetry()
            assert int(bl_moe_pe._plan_ptr) == pe_plan_before
            assert int(vllm_moe_pe._lsi4_moe_plan_ptr) == vllm_plan_before
            assert int(moe_tel.stream_sync_calls) == 0, (
                f"Expected 0 stream_sync_calls across MoE decode steps, got {moe_tel.stream_sync_calls}"
            )
            assert int(moe_tel.matrix_core_launches) > 0
            assert int(moe_tel.hipblaslt_float_launches) == 0
            assert int(moe_tel.scratch_unpack_launches) == 0
            print(
                f"[lsi4_vllm] BitLockMoeExperts & Lsi4VllmMoeMethod verified: abs_diff=0.0, "
                f"mc_launches={int(moe_tel.matrix_core_launches)}, stream_sync_calls={int(moe_tel.stream_sync_calls)}"
            )

        # Clean up explicit MoE plan handles.
        bl_moe_pe.close()
        bl_moe_st.close()
        bl_moe_rand.close()
        bl_grouped.close()
        _destroy_vllm_moe_plan(vllm_moe_st)
        _destroy_vllm_moe_plan(vllm_moe_pe)
        _destroy_vllm_moe_plan(vllm_moe_grp)
        _destroy_vllm_moe_plan(vllm_moe_rand)
        assert bl_moe_pe._plan_ptr == 0 and vllm_moe_pe._lsi4_moe_plan_ptr == 0
        gc.collect()


if __name__ == "__main__":
    main()
