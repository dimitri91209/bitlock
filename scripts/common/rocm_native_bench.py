#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Native PyTorch ROCm FP8 (`torch._scaled_mm`) and W8A8 INT8 (`torch._int_mm`) model builders
for honest native-dtype throughput baselines without BitLock wrappers or FP32 weight upcasting.

Used by:
  - `scripts/run_canonical_benchmark.py` (`--hf-worker` subprocess)
Calls:
  - `bitlock.safetensors_utils.{read_safetensors_header, resolve_config_dtype}`
  - `torch`, `transformers`, `safetensors.safe_open`
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM

_REPO_ROOT = Path(__file__).resolve().parents[2]
_INTEGRATIONS_DIR = _REPO_ROOT / "integrations"
if str(_INTEGRATIONS_DIR) not in sys.path:
    sys.path.insert(0, str(_INTEGRATIONS_DIR))

from bitlock.safetensors_utils import (  # type: ignore[import-not-found]
    read_safetensors_header,
    resolve_config_dtype,
)


class _NativeRocmFp8Linear(nn.Module):
    """Native ROCm FP8 E4M3 linear layer backed by `torch._scaled_mm` (`hipBLASLt`)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        input_scale: torch.Tensor | None,
        bias: torch.Tensor | None,
        compute_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        w_contig = weight.contiguous()
        self.register_buffer("w_col_major", w_contig.t(), persistent=False)
        self.register_buffer(
            "scale_b",
            weight_scale.to(dtype=torch.float32).reshape(1).contiguous(),
            persistent=False,
        )
        if input_scale is not None:
            sa_f32 = input_scale.to(dtype=torch.float32).reshape(1).contiguous()
            inv_sa = (1.0 / sa_f32).to(dtype=compute_dtype).reshape(1).contiguous()
            self.register_buffer("scale_a", sa_f32, persistent=False)
            self.register_buffer("inv_input_scale", inv_sa, persistent=False)
        else:
            self.register_buffer("scale_a", None, persistent=False)
            self.register_buffer("inv_input_scale", None, persistent=False)
        self.register_buffer(
            "bias_buf",
            bias.to(dtype=compute_dtype).contiguous() if bias is not None else None,
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(-1, self.in_features)
        m_rows = int(x_2d.shape[0])
        if self.scale_a is not None and self.inv_input_scale is not None:
            scale_a = self.scale_a
            x_fp8 = (x_2d * self.inv_input_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        else:
            scale_a = (x_2d.abs().amax().to(torch.float32).clamp(min=1e-12) * (1.0 / 448.0)).reshape(1)
            x_fp8 = (x_2d.to(torch.float32) / scale_a).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

        if m_rows == 1 or (m_rows % 16) == 0:
            out = torch._scaled_mm(
                x_fp8,
                self.w_col_major,
                scale_a=scale_a,
                scale_b=self.scale_b,
                out_dtype=x.dtype,
            )
        else:
            m_pad = ((m_rows + 15) // 16) * 16
            x_pad = torch.nn.functional.pad(x_fp8, (0, 0, 0, m_pad - m_rows))
            out = torch._scaled_mm(
                x_pad,
                self.w_col_major,
                scale_a=scale_a,
                scale_b=self.scale_b,
                out_dtype=x.dtype,
            )[:m_rows]
        if self.bias_buf is not None:
            out = out + self.bias_buf
        return out.view(*x.shape[:-1], self.out_features)


class _NativeRocmInt8Linear(nn.Module):
    """Native ROCm W8A8 INT8 linear layer backed by `torch._int_mm` (`hipBLASLt`)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
        compute_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        dev = weight.device
        self.register_buffer("w_t", weight.t().contiguous(), persistent=False)
        ws_f32 = weight_scale.to(dtype=torch.float32)
        if ws_f32.numel() == 1:
            ws_view = ws_f32.reshape(1, 1).contiguous()
        else:
            ws_view = ws_f32.reshape(1, self.out_features).contiguous()
        self.register_buffer("weight_scale_f32", ws_view, persistent=False)
        self.register_buffer(
            "decode_pad_x",
            torch.zeros((32, self.in_features), dtype=torch.int8, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "bias_buf",
            bias.to(dtype=compute_dtype).contiguous() if bias is not None else None,
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(-1, self.in_features)
        m_rows = int(x_2d.shape[0])
        x_f32 = x_2d.to(torch.float32)
        amax = x_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        x_scale = amax * (1.0 / 127.0)
        x_i8 = torch.round(x_f32 * (127.0 / amax)).clamp(-128.0, 127.0).to(torch.int8)

        if m_rows == 1:
            self.decode_pad_x[0].copy_(x_i8[0])
            y_i32 = torch._int_mm(self.decode_pad_x, self.w_t)[:1]
        elif m_rows < 32:
            x_pad = torch.nn.functional.pad(x_i8, (0, 0, 0, 32 - m_rows))
            y_i32 = torch._int_mm(x_pad, self.w_t)[:m_rows]
        else:
            y_i32 = torch._int_mm(x_i8, self.w_t)

        out = (y_i32.to(torch.float32) * (x_scale * self.weight_scale_f32)).to(x.dtype)
        if self.bias_buf is not None:
            out = out + self.bias_buf
        return out.view(*x.shape[:-1], self.out_features)


class _NativeRocmOlmoeExperts(nn.Module):
    """Native ROCm OlmoeExperts backed by per-expert FP8/INT8 ROCm linear modules."""

    def __init__(
        self,
        num_experts: int,
        hidden_act: str,
        gate_modules: dict[int, nn.Module],
        up_modules: dict[int, nn.Module],
        down_modules: dict[int, nn.Module],
    ) -> None:
        super().__init__()
        from transformers.activations import ACT2FN

        self.num_experts = int(num_experts)
        self.act_fn = ACT2FN[hidden_act]
        self.gate_projs = nn.ModuleList([gate_modules[idx] for idx in range(self.num_experts)])
        self.up_projs = nn.ModuleList([up_modules[idx] for idx in range(self.num_experts)])
        self.down_projs = nn.ModuleList([down_modules[idx] for idx in range(self.num_experts)])

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_id = int(expert_idx[0].item())
            if expert_id >= self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_id])
            current_state = hidden_states[token_idx]
            gate = self.gate_projs[expert_id](current_state)
            up = self.up_projs[expert_id](current_state)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = self.down_projs[expert_id](current_hidden_states)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states


def native_rocm_timing_mode_for_dir(orig_dir: Path, device: str) -> str:
    """Classify the native-dtype ROCm benchmark backend for `orig_dir` on `device`."""
    if str(device) == "cpu":
        return "cpu_oracle"
    cfg = AutoConfig.from_pretrained(str(orig_dir), local_files_only=True)
    qcfg = getattr(cfg, "quantization_config", None) or getattr(cfg, "compression_config", None) or {}
    q_method = qcfg.get("quant_method") if isinstance(qcfg, dict) else None
    src_dtype_tag = getattr(cfg, "bitlock_source_dtype", None)
    if q_method is None and src_dtype_tag not in ("F8_E5M2", "U8"):
        return "pytorch_rocm_hipblaslt"

    for sf in sorted(orig_dir.glob("*.safetensors")):
        hdr = read_safetensors_header(sf)
        if any(k.endswith(".qweight") for k in hdr if k != "__metadata__"):
            return "skipped_no_pytorch_rocm_gptq_gidx_kernel_on_gfx1201"
        if any(
            k.endswith(".weight_packed") or k.endswith(".weight_global_scale") or k.endswith(".weight_scale_2")
            for k in hdr
            if k != "__metadata__"
        ):
            return "skipped_no_rdna4_hw_fp4_or_pytorch_rocm_nvfp4_kernel"
        for k, meta in hdr.items():
            if k == "__metadata__" or not isinstance(meta, dict) or not k.endswith(".weight"):
                continue
            pfx = k[: -len(".weight")]
            dt_str = str(meta.get("dtype", ""))
            if dt_str == "F8_E4M3" and f"{pfx}.weight_scale" in hdr:
                return "pytorch_rocm_scaled_mm"
            if dt_str == "I8" and f"{pfx}.weight_scale" in hdr and f"{pfx}.qzeros" not in hdr:
                return "pytorch_rocm_int_mm"
    return "skipped_unsupported_pytorch_rocm_prequant_layout"


def build_native_rocm_bench_model(
    orig_dir: Path,
    model_key: str,
    device: str = "cuda",
) -> tuple[AutoModelForCausalLM | None, str]:
    """Build a native-dtype PyTorch ROCm model for FP8 (`_scaled_mm`) or INT8 (`_int_mm`)."""
    mode = native_rocm_timing_mode_for_dir(orig_dir, device)
    if mode.startswith("skipped_"):
        return None, mode

    cfg = AutoConfig.from_pretrained(str(orig_dir), local_files_only=True)
    compute_dt = resolve_config_dtype(cfg, allow_float64=False)
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    if hasattr(cfg, "compression_config"):
        delattr(cfg, "compression_config")

    raw_sd: dict[str, torch.Tensor] = {}
    for sf in sorted(orig_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                raw_sd[k] = f.get_tensor(k)

    prefixes = {k[: -len(".weight")] for k in raw_sd if k.endswith(".weight")}
    plain_sd: dict[str, torch.Tensor] = {}
    rocm_mods: dict[str, nn.Module] = {}

    for pfx in sorted(prefixes):
        w = raw_sd[f"{pfx}.weight"]
        bias_t = raw_sd.get(f"{pfx}.bias")
        b_dev = bias_t.to(device=device, dtype=compute_dt) if bias_t is not None else None
        if mode == "pytorch_rocm_scaled_mm" and f"{pfx}.weight_scale" in raw_sd and w.dtype == torch.float8_e4m3fn:
            in_sc = raw_sd.get(f"{pfx}.input_scale")
            rocm_mods[pfx] = _NativeRocmFp8Linear(
                in_features=int(w.shape[1]),
                out_features=int(w.shape[0]),
                weight=w.to(device=device),
                weight_scale=raw_sd[f"{pfx}.weight_scale"].to(device=device),
                input_scale=in_sc.to(device=device) if in_sc is not None else None,
                bias=b_dev,
                compute_dtype=compute_dt,
            )
        elif mode == "pytorch_rocm_int_mm" and f"{pfx}.weight_scale" in raw_sd and w.dtype == torch.int8:
            rocm_mods[pfx] = _NativeRocmInt8Linear(
                in_features=int(w.shape[1]),
                out_features=int(w.shape[0]),
                weight=w.to(device=device),
                weight_scale=raw_sd[f"{pfx}.weight_scale"].to(device=device),
                bias=b_dev,
                compute_dtype=compute_dt,
            )
        else:
            plain_sd[f"{pfx}.weight"] = w.to(compute_dt)
            if bias_t is not None:
                plain_sd[f"{pfx}.bias"] = bias_t.to(compute_dt)

    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING

    model_cls = MODEL_FOR_CAUSAL_LM_MAPPING[type(cfg)]
    with torch.device("meta"):
        model = model_cls(cfg)

    split_expert_re = re.compile(r"^(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)$")
    split_expert_mods: dict[str, dict[str, dict[int, nn.Module]]] = {}

    for pfx, mod in rocm_mods.items():
        match = split_expert_re.match(pfx)
        if match is not None:
            experts_parent, expert_id_str, proj_name = match.groups()
            by_proj = split_expert_mods.setdefault(
                experts_parent, {"gate_proj": {}, "up_proj": {}, "down_proj": {}}
            )
            by_proj[proj_name][int(expert_id_str)] = mod
            continue
        model.set_submodule(pfx, mod)

    for experts_parent, by_proj in split_expert_mods.items():
        num_experts = int(getattr(cfg, "num_local_experts", None) or getattr(cfg, "num_experts", 0))
        if (
            num_experts > 0
            and len(by_proj["gate_proj"]) == num_experts
            and len(by_proj["up_proj"]) == num_experts
            and len(by_proj["down_proj"]) == num_experts
        ):
            model.set_submodule(
                experts_parent,
                _NativeRocmOlmoeExperts(
                    num_experts=num_experts,
                    hidden_act=str(getattr(cfg, "hidden_act", "silu")),
                    gate_modules=by_proj["gate_proj"],
                    up_modules=by_proj["up_proj"],
                    down_modules=by_proj["down_proj"],
                ),
            )

    if (
        getattr(cfg, "tie_word_embeddings", False)
        and "lm_head.weight" not in plain_sd
        and "model.embed_tokens.weight" in plain_sd
    ):
        plain_sd["lm_head.weight"] = plain_sd["model.embed_tokens.weight"]
    for name, _p in list(model.named_parameters(remove_duplicate=False)):
        if name in plain_sd:
            mod_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(mod_name) if mod_name else model
            parent._parameters[attr] = nn.Parameter(
                plain_sd[name].to(device=device, dtype=compute_dt), requires_grad=False
            )
    for mod_name, submod in list(model.named_modules()):
        if hasattr(submod, "inv_freq"):
            fresh_re = type(submod)(cfg).to(device=device)
            model.set_submodule(mod_name, fresh_re)
    for name, _b in list(model.named_buffers(remove_duplicate=False)):
        if _b.device.type == "meta":
            mod_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(mod_name) if mod_name else model
            parent.register_buffer(attr, torch.zeros(_b.shape, dtype=_b.dtype, device=device), persistent=False)
    leftover_meta = [n for n, p in model.named_parameters(remove_duplicate=False) if p.is_meta] + [
        n for n, b in model.named_buffers(remove_duplicate=False) if b.is_meta
    ]
    assert not leftover_meta, f"Native ROCm bench model {model_key} still has meta tensors: {leftover_meta[:8]}"
    if (orig_dir / "generation_config.json").is_file():
        from transformers import GenerationConfig

        model.generation_config = GenerationConfig.from_pretrained(str(orig_dir), local_files_only=True)
    model.eval()
    return model, mode
