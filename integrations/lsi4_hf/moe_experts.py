# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Mixture-of-Experts PyTorch module wrappers (`Lsi4TopKRouter` / `BitLockTopKRouter`,
`Lsi4MoeExperts` / `BitLockMoeExperts`, `Lsi4MoeGroupedLinear` / `BitLockMoeGroupedLinear`, and
`_Lsi4SingleExpertMLP`) plus lossless `top_k` routing and load-time plan prebuild helpers backed by
`liblsi4.so`.

Chronological execution order in this module:
  1. Cycle-free native destructor callbacks (`_raw_free_moe_experts_plan`,
     `_raw_free_moe_grouped_plan`) invoking `lsi4_moe_experts_plan_free` and
     `lsi4_moe_grouped_plan_free` through `weakref.finalize`.
  2. Activation & router predicates (`_is_silu_activation`, `is_moe_router_gate`), lossless `FP32`
     `top_k` router helper (`compute_lossless_topk_routing`), compressed `uint8` HuggingFace `5.x`
     router wrapper (`Lsi4TopKRouter` / `BitLockTopKRouter`), and one-time `40`-byte
     `Lsi4MoeProjInputC` builders (`build_moe_proj_input_from_buffers`, `build_moe_proj_input`).
  3. `Lsi4MoeGroupedLinear` (`BitLockMoeGroupedLinear`): single-projection 3D grouped
     Mixture-of-Experts module caching `Lsi4MoeGroupedPlan` (`lsi4_moe_grouped_plan_create` /
     `lsi4_moe_grouped_plan_exec` / `lsi4_moe_grouped_plan_free`).
  4. `_Lsi4SingleExpertMLP`: single-expert SwiGLU submodule (`gate_proj`, `up_proj`, `down_proj` or
     Mixtral-style `w1`, `w3`, `w2`) populated during HuggingFace `.safetensors` deserialization.
  5. `Lsi4MoeExperts` (`BitLockMoeExperts`): 3-projection SwiGLU Mixture-of-Experts block
     supporting per-expert 2D submodules, separate stacked 3D payloads, and fused stacked 3D
     `(gate_up_proj, down_proj)` payloads via cached 4-launch `Lsi4MoeExpertsPlan`
     (`lsi4_moe_experts_plan_create_per_expert`, `lsi4_moe_experts_plan_create_stacked`,
     `lsi4_moe_experts_plan_exec`, `lsi4_moe_experts_plan_free`) and one-shot
     `lsi4_exec_moe_experts` with zero per-token `build_aux_struct` calls, zero `.nonzero()` /
     `.item()` host synchronizations, and zero `stream_sync_calls` on GPU tensors.
  6. `prebuild_model_moe_plans`: one-time post-load pass compiling cached Mixture-of-Experts plans
     and verifying lossless router gates and `1D` `BF16`/`FP16`/`FP32` normalization layers.

Used by:
  - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer._process_model_before_weight_loading`)
  - `integrations/lsi4_hf/multimodal_and_moe_routing.py` (`is_topk_router_module`)
  - `integrations/lsi4_hf/weight_conversions.py` (`Lsi4StackedMoeDeserialize.convert`)
  - `integrations/lsi4_hf/modules.py`, `integrations/lsi4_hf/__init__.py`, `integrations/bitlock/__init__.py`
  - `integrations/lsi4_vllm/{config.py, moe_method.py, test_vllm_plugin.py}`
  - `scripts/run_checkpoint.py` (`prebuild_model_moe_plans`)
Calls:
  - `integrations/lsi4_hf/abi.py` (`Lsi4MoeProjInputC`, `Lsi4MoeExpertTripletC`, `TensorRuntimeDesc`,
    `Lsi4AuxTensors`, `desc_from_tensor`, `get_runtime_context`, `torch_dtype_to_code`,
    `moe_experts_plan_create_per_expert`, `moe_experts_plan_create_stacked`,
    `moe_experts_plan_exec`, `moe_experts_plan_free`, `exec_moe_experts`,
    `moe_grouped_plan_create`, `moe_grouped_plan_exec`, `moe_grouped_plan_free`)
  - `integrations/lsi4_hf/companion_tensors.py` (`build_aux_struct`,
    `build_aux_struct_from_mapping`, `clear_cached_companions`,
    `ensure_precomputed_companions`, `resolve_exec_placement`)
  - `integrations/lsi4_hf/linear.py` (`Lsi4Linear`)
"""

from __future__ import annotations

import ctypes
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .abi import (
    ACCURACY_OUTPUT_REFERRED,
    ACCURACY_STRICT_BITWISE,
    AUX_MEM_HIP_DEVICE,
    AUX_MEM_HOST,
    DESC_FLAG_HAS_BIAS,
    DESC_FLAG_IS_PASSTHROUGH,
    LSI4_DESC_MAGIC_V3,
    Lsi4AuxTensors,
    Lsi4MoeExpertTripletC,
    Lsi4MoeProjInputC,
    MEM_FLAG_ALL_HOST,
    MEM_FLAG_HIP_DATA_HOST_DESC,
    MEM_FLAG_MOE_TORCH_STAGE_RNE,
    ROLE_LINEAR_WEIGHT_2D,
    ROLE_MOE_EXPERT_3D,
    ROLE_MOE_ROUTER_GATE,
    TensorRuntimeDesc,
    current_hip_stream,
    desc_from_tensor,
    exec_moe_experts,
    get_runtime_context,
    is_rocm_hip_tensor,
    moe_experts_plan_create_per_expert,
    moe_experts_plan_create_stacked,
    moe_experts_plan_exec,
    moe_grouped_plan_create,
    moe_grouped_plan_exec,
    torch_dtype_to_code,
)
from .companion_tensors import (
    build_aux_struct,
    build_aux_struct_from_mapping,
    clear_cached_companions,
    ensure_precomputed_companions,
    resolve_exec_placement,
)
from .linear import Lsi4Linear


# --- Stage 1: Cycle-Free Native Plan Finalizers ---


def _raw_free_moe_experts_plan(lib: Any, plan_ptr: int) -> None:
    """
    Release a native `Lsi4MoeExpertsPlan` handle without retaining a reference to `nn.Module`.

    Used by:
      - `weakref.finalize` in `Lsi4MoeExperts.prebuild_plan` and `Lsi4MoeExperts.close`.
    Calls:
      - `liblsi4.so:lsi4_moe_experts_plan_free`
    """
    if plan_ptr and lib is not None:
        try:
            lib.lib.lsi4_moe_experts_plan_free(ctypes.c_void_p(int(plan_ptr)))
        except Exception:
            pass


def _raw_free_moe_grouped_plan(lib: Any, plan_ptr: int) -> None:
    """
    Release a native `Lsi4MoeGroupedPlan` handle without retaining a reference to `nn.Module`.

    Used by:
      - `weakref.finalize` in `Lsi4MoeGroupedLinear.prebuild_plan` and `Lsi4MoeGroupedLinear.close`.
    Calls:
      - `liblsi4.so:lsi4_moe_grouped_plan_free`
    """
    if plan_ptr and lib is not None:
        try:
            lib.lib.lsi4_moe_grouped_plan_free(ctypes.c_void_p(int(plan_ptr)))
        except Exception:
            pass


# --- Stage 2: Activation Predicates, Lossless `top_k` Routing & `Lsi4MoeProjInputC` Builders ---


def _is_silu_activation(act_fn: Any) -> bool:
    """
    Return `True` when `act_fn` computes `silu(x) = x * sigmoid(x)` (including `nn.SiLU` and `F.silu`).

    Used by:
      - `Lsi4MoeExperts.prebuild_plan` in this module.
    Calls:
      - `isinstance` and class/callable name inspection (`0` external calls).
    """
    if act_fn is None or act_fn is F.silu or isinstance(act_fn, nn.SiLU):
        return True
    cls_name = type(act_fn).__name__.lower()
    fn_name = getattr(act_fn, "__name__", "").lower()
    combined = f"{cls_name} {fn_name}"
    return "silu" in combined or "swish" in combined


def is_moe_router_gate(prefix: str, layer: nn.Module | None = None) -> bool:
    """
    Return `True` when module path `prefix` (or optional `layer.is_moe_router`) identifies a
    Mixture-of-Experts router gate projection (`.mlp.gate`, `.block_sparse_moe.gate`, `.router`,
    or top-level `"gate"`).

    Used by:
      - `prebuild_model_moe_plans` in this module
      - `integrations/lsi4_vllm/config.py` (`Lsi4VllmConfig.get_quant_method`)
    Calls:
      - `getattr` and `str.endswith` (`0` external calls).
    """
    if layer is not None and bool(getattr(layer, "is_moe_router", False)):
        return True
    return (
        prefix.endswith(".mlp.gate")
        or prefix.endswith(".block_sparse_moe.gate")
        or prefix.endswith(".router")
        or prefix == "gate"
    )


def compute_lossless_topk_routing(
    router_logits: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool = True,
    out_weight_dtype: torch.dtype | None = None,
    index_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute exact `FP32` softmax routing probabilities and select the `top_k` experts per token
    directly on `router_logits.device`, returning `(top_k_weights, top_k_index)` of shape
    `[n_tokens, top_k]` cast to `(out_weight_dtype or FP32, index_dtype)` with zero `.nonzero()`
    or `.item()` host synchronizations.

    Used by:
      - `Lsi4TopKRouter.forward` in this module
      - `integrations/lsi4_vllm/moe_method.py` (`Lsi4VllmMoeMethod.apply`)
      - `integrations/lsi4_vllm/test_vllm_plugin.py`
      - Re-exported as `lsi4_hf.compute_lossless_topk_routing` and `bitlock.compute_lossless_topk_routing`
    Calls:
      - `F.softmax`, `torch.topk`, `torch.where`
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    logits_2d = (
        router_logits
        if router_logits.ndim == 2
        else router_logits.reshape(-1, int(router_logits.shape[-1]))
    )
    probs_f32 = F.softmax(logits_2d, dtype=torch.float32, dim=-1)
    top_k_weights, top_k_index = torch.topk(probs_f32, k=int(top_k), dim=-1)
    if norm_topk_prob:
        denom = top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = torch.where(denom != 0.0, top_k_weights / denom, torch.zeros_like(top_k_weights))
    if out_weight_dtype is not None and top_k_weights.dtype != out_weight_dtype:
        top_k_weights = top_k_weights.to(dtype=out_weight_dtype)
    if top_k_index.dtype != index_dtype:
        top_k_index = top_k_index.to(dtype=index_dtype)
    return top_k_weights.contiguous(), top_k_index.contiguous()


class Lsi4TopKRouter(Lsi4Linear):
    """
    Compressed `uint8` drop-in replacement for HuggingFace Transformers `5.x` `*TopKRouter`
    modules (such as `OlmoeTopKRouter` and `Qwen3MoeTopKRouter`) whose `[num_experts, hidden_dim]`
    routing matrix is stored directly on a custom `nn.Module` rather than an `nn.Linear` child.

    Executes the lossless `liblsi4.so` Matrix-Core linear projection via `Lsi4Linear.forward`
    (`ExactFunnel` strictly disabled) and computes `FP32` softmax + `top_k` selection (with optional
    probability renormalization), returning `(router_logits, router_scores, router_indices)` matching
    upstream `*TopKRouter.forward` identically with zero `.nonzero()` or `.item()` host syncs.

    Used by:
      - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer._process_model_before_weight_loading`)
      - Re-exported as `lsi4_hf.Lsi4TopKRouter`, `lsi4_hf.BitLockTopKRouter`, and `bitlock.BitLockTopKRouter`
    Calls:
      - `Lsi4Linear.__init__`, `Lsi4Linear.forward`, `torch.nn.functional.softmax`, `torch.topk`
    """

    def __init__(
        self,
        hidden_dim: int,
        num_experts: int,
        top_k: int,
        norm_topk_prob: bool = False,
        bias: bool = False,
        planes_byte_len: int = 0,
        runtime_opts: dict[str, Any] | None = None,
        weight_block_size: tuple[int, int] | list[int] | None = None,
        layer_name: str = "",
        bias_dtype: torch.dtype = torch.bfloat16,
        scores_in_fp32: bool = False,
    ) -> None:
        """
        Initialize a compressed `uint8` `Lsi4TopKRouter` with `ExactFunnel` disabled.

        Used by:
          - `Lsi4HfQuantizer._process_model_before_weight_loading` and direct callers.
        Calls:
          - `super().__init__` (`Lsi4Linear.__init__`)
        """
        super().__init__(
            in_features=int(hidden_dim),
            out_features=int(num_experts),
            bias=bias,
            planes_byte_len=planes_byte_len,
            is_lm_head=False,
            tied_to_embed=False,
            runtime_opts=runtime_opts,
            weight_block_size=weight_block_size,
            layer_name=layer_name,
            bias_dtype=bias_dtype,
            use_exact_funnel=False,
        )
        self.hidden_dim = int(hidden_dim)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.scores_in_fp32 = bool(scores_in_fp32)

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate compressed router logits via `Lsi4Linear.forward`, apply `FP32` softmax and `top_k`
        expert selection, optionally renormalize top-`k` probabilities, cast `router_scores` to
        `FP32` (for `MixtralTopKRouter`) or `router_logits.dtype`, and return
        `(router_logits, router_scores, router_indices)`.

        Used by:
          - HuggingFace `*SparseMoeBlock.forward` (`OlmoeSparseMoeBlock`, `Qwen3MoeSparseMoeBlock`,
            `MixtralSparseMoeBlock`).
        Calls:
          - `super().forward`, `compute_lossless_topk_routing`
        """
        x_2d = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = super().forward(x_2d)
        out_dt = torch.float32 if self.scores_in_fp32 else router_logits.dtype
        router_scores, router_indices = compute_lossless_topk_routing(
            router_logits,
            top_k=self.top_k,
            norm_topk_prob=self.norm_topk_prob,
            out_weight_dtype=out_dt,
            index_dtype=torch.int64,
        )
        return router_logits, router_scores, router_indices


BitLockTopKRouter = Lsi4TopKRouter


def build_moe_proj_input_from_buffers(
    desc_tensor: torch.Tensor,
    planes_tensor: torch.Tensor,
    companion_holder: nn.Module | dict[str, torch.Tensor] | None = None,
    bias_tensor: torch.Tensor | None = None,
    weight_block_size: tuple[int, int] | list[int] | None = None,
) -> tuple[Lsi4MoeProjInputC, TensorRuntimeDesc, list[Any], bool, int, bool]:
    """
    Build a `40`-byte `Lsi4MoeProjInputC` structure from `(desc_tensor, planes_tensor)` once at
    weight-load or plan-compilation time, returning `(proj_c, host_desc, keep_refs, is_cuda,
    device_id, has_ext_cpu_aux)` while retaining strong Python references in `keep_refs`.

    Used by:
      - `build_moe_proj_input` and `Lsi4MoeExperts.prebuild_plan` in this module
      - `integrations/lsi4_vllm/moe_method.py` (`Lsi4VllmMoeMethod._compile_plan`)
    Calls:
      - `integrations/lsi4_hf/abi.py:desc_from_tensor`
      - `integrations/lsi4_hf/companion_tensors.py:{build_aux_struct, build_aux_struct_from_mapping}`
    """
    if desc_tensor is None or planes_tensor is None:
        raise RuntimeError("Missing lsi4_desc or lsi4_planes in Mixture-of-Experts projection.")
    if desc_tensor.device.type == "meta" or planes_tensor.device.type == "meta" or planes_tensor.numel() == 0:
        raise RuntimeError("Uninitialized meta or empty Mixture-of-Experts planes buffer.")

    host_desc = desc_from_tensor(desc_tensor)
    planes_cuda = is_rocm_hip_tensor(planes_tensor)
    if planes_tensor.device.type != "cpu" and not planes_cuda:
        planes_c = planes_tensor.detach().to("cpu").contiguous()
    else:
        planes_c = planes_tensor if planes_tensor.is_contiguous() else planes_tensor.contiguous()
    device_id = int(planes_c.device.index or 0) if planes_cuda else 0
    if bias_tensor is None:
        bias_c = None
    elif bias_tensor.device.type != "cpu" and not is_rocm_hip_tensor(bias_tensor):
        bias_c = bias_tensor.detach().to("cpu").contiguous()
    else:
        bias_c = bias_tensor if bias_tensor.is_contiguous() else bias_tensor.contiguous()

    total_rows = int(host_desc.num_experts if host_desc.num_experts > 1 else 1) * int(host_desc.m_rows)
    in_cols = int(host_desc.k_cols)

    aux: Lsi4AuxTensors | None = None
    aux_refs: list[torch.Tensor] = []
    if isinstance(companion_holder, nn.Module):
        aux, aux_refs = build_aux_struct(
            companion_holder,
            out_features=total_rows,
            in_features=in_cols,
            planes_is_cuda=planes_cuda,
            bias_tensor=bias_c,
            weight_block_size=weight_block_size,
        )
    elif isinstance(companion_holder, dict) or bias_c is not None:
        tensor_map = (
            {k: v for k, v in companion_holder.items() if isinstance(v, torch.Tensor)}
            if isinstance(companion_holder, dict)
            else {}
        )
        if tensor_map or bias_c is not None:
            aux, aux_refs = build_aux_struct_from_mapping(
                tensor_map,
                out_features=total_rows,
                in_features=in_cols,
                planes_is_cuda=planes_cuda,
                bias_tensor=bias_c,
                weight_block_size=weight_block_size,
            )

    has_ext_cpu_aux = (
        (not planes_cuda)
        and (aux is not None)
        and bool(aux.weight_scale_ptr or aux.qzeros_ptr or aux.g_idx_ptr or aux.bias_ptr)
    )

    mem_flags = MEM_FLAG_HIP_DATA_HOST_DESC if planes_cuda else MEM_FLAG_ALL_HOST
    proj_c = Lsi4MoeProjInputC()
    proj_c.desc = ctypes.pointer(host_desc)
    proj_c.planes_ptr = ctypes.c_void_p(int(planes_c.data_ptr()))
    proj_c.planes_len = int(planes_c.numel()) * int(planes_c.element_size())
    if aux is not None:
        proj_c.aux_opt = ctypes.pointer(aux)
    proj_c.mem_flags = int(mem_flags)
    proj_c.reserved = 0

    keep_refs: list[Any] = [planes_c, host_desc]
    if bias_c is not None:
        keep_refs.append(bias_c)
    if aux is not None:
        keep_refs.append(aux)
    keep_refs.extend(aux_refs)
    return proj_c, host_desc, keep_refs, planes_cuda, device_id, has_ext_cpu_aux


def build_moe_proj_input(
    proj_mod: nn.Module,
    accuracy_mode: int = ACCURACY_OUTPUT_REFERRED,
) -> tuple[Lsi4MoeProjInputC, TensorRuntimeDesc, list[Any], bool, int, bool]:
    """
    Build a `40`-byte `Lsi4MoeProjInputC` descriptor from either a compressed `Lsi4Linear` child
    module or a lossless native floating-point `nn.Linear` passthrough child module.

    Used by:
      - `Lsi4MoeExperts.prebuild_plan` in this module
      - `integrations/lsi4_vllm/moe_method.py` (`Lsi4VllmMoeMethod._compile_plan`)
    Calls:
      - `build_moe_proj_input_from_buffers`, `integrations/lsi4_hf/abi.py:torch_dtype_to_code`
    """
    acc_code = int(accuracy_mode)
    if acc_code not in (ACCURACY_STRICT_BITWISE, ACCURACY_OUTPUT_REFERRED):
        raise ValueError(f"Unsupported non-lossless accuracy_mode code: {accuracy_mode!r}")

    if isinstance(proj_mod, Lsi4Linear) or (
        hasattr(proj_mod, "lsi4_desc") and hasattr(proj_mod, "lsi4_planes")
    ):
        desc_t = getattr(proj_mod, "lsi4_desc", None)
        planes_t = getattr(proj_mod, "lsi4_planes", None)
        if isinstance(planes_t, torch.Tensor) and not planes_t.is_contiguous():
            planes_c = planes_t.contiguous()
            if "lsi4_planes" in proj_mod._buffers:
                proj_mod._buffers["lsi4_planes"] = planes_c
            planes_t = planes_c
        bias_t = getattr(proj_mod, "bias", None)
        if isinstance(bias_t, torch.Tensor) and not bias_t.is_contiguous():
            bias_t.data = bias_t.data.contiguous()
        return build_moe_proj_input_from_buffers(
            desc_t,
            planes_t,
            companion_holder=proj_mod,
            bias_tensor=bias_t,
            weight_block_size=getattr(proj_mod, "weight_block_size", None),
        )

    if isinstance(proj_mod, nn.Linear):
        w = proj_mod.weight
        if w is None or w.device.type == "meta" or w.numel() == 0:
            raise RuntimeError("Uninitialized meta or empty nn.Linear weight in Mixture-of-Experts.")
        if not w.is_contiguous():
            w.data = w.data.contiguous()
            w = proj_mod.weight
        w_cuda = is_rocm_hip_tensor(w)
        if w.device.type != "cpu" and not w_cuda:
            w = w.detach().to("cpu").contiguous()
        device_id = int(w.device.index or 0) if w_cuda else 0
        bias_t = proj_mod.bias
        bias_c: torch.Tensor | None = None
        if isinstance(bias_t, torch.Tensor):
            if bias_t.device.type != "cpu" and not is_rocm_hip_tensor(bias_t):
                bias_c = bias_t.detach().to("cpu").contiguous()
            else:
                if not bias_t.is_contiguous():
                    bias_t.data = bias_t.data.contiguous()
                bias_c = proj_mod.bias

        host_desc = TensorRuntimeDesc()
        host_desc.magic_ver = LSI4_DESC_MAGIC_V3
        host_desc.role = ROLE_LINEAR_WEIGHT_2D
        host_desc.native_dtype = torch_dtype_to_code(w.dtype)
        host_desc.transform_kind = 0
        host_desc.encoding_variant = 12
        host_desc.accuracy_mode = acc_code
        host_desc.residency_hint = 4
        host_desc.flags = DESC_FLAG_IS_PASSTHROUGH | (DESC_FLAG_HAS_BIAS if bias_c is not None else 0)
        host_desc.tier_mask = 1 << 7
        host_desc.basis_flags = 0
        host_desc.dispersion_mod_b = 0
        host_desc.m_rows = int(w.shape[0])
        host_desc.k_cols = int(w.shape[1])
        host_desc.num_experts = 1
        host_desc.disabled_dtypes_mask = 0
        host_desc.sign_seed_u64 = 0
        host_desc.tensor_scale_secondary = 1.0
        host_desc.post_scale_f32 = 1.0
        host_desc.input_scale_f32 = 1.0
        host_desc.downstream_alpha_f32 = 1.0
        host_desc.planes_byte_len = int(w.numel()) * int(w.element_size())

        aux: Lsi4AuxTensors | None = None
        if bias_c is not None:
            aux = Lsi4AuxTensors()
            aux.size_bytes = ctypes.sizeof(Lsi4AuxTensors)
            aux.bias_ptr = int(bias_c.data_ptr())
            aux.bias_dtype = torch_dtype_to_code(bias_c.dtype)
            aux.aux_mem_flags = AUX_MEM_HIP_DEVICE if is_rocm_hip_tensor(bias_c) else AUX_MEM_HOST

        mem_flags = MEM_FLAG_HIP_DATA_HOST_DESC if w_cuda else MEM_FLAG_ALL_HOST
        proj_c = Lsi4MoeProjInputC()
        proj_c.desc = ctypes.pointer(host_desc)
        proj_c.planes_ptr = ctypes.c_void_p(int(w.data_ptr()))
        proj_c.planes_len = int(host_desc.planes_byte_len)
        if aux is not None:
            proj_c.aux_opt = ctypes.pointer(aux)
        proj_c.mem_flags = int(mem_flags)
        proj_c.reserved = 0

        keep_refs: list[Any] = [w, host_desc]
        if bias_c is not None:
            keep_refs.append(bias_c)
        if aux is not None:
            keep_refs.append(aux)
        has_ext_cpu_aux = (not w_cuda) and (bias_c is not None)
        return proj_c, host_desc, keep_refs, w_cuda, device_id, has_ext_cpu_aux

    raise TypeError(f"Unsupported Mixture-of-Experts expert projection module: {type(proj_mod).__name__}")


# --- Stage 3: Single-Projection Grouped Mixture-of-Experts Wrapper (`Lsi4MoeGroupedLinear`) ---


class Lsi4MoeGroupedLinear(nn.Module):
    """
    Compressed `uint8` 3D grouped Mixture-of-Experts projection `[num_experts, out_features, in_features]`
    executing `Y[tok] = sum_{slot} top_k_weights[tok, slot] * W_{top_k_index[tok, slot]} @ X[tok]`
    through cached `Lsi4MoeGroupedPlan` handles (`lsi4_moe_grouped_plan_create` /
    `lsi4_moe_grouped_plan_exec` / `lsi4_moe_grouped_plan_free`).

    Used by:
      - `prebuild_model_moe_plans` in this module
      - `integrations/lsi4_vllm/test_vllm_plugin.py`
      - Re-exported as `lsi4_hf.Lsi4MoeGroupedLinear` and `bitlock.BitLockMoeGroupedLinear`
    Calls:
      - `desc_from_tensor`, `get_runtime_context`, `moe_grouped_plan_create`, `moe_grouped_plan_exec`,
        `torch_dtype_to_code` (`abi.py`)
      - `build_aux_struct`, `clear_cached_companions`, `ensure_precomputed_companions` (`companion_tensors.py`)
    """

    def __init__(
        self,
        num_experts: int,
        in_features: int,
        out_features: int,
        planes_byte_len: int = 0,
        runtime_opts: dict[str, Any] | None = None,
        weight_block_size: tuple[int, int] | list[int] | None = None,
        layer_name: str = "",
        torch_stage_rne: bool = False,
    ) -> None:
        """
        Initialize placeholder `64`-byte `lsi4_desc` and `lsi4_planes` `uint8` buffers along with
        empty `Lsi4MoeGroupedPlan` execution caches.

        Used by:
          - Callers constructing `Lsi4MoeGroupedLinear` / `BitLockMoeGroupedLinear` modules.
        Calls:
          - `super().__init__`, `self.register_buffer`, `torch.empty`
        """
        super().__init__()
        self.num_experts = int(num_experts)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.runtime_opts = dict(runtime_opts or {})
        self.weight_block_size = weight_block_size
        self.layer_name = layer_name
        self.torch_stage_rne = bool(torch_stage_rne)

        self.register_buffer("lsi4_desc", torch.empty(64, dtype=torch.uint8))
        self.register_buffer("lsi4_planes", torch.empty(max(0, int(planes_byte_len)), dtype=torch.uint8))

        self._host_desc: TensorRuntimeDesc | None = None
        self._plan_ptr: int = 0
        self._plan_key: tuple[Any, ...] | None = None
        self._plan_keep_refs: list[Any] = []
        self._cached_lib: Any = None
        self._cached_ctx: ctypes.c_void_p | None = None
        self._fast_exec_fn: Any = None
        self._fast_planes_ptr: int = 0
        self._fast_dev_idx: int = -1
        self._plan_on_gpu: bool = False
        self._finalizer: weakref.finalize | None = None

    def set_lsi4_payload(
        self,
        desc_tensor: torch.Tensor,
        planes_tensor: torch.Tensor,
        companions: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """
        Bind `64`-byte `lsi4_desc`, compressed `lsi4_planes`, and optional companion buffers.

        Used by:
          - Deserialization and test callers binding 3D grouped Mixture-of-Experts payloads.
        Calls:
          - `self.close`, `desc_from_tensor`, `self.register_buffer`, `ensure_precomputed_companions`
        """
        self.close()
        host_desc = desc_from_tensor(desc_tensor)
        self._host_desc = host_desc
        self.num_experts = int(host_desc.num_experts) if host_desc.num_experts > 0 else self.num_experts
        self.out_features = int(host_desc.m_rows)
        self.in_features = int(host_desc.k_cols)
        self.register_buffer("lsi4_desc", desc_tensor.contiguous().view(torch.uint8))
        self.register_buffer("lsi4_planes", planes_tensor.contiguous().view(torch.uint8))
        if companions:
            for attr, val in companions.items():
                self.register_buffer(attr, val.contiguous())
        ensure_precomputed_companions(self, force=True)

    def _apply(self, fn: Any, *args: Any, **kwargs: Any) -> "Lsi4MoeGroupedLinear":
        """
        Invalidate any compiled plan before device relocation (`.to(...)` / `.cuda()` / `.cpu()`).

        Used by:
          - `torch.nn.Module._apply` during device transfers.
        Calls:
          - `self.close`, `clear_cached_companions`, `super()._apply`, `ensure_precomputed_companions`
        """
        self.close()
        clear_cached_companions(self)
        res = super()._apply(fn, *args, **kwargs)
        ensure_precomputed_companions(self)
        return res

    def prebuild_plan(self) -> bool:
        """
        Compile and cache `Lsi4MoeGroupedPlan` on the resident device of `self.lsi4_planes`.

        Used by:
          - `forward` in this class and `prebuild_model_moe_plans` in this module.
        Calls:
          - `self.close`, `desc_from_tensor`, `ensure_precomputed_companions`, `get_runtime_context`,
            `build_aux_struct`, `moe_grouped_plan_create`, `weakref.finalize`
        """
        if self.lsi4_desc is None or self.lsi4_planes is None or self.lsi4_planes.numel() == 0:
            return False
        if self.lsi4_desc.device.type == "meta" or self.lsi4_planes.device.type == "meta":
            return False
        if not self.lsi4_planes.is_contiguous():
            self.lsi4_planes = self.lsi4_planes.contiguous()
        if self._host_desc is None:
            self._host_desc = desc_from_tensor(self.lsi4_desc)
        host_desc = self._host_desc
        planes = self.lsi4_planes
        planes_cuda = is_rocm_hip_tensor(planes)
        if planes.device.type != "cpu" and not planes_cuda:
            planes = planes.detach().to("cpu").contiguous()
        device_id = int(planes.device.index or 0) if planes_cuda else 0
        plan_key = (planes_cuda, device_id, int(planes.data_ptr()), int(planes.numel()))
        if self._plan_ptr != 0 and self._plan_key == plan_key:
            return True

        self.close()
        ensure_precomputed_companions(self, force=True)
        acc_mode = int(self.runtime_opts.get("accuracy_mode", int(host_desc.accuracy_mode)))
        if acc_mode not in (ACCURACY_STRICT_BITWISE, ACCURACY_OUTPUT_REFERRED):
            raise ValueError(f"Non-lossless accuracy_mode {acc_mode} is forbidden.")
        backend_pref = int(self.runtime_opts.get("backend_pref", 0)) if planes_cuda else 1
        vram_max = self.runtime_opts.get("vram_max") if planes_cuda else "0"
        lib, ctx = get_runtime_context(
            disabled_dtypes_mask=int(self.runtime_opts.get("disabled_dtypes_mask", 0)),
            backend_pref=backend_pref,
            accuracy_mode=acc_mode,
            device_id=device_id,
            vram_max=vram_max,
            mem_max=self.runtime_opts.get("max_memory") or self.runtime_opts.get("mem_max"),
        )
        aux, aux_refs = build_aux_struct(
            self,
            out_features=self.num_experts * self.out_features,
            in_features=self.in_features,
            planes_is_cuda=planes_cuda,
            weight_block_size=self.weight_block_size,
        )
        mem_flags = MEM_FLAG_HIP_DATA_HOST_DESC if planes_cuda else MEM_FLAG_ALL_HOST
        plan_ptr = moe_grouped_plan_create(
            ctx=ctx,
            desc=host_desc,
            planes_ptr=int(planes.data_ptr()),
            planes_len=int(planes.numel()),
            aux_opt=aux,
            mem_flags=mem_flags,
            lib=lib,
        )
        keep_refs: list[Any] = [planes, host_desc]
        if aux is not None:
            keep_refs.append(aux)
        keep_refs.extend(aux_refs)
        self._plan_ptr = plan_ptr
        self._plan_key = plan_key
        self._plan_keep_refs = keep_refs
        self._cached_lib = lib
        self._cached_ctx = ctx
        self._fast_exec_fn = lib.lib.lsi4_moe_grouped_plan_exec
        self._fast_planes_ptr = int(planes.data_ptr())
        self._fast_dev_idx = device_id
        self._plan_on_gpu = planes_cuda
        self._finalizer = weakref.finalize(self, _raw_free_moe_grouped_plan, lib, plan_ptr)
        return True

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Execute grouped 3D Mixture-of-Experts projection with zero host synchronizations on GPU.

        Used by:
          - PyTorch `nn.Module.__call__` on `Lsi4MoeGroupedLinear` / `BitLockMoeGroupedLinear`.
        Calls:
          - `self.prebuild_plan`, `torch_dtype_to_code`, `liblsi4.so:lsi4_moe_grouped_plan_exec`,
            `moe_grouped_plan_exec`
        """
        orig_shape = hidden_states.shape
        if len(orig_shape) == 0 or orig_shape[-1] != self.in_features:
            raise ValueError(
                f"Lsi4MoeGroupedLinear({self.layer_name}): expected last dim {self.in_features}, got {tuple(orig_shape)}"
            )
        x_2d = (
            hidden_states
            if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
            else hidden_states.reshape(-1, self.in_features).contiguous()
        )
        n_tokens = int(x_2d.shape[0])
        if n_tokens == 0:
            return torch.zeros((*orig_shape[:-1], self.out_features), dtype=x_2d.dtype, device=x_2d.device)

        p_buf = self._buffers.get("lsi4_planes")
        if self._plan_ptr == 0 or p_buf is None or int(p_buf.data_ptr()) != self._fast_planes_ptr:
            if not self.prebuild_plan():
                raise RuntimeError(f"Lsi4MoeGroupedLinear({self.layer_name}) missing valid lsi4_planes.")

        ids_2d = top_k_index.reshape(n_tokens, -1)
        ids_i32 = (
            ids_2d
            if (ids_2d.dtype == torch.int32 and ids_2d.is_contiguous())
            else ids_2d.to(dtype=torch.int32).contiguous()
        )
        top_k = int(ids_i32.shape[1])
        w_f32: torch.Tensor | None = None
        if top_k_weights is not None:
            w_2d = top_k_weights.reshape(n_tokens, top_k)
            w_f32 = (
                w_2d
                if (w_2d.dtype == torch.float32 and w_2d.is_contiguous())
                else w_2d.to(dtype=torch.float32).contiguous()
            )
        act_code = torch_dtype_to_code(x_2d.dtype)

        if self._plan_on_gpu and is_rocm_hip_tensor(x_2d) and (x_2d.device.index or 0) == self._fast_dev_idx:
            y_2d = torch.empty((n_tokens, self.out_features), dtype=x_2d.dtype, device=x_2d.device)
            stream_ptr = current_hip_stream(x_2d.device)
            ew_ptr = w_f32.data_ptr() if w_f32 is not None else None
            rc = self._fast_exec_fn(
                self._cached_ctx,
                self._plan_ptr,
                x_2d.data_ptr(),
                ids_i32.data_ptr(),
                ew_ptr,
                y_2d.data_ptr(),
                act_code,
                act_code,
                n_tokens,
                top_k,
                MEM_FLAG_HIP_DATA_HOST_DESC
                | (MEM_FLAG_MOE_TORCH_STAGE_RNE if self.torch_stage_rne else 0),
                stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(
                    f"lsi4_moe_grouped_plan_exec failed on {self.layer_name} (rc={rc}): {self._cached_lib.last_error()}"
                )
            return y_2d if len(orig_shape) == 2 else y_2d.view(*orig_shape[:-1], self.out_features)

        x_cpu = x_2d if x_2d.device.type == "cpu" else x_2d.to("cpu")
        ids_cpu = ids_i32 if ids_i32.device.type == "cpu" else ids_i32.to("cpu")
        w_cpu = None if w_f32 is None else (w_f32 if w_f32.device.type == "cpu" else w_f32.to("cpu"))
        y_cpu = torch.empty((n_tokens, self.out_features), dtype=x_cpu.dtype, device="cpu")
        moe_grouped_plan_exec(
            ctx=self._cached_ctx,
            plan_ptr=self._plan_ptr,
            x_ptr=int(x_cpu.data_ptr()),
            expert_ids_ptr=int(ids_cpu.data_ptr()),
            expert_weights_ptr=int(w_cpu.data_ptr()) if w_cpu is not None else 0,
            y_ptr=int(y_cpu.data_ptr()),
            act_dtype=act_code,
            out_dtype=act_code,
            n_tokens=n_tokens,
            top_k=top_k,
            mem_flags=MEM_FLAG_ALL_HOST,
            hip_stream=0,
            lib=self._cached_lib,
        )
        y_out = y_cpu if x_2d.device.type == "cpu" else y_cpu.to(x_2d.device, non_blocking=True)
        return y_out if len(orig_shape) == 2 else y_out.view(*orig_shape[:-1], self.out_features)

    def close(self) -> None:
        """
        Idempotently release native `Lsi4MoeGroupedPlan` resources.

        Used by:
          - `set_lsi4_payload`, `_apply`, `prebuild_plan`, and `__del__` in this class.
        Calls:
          - `weakref.finalize.__call__`, `_raw_free_moe_grouped_plan`
        """
        fin = getattr(self, "_finalizer", None)
        ptr = getattr(self, "_plan_ptr", 0)
        lib = getattr(self, "_cached_lib", None)
        self._finalizer = None
        self._plan_ptr = 0
        self._plan_key = None
        self._plan_keep_refs = []
        self._fast_exec_fn = None
        self._fast_planes_ptr = 0
        self._fast_dev_idx = -1
        self._plan_on_gpu = False
        if fin is not None:
            try:
                fin()
            except Exception:
                pass
        elif ptr:
            _raw_free_moe_grouped_plan(lib, ptr)

    _destroy_plan = close

    def __del__(self) -> None:
        """
        Release native `Lsi4MoeGroupedPlan` handle upon garbage collection.

        Used by:
          - Python garbage collector upon `Lsi4MoeGroupedLinear` finalization.
        Calls:
          - `self.close`
        """
        try:
            self.close()
        except Exception:
            pass


BitLockMoeGroupedLinear = Lsi4MoeGroupedLinear


# --- Stage 4: Single-Expert SwiGLU Submodule (`_Lsi4SingleExpertMLP`) ---


class _Lsi4SingleExpertMLP(nn.Module):
    """
    Single Mixture-of-Experts SwiGLU / gated feed-forward submodule computing
    `down(act_fn(gate(x)) * up(x))` across either `(gate_proj, up_proj, down_proj)` or Mixtral
    `(w1, w3, w2)` projection names.

    Initialized on the skeleton device (`meta` or target device) with `nn.Linear` children so
    `Lsi4HfQuantizer._process_model_before_weight_loading` can uniformly replace each projection
    with `Lsi4Linear` when `<prefix>.<expert_idx>.{gate_proj,up_proj,down_proj}.lsi4_desc` or
    `<prefix>.<expert_idx>.{w1,w3,w2}.lsi4_desc` exists.

    Used by:
      - `Lsi4MoeExperts.__init__` and `Lsi4MoeExperts.forward` (non-SiLU fallback) in this module
      - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer._process_model_after_weight_loading`)
    Calls:
      - `nn.Linear` / `Lsi4Linear` child projections (`gate_proj`/`w1`, `up_proj`/`w3`, `down_proj`/`w2`).
    """

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: Any,
        dtype: torch.dtype,
        device: torch.device | str,
        proj_names: tuple[str, str, str] = ("gate_proj", "up_proj", "down_proj"),
    ) -> None:
        """
        Construct `(gate, up, down)` skeleton `nn.Linear` children under `proj_names`.

        Used by:
          - `Lsi4MoeExperts.__init__` in this module.
        Calls:
          - `super().__init__`, `nn.Linear`, `setattr`
        """
        super().__init__()
        if len(proj_names) != 3:
            raise ValueError(f"Expected 3 expert projection names (gate, up, down), got {proj_names!r}")
        gate_name, up_name, down_name = str(proj_names[0]), str(proj_names[1]), str(proj_names[2])
        self._proj_names: tuple[str, str, str] = (gate_name, up_name, down_name)
        setattr(self, gate_name, nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype, device=device))
        setattr(self, up_name, nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype, device=device))
        setattr(self, down_name, nn.Linear(intermediate_dim, hidden_dim, bias=False, dtype=dtype, device=device))
        self.act_fn = act_fn

    def get_projections(self) -> tuple[nn.Module, nn.Module, nn.Module]:
        """
        Return `(gate_module, up_module, down_module)` regardless of `(gate_proj, up_proj, down_proj)`
        or `(w1, w3, w2)` child attribute naming.

        Used by:
          - `forward` in this class
          - `Lsi4MoeExperts.prebuild_plan` in this module
          - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer._process_model_after_weight_loading`)
        Calls:
          - `getattr` (`0` external calls).
        """
        g_name, u_name, d_name = self._proj_names
        return getattr(self, g_name), getattr(self, u_name), getattr(self, d_name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute gated feed-forward output `down(act_fn(gate(x)) * up(x))`.

        Used by:
          - `Lsi4MoeExperts.forward` (only when `self.act_fn` is a custom non-SiLU callable).
        Calls:
          - `self.get_projections`, `self.act_fn`
        """
        gate_m, up_m, down_m = self.get_projections()
        return down_m(self.act_fn(gate_m(x)) * up_m(x))


# --- Stage 5: 4-Launch SwiGLU Mixture-of-Experts Module (`Lsi4MoeExperts` / `BitLockMoeExperts`) ---


class Lsi4MoeExperts(nn.Module):
    """
    Drop-in replacement for HuggingFace Transformers `5.16` fused three-dimensional `*MoeExperts`
    blocks (`OlmoeExperts`, `Qwen2MoeExperts`, `Qwen3MoeExperts`, `MixtralExperts`) and standalone
    `BitLockMoeExperts` layers.

    Compiles a single cached `Lsi4MoeExpertsPlan` (`128 * num_experts` bytes in VRAM on GPU via
    `lsi4_moe_experts_plan_create_per_expert` or `lsi4_moe_experts_plan_create_stacked`, supporting
    both separate `(gate, up, down)` and single-upload fused `(gate_up_proj, down_proj)` 3D tensors)
    and dispatches the 4-launch integer Matrix-Core pipeline
    (`bucket+slice -> gate_up_swiglu -> grouped_down -> combine`) via `lsi4_moe_experts_plan_exec`
    (or one-shot `lsi4_exec_moe_experts`) with zero per-token `build_aux_struct`, zero `.nonzero()` /
    `.item()` host synchronizations, and `0` `stream_sync_calls`.

    Used by:
      - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer._process_model_before_weight_loading`)
      - `integrations/lsi4_hf/weight_conversions.py` (`Lsi4StackedMoeDeserialize.convert`)
      - `prebuild_model_moe_plans` in this module
      - `integrations/lsi4_vllm/test_vllm_plugin.py`
      - Re-exported as `lsi4_hf.Lsi4MoeExperts` and `bitlock.BitLockMoeExperts`
    Calls:
      - `build_moe_proj_input`, `build_moe_proj_input_from_buffers`, `_is_silu_activation`
      - `desc_from_tensor`, `get_runtime_context`, `moe_experts_plan_create_per_expert`,
        `moe_experts_plan_create_stacked`, `moe_experts_plan_exec`, `exec_moe_experts`,
        `torch_dtype_to_code` (`abi.py`)
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: Any = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
        runtime_opts: dict[str, Any] | None = None,
        layer_name: str = "",
        use_cached_plan: bool = True,
        create_submodules: bool = True,
        torch_stage_rne: bool = False,
        proj_names: tuple[str, str, str] = ("gate_proj", "up_proj", "down_proj"),
        weight_block_size: tuple[int, int] | list[int] | None = None,
        stacked_planes_bytes: tuple[int, int, int] | None = None,
        fused_gate_up: bool = False,
    ) -> None:
        """
        Initialize `Lsi4MoeExperts` metadata, empty native plan caches, and either `num_experts`
        `_Lsi4SingleExpertMLP` child modules (when `create_submodules=True`) or optional stacked 3D
        placeholder `uint8` buffers (when `stacked_planes_bytes` is provided for `.safetensors`
        streaming).

        Used by:
          - `Lsi4MoeExperts.from_stacked` and `Lsi4MoeExperts.from_fused_stacked` in this class
          - `integrations/lsi4_hf/quantizer.py:Lsi4HfQuantizer._process_model_before_weight_loading`
          - Direct callers constructing `Lsi4MoeExperts` / `BitLockMoeExperts` modules.
        Calls:
          - `super().__init__`, `nn.SiLU`, `self.add_module`, `self.register_buffer`, `_Lsi4SingleExpertMLP`
        """
        super().__init__()
        if len(proj_names) != 3:
            raise ValueError(f"Expected 3 expert projection names (gate, up, down), got {proj_names!r}")
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.act_fn = nn.SiLU() if act_fn is None else act_fn
        self.runtime_opts = dict(runtime_opts or {})
        self.layer_name = layer_name
        self.use_cached_plan = bool(use_cached_plan)
        self.torch_stage_rne = bool(torch_stage_rne)
        self.proj_names: tuple[str, str, str] = (str(proj_names[0]), str(proj_names[1]), str(proj_names[2]))
        self.weight_block_size = weight_block_size
        self._is_stacked_payload = False
        self._is_fused_stacked_payload = False
        self._stacked_companions: dict[str, dict[str, torch.Tensor]] = {}

        self._plan_ptr: int = 0
        self._plan_key: tuple[Any, ...] | None = None
        self._plan_keep_refs: list[Any] = []
        self._cached_triplets: Any = None
        self._cached_num_triplets: int = 0
        self._cached_lib: Any = None
        self._cached_ctx: ctypes.c_void_p | None = None
        self._fast_exec_fn: Any = None
        self._fast_anchor_ptr: int = 0
        self._fast_dev_idx: int = -1
        self._plan_on_gpu: bool = False
        self._finalizer: weakref.finalize | None = None

        if create_submodules:
            for expert_idx in range(self.num_experts):
                self.add_module(
                    str(expert_idx),
                    _Lsi4SingleExpertMLP(
                        self.hidden_dim,
                        self.intermediate_dim,
                        self.act_fn,
                        dtype=dtype,
                        device=device,
                        proj_names=self.proj_names,
                    ),
                )
        elif stacked_planes_bytes is not None:
            g_len, u_len, d_len = (max(0, int(x)) for x in stacked_planes_bytes)
            g_desc = torch.empty(64, dtype=torch.uint8, device=device)
            g_planes = torch.empty(g_len, dtype=torch.uint8, device=device)
            if fused_gate_up:
                u_desc = g_desc
                u_planes = g_planes
            else:
                u_desc = torch.empty(64, dtype=torch.uint8, device=device)
                u_planes = torch.empty(u_len, dtype=torch.uint8, device=device)
            d_desc = torch.empty(64, dtype=torch.uint8, device=device)
            d_planes = torch.empty(d_len, dtype=torch.uint8, device=device)
            self.register_buffer("gate_lsi4_desc", g_desc)
            self.register_buffer("gate_lsi4_planes", g_planes)
            self.register_buffer("up_lsi4_desc", u_desc)
            self.register_buffer("up_lsi4_planes", u_planes)
            self.register_buffer("down_lsi4_desc", d_desc)
            self.register_buffer("down_lsi4_planes", d_planes)
            self._is_stacked_payload = True
            self._is_fused_stacked_payload = bool(fused_gate_up)

    def _attach_stacked_lsi4_buffers(
        self,
        gate_desc: torch.Tensor,
        gate_planes: torch.Tensor,
        up_desc: torch.Tensor,
        up_planes: torch.Tensor,
        down_desc: torch.Tensor,
        down_planes: torch.Tensor,
        num_experts: int,
        intermediate_dim: int,
        hidden_dim: int,
        is_fused_gate_up: bool,
        gate_companions: dict[str, torch.Tensor] | None = None,
        up_companions: dict[str, torch.Tensor] | None = None,
        down_companions: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """
        Single shared helper attaching separate or fused stacked 3D Mixture-of-Experts `lsi4_desc`,
        `lsi4_planes`, and companion buffers onto this module.

        When `is_fused_gate_up=True`, `gate` and `up` bind the exact same contiguous `uint8`
        tensor storage (`gate_lsi4_planes.data_ptr() == up_lsi4_planes.data_ptr()` with zero
        `.clone()` duplication) so `moe_executor.rs:create_moe_experts_plan_stacked` uploads and
        binds the fused `[num_experts, 2 * intermediate_dim, hidden_dim]` payload once across
        `2 * num_experts` half-slices.

        Used by:
          - `set_stacked_lsi4_payload` and `set_fused_stacked_lsi4_payload` in this class.
        Calls:
          - `self.close`, `self.register_buffer`
        """
        self.close()
        for key in [k for k in self._modules.keys() if k.isdigit()]:
            self._modules.pop(key, None)
        for key in [k for k in self._buffers.keys() if k.startswith(("_gate_comp_", "_up_comp_", "_down_comp_"))]:
            self._buffers.pop(key, None)

        self.num_experts = int(num_experts)
        self.intermediate_dim = int(intermediate_dim)
        self.hidden_dim = int(hidden_dim)
        self._is_stacked_payload = True
        self._is_fused_stacked_payload = bool(is_fused_gate_up)

        g_desc_u8 = gate_desc.contiguous().view(torch.uint8)
        g_planes_u8 = gate_planes.contiguous().view(torch.uint8)
        if is_fused_gate_up:
            u_desc_u8 = g_desc_u8
            u_planes_u8 = g_planes_u8
        else:
            u_desc_u8 = up_desc.contiguous().view(torch.uint8)
            u_planes_u8 = up_planes.contiguous().view(torch.uint8)
        d_desc_u8 = down_desc.contiguous().view(torch.uint8)
        d_planes_u8 = down_planes.contiguous().view(torch.uint8)

        self.register_buffer("gate_lsi4_desc", g_desc_u8)
        self.register_buffer("gate_lsi4_planes", g_planes_u8)
        self.register_buffer("up_lsi4_desc", u_desc_u8)
        self.register_buffer("up_lsi4_planes", u_planes_u8)
        self.register_buffer("down_lsi4_desc", d_desc_u8)
        self.register_buffer("down_lsi4_planes", d_planes_u8)

        self._stacked_companions = {}
        if is_fused_gate_up:
            if gate_companions:
                for comp_key, comp_val in gate_companions.items():
                    vc = comp_val.contiguous()
                    self.register_buffer(f"_gate_comp_{comp_key}", vc)
                    self.register_buffer(f"_up_comp_{comp_key}", vc)
        else:
            for pfx, comp_map in (("gate", gate_companions), ("up", up_companions)):
                if comp_map:
                    for comp_key, comp_val in comp_map.items():
                        self.register_buffer(f"_{pfx}_comp_{comp_key}", comp_val.contiguous())
        if down_companions:
            for comp_key, comp_val in down_companions.items():
                self.register_buffer(f"_down_comp_{comp_key}", comp_val.contiguous())

    @classmethod
    def from_stacked(
        cls,
        gate_desc: torch.Tensor,
        gate_planes: torch.Tensor,
        up_desc: torch.Tensor,
        up_planes: torch.Tensor,
        down_desc: torch.Tensor,
        down_planes: torch.Tensor,
        gate_companions: dict[str, torch.Tensor] | None = None,
        up_companions: dict[str, torch.Tensor] | None = None,
        down_companions: dict[str, torch.Tensor] | None = None,
        act_fn: Any = None,
        runtime_opts: dict[str, Any] | None = None,
        layer_name: str = "",
        use_cached_plan: bool = True,
        torch_stage_rne: bool = False,
        weight_block_size: tuple[int, int] | list[int] | None = None,
    ) -> "Lsi4MoeExperts":
        """
        Construct a `BitLockMoeExperts` / `Lsi4MoeExperts` module from separate stacked 3D
        `(gate, up, down)` payloads.

        Used by:
          - `integrations/lsi4_vllm/test_vllm_plugin.py`
          - External callers instantiating `BitLockMoeExperts` from separate 3D `.safetensors` tensors.
        Calls:
          - `desc_from_tensor`, `cls.__init__`, `self.set_stacked_lsi4_payload`
        """
        g_hd = desc_from_tensor(gate_desc)
        mod = cls(
            num_experts=int(g_hd.num_experts),
            hidden_dim=int(g_hd.k_cols),
            intermediate_dim=int(g_hd.m_rows),
            act_fn=act_fn,
            dtype=torch.bfloat16,
            device=gate_planes.device,
            runtime_opts=runtime_opts,
            layer_name=layer_name,
            use_cached_plan=use_cached_plan,
            create_submodules=False,
            torch_stage_rne=torch_stage_rne,
            weight_block_size=weight_block_size,
        )
        mod.set_stacked_lsi4_payload(
            gate_desc=gate_desc,
            gate_planes=gate_planes,
            up_desc=up_desc,
            up_planes=up_planes,
            down_desc=down_desc,
            down_planes=down_planes,
            gate_companions=gate_companions,
            up_companions=up_companions,
            down_companions=down_companions,
        )
        return mod

    @classmethod
    def from_fused_stacked(
        cls,
        gate_up_desc: torch.Tensor,
        gate_up_planes: torch.Tensor,
        down_desc: torch.Tensor,
        down_planes: torch.Tensor,
        gate_up_companions: dict[str, torch.Tensor] | None = None,
        down_companions: dict[str, torch.Tensor] | None = None,
        act_fn: Any = None,
        runtime_opts: dict[str, Any] | None = None,
        layer_name: str = "",
        use_cached_plan: bool = True,
        torch_stage_rne: bool = False,
        weight_block_size: tuple[int, int] | list[int] | None = None,
    ) -> "Lsi4MoeExperts":
        """
        Construct a `BitLockMoeExperts` / `Lsi4MoeExperts` module from fused stacked 3D
        `gate_up_proj` (`[num_experts, 2 * intermediate_dim, hidden_dim]`) and `down_proj`
        (`[num_experts, hidden_dim, intermediate_dim]`) payloads without duplicating VRAM.

        Used by:
          - External callers and verification suites instantiating fused 3D `BitLockMoeExperts`.
        Calls:
          - `desc_from_tensor`, `cls.__init__`, `self.set_fused_stacked_lsi4_payload`
        """
        gu_hd = desc_from_tensor(gate_up_desc)
        d_hd = desc_from_tensor(down_desc)
        mod = cls(
            num_experts=int(gu_hd.num_experts),
            hidden_dim=int(d_hd.m_rows),
            intermediate_dim=int(d_hd.k_cols),
            act_fn=act_fn,
            dtype=torch.bfloat16,
            device=gate_up_planes.device,
            runtime_opts=runtime_opts,
            layer_name=layer_name,
            use_cached_plan=use_cached_plan,
            create_submodules=False,
            torch_stage_rne=torch_stage_rne,
            weight_block_size=weight_block_size,
        )
        mod.set_fused_stacked_lsi4_payload(
            gate_up_desc=gate_up_desc,
            gate_up_planes=gate_up_planes,
            down_desc=down_desc,
            down_planes=down_planes,
            gate_up_companions=gate_up_companions,
            down_companions=down_companions,
        )
        return mod

    def set_stacked_lsi4_payload(
        self,
        gate_desc: torch.Tensor,
        gate_planes: torch.Tensor,
        up_desc: torch.Tensor,
        up_planes: torch.Tensor,
        down_desc: torch.Tensor,
        down_planes: torch.Tensor,
        gate_companions: dict[str, torch.Tensor] | None = None,
        up_companions: dict[str, torch.Tensor] | None = None,
        down_companions: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """
        Validate and attach separate stacked 3D `(gate, up, down)` `lsi4_desc` and `lsi4_planes`
        buffers onto this module.

        Used by:
          - `Lsi4MoeExperts.from_stacked` in this class
          - `integrations/lsi4_hf/weight_conversions.py:Lsi4StackedMoeDeserialize.convert`
        Calls:
          - `desc_from_tensor`, `self._attach_stacked_lsi4_buffers`
        """
        g_hd = desc_from_tensor(gate_desc)
        u_hd = desc_from_tensor(up_desc)
        d_hd = desc_from_tensor(down_desc)
        if int(g_hd.num_experts) != int(u_hd.num_experts) or int(g_hd.num_experts) != int(d_hd.num_experts):
            raise ValueError("Mismatched num_experts across stacked gate/up/down descriptors.")
        if int(g_hd.m_rows) != int(u_hd.m_rows) or int(g_hd.m_rows) != int(d_hd.k_cols):
            raise ValueError("Mismatched intermediate_dim across stacked gate/up/down descriptors.")
        if int(g_hd.k_cols) != int(u_hd.k_cols) or int(g_hd.k_cols) != int(d_hd.m_rows):
            raise ValueError("Mismatched hidden_dim across stacked gate/up/down descriptors.")
        self._attach_stacked_lsi4_buffers(
            gate_desc=gate_desc,
            gate_planes=gate_planes,
            up_desc=up_desc,
            up_planes=up_planes,
            down_desc=down_desc,
            down_planes=down_planes,
            num_experts=int(g_hd.num_experts),
            intermediate_dim=int(g_hd.m_rows),
            hidden_dim=int(g_hd.k_cols),
            is_fused_gate_up=False,
            gate_companions=gate_companions,
            up_companions=up_companions,
            down_companions=down_companions,
        )

    def set_fused_stacked_lsi4_payload(
        self,
        gate_up_desc: torch.Tensor,
        gate_up_planes: torch.Tensor,
        down_desc: torch.Tensor,
        down_planes: torch.Tensor,
        gate_up_companions: dict[str, torch.Tensor] | None = None,
        down_companions: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """
        Validate and attach fused stacked 3D `gate_up_proj` (`[num_experts, 2 * intermediate_dim, hidden_dim]`)
        and `down_proj` (`[num_experts, hidden_dim, intermediate_dim]`) buffers onto this module,
        aliasing `gate_lsi4_planes` and `up_lsi4_planes` to the exact same `uint8` tensor storage
        (`0` duplicate VRAM uploads).

        Used by:
          - `Lsi4MoeExperts.from_fused_stacked` in this class
          - `integrations/lsi4_hf/weight_conversions.py:Lsi4StackedMoeDeserialize.convert`
        Calls:
          - `desc_from_tensor`, `self._attach_stacked_lsi4_buffers`
        """
        gu_hd = desc_from_tensor(gate_up_desc)
        d_hd = desc_from_tensor(down_desc)
        if int(gu_hd.num_experts) != int(d_hd.num_experts):
            raise ValueError(
                f"Mismatched num_experts between fused gate_up_proj ({int(gu_hd.num_experts)}) and down_proj ({int(d_hd.num_experts)})."
            )
        if int(gu_hd.m_rows) != 2 * int(d_hd.k_cols):
            raise ValueError(
                f"Expected fused gate_up_proj m_rows ({int(gu_hd.m_rows)}) == 2 * down_proj k_cols ({int(d_hd.k_cols)})."
            )
        if int(gu_hd.k_cols) != int(d_hd.m_rows):
            raise ValueError(
                f"Expected fused gate_up_proj k_cols ({int(gu_hd.k_cols)}) == down_proj m_rows ({int(d_hd.m_rows)})."
            )
        self._attach_stacked_lsi4_buffers(
            gate_desc=gate_up_desc,
            gate_planes=gate_up_planes,
            up_desc=gate_up_desc,
            up_planes=gate_up_planes,
            down_desc=down_desc,
            down_planes=down_planes,
            num_experts=int(gu_hd.num_experts),
            intermediate_dim=int(d_hd.k_cols),
            hidden_dim=int(d_hd.m_rows),
            is_fused_gate_up=True,
            gate_companions=gate_up_companions,
            up_companions=gate_up_companions,
            down_companions=down_companions,
        )

    def _get_stacked_companion_dict(self, pfx: str) -> dict[str, torch.Tensor]:
        """
        Collect registered stacked companion buffers for projection `pfx` (`gate`, `up`, or `down`).

        Used by:
          - `prebuild_plan` in this class.
        Calls:
          - Iterates `self._buffers` (`0` external calls).
        """
        out: dict[str, torch.Tensor] = {}
        prefix_str = f"_{pfx}_comp_"
        for buf_name, buf_val in self._buffers.items():
            if buf_name.startswith(prefix_str) and isinstance(buf_val, torch.Tensor):
                out[buf_name[len(prefix_str) :]] = buf_val
        return out

    def _resolve_effective_runtime_opts(self) -> dict[str, Any]:
        """
        Resolve lossless runtime options from `self.runtime_opts` or the first child `Lsi4Linear`.

        Used by:
          - `prebuild_plan` in this class.
        Calls:
          - Inspects `self.runtime_opts` and child `0.gate_proj` attributes (`0` external calls).
        """
        if self.runtime_opts:
            return self.runtime_opts
        exp0 = self._modules.get("0")
        if exp0 is not None:
            gate0 = getattr(exp0, "gate_proj", None) or getattr(exp0, "w1", None)
            child_opts = getattr(gate0, "runtime_opts", None)
            if isinstance(child_opts, dict) and child_opts:
                return child_opts
        return {}

    def _anchor_data_ptr(self) -> int:
        """
        Return an O(1) buffer `data_ptr()` sentinel detecting weight replacement without `.to(...)`.

        Used by:
          - `prebuild_plan`, `forward_oneshot`, and `forward` in this class.
        Calls:
          - `torch.Tensor.data_ptr` on expert `0` or `gate_lsi4_planes`.
        """
        if self._is_stacked_payload:
            gp = self._buffers.get("gate_lsi4_planes")
            return int(gp.data_ptr()) if gp is not None else 0
        exp0 = self._modules.get("0")
        if exp0 is None:
            return 0
        g0 = getattr(exp0, "gate_proj", None) or getattr(exp0, "w1", None)
        if g0 is None:
            return 0
        p0 = getattr(g0, "lsi4_planes", None)
        if isinstance(p0, torch.Tensor):
            return int(p0.data_ptr())
        w0 = getattr(g0, "weight", None)
        if isinstance(w0, torch.Tensor):
            return int(w0.data_ptr())
        return 0

    def _apply(self, fn: Any, *args: Any, **kwargs: Any) -> "Lsi4MoeExperts":
        """
        Invalidate any compiled `Lsi4MoeExpertsPlan` before moving weights across devices, and
        preserve single-storage pointer aliasing between `gate_lsi4_planes` and `up_lsi4_planes`
        across `.to(...)` / `.cuda()` / `.cpu()` transfers when `_is_fused_stacked_payload` is active.

        Used by:
          - `torch.nn.Module._apply` during `.to(...)`, `.cuda()`, or `.cpu()` transfers.
        Calls:
          - `self.close`, `super()._apply`
        """
        self.close()
        shared_comp_keys: list[str] = []
        if self._is_fused_stacked_payload:
            if "up_lsi4_desc" in self._buffers and "gate_lsi4_desc" in self._buffers:
                self._buffers["up_lsi4_desc"] = None
            if "up_lsi4_planes" in self._buffers and "gate_lsi4_planes" in self._buffers:
                self._buffers["up_lsi4_planes"] = None
            for buf_name in list(self._buffers.keys()):
                if buf_name.startswith("_gate_comp_"):
                    comp_k = buf_name[len("_gate_comp_") :]
                    if f"_up_comp_{comp_k}" in self._buffers:
                        shared_comp_keys.append(comp_k)
                        self._buffers[f"_up_comp_{comp_k}"] = None

        res = super()._apply(fn, *args, **kwargs)

        if self._is_fused_stacked_payload:
            g_desc = self._buffers.get("gate_lsi4_desc")
            if isinstance(g_desc, torch.Tensor):
                if not g_desc.is_contiguous():
                    g_desc = g_desc.contiguous()
                    self._buffers["gate_lsi4_desc"] = g_desc
                self._buffers["up_lsi4_desc"] = g_desc
            g_planes = self._buffers.get("gate_lsi4_planes")
            if isinstance(g_planes, torch.Tensor):
                if not g_planes.is_contiguous():
                    g_planes = g_planes.contiguous()
                    self._buffers["gate_lsi4_planes"] = g_planes
                self._buffers["up_lsi4_planes"] = g_planes
            for comp_k in shared_comp_keys:
                gc = self._buffers.get(f"_gate_comp_{comp_k}")
                if isinstance(gc, torch.Tensor):
                    if not gc.is_contiguous():
                        gc = gc.contiguous()
                        self._buffers[f"_gate_comp_{comp_k}"] = gc
                    self._buffers[f"_up_comp_{comp_k}"] = gc
        return res

    def prebuild_plan(self) -> bool:
        """
        Compile and cache `Lsi4MoeExpertsPlan` (plus cached `Lsi4MoeExpertTripletC` descriptors)
        once on the resident device of the expert weights (`0` per-token `build_aux_struct`).
        Returns `True` when a native C-ABI plan or triplet table is ready for execution.

        Used by:
          - `forward_oneshot` and `forward` in this class
          - `prebuild_model_moe_plans` in this module
          - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer._process_model_after_weight_loading`)
        Calls:
          - `_is_silu_activation`, `self._resolve_effective_runtime_opts`, `self._anchor_data_ptr`,
            `self.close`, `self._get_stacked_companion_dict`, `build_moe_proj_input_from_buffers`,
            `build_moe_proj_input`, `get_runtime_context`, `moe_experts_plan_create_stacked`,
            `moe_experts_plan_create_per_expert`, `weakref.finalize`
        """
        if not _is_silu_activation(self.act_fn) or self.num_experts <= 0:
            return False

        eff_opts = self._resolve_effective_runtime_opts()
        acc_mode = int(eff_opts.get("accuracy_mode", ACCURACY_OUTPUT_REFERRED))
        if acc_mode not in (ACCURACY_STRICT_BITWISE, ACCURACY_OUTPUT_REFERRED):
            raise ValueError(f"Non-lossless accuracy_mode {acc_mode} is forbidden in BitLockMoeExperts.")

        anchor_ptr = self._anchor_data_ptr()
        if anchor_ptr == 0:
            return False
        if (self._plan_ptr != 0 or self._cached_triplets is not None) and self._fast_anchor_ptr == anchor_ptr:
            return True

        self.close()
        keep_refs: list[Any] = []
        try:
            if self._is_stacked_payload:
                g_in, g_hd, g_refs, g_cuda, g_dev, g_ext_cpu = build_moe_proj_input_from_buffers(
                    self.gate_lsi4_desc,
                    self.gate_lsi4_planes,
                    companion_holder=self._get_stacked_companion_dict("gate"),
                    weight_block_size=self.weight_block_size,
                )
                u_in, _u_hd, u_refs, u_cuda, u_dev, u_ext_cpu = build_moe_proj_input_from_buffers(
                    self.up_lsi4_desc,
                    self.up_lsi4_planes,
                    companion_holder=self._get_stacked_companion_dict("up"),
                    weight_block_size=self.weight_block_size,
                )
                d_in, _d_hd, d_refs, d_cuda, d_dev, d_ext_cpu = build_moe_proj_input_from_buffers(
                    self.down_lsi4_desc,
                    self.down_lsi4_planes,
                    companion_holder=self._get_stacked_companion_dict("down"),
                    weight_block_size=self.weight_block_size,
                )
                if not (g_cuda == u_cuda == d_cuda) or not (g_dev == u_dev == d_dev):
                    return False
                if not g_cuda and (g_ext_cpu or u_ext_cpu or d_ext_cpu):
                    return False
                all_cuda = g_cuda
                device_id = g_dev
                acc_eff = int(eff_opts.get("accuracy_mode", int(g_hd.accuracy_mode)))
                if acc_eff not in (ACCURACY_STRICT_BITWISE, ACCURACY_OUTPUT_REFERRED):
                    raise ValueError(f"Invalid accuracy_mode {acc_eff}")
                triplet = Lsi4MoeExpertTripletC(gate=g_in, up=u_in, down=d_in)
                keep_refs.extend(g_refs)
                keep_refs.extend(u_refs)
                keep_refs.extend(d_refs)
                keep_refs.extend([g_in, u_in, d_in, triplet])

                backend_pref = int(eff_opts.get("backend_pref", 0)) if all_cuda else 1
                vram_max = eff_opts.get("vram_max") if all_cuda else "0"
                lib, ctx = get_runtime_context(
                    disabled_dtypes_mask=int(eff_opts.get("disabled_dtypes_mask", 0)),
                    backend_pref=backend_pref,
                    accuracy_mode=acc_eff,
                    device_id=device_id,
                    vram_max=vram_max,
                    mem_max=eff_opts.get("max_memory") or eff_opts.get("mem_max"),
                )
                plan_ptr = 0
                if self.use_cached_plan:
                    plan_ptr = moe_experts_plan_create_stacked(ctx, g_in, u_in, d_in, lib=lib)
                self._cached_triplets = triplet
                self._cached_num_triplets = 1
            else:
                triplet_array_cls = Lsi4MoeExpertTripletC * self.num_experts
                triplets_arr = triplet_array_cls()
                all_cuda_flags: set[bool] = set()
                dev_ids: set[int] = set()
                any_ext_cpu_aux = False
                first_desc_acc = acc_mode

                for eid in range(self.num_experts):
                    exp_mod = self._modules.get(str(eid))
                    if exp_mod is None:
                        return False
                    gate_m = getattr(exp_mod, "gate_proj", None) or getattr(exp_mod, "w1", None)
                    up_m = getattr(exp_mod, "up_proj", None) or getattr(exp_mod, "w3", None)
                    down_m = getattr(exp_mod, "down_proj", None) or getattr(exp_mod, "w2", None)
                    if gate_m is None or up_m is None or down_m is None:
                        return False

                    g_in, g_hd, g_refs, g_cuda, g_dev, g_ext_cpu = build_moe_proj_input(gate_m, acc_mode)
                    u_in, _u_hd, u_refs, u_cuda, u_dev, u_ext_cpu = build_moe_proj_input(up_m, acc_mode)
                    d_in, _d_hd, d_refs, d_cuda, d_dev, d_ext_cpu = build_moe_proj_input(down_m, acc_mode)
                    if eid == 0:
                        first_desc_acc = int(g_hd.accuracy_mode)
                    all_cuda_flags.update((g_cuda, u_cuda, d_cuda))
                    dev_ids.update((g_dev, u_dev, d_dev))
                    any_ext_cpu_aux = any_ext_cpu_aux or g_ext_cpu or u_ext_cpu or d_ext_cpu

                    triplets_arr[eid].gate = g_in
                    triplets_arr[eid].up = u_in
                    triplets_arr[eid].down = d_in
                    keep_refs.extend(g_refs)
                    keep_refs.extend(u_refs)
                    keep_refs.extend(d_refs)
                    keep_refs.extend([g_in, u_in, d_in])

                if len(all_cuda_flags) != 1 or len(dev_ids) != 1:
                    return False
                all_cuda = next(iter(all_cuda_flags))
                device_id = next(iter(dev_ids))
                if not all_cuda and any_ext_cpu_aux:
                    return False

                acc_eff = int(eff_opts.get("accuracy_mode", first_desc_acc))
                if acc_eff not in (ACCURACY_STRICT_BITWISE, ACCURACY_OUTPUT_REFERRED):
                    raise ValueError(f"Invalid accuracy_mode {acc_eff}")
                keep_refs.append(triplets_arr)

                backend_pref = int(eff_opts.get("backend_pref", 0)) if all_cuda else 1
                vram_max = eff_opts.get("vram_max") if all_cuda else "0"
                lib, ctx = get_runtime_context(
                    disabled_dtypes_mask=int(eff_opts.get("disabled_dtypes_mask", 0)),
                    backend_pref=backend_pref,
                    accuracy_mode=acc_eff,
                    device_id=device_id,
                    vram_max=vram_max,
                    mem_max=eff_opts.get("max_memory") or eff_opts.get("mem_max"),
                )
                plan_ptr = 0
                if self.use_cached_plan:
                    plan_ptr = moe_experts_plan_create_per_expert(ctx, triplets_arr, self.num_experts, lib=lib)
                self._cached_triplets = triplets_arr
                self._cached_num_triplets = self.num_experts
        except RuntimeError:
            self.close()
            return False

        self._plan_ptr = plan_ptr
        self._plan_key = (all_cuda, device_id, anchor_ptr, self.use_cached_plan)
        self._plan_keep_refs = keep_refs
        self._cached_lib = lib
        self._cached_ctx = ctx
        self._fast_exec_fn = lib.lib.lsi4_moe_experts_plan_exec if plan_ptr else None
        self._fast_anchor_ptr = self._anchor_data_ptr()
        self._fast_dev_idx = device_id
        self._plan_on_gpu = all_cuda
        if plan_ptr:
            self._finalizer = weakref.finalize(self, _raw_free_moe_experts_plan, lib, plan_ptr)
        return True

    def forward_oneshot(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Execute this SwiGLU Mixture-of-Experts layer via one-shot `lsi4_exec_moe_experts` using
        pre-built `Lsi4MoeExpertTripletC` descriptors (`0` per-token `build_aux_struct`, `0` host syncs).

        Used by:
          - `forward` in this class (when `self.use_cached_plan == False`)
          - `integrations/lsi4_vllm/test_vllm_plugin.py`
        Calls:
          - `self._anchor_data_ptr`, `self.prebuild_plan`, `torch_dtype_to_code`, `exec_moe_experts`
        """
        orig_shape = hidden_states.shape
        if len(orig_shape) == 0 or orig_shape[-1] != self.hidden_dim:
            raise ValueError(
                f"BitLockMoeExperts({self.layer_name}): expected last dim {self.hidden_dim}, got {tuple(orig_shape)}"
            )
        x_2d = (
            hidden_states
            if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
            else hidden_states.reshape(-1, self.hidden_dim).contiguous()
        )
        n_tokens = int(x_2d.shape[0])
        if n_tokens == 0:
            return torch.zeros_like(hidden_states)

        if self._cached_triplets is None or self._anchor_data_ptr() != self._fast_anchor_ptr:
            if not self.prebuild_plan():
                raise RuntimeError(f"BitLockMoeExperts({self.layer_name}): failed to bind expert triplets.")

        ids_2d = top_k_index.reshape(n_tokens, -1)
        ids_i32 = (
            ids_2d
            if (ids_2d.dtype == torch.int32 and ids_2d.is_contiguous())
            else ids_2d.to(dtype=torch.int32).contiguous()
        )
        top_k = int(ids_i32.shape[1])
        w_f32: torch.Tensor | None = None
        if top_k_weights is not None:
            w_2d = top_k_weights.reshape(n_tokens, top_k)
            w_f32 = (
                w_2d
                if (w_2d.dtype == torch.float32 and w_2d.is_contiguous())
                else w_2d.to(dtype=torch.float32).contiguous()
            )
        act_code = torch_dtype_to_code(x_2d.dtype)

        if self._plan_on_gpu and is_rocm_hip_tensor(x_2d):
            y_2d = torch.empty((n_tokens, self.hidden_dim), dtype=x_2d.dtype, device=x_2d.device)
            stream_ptr = current_hip_stream(x_2d.device)
            exec_moe_experts(
                ctx=self._cached_ctx,
                triplets=self._cached_triplets,
                num_triplets=self._cached_num_triplets,
                x_ptr=int(x_2d.data_ptr()),
                expert_ids_ptr=int(ids_i32.data_ptr()),
                expert_weights_ptr=int(w_f32.data_ptr()) if w_f32 is not None else 0,
                y_ptr=int(y_2d.data_ptr()),
                act_dtype=act_code,
                out_dtype=act_code,
                n_tokens=n_tokens,
                top_k=top_k,
                mem_flags=MEM_FLAG_HIP_DATA_HOST_DESC
                | (MEM_FLAG_MOE_TORCH_STAGE_RNE if self.torch_stage_rne else 0),
                hip_stream=stream_ptr,
                lib=self._cached_lib,
            )
            return y_2d if len(orig_shape) == 2 else y_2d.view(*orig_shape[:-1], self.hidden_dim)

        x_cpu = x_2d if x_2d.device.type == "cpu" else x_2d.to("cpu")
        ids_cpu = ids_i32 if ids_i32.device.type == "cpu" else ids_i32.to("cpu")
        w_cpu = None if w_f32 is None else (w_f32 if w_f32.device.type == "cpu" else w_f32.to("cpu"))
        y_cpu = torch.empty((n_tokens, self.hidden_dim), dtype=x_cpu.dtype, device="cpu")
        exec_moe_experts(
            ctx=self._cached_ctx,
            triplets=self._cached_triplets,
            num_triplets=self._cached_num_triplets,
            x_ptr=int(x_cpu.data_ptr()),
            expert_ids_ptr=int(ids_cpu.data_ptr()),
            expert_weights_ptr=int(w_cpu.data_ptr()) if w_cpu is not None else 0,
            y_ptr=int(y_cpu.data_ptr()),
            act_dtype=act_code,
            out_dtype=act_code,
            n_tokens=n_tokens,
            top_k=top_k,
            mem_flags=MEM_FLAG_ALL_HOST,
            hip_stream=0,
            lib=self._cached_lib,
        )
        y_out = y_cpu if x_2d.device.type == "cpu" else y_cpu.to(x_2d.device, non_blocking=True)
        return y_out if len(orig_shape) == 2 else y_out.view(*orig_shape[:-1], self.hidden_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Dispatch routed token activations across `top_k_index` scaled by `top_k_weights`.

        Fast path on GPU: invokes cached `lsi4_moe_experts_plan_exec` (`4` grouped Matrix-Core
        launches, `0` `build_aux_struct`, `0` `.nonzero()`/`.item()`, `0` `stream_sync_calls`).

        Used by:
          - PyTorch `nn.Module.__call__` during Transformer Mixture-of-Experts forward passes.
        Calls:
          - `self._anchor_data_ptr`, `self.forward_oneshot`, `self.prebuild_plan`,
            `torch_dtype_to_code`, `liblsi4.so:lsi4_moe_experts_plan_exec`, `moe_experts_plan_exec`,
            `_Lsi4SingleExpertMLP.forward` (only on custom non-SiLU activations)
        """
        if top_k_index.is_floating_point():
            raise TypeError(
                f"BitLockMoeExperts.forward expected integer top_k_index, got {top_k_index.dtype}"
            )

        if (
            self._plan_ptr != 0
            and self._plan_on_gpu
            and is_rocm_hip_tensor(hidden_states)
            and (hidden_states.device.index or 0) == self._fast_dev_idx
            and self._anchor_data_ptr() == self._fast_anchor_ptr
        ):
            orig_shape = hidden_states.shape
            if len(orig_shape) >= 1 and orig_shape[-1] == self.hidden_dim:
                x_2d = (
                    hidden_states
                    if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
                    else hidden_states.reshape(-1, self.hidden_dim).contiguous()
                )
                n_tokens = int(x_2d.shape[0])
                if n_tokens == 0:
                    return torch.zeros_like(hidden_states)
                ids_2d = (
                    top_k_index
                    if (top_k_index.ndim == 2 and top_k_index.shape[0] == n_tokens)
                    else top_k_index.reshape(n_tokens, -1)
                )
                ids_i32 = (
                    ids_2d
                    if (ids_2d.dtype == torch.int32 and ids_2d.is_contiguous())
                    else ids_2d.to(dtype=torch.int32).contiguous()
                )
                top_k = int(ids_i32.shape[1])
                ew_ptr = None
                w_f32: torch.Tensor | None = None
                if top_k_weights is not None:
                    w_2d = (
                        top_k_weights
                        if (top_k_weights.ndim == 2 and top_k_weights.shape[0] == n_tokens)
                        else top_k_weights.reshape(n_tokens, top_k)
                    )
                    w_f32 = (
                        w_2d
                        if (w_2d.dtype == torch.float32 and w_2d.is_contiguous())
                        else w_2d.to(dtype=torch.float32).contiguous()
                    )
                    ew_ptr = w_f32.data_ptr()
                act_code = torch_dtype_to_code(x_2d.dtype)
                y_2d = torch.empty((n_tokens, self.hidden_dim), dtype=x_2d.dtype, device=x_2d.device)
                stream_ptr = current_hip_stream(x_2d.device)
                rc = self._fast_exec_fn(
                    self._cached_ctx,
                    self._plan_ptr,
                    x_2d.data_ptr(),
                    ids_i32.data_ptr(),
                    ew_ptr,
                    y_2d.data_ptr(),
                    act_code,
                    act_code,
                    n_tokens,
                    top_k,
                    MEM_FLAG_HIP_DATA_HOST_DESC
                    | (MEM_FLAG_MOE_TORCH_STAGE_RNE if self.torch_stage_rne else 0),
                    stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(
                        f"lsi4_moe_experts_plan_exec failed on {self.layer_name} (rc={rc}): {self._cached_lib.last_error()}"
                    )
                return y_2d if len(orig_shape) == 2 else y_2d.view(*orig_shape[:-1], self.hidden_dim)

        orig_shape = hidden_states.shape
        if len(orig_shape) == 0 or orig_shape[-1] != self.hidden_dim:
            raise ValueError(
                f"BitLockMoeExperts({self.layer_name}): expected last dim {self.hidden_dim}, got {tuple(orig_shape)}"
            )
        x_2d = (
            hidden_states
            if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
            else hidden_states.reshape(-1, self.hidden_dim).contiguous()
        )
        n_tokens = int(x_2d.shape[0])
        if n_tokens == 0:
            return torch.zeros_like(hidden_states)

        if not self.use_cached_plan:
            return self.forward_oneshot(hidden_states, top_k_index, top_k_weights)

        if (self._plan_ptr == 0 and self._cached_triplets is None) or (
            self._anchor_data_ptr() != self._fast_anchor_ptr
        ):
            self.prebuild_plan()

        if self._plan_ptr != 0:
            ids_2d = top_k_index.reshape(n_tokens, -1)
            ids_i32 = (
                ids_2d
                if (ids_2d.dtype == torch.int32 and ids_2d.is_contiguous())
                else ids_2d.to(dtype=torch.int32).contiguous()
            )
            top_k = int(ids_i32.shape[1])
            w_f32 = None
            if top_k_weights is not None:
                w_2d = top_k_weights.reshape(n_tokens, top_k)
                w_f32 = (
                    w_2d
                    if (w_2d.dtype == torch.float32 and w_2d.is_contiguous())
                    else w_2d.to(dtype=torch.float32).contiguous()
                )
            act_code = torch_dtype_to_code(x_2d.dtype)

            if self._plan_on_gpu and is_rocm_hip_tensor(x_2d):
                y_2d = torch.empty((n_tokens, self.hidden_dim), dtype=x_2d.dtype, device=x_2d.device)
                stream_ptr = current_hip_stream(x_2d.device)
                moe_experts_plan_exec(
                    ctx=self._cached_ctx,
                    plan_ptr=self._plan_ptr,
                    x_ptr=int(x_2d.data_ptr()),
                    expert_ids_ptr=int(ids_i32.data_ptr()),
                    expert_weights_ptr=int(w_f32.data_ptr()) if w_f32 is not None else 0,
                    y_ptr=int(y_2d.data_ptr()),
                    act_dtype=act_code,
                    out_dtype=act_code,
                    n_tokens=n_tokens,
                    top_k=top_k,
                    mem_flags=MEM_FLAG_HIP_DATA_HOST_DESC
                | (MEM_FLAG_MOE_TORCH_STAGE_RNE if self.torch_stage_rne else 0),
                    hip_stream=stream_ptr,
                    lib=self._cached_lib,
                )
                return y_2d if len(orig_shape) == 2 else y_2d.view(*orig_shape[:-1], self.hidden_dim)

            # Host CPU (`--verify-cpu`), non-ROCm accelerators, or hybrid cold-expert offload.
            x_cpu = x_2d if x_2d.device.type == "cpu" else x_2d.to("cpu")
            ids_cpu = ids_i32 if ids_i32.device.type == "cpu" else ids_i32.to("cpu")
            w_cpu = None if w_f32 is None else (w_f32 if w_f32.device.type == "cpu" else w_f32.to("cpu"))
            y_cpu = torch.empty((n_tokens, self.hidden_dim), dtype=x_cpu.dtype, device="cpu")
            moe_experts_plan_exec(
                ctx=self._cached_ctx,
                plan_ptr=self._plan_ptr,
                x_ptr=int(x_cpu.data_ptr()),
                expert_ids_ptr=int(ids_cpu.data_ptr()),
                expert_weights_ptr=int(w_cpu.data_ptr()) if w_cpu is not None else 0,
                y_ptr=int(y_cpu.data_ptr()),
                act_dtype=act_code,
                out_dtype=act_code,
                n_tokens=n_tokens,
                top_k=top_k,
                mem_flags=MEM_FLAG_ALL_HOST,
                hip_stream=0,
                lib=self._cached_lib,
            )
            y_out = y_cpu if x_2d.device.type == "cpu" else y_cpu.to(x_2d.device, non_blocking=True)
            return y_out if len(orig_shape) == 2 else y_out.view(*orig_shape[:-1], self.hidden_dim)

        # Fallback solely for non-SiLU custom activation callables (sync-free tensor masking, 0 .nonzero()/.item()).
        if self._is_stacked_payload:
            raise RuntimeError(
                f"BitLockMoeExperts({self.layer_name}): stacked 3D Mixture-of-Experts requires SiLU activation and compiled native plan."
            )
        ids_i64 = top_k_index.reshape(n_tokens, -1).to(dtype=torch.int64)
        if top_k_weights is not None:
            weights_2d = top_k_weights.reshape(n_tokens, -1).to(dtype=torch.float32)
        else:
            weights_2d = torch.ones((n_tokens, ids_i64.shape[1]), dtype=torch.float32, device=x_2d.device)
        one_hot = F.one_hot(ids_i64, num_classes=self.num_experts).to(dtype=torch.float32)
        per_expert_scale = (one_hot * weights_2d.unsqueeze(-1)).sum(dim=1)  # [n_tokens, num_experts]
        acc_f32 = torch.zeros((n_tokens, self.hidden_dim), dtype=torch.float32, device=x_2d.device)
        for expert_idx in range(self.num_experts):
            exp_mod = self._modules[str(expert_idx)]
            exp_out = exp_mod(x_2d).to(dtype=torch.float32)
            acc_f32 = acc_f32 + exp_out * per_expert_scale[:, expert_idx : expert_idx + 1]
        y_fallback = acc_f32.to(dtype=x_2d.dtype)
        return y_fallback if len(orig_shape) == 2 else y_fallback.view(*orig_shape[:-1], self.hidden_dim)

    def close(self) -> None:
        """
        Idempotently release any compiled `Lsi4MoeExpertsPlan` handle via `lsi4_moe_experts_plan_free`.

        Used by:
          - `_attach_stacked_lsi4_buffers`, `_apply`, `prebuild_plan`, and `__del__` in this class.
        Calls:
          - `weakref.finalize.__call__`, `_raw_free_moe_experts_plan`
        """
        fin = getattr(self, "_finalizer", None)
        ptr = getattr(self, "_plan_ptr", 0)
        lib = getattr(self, "_cached_lib", None)
        self._finalizer = None
        self._plan_ptr = 0
        self._plan_key = None
        self._plan_keep_refs = []
        self._cached_triplets = None
        self._cached_num_triplets = 0
        self._fast_exec_fn = None
        self._fast_anchor_ptr = 0
        self._fast_dev_idx = -1
        self._plan_on_gpu = False
        if fin is not None:
            try:
                fin()
            except Exception:
                pass
        elif ptr:
            _raw_free_moe_experts_plan(lib, ptr)

    _destroy_plan = close

    def __del__(self) -> None:
        """
        Ensure native `Lsi4MoeExpertsPlan` resources are released when garbage-collected.

        Used by:
          - Python garbage collector upon `Lsi4MoeExperts` finalization.
        Calls:
          - `self.close`
        """
        try:
            self.close()
        except Exception:
            pass


BitLockMoeExperts = Lsi4MoeExperts


# --- Stage 6: Post-Load Model Mixture-of-Experts Plan Prebuilder & Router / Norm Auditor ---


def prebuild_model_moe_plans(model: nn.Module) -> dict[str, int]:
    """
    Walk `model` once after checkpoint loading to:
      1. Precompile cached `Lsi4MoeExpertsPlan` and `Lsi4MoeGroupedPlan` handles across all
         `BitLockMoeExperts` / `Lsi4MoeGroupedLinear` layers (`0` first-token plan-build latency).
      2. Ensure router gate projections (`ROLE_MOE_ROUTER_GATE` or `.mlp.gate` / `.router` modules)
         never enable `ExactFunnel` vocabulary pruning and strictly use lossless mode codes `0..1`.
      3. Verify `1D` `BF16` / `FP16` / `FP32` normalization vectors remain in native floating-point
         precision (`0` lossy casts).

    Used by:
      - `integrations/lsi4_hf/quantizer.py` (`Lsi4HfQuantizer._process_model_after_weight_loading`)
      - `scripts/run_checkpoint.py` (`_load_runtime_model`)
      - `integrations/lsi4_vllm/test_vllm_plugin.py`
      - Re-exported as `lsi4_hf.prebuild_model_moe_plans` and `bitlock.prebuild_model_moe_plans`
    Calls:
      - `Lsi4MoeExperts.prebuild_plan`, `Lsi4MoeGroupedLinear.prebuild_plan`, `Lsi4Linear._get_host_desc`
    """
    moe_layers = 0
    prebuilt_moe_plans = 0
    router_gates = 0
    norm_1d_layers = 0

    for name, mod in model.named_modules():
        if isinstance(mod, (Lsi4MoeExperts, Lsi4MoeGroupedLinear)):
            moe_layers += 1
            if not mod.layer_name:
                mod.layer_name = name
            if mod.prebuild_plan():
                prebuilt_moe_plans += 1
            continue

        is_router_name = is_moe_router_gate(name, mod)
        if isinstance(mod, Lsi4Linear):
            hd = mod._host_desc
            if hd is None and mod.lsi4_desc is not None and mod.lsi4_desc.numel() == 64 and mod.lsi4_desc.device.type != "meta":
                hd = mod._get_host_desc()
            if hd is not None and int(hd.accuracy_mode) not in (ACCURACY_STRICT_BITWISE, ACCURACY_OUTPUT_REFERRED):
                raise ValueError(f"{name}: non-lossless accuracy_mode {int(hd.accuracy_mode)} is forbidden.")
            if is_router_name or (hd is not None and int(hd.role) == ROLE_MOE_ROUTER_GATE):
                mod.use_exact_funnel = False
                mod.is_lm_head = False
                router_gates += 1
        elif (isinstance(mod, nn.Linear) and is_router_name) or "TopKRouter" in type(mod).__name__:
            router_gates += 1
        else:
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor) and w.ndim == 1 and w.device.type != "meta":
                if not w.is_floating_point():
                    raise TypeError(f"{name}: expected floating-point 1D norm weight, got {w.dtype}")
                norm_1d_layers += 1

    return {
        "moe_layers": moe_layers,
        "prebuilt_moe_plans": prebuilt_moe_plans,
        "router_gates": router_gates,
        "norm_1d_layers": norm_1d_layers,
    }


__all__ = [
    "BitLockMoeExperts",
    "BitLockMoeGroupedLinear",
    "BitLockTopKRouter",
    "Lsi4MoeExperts",
    "Lsi4MoeGroupedLinear",
    "Lsi4TopKRouter",
    "_Lsi4SingleExpertMLP",
    "build_moe_proj_input",
    "build_moe_proj_input_from_buffers",
    "compute_lossless_topk_routing",
    "is_moe_router_gate",
    "prebuild_model_moe_plans",
]
