# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
`vLLM` Mixture-of-Experts execution method (`Lsi4VllmMoeMethod`) dispatching compressed
3-projection SwiGLU (`gate`, `up`, `down`) and single-projection 3D grouped Mixture-of-Experts
payloads through cached `Lsi4MoeExpertsPlan`, `Lsi4MoeGroupedPlan`, and `lsi4_exec_moe_experts`
in `liblsi4.so`.

Chronological lifecycle execution order in this module:
  1. `_raw_destroy_vllm_moe_plan` and `_destroy_vllm_moe_plan`: cycle-free `weakref.finalize` and
     explicit teardown helpers invoking `lsi4_moe_experts_plan_free` or `lsi4_moe_grouped_plan_free`.
  2. `Lsi4VllmMoeMethod.__init__`: validates lossless `accuracy_mode_code` (`0` or `1`) on
     `Lsi4VllmConfig`.
  3. `Lsi4VllmMoeMethod.create_weights`: registers non-trainable `uint8` `lsi4_desc` (`64` bytes)
     and `lsi4_planes` parameters for stacked 3D SwiGLU (`gate`, `up`, `down`), per-expert 2D
     SwiGLU (`expert_{e}_{gate,up,down}`), or single-projection 3D grouped Mixture-of-Experts.
  4. `Lsi4VllmMoeMethod._compile_plan` and `process_weights_after_loading`: decode `TensorRuntimeDesc`
     headers once on host CPU, prepare companion scales once, and precompile `Lsi4MoeExpertsPlan`
     or `Lsi4MoeGroupedPlan` (`0` per-token `build_aux_struct` calls).
  5. `Lsi4VllmMoeMethod.apply`: computes optional lossless `FP32` `top_k` routing when
     `router_logits` are provided, then dispatches `lsi4_moe_experts_plan_exec`,
     `lsi4_moe_grouped_plan_exec`, or `lsi4_exec_moe_experts` with `0` `.nonzero()` / `.item()`
     host synchronizations and `0` `stream_sync_calls` on GPU tensors.

Used by:
  - `integrations/lsi4_vllm/config.py:Lsi4VllmConfig.get_quant_method`
  - `integrations/lsi4_vllm/__init__.py` (public re-export)
  - `integrations/lsi4_vllm/test_vllm_plugin.py`
Calls:
  - `integrations/lsi4_hf/abi.py` (`ACCURACY_OUTPUT_REFERRED`, `ACCURACY_STRICT_BITWISE`,
    `Lsi4MoeExpertTripletC`, `MEM_FLAG_ALL_HOST`, `MEM_FLAG_HIP_DATA_HOST_DESC`,
    `desc_from_tensor`, `exec_moe_experts`, `get_runtime_context`,
    `moe_experts_plan_create_per_expert`, `moe_experts_plan_create_stacked`,
    `moe_experts_plan_exec`, `moe_grouped_plan_create`, `moe_grouped_plan_exec`,
    `torch_dtype_to_code`)
  - `integrations/lsi4_hf/companion_tensors.py` (`build_aux_struct`, `clear_cached_companions`,
    `ensure_precomputed_companions`)
  - `integrations/lsi4_hf/moe_experts.py` (`build_moe_proj_input`, `build_moe_proj_input_from_buffers`,
    `compute_lossless_topk_routing`)
"""

from __future__ import annotations

import ctypes
import weakref
from typing import TYPE_CHECKING, Any

import torch

from lsi4_hf.abi import (
    ACCURACY_OUTPUT_REFERRED,
    ACCURACY_STRICT_BITWISE,
    Lsi4MoeExpertTripletC,
    MEM_FLAG_ALL_HOST,
    MEM_FLAG_HIP_DATA_HOST_DESC,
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
from lsi4_hf.companion_tensors import (
    build_aux_struct,
    clear_cached_companions,
    ensure_precomputed_companions,
)
from lsi4_hf.moe_experts import (
    build_moe_proj_input,
    build_moe_proj_input_from_buffers,
    compute_lossless_topk_routing,
)

from .shims import _VllmFusedMoEMethodBase

if TYPE_CHECKING:
    from .config import Lsi4VllmConfig


def _raw_destroy_vllm_moe_plan(lib: Any, plan_ptr: int, is_experts_plan: bool) -> None:
    """
    Release a native `Lsi4MoeExpertsPlan` or `Lsi4MoeGroupedPlan` without retaining `layer`.

    Used by:
      - `weakref.finalize` in `Lsi4VllmMoeMethod._compile_plan` and `_destroy_vllm_moe_plan`.
    Calls:
      - `liblsi4.so:lsi4_moe_experts_plan_free` or `liblsi4.so:lsi4_moe_grouped_plan_free`
    """
    if plan_ptr and lib is not None:
        try:
            if is_experts_plan:
                lib.lib.lsi4_moe_experts_plan_free(ctypes.c_void_p(int(plan_ptr)))
            else:
                lib.lib.lsi4_moe_grouped_plan_free(ctypes.c_void_p(int(plan_ptr)))
        except Exception:
            pass


def _destroy_vllm_moe_plan(layer: torch.nn.Module) -> None:
    """
    Idempotently destroy any compiled Mixture-of-Experts plan and clear cached references on `layer`.

    Used by:
      - `Lsi4VllmMoeMethod._compile_plan`, `Lsi4VllmMoeMethod.process_weights_after_loading`, and
        `integrations/lsi4_vllm/test_vllm_plugin.py`.
    Calls:
      - `weakref.finalize.__call__`, `_raw_destroy_vllm_moe_plan`
    """
    fin = getattr(layer, "_lsi4_moe_plan_finalizer", None)
    ptr = getattr(layer, "_lsi4_moe_plan_ptr", 0)
    lib = getattr(layer, "_lsi4_moe_cached_lib", None)
    is_exp = bool(getattr(layer, "_lsi4_moe_is_experts_plan", True))

    layer._lsi4_moe_plan_finalizer = None
    layer._lsi4_moe_plan_ptr = 0
    layer._lsi4_moe_plan_key = None
    layer._lsi4_moe_keep_refs = []
    layer._lsi4_moe_triplets = None
    layer._lsi4_moe_num_triplets = 0
    layer._lsi4_moe_cached_lib = None
    layer._lsi4_moe_cached_ctx = None
    layer._lsi4_moe_fast_exec_fn = None
    layer._lsi4_moe_anchor_ptr = 0
    layer._lsi4_moe_dev_idx = -1
    layer._lsi4_moe_on_gpu = False
    if fin is not None:
        try:
            fin()
        except Exception:
            pass
    elif ptr:
        _raw_destroy_vllm_moe_plan(lib, ptr, is_exp)


class Lsi4VllmMoeMethod(_VllmFusedMoEMethodBase):
    """
    `vLLM` `FusedMoEMethodBase` implementation executing compressed SwiGLU `(gate, up, down)` and
    single-projection grouped Mixture-of-Experts layers through `liblsi4.so` with cached plans
    and zero host stream synchronizations.

    Used by:
      - `integrations/lsi4_vllm/config.py:Lsi4VllmConfig.get_quant_method` and `test_vllm_plugin.py`.
    Calls:
      - `_destroy_vllm_moe_plan`, `build_moe_proj_input`, `build_moe_proj_input_from_buffers`,
        `compute_lossless_topk_routing` (`lsi4_hf.moe_experts`)
      - `desc_from_tensor`, `get_runtime_context`, `moe_experts_plan_create_stacked`,
        `moe_experts_plan_create_per_expert`, `moe_grouped_plan_create`, `moe_experts_plan_exec`,
        `moe_grouped_plan_exec`, `exec_moe_experts`, `torch_dtype_to_code` (`lsi4_hf.abi`)
      - `build_aux_struct`, `clear_cached_companions`, `ensure_precomputed_companions` (`lsi4_hf.companion_tensors`)
    """

    def __init__(self, quant_config: "Lsi4VllmConfig") -> None:
        """
        Validate lossless `quant_config.accuracy_mode_code` (`0` or `1`) and store `self.quant_config`.

        Used by:
          - `integrations/lsi4_vllm/config.py:Lsi4VllmConfig.get_quant_method`
        Calls:
          - Validates `quant_config.accuracy_mode_code` (`0` external calls).
        """
        if int(quant_config.accuracy_mode_code) not in (ACCURACY_STRICT_BITWISE, ACCURACY_OUTPUT_REFERRED):
            raise ValueError(
                f"Lsi4VllmMoeMethod requires lossless accuracy_mode_code in (0, 1), got {quant_config.accuracy_mode_code}"
            )
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        """
        Register compressed `uint8` `lsi4_desc` (`64` bytes) and `lsi4_planes` parameters on `layer`:
          - Stacked 3D SwiGLU mode when `gate_planes_byte_len` (or `swiglu=True`) is supplied.
          - Per-expert 2D SwiGLU mode when `per_expert_planes_byte_lens` (`list[tuple[int, int, int]]`)
            is supplied.
          - Single-projection 3D grouped mode when `planes_byte_len` is supplied.

        Used by:
          - Upstream `vLLM` fused Mixture-of-Experts layer construction and `test_vllm_plugin.py`.
        Calls:
          - `_attach_extra`, `torch.nn.Parameter`, `torch.nn.Module.register_parameter`
        """
        layer.num_experts = int(num_experts)
        layer.hidden_size = int(hidden_size)
        layer.intermediate_size_per_partition = int(intermediate_size_per_partition)

        reserved_keys = {
            "planes_byte_len",
            "gate_planes_byte_len",
            "up_planes_byte_len",
            "down_planes_byte_len",
            "per_expert_planes_byte_lens",
            "swiglu",
            "out_features",
        }

        def _attach_extra(p: torch.nn.Parameter) -> torch.nn.Parameter:
            """
            Forward non-reserved `vLLM` weight-loader attributes from `extra_weight_attrs` onto `p`.

            Used by:
              - `Lsi4VllmMoeMethod.create_weights` in this class.
            Calls:
              - `setattr` (`0` external calls).
            """
            for k, v in extra_weight_attrs.items():
                if k not in reserved_keys:
                    setattr(p, k, v)
            return p

        per_exp_lens = extra_weight_attrs.get("per_expert_planes_byte_lens")
        has_stacked_swiglu = bool(
            extra_weight_attrs.get("swiglu", False)
            or ("gate_planes_byte_len" in extra_weight_attrs)
            or ("up_planes_byte_len" in extra_weight_attrs)
            or ("down_planes_byte_len" in extra_weight_attrs)
        )

        if per_exp_lens is not None:
            if len(per_exp_lens) != int(num_experts):
                raise ValueError(
                    f"per_expert_planes_byte_lens length {len(per_exp_lens)} != num_experts {num_experts}"
                )
            layer._lsi4_moe_layout = "swiglu_per_expert"
            layer._lsi4_out_features = int(hidden_size)
            for eid, (g_len, u_len, d_len) in enumerate(per_exp_lens):
                for proj_name, plen in (("gate", g_len), ("up", u_len), ("down", d_len)):
                    dp = _attach_extra(torch.nn.Parameter(torch.empty(64, dtype=torch.uint8), requires_grad=False))
                    pp = _attach_extra(
                        torch.nn.Parameter(torch.empty(max(0, int(plen)), dtype=torch.uint8), requires_grad=False)
                    )
                    layer.register_parameter(f"expert_{eid}_{proj_name}_lsi4_desc", dp)
                    layer.register_parameter(f"expert_{eid}_{proj_name}_lsi4_planes", pp)
        elif has_stacked_swiglu:
            layer._lsi4_moe_layout = "swiglu_stacked"
            layer._lsi4_out_features = int(hidden_size)
            g_len = int(extra_weight_attrs.get("gate_planes_byte_len", 0))
            u_len = int(extra_weight_attrs.get("up_planes_byte_len", 0))
            d_len = int(extra_weight_attrs.get("down_planes_byte_len", 0))
            for proj_name, plen in (("gate", g_len), ("up", u_len), ("down", d_len)):
                dp = _attach_extra(torch.nn.Parameter(torch.empty(64, dtype=torch.uint8), requires_grad=False))
                pp = _attach_extra(torch.nn.Parameter(torch.empty(max(0, plen), dtype=torch.uint8), requires_grad=False))
                layer.register_parameter(f"{proj_name}_lsi4_desc", dp)
                layer.register_parameter(f"{proj_name}_lsi4_planes", pp)
        else:
            layer._lsi4_moe_layout = "grouped_single"
            layer._lsi4_out_features = int(
                extra_weight_attrs.get("out_features", intermediate_size_per_partition)
            )
            planes_len = int(extra_weight_attrs.get("planes_byte_len", 0))
            desc_param = _attach_extra(torch.nn.Parameter(torch.empty(64, dtype=torch.uint8), requires_grad=False))
            planes_param = _attach_extra(
                torch.nn.Parameter(torch.empty(max(0, planes_len), dtype=torch.uint8), requires_grad=False)
            )
            layer.register_parameter("lsi4_desc", desc_param)
            layer.register_parameter("lsi4_planes", planes_param)
            layer._lsi4_host_desc = None

        layer._lsi4_moe_plan_ptr = 0
        layer._lsi4_moe_plan_key = None
        layer._lsi4_moe_is_experts_plan = layer._lsi4_moe_layout != "grouped_single"
        layer._lsi4_moe_keep_refs = []
        layer._lsi4_moe_triplets = None
        layer._lsi4_moe_num_triplets = 0
        layer._lsi4_moe_cached_lib = None
        layer._lsi4_moe_cached_ctx = None
        layer._lsi4_moe_fast_exec_fn = None
        layer._lsi4_moe_anchor_ptr = 0
        layer._lsi4_moe_dev_idx = -1
        layer._lsi4_moe_on_gpu = False
        layer._lsi4_moe_plan_finalizer = None

    @staticmethod
    def _detect_layout(layer: torch.nn.Module) -> str:
        """
        Infer the Mixture-of-Experts weight layout attached to `layer`.

        Used by:
          - `_compile_plan`, `process_weights_after_loading`, and `apply` in this class.
        Calls:
          - `getattr` / `hasattr` (`0` external calls).
        """
        explicit = getattr(layer, "_lsi4_moe_layout", None)
        if isinstance(explicit, str) and explicit:
            return explicit
        if hasattr(layer, "gate_lsi4_desc") and hasattr(layer, "gate_lsi4_planes"):
            return "swiglu_stacked"
        if hasattr(layer, "expert_0_gate_lsi4_desc") or hasattr(layer, "experts"):
            return "swiglu_per_expert"
        return "grouped_single"

    @staticmethod
    def _anchor_ptr_for_layer(layer: torch.nn.Module, layout: str) -> int:
        """
        Return an O(1) `data_ptr()` sentinel detecting weight relocation on `layer`.

        Used by:
          - `_compile_plan` and `apply` in this class.
        Calls:
          - `torch.Tensor.data_ptr` on the first expert/grouped plane buffer.
        """
        if layout == "swiglu_stacked":
            t = getattr(layer, "gate_lsi4_planes", None)
            return int(t.data_ptr()) if isinstance(t, torch.Tensor) and t.numel() > 0 else 0
        if layout == "swiglu_per_expert":
            t = getattr(layer, "expert_0_gate_lsi4_planes", None)
            if isinstance(t, torch.Tensor) and t.numel() > 0:
                return int(t.data_ptr())
            exps = getattr(layer, "experts", None)
            if exps is not None and len(exps) > 0:
                g0 = getattr(exps[0], "gate_proj", None) or getattr(exps[0], "w1", None)
                p0 = getattr(g0, "lsi4_planes", None)
                if isinstance(p0, torch.Tensor) and p0.numel() > 0:
                    return int(p0.data_ptr())
                w0 = getattr(g0, "weight", None)
                if isinstance(w0, torch.Tensor) and w0.numel() > 0:
                    return int(w0.data_ptr())
            return 0
        t = getattr(layer, "lsi4_planes", None)
        return int(t.data_ptr()) if isinstance(t, torch.Tensor) and t.numel() > 0 else 0

    def _compile_plan(self, layer: torch.nn.Module) -> bool:
        """
        Compile and cache `Lsi4MoeExpertsPlan` (`create_stacked` / `create_per_expert`) or
        `Lsi4MoeGroupedPlan` (`create`) once on `layer`, retaining strong buffer references.

        Used by:
          - `process_weights_after_loading` and `apply` in this class.
        Calls:
          - `self._detect_layout`, `self._anchor_ptr_for_layer`, `_destroy_vllm_moe_plan`,
            `build_moe_proj_input_from_buffers`, `build_moe_proj_input`, `get_runtime_context`,
            `moe_experts_plan_create_stacked`, `moe_experts_plan_create_per_expert`,
            `desc_from_tensor`, `ensure_precomputed_companions`, `build_aux_struct`,
            `moe_grouped_plan_create`, `weakref.finalize`
        """
        layout = self._detect_layout(layer)
        anchor_ptr = self._anchor_ptr_for_layer(layer, layout)
        if anchor_ptr == 0:
            return False
        if getattr(layer, "_lsi4_moe_plan_ptr", 0) != 0 and getattr(layer, "_lsi4_moe_anchor_ptr", 0) == anchor_ptr:
            return True

        _destroy_vllm_moe_plan(layer)
        acc_code = int(self.quant_config.accuracy_mode_code)
        if acc_code not in (ACCURACY_STRICT_BITWISE, ACCURACY_OUTPUT_REFERRED):
            raise ValueError(f"Non-lossless accuracy_mode_code {acc_code} is forbidden.")

        if layout == "swiglu_stacked":
            for pfx in ("gate", "up", "down"):
                pt = getattr(layer, f"{pfx}_lsi4_planes", None)
                if isinstance(pt, torch.Tensor) and not pt.is_contiguous():
                    pt.data = pt.data.contiguous()
            g_in, g_hd, g_refs, g_cuda, g_dev, _ = build_moe_proj_input_from_buffers(
                layer.gate_lsi4_desc,
                layer.gate_lsi4_planes,
                companion_holder=getattr(layer, "gate_companions", None),
            )
            u_in, _u_hd, u_refs, u_cuda, u_dev, _ = build_moe_proj_input_from_buffers(
                layer.up_lsi4_desc,
                layer.up_lsi4_planes,
                companion_holder=getattr(layer, "up_companions", None),
            )
            d_in, d_hd, d_refs, d_cuda, d_dev, _ = build_moe_proj_input_from_buffers(
                layer.down_lsi4_desc,
                layer.down_lsi4_planes,
                companion_holder=getattr(layer, "down_companions", None),
            )
            if not (g_cuda == u_cuda == d_cuda) or not (g_dev == u_dev == d_dev):
                raise RuntimeError("Mismatched device residency across stacked gate/up/down MoE planes.")
            all_cuda = g_cuda
            device_id = g_dev
            layer.num_experts = int(g_hd.num_experts)
            layer.hidden_size = int(g_hd.k_cols)
            layer.intermediate_size_per_partition = int(g_hd.m_rows)
            layer._lsi4_out_features = int(d_hd.m_rows)

            want_vk = int(self.quant_config.backend_pref) == 3
            backend_pref = int(self.quant_config.backend_pref) if (all_cuda or want_vk) else 1
            vram_max = self.quant_config.vram_max if (all_cuda or want_vk) else "0"
            lib, ctx = get_runtime_context(
                disabled_dtypes_mask=self.quant_config.disabled_dtypes_mask,
                backend_pref=backend_pref,
                accuracy_mode=acc_code,
                device_id=device_id,
                vram_max=vram_max,
                mem_max=getattr(self.quant_config, "max_memory", self.quant_config.mem_max),
            )
            triplet = Lsi4MoeExpertTripletC(gate=g_in, up=u_in, down=d_in)
            plan_ptr = moe_experts_plan_create_stacked(ctx, g_in, u_in, d_in, lib=lib)
            keep_refs: list[Any] = [*g_refs, *u_refs, *d_refs, g_in, u_in, d_in, triplet]

            layer._lsi4_moe_plan_ptr = plan_ptr
            layer._lsi4_moe_is_experts_plan = True
            layer._lsi4_moe_keep_refs = keep_refs
            layer._lsi4_moe_triplets = triplet
            layer._lsi4_moe_num_triplets = 1
            layer._lsi4_moe_cached_lib = lib
            layer._lsi4_moe_cached_ctx = ctx
            layer._lsi4_moe_fast_exec_fn = lib.lib.lsi4_moe_experts_plan_exec
            layer._lsi4_moe_anchor_ptr = self._anchor_ptr_for_layer(layer, layout)
            layer._lsi4_moe_dev_idx = device_id
            layer._lsi4_moe_on_gpu = all_cuda
            layer._lsi4_moe_plan_finalizer = weakref.finalize(
                layer, _raw_destroy_vllm_moe_plan, lib, plan_ptr, True
            )
            return True

        if layout == "swiglu_per_expert":
            num_exp = int(layer.num_experts)
            triplet_array_cls = Lsi4MoeExpertTripletC * num_exp
            triplets_arr = triplet_array_cls()
            keep_refs = []
            cuda_flags: set[bool] = set()
            dev_ids: set[int] = set()

            exps_sub = getattr(layer, "experts", None)
            for eid in range(num_exp):
                if exps_sub is not None:
                    exp_m = exps_sub[eid]
                    gm = getattr(exp_m, "gate_proj", None) or getattr(exp_m, "w1", None)
                    um = getattr(exp_m, "up_proj", None) or getattr(exp_m, "w3", None)
                    dm = getattr(exp_m, "down_proj", None) or getattr(exp_m, "w2", None)
                    g_in, g_hd, g_refs, g_cuda, g_dev, _ = build_moe_proj_input(gm, acc_code)
                    u_in, _u_hd, u_refs, u_cuda, u_dev, _ = build_moe_proj_input(um, acc_code)
                    d_in, d_hd, d_refs, d_cuda, d_dev, _ = build_moe_proj_input(dm, acc_code)
                else:
                    for pfx in ("gate", "up", "down"):
                        pt = getattr(layer, f"expert_{eid}_{pfx}_lsi4_planes")
                        if not pt.is_contiguous():
                            pt.data = pt.data.contiguous()
                    g_in, g_hd, g_refs, g_cuda, g_dev, _ = build_moe_proj_input_from_buffers(
                        getattr(layer, f"expert_{eid}_gate_lsi4_desc"),
                        getattr(layer, f"expert_{eid}_gate_lsi4_planes"),
                    )
                    u_in, _u_hd, u_refs, u_cuda, u_dev, _ = build_moe_proj_input_from_buffers(
                        getattr(layer, f"expert_{eid}_up_lsi4_desc"),
                        getattr(layer, f"expert_{eid}_up_lsi4_planes"),
                    )
                    d_in, d_hd, d_refs, d_cuda, d_dev, _ = build_moe_proj_input_from_buffers(
                        getattr(layer, f"expert_{eid}_down_lsi4_desc"),
                        getattr(layer, f"expert_{eid}_down_lsi4_planes"),
                    )
                if eid == 0:
                    layer.hidden_size = int(g_hd.k_cols)
                    layer.intermediate_size_per_partition = int(g_hd.m_rows)
                    layer._lsi4_out_features = int(d_hd.m_rows)
                cuda_flags.update((g_cuda, u_cuda, d_cuda))
                dev_ids.update((g_dev, u_dev, d_dev))
                triplets_arr[eid].gate = g_in
                triplets_arr[eid].up = u_in
                triplets_arr[eid].down = d_in
                keep_refs.extend([*g_refs, *u_refs, *d_refs, g_in, u_in, d_in])

            if len(cuda_flags) != 1 or len(dev_ids) != 1:
                raise RuntimeError("Mismatched device residency across per-expert MoE triplets.")
            all_cuda = next(iter(cuda_flags))
            device_id = next(iter(dev_ids))
            keep_refs.append(triplets_arr)

            want_vk = int(self.quant_config.backend_pref) == 3
            backend_pref = int(self.quant_config.backend_pref) if (all_cuda or want_vk) else 1
            vram_max = self.quant_config.vram_max if (all_cuda or want_vk) else "0"
            lib, ctx = get_runtime_context(
                disabled_dtypes_mask=self.quant_config.disabled_dtypes_mask,
                backend_pref=backend_pref,
                accuracy_mode=acc_code,
                device_id=device_id,
                vram_max=vram_max,
                mem_max=getattr(self.quant_config, "max_memory", self.quant_config.mem_max),
            )
            plan_ptr = moe_experts_plan_create_per_expert(ctx, triplets_arr, num_exp, lib=lib)

            layer._lsi4_moe_plan_ptr = plan_ptr
            layer._lsi4_moe_is_experts_plan = True
            layer._lsi4_moe_keep_refs = keep_refs
            layer._lsi4_moe_triplets = triplets_arr
            layer._lsi4_moe_num_triplets = num_exp
            layer._lsi4_moe_cached_lib = lib
            layer._lsi4_moe_cached_ctx = ctx
            layer._lsi4_moe_fast_exec_fn = lib.lib.lsi4_moe_experts_plan_exec
            layer._lsi4_moe_anchor_ptr = self._anchor_ptr_for_layer(layer, layout)
            layer._lsi4_moe_dev_idx = device_id
            layer._lsi4_moe_on_gpu = all_cuda
            layer._lsi4_moe_plan_finalizer = weakref.finalize(
                layer, _raw_destroy_vllm_moe_plan, lib, plan_ptr, True
            )
            return True

        # Single-projection 3D grouped MoE (`lsi4_moe_grouped_plan_create`).
        planes = getattr(layer, "lsi4_planes", None)
        desc_t = getattr(layer, "lsi4_desc", None)
        if planes is None or desc_t is None or planes.numel() == 0:
            return False
        if not planes.is_contiguous():
            planes.data = planes.data.contiguous()
        host_desc = getattr(layer, "_lsi4_host_desc", None)
        if host_desc is None:
            host_desc = desc_from_tensor(desc_t)
            layer._lsi4_host_desc = host_desc
        layer.num_experts = int(host_desc.num_experts) if host_desc.num_experts > 0 else int(layer.num_experts)
        layer.hidden_size = int(host_desc.k_cols)
        layer._lsi4_out_features = int(host_desc.m_rows)

        ensure_precomputed_companions(layer, force=True)
        planes_cuda = is_rocm_hip_tensor(planes)
        if planes.device.type != "cpu" and not planes_cuda:
            planes = planes.detach().to("cpu").contiguous()
        device_id = int(planes.device.index or 0) if planes_cuda else 0
        want_vk = int(self.quant_config.backend_pref) == 3
        backend_pref = int(self.quant_config.backend_pref) if (planes_cuda or want_vk) else 1
        vram_max = self.quant_config.vram_max if (planes_cuda or want_vk) else "0"
        lib, ctx = get_runtime_context(
            disabled_dtypes_mask=self.quant_config.disabled_dtypes_mask,
            backend_pref=backend_pref,
            accuracy_mode=acc_code,
            device_id=device_id,
            vram_max=vram_max,
            mem_max=getattr(self.quant_config, "max_memory", self.quant_config.mem_max),
        )
        aux, aux_refs = build_aux_struct(
            layer,
            int(layer.num_experts) * int(host_desc.m_rows),
            int(host_desc.k_cols),
            planes_cuda,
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
        keep_refs = [planes, host_desc, *aux_refs]
        if aux is not None:
            keep_refs.append(aux)

        layer._lsi4_moe_plan_ptr = plan_ptr
        layer._lsi4_moe_is_experts_plan = False
        layer._lsi4_moe_keep_refs = keep_refs
        layer._lsi4_moe_triplets = None
        layer._lsi4_moe_num_triplets = 0
        layer._lsi4_moe_cached_lib = lib
        layer._lsi4_moe_cached_ctx = ctx
        layer._lsi4_moe_fast_exec_fn = lib.lib.lsi4_moe_grouped_plan_exec
        layer._lsi4_moe_anchor_ptr = self._anchor_ptr_for_layer(layer, layout)
        layer._lsi4_moe_dev_idx = device_id
        layer._lsi4_moe_on_gpu = planes_cuda
        layer._lsi4_moe_plan_finalizer = weakref.finalize(
            layer, _raw_destroy_vllm_moe_plan, lib, plan_ptr, False
        )
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """
        Decode `TensorRuntimeDesc` headers, enforce contiguous plane buffers once after weight
        loading, and precompile `Lsi4MoeExpertsPlan` or `Lsi4MoeGroupedPlan`.

        Used by:
          - Upstream `vLLM` post-load hook and `test_vllm_plugin.py`.
        Calls:
          - `_destroy_vllm_moe_plan`, `clear_cached_companions`, `self._detect_layout`,
            `desc_from_tensor`, `ensure_precomputed_companions`, `self._compile_plan`
        """
        _destroy_vllm_moe_plan(layer)
        clear_cached_companions(layer)
        layout = self._detect_layout(layer)
        if layout == "grouped_single":
            if hasattr(layer, "lsi4_desc") and layer.lsi4_desc is not None and layer.lsi4_desc.numel() == 64:
                layer._lsi4_host_desc = desc_from_tensor(layer.lsi4_desc)
                layer._lsi4_out_features = int(layer._lsi4_host_desc.m_rows)
                layer.hidden_size = int(layer._lsi4_host_desc.k_cols)
            if hasattr(layer, "lsi4_planes") and layer.lsi4_planes is not None:
                if not layer.lsi4_planes.is_contiguous():
                    layer.lsi4_planes.data = layer.lsi4_planes.data.contiguous()
            ensure_precomputed_companions(layer, force=True)
        self._compile_plan(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        router_logits: torch.Tensor | None = None,
        top_k: int | None = None,
        renormalize: bool = True,
        use_oneshot: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Execute Mixture-of-Experts forward projection via cached `Lsi4MoeExpertsPlan`,
        cached `Lsi4MoeGroupedPlan`, or one-shot `lsi4_exec_moe_experts` (`0` host syncs on GPU).

        Used by:
          - Upstream `vLLM` fused Mixture-of-Experts `forward` pass and `test_vllm_plugin.py`.
        Calls:
          - `self._detect_layout`, `self._anchor_ptr_for_layer`, `self._compile_plan`,
            `compute_lossless_topk_routing`, `torch_dtype_to_code`, `exec_moe_experts`,
            `liblsi4.so:lsi4_moe_experts_plan_exec`, `liblsi4.so:lsi4_moe_grouped_plan_exec`,
            `moe_experts_plan_exec`, `moe_grouped_plan_exec`
        """
        layout = self._detect_layout(layer)
        anchor_now = self._anchor_ptr_for_layer(layer, layout)
        if anchor_now == 0:
            raise RuntimeError("Lsi4VllmMoeMethod missing lsi4_desc/lsi4_planes; dense fallback forbidden.")

        if (
            getattr(layer, "_lsi4_moe_plan_ptr", 0) == 0
            or getattr(layer, "_lsi4_moe_anchor_ptr", 0) != anchor_now
        ):
            if not self._compile_plan(layer):
                raise RuntimeError("Lsi4VllmMoeMethod failed to compile Mixture-of-Experts execution plan.")

        in_features = int(layer.hidden_size)
        out_features = int(getattr(layer, "_lsi4_out_features", in_features))
        orig_shape = x.shape
        if len(orig_shape) == 0 or orig_shape[-1] != in_features:
            raise ValueError(
                f"Lsi4VllmMoeMethod: expected last dim {in_features}, got {tuple(orig_shape)}"
            )

        x_2d = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, in_features).contiguous()
        n_tokens = int(x_2d.shape[0])
        if n_tokens == 0:
            return torch.zeros((*orig_shape[:-1], out_features), dtype=x_2d.dtype, device=x_2d.device)

        if topk_ids is None:
            if router_logits is None:
                raise ValueError("Lsi4VllmMoeMethod.apply requires (topk_weights, topk_ids) or router_logits.")
            eff_top_k = int(top_k if top_k is not None else getattr(layer, "top_k", 2))
            topk_weights, topk_ids = compute_lossless_topk_routing(
                router_logits,
                top_k=eff_top_k,
                norm_topk_prob=renormalize,
                out_weight_dtype=torch.float32,
                index_dtype=torch.int32,
            )

        ids_2d = topk_ids if (topk_ids.ndim == 2 and topk_ids.shape[0] == n_tokens) else topk_ids.reshape(n_tokens, -1)
        ids_i32 = (
            ids_2d
            if (ids_2d.dtype == torch.int32 and ids_2d.is_contiguous())
            else ids_2d.to(dtype=torch.int32).contiguous()
        )
        eff_tk = int(ids_i32.shape[1])

        w_f32: torch.Tensor | None = None
        if topk_weights is not None:
            w_2d = (
                topk_weights
                if (topk_weights.ndim == 2 and topk_weights.shape[0] == n_tokens)
                else topk_weights.reshape(n_tokens, eff_tk)
            )
            w_f32 = (
                w_2d
                if (w_2d.dtype == torch.float32 and w_2d.is_contiguous())
                else w_2d.to(dtype=torch.float32).contiguous()
            )

        act_code = torch_dtype_to_code(x_2d.dtype)
        plan_ptr = int(layer._lsi4_moe_plan_ptr)
        is_experts = bool(layer._lsi4_moe_is_experts_plan)
        oneshot = bool(use_oneshot or getattr(layer, "_lsi4_use_oneshot_moe", False))

        if layer._lsi4_moe_on_gpu and is_rocm_hip_tensor(x_2d) and (x_2d.device.index or 0) == layer._lsi4_moe_dev_idx:
            y_2d = torch.empty((n_tokens, out_features), dtype=x_2d.dtype, device=x_2d.device)
            stream_ptr = current_hip_stream(x_2d.device)
            if oneshot and is_experts and layer._lsi4_moe_triplets is not None:
                exec_moe_experts(
                    ctx=layer._lsi4_moe_cached_ctx,
                    triplets=layer._lsi4_moe_triplets,
                    num_triplets=int(layer._lsi4_moe_num_triplets),
                    x_ptr=int(x_2d.data_ptr()),
                    expert_ids_ptr=int(ids_i32.data_ptr()),
                    expert_weights_ptr=int(w_f32.data_ptr()) if w_f32 is not None else 0,
                    y_ptr=int(y_2d.data_ptr()),
                    act_dtype=act_code,
                    out_dtype=act_code,
                    n_tokens=n_tokens,
                    top_k=eff_tk,
                    mem_flags=MEM_FLAG_HIP_DATA_HOST_DESC,
                    hip_stream=stream_ptr,
                    lib=layer._lsi4_moe_cached_lib,
                )
            else:
                ew_arg = w_f32.data_ptr() if w_f32 is not None else None
                rc = layer._lsi4_moe_fast_exec_fn(
                    layer._lsi4_moe_cached_ctx,
                    plan_ptr,
                    x_2d.data_ptr(),
                    ids_i32.data_ptr(),
                    ew_arg,
                    y_2d.data_ptr(),
                    act_code,
                    act_code,
                    n_tokens,
                    eff_tk,
                    MEM_FLAG_HIP_DATA_HOST_DESC,
                    stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(
                        f"liblsi4 vLLM MoE plan exec failed (rc={rc}): {layer._lsi4_moe_cached_lib.last_error()}"
                    )
            return y_2d if len(orig_shape) == 2 else y_2d.view(*orig_shape[:-1], out_features)

        x_cpu = x_2d if x_2d.device.type == "cpu" else x_2d.to("cpu")
        ids_cpu = ids_i32 if ids_i32.device.type == "cpu" else ids_i32.to("cpu")
        w_cpu = None if w_f32 is None else (w_f32 if w_f32.device.type == "cpu" else w_f32.to("cpu"))
        y_cpu = torch.empty((n_tokens, out_features), dtype=x_cpu.dtype, device="cpu")
        ew_ptr_cpu = int(w_cpu.data_ptr()) if w_cpu is not None else 0

        if oneshot and is_experts and layer._lsi4_moe_triplets is not None:
            exec_moe_experts(
                ctx=layer._lsi4_moe_cached_ctx,
                triplets=layer._lsi4_moe_triplets,
                num_triplets=int(layer._lsi4_moe_num_triplets),
                x_ptr=int(x_cpu.data_ptr()),
                expert_ids_ptr=int(ids_cpu.data_ptr()),
                expert_weights_ptr=ew_ptr_cpu,
                y_ptr=int(y_cpu.data_ptr()),
                act_dtype=act_code,
                out_dtype=act_code,
                n_tokens=n_tokens,
                top_k=eff_tk,
                mem_flags=MEM_FLAG_ALL_HOST,
                hip_stream=0,
                lib=layer._lsi4_moe_cached_lib,
            )
        elif is_experts:
            moe_experts_plan_exec(
                ctx=layer._lsi4_moe_cached_ctx,
                plan_ptr=plan_ptr,
                x_ptr=int(x_cpu.data_ptr()),
                expert_ids_ptr=int(ids_cpu.data_ptr()),
                expert_weights_ptr=ew_ptr_cpu,
                y_ptr=int(y_cpu.data_ptr()),
                act_dtype=act_code,
                out_dtype=act_code,
                n_tokens=n_tokens,
                top_k=eff_tk,
                mem_flags=MEM_FLAG_ALL_HOST,
                hip_stream=0,
                lib=layer._lsi4_moe_cached_lib,
            )
        else:
            moe_grouped_plan_exec(
                ctx=layer._lsi4_moe_cached_ctx,
                plan_ptr=plan_ptr,
                x_ptr=int(x_cpu.data_ptr()),
                expert_ids_ptr=int(ids_cpu.data_ptr()),
                expert_weights_ptr=ew_ptr_cpu,
                y_ptr=int(y_cpu.data_ptr()),
                act_dtype=act_code,
                out_dtype=act_code,
                n_tokens=n_tokens,
                top_k=eff_tk,
                mem_flags=MEM_FLAG_ALL_HOST,
                hip_stream=0,
                lib=layer._lsi4_moe_cached_lib,
            )

        y_out = y_cpu if x_2d.device.type == "cpu" else y_cpu.to(x_2d.device, non_blocking=True)
        return y_out if len(orig_shape) == 2 else y_out.view(*orig_shape[:-1], out_features)


__all__ = ["Lsi4VllmMoeMethod", "_destroy_vllm_moe_plan"]
