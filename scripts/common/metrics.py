# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Shared logit-equivalence, `Clipped Logit-Gap`, deterministic autoregressive greedy prompt
evaluation, and strict zero-divergence / zero-tie verification primitives.

Chronological execution order in this module:
  1. Canonical prompt suite (`DEFAULT_PROMPTS`) and 7-model zero-divergence / zero-tie set
     (`STANDARD_ZERO_DIV_OUTPUT_REFERRED_MODELS`).
  2. Pointwise logit distance primitive (`clipped_logit_gap`).
  3. Autoregressive greedy sequence generation (`eval_greedy_prompts`).
  4. Strict free-running sequence-level zero-divergence, zero-tie, and `Clipped Logit-Gap`
     verification (`compare_greedy_outputs`).
  5. Runtime cache & environment helpers (`maybe_empty_cuda_cache`,
     `configure_runtime_backend_env`).

Used by:
  - `scripts/verify_model_equivalence.py`
  - `scripts/verify_external_checkpoint.py`
Calls:
  - `torch` (`torch.clamp`, `model.generate`, `model.__call__`)
"""

from __future__ import annotations

import os
from typing import Any

import torch

# Canonical three-prompt deterministic greedy-generation suite shared across all equivalence tests.
DEFAULT_PROMPTS: list[str] = [
    "Explain how evaporation drives the water cycle in one sentence:",
    "Compute 17 + 25 = ",
    "In Python, a function to compute factorial is:\ndef factorial(n):\n",
]

# All 7 standard GPU benchmark model keys certified under Rule #1 for strictly zero free-running
# autoregressive greedy token divergences and zero tie-break notes against the unmodified input
# `.safetensors` checkpoint.
STANDARD_ZERO_DIV_OUTPUT_REFERRED_MODELS: frozenset[str] = frozenset(
    {
        "tinyllama_1_1b_fp32",
        "tinyllama_1_1b_bf16",
        "tinyllama_1_1b_fp8",
        "tinyllama_1_1b_w8a8_i8",
        "tinyllama_1_1b_gptq_int4",
        "tinyllama_1_1b_nvfp4",
        "pythia_410m_fp16",
    }
)


def clipped_logit_gap(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    cap: float = 5.0,
) -> dict[str, float]:
    """
    Compute the `Clipped Logit-Gap` between vocabulary logit vectors `logits_a` and `logits_b`:
    clamps `|logits_a - logits_b|` at `cap` (`5.0` by default so extreme negative masked-out
    vocabulary entries cannot dominate the mean) and returns `mean_clipped`, `max_abs`, and the
    count of vocabulary positions where `|logits_a - logits_b| > 0.50`.

    Used by:
      - `compare_greedy_outputs` in this module
      - `scripts/verify_model_equivalence.py`
    Calls:
      - `torch.clamp`, `torch.Tensor.mean`, `torch.Tensor.max`, `torch.Tensor.sum`
    """
    diff = (logits_a - logits_b).abs()
    clipped = torch.clamp(diff, max=cap)
    return {
        "mean_clipped": float(clipped.mean().item()),
        "max_abs": float(diff.max().item()),
        "gt_0_50_count": int((diff > 0.50).sum().item()),
    }


@torch.no_grad()
def eval_greedy_prompts(
    model: Any,
    tok: Any,
    prompts: list[str],
    max_new_tokens: int = 64,
    device: str = "cuda",
) -> tuple[list[list[int]], list[list[int]], list[str], list[torch.Tensor]]:
    """
    Run deterministic autoregressive greedy generation (`do_sample=False`,
    `repetition_penalty=1.0`) across every prompt in `prompts` for `max_new_tokens` steps,
    returning `(full_token_ids, generated_token_ids, decoded_texts, prompt_last_step_logits_f32_cpu)`.

    Used by:
      - `scripts/verify_model_equivalence.py` (`_eval_native_oracle`, `verify_one_case`)
      - `scripts/verify_external_checkpoint.py` (`run_verification`, `_eval_bitlock_on_backend`)
    Calls:
      - `tok(...)`, `model.generate(...)`, `tok.decode(...)`, `model(...)`
    """
    outputs: list[list[int]] = []
    gen_only: list[list[int]] = []
    decoded_texts: list[str] = []
    logits_list: list[torch.Tensor] = []
    for p in prompts:
        inp = tok(p, return_tensors="pt").to(device)
        prompt_len = int(inp["input_ids"].shape[1])
        gen = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.0,
            temperature=None,
            top_p=None,
            top_k=None,
        )
        full_ids = gen[0].tolist()
        new_ids = full_ids[prompt_len:]
        outputs.append(full_ids)
        gen_only.append(new_ids)
        decoded_texts.append(tok.decode(new_ids, skip_special_tokens=True))
        fw = model(**inp)
        logits_list.append(fw.logits[0, -1, :].detach().float().cpu())
    return outputs, gen_only, decoded_texts, logits_list


def compare_greedy_outputs(
    model_key: str,
    tag: str,
    native_tokens: list[list[int]],
    native_logits: list[torch.Tensor],
    cand_tokens: list[list[int]],
    cand_logits: list[torch.Tensor],
    logit_tol: float = 0.15,
    tie_break_notes: list[dict[str, Any]] | None = None,
) -> tuple[int, int, float, float, int, str]:
    """
    Compare autoregressive greedy token sequences and prompt-end logit vectors between the
    unmodified input `.safetensors` model and the BitLock candidate, failing immediately on any
    token divergence (`divergences > 0`), any tie-break note (`tie_break_notes`), or any
    `Clipped Logit-Gap` above `logit_tol` (`Rule #1`).

    Used by:
      - `scripts/verify_model_equivalence.py:verify_one_case`
      - `scripts/verify_external_checkpoint.py:_eval_bitlock_on_backend`
    Calls:
      - `clipped_logit_gap`
    """
    divergences = 0
    total_tokens = 0
    first_div_info = ""
    for p_idx, (nt, lt) in enumerate(zip(native_tokens, cand_tokens)):
        min_len = min(len(nt), len(lt))
        for idx in range(min_len):
            total_tokens += 1
            if nt[idx] != lt[idx]:
                divergences += 1
                if not first_div_info:
                    first_div_info = f"prompt[{p_idx}] pos={idx} native={nt[idx]} cand={lt[idx]}"
        if len(nt) != len(lt):
            extra = abs(len(nt) - len(lt))
            divergences += extra
            total_tokens += extra
            if not first_div_info:
                first_div_info = f"prompt[{p_idx}] len_mismatch native={len(nt)} cand={len(lt)}"
    gaps = [clipped_logit_gap(nl, ll) for nl, ll in zip(native_logits, cand_logits)]
    mean_clipped = sum(g["mean_clipped"] for g in gaps) / max(1, len(gaps))
    max_abs = max(g["max_abs"] for g in gaps)
    gt_050 = sum(g["gt_0_50_count"] for g in gaps)
    assert divergences == 0, (
        f"{model_key} ({tag}): Rule #1 violated — free-running greedy divergences = "
        f"{divergences}/{total_tokens} ({first_div_info})!"
    )
    assert not tie_break_notes, (
        f"{model_key} ({tag}): Rule #1 violated — non-empty tie_break_notes={tie_break_notes}!"
    )
    assert mean_clipped <= logit_tol, (
        f"{model_key} ({tag}): ClippedLogitGap failed "
        f"(mean={mean_clipped:.5f} > {logit_tol:.5f}, gt_0.50={gt_050}, max={max_abs:.5f})"
    )
    return divergences, total_tokens, mean_clipped, max_abs, gt_050, first_div_info


def maybe_empty_cuda_cache(use_cuda: bool) -> None:
    """
    Release cached PyTorch GPU allocator blocks when `use_cuda` is true without initializing GPU
    driver contexts during CPU-only verification runs.

    Used by:
      - `scripts/verify_model_equivalence.py`
      - `scripts/verify_external_checkpoint.py`
    Calls:
      - `torch.cuda.is_available`, `torch.cuda.empty_cache`
    """
    if use_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()


def configure_runtime_backend_env(
    backend: str,
    mem_max: str,
    enabled_dtypes: list[str] | None = None,
    disabled_dtypes: list[str] | None = None,
) -> tuple[bool, str, str]:
    """
    Synchronize `BITLOCK_*` and `LSI4_*` process environment variables for `backend` (`"cpu"` vs
    GPU `"gpu"`/`"hip"`/`"vulkan"`/`"auto"`), clear cached `liblsi4.so` runtime contexts, and return
    `(is_cpu, torch_device, lsi4_config_backend)`.

    Used by:
      - `scripts/verify_model_equivalence.py`
      - `scripts/verify_external_checkpoint.py`
    Calls:
      - `lsi4_hf.options.apply_runtime_env_defaults`, `lsi4_hf.abi._cleanup_contexts`
    """
    from lsi4_hf.abi import _cleanup_contexts
    from lsi4_hf.options import apply_runtime_env_defaults

    norm = str(backend or "auto").strip().lower()
    if norm == "cpu":
        apply_runtime_env_defaults(
            max_memory=mem_max,
            vram_max="0",
            backend="cpu",
            disabled_dtypes=disabled_dtypes,
            enabled_dtypes=enabled_dtypes,
            target_arch="cpu",
        )
        os.environ["LSI4_BACKEND"] = "cpu"
        _cleanup_contexts()
        return True, "cpu", "cpu"

    cfg_backend = norm if norm in ("hip", "vulkan", "auto") else "auto"
    if os.environ.get("BITLOCK_TARGET_ARCH") == "cpu":
        os.environ.pop("BITLOCK_TARGET_ARCH", None)
    if os.environ.get("LSI4_TARGET_ARCH") == "cpu":
        os.environ.pop("LSI4_TARGET_ARCH", None)
    os.environ.pop("BITLOCK_VRAM_MAX", None)
    apply_runtime_env_defaults(
        max_memory=mem_max,
        vram_max="",
        backend=cfg_backend if cfg_backend != "auto" else "",
        disabled_dtypes=disabled_dtypes,
        enabled_dtypes=enabled_dtypes,
    )
    if cfg_backend == "auto":
        os.environ.pop("BITLOCK_BACKEND", None)
        os.environ.pop("LSI4_BACKEND", None)
    else:
        os.environ["LSI4_BACKEND"] = cfg_backend
    _cleanup_contexts()
    return False, "cuda", cfg_backend


__all__ = [
    "DEFAULT_PROMPTS",
    "STANDARD_ZERO_DIV_OUTPUT_REFERRED_MODELS",
    "clipped_logit_gap",
    "compare_greedy_outputs",
    "configure_runtime_backend_env",
    "eval_greedy_prompts",
    "maybe_empty_cuda_cache",
]
