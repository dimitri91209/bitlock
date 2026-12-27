#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Canonical non-greedy (stochastic) BitLock benchmark, deterministic N=1 parity, and decoded-text
coherence suite across all 9 models (`7` source dtypes + `Qwen/Qwen3-8B` + `OLMoE-1B-7B`).

What this computes and why:
  Imports the canonical model catalog, environment isolation, and integer byte/ratio helpers once
  from `scripts/run_canonical_benchmark.py` (`Core Rule 2`, zero duplicate catalog or math helpers)
  and runs three isolated stages per model with zero `/dev/shm/bitlock_ephemeral_*` leftovers:
    1. Quantize unmodified `.safetensors` -> `/dev/shm/bitlock_ephemeral_stoch_<key>/q` and verify
       bit-exact lossless weight round-trip (`bitlock verify`, `outcome_lossless_match == True`,
       `quant_bytes < orig_bytes`).
    2. In a clean `LD_LIBRARY_PATH`-stripped Vulkan subprocess (`rocm_libraries_loaded == []`):
       - Assert `sampling_defaults()` matches 100% between unmodified and quantized checkpoints.
       - Use the checkpoint's own dynamic stochastic defaults whenever `defaults.temperature > 0`
         (e.g. `Qwen3-8B`: `T=0.6, top_p=0.95, top_k=20`), or apply the canonical non-greedy
         fallback (`T=0.7, top_p=0.95, top_k=40, repetition_penalty=1.05`) on checkpoints whose
         upstream `generation_config.json` defaults to greedy.
       - Verify `0` token flips on seeded `N = 1` stochastic decode (`seed = 42`) across
         `BitLock Eager == BitLock Graph == Unquantized Pure-Integer VK Native`, `0` token flips on
         deterministic self-speculative penalty-argmax (`T = 0`, `repetition_penalty = 1.05`,
         `use_self_spec = True` vs `False`) on Mode-A models, plus distinct multi-seed
         (`seed = 42` vs `seed = 43`) `ignore_eos = True` trajectories.
       - Decode real user-facing self-speculative stochastic output (`ignore_eos = False`) to UTF-8
         prose via `tokenizer.json` and check that output is coherent text (zero replacement/control
         garbage, no degenerate single-token loops).
       - Measure steady-state GPU stochastic decode throughput (`use_self_spec = True` and `N = 1`).
    3. In an isolated ROCm-venv PyTorch subprocess, measure native unquantized `HF + PyTorch ROCm`
       GPU-resident stochastic decode throughput (`repetition`/`frequency`/`presence` penalties +
       `temperature` + `top_k` + `min_p` + `top_p` + `torch.multinomial`, zero host syncs inside the
       timed loop) at matching sampling parameters.

Used by:
  - Direct CLI execution:
      env -u LD_LIBRARY_PATH PYTHONDONTWRITEBYTECODE=1 python3 scripts/run_canonical_stochastic_benchmark.py
Calls:
  - `scripts/run_canonical_benchmark.py` (shared model catalog & integer helpers)
  - `integrations/bitlock/engine_runner.py` (`BitLockEngineRunner`, `assert_zero_rocm_loaded`)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_canonical_benchmark as canon  # noqa: E402

DEFAULT_OUTPUT_JSON = canon.REPO_ROOT / "benchmarks" / "canonical_stochastic_benchmark_results.json"
EPHEMERAL_STOCH_PREFIX = "/dev/shm/bitlock_ephemeral_stoch_"
WORD_PATTERN = re.compile(r"[A-Za-z]{3,}")


def check_coherent_decoded_text(tokens: list[int], text: str, min_tokens: int) -> list[str]:
    """Pure-integer anti-garbage checks on decoded UTF-8 prose (`0` float accumulators)."""
    errors: list[str] = []
    tok_count = len(tokens)
    if tok_count < min_tokens:
        errors.append(f"too_few_tokens ({tok_count} < {min_tokens})")
        return errors

    distinct_tokens = len(set(int(t) for t in tokens))
    if distinct_tokens * 100 < 18 * tok_count:
        errors.append(f"low_token_diversity ({distinct_tokens}/{tok_count})")

    max_run = 1
    cur_run = 1
    for idx in range(1, tok_count):
        if int(tokens[idx]) == int(tokens[idx - 1]):
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 1
    if max_run > 8:
        errors.append(f"degenerate_single_token_repeat_run ({max_run})")

    stripped = text.strip()
    if not stripped:
        errors.append("empty_decoded_text")
        return errors
    if "\ufffd" in text:
        errors.append("contains_unicode_replacement_char_ufffd")

    bad_ctrl = 0
    printable_count = 0
    char_count = len(text)
    for ch in text:
        code = ord(ch)
        if ch in ("\n", "\r", "\t"):
            printable_count += 1
        elif code < 32 or code == 127:
            bad_ctrl += 1
        elif ch.isprintable():
            printable_count += 1
    if bad_ctrl > 0:
        errors.append(f"contains_control_char_garbage ({bad_ctrl})")
    if printable_count * 100 < 95 * char_count:
        errors.append(f"low_printable_char_ratio ({printable_count}/{char_count})")

    english_words = WORD_PATTERN.findall(text)
    if len(english_words) < max(4, min_tokens // 6):
        errors.append(f"insufficient_english_words ({len(english_words)})")
    return errors


def decode_tokens_utf8(model_dir: Path, token_ids: list[int]) -> str:
    tok_json = model_dir / "tokenizer.json"
    if not tok_json.is_file():
        return ""
    from tokenizers import Tokenizer  # type: ignore[import-not-found]

    tokenizer = Tokenizer.from_file(str(tok_json))
    return str(tokenizer.decode([int(t) for t in token_ids], skip_special_tokens=True))


def _json_encode_decimal(obj: Any) -> int | float:
    if isinstance(obj, Decimal):
        if obj == obj.to_integral_value():
            return int(obj)
        return float(str(obj))
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def resolve_effective_stochastic_params(
    defaults: dict[str, Any],
    *,
    fallback_temperature: Decimal,
    fallback_top_p: Decimal,
    fallback_top_k: int,
    fallback_repetition_penalty: Decimal,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """
    Use the checkpoint's own resolved defaults untouched whenever `defaults['temperature'] > 0`;
    otherwise apply the canonical non-greedy fallback overrides.
    Returns `(effective_params, runner_overrides, used_checkpoint_defaults)`.
    """
    ckpt_temp = Decimal(str(defaults.get("temperature", 0)))
    if ckpt_temp > 0:
        effective = {
            "temperature": ckpt_temp,
            "top_p": Decimal(str(defaults.get("top_p", 1))),
            "top_k": int(defaults.get("top_k", 0)),
            "min_p": Decimal(str(defaults.get("min_p", 0))),
            "repetition_penalty": Decimal(str(defaults.get("repetition_penalty", 1))),
            "frequency_penalty": Decimal(str(defaults.get("frequency_penalty", 0))),
            "presence_penalty": Decimal(str(defaults.get("presence_penalty", 0))),
        }
        return effective, {}, True

    overrides = {
        "temperature": fallback_temperature,
        "top_p": fallback_top_p,
        "top_k": int(fallback_top_k),
        "repetition_penalty": fallback_repetition_penalty,
    }
    effective = {
        "temperature": fallback_temperature,
        "top_p": fallback_top_p,
        "top_k": int(fallback_top_k),
        "min_p": Decimal(str(defaults.get("min_p", 0))),
        "repetition_penalty": fallback_repetition_penalty,
        "frequency_penalty": Decimal(str(defaults.get("frequency_penalty", 0))),
        "presence_penalty": Decimal(str(defaults.get("presence_penalty", 0))),
    }
    return effective, overrides, False


def _internal_vk_stoch_main(args: argparse.Namespace) -> None:
    """Runs inside a clean LD_LIBRARY_PATH-stripped subprocess (`0` ROCm/PyTorch imports)."""
    integrations_dir = str(canon.REPO_ROOT / "integrations")
    if integrations_dir not in sys.path:
        sys.path.insert(0, integrations_dir)

    from bitlock.engine_runner import (  # type: ignore[import-not-found]
        BitLockEngineRunner,
        assert_zero_rocm_loaded,
        encode_prompt_ids,
        scan_loaded_rocm_libraries,
    )

    src_dir = Path(args.src)
    dst_dir = Path(args.dst)
    prompt_text = canon.TINYLLAMA_CHAT_PROMPT if args.use_chat_template else canon.SHARED_BENCHMARK_QUESTION
    prompt_ids = encode_prompt_ids(dst_dir, prompt_text)
    verify_tokens = int(args.verify_tokens)
    bench_tokens = int(args.bench_tokens)
    bench_iters = max(1, int(args.bench_iters))
    max_seq_len = int(args.max_seq_len)
    seed_primary = int(args.seed)
    seed_alt = seed_primary + 1

    with BitLockEngineRunner(dst_dir, backend="vulkan", max_seq_len=max_seq_len) as q_runner:
        q_info = q_runner.info()
        q_defaults = q_runner.sampling_defaults()
        effective, overrides, used_ckpt_defaults = resolve_effective_stochastic_params(
            q_defaults,
            fallback_temperature=Decimal(str(args.fallback_temperature)),
            fallback_top_p=Decimal(str(args.fallback_top_p)),
            fallback_top_k=int(args.fallback_top_k),
            fallback_repetition_penalty=Decimal(str(args.fallback_repetition_penalty)),
        )

        # 1. Seeded N=1 Eager vs Graph determinism on quantized model.
        q_n1_graph = q_runner.generate(
            prompt_ids,
            max_new_tokens=verify_tokens,
            seed=seed_primary,
            use_graph=True,
            use_self_spec=False,
            ignore_eos=True,
            **overrides,
        )
        q_n1_eager = q_runner.generate(
            prompt_ids,
            max_new_tokens=verify_tokens,
            seed=seed_primary,
            use_graph=False,
            use_self_spec=False,
            ignore_eos=True,
            **overrides,
        )
        # 1b. Deterministic self-speculative penalty-argmax parity on Mode-A models
        # (exercises `sample_logits_*` + Bloom-filter tentative penalty + `spec_verify_reject_and_kv_rollback`).
        spec_pen_tokens = min(32, verify_tokens)
        if int(args.format_id) not in (7, 9):
            q_spec_pen_spec = q_runner.generate(
                prompt_ids,
                max_new_tokens=spec_pen_tokens,
                temperature=Decimal("0"),
                repetition_penalty=Decimal("1.05"),
                seed=seed_primary,
                use_graph=True,
                use_self_spec=True,
                ignore_eos=True,
            )
            q_spec_pen_n1 = q_runner.generate(
                prompt_ids,
                max_new_tokens=spec_pen_tokens,
                temperature=Decimal("0"),
                repetition_penalty=Decimal("1.05"),
                seed=seed_primary,
                use_graph=True,
                use_self_spec=False,
                ignore_eos=True,
            )
            flips_spec_pen, cmp_spec_pen = canon.count_mismatches_exact(
                q_spec_pen_n1["generated_tokens"], q_spec_pen_spec["generated_tokens"]
            )
        else:
            flips_spec_pen, cmp_spec_pen = 0, 0

        # 2. Distinct seed check (`seed` vs `seed + 1`) on matched `ignore_eos=True` runs.
        q_n1_alt = q_runner.generate(
            prompt_ids,
            max_new_tokens=min(32, verify_tokens),
            seed=seed_alt,
            use_graph=True,
            use_self_spec=False,
            ignore_eos=True,
            **overrides,
        )
        # 3. User-facing prose generation (`use_self_spec=True`, `ignore_eos=False`).
        q_prose = q_runner.generate(
            prompt_ids,
            max_new_tokens=bench_tokens,
            seed=seed_primary,
            use_graph=True,
            use_self_spec=True,
            ignore_eos=False,
            **overrides,
        )
        # 4. Warmup + timed steady-state stochastic decode (`Self-Spec` and `N = 1`, `ignore_eos=True`).
        q_runner.generate(
            prompt_ids,
            max_new_tokens=min(16, bench_tokens),
            seed=seed_primary,
            use_graph=True,
            use_self_spec=True,
            ignore_eos=True,
            **overrides,
        )
        q_runner.reset_telemetry()
        spec_rates: list[float] = []
        prefill_ms_samples: list[float] = []
        for it in range(bench_iters):
            r_spec = q_runner.generate(
                prompt_ids,
                max_new_tokens=bench_tokens,
                seed=seed_primary + it,
                use_graph=True,
                use_self_spec=True,
                ignore_eos=True,
                **overrides,
            )
            spec_rates.append(float(r_spec["decode_tok_s"]))
            prefill_ms_samples.append(float(r_spec["prefill_ms"]))
        q_telemetry = q_runner.get_telemetry()

        n1_rates: list[float] = []
        for it in range(bench_iters):
            r_n1 = q_runner.generate(
                prompt_ids,
                max_new_tokens=bench_tokens,
                seed=seed_primary + it,
                use_graph=True,
                use_self_spec=False,
                ignore_eos=True,
                **overrides,
            )
            n1_rates.append(float(r_n1["decode_tok_s"]))

    # Close quantized runner before opening unquantized VK Native runner to minimize peak VRAM on 8B/7B.
    with BitLockEngineRunner(src_dir, backend="vulkan", max_seq_len=max_seq_len) as nat_runner:
        nat_defaults = nat_runner.sampling_defaults()
        nat_n1_graph = nat_runner.generate(
            prompt_ids,
            max_new_tokens=verify_tokens,
            seed=seed_primary,
            use_graph=True,
            use_self_spec=False,
            ignore_eos=True,
            **overrides,
        )
        nat_runner.generate(
            prompt_ids,
            max_new_tokens=min(16, bench_tokens),
            seed=seed_primary,
            use_graph=True,
            use_self_spec=False,
            ignore_eos=True,
            **overrides,
        )
        vk_nat_rates: list[float] = []
        for it in range(bench_iters):
            r_nat = nat_runner.generate(
                prompt_ids,
                max_new_tokens=bench_tokens,
                seed=seed_primary + it,
                use_graph=True,
                use_self_spec=False,
                ignore_eos=True,
                **overrides,
            )
            vk_nat_rates.append(float(r_nat["decode_tok_s"]))

    assert_zero_rocm_loaded(strict_no_torch=True)
    rocm_libs = scan_loaded_rocm_libraries()

    defaults_match = all(
        q_defaults.get(k) == nat_defaults.get(k)
        for k in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "frequency_penalty",
            "presence_penalty",
            "do_sample",
            "eos_token_ids",
        )
    )
    flips_eager_vs_graph, cmp_eg = canon.count_mismatches_exact(
        q_n1_eager["generated_tokens"], q_n1_graph["generated_tokens"]
    )
    flips_vs_vk_native, cmp_nat = canon.count_mismatches_exact(
        nat_n1_graph["generated_tokens"], q_n1_graph["generated_tokens"]
    )
    alt_diffs, alt_cmp = canon.count_mismatches_exact(
        q_n1_graph["generated_tokens"][: min(32, verify_tokens)],
        q_n1_alt["generated_tokens"],
    )

    prose_tokens = [int(t) for t in q_prose["generated_tokens"]]
    decoded_text = decode_tokens_utf8(dst_dir, prose_tokens)
    min_prose_tokens = min(16, bench_tokens)
    coherence_errors = check_coherent_decoded_text(prose_tokens, decoded_text, min_prose_tokens)

    med_prefill_ms = canon.median_float(prefill_ms_samples)
    prefill_tok_s = (
        canon.round_rate(float(len(prompt_ids)) * 1000.0 / med_prefill_ms)
        if (med_prefill_ms is not None and med_prefill_ms > 0.0)
        else None
    )

    out = {
        "prompt_len": len(prompt_ids),
        "weight_vram_bytes": int(q_info["weight_vram_bytes"]),
        "checkpoint_sampling_defaults": {
            "temperature": q_defaults["temperature"],
            "top_p": q_defaults["top_p"],
            "top_k": q_defaults["top_k"],
            "repetition_penalty": q_defaults["repetition_penalty"],
            "do_sample": q_defaults["do_sample"],
            "eos_token_ids": q_defaults["eos_token_ids"],
            "sources": q_defaults["sources"],
        },
        "defaults_preserved_after_quantize": defaults_match,
        "used_checkpoint_defaults": used_ckpt_defaults,
        "effective_sampling": {**effective, "seed": seed_primary},
        "flips_n1_eager_vs_graph": flips_eager_vs_graph,
        "compared_n1_eager_vs_graph": cmp_eg,
        "flips_n1_vs_vk_native": flips_vs_vk_native,
        "compared_n1_vs_vk_native": cmp_nat,
        "flips_spec_penalty_argmax_vs_n1": flips_spec_pen,
        "compared_spec_penalty_argmax_vs_n1": cmp_spec_pen,
        "multi_seed_diff_tokens": alt_diffs,
        "multi_seed_compared": alt_cmp,
        "prose_token_count": len(prose_tokens),
        "prose_finish_reason": q_prose["finish_reason"],
        "decoded_text": decoded_text,
        "coherence_errors": coherence_errors,
        "ttft_ms": canon.round_rate(med_prefill_ms),
        "prefill_tok_s": prefill_tok_s,
        "bitlock_spec_tok_s": canon.round_rate(canon.median_float(spec_rates)),
        "bitlock_n1_tok_s": canon.round_rate(canon.median_float(n1_rates)),
        "vk_native_n1_tok_s": canon.round_rate(canon.median_float(vk_nat_rates)),
        "rocm_libraries_loaded": rocm_libs,
        "telemetry": q_telemetry,
    }
    print(json.dumps(out, default=_json_encode_decimal), flush=True)


def _internal_hf_stoch_bench_main(args: argparse.Namespace) -> None:
    """Runs inside an isolated ROCm-venv Python subprocess (GPU-resident stochastic sampling)."""
    if args.source_dtype == "fp32":
        if (
            os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT") != "0"
            or os.environ.get("ROCBLAS_USE_HIPBLASLT") != "0"
        ):
            raise RuntimeError(
                "FP32 HF ROCm bench requires TORCH_BLAS_PREFER_HIPBLASLT=0 ROCBLAS_USE_HIPBLASLT=0 before import torch"
            )

    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    from transformers.cache_utils import StaticCache  # type: ignore[import-not-found]

    from common.benchmark_timer import (  # type: ignore[import-not-found]
        STEADY_STATE_WARMUP_MIN_SEC,
        _run_symmetrical_warmup,
    )

    src_dir = Path(args.src)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False in HF ROCm subprocess")

    tok = AutoTokenizer.from_pretrained(str(src_dir), local_files_only=True)
    prompt_text = canon.TINYLLAMA_CHAT_PROMPT if args.use_chat_template else canon.SHARED_BENCHMARK_QUESTION
    prompt_ids = [int(x) for x in tok(prompt_text)["input_ids"]]
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    if args.hf_mode == "prequant_rocm":
        from common.rocm_native_bench import build_native_rocm_bench_model  # type: ignore[import-not-found]

        model, timing_mode = build_native_rocm_bench_model(src_dir, args.model_key, device="cuda")
        if model is None:
            print(
                json.dumps(
                    {
                        "hf_eager_tok_s": None,
                        "hf_graph_tok_s": None,
                        "hf_graph_error": None,
                        "hf_timing_mode": timing_mode,
                        "hf_sample_text": None,
                    }
                ),
                flush=True,
            )
            return
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(src_dir), dtype="auto", device_map="cuda", local_files_only=True
        )
        model.eval()
        timing_mode = (
            "pytorch_rocm_rocblas_fp32_stochastic"
            if args.source_dtype == "fp32"
            else "pytorch_rocm_hipblaslt_stochastic"
        )

    temperature = float(args.temperature)
    top_p = float(args.top_p)
    top_k = int(args.top_k)
    min_p = float(args.min_p)
    repetition_penalty = float(args.repetition_penalty)
    frequency_penalty = float(args.frequency_penalty)
    presence_penalty = float(args.presence_penalty)
    has_rep_penalty = repetition_penalty != 1.0
    inv_repetition_penalty = (1.0 / repetition_penalty) if has_rep_penalty else 1.0
    has_freq_penalty = frequency_penalty != 0.0
    has_pres_penalty = presence_penalty != 0.0
    has_penalties = has_rep_penalty or has_freq_penalty or has_pres_penalty
    bench_tokens = max(1, int(args.bench_tokens))
    bench_iters = max(1, int(args.bench_iters))
    seed = int(args.seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    with torch.no_grad():
        probe_out = model(input_ids=inp[:, :1], use_cache=False, logits_to_keep=1)
        vocab_size = int(probe_out.logits.shape[-1])
        del probe_out

    token_counts = torch.zeros((1, vocab_size), dtype=torch.int32, device=device)
    one_i32 = torch.ones((1, 1), dtype=torch.int32, device=device)
    prompt_ones_i32 = torch.ones_like(inp, dtype=torch.int32)
    rep_t = torch.tensor(repetition_penalty, dtype=torch.float32, device=device)
    inv_rep_t = torch.tensor(inv_repetition_penalty, dtype=torch.float32, device=device)
    freq_t = torch.tensor(frequency_penalty, dtype=torch.float32, device=device)
    pres_t = torch.tensor(presence_penalty, dtype=torch.float32, device=device)
    zero_f32 = torch.tensor(0.0, dtype=torch.float32, device=device)

    def seed_token_counts() -> None:
        if has_penalties:
            token_counts.zero_()
            token_counts.scatter_add_(1, inp, prompt_ones_i32)

    def filter_sorted_and_draw(sorted_vals: Any, sorted_idx: Any) -> Any:
        probs = torch.softmax(sorted_vals, dim=-1)
        if min_p > 0.0:
            keep_min = probs >= (min_p * probs[:, :1])
            keep_min[:, 0] = True
            probs = torch.where(keep_min, probs, zero_f32)
            if top_p < 1.0:
                probs = probs / probs.sum(dim=-1, keepdim=True)
        if top_p < 1.0:
            cum = torch.cumsum(probs, dim=-1)
            keep = (cum - probs) < top_p
            keep[:, 0] = True
            probs = torch.where(keep, probs, zero_f32)
        picked_rel = torch.multinomial(probs, num_samples=1, generator=gen)
        return sorted_idx.gather(-1, picked_rel)

    def sample_gpu(logits_2d: Any) -> Any:
        adjusted = logits_2d.float()
        if has_penalties:
            seen = token_counts > 0
            if has_rep_penalty:
                rep_scale = torch.where(adjusted <= 0.0, rep_t, inv_rep_t)
                adjusted = torch.where(seen, adjusted * rep_scale, adjusted)
            if has_freq_penalty:
                adjusted = adjusted - freq_t * token_counts.float()
            if has_pres_penalty:
                adjusted = torch.where(seen, adjusted - pres_t, adjusted)

        if temperature <= 0.0 or top_k == 1:
            picked = torch.argmax(adjusted, dim=-1, keepdim=True)
        else:
            scaled = adjusted * (1.0 / temperature)
            if 0 < top_k < scaled.shape[-1]:
                vals, idx = torch.topk(scaled, top_k, dim=-1)
                picked = filter_sorted_and_draw(vals, idx)
            elif top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                picked = filter_sorted_and_draw(sorted_logits, sorted_idx)
            else:
                probs = torch.softmax(scaled, dim=-1)
                if min_p > 0.0:
                    max_prob = probs.max(dim=-1, keepdim=True).values
                    probs = torch.where(probs >= (min_p * max_prob), probs, zero_f32)
                picked = torch.multinomial(probs, num_samples=1, generator=gen)

        if has_penalties:
            token_counts.scatter_add_(1, picked, one_i32)
        return picked

    def sync_gpu() -> None:
        torch.cuda.synchronize(device)

    def warmup_step() -> None:
        seed_token_counts()
        pre = model(input_ids=inp, use_cache=True, logits_to_keep=1)
        past = pre.past_key_values
        cur = sample_gpu(pre.logits[:, -1, :])
        for _ in range(min(16, bench_tokens)):
            st = model(input_ids=cur, past_key_values=past, use_cache=True, logits_to_keep=1)
            past = st.past_key_values
            cur = sample_gpu(st.logits[:, -1, :])

    eager_samples: list[float] = []
    hf_token_tensors: list[Any] = []
    with torch.no_grad():
        _run_symmetrical_warmup(
            step_fn=warmup_step,
            sync_fn=sync_gpu,
            is_cuda=True,
            device=device,
            stream=None,
            min_steps=1,
            min_warmup_sec=STEADY_STATE_WARMUP_MIN_SEC,
        )
        for it in range(bench_iters):
            gen.manual_seed(seed + it)
            seed_token_counts()
            pre = model(input_ids=inp, use_cache=True, logits_to_keep=1)
            past = pre.past_key_values
            cur = sample_gpu(pre.logits[:, -1, :])
            if it == 0:
                hf_token_tensors.append(cur)
            sync_gpu()
            t0 = time.perf_counter()
            for _ in range(bench_tokens):
                st = model(input_ids=cur, past_key_values=past, use_cache=True, logits_to_keep=1)
                past = st.past_key_values
                cur = sample_gpu(st.logits[:, -1, :])
                if it == 0:
                    hf_token_tensors.append(cur)
            sync_gpu()
            eager_samples.append(float(bench_tokens) / max(1e-9, time.perf_counter() - t0))

    hf_ids = [int(x) for x in torch.cat(hf_token_tensors, dim=-1)[0].tolist()] if hf_token_tensors else []
    hf_sample_text = tok.decode(hf_ids[:64], skip_special_tokens=True) if hf_ids else ""

    graph_samples: list[float] = []
    graph_error: str | None = None
    try:
        prompt_len = int(inp.shape[1])
        static_kv = StaticCache(config=model.config, max_cache_len=prompt_len + bench_tokens + 8)
        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.no_grad(), torch.cuda.stream(cap_stream):
            tok_buf = torch.zeros((1, 1), dtype=torch.long, device=device)
            warm_out = None
            for _ in range(2):
                warm_out = model(
                    input_ids=tok_buf, past_key_values=static_kv, use_cache=True, logits_to_keep=1
                )
            static_kv.reset()
            logits_buf = torch.empty_like(warm_out.logits[:, -1, :])
            seed_token_counts()
            logits_buf.copy_(warm_out.logits[:, -1, :])
            tok_buf.copy_(sample_gpu(logits_buf))
        cap_stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph, stream=cap_stream):
            step_out = model(
                input_ids=tok_buf, past_key_values=static_kv, use_cache=True, logits_to_keep=1
            )
            logits_buf.copy_(step_out.logits[:, -1, :])
            tok_buf.copy_(sample_gpu(logits_buf))
        cap_stream.synchronize()

        with torch.no_grad():
            for it in range(bench_iters):
                gen.manual_seed(seed + it)
                static_kv.reset()
                seed_token_counts()
                pre = model(input_ids=inp, past_key_values=static_kv, use_cache=True, logits_to_keep=1)
                tok_buf.copy_(sample_gpu(pre.logits[:, -1, :]))
                sync_gpu()
                t0 = time.perf_counter()
                for _ in range(bench_tokens):
                    graph.replay()
                sync_gpu()
                graph_samples.append(float(bench_tokens) / max(1e-9, time.perf_counter() - t0))
    except Exception as exc:  # noqa: BLE001
        graph_error = f"{type(exc).__name__}: {str(exc)[:240]}"

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print(
        json.dumps(
            {
                "hf_eager_tok_s": canon.round_rate(canon.median_float(eager_samples)),
                "hf_graph_tok_s": canon.round_rate(canon.median_float(graph_samples)),
                "hf_graph_error": graph_error,
                "hf_timing_mode": timing_mode,
                "hf_sample_text": hf_sample_text,
            }
        ),
        flush=True,
    )


def run_vk_stoch_subprocess(
    src_dir: Path,
    dst_dir: Path,
    spec: canon.ModelSpec,
    vk_env: dict[str, str],
    *,
    python_exe: Path,
    verify_tokens: int,
    bench_tokens: int,
    bench_iters: int,
    max_seq_len: int,
    seed: int,
    fallback_temperature: Decimal,
    fallback_top_p: Decimal,
    fallback_top_k: int,
    fallback_repetition_penalty: Decimal,
) -> dict[str, Any]:
    cmd = [
        str(python_exe),
        str(Path(__file__).resolve()),
        "--_internal-vk-stoch",
        "--src",
        str(src_dir),
        "--dst",
        str(dst_dir),
        "--verify-tokens",
        str(verify_tokens),
        "--bench-tokens",
        str(bench_tokens),
        "--bench-iters",
        str(bench_iters),
        "--max-seq-len",
        str(max_seq_len),
        "--seed",
        str(seed),
        "--fallback-temperature",
        str(fallback_temperature),
        "--fallback-top-p",
        str(fallback_top_p),
        "--fallback-top-k",
        str(fallback_top_k),
        "--fallback-repetition-penalty",
        str(fallback_repetition_penalty),
        "--format-id",
        str(spec.format_id),
        *(["--use-chat-template"] if spec.use_chat_template else []),
    ]
    scoped = canon.wrap_systemd_scope(cmd, spec.mem_max)
    proc = subprocess.run(
        scoped, cwd=str(canon.REPO_ROOT), env=vk_env, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"vk-stoch failed for {spec.key} (rc={proc.returncode}):\n"
            f"{proc.stderr[-2000:]}\n{proc.stdout[-2000:]}"
        )
    return canon.parse_last_json_object(proc.stdout, f"vk-stoch ({spec.key})")


def run_hf_stoch_subprocess(
    src_dir: Path,
    spec: canon.ModelSpec,
    *,
    rocm_python: Path,
    rocm_path: Path,
    bench_tokens: int,
    bench_iters: int,
    effective_sampling: dict[str, Any],
) -> dict[str, Any]:
    if spec.hf_mode == "unsupported":
        return {
            "hf_eager_tok_s": None,
            "hf_graph_tok_s": None,
            "hf_graph_error": None,
            "hf_timing_mode": f"skipped_no_native_rocm_kernel_on_gfx1201_{spec.source_dtype}",
            "hf_sample_text": None,
        }
    hf_env = canon.build_hf_rocm_env(rocm_path, spec.source_dtype)
    cmd = [
        str(rocm_python),
        str(Path(__file__).resolve()),
        "--_internal-hf-stoch-bench",
        "--src",
        str(src_dir),
        "--model-key",
        spec.key,
        "--hf-mode",
        spec.hf_mode,
        "--source-dtype",
        spec.source_dtype,
        "--bench-tokens",
        str(bench_tokens),
        "--bench-iters",
        str(bench_iters),
        "--temperature",
        str(effective_sampling["temperature"]),
        "--top-p",
        str(effective_sampling["top_p"]),
        "--top-k",
        str(effective_sampling["top_k"]),
        "--min-p",
        str(effective_sampling["min_p"]),
        "--repetition-penalty",
        str(effective_sampling["repetition_penalty"]),
        "--frequency-penalty",
        str(effective_sampling["frequency_penalty"]),
        "--presence-penalty",
        str(effective_sampling["presence_penalty"]),
        "--seed",
        str(effective_sampling["seed"]),
        *(["--use-chat-template"] if spec.use_chat_template else []),
    ]
    scoped = canon.wrap_systemd_scope(cmd, spec.mem_max)
    proc = subprocess.run(
        scoped, cwd=str(canon.REPO_ROOT), env=hf_env, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"HF ROCm stochastic bench failed for {spec.key} (rc={proc.returncode}):\n"
            f"{proc.stderr[-2000:]}\n{proc.stdout[-2000:]}"
        )
    return canon.parse_last_json_object(proc.stdout, f"hf-rocm-stoch ({spec.key})")


def benchmark_one_stochastic_model(
    spec: canon.ModelSpec,
    *,
    rocm_python: Path,
    rocm_path: Path,
    bench_tokens: int,
    bench_iters: int,
    verify_tokens: int,
    max_seq_len: int,
    seed: int,
    fallback_temperature: Decimal,
    fallback_top_p: Decimal,
    fallback_top_k: int,
    fallback_repetition_penalty: Decimal,
    skip_hf: bool,
) -> dict[str, Any]:
    src_dir = canon.resolve_model_source_dir(spec)
    mem_avail_gib = canon.read_mem_available_kib() // (1024 * 1024)
    if spec.mem_max == "48G" and mem_avail_gib < 52:
        raise RuntimeError(
            f"Insufficient MemAvailable ({mem_avail_gib} GiB < 52 GiB) for 48G LARGE-QUANT-RAM model {spec.key}"
        )

    ephemeral_dir = Path(f"{EPHEMERAL_STOCH_PREFIX}{spec.key}")
    quant_dir = ephemeral_dir / "q"
    vk_env = canon.strip_env_for_bitlock()
    ts = canon.utc_now_iso()

    print(
        f"\n=== [STOCHASTIC {spec.key}] dtype={spec.source_dtype} fmt={spec.format_id} ({spec.codec_name}) ===",
        flush=True,
    )
    print(
        f"    source={src_dir.name} mem_max={spec.mem_max} avail_gib={mem_avail_gib} gpu_busy={canon.read_gpu_busy_percent()}%",
        flush=True,
    )

    try:
        ephemeral_dir.mkdir(parents=True, exist_ok=True)
        q_sec = canon.run_bitlock_quantize(src_dir, quant_dir, spec, vk_env)
        verify_res = canon.run_bitlock_verify(src_dir, quant_dir, spec, vk_env)
        mismatches = verify_res.get("mismatches")
        lossless_ok = bool(verify_res.get("outcome_lossless_match")) and not mismatches
        if not lossless_ok:
            raise AssertionError(f"{spec.key}: bitlock verify failed ({verify_res})")

        orig_bytes = canon.exact_safetensors_bytes(src_dir)
        quant_bytes = canon.exact_safetensors_bytes(quant_dir)
        shrink_pct = canon.exact_shrink_pct(orig_bytes, quant_bytes)
        if quant_bytes >= orig_bytes:
            raise AssertionError(f"{spec.key}: strict shrink violated ({quant_bytes} >= {orig_bytes})")
        print(f"    quant+verify PASS ({q_sec:.1f}s): {orig_bytes:,} -> {quant_bytes:,} B (-{shrink_pct:.2f}%)", flush=True)

        vk_res = run_vk_stoch_subprocess(
            src_dir,
            quant_dir,
            spec,
            vk_env,
            python_exe=rocm_python,
            verify_tokens=verify_tokens,
            bench_tokens=bench_tokens,
            bench_iters=bench_iters,
            max_seq_len=max_seq_len,
            seed=seed,
            fallback_temperature=fallback_temperature,
            fallback_top_p=fallback_top_p,
            fallback_top_k=fallback_top_k,
            fallback_repetition_penalty=fallback_repetition_penalty,
        )
        tel_errs = canon.check_telemetry_clean(vk_res.get("telemetry") or {}, f"{spec.key}/vk-stoch")
        if vk_res.get("rocm_libraries_loaded"):
            raise AssertionError(f"{spec.key}: ROCm libs leaked: {vk_res['rocm_libraries_loaded']}")
        if tel_errs:
            raise AssertionError("; ".join(tel_errs))
        if not vk_res["defaults_preserved_after_quantize"]:
            raise AssertionError(f"{spec.key}: sampling_defaults differed after quantization")
        expected_spec_pen_cmp = 0 if spec.format_id in (7, 9) else min(32, verify_tokens)
        if (
            int(vk_res["flips_n1_eager_vs_graph"]) != 0
            or int(vk_res["compared_n1_eager_vs_graph"]) != verify_tokens
            or int(vk_res["flips_n1_vs_vk_native"]) != 0
            or int(vk_res["compared_n1_vs_vk_native"]) != verify_tokens
        ):
            raise AssertionError(
                f"{spec.key}: seeded N=1 stochastic flip or truncated window "
                f"(eager_vs_graph={vk_res['flips_n1_eager_vs_graph']}/{vk_res['compared_n1_eager_vs_graph']}, "
                f"vs_vk_native={vk_res['flips_n1_vs_vk_native']}/{vk_res['compared_n1_vs_vk_native']}, "
                f"expected={verify_tokens})"
            )
        if (
            int(vk_res["flips_spec_penalty_argmax_vs_n1"]) != 0
            or int(vk_res["compared_spec_penalty_argmax_vs_n1"]) != expected_spec_pen_cmp
        ):
            raise AssertionError(
                f"{spec.key}: deterministic self-spec penalty-argmax flip or truncated window "
                f"({vk_res['flips_spec_penalty_argmax_vs_n1']}/{vk_res['compared_spec_penalty_argmax_vs_n1']}, "
                f"expected={expected_spec_pen_cmp})"
            )
        if int(vk_res["multi_seed_diff_tokens"]) == 0:
            raise AssertionError(f"{spec.key}: seed={seed} and seed={seed + 1} produced identical tokens")
        if vk_res["coherence_errors"]:
            raise AssertionError(
                f"{spec.key}: decoded prose failed anti-garbage check: {vk_res['coherence_errors']}\n"
                f"TEXT: {vk_res['decoded_text']!r}"
            )

        eff = vk_res["effective_sampling"]
        src_mode = "ckpt-default" if vk_res["used_checkpoint_defaults"] else "fallback-non-greedy"
        preview = " ".join(str(vk_res["decoded_text"]).split())[:180]
        print(
            f"    vk-stoch ({src_mode} T={eff['temperature']} top_p={eff['top_p']} top_k={eff['top_k']} rep={eff['repetition_penalty']}): "
            f"n1_flips_eg=0 n1_flips_vk=0 spec_pen_flips={vk_res['flips_spec_penalty_argmax_vs_n1']}/{vk_res['compared_spec_penalty_argmax_vs_n1']} "
            f"seed_diff={vk_res['multi_seed_diff_tokens']}/{vk_res['multi_seed_compared']} "
            f"spec={vk_res['bitlock_spec_tok_s']} tok/s n1={vk_res['bitlock_n1_tok_s']} tok/s",
            flush=True,
        )
        print(f"    sample ({vk_res['prose_token_count']}t): {preview!r}", flush=True)

        if skip_hf:
            hf_res = {
                "hf_eager_tok_s": None,
                "hf_graph_tok_s": None,
                "hf_graph_error": None,
                "hf_timing_mode": "skipped_by_flag",
                "hf_sample_text": None,
            }
        else:
            hf_res = run_hf_stoch_subprocess(
                src_dir,
                spec,
                rocm_python=rocm_python,
                rocm_path=rocm_path,
                bench_tokens=bench_tokens,
                bench_iters=bench_iters,
                effective_sampling=eff,
            )
            print(
                f"    hf-rocm-stoch: mode={hf_res['hf_timing_mode']} "
                f"eager={hf_res['hf_eager_tok_s']} graph={hf_res['hf_graph_tok_s']}",
                flush=True,
            )

        bl_spec = vk_res["bitlock_spec_tok_s"]
        bl_n1 = vk_res["bitlock_n1_tok_s"]
        hf_eager = hf_res.get("hf_eager_tok_s")
        hf_graph = hf_res.get("hf_graph_tok_s")
        beats_hf_eager = (float(bl_spec) > float(hf_eager)) if (bl_spec and hf_eager) else None
        beats_hf_graph = (float(bl_spec) > float(hf_graph)) if (bl_spec and hf_graph) else None
        spec_beats_n1 = (float(bl_spec) > float(bl_n1)) if (bl_spec and bl_n1) else False
        verified = (
            lossless_ok
            and quant_bytes < orig_bytes
            and bool(vk_res["defaults_preserved_after_quantize"])
            and int(vk_res["flips_n1_eager_vs_graph"]) == 0
            and int(vk_res["compared_n1_eager_vs_graph"]) == verify_tokens
            and int(vk_res["flips_n1_vs_vk_native"]) == 0
            and int(vk_res["compared_n1_vs_vk_native"]) == verify_tokens
            and int(vk_res["flips_spec_penalty_argmax_vs_n1"]) == 0
            and int(vk_res["compared_spec_penalty_argmax_vs_n1"]) == expected_spec_pen_cmp
            and int(vk_res["multi_seed_diff_tokens"]) > 0
            and not vk_res["coherence_errors"]
            and (spec.format_id in (7, 9) or spec_beats_n1)
            and (beats_hf_eager is not False)
        )

        return {
            "source_dtype": spec.source_dtype,
            "format_id": spec.format_id,
            "codec_name": spec.codec_name,
            "model": spec.key,
            "orig_bytes": orig_bytes,
            "quant_bytes": quant_bytes,
            "weight_vram_bytes": vk_res["weight_vram_bytes"],
            "shrink_pct": shrink_pct,
            "used_checkpoint_defaults": vk_res["used_checkpoint_defaults"],
            "checkpoint_sampling_defaults": vk_res["checkpoint_sampling_defaults"],
            "effective_sampling": eff,
            "tok_per_sec": {
                "bitlock_spec": bl_spec,
                "bitlock_n1": bl_n1,
                "vk_native_n1": vk_res["vk_native_n1_tok_s"],
                "hf_eager": hf_eager,
                "hf_graph": hf_graph,
            },
            "ttft_ms": vk_res["ttft_ms"],
            "prefill_tok_s": vk_res["prefill_tok_s"],
            "flips_n1_eager_vs_graph": vk_res["flips_n1_eager_vs_graph"],
            "flips_n1_vs_vk_native": vk_res["flips_n1_vs_vk_native"],
            "flips_spec_penalty_argmax_vs_n1": vk_res["flips_spec_penalty_argmax_vs_n1"],
            "compared_spec_penalty_argmax_vs_n1": vk_res["compared_spec_penalty_argmax_vs_n1"],
            "multi_seed_diff_tokens": vk_res["multi_seed_diff_tokens"],
            "prose_token_count": vk_res["prose_token_count"],
            "prose_finish_reason": vk_res["prose_finish_reason"],
            "decoded_text_preview": preview,
            "decoded_text": vk_res["decoded_text"],
            "hf_sample_text": hf_res.get("hf_sample_text"),
            "hf_timing_mode": hf_res.get("hf_timing_mode"),
            "hf_graph_error": hf_res.get("hf_graph_error"),
            "spec_beats_n1": None if spec.format_id in (7, 9) else spec_beats_n1,
            "beats_hf_eager": beats_hf_eager,
            "beats_hf_graph": beats_hf_graph,
            "verified": verified,
            "timestamp": ts,
            "rocm_path_used": canon._portable_rocm_label(rocm_path)
            if (not skip_hf and spec.hf_mode != "unsupported")
            else None,
            "telemetry": vk_res["telemetry"],
        }
    finally:
        if ephemeral_dir.exists():
            shutil.rmtree(ephemeral_dir, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Canonical 9-model non-greedy (stochastic) BitLock benchmark.")
    p.add_argument("--models", default="all", help="Comma-separated model keys or 'all'.")
    p.add_argument("--output", default=str(DEFAULT_OUTPUT_JSON), help="Output JSON path.")
    p.add_argument("--bench-tokens", type=int, default=128)
    p.add_argument("--bench-iters", type=int, default=1)
    p.add_argument("--verify-tokens", type=int, default=64)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fallback-temperature", type=Decimal, default=Decimal("0.7"))
    p.add_argument("--fallback-top-p", type=Decimal, default=Decimal("0.95"))
    p.add_argument("--fallback-top-k", type=int, default=40)
    p.add_argument("--fallback-repetition-penalty", type=Decimal, default=Decimal("1.05"))
    p.add_argument("--rocm-python", default=str(canon.DEFAULT_ROCM_PYTHON))
    p.add_argument("--rocm-path", default=str(canon.DEFAULT_ROCM_PATH))
    p.add_argument("--skip-hf", action="store_true")
    p.add_argument("--merge", action="store_true")
    p.add_argument("--keep-going", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    # Internal isolated subprocess entrypoints.
    p.add_argument("--_internal-vk-stoch", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--_internal-hf-stoch-bench", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--src", help=argparse.SUPPRESS)
    p.add_argument("--dst", help=argparse.SUPPRESS)
    p.add_argument("--model-key", help=argparse.SUPPRESS)
    p.add_argument("--hf-mode", help=argparse.SUPPRESS)
    p.add_argument("--source-dtype", help=argparse.SUPPRESS)
    p.add_argument("--temperature", type=float, default=0.7, help=argparse.SUPPRESS)
    p.add_argument("--top-p", type=float, default=0.95, help=argparse.SUPPRESS)
    p.add_argument("--top-k", type=int, default=40, help=argparse.SUPPRESS)
    p.add_argument("--min-p", type=float, default=0.0, help=argparse.SUPPRESS)
    p.add_argument("--repetition-penalty", type=float, default=1.0, help=argparse.SUPPRESS)
    p.add_argument("--frequency-penalty", type=float, default=0.0, help=argparse.SUPPRESS)
    p.add_argument("--presence-penalty", type=float, default=0.0, help=argparse.SUPPRESS)
    p.add_argument("--format-id", type=int, default=-1, help=argparse.SUPPRESS)
    p.add_argument("--use-chat-template", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args._internal_vk_stoch:
        _internal_vk_stoch_main(args)
        return 0
    if args._internal_hf_stoch_bench:
        _internal_hf_stoch_bench_main(args)
        return 0

    if not canon.BITLOCK_BIN.is_file():
        raise SystemExit(f"ERROR: bitlock binary not found at {canon.BITLOCK_BIN}")
    rocm_python = Path(args.rocm_python)
    rocm_path = Path(args.rocm_path)
    if not rocm_python.is_file():
        raise SystemExit(f"ERROR: Python venv not found at {rocm_python}")
    if not args.skip_hf and not (rocm_path / "lib").is_dir():
        raise SystemExit(f"ERROR: ROCm lib dir not found at {rocm_path / 'lib'}")

    if args.models.strip().lower() == "all":
        selected = list(canon.MODEL_CATALOG)
    else:
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        catalog_map = {m.key: m for m in canon.MODEL_CATALOG}
        unknown = sorted(wanted - set(catalog_map))
        if unknown:
            raise SystemExit(f"ERROR: unknown model key(s): {unknown}; valid={list(catalog_map)}")
        selected = [m for m in canon.MODEL_CATALOG if m.key in wanted]

    if args.dry_run:
        return canon.main(
            [
                "--dry-run",
                "--models",
                args.models,
                "--rocm-python",
                str(rocm_python),
                "--rocm-path",
                str(rocm_path),
                *(["--skip-hf"] if args.skip_hf else []),
            ]
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing_by_key: dict[str, dict[str, Any]] = {}
    if args.merge and out_path.is_file():
        old_doc = json.loads(out_path.read_text(encoding="utf-8"))
        for row in old_doc.get("results", []):
            existing_by_key[str(row["model"])] = row

    failed: list[str] = []
    for spec in selected:
        if spec.is_optional:
            try:
                canon.resolve_model_source_dir(spec)
            except FileNotFoundError as exc:
                print(f"    [SKIP optional] {spec.key}: {exc}", flush=True)
                continue
        try:
            entry = benchmark_one_stochastic_model(
                spec,
                rocm_python=rocm_python,
                rocm_path=rocm_path,
                bench_tokens=args.bench_tokens,
                bench_iters=args.bench_iters,
                verify_tokens=args.verify_tokens,
                max_seq_len=args.max_seq_len,
                seed=args.seed,
                fallback_temperature=args.fallback_temperature,
                fallback_top_p=args.fallback_top_p,
                fallback_top_k=args.fallback_top_k,
                fallback_repetition_penalty=args.fallback_repetition_penalty,
                skip_hf=args.skip_hf,
            )
            existing_by_key[spec.key] = entry
            if not entry["verified"]:
                failed.append(f"{spec.key}: verified=False")
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{spec.key}: {type(exc).__name__}: {exc}")
            print(f"    [FAIL] {spec.key}: {exc}", file=sys.stderr, flush=True)

        ordered_results = [
            existing_by_key[s.key] for s in canon.MODEL_CATALOG if s.key in existing_by_key
        ]
        doc = {
            "schema_version": 1,
            "benchmark_mode": "stochastic_non_greedy",
            "timestamp": canon.utc_now_iso(),
            "rocm_path_used": canon._portable_rocm_label(rocm_path) if not args.skip_hf else None,
            "bench_tokens": int(args.bench_tokens),
            "bench_iters": int(args.bench_iters),
            "verify_tokens_n1": int(args.verify_tokens),
            "seed": int(args.seed),
            "fallback_non_greedy": {
                "temperature": Decimal(str(args.fallback_temperature)),
                "top_p": Decimal(str(args.fallback_top_p)),
                "top_k": int(args.fallback_top_k),
                "repetition_penalty": Decimal(str(args.fallback_repetition_penalty)),
            },
            "shared_question": canon.SHARED_BENCHMARK_QUESTION,
            "results": ordered_results,
        }
        out_path.write_text(
            json.dumps(doc, indent=2, default=_json_encode_decimal) + "\n", encoding="utf-8"
        )
        if failed and not args.keep_going:
            break

    print(f"\nWrote {out_path} ({len(existing_by_key)} models).", flush=True)
    if failed:
        print("=== FAILURES ===", file=sys.stderr, flush=True)
        for err in failed:
            print(f"  - {err}", file=sys.stderr, flush=True)
        return 1
    print("ALL SELECTED STOCHASTIC MODELS PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
