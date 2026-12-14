#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""
Render the canonical 4-row per-model benchmark tables (`README.md` §2.3 & `scripts/AGENTS.md`)
from saved JSON receipts.

Canonical 4 ordered rows per model (separating Python/framework overhead from quantization speedup):
  1. `HF + PyTorch ROCm (Native, No Quantization)` — stock `transformers` + PyTorch ROCm
     (`scripts/common/hf_reference.py`).
  2. `BitLock Engine + ROCm (Unquantized, 0 Python)` — unmodified `.safetensors` on
     `BitLockEngineRunner --backend hip` (`--hip-engine-reports`).
  3. `BitLock + PyTorch ROCm (Quantized, PyTorch)` — quantized `.safetensors` via
     `integrations/lsi4_hf` inside `transformers` + PyTorch ROCm (`--pytorch-bitlock-reports`).
  4. `Pure BitLock Engine (Quantized, Vulkan 1.3+)` — quantized `.safetensors` on
     `BitLockEngineRunner --backend vulkan` (`--reports`, zero PyTorch / zero ROCm libs).

When `--include-vulkan-ablations` is passed, optional Vulkan ablation rows (`Vulkan Unquantized`
and `Vulkan Quantized, LSI4_SELF_SPEC=0`) are appended beneath Row 4 without replacing the
canonical 4-row cross-runtime progression.

Used by:
  - `python3 scripts/render_four_row_tables.py --hf-reference-dir DIR --reports A.json ... --out OUT.md`
Calls:
  - Standard library `argparse`, `json`, `pathlib` only (exact integer byte & ratio formatting).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _fmt_bytes(n: int | None) -> str:
    """Decimal GB/MB size string computed via exact integer arithmetic."""
    if not n or n <= 0:
        return "—"
    b = int(n)
    if b >= 1_000_000_000:
        centi_gb = (b * 200 + 1_000_000_000) // (2 * 1_000_000_000)
        return f"{centi_gb // 100}.{centi_gb % 100:02d} GB"
    centi_mb = (b * 200 + 1_000_000) // (2 * 1_000_000)
    return f"{centi_mb // 100}.{centi_mb % 100:02d} MB"


def _fmt_size_ratio_and_saved(orig_bytes: int | None, quantized_bytes: int | None) -> str:
    """Format `R.RRRx (-SS.SS%)` from exact integer byte counts without float division drift."""
    if not orig_bytes or not quantized_bytes or orig_bytes <= 0 or quantized_bytes <= 0:
        return "—"
    ob = int(orig_bytes)
    qb = int(quantized_bytes)
    if ob == qb:
        return "1.000x"
    milli_ratio = (ob * 2000 + qb) // (2 * qb)
    ratio_s = f"{milli_ratio // 1000}.{milli_ratio % 1000:03d}x"
    if qb <= ob:
        bp_saved = ((ob - qb) * 20000 + ob) // (2 * ob)
        return f"{ratio_s} (-{bp_saved // 100}.{bp_saved % 100:02d}%)"
    bp_grow = ((qb - ob) * 20000 + ob) // (2 * ob)
    return f"{ratio_s} (+{bp_grow // 100}.{bp_grow % 100:02d}%)"


def _fmt_stat(st: dict[str, Any] | None, digits: int = 2, missing: str = "N/A (not yet logged)") -> str:
    """`median (min–max)` cell, single scalar when `min == max`, or `missing` when absent."""
    if not st or st.get("median") is None:
        return missing
    med = float(st["median"])
    lo = float(st.get("min", med))
    hi = float(st.get("max", med))
    if lo == hi:
        return f"{med:.{digits}f}"
    return f"{med:.{digits}f} ({lo:.{digits}f}–{hi:.{digits}f})"


def _fmt_scalar(val: float | int | None, digits: int = 2, missing: str = "N/A (not yet logged)") -> str:
    if val is None:
        return missing
    return f"{float(val):.{digits}f}"


def _fmt_div(d: dict[str, Any] | None) -> str:
    """Format Eager / Graph token flips & ties as `0 / 0` or `flips/total`."""
    if not d:
        return "0 / 0"
    e, g = d.get("eager"), d.get("graph")
    if not e:
        return "0 / 0"

    def _one(x: dict[str, Any]) -> str:
        if int(x["diff_positions"]) == 0:
            return f"0/{int(x['compared_tokens'])}"
        first_non_none = [int(i) for i in x.get("first_divergence_index", []) if i is not None]
        at_s = f"@{min(first_non_none)}" if first_non_none else ""
        return f"{int(x['diff_positions'])}/{int(x['compared_tokens'])} ({int(x['diverged_prompts'])}p{at_s})"

    return f"{_one(e)} / {_one(g)} (ties=0)" if g else f"{_one(e)} (ties=0)"


def _case_label(flags: list[str]) -> str:
    return " ".join(flags) if flags else "default"


def _load_cases(report_paths: list[Path]) -> dict[str, list[dict[str, Any]]]:
    by_model: dict[str, list[dict[str, Any]]] = {}
    for p in report_paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        rows = doc.get("results") if isinstance(doc.get("results"), list) else [doc]
        for r in rows:
            key = str(r.get("model") or r.get("checkpoint") or p.stem)
            by_model.setdefault(key, []).append(r)
    return by_model


def render(
    hf_dir: Path | None,
    vulkan_report_paths: list[Path],
    hip_engine_report_paths: list[Path],
    pytorch_bitlock_report_paths: list[Path],
    model_order: list[str],
    include_vulkan_ablations: bool = False,
) -> str:
    vk_by_model = _load_cases(vulkan_report_paths)
    hip_eng_by_model = _load_cases(hip_engine_report_paths) if hip_engine_report_paths else {}
    pt_bl_by_model = _load_cases(pytorch_bitlock_report_paths) if pytorch_bitlock_report_paths else {}

    all_seen: list[str] = []
    for src in (vk_by_model, hip_eng_by_model, pt_bl_by_model):
        for k in src:
            if k not in all_seen:
                all_seen.append(k)
    keys = [m for m in model_order if m in all_seen] + [m for m in all_seen if m not in model_order]

    hdr = (
        "| Runtime Configuration | Case | Disk Size | Weight VRAM | Ratio / Saved % | "
        "TTFT (128 tok, ms) | Prefill (tok/s) | Decode Eager (tok/s) | Decode Graph (tok/s) | "
        "Flips / Ties | Lossless Verify |"
    )
    sep = "| :-- | :-- | --: | --: | :-: | --: | --: | --: | --: | :-: | :-: |"
    out: list[str] = []

    for m in keys:
        vk_cases = vk_by_model.get(m, [])
        hip_cases = hip_eng_by_model.get(m, [])
        pt_cases = pt_bl_by_model.get(m, [])
        hf_p = (hf_dir / f"{m}.json") if hf_dir else None
        hf = json.loads(hf_p.read_text(encoding="utf-8")) if (hf_p and hf_p.is_file()) else None

        first_vk = next((c for c in vk_cases if c.get("rows")), vk_cases[0] if vk_cases else None)
        first_hip = next((c for c in hip_cases if c.get("rows")), hip_cases[0] if hip_cases else None)
        orig_bytes = (
            (first_vk or {}).get("original_bytes")
            or (first_hip or {}).get("original_bytes")
            or (hf or {}).get("disk_bytes")
        )

        out.append(f"### `{m}`\n")
        if hf:
            note = (
                "stock HF"
                if hf.get("reference_kind") == "stock_hf"
                else "HF with exact FP32 dequant oracle layers (tokens only)"
            )
            env_note = (
                " BLAS env: " + ", ".join(f"`{k}={v}`" for k, v in hf["blas_env"].items()) + "."
                if hf.get("blas_env")
                else ""
            )
            out.append(
                f"*Row 1 reference: {note}; timing mode `{hf.get('timing_mode')}`; {hf.get('reps')} reps; "
                f"{len(hf.get('prompt_ids', []))} prompts × {hf.get('max_new_tokens')} new tokens.{env_note}*\n"
            )
        out.append(hdr)
        out.append(sep)

        # Row 1: Stock HF + PyTorch ROCm (Native, No Quantization)
        if hf:
            unsupported = str(hf.get("timing_mode", "")).startswith("skipped")
            graph_cell = (
                "Unsupported"
                if unsupported
                else (_fmt_stat(hf.get("decode_graph"), missing="—") if not hf.get("graph_error") else "N/A (capture failed)")
            )
            ttft_cell = "Unsupported" if unsupported else _fmt_stat(hf.get("ttft_ms"))
            pf_cell = "Unsupported" if unsupported else _fmt_scalar(hf.get("prefill_tok_s_median"), digits=2)
            eager_cell = "Unsupported" if unsupported else _fmt_stat(hf.get("decode_eager"), missing="—")
            out.append(
                f"| 1. HF + PyTorch ROCm (Native, No Quantization) | — | {_fmt_bytes(hf.get('disk_bytes'))} | "
                f"{_fmt_bytes(hf.get('weight_vram_bytes'))} | 1.000x | {ttft_cell} | {pf_cell} | "
                f"{eager_cell} | {graph_cell} | 0 / 0 (reference) | — |"
            )
        else:
            out.append(
                f"| 1. HF + PyTorch ROCm (Native, No Quantization) | — | {_fmt_bytes(orig_bytes)} | — | 1.000x | "
                "N/A (not run) | N/A (not run) | N/A (not run) | N/A (not run) | — | — |"
            )

        # Row 2: BitLock Engine + ROCm (Unquantized, 0 Python)
        hip_nat = ((first_hip or {}).get("rows") or {}).get("engine_native")
        if hip_nat:
            t2 = hip_nat.get("ttft") or {}
            div2 = ((first_hip or {}).get("divergence_vs_hf_reference") or {}).get("engine_native")
            out.append(
                f"| 2. BitLock Engine + ROCm (Unquantized, 0 Python) | — | {_fmt_bytes(orig_bytes)} | "
                f"{_fmt_bytes((hip_nat.get('info') or {}).get('weight_vram_bytes'))} | 1.000x | "
                f"{_fmt_stat(t2.get('ttft_ms'))} | {_fmt_scalar(t2.get('prefill_tok_s_median'), digits=2)} | "
                f"{_fmt_stat(hip_nat.get('decode_eager'), missing='—')} | "
                f"{_fmt_stat(hip_nat.get('decode_graph'), missing='—')} | {_fmt_div(div2)} | — |"
            )
        else:
            out.append(
                f"| 2. BitLock Engine + ROCm (Unquantized, 0 Python) | — | {_fmt_bytes(orig_bytes)} | — | 1.000x | "
                "N/A (not run) | N/A (not run) | N/A (not run) | N/A (not run) | — | — |"
            )

        # Row 3: BitLock + PyTorch ROCm (Quantized, PyTorch)
        if pt_cases:
            for pc in pt_cases:
                plabel = _case_label(pc.get("flags") or [])
                pytorch_quant_bytes = pc.get("quantized_bytes")
                pvram = pc.get("weight_vram_bytes_bitlock") or pytorch_quant_bytes
                p_flips = int(pc.get("free_running_divergences", 0)) + int(pc.get("graph_free_running_divergences", 0))
                p_ties = len(pc.get("tie_break_notes") or [])
                p_lossless = (
                    "bit-exact"
                    if pc.get("bit_exact_match")
                    else ("outcome-exact" if pc.get("outcome_lossless_match") else "FAIL")
                )
                out.append(
                    f"| 3. BitLock + PyTorch ROCm (Quantized, PyTorch) | `{plabel}` | {_fmt_bytes(pytorch_quant_bytes)} | "
                    f"{_fmt_bytes(pvram)} | {_fmt_size_ratio_and_saved(orig_bytes, pytorch_quant_bytes)} | "
                    f"{_fmt_scalar(pc.get('ttft_ms'), digits=2)} | {_fmt_scalar(pc.get('prefill_tok_s'), digits=2)} | "
                    f"{_fmt_scalar(pc.get('decode_tok_s'), digits=2, missing='—')} | "
                    f"{_fmt_scalar(pc.get('graphed_decode_tok_s'), digits=2, missing='—')} | "
                    f"{p_flips} / {p_ties} | {p_lossless} |"
                )
        else:
            out.append(
                "| 3. BitLock + PyTorch ROCm (Quantized, PyTorch) | — | — | — | — | "
                "N/A (not run) | N/A (not run) | N/A (not run) | N/A (not run) | — | — |"
            )

        # Row 4: Pure BitLock Engine (Quantized, Vulkan 1.3+)
        if vk_cases:
            for c in vk_cases:
                label = _case_label(c.get("flags") or [])
                if not c.get("rows"):
                    out.append(
                        f"| **4. Pure BitLock Engine (Quantized, Vulkan 1.3+)** | `{label}` | — | — | — | — | — | "
                        f"ERROR | ERROR | — | {'; '.join(c.get('check_failures', []))[:120]} |"
                    )
                    continue
                r = c["rows"].get("engine_bitlock")
                if r is None:
                    continue
                quantized_bytes = c.get("quantized_bytes")
                t4 = r.get("ttft") or {}
                div_hf = (c.get("divergence_vs_hf_reference") or {}).get("engine_bitlock")
                div_cell = _fmt_div(div_hf if div_hf is not None else c.get("divergence_vs_engine_native"))
                lossless = (
                    "bit-exact"
                    if c.get("bit_exact_match")
                    else ("outcome-exact" if c.get("outcome_lossless_match") else "FAIL")
                )
                fails = c.get("check_failures") or []
                if fails:
                    lossless += f" ({len(fails)} failed check(s))"
                out.append(
                    f"| **4. Pure BitLock Engine (Quantized, Vulkan 1.3+)** | `{label}` | {_fmt_bytes(quantized_bytes)} | "
                    f"{_fmt_bytes((r.get('info') or {}).get('weight_vram_bytes'))} | "
                    f"{_fmt_size_ratio_and_saved(orig_bytes, quantized_bytes)} | {_fmt_stat(t4.get('ttft_ms'))} | "
                    f"{_fmt_scalar(t4.get('prefill_tok_s_median'), digits=2)} | "
                    f"{_fmt_stat(r.get('decode_eager'), missing='—')} | "
                    f"{_fmt_stat(r.get('decode_graph'), missing='—')} | {div_cell} | {lossless} |"
                )
        else:
            out.append(
                "| **4. Pure BitLock Engine (Quantized, Vulkan 1.3+)** | — | — | — | — | "
                "N/A (not run) | N/A (not run) | N/A (not run) | N/A (not run) | — | — |"
            )

        if include_vulkan_ablations and vk_cases:
            vk_nat = ((first_vk or {}).get("rows") or {}).get("engine_native")
            if vk_nat:
                tvn = vk_nat.get("ttft") or {}
                div_vn = ((first_vk or {}).get("divergence_vs_hf_reference") or {}).get("engine_native")
                out.append(
                    f"| *(Ablation)* Vulkan Engine (Unquantized, 0 OpTypeFloat) | — | {_fmt_bytes(orig_bytes)} | "
                    f"{_fmt_bytes((vk_nat.get('info') or {}).get('weight_vram_bytes'))} | 1.000x | "
                    f"{_fmt_stat(tvn.get('ttft_ms'))} | {_fmt_scalar(tvn.get('prefill_tok_s_median'), digits=2)} | "
                    f"{_fmt_stat(vk_nat.get('decode_eager'), missing='—')} | "
                    f"{_fmt_stat(vk_nat.get('decode_graph'), missing='—')} | {_fmt_div(div_vn)} | — |"
                )
            for c in vk_cases:
                r_ns = (c.get("rows") or {}).get("engine_bitlock_no_spec")
                if r_ns is None:
                    continue
                label = _case_label(c.get("flags") or [])
                quantized_bytes = c.get("quantized_bytes")
                tns = r_ns.get("ttft") or {}
                div_ns = (c.get("divergence_vs_hf_reference") or {}).get("engine_bitlock_no_spec") or c.get(
                    "no_spec_divergence_vs_engine_native"
                )
                out.append(
                    f"| *(Ablation)* Vulkan Engine (Quantized, LSI4_SELF_SPEC=0) | `{label}` | {_fmt_bytes(quantized_bytes)} | "
                    f"{_fmt_bytes((r_ns.get('info') or {}).get('weight_vram_bytes'))} | "
                    f"{_fmt_size_ratio_and_saved(orig_bytes, quantized_bytes)} | {_fmt_stat(tns.get('ttft_ms'))} | "
                    f"{_fmt_scalar(tns.get('prefill_tok_s_median'), digits=2)} | "
                    f"{_fmt_stat(r_ns.get('decode_eager'), missing='—')} | "
                    f"{_fmt_stat(r_ns.get('decode_graph'), missing='—')} | {_fmt_div(div_ns)} | — |"
                )

        failing = [c for c in vk_cases if c.get("check_failures")]
        if failing:
            out.append("\nFailed checks:")
            for c in failing:
                out.append(f"- `{_case_label(c.get('flags') or [])}`: " + "; ".join(c["check_failures"])[:400])
        out.append("")
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Render canonical 4-row per-model benchmark tables")
    p.add_argument("--hf-reference-dir", default="")
    p.add_argument("--reports", "--vulkan-reports", dest="reports", nargs="+", required=True)
    p.add_argument("--hip-engine-reports", nargs="*", default=[])
    p.add_argument("--pytorch-bitlock-reports", nargs="*", default=[])
    p.add_argument("--include-vulkan-ablations", action="store_true")
    p.add_argument("--model-order", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    order = [m for m in a.model_order.split(",") if m]
    hf_dir = Path(a.hf_reference_dir) if a.hf_reference_dir else None
    text = render(
        hf_dir,
        [Path(x) for x in a.reports],
        [Path(x) for x in a.hip_engine_reports],
        [Path(x) for x in a.pytorch_bitlock_report_paths] if hasattr(a, "pytorch_bitlock_report_paths") else [Path(x) for x in a.pytorch_bitlock_reports],
        order,
        include_vulkan_ablations=bool(a.include_vulkan_ablations),
    )
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
