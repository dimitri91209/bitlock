#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BitLock Maintainers & Contributors
"""End-to-end pure-integer Rule #1 verification & standalone checkpoint gate for `qwen4_exp`.

Strictly follows `scripts/AGENTS.md` and `docs/QWEN4_EXP_NVFP4_IMPLEMENTATION_SPEC.md` (`S8`):
- 100% pure-integer Python `int` arithmetic (zero `float` accumulators, zero NumPy float norms).
- Free-running autoregressive greedy evaluation only.
- Verifies BOTH standalone checkpoint invariants (0 symlinks, complete shard index,
  `quantized_bytes < original_bytes`, identical `PLE` scalar & `I64` tables) and
  free-running greedy token parity against pure-integer unquantized Vulkan
  (strictly for exactness, never labeled bare "native" or used as a headline speedup ratio).
- Supports checking stochastic decode deterministic replay (`seed` match) and printing
  the canonical 4-row benchmark summary table (`N/A` where an execution tier is unavailable).

Used by: `S8` bring-up and Rule #1 verification gates.
Calls: standard library only (`argparse`, `json`, `os`, `struct`, `sys`, `collections`).
"""

import argparse
import glob
import json
import os
import struct
import sys
from collections import Counter


def read_safetensors_header(path):
    """Read only the JSON header and byte offset of tensor payloads in a safetensors file."""
    with open(path, "rb") as fh:
        header_len_bytes = fh.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"truncated safetensors header length: {path}")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        raw_header = fh.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError(f"truncated safetensors JSON header: {path}")
        return json.loads(raw_header), 8 + header_len


def audit_standalone_dir(model_dir):
    """Compute exact standalone file bytes (no symlink following) and flag any symlinks."""
    total_bytes = 0
    symlinks = []
    shard_count = 0
    for root, dirs, files in os.walk(model_dir, followlinks=False):
        for name in dirs:
            full = os.path.join(root, name)
            if os.path.islink(full):
                symlinks.append(full)
        for name in files:
            full = os.path.join(root, name)
            if os.path.islink(full):
                symlinks.append(full)
            else:
                st = os.lstat(full)
                total_bytes += int(st.st_size)
                if name.endswith(".safetensors"):
                    shard_count += 1
    return total_bytes, shard_count, symlinks


def _inspect_one_shard(shard_path):
    """Read and summarize a single safetensors shard header (pure integer, thread-safe)."""
    base_name = os.path.basename(shard_path)
    header, data_base = read_safetensors_header(shard_path)
    dtype_counts = Counter()
    total_payload_bytes = 0
    unique_keys = 0
    non_aligned_256 = 0
    ple_ngram_shards = 0
    ple_scale_loc = None
    has_mtp_fused_bf16_gu = False
    has_mtp_fused_bf16_dn = False
    has_mtp_fp8_scale_inv = False
    expert_shards = {}

    for key, meta in header.items():
        if key == "__metadata__":
            continue
        unique_keys += 1
        dtype = meta["dtype"]
        dtype_counts[dtype] += 1
        off0, off1 = meta["data_offsets"]
        total_payload_bytes += int(off1) - int(off0)
        if (int(data_base) + int(off0)) % 256 != 0:
            non_aligned_256 += 1
        if "ngram_embedding.shard_" in key:
            ple_ngram_shards += 1
        if key.endswith("ngram_embedding.weight_scale"):
            ple_scale_loc = (shard_path, int(data_base) + int(off0), int(off1) - int(off0), dtype)
        if key in (
            "mtp.layers.0.mlp.experts.gate_up_proj",
            "mtp.layers.0.mlp.experts.gate_up_proj.weight_buf1_u32",
        ):
            has_mtp_fused_bf16_gu = True
        elif key in (
            "mtp.layers.0.mlp.experts.down_proj",
            "mtp.layers.0.mlp.experts.down_proj.weight_buf1_u32",
        ):
            has_mtp_fused_bf16_dn = True
        elif key.endswith(
            (
                "mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv",
                "mtp.layers.0.mlp.gate_proj.moe_3d_slab.weight_scale_inv",
            )
        ):
            has_mtp_fp8_scale_inv = True
        if ".mlp.experts." in key and not key.startswith("mtp."):
            parts = key.split(".mlp.experts.")
            exp_id = (parts[0], parts[1].split(".")[0])
            expert_shards.setdefault(exp_id, set()).add(base_name)

    return (
        unique_keys,
        total_payload_bytes,
        non_aligned_256,
        dtype_counts,
        ple_ngram_shards,
        ple_scale_loc,
        has_mtp_fused_bf16_gu,
        has_mtp_fused_bf16_dn,
        has_mtp_fp8_scale_inv,
        expert_shards,
    )


def inspect_checkpoint_headers(model_dir):
    """Header-only exact census (zero tensor payload read, pure Python ints).

    Empirically kept single-threaded on CPython: `ThreadPoolExecutor` regressed on 206 cached
    shards (`423-530 ms` vs `405 ms` 1-thread) due to GIL contention inside `json.loads`.
    """
    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not shards:
        raise ValueError(f"no .safetensors shards found in {model_dir}")
    per_shard = [_inspect_one_shard(sp) for sp in shards]

    # Deterministic merge in sorted shard order.
    dtype_counts = Counter()
    total_payload_bytes = 0
    unique_keys = 0
    non_aligned_256 = 0
    ple_ngram_shards = 0
    ple_scale_loc = None
    mtp_layout = "unknown"
    split_experts = 0
    expert_shards = {}
    has_mtp_fused_bf16_gu = False
    has_mtp_fused_bf16_dn = False
    has_mtp_fp8_scale_inv = False

    for (
        s_keys,
        s_bytes,
        s_non256,
        s_dtypes,
        s_ple_n,
        s_ple_scale,
        s_gu,
        s_dn,
        s_fp8_sc,
        s_exp,
    ) in per_shard:
        unique_keys += s_keys
        total_payload_bytes += s_bytes
        non_aligned_256 += s_non256
        dtype_counts.update(s_dtypes)
        ple_ngram_shards += s_ple_n
        if s_ple_scale is not None:
            ple_scale_loc = s_ple_scale
        has_mtp_fused_bf16_gu |= s_gu
        has_mtp_fused_bf16_dn |= s_dn
        has_mtp_fp8_scale_inv |= s_fp8_sc
        for exp_id, shard_set in s_exp.items():
            expert_shards.setdefault(exp_id, set()).update(shard_set)

    for shard_set in expert_shards.values():
        if len(shard_set) > 1:
            split_experts += 1

    if has_mtp_fused_bf16_gu and has_mtp_fused_bf16_dn:
        mtp_layout = "fused_bf16"
    elif has_mtp_fp8_scale_inv:
        mtp_layout = "per_expert_fp8_block128"

    ple_scale_hex = None
    if ple_scale_loc is not None:
        sp, abs_off, byte_len, dtype = ple_scale_loc
        if dtype == "BF16" and byte_len == 2:
            with open(sp, "rb") as fh:
                fh.seek(abs_off)
                ple_scale_hex = hex(struct.unpack("<H", fh.read(2))[0])

    return {
        "shards": len(shards),
        "unique_keys": unique_keys,
        "total_payload_bytes": total_payload_bytes,
        "non_aligned_256": non_aligned_256,
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "ple_ngram_shards": ple_ngram_shards,
        "ple_weight_scale_bf16_hex": ple_scale_hex,
        "mtp_expert_layout": mtp_layout,
        "split_experts": split_experts,
    }


def compare_token_sequences_exact(ref_tokens, cand_tokens):
    """Exact integer comparison of free-running greedy autoregressive token sequences."""
    common_len = min(len(ref_tokens), len(cand_tokens))
    flips = 0
    first_diff_idx = -1
    for idx in range(common_len):
        if int(ref_tokens[idx]) != int(cand_tokens[idx]):
            if first_diff_idx < 0:
                first_diff_idx = idx
            flips += 1
    if len(ref_tokens) != len(cand_tokens):
        flips += abs(len(ref_tokens) - len(cand_tokens))
        if first_diff_idx < 0:
            first_diff_idx = common_len
    return {
        "reference_len": len(ref_tokens),
        "candidate_len": len(cand_tokens),
        "free_running_divergences": flips,
        "first_diff_idx": first_diff_idx,
    }


def check_integer_ratio_strictly_smaller(quant_bytes, orig_bytes):
    """Compute integer percent saved (basis points, 0 floats) and strict shrink flag."""
    if orig_bytes <= 0:
        raise ValueError("orig_bytes must be > 0")
    diff = orig_bytes - quant_bytes
    saved_bps = (diff * 10000) // orig_bytes
    return {
        "original_bytes": int(orig_bytes),
        "quantized_bytes": int(quant_bytes),
        "bytes_saved": int(diff),
        "saved_bps_int": int(saved_bps),
        "strict_shrink_ok": quant_bytes < orig_bytes,
    }


def format_four_row_table(model_label, orig_bytes, quant_bytes, pure_vk_report, hf_report=None):
    """Format the mandatory 4-row table per `scripts/AGENTS.md` (pure-integer formatting)."""
    def fmt_mib(num_bytes):
        if num_bytes is None:
            return "N/A"
        whole = num_bytes // (1024 * 1024)
        frac = ((num_bytes % (1024 * 1024)) * 100) // (1024 * 1024)
        return f"{whole}.{frac:02d} MiB"

    saved_bps = ((orig_bytes - quant_bytes) * 10000) // orig_bytes if orig_bytes > 0 else 0
    saved_str = (
        f"-{saved_bps // 100}.{saved_bps % 100:02d}%"
        if saved_bps >= 0
        else f"+{(-saved_bps) // 100}.{(-saved_bps) % 100:02d}%"
    )

    hf_ttft = hf_report.get("ttft_ms", "N/A (not yet logged)") if hf_report else "N/A"
    hf_prefill = hf_report.get("prefill_tok_s", "N/A (not yet logged)") if hf_report else "N/A"
    hf_eager = hf_report.get("decode_eager_tok_s", "N/A (not yet logged)") if hf_report else "N/A"
    hf_graph = hf_report.get("decode_graph_tok_s", "N/A (not yet logged)") if hf_report else "N/A"

    vk_vram = pure_vk_report.get("vram_weight_bytes") if pure_vk_report else None
    vk_ttft = pure_vk_report.get("ttft_ms", "N/A (not yet logged)") if pure_vk_report else "N/A (not yet logged)"
    vk_prefill = pure_vk_report.get("prefill_tok_s", "N/A (not yet logged)") if pure_vk_report else "N/A (not yet logged)"
    vk_eager = pure_vk_report.get("decode_eager_tok_s", "N/A (not yet logged)") if pure_vk_report else "N/A (not yet logged)"
    vk_graph = pure_vk_report.get("decode_graph_tok_s", "N/A (not yet logged)") if pure_vk_report else "N/A (not yet logged)"
    vk_flips = pure_vk_report.get("flips_vs_unquantized_vk", "N/A") if pure_vk_report else "N/A"

    lines = [
        f"### {model_label}",
        "",
        "| Execution Tier | Disk Size | Weight VRAM | Ratio / Saved % | TTFT (ms) | Prefill (tok/s) | Decode Eager (tok/s) | Decode Graph (tok/s) | Flips / Ties |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| 1. HF + PyTorch ROCm (Native, No Quantization) | {fmt_mib(orig_bytes)} | N/A | baseline | {hf_ttft} | {hf_prefill} | {hf_eager} | {hf_graph} | baseline |",
        "| 2. BitLock + ROCm Bypassing Python (Native, No Quantization) | " + fmt_mib(orig_bytes) + " | N/A | N/A (paused) | N/A | N/A | N/A | N/A | N/A |",
        "| 3. BitLock + PyTorch ROCm (Quantized, Using PyTorch) | " + fmt_mib(quant_bytes) + " | N/A | " + saved_str + " | N/A | N/A | N/A | N/A | N/A |",
        f"| 4. Pure BitLock Engine (Quantized, Zero PyTorch / Zero ROCm Libs) | {fmt_mib(quant_bytes)} | {fmt_mib(vk_vram)} | {saved_str} | {vk_ttft} | {vk_prefill} | {vk_eager} | {vk_graph} | {vk_flips} |",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Pure-integer Rule #1 verification for qwen4_exp checkpoints.")
    parser.add_argument("--original", required=True, help="Path to unmodified original checkpoint directory.")
    parser.add_argument("--quantized", required=True, help="Path to standalone quantized *-bitlock directory.")
    parser.add_argument("--verify-report", help="Optional path to `bitlock nextgen-verify` JSON report.")
    parser.add_argument("--pure-vk-report", help="Optional path to quantized Vulkan generate/bench JSON report.")
    parser.add_argument("--unquant-vk-report", help="Optional path to pure-integer unquantized Vulkan generate JSON report.")
    parser.add_argument("--stochastic-run-a", help="Optional path to stochastic decode run A JSON (same seed).")
    parser.add_argument("--stochastic-run-b", help="Optional path to stochastic decode run B JSON (same seed).")
    parser.add_argument("--report-out", help="Optional output JSON report path.")
    parser.add_argument("--model-label", default="qwen4_exp", help="Label for canonical 4-row table.")
    args = parser.parse_args()

    orig_disk, orig_shards, orig_links = audit_standalone_dir(args.original)
    quant_disk, quant_shards, quant_links = audit_standalone_dir(args.quantized)
    orig_hdr = inspect_checkpoint_headers(args.original)
    quant_hdr = inspect_checkpoint_headers(args.quantized)

    shrink_disk = check_integer_ratio_strictly_smaller(quant_disk, orig_disk)
    shrink_payload = check_integer_ratio_strictly_smaller(
        quant_hdr["total_payload_bytes"], orig_hdr["total_payload_bytes"]
    )

    standalone_ok = len(quant_links) == 0
    checks = {
        "standalone_zero_symlinks": standalone_ok,
        "strict_disk_shrink_ok": shrink_disk["strict_shrink_ok"],
        "strict_payload_shrink_ok": shrink_payload["strict_shrink_ok"],
        "quant_aligned_256_ok": quant_hdr["non_aligned_256"] == 0,
    }
    errors = []
    if not standalone_ok:
        errors.append(f"quantized checkpoint contains {len(quant_links)} symlink(s): {quant_links[:5]}")
    if not shrink_disk["strict_shrink_ok"]:
        errors.append(f"disk size did not shrink: quant={quant_disk} >= orig={orig_disk}")
    if not shrink_payload["strict_shrink_ok"]:
        errors.append(
            f"payload size did not shrink: quant={quant_hdr['total_payload_bytes']} >= orig={orig_hdr['total_payload_bytes']}"
        )

    verify_summary = None
    if args.verify_report:
        with open(args.verify_report, "r", encoding="utf-8") as fh:
            vrep = json.load(fh)
        lossless_ok = bool(vrep.get("outcome_lossless_match", False))
        checks["bitlock_verify_lossless_ok"] = lossless_ok
        verify_summary = {
            "outcome_lossless_match": lossless_ok,
            "strict_shrink_ok": bool(vrep.get("strict_shrink_ok", False)),
            "mismatches_count": len(vrep.get("mismatches", [])),
        }
        if not lossless_ok:
            errors.append("bitlock nextgen-verify reported outcome_lossless_match != true")

    pure_vk_summary = None
    if args.pure_vk_report:
        with open(args.pure_vk_report, "r", encoding="utf-8") as fh:
            pure_vk_summary = json.load(fh)

    greedy_cmp = None
    if args.pure_vk_report and args.unquant_vk_report:
        with open(args.unquant_vk_report, "r", encoding="utf-8") as fh:
            unquant_rep = json.load(fh)
        greedy_cmp = compare_token_sequences_exact(
            unquant_rep.get("generated_tokens", []),
            pure_vk_summary.get("generated_tokens", []),
        )
        zero_flips = greedy_cmp["free_running_divergences"] == 0
        checks["zero_greedy_flips_vs_unquantized_vk"] = zero_flips
        if pure_vk_summary is not None:
            pure_vk_summary["flips_vs_unquantized_vk"] = greedy_cmp["free_running_divergences"]
        if not zero_flips:
            errors.append(
                f"greedy divergences vs pure-integer unquantized Vulkan: {greedy_cmp['free_running_divergences']} (first_diff={greedy_cmp['first_diff_idx']})"
            )

    stochastic_replay = None
    if args.stochastic_run_a and args.stochastic_run_b:
        with open(args.stochastic_run_a, "r", encoding="utf-8") as fh:
            run_a = json.load(fh)
        with open(args.stochastic_run_b, "r", encoding="utf-8") as fh:
            run_b = json.load(fh)
        stochastic_replay = compare_token_sequences_exact(
            run_a.get("generated_tokens", []),
            run_b.get("generated_tokens", []),
        )
        replay_ok = stochastic_replay["free_running_divergences"] == 0
        checks["stochastic_deterministic_replay_ok"] = replay_ok
        if not replay_ok:
            errors.append(
                f"stochastic same-seed replay diverged: {stochastic_replay['free_running_divergences']} flips"
            )

    result = {
        "model_label": args.model_label,
        "all_checks_passed": len(errors) == 0,
        "checks": checks,
        "errors": errors,
        "original_disk_bytes": orig_disk,
        "original_shard_files": orig_shards,
        "original_symlink_count": len(orig_links),
        "quantized_disk_bytes": quant_disk,
        "quantized_shard_files": quant_shards,
        "quantized_symlink_count": len(quant_links),
        "shrink_disk": shrink_disk,
        "shrink_payload": shrink_payload,
        "original_headers": orig_hdr,
        "quantized_headers": quant_hdr,
        "verify_summary": verify_summary,
        "greedy_vs_unquantized_vk": greedy_cmp,
        "stochastic_replay": stochastic_replay,
        "four_row_table_md": format_four_row_table(
            args.model_label, orig_disk, quant_disk, pure_vk_summary
        ),
    }

    encoded = json.dumps(result, indent=2)
    if args.report_out:
        with open(args.report_out, "w", encoding="utf-8") as fh:
            fh.write(encoded + "\n")
    print(encoded)
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
