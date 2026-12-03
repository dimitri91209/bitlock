# `scripts/` Rules
- **Integer-Based Repository Mandate (Zero Exceptions):** This is an **integer-based repository** — ALWAYS use exact integer/dyadic arithmetic (arbitrary-precision Python `int` & bit-exact mantissa shifts in `scripts/` & ad-hoc Python/NumPy probes; `i32`/`i64`/`i128` in Rust/GLSL; `0` `np.float32`/`np.float64` sums, `np.sum`, `np.linalg.norm`, or `f32`/`f64` double-rounding).
- Always run with `env -u LD_LIBRARY_PATH PYTHONDONTWRITEBYTECODE=1` (`0` `--verify-cpu`/`--backend cpu`).
- Strict zero-unpack `dequantize=False` (`0` implicit `Lsi4Dequantize`; explicit `dequantize=True` only).
- `--keep-quantized` & never overwrite `test_models/verify_model_equivalence_report.json` on spot-checks.
- Zero teacher-forced logit or near-tie evaluation helpers and zero machine-local user or mount root paths in repository docs and reports.
- **Canonical 4-Row Benchmark Reporting Format (Mandatory Presentation Order):**
  Whenever presenting or exporting model benchmark tables (`verify_model_equivalence.py`, `verify_external_checkpoint.py`, `update_verified_results.py`, `run_benchmarks.py`, or user summaries), report each model as **4 ordered rows** separating Python/framework overhead from quantization speedup:
  1. **`HF + PyTorch ROCm (Native, No Quantization)`** — unmodified `.safetensors` in `transformers` + PyTorch ROCm (`hipBLASLt`).
  2. **`BitLock + ROCm Bypassing Python (Native, No Quantization)`** — unmodified `.safetensors` in `Lsi4ModelRunner --backend hip` (`libamdhip64` + `libhipblaslt`, `0` Python layer loop; note `integrations/lsi4_hf` hooks per-layer inside HF Python rather than wrapping an unquantized full `nn.Module`, and unquantized MoE in `--backend hip` currently loops `hipBLASLt` per-expert whereas `--backend vulkan` batches native MoE).
  3. **`BitLock + PyTorch ROCm (Quantized, Using PyTorch)`** — quantized BitLock `.safetensors` via `integrations/lsi4_hf` (`Lsi4Linear` / `Lsi4MoeExperts`) inside `transformers` + PyTorch ROCm (`--backend hip`, no `--engine-runner`).
  4. **`Pure BitLock Engine (Quantized, Zero PyTorch / Zero ROCm Libs)`** — quantized BitLock `.safetensors` in `Lsi4ModelRunner --backend vulkan` (`rocm_libraries_loaded = []`).
  Include columns: **`Disk Size`**, **`Weight VRAM`**, **`Ratio / Saved %`**, **`TTFT (ms)`**, **`Prefill (tok/s)`**, **`Decode Eager (tok/s)`**, **`Decode Graph (tok/s)`**, and **`Flips / Ties`** (explicitly marking `N/A (not yet logged)` when `ttft_ms` / `prefill_tok_s` are absent from saved JSON reports).

#### Re-plan if:
5. Any of the `7` freshly requantized checkpoints or `OLMoE-1B-7B` produces `free_running_divergences > 0` (with `0` teacher-forced evaluation permitted) or non-empty `tie_break_notes` against the unmodified input `.safetensors` file.
