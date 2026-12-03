# `integrations/` Rules
- Always run with `env -u LD_LIBRARY_PATH PYTHONDONTWRITEBYTECODE=1` (`0` `.venv`/pip/uv/conda/`__pycache__`).
- Strict zero-unpack `dequantize=False` (`0` implicit `Lsi4Dequantize`; explicit `dequantize=True` only; `.weight is None`).
- `--keep-quantized` & never overwrite `test_models/verify_model_equivalence_report.json` on spot-checks.
- Zero teacher-forced logit or near-tie evaluation helpers and zero machine-local user or mount root paths in repository docs and reports.

#### Re-plan if:
5. Any of the `7` freshly requantized checkpoints or `OLMoE-1B-7B` produces `free_running_divergences > 0` (with `0` teacher-forced evaluation permitted) or non-empty `tie_break_notes` against the unmodified input `.safetensors` file.
